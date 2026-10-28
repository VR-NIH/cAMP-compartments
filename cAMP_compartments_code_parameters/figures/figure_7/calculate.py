#!/usr/bin/env python3
"""Calculate the Fig. 7 diffusivity, removal, buffer, and response comparisons.

The source is a uniform membrane disk on a reflecting plane bounding an
unbounded three-dimensional half-space. Distances are expressed in nm
internally and concentrations in nM.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad, simpson
from scipy.optimize import brentq


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

DIFFUSIVITIES = (50.0, 100.0, 300.0)  # um2/s
REMOVAL_RATE = 10.0  # 1/s
AC_COUNT = 200
RATE_PER_AC = 50.0  # molecules/s
TOTAL_OUTPUT = AC_COUNT * RATE_PER_AC
SOURCE_RADIUS_NM = 30.0 * np.sqrt(AC_COUNT / 10.0)
K_HALF_NM = 100.0
RESPONSE_LEVEL = 0.2
PROBE_DEPTH_NM = 20.0
BUFFER_TOTAL_NM = 10_000.0
BUFFER_KD_NM = 100.0
BUFFER_KOFF_S = 1.0
BUFFER_KON_NM_S = BUFFER_KOFF_S / BUFFER_KD_NM
NM_PER_MOLECULE_UM3 = 1e24 / 6.02214076e23


def removal_length_um(diffusivity: float, removal_rate: float) -> float:
    return np.inf if removal_rate == 0.0 else np.sqrt(diffusivity / removal_rate)


def concentration_nm(
    r_nm: float, z_nm: float, diffusivity: float, removal_rate: float
) -> float:
    """Steady free-cAMP concentration for a screened uniform disk source."""
    a = SOURCE_RADIUS_NM
    lam_nm = (
        np.inf
        if removal_rate == 0.0
        else 1000.0 * removal_length_um(diffusivity, removal_rate)
    )
    prefactor = (
        TOTAL_OUTPUT
        * NM_PER_MOLECULE_UM3
        * 1000.0
        / (2.0 * np.pi * np.pi * diffusivity * a * a)
    )

    def radial_integral(lower: float, upper: float) -> float:
        lower_distance = np.hypot(lower, z_nm)
        upper_distance = np.hypot(upper, z_nm)
        if np.isinf(lam_nm):
            return upper_distance - lower_distance
        interval = upper_distance - lower_distance
        return (
            lam_nm
            * np.exp(-lower_distance / lam_nm)
            * (-np.expm1(-interval / lam_nm))
        )

    if r_nm == 0.0:
        return prefactor * 2.0 * np.pi * radial_integral(0.0, a)

    if r_nm <= a:
        def angular_integrand(theta: float) -> float:
            upper = -r_nm * np.cos(theta) + np.sqrt(
                max(0.0, a * a - r_nm * r_nm * np.sin(theta) ** 2)
            )
            return radial_integral(0.0, upper)

        value = 2.0 * (
            quad(angular_integrand, 0.0, np.pi / 2.0, epsabs=1e-8, epsrel=1e-10)[0]
            + quad(angular_integrand, np.pi / 2.0, np.pi, epsabs=1e-8, epsrel=1e-10)[0]
        )
    else:
        ratio = a / r_nm

        def transformed_integrand(theta: float) -> float:
            cosine = np.cos(theta)
            root = np.sqrt(1.0 - (ratio * np.sin(theta)) ** 2)
            midpoint = r_nm * root
            half_span = a * cosine
            jacobian = ratio * cosine / root
            return radial_integral(midpoint - half_span, midpoint + half_span) * jacobian

        value = 2.0 * quad(
            transformed_integrand, 0.0, np.pi / 2.0, epsabs=1e-8, epsrel=1e-10
        )[0]
    return prefactor * value


def response_threshold_nm(response_fraction: float) -> float:
    return K_HALF_NM * response_fraction / (1.0 - response_fraction)


def radius_at_depth_nm(
    z_nm: float,
    diffusivity: float,
    removal_rate: float,
    threshold_nm: float,
) -> float:
    if concentration_nm(0.0, z_nm, diffusivity, removal_rate) <= threshold_nm:
        return 0.0
    conservative_upper = (
        TOTAL_OUTPUT
        * NM_PER_MOLECULE_UM3
        * 1000.0
        / (np.pi * diffusivity * threshold_nm)
    )
    return brentq(
        lambda radius: concentration_nm(
            radius, z_nm, diffusivity, removal_rate
        )
        - threshold_nm,
        0.0,
        conservative_upper,
        xtol=1e-7,
    )


def response_contour(
    diffusivity: float,
    removal_rate: float,
    response_fraction: float,
    node_count: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    threshold = response_threshold_nm(response_fraction)
    max_depth = brentq(
        lambda depth: concentration_nm(0.0, depth, diffusivity, removal_rate)
        - threshold,
        0.0,
        20_000.0,
        xtol=1e-8,
    )
    theta = np.linspace(0.0, np.pi / 2.0, node_count)
    depths = max_depth * np.sin(theta)
    radii = np.array(
        [
            radius_at_depth_nm(
                depth, diffusivity, removal_rate, threshold
            )
            if index < node_count - 1
            else 0.0
            for index, depth in enumerate(depths)
        ]
    )
    volume = simpson(
        np.pi * radii**2 * max_depth * np.cos(theta), x=theta
    ) * 1e-9
    return depths, radii, volume, max_depth


def save_csv(filename: str, rows: list[dict]) -> None:
    with (DATA / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_contour_case(
    *,
    analysis: str,
    condition: str,
    diffusivity: float,
    removal_rate: float,
    response_fraction: float,
    contours: list[dict],
    summary: list[dict],
    root_errors: list[float],
    volume_errors: list[float],
) -> None:
    threshold = response_threshold_nm(response_fraction)
    depths, radii, volume, max_depth = response_contour(
        diffusivity, removal_rate, response_fraction, 257
    )
    _, _, coarse_volume, _ = response_contour(
        diffusivity, removal_rate, response_fraction, 129
    )
    volume_errors.append(abs(volume / coarse_volume - 1.0))
    radius_20 = radius_at_depth_nm(
        PROBE_DEPTH_NM, diffusivity, removal_rate, threshold
    )
    lam = removal_length_um(diffusivity, removal_rate)
    summary.append(
        {
            "analysis": analysis,
            "condition": condition,
            "D_um2_s": diffusivity,
            "removal_rate_s_inverse": removal_rate,
            "removal_length_um": lam,
            "response_fraction": response_fraction,
            "Khalf_nM": K_HALF_NM,
            "contour_cAMP_nM": threshold,
            "surface_cAMP_nM": concentration_nm(
                0.0, 0.0, diffusivity, removal_rate
            ),
            "axis_C20_nM": concentration_nm(
                0.0, PROBE_DEPTH_NM, diffusivity, removal_rate
            ),
            "width_at_20nm_nm": 2.0 * radius_20,
            "area_at_20nm_um2": np.pi * (radius_20 * 1e-3) ** 2,
            "max_depth_nm": max_depth,
            "max_depth_over_lambda": 0.0 if np.isinf(lam) else max_depth / (1000.0 * lam),
            "volume_um3": volume,
        }
    )
    for depth, radius in zip(depths, radii):
        contours.append(
            {
                "analysis": analysis,
                "condition": condition,
                "D_um2_s": diffusivity,
                "removal_rate_s_inverse": removal_rate,
                "response_fraction": response_fraction,
                "contour_cAMP_nM": threshold,
                "depth_nm": depth,
                "radius_nm": radius,
            }
        )
        if radius > 0.0:
            root_errors.append(
                abs(
                    concentration_nm(
                        radius, depth, diffusivity, removal_rate
                    )
                    / threshold
                    - 1.0
                )
            )


def main() -> None:
    DATA.mkdir(exist_ok=True)
    profiles: list[dict] = []
    contours: list[dict] = []
    summary: list[dict] = []
    binding_profiles: list[dict] = []
    independent_errors: list[float] = []
    root_errors: list[float] = []
    volume_errors: list[float] = []
    binding_residuals: list[float] = []

    profile_depths = np.unique(
        np.r_[0.0, PROBE_DEPTH_NM, np.geomspace(1.0, 12_000.0, 500)]
    )

    # Diffusivity series with uniform removal.
    for diffusivity in DIFFUSIVITIES:
        surface = concentration_nm(0.0, 0.0, diffusivity, REMOVAL_RATE)
        for depth in profile_depths:
            concentration = concentration_nm(
                0.0, float(depth), diffusivity, REMOVAL_RATE
            )
            profiles.append(
                {
                    "analysis": "diffusivity_series",
                    "condition": "uniform_removal",
                    "D_um2_s": diffusivity,
                    "removal_rate_s_inverse": REMOVAL_RATE,
                    "removal_length_um": removal_length_um(
                        diffusivity, REMOVAL_RATE
                    ),
                    "depth_nm": depth,
                    "free_cAMP_nM": concentration,
                    "normalized_to_surface": concentration / surface,
                    "activation_K100": concentration / (K_HALF_NM + concentration),
                }
            )

    # Mechanism comparison at the 20% response criterion for every D.
    for diffusivity in DIFFUSIVITIES:
        append_contour_case(
            analysis="mechanism_series",
            condition="no_removal",
            diffusivity=diffusivity,
            removal_rate=0.0,
            response_fraction=RESPONSE_LEVEL,
            contours=contours,
            summary=summary,
            root_errors=root_errors,
            volume_errors=volume_errors,
        )
        append_contour_case(
            analysis="mechanism_series",
            condition="uniform_removal",
            diffusivity=diffusivity,
            removal_rate=REMOVAL_RATE,
            response_fraction=RESPONSE_LEVEL,
            contours=contours,
            summary=summary,
            root_errors=root_errors,
            volume_errors=volume_errors,
        )

        # At local equilibrium the immobile buffer has zero net steady
        # reaction, so the free field and response contour are exactly the
        # uniform-removal solution at the same free-cAMP diffusivity.
        pde_summary = next(
            row
            for row in summary
            if row["analysis"] == "mechanism_series"
            and row["condition"] == "uniform_removal"
            and row["D_um2_s"] == diffusivity
        )
        summary.append(dict(pde_summary, condition="uniform_removal_buffer"))
        pde_contours = [
            row
            for row in contours
            if row["analysis"] == "mechanism_series"
            and row["condition"] == "uniform_removal"
            and row["D_um2_s"] == diffusivity
        ]
        contours.extend(
            [dict(row, condition="uniform_removal_buffer") for row in pde_contours]
        )

        for depth in profile_depths:
            free = concentration_nm(
                0.0, float(depth), diffusivity, REMOVAL_RATE
            )
            bound = BUFFER_TOTAL_NM * free / (BUFFER_KD_NM + free)
            net = (
                BUFFER_KON_NM_S * free * (BUFFER_TOTAL_NM - bound)
                - BUFFER_KOFF_S * bound
            )
            binding_residuals.append(abs(net))
            binding_profiles.append(
                {
                    "D_um2_s": diffusivity,
                    "depth_nm": depth,
                    "free_cAMP_nM": free,
                    "bound_buffer_nM": bound,
                    "net_binding_reaction_nM_s": net,
                }
            )

    # Independent source-centered integration for removal and no-removal cases.
    for diffusivity in DIFFUSIVITIES:
        for removal_rate in (0.0, REMOVAL_RATE):
            a = SOURCE_RADIUS_NM
            lam_nm = (
                np.inf
                if removal_rate == 0.0
                else 1000.0 * removal_length_um(diffusivity, removal_rate)
            )
            prefactor = (
                TOTAL_OUTPUT
                * NM_PER_MOLECULE_UM3
                * 1000.0
                / (2.0 * np.pi * np.pi * diffusivity * a * a)
            )
            for radius, depth in (
                (0.0, 20.0),
                (0.5 * a, 20.0),
                (a, 20.0),
                (2.0 * a, 80.0),
            ):
                def source_radius_integrand(source_radius: float) -> float:
                    def angular_integrand(angle: float) -> float:
                        distance = np.sqrt(
                            radius**2
                            + source_radius**2
                            - 2.0 * radius * source_radius * np.cos(angle)
                            + depth**2
                        )
                        screening = (
                            1.0
                            if np.isinf(lam_nm)
                            else np.exp(-distance / lam_nm)
                        )
                        return screening / distance

                    return source_radius * quad(
                        angular_integrand,
                        0.0,
                        2.0 * np.pi,
                        epsabs=1e-10,
                        epsrel=1e-9,
                    )[0]

                independent = prefactor * quad(
                    source_radius_integrand,
                    0.0,
                    a,
                    epsabs=1e-8,
                    epsrel=1e-9,
                )[0]
                reference = concentration_nm(
                    radius, depth, diffusivity, removal_rate
                )
                independent_errors.append(abs(independent / reference - 1.0))

    crossovers: list[dict] = []
    for first, second in zip(DIFFUSIVITIES[:-1], DIFFUSIVITIES[1:]):
        depth = brentq(
            lambda value: concentration_nm(0.0, value, first, REMOVAL_RATE)
            - concentration_nm(0.0, value, second, REMOVAL_RATE),
            100.0,
            20_000.0,
        )
        crossovers.append(
            {
                "D_first_um2_s": first,
                "D_second_um2_s": second,
                "crossover_depth_um": depth / 1000.0,
                "crossover_cAMP_nM": concentration_nm(
                    0.0, depth, first, REMOVAL_RATE
                ),
            }
        )

    save_csv("axial_profiles.csv", profiles)
    save_csv("contours.csv", contours)
    save_csv("response_regions.csv", summary)
    save_csv("buffer_binding_profile.csv", binding_profiles)
    save_csv("profile_crossovers.csv", crossovers)

    def metric(condition: str, d: float, name: str) -> float:
        return next(
            row[name]
            for row in summary
            if row["analysis"] == "mechanism_series"
            and row["condition"] == condition
            and row["D_um2_s"] == d
        )
    gates = {
        "independent_integral": max(independent_errors) < 1e-7,
        "contour_roots": max(root_errors) < 1e-8,
        "volume_convergence": max(volume_errors) < 1e-7,
        "activation_regions_contract_over_tested_D": all(
            metric(condition, d1, name) > metric(condition, d2, name)
            for condition in (
                "no_removal",
                "uniform_removal",
                "uniform_removal_buffer",
            )
            for name in ("max_depth_nm", "area_at_20nm_um2", "volume_um3")
            for d1, d2 in zip(DIFFUSIVITIES[:-1], DIFFUSIVITIES[1:])
        ),
        "uniform_removal_contracts_low_response_region": all(
            metric("uniform_removal", diffusivity, name)
            < metric("no_removal", diffusivity, name)
            for diffusivity in DIFFUSIVITIES
            for name in ("max_depth_nm", "area_at_20nm_um2", "volume_um3")
        ),
        "stationary_buffer_contours_equal_removal": all(
            metric("uniform_removal_buffer", diffusivity, name)
            == metric("uniform_removal", diffusivity, name)
            for diffusivity in DIFFUSIVITIES
            for name in ("max_depth_nm", "area_at_20nm_um2", "volume_um3")
        ),
        "steady_buffer_net_reaction": max(binding_residuals) < 1e-8,
        "distal_crossovers_below_low_response_threshold": all(
            row["crossover_cAMP_nM"] < response_threshold_nm(RESPONSE_LEVEL)
            for row in crossovers
        ),
    }
    gates = {name: bool(value) for name, value in gates.items()}
    verification = {
        "all_gates_pass": all(gates.values()),
        "gates": gates,
        "maximum_independent_relative_error": max(independent_errors),
        "maximum_contour_relative_residual": max(root_errors),
        "maximum_relative_volume_change_129_to_257": max(volume_errors),
        "maximum_buffer_net_reaction_nM_s": max(binding_residuals),
        "buffer_profile_equality": (
            "Analytical stationary identity: local equilibrium makes net buffer "
            "reaction zero, so the free-cAMP PDE and contour equal the uniform-removal solution."
        ),
    }
    (DATA / "verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )
    parameters = {
        "active_AC_count": AC_COUNT,
        "per_AC_rate_s_inverse": RATE_PER_AC,
        "total_output_molecules_s": TOTAL_OUTPUT,
        "source_radius_nm": SOURCE_RADIUS_NM,
        "D_um2_s": DIFFUSIVITIES,
        "removal_rate_s_inverse": REMOVAL_RATE,
        "removal_lengths_um": {
            str(int(diffusivity)): removal_length_um(
                diffusivity, REMOVAL_RATE
            )
            for diffusivity in DIFFUSIVITIES
        },
        "buffer_total_nM": BUFFER_TOTAL_NM,
        "buffer_Kd_nM": BUFFER_KD_NM,
        "buffer_koff_s_inverse": BUFFER_KOFF_S,
        "buffer_kon_nM_inverse_s_inverse": BUFFER_KON_NM_S,
        "response_law": "A(C)=C/(K_half+C)",
        "Khalf_nM": K_HALF_NM,
        "response_fractions": (RESPONSE_LEVEL,),
        "probe_depth_nm": PROBE_DEPTH_NM,
        "background_nM": 0.0,
        "geometry": "Uniform disk on reflecting plane; unbounded 3D half-space",
        "state": "steady",
        "removal_substrate": "free cAMP",
        "fine_contour_nodes": 257,
        "coarse_contour_nodes": 129,
    }
    (DATA / "parameters.json").write_text(
        json.dumps(parameters, indent=2), encoding="utf-8"
    )

    if not verification["all_gates_pass"]:
        raise RuntimeError(json.dumps(verification, indent=2))
    report = {
        "verification": verification,
        "response_regions": summary,
        "profile_crossovers": crossovers,
    }
    (ROOT / "calculation_log.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
