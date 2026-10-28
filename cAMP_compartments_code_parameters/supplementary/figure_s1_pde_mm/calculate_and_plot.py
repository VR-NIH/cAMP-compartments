#!/usr/bin/env python3
"""Compare Michaelis–Menten and first-order removal at matched mean free cAMP."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from model_source.fv_sphere import Config, SphereFV


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
DATA.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

NR, NT = 80, 160
R_UM, A_UM, D_UM2_S = 10.0, 0.268, 100.0
NUMBER_DENSITY_TO_NM = 1.660539067
DEPTHS_UM = np.unique(np.r_[0.02, np.geomspace(0.025, 5.0, 100), 2.0])
KM_NM = (500.0, 2000.0, 5000.0)
REGIMES = ((1.0, 10_000.0), (30.0, 300_000.0))


def mm_solution(model: SphereFV, k: float, km_nm: float, target_mean: float, start: np.ndarray):
    volume = model.volumes.ravel()
    operator = model.stiffness()
    forcing = model.source.ravel() * NUMBER_DENSITY_TO_NM

    def solve_at(vmax: float) -> np.ndarray:
        concentration = np.maximum(start, 1e-12).copy()
        for _ in range(35):
            residual = operator @ concentration + volume * vmax * concentration / (km_nm + concentration) - forcing
            if np.linalg.norm(residual) < 2e-9 * max(1.0, np.linalg.norm(forcing)):
                return concentration
            jacobian = operator + diags(
                volume * vmax * km_nm / (km_nm + concentration) ** 2,
                format="csc",
            )
            shift = spsolve(jacobian, residual)
            alpha = 1.0
            while np.min(concentration - alpha * shift) <= 0:
                alpha *= 0.5
                if alpha < 1e-10:
                    raise ArithmeticError("No positive Michaelis–Menten Newton step")
            concentration -= alpha * shift
        raise ArithmeticError("Michaelis–Menten Newton solve did not converge")

    def objective(vmax: float) -> float:
        concentration = solve_at(vmax)
        return np.dot(concentration, volume) / model.volume - target_mean

    lower = 0.15 * k * km_nm
    upper = max(k * km_nm * 8.0, 2.0 * k * (km_nm + np.max(start)))
    while objective(lower) < 0:
        lower *= 0.5
    while objective(upper) > 0:
        upper *= 2.0
    vmax = brentq(objective, lower, upper, xtol=1e-8, rtol=5e-9)
    field = solve_at(vmax)
    residual = np.linalg.norm(
        operator @ field + volume * vmax * field / (km_nm + field) - forcing
    ) / np.linalg.norm(forcing)
    mean_error = abs(np.dot(field, volume) / model.volume - target_mean)
    if residual >= 2e-9 or mean_error >= 2e-6:
        raise AssertionError("Stationary Michaelis–Menten verification failed")
    return field, vmax, residual, mean_error


def main() -> None:
    rows: list[dict[str, object]] = []
    checks: list[dict[str, float]] = []
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), layout="constrained")

    for axis, (k, output) in zip(axes, REGIMES):
        model = SphereFV(Config(R=R_UM, a=A_UM, D=D_UM2_S, Q=output, Nr=NR, Nt=NT))
        volume = model.volumes.ravel()
        forcing = model.source.ravel() * NUMBER_DENSITY_TO_NM
        reference = spsolve(model.stiffness() + diags(k * volume, format="csc"), forcing)
        mean = float(np.dot(reference, volume) / model.volume)
        reference_profile = model.axis_from_field(reference.reshape(NR, NT), DEPTHS_UM)
        axis.plot(DEPTHS_UM, reference_profile, color="#202c39", lw=2.8, label="First-order reference")
        for depth, concentration in zip(DEPTHS_UM, reference_profile):
            rows.append({
                "k_first_order_s_inv": k, "Q_molecules_per_s": output,
                "D_um2_per_s": D_UM2_S, "depth_um": float(depth),
                "model": "first_order", "Km_nM": "", "Vmax_nM_per_s": "",
                "free_cAMP_nM": float(concentration), "mean_free_nM": mean,
            })

        for km, color in zip(KM_NM, ("#d3524a", "#e7a042", "#397caa")):
            field, vmax, residual, mean_error = mm_solution(model, k, km, mean, reference)
            profile = model.axis_from_field(field.reshape(NR, NT), DEPTHS_UM)
            axis.plot(DEPTHS_UM, profile, lw=1.9, color=color, label=f"MM, $K_m$ = {km:g} nM")
            checks.append({
                "k_first_order_s_inv": k, "Q_molecules_per_s": output,
                "Km_nM": km, "Vmax_nM_per_s": float(vmax),
                "matched_mean_free_nM": mean, "relative_residual": float(residual),
                "absolute_mean_error_nM": float(mean_error),
            })
            for depth, concentration in zip(DEPTHS_UM, profile):
                rows.append({
                    "k_first_order_s_inv": k, "Q_molecules_per_s": output,
                    "D_um2_per_s": D_UM2_S, "depth_um": float(depth),
                    "model": "Michaelis_Menten", "Km_nM": km,
                    "Vmax_nM_per_s": float(vmax), "free_cAMP_nM": float(concentration),
                    "mean_free_nM": mean,
                })

        axis.set(
            xscale="log", yscale="log", xlim=(0.02, 5.0),
            xlabel="Depth below source (µm)", ylabel="Free cAMP (nM)",
            title=f"k = {k:g} s$^{{-1}}$; Q = {output:,.0f} molecules s$^{{-1}}$",
        )
        axis.grid(alpha=0.18, which="both")
        axis.text(
            0.04, 0.07, f"Mean = {mean:.2f} nM for every curve",
            transform=axis.transAxes, fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )

    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Saturable removal at matched mean free cAMP", fontsize=13)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(FIGURES / f"PDE_MM_profiles.{extension}", dpi=220)
    plt.close(fig)

    with (DATA / "profiles.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "status": "PASS",
        "parameters": {
            "cell_radius_um": R_UM, "source_radius_um": A_UM,
            "diffusivity_um2_per_s": D_UM2_S, "grid": [NR, NT],
            "michaelis_constants_nM": KM_NM, "regimes": REGIMES,
        },
        "checks": checks,
    }
    (DATA / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Supplementary PDE Michaelis–Menten calculation: PASS")


if __name__ == "__main__":
    main()

