#!/usr/bin/env python3
"""Build the five-panel Fig. 7 publication figure."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

COLORS = {50.0: "#0072B2", 100.0: "#009E73", 300.0: "#D55E00"}
LINESTYLES = {50.0: "-", 100.0: "--", 300.0: ":"}

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def add_source(axis) -> None:
    axis.plot(
        [-0.134164, 0.134164],
        [0.0, 0.0],
        color="black",
        linewidth=3.0,
        solid_capstyle="butt",
        clip_on=False,
    )
    axis.axhline(0.02, color="0.65", linestyle=":", linewidth=0.65)


def plot_symmetric_contour(axis, group, **kwargs) -> None:
    radius_um = group.radius_nm.to_numpy() / 1000.0
    depth_um = group.depth_nm.to_numpy() / 1000.0
    axis.plot(radius_um, depth_um, **kwargs)
    axis.plot(-radius_um, depth_um, **kwargs)


def main() -> None:
    profiles = pd.read_csv(DATA / "axial_profiles.csv")
    contours = pd.read_csv(DATA / "contours.csv")

    fig = plt.figure(figsize=(7.4, 5.25))
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=(0.92, 1.08),
        left=0.075,
        right=0.985,
        bottom=0.145,
        top=0.95,
        hspace=0.44,
    )
    top = outer[0].subgridspec(1, 2, wspace=0.34)
    bottom = outer[1].subgridspec(1, 3, wspace=0.40)
    axes = [
        fig.add_subplot(top[0, 0]),
        fig.add_subplot(top[0, 1]),
        fig.add_subplot(bottom[0, 0]),
        fig.add_subplot(bottom[0, 1]),
        fig.add_subplot(bottom[0, 2]),
    ]

    absolute, normalized, no_removal_axis, removal_axis, buffer_axis = axes

    for diffusivity in COLORS:
        group = profiles[
            (profiles.analysis == "diffusivity_series")
            & (profiles.D_um2_s == diffusivity)
        ]
        common = dict(
            color=COLORS[diffusivity],
            linestyle=LINESTYLES[diffusivity],
            linewidth=1.55,
        )
        absolute.plot(group.depth_nm / 1000.0, group.free_cAMP_nM, **common)
        normalized.plot(
            group.depth_nm / 1000.0, group.normalized_to_surface, **common
        )

    absolute.axhline(25.0, color="0.55", linestyle="-.", linewidth=0.75)
    absolute.text(
        9.75,
        27.0,
        "20% activation",
        ha="right",
        va="bottom",
        color="0.4",
        fontsize=7,
    )
    absolute.set(
        xlim=(0.0, 10.0),
        ylim=(0.04, 1100.0),
        yscale="log",
        xlabel="Depth below source center (µm)",
        ylabel="Free cAMP (nM)",
        title="Absolute exposure with removal",
    )
    normalized.set(
        xlim=(0.0, 10.0),
        ylim=(1e-4, 1.15),
        yscale="log",
        xlabel="Depth below source center (µm)",
        ylabel="cAMP relative to source surface",
        title="Relative spread with removal",
    )

    for axis, condition, title in (
        (no_removal_axis, "no_removal", "No removal"),
        (removal_axis, "uniform_removal", "Uniform removal"),
        (
            buffer_axis,
            "uniform_removal_buffer",
            "Uniform removal + buffer",
        ),
    ):
        for diffusivity in COLORS:
            group = contours[
                (contours.analysis == "mechanism_series")
                & (contours.condition == condition)
                & (contours.D_um2_s == diffusivity)
                & (contours.response_fraction == 0.2)
            ]
            plot_symmetric_contour(
                axis,
                group,
                color=COLORS[diffusivity],
                linestyle=LINESTYLES[diffusivity],
                linewidth=1.55,
            )
        add_source(axis)
        axis.set(
            xlim=(-2.25, 2.25),
            ylim=(2.25, 0.0),
            xlabel="Lateral position (µm)",
            ylabel="Depth (µm)",
            title=title,
        )
        axis.set_aspect("equal")
    buffer_axis.text(
        0.0,
        2.03,
        "Stationary contours equal panel D",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="0.35",
    )

    for index, (label, axis) in enumerate(zip("ABCDE", axes)):
        axis.text(
            -0.12 if index < 2 else -0.16,
            1.06 if index < 2 else 1.07,
            label,
            transform=axis.transAxes,
            fontsize=11,
            fontweight="bold",
        )
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=3, labelsize=7)

    diffusivity_handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[diffusivity],
            linestyle=LINESTYLES[diffusivity],
            linewidth=1.8,
            label=f"D = {int(diffusivity)} µm²/s",
        )
        for diffusivity in COLORS
    ]
    fig.legend(
        handles=diffusivity_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.055),
        columnspacing=1.2,
        handlelength=2.9,
    )

    FIGURES.mkdir(exist_ok=True)
    stem = FIGURES / "Figure7_transport_and_functional_localization"
    for extension in ("png", "pdf", "svg", "eps"):
        fig.savefig(
            stem.with_suffix(f".{extension}"),
            dpi=400,
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
