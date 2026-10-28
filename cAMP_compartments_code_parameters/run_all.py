#!/usr/bin/env python3
"""Rebuild selected manuscript analyses and publication figures."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent

COMMANDS = {
    "1": ("figures/figure_1", ("run_diffusivity.py", "make_figure.py")),
    "2": ("figures/figure_2", ("run_removal.py", "make_figure.py")),
    "3": ("figures/figure_3", ("recompute_original.py", "verify_results.py", "make_figure.py")),
    "4": ("figures/figure_4", ("prepare_data.py", "make_figure.py")),
    "5": ("figures/figure_5", ("calculate.py", "make_figure.py")),
    "6": ("figures/figure_6", ("calculate.py", "make_figure.py")),
    "7": ("figures/figure_7", ("calculate.py", "make_figure.py")),
    "s1": ("supplementary/figure_s1_pde_mm", ("calculate_and_plot.py",)),
    "s2": ("supplementary/figure_s2_removal_buffer", ("calculate.py", "make_figure.py")),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Rebuild all analyses.")
    group.add_argument("--items", nargs="+", choices=COMMANDS, help="Items to rebuild.")
    args = parser.parse_args()

    selected = list(COMMANDS) if args.all else args.items
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")

    for item in selected:
        directory, scripts = COMMANDS[item]
        workdir = ROOT / directory
        print(f"\n[{item}] {directory}", flush=True)
        for script in scripts:
            print(f"  {script}", flush=True)
            subprocess.run([sys.executable, script], cwd=workdir, env=env, check=True)

    print("\nRequested rebuilds completed.")


if __name__ == "__main__":
    main()

