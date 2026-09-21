#!/usr/bin/env python3
"""Fit and merge one reproducible NB-HMM output tree for every sweep k."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", type=Path, default=ROOT / "observations.csv")
    parser.add_argument("--metadata", type=Path, default=ROOT / "metadata.csv")
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "analysis_outputs" / "k_sweep_results")
    parser.add_argument("--hmm-executable", type=Path, default=ROOT / "ivsa_hmm_forward")
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--tol", type=float, default=0.001)
    args = parser.parse_args()

    sweep_path = args.output_root.parent / "k_sweep_results.csv"
    sweep = pd.read_csv(sweep_path)
    expected_k = sweep["k"].astype(int).tolist()
    args.output_root.mkdir(parents=True, exist_ok=True)

    for k in expected_k:
        k_dir = args.output_root / f"k_{k:02d}"
        k_dir.mkdir(parents=True, exist_ok=True)
        prefix = k_dir / "hmm_results"
        command = [
            str(args.hmm_executable),
            str(args.observations),
            str(prefix),
            "-k", str(k),
            "--train",
            "--posteriors",
            "--viterbi",
            "--max-iters", str(args.max_iters),
            "--tol", str(args.tol),
            "--restarts", str(args.restarts),
            "--seed", str(args.seed),
        ]
        print(f"Fitting k={k}: {' '.join(command)}")
        subprocess.run(command, cwd=ROOT, check=True)

        merge_command = [
            "python3",
            str(ROOT / "generate_figures.py"),
            str(args.observations),
            str(args.metadata),
            str(prefix),
            str(k_dir),
            "--params", f"{prefix}_bw_final_params.csv",
            "--merge-only",
        ]
        subprocess.run(merge_command, cwd=ROOT, check=True)

    print(f"Generated {len(expected_k)} per-k output directories under {args.output_root}")


if __name__ == "__main__":
    run()
