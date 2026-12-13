#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Sequentially run the five frozen folds: train, evaluate test, then summarize OOF."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Run Hulu-Med five-fold BF16 LoRA experiments.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/drive/MyDrive/data/Hulu-Med-7B"))
    parser.add_argument("--manifest", type=Path, default=Path("/content/mciai_dataset/manifest.csv"))
    parser.add_argument("--splits", type=Path, default=Path("/content/mciai_dataset/splits.json"))
    parser.add_argument(
        "--drive-experiment-root",
        type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/hulumed_7b"),
    )
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run-id-prefix",
        default="hulumed_7b_bf16_lora_r64_dual_image_v1",
    )
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    return parser.parse_args()


def _run(command: list[str]) -> None:
    print("\n[Run]", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    args = parse_args()
    if any(fold not in range(5) for fold in args.folds):
        raise ValueError("--folds must contain values in 0..4.")
    if len(set(args.folds)) != len(args.folds):
        raise ValueError("--folds contains duplicates.")

    for fold in args.folds:
        run_id = f"{args.run_id_prefix}_seed{args.seed}_fold{fold}"
        drive_run = args.drive_experiment_root / run_id
        status_path = drive_run / "_RUN_STATUS.json"
        status = None
        if status_path.is_file():
            status = json.loads(status_path.read_text(encoding="utf-8")).get("status")

        if status != "training_completed":
            train_command = [
                sys.executable, str(EXPERIMENT_DIR / "train.py"),
                "--model-dir", str(args.model_dir),
                "--manifest", str(args.manifest),
                "--splits", str(args.splits),
                "--drive-experiment-root", str(args.drive_experiment_root),
                "--run-id", run_id,
                "--fold", str(fold),
                "--seed", str(args.seed),
            ]
            _run(train_command)
        else:
            print(f"[Skip train] Fold {fold} already has a completed training run: {run_id}", flush=True)

        if args.skip_evaluation:
            continue

        evaluation_dir = drive_run / "evaluation_test_test_v1"
        evaluation_status = None
        status_file = evaluation_dir / "status.json"
        if status_file.is_file():
            evaluation_status = json.loads(status_file.read_text(encoding="utf-8")).get("status")
        if evaluation_status == "completed":
            print(f"[Skip evaluation] Fold {fold} test evaluation already completed.", flush=True)
            continue
        if evaluation_dir.exists() and any(evaluation_dir.iterdir()):
            raise RuntimeError(
                f"Fold {fold} has an incomplete or conflicting evaluation directory: {evaluation_dir}. "
                "Use a new evaluation tag after inspecting the partial files."
            )

        evaluate_command = [
            sys.executable, str(EXPERIMENT_DIR / "evaluate.py"),
            "--model-dir", str(args.model_dir),
            "--manifest", str(args.manifest),
            "--splits", str(args.splits),
            "--drive-experiment-root", str(args.drive_experiment_root),
            "--run-id", run_id,
            "--fold", str(fold),
            "--seed", str(args.seed),
            "--split", "test",
            "--tag", "test_v1",
        ]
        _run(evaluate_command)

    if not args.skip_evaluation and not args.skip_summary:
        summary_command = [
            sys.executable, str(EXPERIMENT_DIR / "summarize_cv.py"),
            "--drive-experiment-root", str(args.drive_experiment_root),
            "--folds", *[str(fold) for fold in args.folds],
            "--seed", str(args.seed),
            "--run-id-prefix", args.run_id_prefix,
        ]
        _run(summary_command)


if __name__ == "__main__":
    main()
