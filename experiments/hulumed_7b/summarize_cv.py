#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate non-overlapping test-fold predictions into patient-level OOF metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
BASELINE_DIR = REPO_ROOT / "experiments" / "qwen35_baseline"
sys.path.insert(0, str(BASELINE_DIR))

from drive_sync import require_drive_mount, write_json  # noqa: E402
from metrics import classification_metrics, evidence_metrics, report_metrics  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize Hulu-Med five-fold out-of-fold predictions.")
    parser.add_argument(
        "--drive-experiment-root",
        type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/hulumed_7b"),
    )
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id-prefix", default="hulumed_7b_bf16_lora_r64_dual_image_v1")
    parser.add_argument("--expected-cases", type=int, default=392)
    parser.add_argument("--allow-case-count-mismatch", action="store_true")
    return parser.parse_args()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    args = parse_args()
    if not args.folds or any(fold not in range(5) for fold in args.folds):
        raise ValueError("--folds must contain one or more values in 0..4.")
    if len(set(args.folds)) != len(args.folds):
        raise ValueError("--folds contains duplicates.")

    require_drive_mount(args.drive_experiment_root)
    all_rows: list[dict[str, Any]] = []
    fold_summaries: dict[str, Any] = {}
    seen_case_ids: set[str] = set()
    patient_to_fold: dict[str, int] = {}

    for fold in args.folds:
        run_id = f"{args.run_id_prefix}_seed{args.seed}_fold{fold}"
        evaluation_dir = args.drive_experiment_root / run_id / "evaluation_test_test_v1"
        status_path = evaluation_dir / "status.json"
        predictions_path = evaluation_dir / "predictions.jsonl"
        summary_path = evaluation_dir / "summary.json"
        if not status_path.is_file() or json.loads(status_path.read_text(encoding="utf-8")).get("status") != "completed":
            raise RuntimeError(f"Fold {fold} test evaluation is not complete: {evaluation_dir}")
        if not predictions_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(f"Fold {fold} evaluation outputs are incomplete: {evaluation_dir}")

        rows = _read_jsonl(predictions_path)
        for row in rows:
            case_id = str(row["case_id"])
            if case_id in seen_case_ids:
                raise RuntimeError(
                    f"Case {case_id} appears in more than one test fold. "
                    "The folds do not form a non-overlapping OOF partition."
                )
            seen_case_ids.add(case_id)

            patient_id = str(row["patient_id"])
            previous_fold = patient_to_fold.get(patient_id)
            if previous_fold is not None and previous_fold != fold:
                raise RuntimeError(
                    f"Patient {patient_id} appears in test predictions from folds "
                    f"{previous_fold} and {fold}; patient-level OOF isolation was violated."
                )
            patient_to_fold[patient_id] = fold
            row["test_fold"] = fold
            all_rows.append(row)

        fold_summaries[str(fold)] = json.loads(summary_path.read_text(encoding="utf-8"))

    if len(all_rows) != len(seen_case_ids):
        raise RuntimeError("Duplicate case IDs were found in the OOF aggregation.")
    if len(all_rows) != args.expected_cases and not args.allow_case_count_mismatch:
        raise RuntimeError(
            f"Expected {args.expected_cases} unique OOF test cases, found {len(all_rows)}. "
            "Do not report this as a complete five-fold OOF result."
        )

    y_true = [row["true_label"] for row in all_rows]
    joint_pred = [row["joint_prediction"] for row in all_rows]
    report_refs = [row["report_reference"] for row in all_rows]
    report_preds = [row["report_prediction"] for row in all_rows]
    evidence_refs = [row["evidence_reference"] for row in all_rows]
    evidence_preds = [row["evidence_prediction"] for row in all_rows]
    json_parse_count = sum(bool(row["joint_json_parse_success"]) for row in all_rows)

    classification = classification_metrics(y_true, joint_pred)
    classification["prediction_source"] = "joint_json.tumor_subtype"
    report_generation = report_metrics(report_refs, report_preds)
    report_generation.update({
        "joint_json_parse_count": json_parse_count,
        "joint_json_parse_rate": json_parse_count / len(all_rows) if all_rows else None,
        "joint_label_accuracy": classification["accuracy"],
        "split": "test_oof",
    })
    evidence = evidence_metrics(evidence_refs, evidence_preds)

    summary = {
        "model_id": "ZJU-AI4H/Hulu-Med-7B",
        "run_id_prefix": args.run_id_prefix,
        "seed": args.seed,
        "folds": args.folds,
        "evaluation_split": "test_oof",
        "precision": "bfloat16",
        "finetune_mode": "bf16_lora",
        "evaluation_protocol": "joint_only_v1",
        "unique_oof_case_count": len(all_rows),
        "is_complete_392_case_oof": len(all_rows) == 392,
        "classification": classification,
        "report_generation": report_generation,
        "evidence_summary": evidence,
        "fold_summaries": fold_summaries,
    }

    output_base = args.drive_experiment_root / f"{args.run_id_prefix}_seed{args.seed}_oof"
    output_base.mkdir(parents=True, exist_ok=True)
    predictions_path = output_base / "oof_predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    write_json(output_base / "classification_metrics.json", classification)
    write_json(output_base / "report_metrics.json", report_generation)
    write_json(output_base / "evidence_metrics.json", evidence)
    write_json(output_base / "oof_summary.json", summary)

    print(json.dumps({
        "unique_oof_case_count": len(all_rows),
        "classification_macro_f1": classification["macro_f1"],
        "classification_accuracy": classification["accuracy"],
        "classification_balanced_accuracy": classification["balanced_accuracy"],
        "joint_json_parse_rate": report_generation["joint_json_parse_rate"],
        "report_char_rouge_l": report_generation["char_rouge_l_mean"],
        "evidence_exact_match_rate": evidence["exact_match_rate"],
        "evidence_micro_field_accuracy": evidence["micro_field_accuracy"],
        "summary_path": str(output_base / "oof_summary.json"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
