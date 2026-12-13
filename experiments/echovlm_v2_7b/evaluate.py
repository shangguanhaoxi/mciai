#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate an EchoVLM V2 LoRA adapter with the shared MCIAI dual-image protocol."""

from __future__ import annotations
import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]
ECHO_DIR = Path(__file__).resolve().parent
BASELINE_DIR = REPO_ROOT / "experiments" / "qwen35_baseline"
# Keep this experiment directory first so its model_utils.py is not shadowed by Qwen3.5. 
for _path in (str(ECHO_DIR), str(BASELINE_DIR)):
    if _path in sys.path:
        sys.path.remove(_path)
sys.path.insert(0, str(BASELINE_DIR))
sys.path.insert(0, str(ECHO_DIR))

import data_pipeline as baseline_data_pipeline
from transformers_compat import apply_echovlm_chat_template
# Patch before importing joint_parallel, which imports this helper by name.
baseline_data_pipeline.apply_chat_template = apply_echovlm_chat_template
from data_pipeline import LABELS, LABEL_TO_ID, evidence_payload
from dual_image_io import INPUT_PROTOCOL
from drive_sync import flush_and_unmount_drive, require_drive_mount, write_json
from joint_parallel import JointEngine, atomic_json, digest
from data_access import load_fold_records, load_manifest_records
from model_utils import load_echovlm_model

MODEL_ID = "chaoyinshe/EchoVLM_V2_lingshu_base_7b_instruct_preview"
MIN_PIXELS = 64 * 28 * 28
MAX_PIXELS = 256 * 28 * 28


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EchoVLM V2 LoRA.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/drive/MyDrive/data/echovlm_v2_7b"))
    parser.add_argument("--manifest", type=Path, default=Path("/content/mciai_dataset/manifest.csv"))
    parser.add_argument("--splits", type=Path, default=Path("/content/mciai_dataset/splits.json"))
    parser.add_argument("--drive-experiment-root", type=Path, default=Path("/content/drive/MyDrive/data/experiments/echovlm_v2_7b"))
    parser.add_argument("--run-id", type=str, default="echovlm_v2_7b_bf16_lora_r64_dual_image_v1_seed42_fold0")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--tag", default="evaluation_joint_v1")
    parser.add_argument("--max-new-tokens-joint", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--keep-drive-mounted", action="store_true")
    return parser.parse_args()


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = str(text or "").strip()
    fence = chr(96) * 3
    text = re.sub(r"^" + fence + r"(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*" + fence + r"$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def rouge_l_char(reference: str, prediction: str) -> float:
    ref = re.sub(r"\s+", "", str(reference or ""))
    pred = re.sub(r"\s+", "", str(prediction or ""))
    if not ref or not pred:
        return 0.0
    previous = [0] * (len(pred) + 1)
    for char in ref:
        current = [0]
        for j, pred_char in enumerate(pred, start=1):
            current.append(previous[j - 1] + 1 if char == pred_char else max(previous[j], current[-1]))
        previous = current
    lcs = previous[-1]
    precision, recall = lcs / len(pred), lcs / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def flatten_evidence(payload: dict[str, Any]) -> dict[str, Any]:
    cdfi = payload.get("cdfi_flow") or {}
    return {
        "echo_level": payload.get("echo_level"),
        "boundary": payload.get("boundary"),
        "shape": payload.get("shape"),
        "internal_homogeneity": payload.get("internal_homogeneity"),
        "cystic_anechoic": payload.get("cystic_anechoic"),
        "calcification_hyperechoic": payload.get("calcification_hyperechoic"),
        "posterior_echo": payload.get("posterior_echo"),
        "cdfi_flow.present": cdfi.get("present"),
        "cdfi_flow.distribution": cdfi.get("distribution"),
        "cdfi_flow.richness_and_pattern": cdfi.get("richness_and_pattern"),
    }


def classification_metrics(records: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [str(row["subtype"]) for row in records]
    y_pred = [str(row["predicted_label"]) for row in predictions]
    codes = [item["code"] for item in LABELS]
    matrix_labels = codes + ["INVALID"]
    report = classification_report(y_true, y_pred, labels=codes, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=matrix_labels)

    valid_pairs = [(true, pred) for true, pred in zip(y_true, y_pred) if pred in codes]
    malignant_codes = {"ACC", "MEC"}
    binary_true = [int(true in malignant_codes) for true, _ in valid_pairs]
    binary_pred = [int(pred in malignant_codes) for _, pred in valid_pairs]
    if binary_true:
        tn, fp, fn, tp = confusion_matrix(binary_true, binary_pred, labels=[0, 1]).ravel()
        sensitivity = float(tp / (tp + fn)) if tp + fn else None
        specificity = float(tn / (tn + fp)) if tn + fp else None
    else:
        sensitivity = specificity = None

    return {
        "case_count": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=codes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=codes, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "invalid_prediction_count": int(sum(label == "INVALID" for label in y_pred)),
        "labels": matrix_labels,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "malignancy_binary": {
            "valid_prediction_count": len(valid_pairs),
            "malignant_recall_sensitivity": sensitivity,
            "specificity": specificity,
            "benign_labels": ["PA", "Warthin", "BCA"],
            "malignant_labels": ["MEC", "ACC"],
            "note": "Binary metrics are computed on valid five-class predictions only.",
        },
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("EchoVLM evaluation requires a BF16-capable CUDA GPU.")
    if args.fold not in range(5) or args.limit < 0 or args.batch_size < 1 or args.workers < 1:
        raise ValueError("Invalid fold, limit, batch-size or workers.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id) or not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        raise ValueError("run-id and tag must contain only letters, numbers, '_' or '-'.")

    require_drive_mount(args.drive_experiment_root)
    drive_run = args.drive_experiment_root / args.run_id
    require_drive_mount(drive_run)
    run_config_path = drive_run / "metadata" / "run_config.json"
    if not run_config_path.is_file():
        raise FileNotFoundError(f"Training metadata not found: {run_config_path}")
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    if run_config.get("input_protocol") != INPUT_PROTOCOL or run_config.get("model_id") != MODEL_ID:
        raise RuntimeError("Saved run metadata does not match EchoVLM V2 and the current dual-image protocol.")

    adapter_path = args.adapter_path or (drive_run / "final_adapter")
    if not adapter_path.is_dir() or not (adapter_path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"LoRA Adapter not found or incomplete: {adapter_path}")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"EchoVLM base model directory not found: {args.model_dir}")

    records = load_manifest_records(args.manifest)
    train_records, validation_records, test_records = load_fold_records(records, args.splits, args.fold)
    split_records = {"train": train_records, "validation": validation_records, "test": test_records}
    eval_records = split_records[args.split]
    if args.limit:
        eval_records = eval_records[:args.limit]
    if not eval_records:
        raise RuntimeError(f"The {args.split} split is empty.")

    eval_dir_name = args.tag if args.split == "test" else f"{args.tag}_{args.split}"
    output = drive_run / eval_dir_name
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "run_id": args.run_id, "model_id": MODEL_ID, "fold": args.fold,
        "split": args.split, "seed": args.seed, "limit": args.limit,
        "workers": args.workers, "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens_joint,
        "adapter_sha": digest(adapter_path / "adapter_model.safetensors"),
        "adapter_config_sha": digest(adapter_path / "adapter_config.json"),
        "manifest_sha": digest(args.manifest), "splits_sha": digest(args.splits),
        "model_config_sha": digest(args.model_dir / "config.json"),
        "input_protocol": INPUT_PROTOCOL,
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise RuntimeError("Evaluation cache protocol mismatch; choose a new --tag.")
    atomic_json(protocol_path, protocol)
    atomic_json(output / "status.json", {"status": "running", "case_count": len(eval_records)})

    print(f"[Data] fold={args.fold} split={args.split} cases={len(eval_records)}")
    processor_source = adapter_path if (adapter_path / "preprocessor_config.json").is_file() else args.model_dir
    processor = AutoProcessor.from_pretrained(
        str(processor_source), local_files_only=True,
        min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
    )
    model = load_echovlm_model(args.model_dir, training=False, force_gpu=True)
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()
    model.config.use_cache = True
    print(f"[GPU] {torch.cuda.get_device_name(0)} allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    engine = JointEngine(
        model, processor, args.max_new_tokens_joint,
        workers=args.workers, batch_size=args.batch_size,
    )
    try:
        if args.batch_size > 1 and len(validation_records) > 1:
            engine.parity(validation_records[:min(5, len(validation_records))], output / "batch_parity.json")
        raw_outputs = engine.run(eval_records, output / "raw_cache", progress_prefix="EchoVLM evaluation")
    finally:
        engine.close()

    joint_predictions: list[dict[str, Any]] = []
    report_scores: list[float] = []
    evidence_correct: dict[str, int] = {}
    evidence_total: dict[str, int] = {}
    evidence_parsed = 0
    evidence_exact = 0
    evidence_case_total = 0
    json_parse_count = 0

    for record, raw in zip(eval_records, raw_outputs):
        parsed = extract_json_object(raw) or {}
        json_parse_count += int(bool(parsed))
        predicted_report = str(parsed.get("ultrasound_report", "") or "").strip()
        label = parsed.get("tumor_subtype")
        predicted_label = label if isinstance(label, str) and label in LABEL_TO_ID else "INVALID"
        predicted_evidence = parsed.get("evidence_summary")
        true_evidence = evidence_payload(record["slots"])
        true_flat = flatten_evidence(true_evidence)
        pred_flat = flatten_evidence(predicted_evidence) if isinstance(predicted_evidence, dict) else {}

        if isinstance(predicted_evidence, dict):
            evidence_parsed += 1
        observed_fields = {
            key: value for key, value in true_flat.items()
            if value is not None and not (isinstance(value, str) and value.strip() == "未提及")
        }
        if observed_fields:
            evidence_case_total += 1
        for key, true_value in observed_fields.items():
            # Count every observed reference field, including a missing/invalid model field as incorrect.
            evidence_total[key] = evidence_total.get(key, 0) + 1
            if isinstance(predicted_evidence, dict) and key in pred_flat and json.dumps(
                pred_flat[key], ensure_ascii=False, sort_keys=True
            ) == json.dumps(true_value, ensure_ascii=False, sort_keys=True):
                evidence_correct[key] = evidence_correct.get(key, 0) + 1
        if observed_fields and isinstance(predicted_evidence, dict) and all(
            key in pred_flat and json.dumps(pred_flat[key], ensure_ascii=False, sort_keys=True) == json.dumps(
                value, ensure_ascii=False, sort_keys=True
            )
            for key, value in observed_fields.items()
        ):
            evidence_exact += 1

        score = rouge_l_char(record["report_text"], predicted_report)
        report_scores.append(score)
        joint_predictions.append({
            "case_id": record["case_id"], "patient_id": record["patient_id"],
            "true_label": record["subtype"], "joint_predicted_label": predicted_label,
            "report_reference": record["report_text"], "report_prediction": predicted_report,
            "report_rouge_l_char": score,
            "evidence_reference_json": json.dumps(true_evidence, ensure_ascii=False),
            "evidence_prediction_json": json.dumps(predicted_evidence, ensure_ascii=False) if predicted_evidence is not None else "",
            "raw_generation": raw, "json_parse_success": bool(parsed),
        })

    classification_predictions = [
        {
            "case_id": record["case_id"], "patient_id": record["patient_id"],
            "gland_code": record["gland_code"], "true_label": record["subtype"],
            "predicted_label": row["joint_predicted_label"], "raw_generation": row["raw_generation"],
        }
        for record, row in zip(eval_records, joint_predictions)
    ]
    class_metrics = classification_metrics(eval_records, classification_predictions)
    class_metrics["prediction_source"] = "joint_json.tumor_subtype"

    codes = class_metrics["labels"]
    pd.DataFrame(
        class_metrics["confusion_matrix"],
        index=[f"true_{code}" for code in codes],
        columns=[f"pred_{code}" for code in codes],
    ).to_csv(output / "confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(class_metrics["classification_report"]).T.to_csv(
        output / "classification_report.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(classification_predictions).to_csv(
        output / "classification_predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(joint_predictions).to_csv(
        output / "joint_predictions.csv", index=False, encoding="utf-8-sig"
    )

    report_metrics = {
        "case_count": len(eval_records),
        "char_rouge_l_mean": float(np.mean(report_scores)) if report_scores else None,
        "joint_json_parse_count": json_parse_count,
        "joint_json_parse_rate": json_parse_count / len(eval_records),
        "joint_label_accuracy": float(np.mean([
            row["true_label"] == row["joint_predicted_label"] for row in joint_predictions
        ])),
        "split": args.split,
    }
    evidence_metrics = {
        "parsed_count": evidence_parsed,
        "exact_match_count": evidence_exact,
        "exact_match_rate": evidence_exact / evidence_case_total if evidence_case_total else None,
        "exact_match_case_denominator": evidence_case_total,
        "field_accuracy": {
            key: evidence_correct.get(key, 0) / count if count else None
            for key, count in evidence_total.items()
        },
        "field_denominator": evidence_total,
        "note": "Slots whose reference value is '未提及' are excluded from field-level denominators.",
    }
    summary = {
        "run_id": args.run_id, "fold": args.fold, "evaluation_split": args.split,
        "model_id": MODEL_ID, "precision": "bfloat16", "finetune_mode": "bf16_lora",
        "adapter_path": str(adapter_path), "classification": class_metrics,
        "evaluation_protocol": "joint_only_v1",
        "report_generation": report_metrics, "evidence_summary": evidence_metrics,
    }
    write_json(output / "classification_metrics.json", class_metrics)
    write_json(output / "report_metrics.json", report_metrics)
    write_json(output / "evidence_metrics.json", evidence_metrics)
    write_json(output / "evaluation_summary.json", summary)
    write_json(output / "summary.json", summary)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in joint_predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    atomic_json(output / "status.json", {"status": "completed", "case_count": len(eval_records)})
    if args.split == "test" and args.limit == 0:
        write_json(
            drive_run / "_RUN_STATUS.json",
            {
                "status": "completed",
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "metadata": {
                    "fold": args.fold,
                    "classification_macro_f1": class_metrics["macro_f1"],
                    "classification_accuracy": class_metrics["accuracy"],
                    "report_char_rouge_l": report_metrics["char_rouge_l_mean"],
                },
            },
        )

    print(json.dumps({
        "classification": {
            "accuracy": class_metrics["accuracy"], "macro_f1": class_metrics["macro_f1"],
            "balanced_accuracy": class_metrics["balanced_accuracy"],
            "malignant_recall_sensitivity": class_metrics["malignancy_binary"]["malignant_recall_sensitivity"],
            "specificity": class_metrics["malignancy_binary"]["specificity"],
        },
        "report_generation": report_metrics, "evidence_summary": evidence_metrics,
        "saved_to": str(output),
    }, ensure_ascii=False, indent=2))

    if not args.keep_drive_mounted:
        flush_and_unmount_drive()
        print("[Drive] Google Drive flushed and unmounted.")


if __name__ == "__main__":
    main()
