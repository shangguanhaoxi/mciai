#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate Hulu-Med-7B using the same joint-generation test protocol as EchoVLM."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from peft import PeftModel
from transformers import set_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = REPO_ROOT / "experiments" / "qwen35_baseline"
sys.path.insert(0, str(BASELINE_DIR))

from drive_sync import require_drive_mount, write_json  # noqa: E402
from data_access import load_fold_records, load_manifest_records, sha256_file  # noqa: E402
from data_pipeline import evidence_payload, make_conversation  # noqa: E402
from dual_image_io import INPUT_PROTOCOL, load_case_images  # noqa: E402
from metrics import (  # noqa: E402
    classification_metrics,
    evidence_metrics,
    extract_json_object,
    report_metrics,
    rouge_l_char,
)
from model_utils import load_hulumed_model, load_hulumed_processor, require_bf16_cuda  # noqa: E402


MODEL_ID = "ZJU-AI4H/Hulu-Med-7B"
LABEL_CODES = {"ACC", "BCA", "MEC", "PA", "Warthin"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Hulu-Med-7B LoRA.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/drive/MyDrive/data/Hulu-Med-7B"))
    parser.add_argument("--manifest", type=Path, default=Path("/content/mciai_dataset/manifest.csv"))
    parser.add_argument("--splits", type=Path, default=Path("/content/mciai_dataset/splits.json"))
    parser.add_argument(
        "--drive-experiment-root",
        type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/hulumed_7b"),
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--tag", default="test_v1")
    parser.add_argument("--max-new-tokens-joint", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def _move_inputs_to_cuda(encoded: Any) -> dict[str, Any]:
    inputs: dict[str, Any] = {}
    for key, value in encoded.items():
        if torch.is_tensor(value):
            if key == "pixel_values":
                value = value.to(device="cuda", dtype=torch.bfloat16)
            else:
                value = value.to(device="cuda")
            inputs[key] = value
        else:
            inputs[key] = value
    return inputs


def generate_one(
    model: Any,
    processor: Any,
    record: dict[str, Any],
    task: str,
    max_new_tokens: int,
    max_length: int = 2048,
) -> str:
    bmode, cdfi = load_case_images(record)
    conversation = make_conversation(record, task, include_assistant=False)
    encoded = processor(
        conversation=conversation,
        images=[bmode, cdfi],
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if "grid_sizes" in encoded and "modals" not in encoded:
        encoded["modals"] = ["image"] * int(encoded["grid_sizes"].shape[0])
    if "input_ids" not in encoded:
        raise RuntimeError("HulumedProcessor did not return input_ids.")
    prompt_length = int(encoded["input_ids"].shape[-1])
    if prompt_length > max_length:
        raise RuntimeError(
            f"Evaluation prompt exceeds max_length={max_length}: "
            f"case={record['case_id']} task={task} tokens={prompt_length}. "
            "No silent truncation is allowed."
        )

    required = {"input_ids", "pixel_values", "grid_sizes", "merge_sizes", "modals"}
    missing = required - set(encoded.keys())
    if missing:
        raise RuntimeError(f"HulumedProcessor omitted generation inputs: {sorted(missing)}")

    inputs = _move_inputs_to_cuda(encoded)
    if inputs["input_ids"].ndim == 1:
        inputs["input_ids"] = inputs["input_ids"].unsqueeze(0)
    if (
        inputs["grid_sizes"].shape[0] != 2
        or inputs["merge_sizes"].numel() != 2
        or len(inputs["modals"]) != 2
        or inputs["modals"] != ["image", "image"]
    ):
        raise RuntimeError(
            f"Expected B-mode and CDFI grids in order, got grids={tuple(inputs['grid_sizes'].shape)} "
            f"merge_sizes={tuple(inputs['merge_sizes'].shape)} modals={inputs['modals']}"
        )

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=processor.tokenizer.eos_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
        )
    if hasattr(output_ids, "sequences"):
        output_ids = output_ids.sequences

    # Hulu-Med's custom generate() may return only newly generated tokens because
    # it forwards multimodal inputs as inputs_embeds. Strip only a verified prefix.
    input_ids = inputs["input_ids"]
    if (
        output_ids.ndim == 2
        and output_ids.shape[1] >= input_ids.shape[1]
        and torch.equal(output_ids[:, : input_ids.shape[1]], input_ids)
    ):
        output_ids = output_ids[:, input_ids.shape[1] :]

    try:
        decoded = processor.batch_decode(output_ids, skip_special_tokens=True, use_think=False)
    except TypeError:
        decoded = processor.batch_decode(output_ids, skip_special_tokens=True)
    return str(decoded[0]).strip() if decoded else ""


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        handle.flush()


def _write_confusion_csv(path: Path, metrics: dict[str, Any]) -> None:
    labels = metrics["labels"]
    matrix = metrics["confusion_matrix"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true/predicted", *labels])
        for label, values in zip(labels, matrix):
            writer.writerow([label, *values])


def main() -> None:
    args = parse_args()
    require_bf16_cuda()
    if args.fold not in range(5) or args.limit < 0:
        raise ValueError("Invalid fold or limit.")
    if args.max_new_tokens_joint < 1 or args.max_length != 2048:
        raise ValueError("Use max_new_tokens_joint>=1 and the fixed comparison max_length=2048.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("run-id must contain only letters, numbers, '_' or '-'.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        raise ValueError("tag must contain only letters, numbers, '_' or '-'.")

    set_seed(args.seed)
    require_drive_mount(args.drive_experiment_root)
    drive_run = require_drive_mount(args.drive_experiment_root / args.run_id)
    run_config_path = drive_run / "metadata" / "run_config.json"
    if not run_config_path.is_file():
        raise FileNotFoundError(f"Training metadata not found: {run_config_path}")
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))

    run_status_path = drive_run / "_RUN_STATUS.json"
    if not run_status_path.is_file():
        raise RuntimeError("Training run has no final status marker; do not evaluate an incomplete run.")
    run_status = json.loads(run_status_path.read_text(encoding="utf-8")).get("status")
    if run_status != "training_completed":
        raise RuntimeError(f"Training run is not complete (status={run_status!r}).")

    if run_config.get("model_id") != MODEL_ID or run_config.get("input_protocol") != INPUT_PROTOCOL:
        raise RuntimeError("Saved run metadata does not match Hulu-Med-7B and the MCIAI dual-image protocol.")
    if int(run_config.get("fold", -1)) != args.fold:
        raise RuntimeError("Requested fold does not match the fold used to train this adapter.")
    if int(run_config.get("seed", -1)) != args.seed:
        raise RuntimeError("Requested seed does not match the training run.")
    if run_config.get("manifest_sha256") != sha256_file(args.manifest):
        raise RuntimeError("Manifest hash differs from the training run; refusing an invalid comparison.")
    if run_config.get("splits_sha256") != sha256_file(args.splits):
        raise RuntimeError("splits.json hash differs from the training run; refusing an invalid comparison.")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Hulu-Med base model directory not found: {args.model_dir}")
    if sha256_file(args.model_dir / "config.json") != run_config.get("model_config_sha256"):
        raise RuntimeError("Base model config differs from the training run.")
    if sha256_file(args.model_dir / "model.safetensors.index.json") != run_config.get("model_index_sha256"):
        raise RuntimeError("Base model weight index differs from the training run.")

    adapter_path = args.adapter_path or (drive_run / "final_adapter")
    adapter_file = adapter_path / "adapter_model.safetensors"
    if not adapter_file.is_file():
        adapter_file = adapter_path / "adapter_model.bin"
    if not adapter_path.is_dir() or not adapter_file.is_file():
        raise FileNotFoundError(f"LoRA Adapter is missing or incomplete: {adapter_path}")
    adapter_sha256 = sha256_file(adapter_file)

    records = load_manifest_records(args.manifest)
    train_records, validation_records, test_records = load_fold_records(records, args.splits, args.fold)
    split_map = {"train": train_records, "validation": validation_records, "test": test_records}
    eval_records = split_map[args.split]
    if args.limit:
        eval_records = eval_records[: args.limit]
    if not eval_records:
        raise RuntimeError(f"The {args.split} split is empty.")

    output_name = f"evaluation_{args.split}_{args.tag}"
    output_dir = drive_run / output_name
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Evaluation output already exists: {output_dir}. Use a new --tag; "
            "existing predictions must not be overwritten."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    protocol = {
        "run_id": args.run_id,
        "model_id": MODEL_ID,
        "fold": args.fold,
        "split": args.split,
        "seed": args.seed,
        "limit": args.limit,
        "max_new_tokens_joint": args.max_new_tokens_joint,
        "max_length": args.max_length,
        "manifest_sha256": sha256_file(args.manifest),
        "splits_sha256": sha256_file(args.splits),
        "adapter_path": str(adapter_path),
        "adapter_sha256": adapter_sha256,
        "base_model_config_sha256": run_config["model_config_sha256"],
        "base_model_index_sha256": run_config["model_index_sha256"],
        "input_protocol": INPUT_PROTOCOL,
        "joint_generation": {"do_sample": False, "num_beams": 1},
        "is_complete_test_split": args.split == "test" and args.limit == 0,
    }
    write_json(output_dir / "protocol.json", protocol)
    write_json(output_dir / "status.json", {"status": "running", "case_count": len(eval_records)})

    print(
        f"[Data] fold={args.fold} split={args.split} cases={len(eval_records)} "
        "(joint JSON generation; classification is read from tumor_subtype)",
        flush=True,
    )
    processor = load_hulumed_processor(args.model_dir)
    model = load_hulumed_model(args.model_dir, training=False)
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()
    model.config.use_cache = True
    print(
        f"[GPU] {torch.cuda.get_device_name(0)} "
        f"allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB",
        flush=True,
    )

    predictions: list[dict[str, Any]] = []
    classification_predictions: list[dict[str, Any]] = []
    joint_predictions: list[dict[str, Any]] = []
    y_true: list[str] = []
    joint_pred: list[str] = []
    report_refs: list[str] = []
    report_preds: list[str] = []
    evidence_refs: list[dict[str, Any]] = []
    evidence_preds: list[dict[str, Any] | None] = []
    json_parse_success = 0

    for index, record in enumerate(eval_records, start=1):
        joint_raw = generate_one(
            model, processor, record, "joint", args.max_new_tokens_joint, args.max_length
        )
        parsed = extract_json_object(joint_raw)
        json_parse_success += int(bool(parsed))

        joint_label = (
            str(parsed.get("tumor_subtype"))
            if parsed and str(parsed.get("tumor_subtype")) in LABEL_CODES
            else "INVALID"
        )
        report_prediction = str(parsed.get("ultrasound_report", "") or "").strip() if parsed else ""
        evidence_prediction = parsed.get("evidence_summary") if parsed else None
        evidence_reference = evidence_payload(record.get("slots", {}))
        report_reference = str(record.get("report_text", ""))
        report_score = rouge_l_char(report_reference, report_prediction)
        evidence_reference_json = json.dumps(evidence_reference, ensure_ascii=False)
        evidence_prediction_json = (
            json.dumps(evidence_prediction, ensure_ascii=False)
            if evidence_prediction is not None else ""
        )

        row = {
            "case_id": str(record["case_id"]),
            "patient_id": str(record["patient_id"]),
            "gland_code": str(record["gland_code"]),
            "true_label": str(record["subtype"]),
            "joint_prediction": joint_label,
            "joint_predicted_label": joint_label,
            "joint_raw": joint_raw,
            "raw_generation": joint_raw,
            "joint_json_parse_success": bool(parsed),
            "json_parse_success": bool(parsed),
            "report_reference": report_reference,
            "report_prediction": report_prediction,
            "report_rouge_l_char": report_score,
            "evidence_reference": evidence_reference,
            "evidence_prediction": evidence_prediction,
            "evidence_reference_json": evidence_reference_json,
            "evidence_prediction_json": evidence_prediction_json,
        }
        predictions.append(row)
        classification_predictions.append({
            "case_id": row["case_id"],
            "patient_id": row["patient_id"],
            "gland_code": row["gland_code"],
            "true_label": row["true_label"],
            "predicted_label": joint_label,
            "raw_generation": joint_raw,
        })
        joint_predictions.append({
            "case_id": row["case_id"],
            "patient_id": row["patient_id"],
            "true_label": row["true_label"],
            "joint_predicted_label": joint_label,
            "report_reference": report_reference,
            "report_prediction": report_prediction,
            "report_rouge_l_char": report_score,
            "evidence_reference_json": evidence_reference_json,
            "evidence_prediction_json": evidence_prediction_json,
            "raw_generation": joint_raw,
            "json_parse_success": bool(parsed),
        })

        y_true.append(row["true_label"])
        joint_pred.append(joint_label)
        report_refs.append(report_reference)
        report_preds.append(report_prediction)
        evidence_refs.append(evidence_reference)
        evidence_preds.append(evidence_prediction)

        if index % 5 == 0 or index == len(eval_records):
            print(f"[Evaluation] {index}/{len(eval_records)} cases completed.", flush=True)

    # Match the EchoVLM evaluator: primary classification is extracted from joint JSON.
    class_metrics = classification_metrics(y_true, joint_pred)
    class_metrics["prediction_source"] = "joint_json.tumor_subtype"
    text_metrics = report_metrics(report_refs, report_preds)
    text_metrics.update({
        "joint_json_parse_count": json_parse_success,
        "joint_json_parse_rate": json_parse_success / len(eval_records),
        "joint_label_accuracy": class_metrics["accuracy"],
        "split": args.split,
    })
    structured_metrics = evidence_metrics(evidence_refs, evidence_preds)
    summary = {
        "run_id": args.run_id,
        "fold": args.fold,
        "evaluation_split": args.split,
        "model_id": MODEL_ID,
        "precision": "bfloat16",
        "finetune_mode": "bf16_lora",
        "adapter_path": str(adapter_path),
        "classification": class_metrics,
        "evaluation_protocol": "joint_only_v1",
        "report_generation": text_metrics,
        "evidence_summary": structured_metrics,
        "protocol": protocol,
    }

    _write_jsonl(output_dir / "predictions.jsonl", predictions)
    pd.DataFrame(classification_predictions).to_csv(
        output_dir / "classification_predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(joint_predictions).to_csv(
        output_dir / "joint_predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        class_metrics["confusion_matrix"],
        index=[f"true_{label}" for label in class_metrics["labels"]],
        columns=[f"pred_{label}" for label in class_metrics["labels"]],
    ).to_csv(output_dir / "confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(class_metrics["classification_report"]).T.to_csv(
        output_dir / "classification_report.csv", encoding="utf-8-sig"
    )
    _write_confusion_csv(output_dir / "classification_confusion_matrix.csv", class_metrics)
    write_json(output_dir / "classification_metrics.json", class_metrics)
    write_json(output_dir / "report_metrics.json", text_metrics)
    write_json(output_dir / "evidence_metrics.json", structured_metrics)
    write_json(output_dir / "evaluation_summary.json", summary)
    write_json(output_dir / "summary.json", summary)
    write_json(
        output_dir / "status.json",
        {"status": "completed", "case_count": len(eval_records), "json_parse_success": json_parse_success},
    )
    print(f"[Complete] Evaluation results saved to: {output_dir}", flush=True)
    print(json.dumps({
        "classification": {
            "accuracy": class_metrics["accuracy"],
            "macro_f1": class_metrics["macro_f1"],
            "balanced_accuracy": class_metrics["balanced_accuracy"],
            "malignant_recall_sensitivity": class_metrics["malignancy_binary"]["malignant_recall_sensitivity"],
            "specificity": class_metrics["malignancy_binary"]["specificity"],
        },
        "report_generation": text_metrics,
        "evidence_summary": structured_metrics,
        "saved_to": str(output_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
