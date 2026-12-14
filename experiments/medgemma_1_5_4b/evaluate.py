#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate a completed MedGemma adapter on the frozen MCIAI split."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import set_seed

from data_access import load_fold_records, load_manifest_records, sha256_file
from data_pipeline import encode_generation_prompt, evidence_payload
from drive_sync import require_drive_mount, sync_directory_to_drive, write_json
from metrics import (
    classification_metrics,
    evidence_metrics,
    extract_json_object,
    extract_label,
    report_metrics,
)
from model_utils import (
    MODEL_ID,
    load_medgemma_model,
    load_medgemma_processor,
    require_bf16_cuda,
)
from dual_image_io import INPUT_PROTOCOL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MedGemma 1.5 4B BF16 LoRA.")
    parser.add_argument(
        "--model-dir", type=Path,
        default=Path("/content/drive/MyDrive/data/MedGemma-1.5-4B"),
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("/content/mciai_dataset/manifest.csv"),
    )
    parser.add_argument(
        "--splits", type=Path,
        default=Path("/content/mciai_dataset/splits.json"),
    )
    parser.add_argument(
        "--drive-experiment-root", type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/medgemma_1_5_4b"),
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="test"
    )
    parser.add_argument("--tag", default="test_v1")
    parser.add_argument("--max-new-tokens-joint", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--debug-generation", action="store_true", help="Print raw generation for diagnosis.")
    return parser.parse_args()


def _model_weight_manifest(model_dir: Path) -> list[dict[str, Any]]:
    return [
        {"name": path.name, "size_bytes": path.stat().st_size}
        for path in sorted(model_dir.iterdir())
        if path.is_file() and (
            path.name.endswith(".safetensors") or path.name.endswith(".bin")
        )
    ]


def _move_generation_inputs_to_cuda(encoded: dict[str, Any]) -> dict[str, Any]:
    inputs: dict[str, Any] = {}
    for key, value in encoded.items():
        if torch.is_tensor(value):
            if key == "pixel_values":
                value = value.to(device="cuda", dtype=torch.bfloat16)
            else:
                value = value.unsqueeze(0).to(device="cuda")
            inputs[key] = value
    if inputs["pixel_values"].ndim != 4 or inputs["pixel_values"].shape[0] != 2:
        raise RuntimeError(
            f"Expected two images [B-mode,CDFI], got {tuple(inputs['pixel_values'].shape)}."
        )
    return inputs


def generate_joint(
    model: Any,
    processor: Any,
    record: dict[str, Any],
    *,
    max_new_tokens: int,
    max_length: int,
) -> str:
    encoded = encode_generation_prompt(
        record, "joint", processor, max_length=max_length
    )
    inputs = _move_generation_inputs_to_cuda(encoded)
    input_ids = inputs["input_ids"]
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            # Preserve the checkpoint's native generation_config EOS/pad IDs.
        )
    if hasattr(output_ids, "sequences"):
        output_ids = output_ids.sequences
    if output_ids.ndim != 2 or output_ids.shape[0] != 1:
        raise RuntimeError(f"Unexpected generation output shape: {tuple(output_ids.shape)}")
    if output_ids.shape[1] < input_ids.shape[1] or not torch.equal(
        output_ids[:, : input_ids.shape[1]], input_ids
    ):
        raise RuntimeError(
            "MedGemma generate() output does not begin with the encoded prompt; "
            "refusing to decode a potentially misaligned continuation."
        )
    continuation = output_ids[0, input_ids.shape[1]:]
    return processor.decode(continuation, skip_special_tokens=True).strip()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        handle.flush()


def main() -> None:
    args = parse_args()
    require_bf16_cuda()
    if args.fold not in range(5) or args.limit < 0:
        raise ValueError("Invalid fold or limit.")
    if args.max_new_tokens_joint < 1 or args.max_length != 2048:
        raise ValueError("Use max_new_tokens_joint>=1 and fixed max_length=2048.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("run-id must contain only letters, numbers, '_' or '-'.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        raise ValueError("tag must contain only letters, numbers, '_' or '-'.")
    if not args.manifest.is_file() or not args.splits.is_file():
        raise FileNotFoundError("Manifest or splits.json does not exist.")

    set_seed(args.seed)
    drive_run = require_drive_mount(args.drive_experiment_root / args.run_id)
    run_config_path = drive_run / "metadata" / "run_config.json"
    if not run_config_path.is_file():
        raise FileNotFoundError(f"Training metadata not found: {run_config_path}")
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))

    status_path = drive_run / "_RUN_STATUS.json"
    if not status_path.is_file():
        raise RuntimeError("Training run has no final status marker; do not evaluate an incomplete run.")
    run_status = json.loads(status_path.read_text(encoding="utf-8")).get("status")
    if run_status != "training_completed":
        raise RuntimeError(f"Training run is not complete (status={run_status!r}).")

    if run_config.get("model_id") != MODEL_ID or run_config.get("input_protocol") != INPUT_PROTOCOL:
        raise RuntimeError("Saved run metadata does not match MedGemma and the dual-image protocol.")
    if int(run_config.get("fold", -1)) != args.fold or int(run_config.get("seed", -1)) != args.seed:
        raise RuntimeError("Requested fold/seed differs from the training run.")
    if run_config.get("manifest_sha256") != sha256_file(args.manifest):
        raise RuntimeError("Manifest hash differs from training; refusing an invalid comparison.")
    if run_config.get("splits_sha256") != sha256_file(args.splits):
        raise RuntimeError("splits.json hash differs from training; refusing an invalid comparison.")

    model_config_path = args.model_dir / "config.json"
    if not model_config_path.is_file():
        raise FileNotFoundError(f"MedGemma config missing: {model_config_path}")
    if sha256_file(model_config_path) != run_config.get("model_config_sha256"):
        raise RuntimeError("Base model config differs from the training run.")
    if _model_weight_manifest(args.model_dir) != run_config.get("model_weight_files"):
        raise RuntimeError("Base model weight files differ from the training run.")

    adapter_path = args.adapter_path or (drive_run / "final_adapter")
    adapter_file = adapter_path / "adapter_model.safetensors"
    if not adapter_file.is_file():
        adapter_file = adapter_path / "adapter_model.bin"
    if not adapter_path.is_dir() or not adapter_file.is_file():
        raise FileNotFoundError(f"LoRA adapter is missing or incomplete: {adapter_path}")
    adapter_sha256 = sha256_file(adapter_file)

    records = load_manifest_records(args.manifest)
    train_records, validation_records, test_records = load_fold_records(
        records, args.splits, args.fold
    )
    split_map = {
        "train": train_records,
        "validation": validation_records,
        "test": test_records,
    }
    eval_records = split_map[args.split]
    if args.limit:
        eval_records = eval_records[:args.limit]
    if not eval_records:
        raise RuntimeError(f"The {args.split} split is empty.")

    output_name = f"evaluation_{args.split}_{args.tag}"
    output_dir = drive_run / output_name
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Evaluation output already exists: {output_dir}. Use a new --tag; "
            "existing predictions must not be overwritten."
        )
    local_output_dir = Path("/content/mciai_runs/medgemma_1_5_4b") / args.run_id / output_name
    local_output_dir.mkdir(parents=True, exist_ok=True)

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
        "model_config_sha256": run_config["model_config_sha256"],
        "model_weight_files": run_config["model_weight_files"],
        "input_protocol": INPUT_PROTOCOL,
        "generation": {"do_sample": False, "num_beams": 1, "eos_pad_policy": "native_model_generation_config"},
        "json_parser": "first_object_raw_decode_v2",
        "evaluation_protocol": "joint_only_v1",
        "is_complete_test_split": args.split == "test" and args.limit == 0,
    }
    write_json(local_output_dir / "protocol.json", protocol)
    write_json(
        local_output_dir / "status.json",
        {"status": "running", "case_count": len(eval_records)},
    )

    print(
        f"[Data] fold={args.fold} split={args.split} cases={len(eval_records)} "
        "(one joint JSON generation per case)",
        flush=True,
    )
    processor = load_medgemma_processor(args.model_dir)
    model = load_medgemma_model(args.model_dir, training=False)
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()
    model.config.use_cache = True

    predictions: list[dict[str, Any]] = []
    y_true: list[str] = []
    y_pred: list[str] = []
    report_refs: list[str] = []
    report_preds: list[str] = []
    evidence_refs: list[dict[str, Any]] = []
    evidence_preds: list[dict[str, Any] | None] = []

    for index, record in enumerate(eval_records, start=1):
        raw = generate_joint(
            model,
            processor,
            record,
            max_new_tokens=args.max_new_tokens_joint,
            max_length=args.max_length,
        )
        if args.debug_generation:
            print(f"[Raw generation {index}] {raw!r}", flush=True)
        parsed = extract_json_object(raw)
        predicted = extract_label(
            str(parsed.get("tumor_subtype", "")) if parsed else ""
        )
        report = str(parsed.get("ultrasound_report", "")) if parsed else ""
        evidence = parsed.get("evidence_summary") if parsed else None

        y_true.append(str(record["subtype"]))
        y_pred.append(predicted)
        report_refs.append(str(record.get("report_text", "")))
        report_preds.append(report)
        evidence_refs.append(evidence_payload(record.get("slots", {})))
        evidence_preds.append(evidence if isinstance(evidence, dict) else None)

        predictions.append({
            "case_id": str(record["case_id"]),
            "patient_id": str(record["patient_id"]),
            "true_subtype": str(record["subtype"]),
            "predicted_subtype": predicted,
            "joint_json_parse": parsed is not None,
            "ultrasound_report": report,
            "evidence_summary": evidence,
            "raw_generation": raw,
        })
        print(
            f"[Eval {index}/{len(eval_records)}] case={record['case_id']} "
            f"true={record['subtype']} pred={predicted} json={parsed is not None}",
            flush=True,
        )

    classification = classification_metrics(y_true, y_pred)
    report = report_metrics(report_refs, report_preds)
    evidence = evidence_metrics(evidence_refs, evidence_preds)
    parse_count = sum(row["joint_json_parse"] for row in predictions)
    summary = {
        "run_id": args.run_id,
        "model_id": MODEL_ID,
        "fold": args.fold,
        "split": args.split,
        "precision": "bfloat16",
        "finetune_mode": "bf16_lora",
        "classification": classification,
        "report_generation": {
            **report,
            "joint_json_parse_count": parse_count,
            "joint_json_parse_rate": parse_count / len(predictions),
            "joint_label_accuracy": classification["accuracy"],
            "split": args.split,
        },
        "evidence_summary": evidence,
        "prediction_source": "joint_json.tumor_subtype",
        "evaluation_protocol": "joint_only_v1",
    }
    _write_jsonl(local_output_dir / "predictions.jsonl", predictions)
    write_json(local_output_dir / "classification_metrics.json", classification)
    write_json(local_output_dir / "summary.json", summary)
    write_json(
        local_output_dir / "status.json",
        {"status": "completed", "case_count": len(predictions)},
    )
    sync_directory_to_drive(local_output_dir, output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[Complete] Evaluation results saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
