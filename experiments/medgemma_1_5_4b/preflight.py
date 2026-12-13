#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Preflight checks for MedGemma files, frozen splits and paired 2D ultrasound images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_access import load_fold_records, load_manifest_records
from dual_image_io import audit_images


def parse_args():
    parser = argparse.ArgumentParser(description="MedGemma experiment preflight.")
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
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--audit-all-images", action="store_true")
    parser.add_argument("--allow-case-count-mismatch", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _check_model_snapshot(model_dir: Path) -> dict:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"MedGemma model directory does not exist: {model_dir}")
    required = ["config.json", "tokenizer_config.json"]
    missing = [name for name in required if not (model_dir / name).is_file()]
    if not any((model_dir / name).is_file() for name in (
        "processor_config.json", "preprocessor_config.json"
    )):
        missing.append("processor_config.json or preprocessor_config.json")
    if not any((model_dir / name).is_file() for name in (
        "tokenizer.json", "tokenizer.model", "spiece.model"
    )):
        missing.append("tokenizer.json or tokenizer.model")
    weights = sorted(
        path for path in model_dir.iterdir()
        if path.is_file() and (
            path.name.endswith(".safetensors") or path.name.endswith(".bin")
        )
    )
    if not weights:
        missing.append("model.safetensors or model weight shards")
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = model_dir / index_name
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            missing.extend(
                name for name in sorted(set(weight_map.values()))
                if not (model_dir / name).is_file()
            )
            break
    if missing:
        raise FileNotFoundError(
            f"Incomplete MedGemma snapshot; missing files: {sorted(set(missing))}"
        )

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "gemma3":
        raise RuntimeError(
            f"Expected MedGemma model_type='gemma3', got {config.get('model_type')!r}"
        )
    return {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "weight_files": [
            {"name": path.name, "size_bytes": path.stat().st_size}
            for path in weights
        ],
    }


def main():
    args = parse_args()
    if args.fold not in range(5):
        raise ValueError("--fold must be in 0..4.")
    model_report = _check_model_snapshot(args.model_dir)
    records = load_manifest_records(args.manifest)
    if len(records) != 392 and not args.allow_case_count_mismatch:
        raise RuntimeError(
            f"Expected 392 frozen MCIAI cases, found {len(records)}. "
            "Use --allow-case-count-mismatch only for a debug run."
        )
    train, validation, test = load_fold_records(records, args.splits, args.fold)
    to_audit = records if args.audit_all_images else [train[0], validation[0], test[0]]
    image_report = audit_images(to_audit)

    report = {
        "status": "preflight_passed",
        "model_id": "google/medgemma-1.5-4b-it",
        "model_dir": str(args.model_dir),
        "model": model_report,
        "case_count": len(records),
        "fold": args.fold,
        "train_cases": len(train),
        "validation_cases": len(validation),
        "test_cases": len(test),
        "train_patients": len({x["patient_id"] for x in train}),
        "validation_patients": len({x["patient_id"] for x in validation}),
        "test_patients": len({x["patient_id"] for x in test}),
        "image_audit": image_report,
        "debug_case_count_override": len(records) != 392,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
