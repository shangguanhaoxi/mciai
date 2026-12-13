#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Check local model files, Manifest, patient-level splits and paired images before training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_access import load_fold_records, load_manifest_records
from dual_image_io import audit_images


def parse_args():
    parser = argparse.ArgumentParser(description="Hulu-Med experiment preflight checks.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/drive/MyDrive/data/Hulu-Med-7B"))
    parser.add_argument("--manifest", type=Path, default=Path("/content/mciai_dataset/manifest.csv"))
    parser.add_argument("--splits", type=Path, default=Path("/content/mciai_dataset/splits.json"))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--audit-all-images", action="store_true")
    parser.add_argument("--allow-case-count-mismatch", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    required_model_files = [
        "config.json",
        "model.safetensors.index.json",
        "modeling_hulumed_qwen2.py",
        "modeling_hulumed_encoder.py",
        "configuration_hulumed_qwen2.py",
        "configuration_hulumed_encoder.py",
        "processing_hulumed.py",
        "image_processing_hulumed.py",
        "processor_config.json",
        "preprocessor_config.json",
        "chat_template.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
    ]
    missing = [name for name in required_model_files if not (args.model_dir / name).is_file()]
    index_path = args.model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        missing.extend(
            name for name in sorted(set(weight_map.values()))
            if not (args.model_dir / name).is_file()
        )
    if missing:
        raise FileNotFoundError(
            f"Incomplete Hulu-Med model directory {args.model_dir}; missing files: {sorted(set(missing))}"
        )

    model_config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    if model_config.get("model_type") != "hulumed_qwen2":
        raise RuntimeError(f"Unexpected model_type: {model_config.get('model_type')}")
    if model_config.get("torch_dtype") != "bfloat16":
        raise RuntimeError(f"Expected official BF16 checkpoint, got torch_dtype={model_config.get('torch_dtype')}")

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
        "model_id": "ZJU-AI4H/Hulu-Med-7B",
        "model_dir": str(args.model_dir),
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
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
