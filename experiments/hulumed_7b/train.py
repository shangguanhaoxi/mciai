#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train Hulu-Med-7B with the MCIAI BF16 LoRA comparison protocol."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import Trainer, TrainingArguments, set_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(__file__).resolve().parent
BASELINE_DIR = REPO_ROOT / "experiments" / "qwen35_baseline"
sys.path.insert(0, str(BASELINE_DIR))

from drive_sync import (  # noqa: E402
    DriveSyncCallback,
    finalize_run,
    require_drive_mount,
    restore_latest_checkpoint,
    save_final_artifacts,
    sync_directory_to_drive,
    sync_file_to_drive,
    write_json,
)
from data_access import LABEL_TO_ID, load_fold_records, load_manifest_records, sha256_file  # noqa: E402
from data_pipeline import HuluMedCollator, HuluMedSFTDataset, LABELS  # noqa: E402
from dual_image_io import INPUT_PROTOCOL, audit_images  # noqa: E402
from model_utils import (  # noqa: E402
    assert_lora_scope,
    find_decoder_linear_targets,
    freeze_base_model,
    load_hulumed_model,
    load_hulumed_processor,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Hulu-Med-7B using non-quantized BF16 LoRA.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/drive/MyDrive/data/Hulu-Med-7B"))
    parser.add_argument("--manifest", type=Path, default=Path("/content/mciai_dataset/manifest.csv"))
    parser.add_argument("--splits", type=Path, default=Path("/content/mciai_dataset/splits.json"))
    parser.add_argument(
        "--drive-experiment-root",
        type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/hulumed_7b"),
    )
    parser.add_argument(
        "--local-run-root",
        type=Path,
        default=Path("/content/mciai_runs/hulumed_7b"),
    )
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--audit-all-images", action="store_true")
    parser.add_argument("--no-class-balanced-sampling", action="store_true")
    parser.add_argument("--allow-case-count-mismatch", action="store_true")
    return parser.parse_args()


def _json_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ClassBalancedTrainer(Trainer):
    """Inverse-square-root class-frequency sampling, shared with EchoVLM."""

    def __init__(self, *args, balanced_sampling: bool = True, **kwargs):
        self.balanced_sampling = balanced_sampling
        super().__init__(*args, **kwargs)

    def get_train_dataloader(self) -> DataLoader:
        if not self.balanced_sampling or not hasattr(self.train_dataset, "class_ids"):
            return super().get_train_dataloader()

        class_ids = list(self.train_dataset.class_ids)
        counts = Counter(class_ids)
        weights = torch.tensor(
            [1.0 / math.sqrt(counts[label]) for label in class_ids],
            dtype=torch.double,
        )
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(class_ids),
            replacement=True,
            generator=torch.Generator().manual_seed(int(self.args.seed)),
        )
        dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.args.train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            drop_last=self.args.dataloader_drop_last,
        )
        return self.accelerator.prepare(dataloader)


def _validate_against_experiment_config(args: argparse.Namespace) -> dict[str, Any]:
    config_path = Path(__file__).resolve().parent / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_id") != "ZJU-AI4H/Hulu-Med-7B":
        raise RuntimeError("config.json model_id does not match Hulu-Med-7B.")
    if config.get("precision") != "bfloat16" or config.get("quantization") is not None:
        raise RuntimeError("config.json must specify non-quantized BF16.")
    training = config["training"]
    lora = config["lora"]
    expected = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "save_steps": args.save_steps,
        "max_length": args.max_length,
        "seed": args.seed,
    }
    config_values = {
        "epochs": training["epochs"],
        "batch_size": training["batch_size"],
        "gradient_accumulation_steps": training["gradient_accumulation_steps"],
        "learning_rate": training["learning_rate"],
        "save_steps": training["save_steps"],
        "max_length": training["max_length"],
        "seed": training["seed"],
    }
    if expected != config_values:
        raise RuntimeError(f"CLI training arguments differ from config.json: {expected} vs {config_values}")
    if (args.lora_r, args.lora_alpha, args.lora_dropout) != (
        lora["r"], lora["alpha"], lora["dropout"]
    ):
        raise RuntimeError("CLI LoRA settings differ from config.json.")
    return config


def _check_model_directory(model_dir: Path) -> None:
    required = [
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
    missing = [name for name in required if not (model_dir / name).is_file()]
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        shard_names = sorted(set(weight_map.values()))
        missing.extend(
            name for name in shard_names if not (model_dir / name).is_file()
        )
    if missing:
        raise FileNotFoundError(
            "The Hulu-Med model directory is incomplete. Missing files: "
            f"{sorted(set(missing))}. Download the complete official repository, including custom Python code and all shards."
        )


def _check_existing_run(drive_run: Path, expected_fingerprint: str) -> bool:
    """Return True for a compatible resumable run; reject accidental overwrite or config drift."""
    config_path = drive_run / "metadata" / "run_config.json"
    status_path = drive_run / "_RUN_STATUS.json"
    if config_path.is_file():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        if saved.get("config_fingerprint") != expected_fingerprint:
            raise RuntimeError(
                "Existing Run ID has a different immutable configuration. "
                "Create a new Run ID; do not resume a mismatched checkpoint."
            )
        if status_path.is_file():
            status = json.loads(status_path.read_text(encoding="utf-8")).get("status")
            if status == "training_completed":
                raise RuntimeError(
                    "This Run ID already completed training. Run evaluate.py, or create a new Run ID "
                    "for a changed configuration."
                )
        return True

    existing = [path for path in drive_run.iterdir() if path.name not in {".DS_Store"}]
    if existing:
        raise RuntimeError(
            f"Drive Run ID directory is non-empty but has no run_config.json: {drive_run}. "
            "Do not overwrite untracked artifacts; choose a new Run ID."
        )
    return False


def main() -> None:
    args = parse_args()
    experiment_config = _validate_against_experiment_config(args)
    if args.fold not in range(5):
        raise ValueError("--fold must be in 0..4.")
    if args.batch_size != 1 or args.gradient_accumulation_steps != 8:
        raise ValueError("The EchoVLM comparison protocol requires batch_size=1 and gradient_accumulation_steps=8.")
    if args.epochs != 3.0 or args.learning_rate != 1e-4:
        raise ValueError("The EchoVLM comparison protocol requires epochs=3 and learning_rate=1e-4.")
    if (args.lora_r, args.lora_alpha, args.lora_dropout) != (64, 128, 0.1):
        raise ValueError("The EchoVLM comparison protocol requires LoRA r=64, alpha=128, dropout=0.1.")
    if args.max_length != 2048 or args.save_steps != 25 or args.seed != 42:
        raise ValueError("The EchoVLM comparison protocol requires max_length=2048, save_steps=25, seed=42.")
    if not args.model_dir.is_dir() or not args.manifest.is_file() or not args.splits.is_file():
        raise FileNotFoundError("Model directory, Manifest, or splits.json does not exist.")

    _check_model_directory(args.model_dir)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Hulu-Med comparison training requires a BF16-capable CUDA GPU.")
    set_seed(args.seed)

    require_drive_mount(args.drive_experiment_root)
    run_id = args.run_id or (
        f"hulumed_7b_bf16_lora_r{args.lora_r}_dual_image_v1_seed{args.seed}_fold{args.fold}"
    )
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id) or "dual_image" not in run_id:
        raise ValueError("run-id must be a safe directory name and contain 'dual_image'.")
    drive_run = require_drive_mount(args.drive_experiment_root / run_id)
    local_run = args.local_run_root / run_id
    local_run.mkdir(parents=True, exist_ok=True)

    records = load_manifest_records(args.manifest)
    if len(records) != 392 and not args.allow_case_count_mismatch:
        raise RuntimeError(
            f"Expected the frozen 392-case MCIAI Manifest, found {len(records)} cases. "
            "If this is an intentional debug subset, pass --allow-case-count-mismatch; "
            "do not use that run as a final comparison."
        )
    train_records, val_records, test_records = load_fold_records(records, args.splits, args.fold)
    if not train_records or not val_records or not test_records:
        raise RuntimeError("Train, validation, or test split is empty.")

    audit_records = records if args.audit_all_images else [train_records[0], val_records[0], test_records[0]]
    image_audit = audit_images(audit_records)
    print(
        f"[Data] fold={args.fold} train={len(train_records)} validation={len(val_records)} "
        f"test={len(test_records)}; patients="
        f"{len({x['patient_id'] for x in train_records})}/"
        f"{len({x['patient_id'] for x in val_records})}/"
        f"{len({x['patient_id'] for x in test_records})}",
        flush=True,
    )
    print(f"[Data] train subtype counts: {dict(Counter(x['subtype'] for x in train_records))}", flush=True)

    print("[Load] Loading official Hulu-Med Processor from Drive...", flush=True)
    processor = load_hulumed_processor(args.model_dir)
    print("[Load] Loading Hulu-Med-7B in non-quantized BF16...", flush=True)
    model = load_hulumed_model(args.model_dir, training=True)
    model = freeze_base_model(model)

    target_modules = find_decoder_linear_targets(model)
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=target_modules,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    scope_stats = assert_lora_scope(model)
    if scope_stats["lora_layer_count"] != len(target_modules):
        raise RuntimeError(
            f"PEFT wrapped {scope_stats['lora_layer_count']} decoder layers, "
            f"but {len(target_modules)} target Linear modules were discovered."
        )
    model.print_trainable_parameters()
    print(
        f"[LoRA] decoder Linear targets={len(target_modules)} "
        f"trainable tensors={scope_stats['trainable_parameter_tensors']}",
        flush=True,
    )

    train_dataset = HuluMedSFTDataset(train_records, processor, args.max_length, include_joint=True)
    val_dataset = HuluMedSFTDataset(val_records, processor, args.max_length, include_joint=True)
    collator = HuluMedCollator(processor)

    # Fail before training if the actual model processor produces a target-truncated or malformed sample.
    for dataset_name, dataset in (("train", train_dataset), ("validation", val_dataset)):
        for index in range(min(2, len(dataset))):
            item = dataset[index]
            print(
                f"[{dataset_name} sample check] case={item['_case_id']} task={item['_task']} "
                f"tokens={item['input_ids'].numel()} supervised={item['_supervised_tokens']} "
                f"grids={item['grid_sizes'].tolist()}",
                flush=True,
            )

    protocol_config = {
        "model_id": "ZJU-AI4H/Hulu-Med-7B",
        "model_type": getattr(model.config, "model_type", None),
        "input_protocol": INPUT_PROTOCOL,
        "fold": args.fold,
        "seed": args.seed,
        "precision": "bfloat16",
        "quantization": None,
        "manifest_sha256": sha256_file(args.manifest),
        "splits_sha256": sha256_file(args.splits),
        "model_config_sha256": sha256_file(args.model_dir / "config.json"),
        "model_index_sha256": sha256_file(args.model_dir / "model.safetensors.index.json"),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "peft_version": importlib.metadata.version("peft"),
        "accelerate_version": importlib.metadata.version("accelerate"),
        "python_version": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "attention_implementation": "sdpa",
        "processor": {
            "class": processor.__class__.__name__,
            "image_processor_class": processor.image_processor.__class__.__name__,
            "patch_size": getattr(processor.image_processor, "patch_size", None),
            "min_tokens": getattr(processor.image_processor, "min_tokens", None),
            "max_tokens": getattr(processor.image_processor, "max_tokens", None),
            "image_merge_size": getattr(processor, "image_merge_size", None),
            "input_image_order": ["B-mode", "CDFI"],
        },
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "bias": "none",
            "target_scope": "all Linear modules inside model.get_model().layers only",
            "target_module_count": len(target_modules),
            "target_modules": target_modules,
            **scope_stats,
        },
        "training": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size_single_gpu": args.batch_size * args.gradient_accumulation_steps,
            "weight_decay": 0.01,
            "warmup_steps": 0.05,
            "lr_scheduler_type": "cosine",
            "optim": "adamw_torch",
            "bf16": True,
            "fp16": False,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "max_grad_norm": 1.0,
            "logging_steps": 10,
            "save_strategy": "steps",
            "save_steps": args.save_steps,
            "save_total_limit": 2,
            "eval_strategy": "steps",
            "eval_steps": args.save_steps,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "max_length": args.max_length,
            "dataloader_num_workers": 0,
            "dataloader_pin_memory": True,
            "remove_unused_columns": False,
            "class_balanced_sampling": not args.no_class_balanced_sampling,
            "seed": args.seed,
            "data_seed": args.seed,
        },
        "data": {
            "manifest_path": str(args.manifest),
            "case_count": len(records),
            "train_case_count": len(train_records),
            "validation_case_count": len(val_records),
            "test_case_count": len(test_records),
            "train_patient_count": len({x["patient_id"] for x in train_records}),
            "validation_patient_count": len({x["patient_id"] for x in val_records}),
            "test_patient_count": len({x["patient_id"] for x in test_records}),
            "train_subtype_counts": dict(Counter(x["subtype"] for x in train_records)),
            "tasks_per_case": ["classify", "joint"],
            "label_mapping": LABELS,
            "image_audit": image_audit,
            "debug_case_count_override": len(records) != 392,
        },
    }
    fingerprint_payload = {
        key: value for key, value in protocol_config.items()
        if key not in {"gpu", "torch_version", "python_version"}
    }
    config_fingerprint = _json_sha256(fingerprint_payload)
    protocol_config["config_fingerprint"] = config_fingerprint
    protocol_config["run_id"] = run_id
    protocol_config["model_dir"] = str(args.model_dir)

    resumable = _check_existing_run(drive_run, config_fingerprint)
    metadata_dir = local_run / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    write_json(metadata_dir / "run_config.json", protocol_config)
    write_json(metadata_dir / "label_mapping.json", {
        "labels": LABELS,
        "label_to_id": LABEL_TO_ID,
    })
    sync_file_to_drive(metadata_dir / "run_config.json", drive_run / "metadata" / "run_config.json")
    sync_file_to_drive(metadata_dir / "label_mapping.json", drive_run / "metadata" / "label_mapping.json")

    training_args = TrainingArguments(
        output_dir=str(local_run),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_steps=0.05,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=1.0,
        logging_strategy="steps",
        logging_steps=10,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        save_only_model=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        dataloader_drop_last=False,
        eval_accumulation_steps=1,
        seed=args.seed,
        data_seed=args.seed,
        run_name=run_id,
    )
    trainer = ClassBalancedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        callbacks=[
            DriveSyncCallback(
                drive_run_dir=drive_run,
                local_run_dir=local_run,
                keep_last_n=2,
                strict=True,
            )
        ],
        balanced_sampling=not args.no_class_balanced_sampling,
    )

    resume_checkpoint = restore_latest_checkpoint(drive_run, local_run) if resumable else None
    if resume_checkpoint:
        print(f"[Resume] Restored verified Drive checkpoint: {resume_checkpoint}", flush=True)
    else:
        print("[Resume] No compatible complete checkpoint; starting from base Hulu-Med weights.", flush=True)

    train_result = trainer.train(
        resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None
    )
    validation_metrics = trainer.evaluate()
    validation_metrics = {
        str(key): float(value) if isinstance(value, (int, float, np.number)) else str(value)
        for key, value in validation_metrics.items()
    }

    save_final_artifacts(
        trainer=trainer,
        processor=processor,
        local_run_dir=local_run,
        drive_run_dir=drive_run,
        train_metrics=train_result.metrics,
    )
    write_json(metadata_dir / "validation_metrics.json", validation_metrics)
    write_json(metadata_dir / "run_config.json", protocol_config)
    finalize_run(
        local_run_dir=local_run,
        drive_run_dir=drive_run,
        status="training_completed",
        metadata={
            "fold": args.fold,
            "global_step": int(trainer.state.global_step),
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "validation_metrics": validation_metrics,
            "config_fingerprint": config_fingerprint,
        },
    )
    print(f"[Complete] Hulu-Med training artifacts synced to: {drive_run}", flush=True)
    print("[Drive] Drive remains mounted. Run evaluate.py after training.", flush=True)


if __name__ == "__main__":
    main()
