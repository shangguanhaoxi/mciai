#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EchoVLM V2 BF16 LoRA training on the shared MCIAI dual-image protocol."""

from __future__ import annotations
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import platform
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import transformers
import peft
from torch.utils.data import DataLoader, WeightedRandomSampler
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Trainer, TrainingArguments

# Reuse the baseline's data, prompts, collator and Drive persistence, not its model loader.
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
# Override only this EchoVLM process; leave the shared Qwen3.5 implementation unchanged.
baseline_data_pipeline.apply_chat_template = apply_echovlm_chat_template
from data_pipeline import LABELS, LABEL_TO_ID, MultimodalCollator, MultimodalSFTDataset
from dual_image_io import INPUT_PROTOCOL, audit_images
from drive_sync import (
    DriveSyncCallback, finalize_run, require_drive_mount,
    restore_latest_checkpoint, save_final_artifacts,
    sync_directory_to_drive, write_json,
)
from data_access import load_fold_records, load_manifest_records
from model_utils import find_language_linear_targets, freeze_base_and_enable_inputs, load_echovlm_model

MODEL_ID = "chaoyinshe/EchoVLM_V2_lingshu_base_7b_instruct_preview"
MIN_PIXELS = 64 * 28 * 28
MAX_PIXELS = 256 * 28 * 28


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EchoVLM V2 with BF16 LoRA.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/drive/MyDrive/data/echovlm_v2_7b"))
    parser.add_argument("--manifest", type=Path, default=Path("/content/mciai_dataset/manifest.csv"))
    parser.add_argument("--splits", type=Path, default=Path("/content/mciai_dataset/splits.json"))
    parser.add_argument("--drive-experiment-root", type=Path, default=Path("/content/drive/MyDrive/data/experiments/echovlm_v2_7b"))
    parser.add_argument("--local-run-root", type=Path, default=Path("/content/mciai_runs/echovlm_v2_7b"))
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--finetune-mode", choices=("bf16_lora",), default="bf16_lora")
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
    parser.add_argument("--max-train-examples", type=int, default=0)
    parser.add_argument("--no-class-balanced-sampling", action="store_true")
    return parser.parse_args()


class ClassBalancedTrainer(Trainer):
    """Same inverse-square-root class sampler used by the current Qwen3.5 baseline."""
    def __init__(self, *args, balanced_sampling: bool = True, **kwargs):
        self.balanced_sampling = balanced_sampling
        super().__init__(*args, **kwargs)

    def get_train_dataloader(self) -> DataLoader:
        if not self.balanced_sampling or not hasattr(self.train_dataset, "class_ids"):
            return super().get_train_dataloader()
        class_ids = list(self.train_dataset.class_ids)
        counts = Counter(class_ids)
        weights = torch.tensor([1.0 / math.sqrt(counts[label]) for label in class_ids], dtype=torch.double)
        sampler = WeightedRandomSampler(
            weights=weights, num_samples=len(class_ids), replacement=True,
            generator=torch.Generator().manual_seed(int(self.args.seed)),
        )
        return DataLoader(
            self.train_dataset, batch_size=self.args.train_batch_size, sampler=sampler,
            collate_fn=self.data_collator, num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory, drop_last=self.args.dataloader_drop_last,
        )


def main() -> None:
    args = parse_args()
    if args.finetune_mode != "bf16_lora":
        raise ValueError("EchoVLM comparison runs are restricted to non-quantized BF16 LoRA.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("EchoVLM BF16 LoRA requires a BF16-capable CUDA GPU (e.g. A100).")
    if args.fold not in range(5) or args.max_train_examples < 0:
        raise ValueError("Invalid fold or max-train-examples value.")

    require_drive_mount(args.drive_experiment_root)
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"EchoVLM model directory not found: {args.model_dir}")
    if not args.manifest.is_file() or not args.splits.is_file():
        raise FileNotFoundError("Manifest or splits.json does not exist.")

    run_id = args.run_id or f"echovlm_v2_7b_bf16_lora_r{args.lora_r}_dual_image_v1_seed{args.seed}_fold{args.fold}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id) or "dual_image" not in run_id:
        raise ValueError("run-id must be a safe directory name and contain 'dual_image'.")
    local_run = args.local_run_root / run_id
    drive_run = args.drive_experiment_root / run_id
    local_run.mkdir(parents=True, exist_ok=True)
    require_drive_mount(drive_run)

    records = load_manifest_records(args.manifest)
    train_records, val_records, test_records = load_fold_records(records, args.splits, args.fold)
    if args.max_train_examples:
        train_records = train_records[:args.max_train_examples]
        val_records = val_records[:max(1, min(len(val_records), args.max_train_examples // 4 or 1))]
    if not train_records or not val_records:
        raise RuntimeError("Train or validation split is empty.")

    audit_records = records if args.audit_all_images else [train_records[0], val_records[0]]
    print(f"[Image audit] {len(audit_records)} cases; remaining pairs are checked on access.", flush=True)
    audit_images(audit_records)
    print(f"[Data] fold={args.fold} train={len(train_records)} validation={len(val_records)} test={len(test_records)}")
    print(f"[Data] training subtype counts: {dict(Counter(r['subtype'] for r in train_records))}")

    print("[Load] Loading EchoVLM AutoProcessor from Drive...")
    processor = AutoProcessor.from_pretrained(
        str(args.model_dir), local_files_only=True,
        min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
    )
    print("[Load] Loading EchoVLM V2 in BF16...")
    model = load_echovlm_model(args.model_dir, training=True)
    model.config.use_cache = False
    model = freeze_base_and_enable_inputs(model)

    target_modules = find_language_linear_targets(model)
    lora_config = LoraConfig(
        task_type="CAUSAL_LM", target_modules=target_modules,
        r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout, bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    vision_trainable = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and any(
            key in name.lower() for key in ("visual", "vision_tower", "vision_model", "vision_encoder")
        )
    ]
    if vision_trainable:
        raise RuntimeError(f"Vision parameters unexpectedly trainable: {vision_trainable[:10]}")

    train_dataset = MultimodalSFTDataset(train_records, processor, args.max_length, include_joint=True)
    val_dataset = MultimodalSFTDataset(val_records, processor, args.max_length, include_joint=True)
    collator = MultimodalCollator(processor)
    for dataset in (train_dataset, val_dataset):
        for index in range(min(2, len(dataset))):
            item = dataset[index]
            print(
                f"[dual-image check] grid={item['image_grid_thw'].tolist()} "
                f"tokens={item['input_ids'].shape[-1]} supervised={int((item['labels'] != -100).sum())}",
                flush=True,
            )
    if not len(train_dataset) or not len(val_dataset):
        raise RuntimeError("The multimodal SFT dataset is empty.")

    run_metadata = {
        "run_id": run_id, "model_id": MODEL_ID, "model_dir": str(args.model_dir),
        "input_protocol": INPUT_PROTOCOL, "fold": args.fold, "seed": args.seed,
        "precision": "bfloat16", "finetune_mode": "bf16_lora", "quantization": None,
        "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
        "peft_version": peft.__version__, "python_version": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "processor_pixels": {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
        "lora": {
            "r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout,
            "bias": "none", "target_scope": "all Linear modules under language_model; vision and lm_head excluded",
            "target_module_count": len(target_modules), "target_module_sample": target_modules[:30],
        },
        "training": {
            "epochs": args.epochs, "learning_rate": args.learning_rate, "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps, "save_steps": args.save_steps,
            "max_length": args.max_length, "class_balanced_sampling": not args.no_class_balanced_sampling,
            "weight_decay": 0.01, "warmup_steps": 0.05,
            "optimizer": "adamw_torch", "lr_scheduler_type": "cosine",
            "gradient_checkpointing": True, "bf16": True, "fp16": False,
            "best_checkpoint_metric": "eval_loss",
        },
        "data": {
            "manifest": str(args.manifest), "train_case_count": len(train_records),
            "validation_case_count": len(val_records), "test_case_count": len(test_records),
            "train_patient_count": len({r["patient_id"] for r in train_records}),
            "validation_patient_count": len({r["patient_id"] for r in val_records}),
            "test_patient_count": len({r["patient_id"] for r in test_records}),
            "train_subtype_counts": dict(Counter(r["subtype"] for r in train_records)),
            "sft_tasks_per_case": ["classify", "joint"], "label_mapping": LABELS,
        },
    }
    metadata_dir = local_run / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    write_json(metadata_dir / "run_config.json", run_metadata)
    write_json(metadata_dir / "label_mapping.json", {"labels": LABELS, "label_to_id": LABEL_TO_ID})
    sync_directory_to_drive(metadata_dir, drive_run / "metadata")

    # Keep this Trainer configuration aligned with the currently running Qwen3.5 baseline.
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
        model=model, args=training_args, train_dataset=train_dataset,
        eval_dataset=val_dataset, data_collator=collator,
        callbacks=[DriveSyncCallback(
            drive_run_dir=drive_run, local_run_dir=local_run, keep_last_n=2, strict=True,
        )],
        balanced_sampling=not args.no_class_balanced_sampling,
    )

    resume_checkpoint = restore_latest_checkpoint(drive_run, local_run)
    if resume_checkpoint:
        print(f"[Resume] Restored complete Drive checkpoint: {resume_checkpoint}")
    else:
        print("[Resume] No complete remote checkpoint; starting from base EchoVLM weights.")
    train_result = trainer.train(
        resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None
    )
    validation_metrics = trainer.evaluate()
    validation_metrics = {
        str(key): float(value) if isinstance(value, (int, float, np.number)) else str(value)
        for key, value in validation_metrics.items()
    }
    save_final_artifacts(
        trainer=trainer, processor=processor, local_run_dir=local_run,
        drive_run_dir=drive_run, train_metrics=train_result.metrics,
    )
    write_json(metadata_dir / "validation_metrics.json", validation_metrics)
    write_json(metadata_dir / "run_config.json", run_metadata)
    finalize_run(
        local_run_dir=local_run, drive_run_dir=drive_run, status="training_completed",
        metadata={
            "fold": args.fold, "global_step": int(trainer.state.global_step),
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "validation_metrics": validation_metrics,
        },
    )
    print(f"[Complete] EchoVLM training artifacts synced to: {drive_run}")
    print("[Drive] Drive remains mounted; run evaluate.py after training.")


if __name__ == "__main__":
    main()
