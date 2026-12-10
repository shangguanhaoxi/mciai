#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3.5-9B 多模态 LoRA SFT 训练入口，支持患者级五折划分和 Drive 断点恢复。"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import transformers
import peft
from torch.utils.data import DataLoader, WeightedRandomSampler
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, EarlyStoppingCallback, Trainer, TrainingArguments

from finetune_config import build_run_id, mode_metadata, validate_finetune_mode
from model_utils import find_language_linear_targets, load_qwen_model, prepare_model_for_finetuning
from mask_auxiliary import (
    MaskDecoder, MaskSFTDataset, VisionFeatureCapture, binary_mask_loss,
    find_vision_linear_targets, patch_tokens_to_feature_maps,
)

from data_pipeline import LABELS, LABEL_TO_ID, MultimodalCollator, MultimodalSFTDataset
from drive_sync import (
    DriveSyncCallback,
    finalize_run,
    require_drive_mount,
    restore_latest_checkpoint,
    save_final_artifacts,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 Qwen3.5-9B 唾液腺超声多任务 LoRA baseline。")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/Qwen3.5-9B"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline/data_manifest/manifest.csv"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline/data_manifest/splits.json"),
    )
    parser.add_argument(
        "--drive-experiment-root",
        type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline"),
    )
    parser.add_argument("--local-run-root", type=Path, default=Path("/content/mciai_runs/qwen35_baseline"))
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument(
        "--finetune-mode", choices=("bf16_lora", "4bit_qlora"), default="bf16_lora",
        help="bf16_lora：非量化 BF16 LoRA；4bit_qlora：NF4 双重量化 QLoRA。",
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=float, default=10.0)
    parser.add_argument("--mask-loss-weight", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--max-train-examples", type=int, default=0, help="仅用于小规模冒烟测试；0 表示不限制。")
    parser.add_argument("--no-class-balanced-sampling", action="store_true")
    return parser.parse_args()


def load_manifest_records(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(path, dtype={"case_id": str, "patient_id": str})
    required = {
        "case_id", "patient_id", "gland_code", "subtype", "label_id",
        "outpatient_text", "report_text", "slots_json", "image_path",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest 缺少字段：{sorted(missing)}")
    records = frame.to_dict("records")
    for record in records:
        # 兼容旧 Manifest：历史过滤字段不再参与训练决策。
        record.pop("report_eligible", None)
        record.pop("needs_manual_check", None)
        record.pop("check_reason", None)
        record["slots"] = json.loads(record.pop("slots_json"))
        record["subtype"] = str(record["subtype"]).strip()
        record["label_id"] = int(record["label_id"])
        if record["subtype"] not in LABEL_TO_ID:
            raise ValueError(f"Manifest 存在未知标签：{record['case_id']} -> {record['subtype']}")
        if record["label_id"] != LABEL_TO_ID[record["subtype"]]:
            raise ValueError(f"Manifest 标签 ID 不一致：{record['case_id']}")
    return records


def load_fold_records(
    records: list[dict[str, Any]],
    split_path: Path,
    fold: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    fold_key = str(fold)
    if fold_key not in split.get("folds", {}):
        raise ValueError(f"splits.json 中不存在 fold={fold}")
    spec = split["folds"][fold_key]
    by_id = {str(r["case_id"]): r for r in records}
    train_ids = set(spec["train_case_ids"])
    val_ids = set(spec["validation_case_ids"])
    test_ids = set(spec["test_case_ids"])
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("当前 fold 的病例划分有交集。")
    if train_ids | val_ids | test_ids != set(by_id):
        raise RuntimeError("当前 fold 的病例集合没有完整覆盖 Manifest。")

    train_records = [by_id[x] for x in spec["train_case_ids"]]
    val_records = [by_id[x] for x in spec["validation_case_ids"]]
    test_records = [by_id[x] for x in spec["test_case_ids"]]

    train_patients = {str(r["patient_id"]) for r in train_records}
    val_patients = {str(r["patient_id"]) for r in val_records}
    test_patients = {str(r["patient_id"]) for r in test_records}
    if train_patients & val_patients or train_patients & test_patients or val_patients & test_patients:
        raise RuntimeError("检测到患者级数据泄漏。")
    return train_records, val_records, test_records


class ClassBalancedTrainer(Trainer):
    """按类别逆平方根频率采样，缓解五分类长尾；每轮样本数保持不变。"""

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
        return DataLoader(
            self.train_dataset,
            batch_size=self.args.train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            drop_last=self.args.dataloader_drop_last,
        )


class MaskAuxiliaryTrainer(ClassBalancedTrainer):
    """Joint Qwen SFT + training-only lesion-mask supervision."""

    def __init__(
        self,
        *args,
        mask_decoder: MaskDecoder,
        feature_capture: VisionFeatureCapture,
        mask_loss_weight: float = 0.5,
        **kwargs,
    ):
        if mask_loss_weight <= 0:
            raise ValueError("--mask-loss-weight 必须大于 0。")
        self.mask_decoder = mask_decoder
        self.feature_capture = feature_capture
        self.mask_loss_weight = float(mask_loss_weight)
        self._mask_loss_window: list[float] = []
        self._lm_loss_window: list[float] = []
        super().__init__(*args, **kwargs)

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch=None,
        **kwargs,
    ):
        inputs = dict(inputs)
        mask_targets = inputs.pop("mask_targets", None)
        self.feature_capture.clear()
        outputs = model(**inputs)
        loss = outputs.loss

        # Validation and test deliberately do not use mask targets or mask loss.
        if model.training:
            if mask_targets is None:
                raise RuntimeError("训练 batch 缺少 mask_targets；Mask 监督不能静默跳过。")
            patch_tokens = self.feature_capture.features
            if patch_tokens is None:
                raise RuntimeError("Vision Encoder hook 未捕获到 patch-level last_hidden_state。")
            image_grid_thw = inputs.get("image_grid_thw")
            if image_grid_thw is None:
                raise RuntimeError("Processor batch 缺少 image_grid_thw，无法重建空间特征图。")
            feature_maps = patch_tokens_to_feature_maps(patch_tokens, image_grid_thw)
            mask_logits = self.mask_decoder(
                feature_maps,
                output_size=(int(mask_targets.shape[-2]), int(mask_targets.shape[-1])),
            )
            aux_loss = binary_mask_loss(mask_logits, mask_targets)
            self._mask_loss_window.append(float(aux_loss.detach().cpu()))
            self._lm_loss_window.append(float(outputs.loss.detach().float().cpu()))
            loss = outputs.loss + self.mask_loss_weight * aux_loss

        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        logs = dict(logs)
        if self.model.training:
            if self._mask_loss_window:
                logs["mask_loss"] = sum(self._mask_loss_window) / len(self._mask_loss_window)
                self._mask_loss_window.clear()
            if self._lm_loss_window:
                logs["lm_loss"] = sum(self._lm_loss_window) / len(self._lm_loss_window)
                self._lm_loss_window.clear()
        else:
            # Never attach stale training-batch losses to validation metrics.
            self._mask_loss_window.clear()
            self._lm_loss_window.clear()
        return super().log(logs, *args, **kwargs)

    def _load_best_model(self):
        super()._load_best_model()
        checkpoint = self.state.best_model_checkpoint
        if checkpoint:
            decoder_checkpoint = Path(checkpoint) / "mask_decoder.pt"
            if not decoder_checkpoint.is_file():
                raise RuntimeError(
                    f"Best checkpoint 缺少 mask_decoder.pt：{decoder_checkpoint}"
                )
            decoder_state = torch.load(decoder_checkpoint, map_location="cpu", weights_only=True)
            self.mask_decoder.load_state_dict(decoder_state, strict=True)

    def save_model(self, output_dir=None, _internal_call=False):
        super().save_model(output_dir=output_dir, _internal_call=_internal_call)
        destination = Path(output_dir or self.args.output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        state = {
            name: tensor.detach().cpu()
            for name, tensor in self.mask_decoder.state_dict().items()
        }
        torch.save(state, destination / "mask_decoder.pt")



def main() -> None:
    args = parse_args()
    args.finetune_mode = validate_finetune_mode(args.finetune_mode)
    if args.mask_loss_weight <= 0:
        raise ValueError("--mask-loss-weight 必须大于 0。")
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU。请在 Colab 选择支持的 GPU Runtime。")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU 不支持 BF16。")

    require_drive_mount(args.drive_experiment_root)
    if not args.model_dir.is_dir():
        raise FileNotFoundError(
            f"本地模型目录不存在：{args.model_dir}。"
            "请先运行 run_experiment.py 复制 Drive 模型，或手动 rsync。"
        )
    if not args.manifest.is_file() or not args.splits.is_file():
        raise FileNotFoundError("Manifest 或 splits.json 不存在，请先运行 build_manifest.py。")

    run_id = args.run_id or build_run_id(args.finetune_mode, "mask_aux_v1", args.seed, args.fold)
    local_run = args.local_run_root / run_id
    drive_run = args.drive_experiment_root / run_id
    local_run.mkdir(parents=True, exist_ok=True)
    require_drive_mount(drive_run)

    records = load_manifest_records(args.manifest)
    train_records, val_records, test_records = load_fold_records(records, args.splits, args.fold)
    missing_masks = [
        str(record.get("case_id", ""))
        for record in train_records
        if str(record.get("mask_exists", "")).strip().lower() not in {"true", "1", "yes"}
        or not Path(str(record.get("mask_path", ""))).is_file()
    ]
    if missing_masks:
        raise RuntimeError(
            f"Mask 训练要求所有训练病例均有可读取的 .seg.nrrd；缺失 {len(missing_masks)} 例："
            f"{missing_masks[:20]}"
        )
    if args.max_train_examples > 0:
        train_records = train_records[: args.max_train_examples]
        val_records = val_records[: max(1, min(len(val_records), args.max_train_examples // 4 or 1))]
    if not train_records or not val_records:
        raise RuntimeError("训练集或验证集为空。")

    print(
        f"[数据] fold={args.fold} train_cases={len(train_records)} "
        f"val_cases={len(val_records)} test_cases={len(test_records)}"
    )
    print(f"[数据] 训练集分类标签：{dict(Counter(r['subtype'] for r in train_records))}")
    print(f"[数据] 联合生成训练病例：{len(train_records)}（全部训练病例）")

    print("[加载] 正在加载 AutoProcessor……")
    processor = AutoProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    print(f"[加载] 正在加载 Qwen3.5-9B，微调模式：{args.finetune_mode}……")
    model = load_qwen_model(args.model_dir, args.finetune_mode, training=True)
    model.config.use_cache = False
    model = prepare_model_for_finetuning(model, args.finetune_mode)

    language_targets = find_language_linear_targets(model, args.finetune_mode)
    vision_targets = find_vision_linear_targets(model, args.finetune_mode)
    target_modules = sorted(set(language_targets + vision_targets))
    adapter_name = "QLoRA" if args.finetune_mode == "4bit_qlora" else "LoRA"
    print(
        f"[{adapter_name}] 语言模型 {len(language_targets)} 层 + "
        f"视觉编码器 {len(vision_targets)} 层注入 Adapter。"
    )
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=target_modules,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    vision_hidden_size = int(model.get_base_model().config.vision_config.hidden_size)
    mask_decoder = MaskDecoder(in_channels=vision_hidden_size)
    model.add_module("mask_decoder", mask_decoder)
    visual_module = model.get_base_model().model.visual
    feature_capture = VisionFeatureCapture(visual_module)
    model.print_trainable_parameters()
    vision_lora_trainable = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and "visual" in name.lower() and "lora_" in name.lower()
    ]
    vision_base_trainable = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and "visual" in name.lower() and "lora_" not in name.lower()
    ]
    if not vision_lora_trainable or vision_base_trainable:
        raise RuntimeError(
            "视觉 Adapter 状态异常：必须有可训练 Vision LoRA，且不能意外解冻视觉基座参数。"
            f" lora={vision_lora_trainable[:5]}, base={vision_base_trainable[:5]}"
        )

    train_dataset = MaskSFTDataset(train_records, processor, args.max_length, include_joint=True)
    val_dataset = MultimodalSFTDataset(val_records, processor, args.max_length, include_joint=True)
    collator = MultimodalCollator(processor)
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError("多任务数据集为空。")
    print(
        f"[数据] SFT examples train={len(train_dataset)} val={len(val_dataset)} "
        f"(classify + joint-report samples for every case)"
    )

    run_metadata = {
        "run_id": run_id,
        "fold": args.fold,
        "seed": args.seed,
        "model_id": "Qwen/Qwen3.5-9B",
        "model_dir": str(args.model_dir),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "python_version": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        **mode_metadata(args.finetune_mode),
        "precision": "bfloat16",
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_module_count": len(target_modules),
            "target_module_sample": target_modules[:30],
        },
        "training": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "save_strategy": "epoch",
            "max_length": args.max_length,
            "class_balanced_sampling": not args.no_class_balanced_sampling,
        },
        "data": {
            "manifest": str(args.manifest),
            "train_case_count": len(train_records),
            "validation_case_count": len(val_records),
            "test_case_count": len(test_records),
            "train_patient_count": len({r["patient_id"] for r in train_records}),
            "validation_patient_count": len({r["patient_id"] for r in val_records}),
            "test_patient_count": len({r["patient_id"] for r in test_records}),
            "train_subtype_counts": dict(Counter(r["subtype"] for r in train_records)),
            "train_joint_generation_case_count": len(train_records),
            "label_mapping": LABELS,
            "mask_used_by_this_run": True,
            "mask_supervision": {
                "target": "binary lesion mask from .seg.nrrd",
                "decoder": "Qwen vision last_hidden_state patch grid",
                "loss": "0.5 * BCEWithLogits + 0.5 * soft Dice",
                "loss_weight": args.mask_loss_weight,
                "inference_requires_mask": False,
                "vision_lora_enabled": True,
                "vision_lora_target_module_count": len(vision_targets),
            },
            "finetune_mode": args.finetune_mode,
        },
    }
    metadata_dir = local_run / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    write_json(metadata_dir / "run_config.json", run_metadata)
    write_json(metadata_dir / "label_mapping.json", {"labels": LABELS, "label_to_id": LABEL_TO_ID})

    training_args = TrainingArguments(
        output_dir=str(local_run),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.05,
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
        eval_strategy="epoch",
        save_strategy="epoch",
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

    trainer = MaskAuxiliaryTrainer(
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
            ),
            EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.0),
        ],
        balanced_sampling=not args.no_class_balanced_sampling,
        mask_decoder=mask_decoder,
        feature_capture=feature_capture,
        mask_loss_weight=args.mask_loss_weight,
    )

    # 将本次运行配置先同步到云端；后续每次 on_save 同步完整训练状态。
    from drive_sync import sync_directory_to_drive
    sync_directory_to_drive(metadata_dir, drive_run / "metadata")

    resume_checkpoint = restore_latest_checkpoint(drive_run, local_run)
    if resume_checkpoint:
        decoder_checkpoint = resume_checkpoint / "mask_decoder.pt"
        if not decoder_checkpoint.is_file():
            raise RuntimeError(
                f"Mask Checkpoint 缺少 mask_decoder.pt，拒绝不完整恢复：{resume_checkpoint}"
            )
        decoder_state = torch.load(decoder_checkpoint, map_location="cpu", weights_only=True)
        mask_decoder.load_state_dict(decoder_state, strict=True)
        print(f"[恢复] 从 Drive 恢复完整 Mask Checkpoint：{resume_checkpoint}")
    else:
        print("[恢复] 没有可用的完整远端 Checkpoint，从头训练。")

    train_result = trainer.train(
        resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None
    )
    validation_metrics = trainer.evaluate()
    validation_metrics = {str(k): float(v) if isinstance(v, (int, float, np.number)) else str(v)
                          for k, v in validation_metrics.items()}

    save_final_artifacts(
        trainer=trainer,
        processor=processor,
        local_run_dir=local_run,
        drive_run_dir=drive_run,
        train_metrics=train_result.metrics,
    )
    write_json(metadata_dir / "validation_metrics.json", validation_metrics)
    write_json(metadata_dir / "run_config.json", run_metadata)
    finalize_run(
        local_run_dir=local_run,
        drive_run_dir=drive_run,
        status="training_completed",
        metadata={
            "fold": args.fold,
            "global_step": int(trainer.state.global_step),
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "validation_metrics": validation_metrics,
        },
    )
    print(f"[完成] 训练结果已同步到：{drive_run}")
    print("[提示] Drive 仍保持挂载；测试完成后由 evaluate.py / run_experiment.py 统一刷新并卸载。")


if __name__ == "__main__":
    main()
