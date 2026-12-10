#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Preflight for Qwen3.5 Vision LoRA + training-only NRRD mask supervision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor
from PIL import Image

from finetune_config import mode_metadata, validate_finetune_mode
from model_utils import find_language_linear_targets, load_qwen_model, prepare_model_for_finetuning
from mask_auxiliary import (
    MaskDecoder,
    VisionFeatureCapture,
    binary_mask_loss,
    find_vision_linear_targets,
    patch_tokens_to_feature_maps,
    read_nrrd_binary_mask,
)
from preflight import check_environment, check_model_snapshot, build_messages


def parse_args():
    parser = argparse.ArgumentParser(description="Mask auxiliary preflight.")
    parser.add_argument("--finetune-mode", choices=("bf16_lora", "4bit_qlora"), default="4bit_qlora")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sample-image", type=Path, required=True)
    parser.add_argument("--sample-mask", type=Path, required=True)
    parser.add_argument("--mask-loss-weight", type=float, default=0.5)
    parser.add_argument("--report", type=Path, default=Path("preflight_mask_report.json"))
    return parser.parse_args()


def main():
    args = parse_args()
    mode = validate_finetune_mode(args.finetune_mode)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Mask preflight 需要支持 BF16 的 CUDA GPU。")
    if args.mask_loss_weight <= 0:
        raise ValueError("--mask-loss-weight 必须大于 0。")

    environment = check_environment()
    snapshot = check_model_snapshot(args.model_dir)

    with Image.open(args.sample_image) as source:
        image = source.convert("RGB")
    mask = read_nrrd_binary_mask(args.sample_mask, image.size).unsqueeze(0).cuda()
    processor = AutoProcessor.from_pretrained(str(args.model_dir), local_files_only=True)

    model = load_qwen_model(args.model_dir, mode, training=True)
    model.config.use_cache = False
    model = prepare_model_for_finetuning(model, mode)

    language_targets = find_language_linear_targets(model, mode)
    vision_targets = find_vision_linear_targets(model, mode)
    targets = sorted(set(language_targets + vision_targets))
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=targets,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    decoder = MaskDecoder(in_channels=int(model.get_base_model().config.vision_config.hidden_size))
    model.add_module("mask_decoder", decoder)
    capture = VisionFeatureCapture(model.get_base_model().model.visual)

    messages = build_messages(image)
    try:
        batch = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
    except TypeError:
        batch = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
    batch = {
        key: value.cuda() if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    if "pixel_values" not in batch or "image_grid_thw" not in batch:
        raise RuntimeError("Processor 未返回 pixel_values 和 image_grid_thw。")

    labels = batch["input_ids"].clone()
    model.train()
    model.zero_grad(set_to_none=True)
    capture.clear()
    outputs = model(**batch, labels=labels, use_cache=False)
    if outputs.loss is None or not torch.isfinite(outputs.loss):
        raise RuntimeError("Qwen SFT preflight loss 无效。")
    if capture.features is None:
        raise RuntimeError("未捕获到 Vision Encoder patch features。")

    feature_maps = patch_tokens_to_feature_maps(capture.features, batch["image_grid_thw"])
    logits = decoder(feature_maps, output_size=(image.height, image.width))
    aux_loss = binary_mask_loss(logits, mask)
    total_loss = outputs.loss + args.mask_loss_weight * aux_loss
    if not torch.isfinite(total_loss):
        raise RuntimeError("联合 SFT + Mask loss 无效。")
    vision_lora_parameters = [
        parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad and "visual" in name.lower() and "lora_" in name.lower()
    ]
    if not vision_lora_parameters:
        raise RuntimeError("没有找到可训练的 Vision LoRA 参数。")
    mask_only_gradients = torch.autograd.grad(
        aux_loss, vision_lora_parameters, retain_graph=True, allow_unused=True
    )
    if not any(
        gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
        for gradient in mask_only_gradients
    ):
        raise RuntimeError("Mask loss 本身没有向 Vision LoRA 传播非零梯度。")
    total_loss.backward()

    vision_lora_with_grad = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and "visual" in name.lower()
        and "lora_" in name.lower() and parameter.grad is not None
    ]
    decoder_with_grad = [
        name for name, parameter in decoder.named_parameters()
        if parameter.grad is not None
    ]
    if not vision_lora_with_grad:
        raise RuntimeError("Mask 反向传播后 Vision LoRA 没有梯度。")
    if not decoder_with_grad:
        raise RuntimeError("Mask Decoder 没有获得梯度。")

    torch.cuda.synchronize()
    report = {
        "status": "passed",
        "model": "Qwen/Qwen3.5-9B",
        "finetune_mode": mode,
        **environment,
        "snapshot": snapshot,
        "lora": {
            "language_target_count": len(language_targets),
            "vision_target_count": len(vision_targets),
            "vision_lora_parameters_with_grad": len(vision_lora_with_grad),
        },
        "mask": {
            "sample_mask": str(args.sample_mask.resolve()),
            "mask_shape": list(mask.shape),
            "foreground_ratio": float(mask.mean().detach().cpu()),
            "feature_map_shape": list(feature_maps.shape),
            "logits_shape": list(logits.shape),
            "mask_loss": float(aux_loss.detach().float().cpu()),
            "loss_weight": args.mask_loss_weight,
            "decoder_parameters_with_grad": len(decoder_with_grad),
            "inference_requires_mask": False,
        },
        "loss": {
            "sft_loss": float(outputs.loss.detach().float().cpu()),
            "combined_loss": float(total_loss.detach().float().cpu()),
        },
        "peak_cuda_memory_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "mode_metadata": mode_metadata(mode),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    capture.close()


if __name__ == "__main__":
    main()
