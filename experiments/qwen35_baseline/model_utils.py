#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3.5 模型加载、量化和 LoRA 目标层选择的共享实现。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

from finetune_config import validate_finetune_mode


def build_quantization_config(finetune_mode: str) -> BitsAndBytesConfig | None:
    """为指定模式创建量化配置；BF16 LoRA 不进行量化。"""
    mode = validate_finetune_mode(finetune_mode)
    if mode == "bf16_lora":
        return None

    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "4bit_qlora 需要 bitsandbytes。请执行 "
            "pip install -r experiments/qwen35_baseline/requirements-colab.txt。"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("4bit_qlora 需要 CUDA GPU。")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU 不支持 BF16，不能使用本工程的 4bit_qlora 配置。")

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_qwen_model(
    model_dir: Path | str,
    finetune_mode: str,
    *,
    training: bool,
    force_gpu: bool = False,
) -> Any:
    """加载 BF16 或 NF4 4-bit 基座；训练时将单卡模型显式放在当前 GPU。"""
    mode = validate_finetune_mode(finetune_mode)
    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "local_files_only": True,
        "low_cpu_mem_usage": True,
    }

    quantization_config = build_quantization_config(mode)
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config

    if training or force_gpu:
        # 训练是单 GPU 场景。避免 device_map='auto' 将部分模块分派到 CPU。
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    else:
        # 评估仅做前向生成，可使用 Accelerate 的自动设备放置。
        kwargs["device_map"] = "auto"

    return Qwen3_5ForConditionalGeneration.from_pretrained(str(model_dir), **kwargs)


def prepare_model_for_finetuning(model: Any, finetune_mode: str) -> Any:
    """冻结基座并为两种模式准备输入梯度；QLoRA 使用 PEFT 的 k-bit 准备函数。"""
    mode = validate_finetune_mode(finetune_mode)
    if mode == "4bit_qlora":
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=False,
        )
    else:
        for parameter in model.parameters():
            parameter.requires_grad = False

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model


def find_language_linear_targets(model: torch.nn.Module, finetune_mode: str) -> list[str]:
    """只选择 language_model 内的 Linear 层；兼容 bitsandbytes Linear4bit。"""
    mode = validate_finetune_mode(finetune_mode)
    linear_types: tuple[type, ...] = (torch.nn.Linear,)
    if mode == "4bit_qlora":
        try:
            from bitsandbytes.nn import Linear4bit
        except ImportError as exc:
            raise RuntimeError("找不到 bitsandbytes.nn.Linear4bit，请检查 bitsandbytes 安装。") from exc
        linear_types = linear_types + (Linear4bit,)

    targets: list[str] = []
    for name, module in model.named_modules():
        lowered = name.lower()
        is_language = "language_model" in lowered
        is_vision = any(
            marker in lowered
            for marker in ("visual", "vision_tower", "vision_model", "vision_encoder")
        )
        if (
            name
            and isinstance(module, linear_types)
            and is_language
            and not is_vision
            and not lowered.endswith("lm_head")
        ):
            targets.append(name)

    targets = sorted(set(targets))
    if not targets:
        raise RuntimeError(
            "没有找到 language_model 内可注入 LoRA 的 Linear 模块；"
            "请检查模型结构、量化模式和 Transformers/bitsandbytes 版本。"
        )
    return targets
