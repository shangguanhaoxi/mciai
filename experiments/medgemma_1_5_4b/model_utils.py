#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MedGemma 1.5 loading and language-only LoRA target discovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "google/medgemma-1.5-4b-it"


def require_bf16_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("MedGemma BF16 LoRA requires a CUDA GPU.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "The current GPU does not support BF16. Do not silently switch to FP16 or QLoRA; "
            "use a BF16-capable GPU such as L4 or A100."
        )


def load_medgemma_processor(model_dir: str | Path, *, local_files_only: bool = True) -> Any:
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"MedGemma model directory does not exist: {model_dir}")
    processor = AutoProcessor.from_pretrained(
        str(model_dir),
        local_files_only=local_files_only,
    )
    if not callable(getattr(processor, "apply_chat_template", None)):
        raise RuntimeError("Loaded MedGemma processor does not expose apply_chat_template().")
    if not hasattr(processor, "image_processor") or not hasattr(processor, "tokenizer"):
        raise RuntimeError("Loaded checkpoint is missing the expected image processor or tokenizer.")
    processor.tokenizer.padding_side = "right"
    return processor


def load_medgemma_model(
    model_dir: str | Path,
    *,
    training: bool,
    local_files_only: bool = True,
) -> Any:
    require_bf16_cuda()
    model_dir = Path(model_dir)
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing MedGemma config.json in {model_dir}")

    import json
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "gemma3":
        raise RuntimeError(
            f"Unexpected model_type={config.get('model_type')!r}; expected 'gemma3'."
        )

    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
        "local_files_only": local_files_only,
    }
    kwargs["device_map"] = {"": torch.cuda.current_device()}
    model = AutoModelForImageTextToText.from_pretrained(str(model_dir), **kwargs)
    if getattr(model.config, "model_type", None) != "gemma3":
        raise RuntimeError(
            f"Loaded model_type={getattr(model.config, 'model_type', None)!r}, expected 'gemma3'."
        )
    return model


def find_language_linear_targets(model: nn.Module) -> list[str]:
    """Return every Linear module under language_model, excluding vision and lm_head."""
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
            and isinstance(module, nn.Linear)
            and is_language
            and not is_vision
            and not lowered.endswith("lm_head")
        ):
            targets.append(name)
    targets = sorted(set(targets))
    if not targets:
        sample = [
            name for name, module in model.named_modules()
            if isinstance(module, nn.Linear)
        ][:40]
        raise RuntimeError(
            "No language_model Linear modules were found for LoRA. "
            f"Sample Linear module names: {sample}"
        )
    return targets


def freeze_base_and_enable_inputs(model: Any) -> Any:
    model.requires_grad_(False)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False
    return model


def assert_lora_scope(model: nn.Module) -> dict[str, int]:
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    unexpected = [
        name for name in trainable
        if "lora_A" not in name and "lora_B" not in name
    ]
    if unexpected:
        raise RuntimeError(f"Unexpected trainable base parameters: {unexpected[:20]}")

    forbidden_tokens = (
        "vision_tower", "vision_model", "vision_encoder", "visual",
        "multi_modal_projector", "mm_projector", "lm_head",
    )
    forbidden = [
        name for name in trainable
        if any(token in name.lower() for token in forbidden_tokens)
    ]
    if forbidden:
        raise RuntimeError(f"Vision/projector/lm_head parameters are trainable: {forbidden[:20]}")

    lora_layers = [
        name for name, module in model.named_modules()
        if hasattr(module, "lora_A") and hasattr(module, "lora_B")
    ]
    if not lora_layers:
        raise RuntimeError("No PEFT LoRA layers were injected into the model.")

    return {
        "lora_layer_count": len(lora_layers),
        "trainable_parameter_tensors": len(trainable),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "frozen_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if not parameter.requires_grad
        ),
    }
