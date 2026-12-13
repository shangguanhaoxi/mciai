#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EchoVLM V2 loading and language-only LoRA target discovery."""

from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
from transformers import AutoModelForMultimodalLM


def load_echovlm_model(model_dir: Path | str, *, training: bool, force_gpu: bool = False) -> Any:
    """Load the local EchoVLM V2 checkpoint in non-quantized BF16."""
    if not torch.cuda.is_available():
        raise RuntimeError("EchoVLM BF16 LoRA requires a CUDA GPU.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The current GPU does not support BF16.")
    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "local_files_only": True,
        "low_cpu_mem_usage": True,
    }
    if training or force_gpu:
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    else:
        kwargs["device_map"] = "auto"
    return AutoModelForMultimodalLM.from_pretrained(str(model_dir), **kwargs)


def find_language_linear_targets(model: torch.nn.Module) -> list[str]:
    """Return every Linear module under language_model, excluding visual and lm_head."""
    targets: list[str] = []
    for name, module in model.named_modules():
        lowered = name.lower()
        is_language = "language_model" in lowered
        is_vision = any(
            marker in lowered
            for marker in ("visual", "vision_tower", "vision_model", "vision_encoder")
        )
        if name and isinstance(module, torch.nn.Linear) and is_language and not is_vision and not lowered.endswith("lm_head"):
            targets.append(name)
    targets = sorted(set(targets))
    if not targets:
        sample = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)][:30]
        raise RuntimeError(
            "No language_model Linear modules were found for LoRA. "
            f"Sample Linear module names: {sample}"
        )
    return targets


def freeze_base_and_enable_inputs(model: Any) -> Any:
    """Freeze the complete base model; allow gradients to flow through input embeddings."""
    model.requires_grad_(False)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model
