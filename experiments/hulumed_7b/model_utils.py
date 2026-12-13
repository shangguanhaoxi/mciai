#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Hulu-Med-7B loading and Qwen2-decoder-only LoRA utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoProcessor


MODEL_ID = "ZJU-AI4H/Hulu-Med-7B"
MODEL_TYPE = "hulumed_qwen2"


def require_bf16_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Hulu-Med BF16 LoRA requires a CUDA GPU.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "The current GPU does not support BF16. Do not silently switch to FP16 or QLoRA; "
            "use a BF16-capable GPU such as L4 or A100."
        )


def load_hulumed_processor(model_dir: str | Path, *, local_files_only: bool = True) -> Any:
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Hulu-Med model directory does not exist: {model_dir}")
    processor = AutoProcessor.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if processor.__class__.__name__ != "HulumedProcessor":
        raise RuntimeError(
            f"Expected official HulumedProcessor, got {processor.__class__.__name__}. "
            "Check that the complete official model repository was downloaded."
        )
    return processor


def load_hulumed_model(
    model_dir: str | Path,
    *,
    training: bool,
    local_files_only: bool = True,
) -> Any:
    require_bf16_cuda()
    model_dir = Path(model_dir)
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing Hulu-Med config.json in {model_dir}")
    if not (model_dir / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {model_dir}")

    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
        "local_files_only": local_files_only,
    }
    if training:
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    else:
        kwargs["device_map"] = {"": torch.cuda.current_device()}

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **kwargs)
    if getattr(model.config, "model_type", None) != MODEL_TYPE:
        raise RuntimeError(
            f"Unexpected model_type={getattr(model.config, 'model_type', None)!r}; "
            f"expected {MODEL_TYPE!r}."
        )
    if model.__class__.__name__ != "HulumedQwen2ForCausalLM":
        raise RuntimeError(
            f"Unexpected model class {model.__class__.__name__}; expected HulumedQwen2ForCausalLM."
        )
    return model


def _get_decoder_layers(model: nn.Module) -> nn.Module:
    if not hasattr(model, "get_model"):
        raise RuntimeError("Hulu-Med model does not expose get_model().")
    core = model.get_model()
    layers = getattr(core, "layers", None)
    if layers is None or len(layers) == 0:
        raise RuntimeError("Could not locate the Qwen2 decoder at model.get_model().layers.")
    if getattr(core, "vision_encoder", None) is None:
        raise RuntimeError("Hulu-Med vision_encoder was not found.")
    if getattr(core, "mm_projector", None) is None:
        raise RuntimeError("Hulu-Med mm_projector was not found.")
    return layers


def find_decoder_linear_targets(model: nn.Module) -> list[str]:
    """Return exact module paths for every Linear layer inside Qwen2 decoder blocks only."""
    decoder_layers = _get_decoder_layers(model)
    decoder_module_ids = {id(module) for module in decoder_layers.modules()}

    targets = [
        name
        for name, module in model.named_modules()
        if name
        and id(module) in decoder_module_ids
        and isinstance(module, nn.Linear)
        and not name.lower().endswith("lm_head")
    ]
    targets = sorted(set(targets))
    if not targets:
        linear_sample = [
            name for name, module in model.named_modules()
            if isinstance(module, nn.Linear)
        ][:40]
        raise RuntimeError(
            "No decoder Linear modules were found. "
            f"Sample Linear paths in this checkpoint: {linear_sample}"
        )

    forbidden = ("vision_encoder", "mm_projector", "lm_head")
    invalid = [name for name in targets if any(token in name.lower() for token in forbidden)]
    if invalid:
        raise RuntimeError(f"Visual/projector/lm_head modules entered LoRA targets: {invalid[:10]}")
    return targets


def freeze_base_model(model: nn.Module) -> nn.Module:
    """Freeze all base weights before PEFT wraps the selected decoder Linear modules."""
    model.requires_grad_(False)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False
    return model


def assert_lora_scope(model: nn.Module) -> dict[str, int]:
    """Fail if any non-LoRA parameter or visual/projector parameter is trainable."""
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    unexpected = [
        name for name in trainable
        if "lora_A" not in name and "lora_B" not in name
    ]
    if unexpected:
        raise RuntimeError(f"Unexpected trainable base parameters: {unexpected[:20]}")

    forbidden_trainable = [
        name for name in trainable
        if any(token in name.lower() for token in ("vision_encoder", "mm_projector", "lm_head"))
    ]
    if forbidden_trainable:
        raise RuntimeError(f"Vision/projector/lm_head parameters are trainable: {forbidden_trainable[:20]}")

    # PEFT wraps the custom model; inspect the unwrapped Hulu-Med base model.
    lora_layers = [
        name for name, module in model.named_modules()
        if hasattr(module, "lora_A") and hasattr(module, "lora_B")
    ]
    if not lora_layers:
        raise RuntimeError("No PEFT LoRA layers were injected into the model.")

    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    vision = base_model.get_model().get_vision_encoder()
    projector = base_model.get_model().get_mm_projector()
    if any(parameter.requires_grad for parameter in vision.parameters()):
        raise RuntimeError("Hulu-Med vision encoder must remain frozen.")
    if any(parameter.requires_grad for parameter in projector.parameters()):
        raise RuntimeError("Hulu-Med multimodal projector must remain frozen.")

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
