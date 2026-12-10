#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3.5-9B 本地权重检查、LoRA 注入与单图反向传播冒烟测试。"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import transformers
import peft
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


MODEL_ID = "Qwen/Qwen3.5-9B"

REQUIRED_FILES = [
    "config.json",
    "model.safetensors.index.json",
    "model.safetensors-00001-of-00004.safetensors",
    "model.safetensors-00002-of-00004.safetensors",
    "model.safetensors-00003-of-00004.safetensors",
    "model.safetensors-00004-of-00004.safetensors",
    "chat_template.jinja",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
    "video_preprocessor_config.json",
]

LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.1,
    "bias": "none",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="检查 Qwen3.5-9B 权重，并验证 BF16 + LoRA 的图文前向/反向传播。"
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Google Drive 中 Qwen3.5-9B 完整模型快照目录。",
    )
    parser.add_argument(
        "--sample-image",
        type=Path,
        default=None,
        help="可选：一个 CDFI_224.png，用于单图图文前向和 LoRA 反向传播测试。",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("preflight_report.json"),
        help="检查报告输出路径。",
    )
    return parser.parse_args()


def check_environment() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到 CUDA GPU。请在 Colab 中选择 A100 GPU Runtime。")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU/PyTorch 环境不支持 BF16；本实验预期使用 Colab A100。")

    gpu_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)

    print(f"[环境] Python       : {platform.python_version()}")
    print(f"[环境] PyTorch      : {torch.__version__}")
    print(f"[环境] Transformers : {transformers.__version__}")
    print(f"[环境] PEFT         : {peft.__version__}")
    print(f"[环境] GPU          : {gpu_name}")
    print(f"[环境] Compute      : {capability}")
    print(f"[环境] BF16          : {torch.cuda.is_bf16_supported()}")

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "gpu": gpu_name,
        "compute_capability": list(capability),
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }


def check_model_snapshot(model_dir: Path) -> dict[str, Any]:
    model_dir = model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"模型目录不存在：{model_dir}")

    missing = [name for name in REQUIRED_FILES if not (model_dir / name).is_file()]
    if missing:
        message = "\n".join(f"  - {name}" for name in missing)
        raise FileNotFoundError(
            "模型快照不完整，缺少以下文件：\n"
            f"{message}\n"
            "请从 Hugging Face 下载 Qwen/Qwen3.5-9B 的完整仓库快照。"
        )

    shard_sizes = [
        (model_dir / f"model.safetensors-0000{i}-of-00004.safetensors").stat().st_size
        for i in range(1, 5)
    ]
    total_gib = sum(shard_sizes) / (1024**3)

    print(f"[权重] 本地目录：{model_dir}")
    print(f"[权重] 四个 Safetensors 分片合计：{total_gib:.2f} GiB")
    print("[权重] 必需配置、Tokenizer、Processor 和权重分片均已找到。")

    return {
        "model_dir": str(model_dir),
        "missing_files": [],
        "weight_shards_gib": round(total_gib, 3),
    }


def find_language_linear_targets(model: nn.Module) -> list[str]:
    """仅选择语言模型内的 Linear 层，不把视觉编码器纳入 LoRA。"""
    targets: list[str] = []

    for name, module in model.named_modules():
        lowered = name.lower()
        is_language_module = "language_model" in lowered
        is_vision_module = any(
            marker in lowered
            for marker in ("visual", "vision_tower", "vision_model", "vision_encoder")
        )
        is_output_head = lowered.endswith("lm_head")

        if (
            name
            and isinstance(module, nn.Linear)
            and is_language_module
            and not is_vision_module
            and not is_output_head
        ):
            targets.append(name)

    if not targets:
        top_level = list(dict.fromkeys(name.split(".")[0] for name, _ in model.named_modules() if name))
        raise RuntimeError(
            "没有找到语言模型中的 Linear 模块，拒绝自动对整个多模态模型添加 LoRA。\n"
            f"模型顶层模块：{top_level[:30]}"
        )

    return sorted(set(targets))


def build_messages(image: Image.Image) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": (
                        "请观察这张唾液腺肿瘤 CDFI 超声图像，"
                        "用简洁中文描述图像中能够直接观察到的影像特征。"
                        "不要推测病理亚型。"
                    ),
                },
            ],
        },
        {
            "role": "assistant",
            "content": "这是一条用于检查模型前向和反向传播的占位文本，不代表真实超声报告。",
        },
    ]


def run_image_backward_smoke(
    model: nn.Module,
    processor: Any,
    image_path: Path,
) -> dict[str, Any]:
    if not image_path.is_file():
        raise FileNotFoundError(f"测试图像不存在：{image_path}")

    image = Image.open(image_path).convert("RGB")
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
        # 某些 Transformers/模板组合可能尚未暴露 enable_thinking 参数。
        print("[提示] 当前 Processor 不接受 enable_thinking 参数，冒烟测试改用模板默认设置。")
        batch = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )

    device = torch.device("cuda:0")
    batch = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }

    if "input_ids" not in batch or "pixel_values" not in batch:
        raise RuntimeError(
            "Processor 没有同时生成 input_ids 和 pixel_values；"
            "请检查 Transformers 版本、模型快照和图像输入格式。"
        )

    # 这里只验证计算图，不用于正式训练。正式训练时必须只对 assistant 目标段计算 Loss。
    labels = batch["input_ids"].clone()
    model.train()
    model.zero_grad(set_to_none=True)

    batch["labels"] = labels
    batch["use_cache"] = False

    outputs = model(**batch)
    if outputs.loss is None or not torch.isfinite(outputs.loss):
        raise RuntimeError("前向传播未得到有效 Loss。")

    outputs.loss.backward()

    trainable_with_grad = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    if not trainable_with_grad:
        raise RuntimeError("反向传播后没有 LoRA 参数获得梯度。")

    torch.cuda.synchronize()
    peak_gib = torch.cuda.max_memory_allocated() / (1024**3)

    result = {
        "sample_image": str(image_path.resolve()),
        "input_shape": list(batch["input_ids"].shape),
        "pixel_values_shape": list(batch["pixel_values"].shape),
        "smoke_loss": float(outputs.loss.detach().float().cpu()),
        "trainable_parameters_with_grad": len(trainable_with_grad),
        "peak_cuda_memory_gib": round(peak_gib, 3),
    }

    print(f"[冒烟测试] Loss：{result['smoke_loss']:.5f}")
    print(f"[冒烟测试] 有梯度的 LoRA 参数张量数：{len(trainable_with_grad)}")
    print(f"[冒烟测试] CUDA 峰值显存：{peak_gib:.2f} GiB")
    print("[注意] 占位文本仅用于检查反向传播，不是训练标签。")

    return result


def main() -> None:
    args = parse_args()
    report: dict[str, Any] = {
        "model_id": MODEL_ID,
        "precision": "bfloat16",
        "quantization": None,
        "lora": LORA_CONFIG,
    }

    report["environment"] = check_environment()
    report["snapshot"] = check_model_snapshot(args.model_dir)

    print("[加载] 正在从本地 Drive 路径加载 Processor……")
    processor = AutoProcessor.from_pretrained(
        str(args.model_dir),
        local_files_only=True,
    )

    print("[加载] 正在加载 Qwen3.5-9B（BF16，非量化）……")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model_dir),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False

    architectures = getattr(model.config, "architectures", None)
    print(f"[模型] model_type   : {model.config.model_type}")
    print(f"[模型] architectures: {architectures}")

    # 冻结整个基座；后续仅由 PEFT 新增的 LoRA 参数参与训练。
    for parameter in model.parameters():
        parameter.requires_grad = False

    target_modules = find_language_linear_targets(model)
    print(f"[LoRA] 语言模型 Linear 目标模块数：{len(target_modules)}")
    print("[LoRA] 目标模块示例：")
    for name in target_modules[:20]:
        print(f"  - {name}")

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=target_modules,
        r=LORA_CONFIG["r"],
        lora_alpha=LORA_CONFIG["lora_alpha"],
        lora_dropout=LORA_CONFIG["lora_dropout"],
        bias=LORA_CONFIG["bias"],
    )
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    vision_trainable = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and any(
            marker in name.lower()
            for marker in ("visual", "vision_tower", "vision_model", "vision_encoder")
        )
    ]

    if vision_trainable:
        raise RuntimeError(
            "检测到视觉编码器中存在可训练参数，当前 baseline 要求冻结视觉编码器："
            f"{vision_trainable[:10]}"
        )

    print(f"[LoRA] 可训练参数：{trainable:,} / {total:,} ({100 * trainable / total:.4f}%)")
    print("[LoRA] 视觉编码器保持冻结。")

    report["model"] = {
        "model_type": model.config.model_type,
        "architectures": architectures,
        "lora_target_module_count": len(target_modules),
        "lora_target_modules_sample": target_modules[:20],
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": round(100 * trainable / total, 6),
        "vision_encoder_trainable_parameters": vision_trainable,
    }

    if args.sample_image is not None:
        report["image_backward_smoke"] = run_image_backward_smoke(
            model=model,
            processor=processor,
            image_path=args.sample_image,
        )
    else:
        print("[跳过] 未提供 --sample-image；本次只检查权重、模型加载和 LoRA 注入。")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[完成] 检查报告已保存：{args.report.resolve()}")


if __name__ == "__main__":
    main()
