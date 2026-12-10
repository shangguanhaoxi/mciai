# -*- coding: utf-8 -*-
"""与模型框架无关的微调模式和运行目录命名配置。"""

FINETUNE_MODES = ("bf16_lora", "4bit_qlora")


def validate_finetune_mode(mode: str) -> str:
    mode = str(mode).strip().lower()
    if mode not in FINETUNE_MODES:
        raise ValueError(
            f"不支持的 finetune_mode={mode!r}；可选值：{', '.join(FINETUNE_MODES)}"
        )
    return mode


def build_run_id(mode: str, run_tag: str, seed: int, fold: int) -> str:
    mode = validate_finetune_mode(mode)
    tag = str(run_tag).strip()
    if not tag or any(ch in tag for ch in "/\\"):
        raise ValueError("run_tag 必须是非空目录名，且不能包含路径分隔符。")
    if not 0 <= int(fold) <= 4:
        raise ValueError("fold 必须在 0-4。")
    return f"qwen35_{mode}_{tag}_seed{int(seed)}_fold{int(fold)}"


def build_cv_dir_name(mode: str, run_tag: str, seed: int) -> str:
    mode = validate_finetune_mode(mode)
    tag = str(run_tag).strip()
    if not tag or any(ch in tag for ch in "/\\"):
        raise ValueError("run_tag 必须是非空目录名，且不能包含路径分隔符。")
    return f"cross_validation_{tag}_{mode}_seed{int(seed)}"


def mode_metadata(mode: str) -> dict:
    mode = validate_finetune_mode(mode)
    if mode == "bf16_lora":
        return {
            "finetune_mode": mode,
            "quantization": None,
            "base_weight_dtype": "bfloat16",
            "compute_dtype": "bfloat16",
            "adapter": "LoRA",
        }
    return {
        "finetune_mode": mode,
        "quantization": {
            "library": "bitsandbytes",
            "bits": 4,
            "quant_type": "nf4",
            "double_quant": True,
        },
        "base_weight_dtype": "4-bit NF4 for eligible Linear layers",
        "compute_dtype": "bfloat16",
        "adapter": "QLoRA",
    }
