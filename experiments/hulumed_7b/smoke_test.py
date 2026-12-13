#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Real-model Hulu-Med integration test: processor -> LoRA forward/backward -> generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import set_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = REPO_ROOT / "experiments" / "qwen35_baseline"
sys.path.insert(0, str(BASELINE_DIR))

from data_access import load_fold_records, load_manifest_records  # noqa: E402
from data_pipeline import HuluMedCollator, HuluMedSFTDataset, make_conversation  # noqa: E402
from dual_image_io import load_case_images  # noqa: E402
from model_utils import (  # noqa: E402
    assert_lora_scope,
    find_decoder_linear_targets,
    freeze_base_model,
    load_hulumed_model,
    load_hulumed_processor,
    require_bf16_cuda,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run a one-case real Hulu-Med integration smoke test.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/drive/MyDrive/data/Hulu-Med-7B"))
    parser.add_argument("--manifest", type=Path, default=Path("/content/mciai_dataset/manifest.csv"))
    parser.add_argument("--splits", type=Path, default=Path("/content/mciai_dataset/splits.json"))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    require_bf16_cuda()
    set_seed(args.seed)

    records = load_manifest_records(args.manifest)
    train_records, _, _ = load_fold_records(records, args.splits, args.fold)
    if args.case_index < 0 or args.case_index >= len(train_records):
        raise IndexError(f"case-index must be in [0, {len(train_records) - 1}]")
    record = train_records[args.case_index]
    print(f"[Smoke] case={record['case_id']} label={record['subtype']}", flush=True)

    processor = load_hulumed_processor(args.model_dir)
    model = load_hulumed_model(args.model_dir, training=True)
    model = freeze_base_model(model)
    targets = find_decoder_linear_targets(model)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            target_modules=targets,
            r=64,
            lora_alpha=128,
            lora_dropout=0.1,
            bias="none",
        ),
    )
    scope = assert_lora_scope(model)
    if scope["lora_layer_count"] != len(targets):
        raise RuntimeError(
            f"PEFT wrapped {scope['lora_layer_count']} modules but {len(targets)} decoder Linear targets were found."
        )
    print(f"[Smoke] decoder Linear target count={len(targets)} scope={scope}", flush=True)

    dataset = HuluMedSFTDataset([record], processor, args.max_length, include_joint=True)
    collator = HuluMedCollator(processor)
    model.train()
    for task_index, task_name in ((0, "classification"), (1, "joint_generation")):
        batch = collator([dataset[task_index]])
        batch = {
            key: value.to("cuda") if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        if batch["pixel_values"].dtype != torch.bfloat16:
            raise AssertionError("pixel_values must be BF16.")
        if batch["grid_sizes"].shape != (2, 3) or batch["modals"] != ["image", "image"]:
            raise AssertionError("Expected two visual inputs in B-mode/CDFI order.")

        outputs = model(**batch)
        if outputs.loss is None or not torch.isfinite(outputs.loss):
            raise RuntimeError(f"Non-finite or missing {task_name} training loss: {outputs.loss}")
        outputs.loss.backward()
        lora_gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and parameter.grad is not None and ("lora_A" in name or "lora_B" in name)
        ]
        if not lora_gradients or not any(
            torch.isfinite(grad).all() and torch.count_nonzero(grad).item() > 0
            for grad in lora_gradients
        ):
            raise RuntimeError(f"{task_name} backward pass did not produce finite, non-zero LoRA gradients.")
        print(
            f"[Smoke] {task_name} forward/backward OK; "
            f"loss={float(outputs.loss.detach().cpu()):.6f}; "
            f"LoRA gradient tensors={len(lora_gradients)}",
            flush=True,
        )
        model.zero_grad(set_to_none=True)

    model.eval()
    bmode, cdfi = load_case_images(record)
    conversation = make_conversation(record, "classify", include_assistant=False)
    encoded = processor(
        conversation=conversation,
        images=[bmode, cdfi],
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if "modals" not in encoded:
        encoded["modals"] = ["image"] * int(encoded["grid_sizes"].shape[0])
    inputs = {}
    for key, value in encoded.items():
        if torch.is_tensor(value):
            if key == "pixel_values":
                value = value.to(device="cuda", dtype=torch.bfloat16)
            else:
                value = value.to("cuda")
            inputs[key] = value
        else:
            inputs[key] = value
    if inputs["input_ids"].ndim == 1:
        inputs["input_ids"] = inputs["input_ids"].unsqueeze(0)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=processor.tokenizer.eos_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
        )
    try:
        text = processor.batch_decode(generated, skip_special_tokens=True, use_think=False)[0]
    except TypeError:
        text = processor.batch_decode(generated, skip_special_tokens=True)[0]
    print(f"[Smoke] generation OK: {text.strip()}", flush=True)
    print("[Smoke] PASS: official processor, dual-image forward, LoRA gradients and generation all work.")


if __name__ == "__main__":
    main()
