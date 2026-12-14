#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Real MedGemma integration smoke test: dual-image processor, LoRA gradients and generation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import set_seed

from data_access import load_fold_records, load_manifest_records
from data_pipeline import (
    MedGemmaCollator,
    MedGemmaSFTDataset,
    encode_generation_prompt,
)
from model_utils import (
    assert_lora_scope,
    find_language_linear_targets,
    freeze_base_and_enable_inputs,
    load_medgemma_model,
    load_medgemma_processor,
    require_bf16_cuda,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run a one-case MedGemma real-model smoke test.")
    parser.add_argument(
        "--model-dir", type=Path,
        default=Path("/content/drive/MyDrive/data/MedGemma-1.5-4B"),
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("/content/mciai_dataset/manifest.csv"),
    )
    parser.add_argument(
        "--splits", type=Path,
        default=Path("/content/mciai_dataset/splits.json"),
    )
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

    processor = load_medgemma_processor(args.model_dir)
    model = load_medgemma_model(args.model_dir, training=True)
    model = freeze_base_and_enable_inputs(model)
    targets = find_language_linear_targets(model)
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
            f"PEFT wrapped {scope['lora_layer_count']} modules but "
            f"{len(targets)} language Linear targets were discovered."
        )
    print(f"[Smoke] LoRA target count={len(targets)} scope={scope}", flush=True)

    dataset = MedGemmaSFTDataset(
        [record], processor, args.max_length, include_joint=True
    )
    collator = MedGemmaCollator(processor)
    model.train()
    for task_index, task_name in ((0, "classification"), (1, "joint_generation")):
        batch = collator([dataset[task_index]])
        batch = {
            key: value.to("cuda") if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        if batch["pixel_values"].dtype != torch.bfloat16:
            raise AssertionError("pixel_values must be BF16.")
        if batch["pixel_values"].ndim != 4 or batch["pixel_values"].shape[0] != 2:
            raise AssertionError("Expected exactly two images in B-mode/CDFI order.")
        outputs = model(**batch)
        if outputs.loss is None or not torch.isfinite(outputs.loss):
            raise RuntimeError(f"Non-finite or missing {task_name} loss: {outputs.loss}")
        outputs.loss.backward()
        gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and parameter.grad is not None
            and ("lora_A" in name or "lora_B" in name)
        ]
        if not gradients or not any(
            torch.isfinite(grad).all() and torch.count_nonzero(grad).item() > 0
            for grad in gradients
        ):
            raise RuntimeError(
                f"{task_name} backward pass produced no finite, non-zero LoRA gradients."
            )
        print(
            f"[Smoke] {task_name}: loss={float(outputs.loss.detach().cpu()):.6f}; "
            f"LoRA gradient tensors={len(gradients)}",
            flush=True,
        )
        model.zero_grad(set_to_none=True)

    model.eval()
    encoded = encode_generation_prompt(
        record, "classify", processor, max_length=args.max_length
    )
    inputs = {}
    for key, value in encoded.items():
        if key == "pixel_values":
            inputs[key] = value.to(device="cuda", dtype=torch.bfloat16)
        else:
            inputs[key] = value.unsqueeze(0).to("cuda")
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=processor.tokenizer.eos_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
        )
    input_length = inputs["input_ids"].shape[-1]
    if not torch.equal(generated[:, :input_length], inputs["input_ids"]):
        raise RuntimeError("Generation output does not preserve the encoded prompt prefix.")
    decoded = processor.decode(generated[0, input_length:], skip_special_tokens=True)
    print(f"[Smoke] generation OK: {decoded.strip()}", flush=True)
    print(
        "[Smoke] PASS: official processor, dual-image forward/backward, "
        "LoRA gradients and generation all work."
    )


if __name__ == "__main__":
    main()
