#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Frozen dual-image vision representation probes for Qwen3.5."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from peft import PeftModel
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoProcessor

from data_pipeline import LABELS, apply_chat_template, make_messages
from drive_sync import require_drive_mount, sync_directory_to_drive
from model_utils import load_qwen_model
from train import load_fold_records, load_manifest_records

INPUT_PROTOCOL = "dual_bmode_cdfi_clinical_v1"
LAYERS = ("patch_embed", "middle_block", "last_block", "post_merger")
MODALITIES = ("bmode", "cdfi", "fusion")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def tensor_output(output: object) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    value = getattr(output, "last_hidden_state", None)
    if torch.is_tensor(value):
        return value
    raise RuntimeError(f"Unsupported vision hook output: {type(output)}")


def as_tokens(output: object) -> torch.Tensor:
    x = tensor_output(output).detach()
    if x.ndim == 3 and x.shape[0] == 1:
        x = x.squeeze(0)
    if x.ndim != 2 or x.shape[0] < 1:
        raise RuntimeError(f"Expected [tokens,channels], got {tuple(x.shape)}")
    return x


def pool(x: torch.Tensor) -> np.ndarray:
    x = x.float()
    value = torch.cat((x.mean(0), x.std(0, unbiased=False)), dim=0).cpu().numpy()
    if not np.isfinite(value).all():
        raise RuntimeError("Non-finite visual features")
    return value.astype(np.float32, copy=False)


@torch.inference_mode()
def extract_case(model, processor, visual, record: dict) -> tuple[dict, dict]:
    case = str(record["case_id"])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case) or case in {".", ".."}:
        raise ValueError(f"Unsafe case ID: {case}")

    with Image.open(record["image_path"]) as src:
        cdfi = src.convert("RGB")
    messages = make_messages(record, cdfi, "classify")
    batch = apply_chat_template(processor, messages, True)
    grid_cpu = batch.get("image_grid_thw")
    pixels_cpu = batch.get("pixel_values")
    if grid_cpu is None or tuple(grid_cpu.shape) != (2, 3):
        raise RuntimeError(
            f"{case}: expected exactly two image grids [B-mode,CDFI], "
            f"got {getattr(grid_cpu, 'shape', None)}"
        )
    if pixels_cpu is None:
        raise RuntimeError(f"{case}: processor did not return pixel_values")

    projection = visual.patch_embed.proj
    device, dtype = projection.weight.device, projection.weight.dtype
    grid = grid_cpu.to(device=device)
    pixels = pixels_cpu.to(device=device, dtype=dtype)
    grid_rows = grid.detach().cpu().long()
    merge = int(visual.spatial_merge_size)
    raw_counts = [int(x) for x in grid_rows.prod(dim=1).tolist()]
    if any(x % (merge * merge) for x in raw_counts):
        raise RuntimeError(f"{case}: image grid is not divisible by spatial merge size")

    counts = {
        "patch_embed": raw_counts,
        "middle_block": raw_counts,
        "last_block": raw_counts,
        "post_merger": [x // (merge * merge) for x in raw_counts],
    }
    captures: dict[str, torch.Tensor] = {}
    modules = {
        "patch_embed": visual.patch_embed,
        "middle_block": visual.blocks[(len(visual.blocks) - 1) // 2],
        "last_block": visual.blocks[-1],
        "post_merger": visual.merger,
    }
    handles = []
    for name, module in modules.items():
        def hook(_module, _inputs, output, key=name):
            captures[key] = as_tokens(output)
        handles.append(module.register_forward_hook(hook))
    try:
        _ = visual(pixels, grid_thw=grid)
    finally:
        for handle in handles:
            handle.remove()

    features = {}
    for layer in LAYERS:
        if layer not in captures:
            raise RuntimeError(f"{case}: missing captured layer {layer}")
        x = captures[layer]
        expected = sum(counts[layer])
        if int(x.shape[0]) != expected:
            raise RuntimeError(
                f"{case}/{layer}: token count mismatch; captured={x.shape[0]}, "
                f"expected={expected}, grid={grid_rows.tolist()}"
            )
        start = 0
        for modality, count in zip(("bmode", "cdfi"), counts[layer]):
            features[f"{modality}__{layer}"] = pool(x[start:start + count])
            start += count

    audit = {
        "case_id": case,
        "bmode_grid_thw": json.dumps(grid_rows[0].tolist()),
        "cdfi_grid_thw": json.dumps(grid_rows[1].tolist()),
        "bmode_patch_tokens": raw_counts[0],
        "cdfi_patch_tokens": raw_counts[1],
        "bmode_merged_tokens": counts["post_merger"][0],
        "cdfi_merged_tokens": counts["post_merger"][1],
    }
    return features, audit


def make_estimator(name: str, seed: int):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "linear":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=1000, random_state=seed),
        )
    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32,), alpha=1.0, max_iter=300,
                early_stopping=False, random_state=seed,
            ),
        )
    raise ValueError(name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline"))
    p.add_argument("--model-dir", type=Path, default=Path("/content/drive/MyDrive/data/Qwen3.5-9B"))
    p.add_argument("--manifest", type=Path, default=Path("/content/mciai_dataset/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("/content/mciai_dataset/splits.json"))
    p.add_argument("--run-id", required=True)
    p.add_argument("--mode", choices=("bf16_lora", "4bit_qlora"), default="bf16_lora")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="visual_probe_dual_image_v1")
    p.add_argument("--probe-workers", type=int, default=4)
    args = p.parse_args()

    if args.probe_workers < 1:
        p.error("--probe-workers must be >= 1")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        p.error("Invalid --tag")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required")

    require_drive_mount(args.root)
    run_dir = args.root / args.run_id
    adapter_dir = run_dir / "final_adapter"
    run_config_path = run_dir / "metadata" / "run_config.json"
    if not (adapter_dir / "_SYNC_COMPLETE.json").is_file():
        raise RuntimeError(f"Final adapter is not fully synced: {adapter_dir}")
    if not run_config_path.is_file():
        raise FileNotFoundError(run_config_path)
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    if run_config.get("input_protocol") != INPUT_PROTOCOL:
        raise RuntimeError(f"Expected {INPUT_PROTOCOL}, got {run_config.get('input_protocol')}")
    if run_config.get("finetune_mode") != args.mode or int(run_config.get("fold", -1)) != args.fold:
        raise RuntimeError("Run mode/fold does not match the selected probe configuration")

    records = load_manifest_records(args.manifest)
    train_records, val_records, test_records = load_fold_records(records, args.splits, args.fold)
    partitions = {"train": train_records, "validation": val_records, "test": test_records}
    if any(not rows for rows in partitions.values()):
        raise RuntimeError("Train/validation/test partition is empty")
    for split, rows in partitions.items():
        for row in rows:
            for field in ("image_path", "volume_path"):
                if not Path(str(row[field])).is_file():
                    raise FileNotFoundError(f"{split}/{row['case_id']}: {field} missing: {row[field]}")

    local_out = Path("/content/mciai_visual_probe") / args.run_id / args.tag
    drive_out = run_dir / args.tag
    local_out.mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": args.run_id, "mode": args.mode, "fold": args.fold, "seed": args.seed,
        "input_protocol": INPUT_PROTOCOL, "manifest_sha256": sha256(args.manifest),
        "splits_sha256": sha256(args.splits),
        "adapter_sha256": sha256(adapter_dir / "adapter_model.safetensors"),
        "base_config_sha256": sha256(args.model_dir / "config.json"),
        "feature_layers": list(LAYERS), "modalities": list(MODALITIES),
        "pooling": "per-image visual-token mean + population std",
        "probe_fit_split": "train", "evaluation_splits": ["train", "validation", "test"],
        "linear": "StandardScaler + LogisticRegression(C=0.1,max_iter=1000)",
        "mlp": "StandardScaler + MLP(hidden_layer_sizes=(32,),alpha=1.0,max_iter=300,early_stopping=False)",
    }
    config_path = local_out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise RuntimeError("Probe cache config mismatch; use a new --tag")
    atomic_json(config_path, config)
    atomic_json(local_out / "status.json", {"status": "running"})

    print("[load] base model + saved adapter", flush=True)
    processor = AutoProcessor.from_pretrained(str(adapter_dir), local_files_only=True)
    base = load_qwen_model(args.model_dir, args.mode, training=False)
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    model.eval()
    visual = model.get_base_model().model.visual
    if not hasattr(visual, "blocks") or not len(visual.blocks):
        raise RuntimeError("Qwen3.5 visual.blocks unavailable")

    feature_arrays: dict[str, dict[str, np.ndarray]] = {}
    audit_rows = []
    feature_dir = local_out / "features"
    for split, rows in partitions.items():
        split_dir = feature_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        per_case = []
        for i, row in enumerate(rows, 1):
            case_path = split_dir / (str(row["case_id"]) + ".npz")
            if case_path.is_file():
                with np.load(case_path, allow_pickle=False) as z:
                    item = {key: z[key].copy() for key in z.files if key != "audit"}
                    audit = json.loads(str(z["audit"].item()))
            else:
                item, audit = extract_case(model, processor, visual, row)
                tmp = case_path.with_name(case_path.name + ".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **item, audit=np.array(json.dumps(audit)))
                    f.flush()
                tmp.replace(case_path)
            per_case.append(item)
            audit_rows.append({"split": split, **audit})
            if i % 20 == 0 or i == len(rows):
                print(f"[features {split}] {i}/{len(rows)}", flush=True)
        feature_arrays[split] = {}
        for layer in LAYERS:
            bmode = np.stack([x[f"bmode__{layer}"] for x in per_case])
            cdfi = np.stack([x[f"cdfi__{layer}"] for x in per_case])
            feature_arrays[split][f"bmode__{layer}"] = bmode
            feature_arrays[split][f"cdfi__{layer}"] = cdfi
            feature_arrays[split][f"fusion__{layer}"] = np.concatenate((bmode, cdfi), axis=1)

    pd.DataFrame(audit_rows).to_csv(local_out / "feature_extraction_audit.csv", index=False, encoding="utf-8-sig")
    feature_summary = {}
    for split, values in feature_arrays.items():
        feature_summary[split] = {
            name: {
                "shape": list(array.shape),
                "finite": bool(np.isfinite(array).all()),
                "mean_l2_norm": float(np.linalg.norm(array, axis=1).mean()),
            }
            for name, array in values.items()
        }
    atomic_json(local_out / "feature_summary.json", feature_summary)

    labels = [x["code"] for x in LABELS]
    y = {split: np.asarray([str(r["subtype"]) for r in rows]) for split, rows in partitions.items()}
    rows_metrics, rows_predictions, reports = [], [], {}
    print("[probe] fitting linear / MLP probes on train only", flush=True)
    with threadpool_limits(limits=1):
        for layer in LAYERS:
            for modality in MODALITIES:
                key = f"{modality}__{layer}"
                x_train = feature_arrays["train"][key]
                for probe_name in ("majority", "linear", "mlp"):
                    estimator = make_estimator(probe_name, args.seed)
                    estimator.fit(x_train, y["train"])
                    for split, split_records in partitions.items():
                        pred = estimator.predict(feature_arrays[split][key])
                        report = classification_report(
                            y[split], pred, labels=labels, output_dict=True, zero_division=0
                        )
                        cm = confusion_matrix(y[split], pred, labels=labels)
                        rows_metrics.append({
                            "modality": modality, "layer": layer, "probe": probe_name,
                            "split": split, "n": len(pred),
                            "accuracy": float(accuracy_score(y[split], pred)),
                            "macro_f1": float(f1_score(y[split], pred, labels=labels, average="macro", zero_division=0)),
                            "balanced_accuracy": float(balanced_accuracy_score(y[split], pred)),
                            "confusion_matrix": json.dumps(cm.tolist()),
                            "classification_report": json.dumps(report, ensure_ascii=False),
                        })
                        for record, truth, guess in zip(split_records, y[split], pred):
                            rows_predictions.append({
                                "modality": modality, "layer": layer, "probe": probe_name,
                                "split": split, "case_id": record["case_id"],
                                "patient_id": record["patient_id"],
                                "true_label": truth, "predicted_label": guess,
                            })
                print(f"[probe] {modality}/{layer} complete", flush=True)
                pd.DataFrame(rows_metrics).to_csv(local_out / "probe_metrics.csv", index=False, encoding="utf-8-sig")
                pd.DataFrame(rows_predictions).to_csv(local_out / "probe_predictions.csv", index=False, encoding="utf-8-sig")
    atomic_json(local_out / "probe_protocol.json", {
        "fit_split": "train only",
        "evaluation_splits": list(partitions),
        "patient_level_split": True,
        "modalities": list(MODALITIES),
        "layers": list(LAYERS),
        "probes": {
            "majority": "DummyClassifier(most_frequent)",
            "linear": "StandardScaler + LogisticRegression(C=0.1,max_iter=1000)",
            "mlp": "StandardScaler + MLP(32), alpha=1.0, max_iter=300, no early stopping",
        },
        "limitations": "Pooled probes measure linearly/nonlinearly decodable global visual information; they do not prove spatial localization, causal reasoning, or that the LLM uses the visual information.",
    })
    atomic_json(local_out / "status.json", {"status": "completed", "split_counts": {k: len(v) for k, v in partitions.items()}})
    del model, base
    torch.cuda.empty_cache()
    print("[sync] copying probe outputs to Google Drive", flush=True)
    sync_directory_to_drive(local_out, drive_out)
    print(f"[complete] {drive_out}", flush=True)


if __name__ == "__main__":
    main()
