#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3.5 LoRA 测试入口：分类、超声报告生成和结构化影像证据摘要。"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from PIL import Image
from transformers import AutoProcessor

from finetune_config import build_run_id, mode_metadata, validate_finetune_mode
from model_utils import load_qwen_model

from data_pipeline import (
    LABELS,
    LABEL_TO_ID,
    evidence_payload,
    make_messages,
    apply_chat_template,
)
from drive_sync import (
    finalize_run,
    flush_and_unmount_drive,
    require_drive_mount,
    sync_directory_to_drive,
    write_json,
)
from train import load_fold_records, load_manifest_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估 Qwen3.5 多模态 LoRA 模型。")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/Qwen3.5-9B"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline/data_manifest/manifest.csv"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline/data_manifest/splits.json"),
    )
    parser.add_argument(
        "--drive-experiment-root",
        type=Path,
        default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline"),
    )
    parser.add_argument("--local-run-root", type=Path, default=Path("/content/mciai_runs/qwen35_baseline"))
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument(
        "--finetune-mode", choices=("bf16_lora", "4bit_qlora"), default="bf16_lora",
        help="必须与训练该 Adapter 时使用的微调模式一致。",
    )
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test",
                        help="选择评估的数据划分；train 结果属于训练集拟合诊断，不代表泛化性能。")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tag", default="evaluation_joint_v1")
    parser.add_argument("--max-new-tokens-joint", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="仅评估前 N 个样本用于冒烟测试；0 表示全部。")
    parser.add_argument("--keep-drive-mounted", action="store_true")
    return parser.parse_args()


def parse_label(text: str) -> str:
    normalized = str(text or "").strip()
    for label in ("Warthin", "ACC", "BCA", "MEC", "PA"):
        if re.search(rf"(?<![A-Za-z]){re.escape(label)}(?![A-Za-z])", normalized, flags=re.IGNORECASE):
            return label
    return "INVALID"


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = str(text or "").strip()
    fence = chr(96) * 3
    text = re.sub(r"^" + fence + r"(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*" + fence + r"$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def rouge_l_char(reference: str, prediction: str) -> float:
    ref = re.sub(r"\s+", "", str(reference or ""))
    pred = re.sub(r"\s+", "", str(prediction or ""))
    if not ref or not pred:
        return 0.0
    previous = [0] * (len(pred) + 1)
    for char in ref:
        current = [0]
        for j, pred_char in enumerate(pred, start=1):
            if char == pred_char:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def generate_one(
    model: Any,
    processor: Any,
    record: dict[str, Any],
    task: str,
    max_new_tokens: int,
) -> str:
    image_path = Path(str(record["image_path"]))
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    messages = make_messages(record, image, task)
    inputs = apply_chat_template(processor, messages, add_generation_prompt=True)
    from dual_image_io import check_grid
    check_grid(inputs)
    inputs = to_device(inputs, model.device)
    prompt_length = int(inputs["input_ids"].shape[-1])
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
        )
    new_tokens = generated[:, prompt_length:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def classification_metrics(records: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [str(x["subtype"]) for x in records]
    y_pred = [str(x["predicted_label"]) for x in predictions]
    codes = [x["code"] for x in LABELS]
    report = classification_report(
        y_true,
        y_pred,
        labels=codes,
        output_dict=True,
        zero_division=0,
    )
    matrix_codes = codes + ["INVALID"]
    matrix = confusion_matrix(y_true, y_pred, labels=matrix_codes)
    return {
        "case_count": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=codes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=codes, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "invalid_prediction_count": int(sum(x == "INVALID" for x in y_pred)),
        "labels": matrix_codes,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("评估需要支持 BF16 的 CUDA GPU。")

    require_drive_mount(args.drive_experiment_root)
    args.finetune_mode = validate_finetune_mode(args.finetune_mode)
    run_id = args.run_id or build_run_id(args.finetune_mode, "dual_image_v1", args.seed, args.fold)
    local_run = args.local_run_root / run_id
    drive_run = args.drive_experiment_root / run_id
    require_drive_mount(drive_run)

    from dual_image_io import INPUT_PROTOCOL
    run_config_path = drive_run / "metadata" / "run_config.json"
    if not run_config_path.is_file() or json.loads(run_config_path.read_text(encoding="utf-8")).get("input_protocol") != INPUT_PROTOCOL:
        raise RuntimeError("Adapter is not from this dual-image training protocol")
    if run_config_path.is_file():
        saved_mode = json.loads(run_config_path.read_text(encoding="utf-8")).get("finetune_mode", "bf16_lora")
        if saved_mode != args.finetune_mode:
            raise RuntimeError(
                f"评估模式与训练模式不一致：训练={saved_mode}，当前={args.finetune_mode}。"
                "请使用训练时相同的 --finetune-mode。"
            )

    adapter_path = args.adapter_path or (drive_run / "final_adapter")
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"最终 Adapter 不存在：{adapter_path}。请先完成 train.py。")

    records = load_manifest_records(args.manifest)
    train_records, validation_records, test_records = load_fold_records(records, args.splits, args.fold)
    split_records = {
        "train": train_records,
        "validation": validation_records,
        "test": test_records,
    }
    eval_records = split_records[args.split]
    if args.limit > 0:
        eval_records = eval_records[: args.limit]
    if not eval_records:
        raise RuntimeError(f"{args.split} 数据集为空。")

    print(f"[数据] fold={args.fold} split={args.split} cases={len(eval_records)}")
    print(f"[加载] 基座模型：{args.model_dir}")
    print(f"[加载] LoRA Adapter：{adapter_path}")
    processor_dir = adapter_path if (adapter_path / "tokenizer_config.json").is_file() else args.model_dir
    processor = AutoProcessor.from_pretrained(str(processor_dir), local_files_only=True)
    model = load_qwen_model(args.model_dir, args.finetune_mode, training=False)
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.config.use_cache = True
    model.eval()

    from joint_parallel import JointEngine, atomic_json, digest
    import hashlib
    if min(args.workers,args.batch_size,args.max_new_tokens_joint)<1 or args.limit<0:
        raise ValueError("Invalid evaluation settings")
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.tag):
        raise ValueError("Invalid evaluation tag")
    if not (adapter_path/"adapter_model.safetensors").is_file():
        raise RuntimeError("Adapter weights not found")
    evaluation_dir_name = args.tag if args.split=="test" else f"{args.tag}_{args.split}"
    output = drive_run / evaluation_dir_name
    protocol = dict(run_id=run_id,fold=args.fold,split=args.split,seed=args.seed,
                    limit=args.limit,workers=args.workers,batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens_joint,mode=args.finetune_mode,
                    adapter_sha=digest(adapter_path/"adapter_model.safetensors"),
                    adapter_config_sha=digest(adapter_path/"adapter_config.json"),
                    manifest_sha=digest(args.manifest),splits_sha=digest(args.splits),
                    model_config_sha=digest(args.model_dir/"config.json"),
                    code_sha={name:digest(Path(__file__).with_name(name)) for name in
                              ("evaluate.py","joint_parallel.py","data_pipeline.py","dual_image_io.py","model_utils.py")},
                    torch_version=str(torch.__version__),
                    transformers_version=__import__("transformers").__version__,
                    peft_version=__import__("peft").__version__)
    protocol_path=output/"protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise RuntimeError("Evaluation cache protocol mismatch; choose a new --tag")
    atomic_json(protocol_path,protocol)
    atomic_json(output/"status.json",{"status":"running"})
    engine=JointEngine(model,processor,args.max_new_tokens_joint,args.workers,args.batch_size)
    try:
        parity_path=output/"batch_parity.json"
        if parity_path.exists():
            engine.batch_enabled=json.loads(parity_path.read_text())["enabled"]
        else:
            # Select validation cases only, with available subtype coverage.
            selected=[next((r for r in validation_records if r["subtype"]==c["code"]),None) for c in LABELS]
            selected=[r for r in selected if r is not None]
            used={str(r["case_id"]) for r in selected}
            selected.extend(r for r in validation_records if str(r["case_id"]) not in used)
            engine.parity(selected[:args.batch_size],parity_path)
        raw_outputs=engine.run(eval_records,output/"raw_cache")
    finally:
        engine.close()

    # 任务二：在所选 split 上评估联合报告和影像证据摘要，不使用历史质检标记筛选。
    report_records = list(eval_records)
    if args.limit > 0:
        report_records = report_records[: args.limit]
    joint_predictions: list[dict[str, Any]] = []
    report_scores: list[float] = []
    evidence_correct: dict[str, int] = {}
    evidence_total = {key:len(report_records) for key in evidence_payload({})}
    evidence_exact = 0
    evidence_parsed = 0

    for index, (record, raw) in enumerate(zip(report_records,raw_outputs), start=1):
        parsed = extract_json_object(raw) or {}
        predicted_report = str(parsed.get("ultrasound_report", "") or "").strip()
        label = parsed.get("tumor_subtype")
        predicted_label = label if isinstance(label,str) and label in LABEL_TO_ID else "INVALID"
        predicted_evidence = parsed.get("evidence_summary")
        true_evidence = evidence_payload(record["slots"])

        if isinstance(predicted_evidence, dict):
            evidence_parsed += 1
            for key, true_value in true_evidence.items():
                pred_value = predicted_evidence.get(key)
                if key in predicted_evidence and json.dumps(pred_value, ensure_ascii=False, sort_keys=True) == json.dumps(
                    true_value, ensure_ascii=False, sort_keys=True
                ):
                    evidence_correct[key] = evidence_correct.get(key, 0) + 1
            if json.dumps(predicted_evidence, ensure_ascii=False, sort_keys=True) == json.dumps(
                true_evidence, ensure_ascii=False, sort_keys=True
            ):
                evidence_exact += 1

        report_scores.append(rouge_l_char(record["report_text"], predicted_report))
        joint_predictions.append({
            "case_id": record["case_id"],
            "patient_id": record["patient_id"],
            "true_label": record["subtype"],
            "joint_predicted_label": predicted_label,
            "report_reference": record["report_text"],
            "report_prediction": predicted_report,
            "report_rouge_l_char": report_scores[-1],
            "evidence_reference_json": json.dumps(true_evidence, ensure_ascii=False),
            "evidence_prediction_json": json.dumps(predicted_evidence, ensure_ascii=False) if predicted_evidence is not None else "",
            "raw_generation": raw,
            "json_parse_success": bool(parsed),
        })
        if index % 10 == 0 or index == len(report_records):
            print(f"[联合输出] {index}/{len(report_records)}")

    classification_predictions = [{"case_id":r["case_id"],"patient_id":r["patient_id"],
                                   "gland_code":r["gland_code"],"true_label":r["subtype"],
                                   "predicted_label":j["joint_predicted_label"],"raw_generation":j["raw_generation"]}
                                  for r,j in zip(report_records,joint_predictions)]
    class_metrics=classification_metrics(report_records,classification_predictions)
    class_metrics["prediction_source"]="joint_json.tumor_subtype"
    local_eval = local_run / evaluation_dir_name
    if local_eval.exists():
        shutil.rmtree(local_eval)
    local_eval.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(classification_predictions).to_csv(
        local_eval / "classification_predictions.csv", index=False, encoding="utf-8-sig"
    )

    codes = class_metrics["labels"]
    matrix = pd.DataFrame(
        class_metrics["confusion_matrix"],
        index=[f"true_{x}" for x in codes],
        columns=[f"pred_{x}" for x in codes],
    )
    matrix.to_csv(local_eval / "confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(class_metrics["classification_report"]).T.to_csv(
        local_eval / "classification_report.csv", encoding="utf-8-sig"
    )
    write_json(local_eval / "classification_metrics.json", class_metrics)

    if joint_predictions:
        pd.DataFrame(joint_predictions).to_csv(
            local_eval / "joint_predictions.csv", index=False, encoding="utf-8-sig"
        )
    report_metrics = {
        f"{args.split}_case_count": len(report_records),
        "char_rouge_l_mean": float(np.mean(report_scores)) if report_scores else None,
        "joint_json_parse_count": int(sum(x["json_parse_success"] for x in joint_predictions)),
        "joint_label_accuracy": float(np.mean([
            x["true_label"] == x["joint_predicted_label"] for x in joint_predictions
        ])) if joint_predictions else None,
        "split": args.split,
        "note": f"该指标仅描述 {args.split} 划分上的生成结果。",
    }
    evidence_metrics = {
        "parsed_count": evidence_parsed,
        "exact_match_count": evidence_exact,
        "exact_match_rate": evidence_exact / len(report_records) if report_records else None,
        "field_accuracy": {
            key: evidence_correct.get(key, 0) / evidence_total[key] if evidence_total[key] else None
            for key in evidence_total
        },
        "note": "evidence_summary 是由已有 slots 构造的弱监督观察摘要，不是专家标注的病理因果推理。",
    }
    write_json(local_eval / "report_metrics.json", report_metrics)
    write_json(local_eval / "evidence_metrics.json", evidence_metrics)

    summary = {
        "run_id": run_id,
        "fold": args.fold,
        "evaluation_split": args.split,
        "model_id": "Qwen/Qwen3.5-9B",
        **mode_metadata(args.finetune_mode),
        "adapter_path": str(adapter_path),
        "classification": class_metrics,
        "evaluation_protocol": "joint_only_v1",
        "report_generation": report_metrics,
        "evidence_summary": evidence_metrics,
    }
    write_json(local_eval / "evaluation_summary.json", summary)

    # Copy only final metric files; preserve resumable raw cache and protocol.
    for file in local_eval.iterdir():
        tmp=output/(file.name+".tmp")
        shutil.copyfile(file,tmp)
        tmp.replace(output/file.name)
    atomic_json(output/"status.json",{"status":"completed","case_count":len(report_records)})
    if args.split == "test" and args.limit==0:
        finalize_run(
            local_run_dir=local_run,
            drive_run_dir=drive_run,
            status="completed",
            metadata={
                "fold": args.fold,
                "classification_macro_f1": class_metrics["macro_f1"],
                "classification_accuracy": class_metrics["accuracy"],
                "report_char_rouge_l": report_metrics["char_rouge_l_mean"],
            },
        )
    print(json.dumps({
        "classification": {
            "accuracy": class_metrics["accuracy"],
            "macro_f1": class_metrics["macro_f1"],
            "balanced_accuracy": class_metrics["balanced_accuracy"],
        },
        "report_generation": report_metrics,
        "evidence_summary": evidence_metrics,
        "saved_to": str(drive_run / evaluation_dir_name),
    }, ensure_ascii=False, indent=2))

    if not args.keep_drive_mounted:
        flush_and_unmount_drive()
        print("[Drive] 已刷新并卸载 Google Drive。")


if __name__ == "__main__":
    main()
