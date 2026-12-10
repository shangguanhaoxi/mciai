#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Colab 一键入口：使用 Notebook 预先挂载的 Drive，构建 Manifest、预检、训练、测试和汇总。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from data_pipeline import LABELS
from finetune_config import FINETUNE_MODES, build_cv_dir_name, build_run_id
from drive_sync import require_drive_mount, write_json


HERE = Path(__file__).resolve().parent
DATA_ROOT = Path("/content/drive/MyDrive/data")
MODEL_DRIVE = DATA_ROOT / "Qwen3.5-9B"
MODEL_LOCAL = Path("/content/models/Qwen3.5-9B")
MANIFEST_DIR = DATA_ROOT / "experiments/qwen35_baseline/data_manifest"
EXPERIMENT_ROOT = DATA_ROOT / "experiments/qwen35_baseline"
LOCAL_RUN_ROOT = Path("/content/mciai_runs/qwen35_baseline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="一键运行 Qwen3.5-9B 五折患者级交叉验证实验。")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--finetune-mode", choices=FINETUNE_MODES, default="bf16_lora",
        help="bf16_lora：A100 推荐的非量化 BF16 LoRA；4bit_qlora：L4 推荐的 NF4 QLoRA。",
    )
    parser.add_argument("--run-tag", type=str, default="mask_aux_v1", help="Mask 辅助监督实验标识；冒烟测试请使用 smoke。")
    parser.add_argument("--fold", type=int, default=0, help="运行单个 fold，范围 0-4。")
    parser.add_argument("--all-folds", action="store_true", help="依次运行五折交叉验证。")
    parser.add_argument("--epochs", type=float, default=10.0)
    parser.add_argument("--mask-loss-weight", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--max-train-examples", type=int, default=0, help="仅用于冒烟测试。")
    parser.add_argument("--eval-limit", type=int, default=0, help="仅用于评估冒烟测试。")
    parser.add_argument("--rebuild-manifest", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--leave-drive-mounted", action="store_true", help="兼容旧命令；当前入口始终保持 Drive 挂载。")
    return parser.parse_args()


def run_command(command: list[str]) -> None:
    print("\n[运行]", " ".join(str(x) for x in command), flush=True)
    subprocess.run(command, check=True)


def ensure_model_local() -> None:
    if not MODEL_DRIVE.is_dir():
        raise FileNotFoundError(f"Drive 基座模型不存在：{MODEL_DRIVE}")
    required = [
        "config.json",
        "model.safetensors.index.json",
        "model.safetensors-00001-of-00004.safetensors",
        "model.safetensors-00002-of-00004.safetensors",
        "model.safetensors-00003-of-00004.safetensors",
        "model.safetensors-00004-of-00004.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "chat_template.jinja",
    ]
    def snapshot_complete(path: Path) -> bool:
        if not path.is_dir() or not all((path / name).is_file() for name in required):
            return False
        return all(
            (path / name).stat().st_size == (MODEL_DRIVE / name).stat().st_size
            for name in required
        )

    if snapshot_complete(MODEL_LOCAL):
        print(f"[模型] 本地模型快照已存在且关键文件大小校验通过：{MODEL_LOCAL}")
        return
    MODEL_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        run_command([
            "rsync", "-ah", "--info=progress2",
            str(MODEL_DRIVE) + "/", str(MODEL_LOCAL) + "/",
        ])
    else:
        shutil.copytree(MODEL_DRIVE, MODEL_LOCAL, dirs_exist_ok=True)
    missing = [x for x in required if not (MODEL_LOCAL / x).is_file()]
    mismatched = [
        x for x in required
        if (MODEL_LOCAL / x).is_file()
        and (MODEL_LOCAL / x).stat().st_size != (MODEL_DRIVE / x).stat().st_size
    ]
    if missing or mismatched:
        raise RuntimeError(f"模型复制后完整性检查失败：missing={missing}, size_mismatch={mismatched}")


def aggregate_cv(
    seed: int, expected_case_count: int, run_tag: str = "v2", finetune_mode: str = "bf16_lora"
) -> Path:
    codes = [x["code"] for x in LABELS]
    class_frames = []
    joint_frames = []
    for fold in range(5):
        run_id = build_run_id(finetune_mode, run_tag, seed, fold)
        evaluation = EXPERIMENT_ROOT / run_id / "evaluation"
        class_file = evaluation / "classification_predictions.csv"
        if not class_file.is_file():
            raise FileNotFoundError(f"五折汇总缺少测试结果：{class_file}")
        class_frames.append(pd.read_csv(class_file, dtype={"case_id": str, "patient_id": str}))
        joint_file = evaluation / "joint_predictions.csv"
        if joint_file.is_file():
            joint_frames.append(pd.read_csv(joint_file, dtype={"case_id": str, "patient_id": str}))

    combined = pd.concat(class_frames, ignore_index=True)
    if combined["case_id"].duplicated().any():
        raise RuntimeError("五折测试预测中出现重复病例，检查 splits.json 是否正确。")
    if len(combined) != expected_case_count:
        raise RuntimeError(
            f"五折预测未覆盖 Manifest 中的 {expected_case_count} 例：当前 {len(combined)} 例。"
        )

    y_true = combined["true_label"].astype(str).tolist()
    y_pred = combined["predicted_label"].astype(str).tolist()
    report = classification_report(
        y_true, y_pred, labels=codes, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=codes)
    summary = {
        "seed": seed,
        "finetune_mode": finetune_mode,
        "fold_count": 5,
        "case_count": len(combined),
        "unique_patient_count": int(combined["patient_id"].nunique()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=codes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=codes, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "invalid_prediction_count": int((combined["predicted_label"] == "INVALID").sum()),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "note": "病例级 pooled 五折结果；患者级分组，所有病例恰好作为测试集一次。",
    }

    output = EXPERIMENT_ROOT / build_cv_dir_name(finetune_mode, run_tag, seed)
    output.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output / "classification_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(matrix, index=[f"true_{x}" for x in codes], columns=[f"pred_{x}" for x in codes]).to_csv(
        output / "confusion_matrix.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(report).T.to_csv(output / "classification_report.csv", encoding="utf-8-sig")
    write_json(output / "classification_metrics.json", summary)

    if joint_frames:
        joint = pd.concat(joint_frames, ignore_index=True)
        if joint["case_id"].duplicated().any():
            raise RuntimeError("五折联合生成预测中出现重复病例。")
        if len(joint) != expected_case_count:
            raise RuntimeError(
                f"五折联合生成预测未覆盖全部 {expected_case_count} 例：当前 {len(joint)} 例。"
            )
        joint.to_csv(output / "joint_predictions.csv", index=False, encoding="utf-8-sig")
        rouge = pd.to_numeric(joint["report_rouge_l_char"], errors="coerce").dropna()
        joint_summary = {
            "test_case_count": len(joint),
            "char_rouge_l_mean": float(rouge.mean()) if len(rouge) else None,
            "joint_json_parse_rate": float(
                joint["json_parse_success"].map(
                    lambda value: str(value).strip().lower() in {"true", "1", "yes"}
                ).mean()
            ),
            "note": "全部病例均参与联合生成；五折测试预测中每例恰好出现一次。",
        }
        write_json(output / "report_metrics.json", joint_summary)
        summary["report_generation"] = joint_summary
        write_json(output / "cross_validation_summary.json", summary)
    else:
        write_json(output / "cross_validation_summary.json", summary)
    print(f"[五折汇总] 已保存：{output}")
    print(json.dumps({
        "accuracy": summary["accuracy"],
        "macro_f1": summary["macro_f1"],
        "balanced_accuracy": summary["balanced_accuracy"],
    }, ensure_ascii=False, indent=2))
    return output


def main() -> None:
    args = parse_args()
    if args.all_folds and not 0 <= args.fold <= 4:
        raise ValueError("--fold 必须在 0-4。")
    if not args.all_folds and not 0 <= args.fold <= 4:
        raise ValueError("--fold 必须在 0-4。")

    # drive.mount() 只能在 Colab Notebook 的 IPython Kernel 中交互执行。
    # 本文件由 !python 启动为子进程，因此只检查 Notebook 是否已提前挂载 Drive。
    require_drive_mount(EXPERIMENT_ROOT)
    try:
        if args.rebuild_manifest or not (MANIFEST_DIR / "manifest.csv").is_file():
            run_command([
                sys.executable, str(HERE / "build_manifest.py"),
                "--seed", str(args.seed),
                "--output-dir", str(MANIFEST_DIR),
            ])
        else:
            print(f"[Manifest] 使用已存在的 Manifest：{MANIFEST_DIR}")

        ensure_model_local()

        if not args.skip_preflight:
            manifest = pd.read_csv(MANIFEST_DIR / "manifest.csv")
            if manifest.empty:
                raise RuntimeError("Manifest 为空。")
            sample_image = str(manifest.iloc[0]["image_path"])
            run_command([
                sys.executable, str(HERE / "preflight_mask.py"),
                "--model-dir", str(MODEL_LOCAL),
                "--sample-image", sample_image,
                "--sample-mask", str(manifest.iloc[0]["mask_path"]),
                "--mask-loss-weight", str(args.mask_loss_weight),
                "--finetune-mode", args.finetune_mode,
                "--report", str(EXPERIMENT_ROOT / "preflight_mask_report.json"),
            ])

        folds = list(range(5)) if args.all_folds else [args.fold]
        for fold in folds:
            run_id = build_run_id(args.finetune_mode, args.run_tag, args.seed, fold)
            run_command([
                sys.executable, str(HERE / "train_mask.py"),
                "--model-dir", str(MODEL_LOCAL),
                "--manifest", str(MANIFEST_DIR / "manifest.csv"),
                "--splits", str(MANIFEST_DIR / "splits.json"),
                "--drive-experiment-root", str(EXPERIMENT_ROOT),
                "--local-run-root", str(LOCAL_RUN_ROOT),
                "--run-id", run_id,
                "--finetune-mode", args.finetune_mode,
                "--fold", str(fold),
                "--seed", str(args.seed),
                "--epochs", str(args.epochs),
                "--learning-rate", str(args.learning_rate),
                "--save-steps", str(args.save_steps),
                "--max-train-examples", str(args.max_train_examples),
                "--mask-loss-weight", str(args.mask_loss_weight),
            ])
            eval_command = [
                sys.executable, str(HERE / "evaluate.py"),
                "--model-dir", str(MODEL_LOCAL),
                "--manifest", str(MANIFEST_DIR / "manifest.csv"),
                "--splits", str(MANIFEST_DIR / "splits.json"),
                "--drive-experiment-root", str(EXPERIMENT_ROOT),
                "--local-run-root", str(LOCAL_RUN_ROOT),
                "--run-id", run_id,
                "--finetune-mode", args.finetune_mode,
                "--fold", str(fold),
                "--seed", str(args.seed),
                "--limit", str(args.eval_limit),
                "--keep-drive-mounted",
            ]
            run_command(eval_command)

        if args.all_folds and args.max_train_examples == 0 and args.eval_limit == 0:
            expected_case_count = len(pd.read_csv(MANIFEST_DIR / "manifest.csv"))
            aggregate_cv(args.seed, expected_case_count, args.run_tag, args.finetune_mode)
    finally:
        # 子进程没有 Colab IPython Kernel，不能调用 drive.flush_and_unmount()。
        # 保持 Drive 挂载；用户在 Notebook 中确认命令结束后再手动刷新/卸载。
        os.sync()
        print("[Drive] 已请求刷新本地文件系统；Drive 保持挂载。训练结束后请在 Notebook 中手动 flush_and_unmount。")


if __name__ == "__main__":
    main()
