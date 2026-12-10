#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从病理表、初诊 JSON、超声报告 JSON 和 Drive 图像目录构建病例级 Manifest。"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from data_pipeline import LABELS, LABEL_TO_ID, GLAND_NAMES


DEFAULT_DATA_ROOT = Path("/content/drive/MyDrive/data")
DEFAULT_IMAGE_ROOT = DEFAULT_DATA_ROOT / "重新标注_按编号整理"
DEFAULT_PATHOLOGY = DEFAULT_DATA_ROOT / "病理资料.xlsx"
DEFAULT_OUTPATIENT = DEFAULT_DATA_ROOT / "门诊信息-gemini/outpatient_gemini_392.json"
DEFAULT_REPORT = DEFAULT_DATA_ROOT / "超声报告文字版本-Gemini/ultrasound_cot_clean_392_v3.json"
DEFAULT_OUTPUT = DEFAULT_DATA_ROOT / "experiments/qwen35_baseline/data_manifest"
PATHOLOGY_SHEET = "匹配结果（392条）"


def norm_id(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    value = str(value).strip()
    if value.endswith(".0") and value[:-2].isdigit():
        value = value[:-2]
    return value


def load_json_records(path: Path, id_key: str) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} 应为 JSON 数组。")
    result: dict[str, dict[str, Any]] = {}
    for row in payload:
        case_id = norm_id(row.get(id_key))
        if not case_id:
            raise ValueError(f"{path} 中存在空病例编号。")
        if case_id in result:
            raise ValueError(f"{path} 中病例编号重复：{case_id}")
        result[case_id] = row
    return result


def build_splits(frame: pd.DataFrame, seed: int, n_splits: int = 5) -> dict[str, Any]:
    """五折 StratifiedGroupKFold；每折再从训练部分抽取患者级验证集。"""
    y = frame["subtype"].astype(str).to_numpy()
    groups = frame["patient_id"].astype(str).to_numpy()
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: dict[str, Any] = {}
    assigned = {}
    for fold, (train_idx, test_idx) in enumerate(outer.split(frame, y, groups)):
        train_frame = frame.iloc[train_idx].reset_index(drop=True)
        inner = StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=seed + 1000 + fold,
        )
        inner_train_rel, val_rel = next(
            inner.split(train_frame, train_frame["subtype"], train_frame["patient_id"])
        )
        train_rows = train_frame.iloc[inner_train_rel]
        val_rows = train_frame.iloc[val_rel]
        test_rows = frame.iloc[test_idx]

        train_patients = set(train_rows["patient_id"].astype(str))
        val_patients = set(val_rows["patient_id"].astype(str))
        test_patients = set(test_rows["patient_id"].astype(str))
        if train_patients & val_patients or train_patients & test_patients or val_patients & test_patients:
            raise RuntimeError(f"fold={fold} 出现患者级数据泄漏。")

        for case_id in test_rows["case_id"].astype(str):
            if case_id in assigned:
                raise RuntimeError(f"病例被分配到多个测试折：{case_id}")
            assigned[case_id] = fold

        folds[str(fold)] = {
            "train_case_ids": train_rows["case_id"].astype(str).tolist(),
            "validation_case_ids": val_rows["case_id"].astype(str).tolist(),
            "test_case_ids": test_rows["case_id"].astype(str).tolist(),
            "train_patient_count": len(train_patients),
            "validation_patient_count": len(val_patients),
            "test_patient_count": len(test_patients),
            "train_case_count": len(train_rows),
            "validation_case_count": len(val_rows),
            "test_case_count": len(test_rows),
            "test_class_counts": dict(Counter(test_rows["subtype"].astype(str))),
        }

    if set(assigned) != set(frame["case_id"].astype(str)):
        raise RuntimeError("五折测试集合并后未覆盖全部病例。")
    if len(assigned) != len(frame):
        raise RuntimeError("五折测试集合并后病例数量不正确。")
    return {
        "method": "StratifiedGroupKFold",
        "n_splits": n_splits,
        "seed": seed,
        "group_key": "匿名患者编号",
        "folds": folds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建去标识化病例索引和患者级五折划分。")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--pathology-xlsx", type=Path, default=None)
    parser.add_argument("--outpatient-json", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()
    args.image_root = args.image_root or (args.data_root / "重新标注_按编号整理")
    args.pathology_xlsx = args.pathology_xlsx or (args.data_root / "病理资料.xlsx")
    args.outpatient_json = args.outpatient_json or (args.data_root / "门诊信息-gemini/outpatient_gemini_392.json")
    args.report_json = args.report_json or (args.data_root / "超声报告文字版本-Gemini/ultrasound_cot_clean_392_v3.json")
    args.output_dir = args.output_dir or (args.data_root / "experiments/qwen35_baseline/data_manifest")

    for path in (args.image_root, args.pathology_xlsx, args.outpatient_json, args.report_json):
        if not path.exists():
            raise FileNotFoundError(f"数据源不存在：{path}")
    if args.n_splits != 5:
        raise ValueError("当前预设实验固定为五折患者级交叉验证。")

    pathology = pd.read_excel(
        args.pathology_xlsx,
        sheet_name=PATHOLOGY_SHEET,
        dtype={
            "编号": str,
            "匿名患者编号": str,
            "腺体部位": str,
            "良恶性": str,
            "病理亚型": str,
            "病理类型": str,
        },
    )
    required = {"编号", "匿名患者编号", "腺体部位", "良恶性", "病理亚型"}
    missing_columns = required - set(pathology.columns)
    if missing_columns:
        raise ValueError(f"病理表缺少字段：{sorted(missing_columns)}")

    outpatient = load_json_records(args.outpatient_json, "病例号")
    reports = load_json_records(args.report_json, "编号")

    pathology["case_id"] = pathology["编号"].map(norm_id)
    pathology["patient_id"] = pathology["匿名患者编号"].map(norm_id)
    pathology["subtype"] = pathology["病理亚型"].astype(str).str.strip()
    pathology["gland_code"] = pathology["腺体部位"].astype(str).str.strip()
    pathology["malignancy"] = pd.to_numeric(pathology["良恶性"], errors="coerce")
    pathology["pathology_detail"] = pathology["病理类型"].fillna("").astype(str)

    if pathology["case_id"].eq("").any() or pathology["patient_id"].eq("").any():
        raise ValueError("病理表存在空病例编号或空匿名患者编号。")
    if pathology["case_id"].duplicated().any():
        duplicates = pathology.loc[pathology["case_id"].duplicated(False), "case_id"].tolist()
        raise ValueError(f"病理表病例编号重复：{duplicates[:20]}")
    unknown = sorted(set(pathology["subtype"]) - set(LABEL_TO_ID))
    if unknown:
        raise ValueError(
            f"病理表出现预设五分类以外的亚型：{unknown}。"
            "请先核实标签定义，不允许自动并入其他类别。"
        )
    unknown_glands = sorted(set(pathology["gland_code"]) - set(GLAND_NAMES))
    if unknown_glands:
        raise ValueError(f"病理表出现未配置的腺体代码：{unknown_glands}")
    if pathology["malignancy"].isna().any() or not set(pathology["malignancy"].astype(int)).issubset({0, 1}):
        raise ValueError("良恶性字段必须为 0/1。")

    expected_malignancy = {"ACC": 1, "BCA": 0, "MEC": 1, "PA": 0, "Warthin": 0}
    for row in pathology.itertuples(index=False):
        if int(row.malignancy) != expected_malignancy[row.subtype]:
            raise ValueError(
                f"病理亚型与良恶性字段冲突：case={row.case_id}, subtype={row.subtype}, malignancy={row.malignancy}"
            )

    case_ids = set(pathology["case_id"])
    for name, records in (("初诊", outpatient), ("超声报告", reports)):
        actual = set(records)
        if actual != case_ids:
            missing = sorted(case_ids - actual)
            extra = sorted(actual - case_ids)
            raise ValueError(
                f"{name}病例编号与病理表不一致：missing={missing[:20]}, extra={extra[:20]}"
            )

    # 同一匿名患者的重复病例必须有一致的病理亚型和腺体部位。
    for patient_id, group in pathology.groupby("patient_id"):
        if group["subtype"].nunique() != 1 or group["gland_code"].nunique() != 1:
            raise ValueError(f"同一匿名患者的病理标签或腺体部位不一致：{patient_id}")

    rows: list[dict[str, Any]] = []
    missing_images: list[str] = []
    invalid_images: list[str] = []
    missing_masks: list[str] = []
    missing_volumes: list[str] = []

    for row in pathology.itertuples(index=False):
        case_id = row.case_id
        case_dir = args.image_root / case_id
        if not case_dir.is_dir():
            missing_images.append(f"{case_id}:case_folder")
            continue
        image_candidates = sorted(case_dir.glob("CDFI_*.png"))
        if len(image_candidates) != 1:
            missing_images.append(f"{case_id}:expected_one_CDFI_png_found_{len(image_candidates)}")
            continue
        image_path = image_candidates[0]
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.size
                image_mode = image.mode
        except Exception as exc:
            invalid_images.append(f"{case_id}:{type(exc).__name__}:{exc}")
            continue

        mask_path = case_dir / f"{case_id}.seg.nrrd"
        volume_path = case_dir / f"{case_id}.nrrd"
        if not mask_path.is_file():
            missing_masks.append(case_id)
        if not volume_path.is_file():
            missing_volumes.append(case_id)

        out = outpatient[case_id]
        report = reports[case_id]
        outpatient_text = str(out.get("门诊初诊文本", "")).strip()
        report_text = str(report.get("cot_ultrasound_text", "")).strip()
        if not outpatient_text:
            raise ValueError(f"病例缺少初诊文本：{case_id}")
        if not report_text:
            raise ValueError(f"病例缺少 cot_ultrasound_text：{case_id}")
        slots = report.get("slots") or {}
        if not isinstance(slots, dict):
            raise ValueError(f"病例 slots 格式错误：{case_id}")
        manual_check = bool(report.get("needs_manual_check", False))
        gland_code = str(row.gland_code)
        rows.append({
            "case_id": case_id,
            "patient_id": str(row.patient_id),
            "gland_code": gland_code,
            "gland_name": GLAND_NAMES[gland_code],
            "malignancy": int(row.malignancy),
            "subtype": str(row.subtype),
            "label_id": LABEL_TO_ID[str(row.subtype)],
            "pathology_detail": str(row.pathology_detail),
            "outpatient_text": outpatient_text,
            "report_text": report_text,
            "slots_json": json.dumps(slots, ensure_ascii=False),
            "flags_json": json.dumps(report.get("flags") or {}, ensure_ascii=False),
            "needs_manual_check": manual_check,
            "check_reason": str(report.get("check_reason", "") or ""),
            "report_eligible": not manual_check,
            "image_path": str(image_path.resolve()),
            "image_relative_path": image_path.relative_to(args.image_root).as_posix(),
            "image_file_name": image_path.name,
            "image_width": int(width),
            "image_height": int(height),
            "image_mode": image_mode,
            "mask_path": str(mask_path.resolve()),
            "mask_exists": mask_path.is_file(),
            "volume_path": str(volume_path.resolve()),
            "volume_exists": volume_path.is_file(),
        })

    if missing_images or invalid_images:
        raise RuntimeError(
            "图像完整性检查未通过。"
            f"缺失/多图={len(missing_images)}，无效图像={len(invalid_images)}；"
            f"示例缺失={missing_images[:20]}，示例无效={invalid_images[:10]}"
        )

    frame = pd.DataFrame(rows)
    if len(frame) != len(pathology):
        raise RuntimeError(f"Manifest 记录数异常：{len(frame)} != {len(pathology)}")

    split_payload = build_splits(frame, seed=args.seed, n_splits=args.n_splits)
    for fold, split in split_payload["folds"].items():
        split_payload["folds"][fold]["report_train_case_count"] = int(
            frame[frame["case_id"].isin(split["train_case_ids"])]["report_eligible"].sum()
        )
        split_payload["folds"][fold]["report_validation_case_count"] = int(
            frame[frame["case_id"].isin(split["validation_case_ids"])]["report_eligible"].sum()
        )
        split_payload["folds"][fold]["report_test_case_count"] = int(
            frame[frame["case_id"].isin(split["test_case_ids"])]["report_eligible"].sum()
        )

    class_entries = []
    for item in LABELS:
        subset = frame[frame["subtype"] == item["code"]]
        class_entries.append({
            **item,
            "case_count": int(len(subset)),
            "patient_count": int(subset["patient_id"].nunique()),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "manifest.csv", index=False, encoding="utf-8-sig")
    with (args.output_dir / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for record in rows:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    mapping = {
        "source_file": args.pathology_xlsx.name,
        "source_sheet": PATHOLOGY_SHEET,
        "source_column": "病理亚型",
        "case_id_column": "编号",
        "patient_group_column": "匿名患者编号",
        "mapping_order": "固定顺序 ACC, BCA, MEC, PA, Warthin",
        "num_classes": 5,
        "case_count": int(len(frame)),
        "patient_count": int(frame["patient_id"].nunique()),
        "classes": class_entries,
        "label_to_id": LABEL_TO_ID,
        "note": "只映射病理表实际出现的五种亚型；不将未知类别静默归入其他类。",
    }
    (args.output_dir / "label_mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "splits.json").write_text(
        json.dumps(split_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "case_count": int(len(frame)),
        "patient_count": int(frame["patient_id"].nunique()),
        "repeated_patient_count": int((frame.groupby("patient_id").size() > 1).sum()),
        "repeated_case_record_count": int(frame.groupby("patient_id").size().loc[lambda x: x > 1].sum()),
        "subtype_case_counts": {str(k): int(v) for k, v in frame["subtype"].value_counts().items()},
        "subtype_patient_counts": {
            str(k): int(v) for k, v in frame.drop_duplicates("patient_id")["subtype"].value_counts().items()
        },
        "gland_case_counts": {str(k): int(v) for k, v in frame["gland_code"].value_counts().items()},
        "report_eligible_count": int(frame["report_eligible"].sum()),
        "report_manual_check_count": int((~frame["report_eligible"]).sum()),
        "missing_mask_count": len(missing_masks),
        "missing_volume_count": len(missing_volumes),
        "image_count_verified": int(len(frame)),
        "image_dimensions": {
            "min_width": int(frame["image_width"].min()),
            "max_width": int(frame["image_width"].max()),
            "min_height": int(frame["image_height"].min()),
            "max_height": int(frame["image_height"].max()),
        },
        "mask_missing_case_ids": missing_masks,
        "volume_missing_case_ids": missing_volumes,
        "split_method": split_payload["method"],
        "split_seed": args.seed,
    }
    (args.output_dir / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps({
        "manifest": str(args.output_dir / "manifest.csv"),
        "splits": str(args.output_dir / "splits.json"),
        "label_mapping": str(args.output_dir / "label_mapping.json"),
        "summary": summary,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
