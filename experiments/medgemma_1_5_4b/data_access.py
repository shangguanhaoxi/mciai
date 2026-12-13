#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Manifest parsing and strict patient-level fold loading for Hulu-Med."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


LABEL_TO_ID = {"ACC": 0, "BCA": 1, "MEC": 2, "PA": 3, "Warthin": 4}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {path}")
    frame = pd.read_csv(path, dtype={"case_id": str, "patient_id": str})
    required = {
        "case_id", "patient_id", "gland_code", "subtype", "label_id",
        "outpatient_text", "report_text", "slots_json", "image_path", "volume_path",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing required fields: {sorted(missing)}")

    records: list[dict[str, Any]] = []
    for raw in frame.to_dict("records"):
        record = dict(raw)
        for obsolete in ("report_eligible", "needs_manual_check", "check_reason"):
            record.pop(obsolete, None)

        case_id = str(record["case_id"]).strip()
        patient_id = str(record["patient_id"]).strip()
        subtype = str(record["subtype"]).strip()
        if not case_id or case_id.lower() == "nan":
            raise ValueError("Manifest contains an empty case_id.")
        if not patient_id or patient_id.lower() == "nan":
            raise ValueError(f"Manifest case {case_id} has an empty patient_id.")
        if subtype not in LABEL_TO_ID:
            raise ValueError(f"Unknown subtype in case {case_id}: {subtype!r}")
        try:
            label_id = int(record["label_id"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid label_id in case {case_id}") from exc
        if label_id != LABEL_TO_ID[subtype]:
            raise ValueError(
                f"Subtype/label_id mismatch in case {case_id}: {subtype} -> {label_id}"
            )

        slots_value = record.pop("slots_json")
        if isinstance(slots_value, dict):
            slots = slots_value
        elif pd.isna(slots_value) or not str(slots_value).strip():
            slots = {}
        else:
            try:
                slots = json.loads(str(slots_value))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid slots_json in case {case_id}") from exc
        if not isinstance(slots, dict):
            raise ValueError(f"slots_json must decode to an object in case {case_id}")

        record["case_id"] = case_id
        record["patient_id"] = patient_id
        record["subtype"] = subtype
        record["label_id"] = label_id
        record["slots"] = slots
        record["outpatient_text"] = "" if pd.isna(record["outpatient_text"]) else str(record["outpatient_text"])
        record["report_text"] = "" if pd.isna(record["report_text"]) else str(record["report_text"])
        records.append(record)

    case_ids = [record["case_id"] for record in records]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Manifest contains duplicate case_id values.")
    if not records:
        raise ValueError("Manifest is empty.")
    return records


def load_fold_records(
    records: list[dict[str, Any]],
    split_path: str | Path,
    fold: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if fold not in range(5):
        raise ValueError(f"fold must be in 0..4, got {fold}")
    split_path = Path(split_path)
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file does not exist: {split_path}")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    fold_key = str(int(fold))
    if fold_key not in split.get("folds", {}):
        raise ValueError(f"splits.json does not contain fold={fold}")

    spec = split["folds"][fold_key]
    by_id = {str(record["case_id"]): record for record in records}
    train_ids = set(map(str, spec["train_case_ids"]))
    val_ids = set(map(str, spec["validation_case_ids"]))
    test_ids = set(map(str, spec["test_case_ids"]))

    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("Case-level overlap detected between train/validation/test.")
    if train_ids | val_ids | test_ids != set(by_id):
        raise RuntimeError(
            "Fold case IDs do not exactly cover the Manifest. "
            "Do not silently drop cases or use a different split file."
        )

    train = [by_id[str(case_id)] for case_id in spec["train_case_ids"]]
    validation = [by_id[str(case_id)] for case_id in spec["validation_case_ids"]]
    test = [by_id[str(case_id)] for case_id in spec["test_case_ids"]]

    patient_sets = [
        {str(record["patient_id"]) for record in part}
        for part in (train, validation, test)
    ]
    if (
        patient_sets[0] & patient_sets[1]
        or patient_sets[0] & patient_sets[2]
        or patient_sets[1] & patient_sets[2]
    ):
        raise RuntimeError("Patient-level leakage detected between train/validation/test.")

    return train, validation, test
