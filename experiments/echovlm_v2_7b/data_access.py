#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Manifest parsing and strict patient-level fold loading for EchoVLM."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import pandas as pd


def load_manifest_records(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(path, dtype={"case_id": str, "patient_id": str})
    required = {
        "case_id", "patient_id", "gland_code", "subtype", "label_id",
        "outpatient_text", "report_text", "slots_json", "image_path", "volume_path",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing required fields: {sorted(missing)}")
    records = frame.to_dict("records")
    for record in records:
        for obsolete in ("report_eligible", "needs_manual_check", "check_reason"):
            record.pop(obsolete, None)
        record["slots"] = json.loads(record.pop("slots_json"))
        record["subtype"] = str(record["subtype"]).strip()
        record["label_id"] = int(record["label_id"])
        label_to_id = {"ACC": 0, "BCA": 1, "MEC": 2, "PA": 3, "Warthin": 4}
        if record["subtype"] not in label_to_id:
            raise ValueError(f"Unknown subtype in case {record['case_id']}: {record['subtype']}")
        if record["label_id"] != label_to_id[record["subtype"]]:
            raise ValueError(f"Subtype/label_id mismatch in case {record['case_id']}")
    if len({str(record["case_id"]) for record in records}) != len(records):
        raise ValueError("Manifest contains duplicate case_id values.")
    return records


def load_fold_records(records: list[dict[str, Any]], split_path: Path, fold: int):
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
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
        raise RuntimeError("Fold case IDs do not exactly cover the Manifest.")
    train = [by_id[str(case_id)] for case_id in spec["train_case_ids"]]
    validation = [by_id[str(case_id)] for case_id in spec["validation_case_ids"]]
    test = [by_id[str(case_id)] for case_id in spec["test_case_ids"]]
    patient_sets = [
        {str(record["patient_id"]) for record in part}
        for part in (train, validation, test)
    ]
    if patient_sets[0] & patient_sets[1] or patient_sets[0] & patient_sets[2] or patient_sets[1] & patient_sets[2]:
        raise RuntimeError("Patient-level leakage detected between train/validation/test.")
    return train, validation, test
