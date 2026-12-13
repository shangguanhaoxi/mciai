import json

import pandas as pd
import pytest

from data_access import load_fold_records, load_manifest_records


def _write_manifest(path):
    frame = pd.DataFrame([
        {
            "case_id": "c1", "patient_id": "p1", "gland_code": "PG",
            "subtype": "ACC", "label_id": 0, "outpatient_text": "",
            "report_text": "", "slots_json": "{}", "image_path": "c1.png",
            "volume_path": "c1.nrrd",
        },
        {
            "case_id": "c2", "patient_id": "p2", "gland_code": "PG",
            "subtype": "PA", "label_id": 3, "outpatient_text": "",
            "report_text": "", "slots_json": "{}", "image_path": "c2.png",
            "volume_path": "c2.nrrd",
        },
        {
            "case_id": "c3", "patient_id": "p3", "gland_code": "SMG",
            "subtype": "MEC", "label_id": 2, "outpatient_text": "",
            "report_text": "", "slots_json": "{}", "image_path": "c3.png",
            "volume_path": "c3.nrrd",
        },
    ])
    frame.to_csv(path, index=False)


def test_patient_level_fold_is_loaded_without_leakage(tmp_path):
    manifest = tmp_path / "manifest.csv"
    splits = tmp_path / "splits.json"
    _write_manifest(manifest)
    splits.write_text(json.dumps({
        "folds": {
            "0": {
                "train_case_ids": ["c1"],
                "validation_case_ids": ["c2"],
                "test_case_ids": ["c3"],
            }
        }
    }), encoding="utf-8")

    records = load_manifest_records(manifest)
    train, validation, test = load_fold_records(records, splits, 0)
    assert [x["case_id"] for x in train] == ["c1"]
    assert [x["case_id"] for x in validation] == ["c2"]
    assert [x["case_id"] for x in test] == ["c3"]


def test_patient_overlap_is_rejected(tmp_path):
    manifest = tmp_path / "manifest.csv"
    splits = tmp_path / "splits.json"
    _write_manifest(manifest)
    splits.write_text(json.dumps({
        "folds": {
            "0": {
                "train_case_ids": ["c1"],
                "validation_case_ids": ["c2"],
                "test_case_ids": ["c3"],
            }
        }
    }), encoding="utf-8")
    frame = pd.read_csv(manifest, dtype={"case_id": str, "patient_id": str})
    frame.loc[1, "patient_id"] = "p1"
    frame.to_csv(manifest, index=False)

    records = load_manifest_records(manifest)
    with pytest.raises(RuntimeError, match="Patient-level leakage"):
        load_fold_records(records, splits, 0)
