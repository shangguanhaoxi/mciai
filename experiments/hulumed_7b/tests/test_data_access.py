import json

import pandas as pd
import pytest

from data_access import load_fold_records, load_manifest_records


def _write_manifest(path):
    rows = [
        {
            "case_id": "c1", "patient_id": "p1", "gland_code": "PG", "subtype": "ACC",
            "label_id": 0, "outpatient_text": "text1", "report_text": "report1",
            "slots_json": "{\"echo_level\":\"低回声\"}", "image_path": "/x/c1.png", "volume_path": "/x/c1.nrrd",
        },
        {
            "case_id": "c2", "patient_id": "p2", "gland_code": "SMG", "subtype": "BCA",
            "label_id": 1, "outpatient_text": "text2", "report_text": "report2",
            "slots_json": "{}", "image_path": "/x/c2.png", "volume_path": "/x/c2.nrrd",
        },
        {
            "case_id": "c3", "patient_id": "p3", "gland_code": "PG", "subtype": "MEC",
            "label_id": 2, "outpatient_text": "text3", "report_text": "report3",
            "slots_json": "{}", "image_path": "/x/c3.png", "volume_path": "/x/c3.nrrd",
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_manifest_and_fold_loading_preserve_patient_groups(tmp_path):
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
    assert len(records) == 3
    assert train[0]["slots"]["echo_level"] == "低回声"
    assert train[0]["patient_id"] == "p1"
    assert validation[0]["case_id"] == "c2"
    assert test[0]["case_id"] == "c3"


def test_patient_leakage_is_rejected(tmp_path):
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
    records[1]["patient_id"] = "p1"
    with pytest.raises(RuntimeError, match="Patient-level leakage"):
        load_fold_records(records, splits, 0)


def test_label_mismatch_is_rejected(tmp_path):
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest)
    frame = pd.read_csv(manifest)
    frame.loc[0, "label_id"] = 4
    frame.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="Subtype/label_id mismatch"):
        load_manifest_records(manifest)
