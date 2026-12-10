import json
import tempfile
import unittest
from pathlib import Path

from data_pipeline import LABELS, LABEL_TO_ID, build_task_examples, evidence_payload, gland_name, make_target
from build_manifest import build_splits, load_json_records, norm_id
import pandas as pd


class DataPipelineTests(unittest.TestCase):
    def test_five_class_mapping_is_explicit_and_stable(self):
        self.assertEqual([x["code"] for x in LABELS], ["ACC", "BCA", "MEC", "PA", "Warthin"])
        self.assertEqual(LABEL_TO_ID, {"ACC": 0, "BCA": 1, "MEC": 2, "PA": 3, "Warthin": 4})

    def test_evidence_payload_preserves_not_mentioned(self):
        payload = evidence_payload({
            "echo_level": "低回声",
            "boundary": "清",
            "shape": "规则",
            "cdfi_flow": {"present": False, "distribution": "内", "richness_and_pattern": "未见明显血流信号"},
        })
        self.assertEqual(payload["echo_level"], "低回声")
        self.assertEqual(payload["cystic_anechoic"], "未提及")
        self.assertEqual(payload["cdfi_flow"]["present"], False)
        self.assertEqual(payload["cdfi_flow"]["richness_and_pattern"], "未见明显血流信号")

    def test_target_formats(self):
        record = {
            "subtype": "PA",
            "report_text": "灰阶超声示病灶呈低回声。",
            "slots": {"echo_level": "低回声"},
        }
        self.assertEqual(make_target(record, "classify"), "PA")
        joint = json.loads(make_target(record, "joint"))
        self.assertEqual(joint["tumor_subtype"], "PA")
        self.assertEqual(joint["ultrasound_report"], "灰阶超声示病灶呈低回声。")
        self.assertEqual(joint["evidence_summary"]["echo_level"], "低回声")

    def test_joint_task_includes_records_regardless_of_legacy_flags(self):
        records = [
            {"case_id": "case_flagged", "report_eligible": False, "needs_manual_check": True},
            {"case_id": "case_unflagged", "report_eligible": True, "needs_manual_check": False},
        ]
        examples = build_task_examples(records, include_joint=True)
        self.assertEqual(len(examples), 4)
        joint_case_ids = [x["record"]["case_id"] for x in examples if x["task"] == "joint"]
        self.assertEqual(joint_case_ids, ["case_flagged", "case_unflagged"])

    def test_gland_names(self):
        self.assertEqual(gland_name("PG"), "腮腺")
        self.assertEqual(gland_name("SMG"), "颌下腺")

    def test_norm_id_keeps_suffix(self):
        self.assertEqual(norm_id("128071-1"), "128071-1")
        self.assertEqual(norm_id("110108.0"), "110108")


class ManifestSplitTests(unittest.TestCase):
    def test_five_fold_split_is_patient_grouped_and_exhaustive(self):
        rows = []
        for label in ("ACC", "BCA", "MEC", "PA", "Warthin"):
            for i in range(10):
                rows.append({"case_id": f"{label}_{i}", "patient_id": f"P_{label}_{i}", "subtype": label})
        rows.append({"case_id": "ACC_0_repeat", "patient_id": "P_ACC_0", "subtype": "ACC"})
        frame = pd.DataFrame(rows)
        splits = build_splits(frame, seed=42, n_splits=5)
        seen_test = []
        patient_by_case = dict(zip(frame["case_id"], frame["patient_id"]))
        for spec in splits["folds"].values():
            train_ids = set(spec["train_case_ids"])
            val_ids = set(spec["validation_case_ids"])
            test_ids = set(spec["test_case_ids"])
            self.assertFalse(train_ids & val_ids)
            self.assertFalse(train_ids & test_ids)
            self.assertFalse(val_ids & test_ids)
            train_patients = {patient_by_case[x] for x in train_ids}
            val_patients = {patient_by_case[x] for x in val_ids}
            test_patients = {patient_by_case[x] for x in test_ids}
            self.assertFalse(train_patients & val_patients)
            self.assertFalse(train_patients & test_patients)
            self.assertFalse(val_patients & test_patients)
            seen_test.extend(spec["test_case_ids"])
        self.assertEqual(len(seen_test), len(rows))
        self.assertEqual(set(seen_test), set(frame["case_id"]))

    def test_json_join_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.json"
            path.write_text(json.dumps([
                {"病例号": "110108", "text": "a"},
                {"病例号": "110108", "text": "b"},
            ], ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json_records(path, "病例号")


if __name__ == "__main__":
    unittest.main()
