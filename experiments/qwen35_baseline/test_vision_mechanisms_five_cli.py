"""Independent CLI test of five-class split exports and leakage safeguards."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mechanism_metrics import FIVE_LABELS

SCRIPT = Path(__file__).resolve().with_name("run_vision_mechanisms.py")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class MechanismsFiveCLITest(unittest.TestCase):
    def test_both_recomputes_separate_and_exploratory_lens_and_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--synthetic", "--protocol", "dual-v1",
                 "--task", "five-class", "--eval-split", "both", "--experiments", "2a", "4a",
                 "--output-dir", str(out)],
                text=True, capture_output=True, timeout=90,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            completion = json.loads((out / "mechanism_run.json").read_text())
            self.assertEqual(completion["status"], "complete")
            self.assertTrue(completion["synthetic"])
            case_sets = {}
            for split, actual in (
                ("test", {"test"}), ("validation", {"validation"}),
                ("pooled_exploratory", {"test", "validation"}),
            ):
                layer_rows = csv_rows(out / split / "logit_lens_layers.csv")
                case_rows = csv_rows(out / split / "logit_lens_cases.csv")
                transfer_rows = csv_rows(out / split / "cross_layer_transfer.csv")
                self.assertEqual({r["split"] for r in layer_rows}, {split})
                self.assertEqual({r["split"] for r in case_rows}, actual)
                self.assertEqual({r["label"] for r in case_rows}, set(FIVE_LABELS))
                self.assertEqual({r["label"] for r in layer_rows}, {*FIVE_LABELS, "macro"})
                self.assertEqual({int(r["layer"]) for r in layer_rows}, set(range(1, 33)))
                self.assertEqual({int(r["layer"]) for r in transfer_rows}, set(range(12, 33)))
                case_sets[split] = {(r["case_id"], r["patient_id"]) for r in case_rows}
            self.assertFalse({p for _, p in case_sets["test"]} & {p for _, p in case_sets["validation"]})
            self.assertEqual(case_sets["pooled_exploratory"], case_sets["test"] | case_sets["validation"])
