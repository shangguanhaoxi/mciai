"""Exercise the public synthetic CLI without checkpoints or patient files."""

import csv
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


from run_llm_probe import Case, candidate_tokens, choose_donor


SCRIPT = Path(__file__).resolve().with_name("run_llm_probe.py")


class LLMProbeCLITest(unittest.TestCase):
    def check_synthetic(self, protocol):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            run = subprocess.run(
                [
                    sys.executable, str(SCRIPT), "--synthetic",
                    "--protocol", protocol, "--output-dir", str(out),
                ],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            for name in ("margins.csv", "layers.csv"):
                with (out / name).open(encoding="utf-8-sig", newline="") as handle:
                    table = list(csv.DictReader(handle))
                self.assertTrue(table, name)
            self.assertIn("<svg", (out / "layer_curve.svg").read_text(encoding="utf-8"))
            summary = json.loads((out / "run.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["synthetic"])
            self.assertEqual(summary["forward_calls"], 24 if protocol == "single" else 40)
            if protocol == "single":
                self.assertEqual(set(summary["conditions"]), {"native_single"})
            else:
                cond = summary["conditions"]
                self.assertEqual(cond["baseline"]["endpoint_auroc"], 1.0)
                self.assertEqual(cond["baseline"]["mean_abs_margin_shift"], 0.0)
                self.assertGreater(cond["swap_bmode"]["mean_abs_margin_shift"],
                                   cond["swap_cdfi"]["mean_abs_margin_shift"])

    def test_dual(self):
        self.check_synthetic("dual-v1")

    def test_single(self):
        self.check_synthetic("single")


class InputChecksTest(unittest.TestCase):
    def test_donor_excludes_same_patient_and_other_gland(self):
        case = Case("1", "A", "PG", "BCA", "", "a.png", "a.nrrd")
        pool = [
            replace(case, case_id="2", cdfi="second.png"),
            replace(case, case_id="3", patient_id="B", gland="SMG", cdfi="other.png"),
            replace(case, case_id="4", patient_id="C", cdfi="match.png"),
        ]
        self.assertEqual(choose_donor(case, pool, "cdfi", 42).case_id, "4")
        with self.assertRaisesRegex(ValueError, "No eligible"):
            choose_donor(case, pool[:-1], "cdfi", 42)

    def test_candidate_prefix_is_verified_and_keeps_all_subtokens(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return {"prefix": [1], "prefixBCA": [1, 2, 3], "prefixPA": [1, 4]}[text]

            def decode(self, ids):
                return {(2, 3): "BCA", (4,): "PA"}[tuple(ids)]

        t = Tokenizer()
        self.assertEqual(candidate_tokens(t, "prefix"), ((2, 3), (4,)))
        t.encode = lambda text, **_: [7] if text == "prefixBCA" else [1]
        with self.assertRaisesRegex(ValueError, "boundary"):
            candidate_tokens(t, "prefix")


if __name__ == "__main__":
    unittest.main()
