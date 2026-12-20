"""End-to-end synthetic CLI on the new entry point (no files from Drive)."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().with_name("run_vision_mechanisms.py")


class VisionMechanismCLITest(unittest.TestCase):
    def test_layer_exports_and_completion_marker(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            p = subprocess.run(
                [sys.executable, str(SCRIPT), "--synthetic", "--protocol", "dual-v1",
                 "--experiments", "2a", "4a", "--output-dir", str(out)],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            meta = json.loads((out / "mechanism_run.json").read_text())
            self.assertEqual(meta["status"], "complete")
            self.assertTrue(meta["synthetic"])
            with (out / "logit_lens_layers.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["layer"]) for r in rows], list(range(1, 33)))
            self.assertEqual([int(r["layer"]) for r in rows if r["full_attention"] == "True"],
                             list(range(4, 33, 4)))
            with (out / "logit_lens_cases.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), meta["test_exams"] * 32)
            with (out / "cross_layer_transfer.csv").open() as f:
                self.assertEqual([int(r["layer"]) for r in csv.DictReader(f)], list(range(12, 33)))
            self.assertIn("L32", (out / "logit_lens_layers.svg").read_text())

    def test_4b_requires_private_annotations(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run(
                [sys.executable, str(SCRIPT), "--protocol", "dual-v1",
                 "--experiments", "4b", "--output-dir", d],
                capture_output=True, text=True, timeout=90,
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("requires --objective-annotations", p.stderr)
