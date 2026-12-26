import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_cot_capture as cot


def complete():
    return json.dumps({"evidence_observation": {"bmode": "灰阶", "cdfi": "血流", "clinical": "初诊"},
                       "differential_reasoning": "比较两种不同亚型", "tumor_subtype": "PA"}, ensure_ascii=False)


class ParserTests(unittest.TestCase):
    def test_think_and_unmodified_raw(self):
        raw = "  <think>\n 针对候选分类 \n</think>\n" + complete() + "<|im_end|>"
        row = cot.generation_record(raw, [10, 11, 99], [99], 3)
        self.assertEqual(row["raw_generation"], raw)
        self.assertEqual(row["generated_token_ids"], [10, 11, 99])
        self.assertEqual(row["native_think"], "\n 针对候选分类 \n")
        self.assertEqual(row["parse_status"], "complete")
        self.assertEqual(row["finish_reason"], "eos")
        self.assertFalse(row["possibly_truncated"])

    def test_prefilled_think_and_unclosed_think(self):
        raw = " 分析 </think>\n" + complete()
        self.assertEqual(cot.parse_generation(raw, prefilled_open=True)["native_think"], "分析 ")
        row = cot.generation_record("partial", [12, 13], [99], 2, prefilled_open=True)
        self.assertEqual(row["raw_generation"], "partial")
        self.assertEqual(row["native_think"], "partial")
        self.assertEqual(row["native_think_status"], "unclosed")
        self.assertEqual(row["finish_reason"], "max_new_tokens")
        self.assertTrue(row["possibly_truncated"])
        self.assertIsNone(row["tumor_subtype"])

    def test_valid_json_at_limit_is_not_certain_complete(self):
        row = cot.generation_record(complete(), [1, 2], [99], 2)
        self.assertEqual(row["parse_status"], "complete")
        self.assertTrue(row["possibly_truncated"])

    def test_missing_sections_does_not_invent_them(self):
        row = cot.parse_generation('{"tumor_subtype":"MEC"}')
        self.assertEqual(row["tumor_subtype"], "MEC")
        self.assertEqual(row["parse_status"], "missing_sections")
        self.assertIsNone(row["differential_reasoning"])
        self.assertEqual(cot.parse_generation('{"tumor_subtype":[]}')["parse_status"], "invalid_subtype")

    def test_optional_code_fencing(self):
        fence = chr(96) * 3
        self.assertEqual(cot.parse_generation(f"{fence}json\n{complete()}\n{fence}\n<|im_end|>")["parse_status"],
                         "complete")


class CLITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = root = Path(self.tmp.name)
        self.manifest = root / "manifest.csv"
        self.splits = root / "splits.json"
        self.cfg = root / "cfg.json"
        self.model, self.adapter = root / "model", root / "adapter"
        self.model.mkdir()
        self.adapter.mkdir()
        for directory, name in [(self.model, "config.json"), (self.adapter, "adapter_config.json"),
                                (self.adapter, "adapter_model.safetensors")]:
            (directory / name).write_text("{}", encoding="utf-8")
        self.cfg.write_text(json.dumps(dict(input_protocol=cot.PROTOCOL, fold=0, finetune_mode="bf16_lora",
                                            precision="bfloat16", model_id="Qwen/Qwen3.5-9B")))
        self.argv = ["--manifest", str(self.manifest), "--splits", str(self.splits), "--run-config", str(self.cfg),
                     "--model-dir", str(self.model), "--adapter-path", str(self.adapter),
                     "--checkpoint-label", "fixture", "--output-dir", str(root / "out")]
        self.calls = []
        self.write_fixture()

    def write_fixture(self):
        ids = {"train": ["training-only"], "validation": [f"v{i}" for i in range(79)],
               "test": [f"t{i}" for i in range(80)]}
        self.splits.write_text(json.dumps({"folds": {"0": {k+"_case_ids": v for k, v in ids.items()}}}))
        cdfi, bmode = self.root / "cdfi-fixture.png", self.root / "bmode-fixture.nrrd"
        cdfi.write_bytes(b"fake-cdfi")
        bmode.write_bytes(b"fake-bmode")
        cols = ("case_id", "patient_id", "gland_code", "subtype", "outpatient_text",
                "image_path", "volume_path", "ultrasound_report", "pathology")
        with self.manifest.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            for cid in sum(ids.values(), []):
                writer.writerow([cid, "patient-"+cid, "PG", "PRIVATE_TRUTH_SENTINEL",
                                 "clinical "+cid, str(cdfi), str(bmode), "REPORT_SENTINEL", "PATHOLOGY_SENTINEL"])

    def runtime(self, _):
        def call(query):
            self.calls.append(query.clinical)
            payload = repr(cot.messages_for(query.clinical, "test bmode", "test cdfi"))
            for secret in ("PRIVATE_TRUTH_SENTINEL", "REPORT_SENTINEL", "PATHOLOGY_SENTINEL"):
                self.assertNotIn(secret, payload)
            self.assertEqual(set(vars(query)), {"case_id", "clinical", "bmode", "cdfi"})
            self.assertEqual(query.case_id, query.clinical.split()[-1])
            return cot.generation_record(complete(), [1, 9], [9], 30)
        return call

    def cli(self, *extra):
        original = cot.run
        def injected(args, cases, identity):
            return original(args, cases, identity, self.runtime)
        with patch.object(cot, "run", injected), patch.object(cot, "version", return_value="fixture"):
            cot.main(self.argv + list(extra))

    def test_smoke_split_and_resume(self):
        self.cli("--smoke-count", "2")
        self.assertEqual(self.calls, ["clinical v0", "clinical v1", "clinical t0", "clinical t1"])
        out = self.root / "out"
        for split in ("validation", "test"):
            lines = (out / split / "cot_predictions.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual({json.loads(x)["split"] for x in lines}, {split})
        with self.assertRaisesRegex(ValueError, "--resume"):
            self.cli("--smoke-count", "2")
        self.cli("--smoke-count", "2", "--resume")
        self.assertEqual(len(self.calls), 4)
        (out / "test" / "cases" / "0002.json").unlink()
        self.cli("--smoke-count", "2", "--resume")
        self.assertEqual(self.calls[-1], "clinical t1")
        self.assertEqual(len(self.calls), 5)
        with self.assertRaisesRegex(ValueError, "Resume refused"):
            self.cli("--smoke-count", "2", "--resume", "--max-new-tokens", "4")

    def test_original_fold_counts_no_train_and_separate_outputs(self):
        self.cli()
        out = self.root / "out"
        summary = json.loads((out / "cot_run_summary.json").read_text())
        self.assertEqual({k: v["rows"] for k, v in summary["splits"].items()}, cot.COUNTS)
        self.assertEqual(len(self.calls), 159)
        self.assertFalse(any("training-only" in x for x in self.calls))

    def test_single_split(self):
        self.cli("--eval-split", "validation", "--smoke-count", "1")
        self.assertEqual(self.calls, ["clinical v0"])
        self.assertFalse((self.root / "out" / "test").exists())

class RuntimeImageTests(unittest.TestCase):
    def test_case_id_reaches_real_bmode_loader_but_not_prompt(self):
        import nrrd
        import numpy as np
        from PIL import Image

        class ImagesChecked(Exception):
            pass

        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                images = [item["image"] for item in messages[1]["content"]
                          if item["type"] == "image"]
                self_test.assertEqual([im.size for im in images], [(2, 3), (4, 5)])
                self_test.assertEqual(images[0].getpixel((1, 2)), (6, 6, 6))
                self_test.assertEqual(images[1].getpixel((0, 0)), (255, 0, 0))
                self_test.assertNotIn(cid, repr(messages))
                raise ImagesChecked

        self_test = self
        cid = "synthetic-case-27"
        with tempfile.TemporaryDirectory() as temp:
            case_dir = Path(temp) / cid
            case_dir.mkdir()
            bmode = case_dir / (cid + ".nrrd")
            cdfi = case_dir / "cdfi.png"
            nrrd.write(str(bmode), np.arange(1, 7, dtype=np.uint8).reshape(2, 3),
                       index_order="F")
            Image.new("RGB", (4, 5), "red").save(cdfi)
            runtime = cot.Runtime.__new__(cot.Runtime)
            runtime.processor = Processor()
            query = cot.Query(cid, "合成初诊文本", str(bmode), str(cdfi))
            with self.assertRaises(ImagesChecked):
                runtime(query)
