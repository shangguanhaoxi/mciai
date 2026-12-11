import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from diagnostic_core import (
    CODES, FIELDS, binary_metrics, cached_stage, donor_map, evidence_row,
    label_metrics, messages_for, norm, ordinal_diagnostics, prior_rows,
    records_metrics, row_from_raw, strict_label,
)
from data_pipeline import evidence_payload


def example(case, label="PA", patient=None, gland="PG", report="报告", image=None):
    return dict(case_id=str(case),patient_id=patient or str(case),subtype=label,
                gland_code=gland,outpatient_text="临床描述\n第二行",report_text=report,
                slots={"boundary":"清晰","shape":"规则",
                       "cdfi_flow":{"present":True,"distribution":"内","richness_and_pattern":"点状"}},
                image_path=str(image or "unused.png"))


class DiagnosticTests(unittest.TestCase):
    def test_known_classification_and_binary(self):
        y=["ACC","ACC","BCA","MEC","PA","Warthin"]
        p=["MEC","PA","PA","MEC","PA","INVALID"]
        m=label_metrics(y,p)
        self.assertEqual(m["invalid_count"],1)
        self.assertAlmostEqual(m["accuracy"],2/6)
        self.assertEqual(sum(map(sum,m["confusion_matrix"])),6)
        b=binary_metrics(y,p)
        self.assertEqual((b["tp"],b["fn"],b["tn"],b["fp"]),(2,1,2,0))
        self.assertEqual(b["invalid_benign"],1)
        self.assertAlmostEqual(b["sensitivity"],2/3)
        self.assertAlmostEqual(b["specificity"],2/3)

    def test_missing_and_normalized(self):
        ref=evidence_payload(example(1)["slots"])
        raw,normalized,parts,parts_norm=evidence_row(ref,None)
        self.assertEqual(sum(raw.values()),0)
        self.assertEqual(sum(parts.values()),0)
        pred=dict(ref,boundary="清",shape="稍欠规则")
        raw,normalized,parts,parts_norm=evidence_row(ref,pred)
        self.assertEqual(raw["boundary"],0)
        self.assertEqual(normalized["boundary"],1)
        self.assertEqual(normalized["shape"],0)
        self.assertNotEqual(norm("未提及"),norm("未见"))
        self.assertEqual(sum(parts.values()),3)
        self.assertEqual(strict_label("PA or ACC"),"INVALID")

    def test_prior_never_fits_target(self):
        train=[example(1,"PA",report="常见报告"),example(2,"PA",report="常见报告"),
               example(3,"ACC",gland="SMG")]
        test=[example(4,"MEC",gland="SMG",report="测试特有报告")]
        a,b,definition=prior_rows(train,test)
        self.assertEqual(a[0]["predicted_label"],"PA")
        self.assertEqual(b[0]["predicted_label"],"ACC")
        self.assertEqual(definition["report_template"],"常见报告")

    def test_parse_and_missing_denominator(self):
        r=example(1)
        full=json.dumps(dict(ultrasound_report=r["report_text"],tumor_subtype="PA",
                              evidence_summary=evidence_payload(r["slots"])),ensure_ascii=False)
        good=row_from_raw(r,"PA",full)
        bad=row_from_raw(example(2),"", "not JSON")
        m=records_metrics([good,bad])
        self.assertAlmostEqual(m["mean_field_accuracy"],0.5)
        self.assertAlmostEqual(m["schema_valid_rate"],0.5)
        self.assertAlmostEqual(m["classification"]["accuracy"],0.5)
        self.assertAlmostEqual(m["ordinal_diagnostics"]["shape"]["paired_coverage"],0.5)

    def test_donor_no_self_or_patient(self):
        records=[example(1,patient="a"),example(2,patient="a"),
                 example(3,patient="b"),example(4,patient="c")]
        donors=donor_map(records,42)
        self.assertEqual(len({x["case_id"] for x in donors.values()}),4)
        for r in records:
            self.assertNotEqual(r["patient_id"],donors[r["case_id"]]["patient_id"])

    def test_cache_resumes(self):
        records=[example(i) for i in range(1,4)]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"cache.json"
            seen=[]
            def interrupted(r):
                if r["case_id"]=="2":
                    raise RuntimeError("interrupted")
                return {"case_id":r["case_id"]}
            with self.assertRaises(RuntimeError):
                cached_stage(path,records,interrupted)
            def resume(r):
                seen.append(r["case_id"])
                return {"case_id":r["case_id"]}
            out=cached_stage(path,records,resume)
            self.assertEqual(seen,["2","3"])
            self.assertEqual(len(out),3)

    def test_prompt_ablation(self):
        with tempfile.TemporaryDirectory() as d:
            img=Path(d)/"image.png"
            Image.new("RGB",(4,4)).save(img)
            r=example(1,image=img)
            for variant in ["full","no_image","no_clinical","gland_only","no_gland","image_only"]:
                content=messages_for(r,"classify",variant)[1]["content"]
                texts="".join(x["text"] for x in content if x["type"]=="text")
                has_image=any(x["type"]=="image" for x in content)
                self.assertEqual(has_image,variant not in ("no_image","gland_only"))
                self.assertEqual("第二行" in texts,variant not in ("no_clinical","gland_only","image_only"))
                self.assertEqual("腮腺" in texts,variant not in ("no_gland","image_only"))


if __name__=="__main__":
    unittest.main()
