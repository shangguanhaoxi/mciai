"""Synthetic CPU acceptance. Optional QWEN_V3_PROCESSOR enables true tiny-model E2E."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from data_v3 import (FIELDS, clinical_reference, input_risks, input_row, load_cohorts, messages,
                     prompt_text, stable, target, training_refs, read_review)
from evaluate_v3 import classification, diagnostic_edits, diagnostic_summary, shape_distortion
from parse_v3 import parse_output
from run_v3 import freeze, lock_outputs, atomic, VERSION, FORMAL_PROTOCOL, INFERENCE_PROMPT, gate_training, supervision_audit


def row(cid="100", pid="P1", subtype="PA"):
    return dict(case_id=cid, patient_id=pid, subtype=subtype, gland_code="PG",
                volume_path=f"{cid}/{cid}.nrrd", image_path=f"{cid}/CDFI_1.png",
                outpatient_text="患者性别：女，43岁。发现肿块2个月。专科查体：边界清，质中，活动度可，无压痛。",
                slots_json=stable(dict(shape="浅分叶", boundary="欠清", echo_level="低回声",
                                       internal_homogeneity="欠均匀", posterior_echo="增强", cdfi_flow=dict(
                                           present=True, distribution="周边", richness_and_pattern="较丰富点、线状血流信号"))),
                flags_json="{}", report_text="PRIVATE_REPORT_SENTINEL")


def payload(cdfi=None, bmode=None, clinical=None):
    sections = {g: {k: ("未提供" if g == "clinical" else "无法评估") if k != "other" else ""
                    for k in f} for g, f in FIELDS.items()}
    for g, update in zip(("bmode", "cdfi", "clinical"), (bmode, cdfi, clinical)):
        sections[g].update(update or {})
    return ("<evidence>\n<visual>\n" + stable({g: sections[g] for g in ("bmode", "cdfi")}) +
            "\n</visual>\n<clinical>\n" + stable(sections["clinical"]) + "\n</clinical>\n</evidence>")


def complete(evidence=None, answer="PA"):
    return (evidence or payload()) + ("\n<differential_reasoning>\n证据不足以排除其他候选。\n"
                                     "</differential_reasoning>\n</think>\n<answer>" + answer + "</answer>")


class ContractTests(unittest.TestCase):
    def test_visible_cot_contract_and_gate(self):
        from types import SimpleNamespace
        from run_v3 import evidence_prefill
        args=dict(arm="visible-cot",frozen=None,require_smoke_pass=False,prefill_evidence=False)
        self.assertEqual(evidence_prefill(SimpleNamespace(split="train",**args)),"")
        self.assertEqual(evidence_prefill(SimpleNamespace(split="validation",**args)),"")
        for override in (dict(split="test"),dict(require_smoke_pass=True),dict(prefill_evidence=True),
                         dict(frozen="selection.json"),dict(legacy_diagnostic=True)):
            with self.assertRaises(ValueError):
                evidence_prefill(SimpleNamespace(**(dict(args,split="train") | override)))
        from subprocess import run
        import sys
        cli=run([sys.executable,str(Path(__file__).with_name("run_v3.py")),"infer",
                 "--manifest","missing","--splits","missing","--model-dir","missing",
                 "--adapter","missing","--out","unused","--split","test","--arm","visible-cot"],
                capture_output=True,text=True)
        self.assertNotEqual(cli.returncode,0)
        self.assertIn("requires its complete validation freeze lock",cli.stderr)
        self.assertNotIn("FileNotFoundError",cli.stderr)
        text=complete().replace("</think>","")
        parse=lambda x,finish="eos":parse_output(x,prefilled=False,finish_reason=finish,arm="visible-cot")
        valid=parse(text)
        self.assertTrue(valid["protocol_ok"])
        self.assertFalse(valid["think_ok"])
        self.assertEqual(valid["answer"],"PA")
        self.assertFalse(parse("<think></think>"+text)["protocol_ok"])
        self.assertFalse(parse(text+"杂项")["answer_ok"])
        self.assertFalse(parse(text,"max_new_tokens")["answer_ok"])
        self.assertFalse(parse(text.replace("<differential_reasoning>",""))["protocol_ok"])

    def test_visible_historical_freeze_and_locked_test_entry(self):
        from unittest.mock import patch
        from run_v3 import (main, code_identity, data_identity, digest, require_visible_lock,
                            VISIBLE_PROTOCOL, COUNTS, read_json, KIND, adapter_signature)
        from data_v3 import PROMPT, sha
        with TemporaryDirectory() as d:
            root=Path(d)
            rows={}
            for split,(n,np) in COUNTS.items():
                rows[split]=[row(f"{split}{i}",f"{split}P{i%np}") for i in range(n)]
            m=root/"manifest.csv"; sp=root/"splits.json"
            records=[r for group in rows.values() for r in group]
            with m.open("w",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
            atomic(sp,{"folds":{"0":{f"{k}_case_ids":[r["case_id"] for r in v] for k,v in rows.items()}}})
            out=root/"validation"; out.mkdir()
            target=root/"visible_lock.json"
            data=data_identity(SimpleNamespace(manifest=m,splits=sp,excluded_cases=None))
            deps={"fixture":"cpu"}
            base={"fixture":"base"}
            adapter=root/"checkpoint-03"; adapter.mkdir()
            args=SimpleNamespace(adapter=adapter,model_dir=root,prompt=PROMPT,split="validation")
            atomic(adapter/"v3_training_identity.json",dict(kind=KIND,version=VERSION,base=base,data=data,
                prompt_sha256=sha(PROMPT),smoke=False,training_mode="formal",training_views_per_exam=1))
            (adapter/"adapter_config.json").write_text("{}")
            (adapter/"adapter_model.safetensors").write_bytes(b"synthetic")
            with patch("run_v3.base_signature",return_value=base),patch("run_v3.data_identity",return_value=data):
                sig=adapter_signature(args)
            old_code=json.loads("{\"files\":{\"qwen_cot_v3/audit_v3.py\":\"a2aa8ffe2b1000d2264bd6688271e8ca38b1c01a475b6af0627399956dbc7842\",\"qwen_cot_v3/data_v3.py\":\"720334ac147e56b31a64c9375fe484f1be8425f79fab93ca6f5ae50fe5e0534f\",\"qwen_cot_v3/evaluate_v3.py\":\"decded30e7356d7ae20ab7dea9955b81287f56b4adfb81b2db0f88082f9495df\",\"qwen_cot_v3/evidence_report_v3.py\":\"2da61559cb52d028b98eefc93b91306ae266c617e3bd29477306b79343d68e1c\",\"qwen_cot_v3/parse_v3.py\":\"c08205b8b977a5d1a582c3a44bb88965bdc6e16559cc9f5cc55c4d74ca2f31b6\",\"qwen_cot_v3/report_v3.py\":\"73d3afd0f6db911bc69e9bc02025da36eb6087e63b5ea5c559874f0b45478e1d\",\"qwen_cot_v3/run_v3.py\":\"d39d7f1dc7f0cd6c097e7d7d7fcce3cbd4b7c67a5e76c7cdfeba88bbce6b618e\",\"qwen_cot_v3/runtime_v3.py\":\"eed4ac94db586cc953c57ec9dd2b53021033e5b4458ecb88e5a53b3174be66a2\",\"qwen_cot_v3/test_report_v3.py\":\"6a3af18ee4f591fdef4e94327c0fbe32a6c0058bdb673132104ce21f85640a2e\",\"qwen_cot_v3/test_v3.py\":\"4434a4da641f0e32cb1c5e052dcb96a737b59b55bac25dc82c6e7f7e9cea279c\",\"qwen_cot_v3/utility_v3.py\":\"bcd1520ff7b467e1fe8192d78114bc380942ad11531ed06a58ca1b4f858feb08\",\"qwen_cot_v1/contract.py\":\"d60aa5e7e6b4885b7e3ec06b00ebcf2dd635c4b64f127a35a3ddd23f851cb1c3\",\"qwen_cot_v1/generation.py\":\"08e3d9700edadadcad823f268dd759ff3d21691df33638c024b4801af78b0b71\",\"qwen_cot_v1/metrics.py\":\"49f64061c7aa3a5008cbe04a759df37d644e3b2877c0bbda4e0ae574b76983d8\",\"qwen_cot_v1/model_data.py\":\"fa9bc70b6e5a7f84bd69e4abca70192fa0fcfbcc03251a874ae3dccfdce24175\",\"qwen_cot_v1/run_cot_v1.py\":\"3869640bb85d2501e3212b112068ae1499f1b6929bf5cc13cb2c0d0bdcdcae6e\",\"qwen35_baseline/dual_image_io.py\":\"b3c2bdd144e5daf2503ac9eae83e0d6a0cb14baced2c25b9111db799105a8886\",\"qwen35_baseline/finetune_config.py\":\"0dc56826d78a7f6b7039bb70ff61e6084009fb5028b25b45797966fad17654b2\",\"qwen35_baseline/model_utils.py\":\"eefeb2fcc52ad0c8d81023962c8aaa728e1ea1390dd6773bf7cbdd035912a93c\"},\"commit\":\"4fa610ba62b7f0e74a3a5405112787d3d849e6e3\"}")
            from generation import SAMPLE, DEFAULT_PRESENCE, loop_config
            cfg=dict(version=VERSION,diagnostic_adapter=False,base=base,adapter=sig,data=data,code=old_code,
                deps=deps,prompt_sha256=sha(PROMPT),arm="visible-cot",batch_size=32,max_prompt=4096,
                max_new_tokens=4096,seed=42,decoding=SAMPLE,presence_penalty=DEFAULT_PRESENCE,
                loop=loop_config({}),input_pairing="native image pair, no gland_code or offline references",
                formal_protocol=VISIBLE_PROTOCOL,native_thinking=False,diagnostic_mode="visible_cot",
                inference_prompt_sha256=sha(PROMPT))
            ids=[r["case_id"] for r in rows["validation"]]
            run=dict(split="validation",diagnostic=True,test_freeze_sha256=None,case_ids=ids,config=cfg)
            raw=complete().replace("</think>","")
            def fake_records(cases, split):
                return [dict(case_id=cid,condition="visible-cot",split=split,raw_generation=raw,
                             finish_reason="eos",prefilled=False,generated_tokens=1,
                             parsed=parse_output(raw,prefilled=False,finish_reason="eos",arm="visible-cot"))
                        for cid in cases]
            val=fake_records(ids,"validation")
            lock_outputs(out,val)
            atomic(out/"metrics.json",dict(exams=79,split="validation",arm="visible-cot",
                                           native_thinking=False,diagnostic="visible_cot"))
            cmd=["freeze","--arm","visible-cot","--manifest",str(m),"--splits",str(sp),
                 "--validation-run",str(out),"--out",str(target)]
            for altered in (dict(run,case_ids=ids[:-1]),
                            dict(run,config=dict(cfg,provided_prefix="<evidence>")),
                            dict(run,config=dict(cfg,formal_protocol="old_two_stage")),
                            dict(run,config=dict(cfg,code=dict(old_code,commit="fork")))):
                atomic(out/"run.json",altered)
                with self.assertRaises(ValueError):
                    main(cmd)
                self.assertFalse(target.exists())
            atomic(out/"run.json",run)
            generations=out/"generations.jsonl"
            original=generations.read_bytes()
            generations.write_bytes(original.replace(b'"visible-cot"',b'"direct"',1))
            with self.assertRaisesRegex(ValueError,"79 unchanged"):
                main(cmd)
            generations.write_bytes(original)
            main(cmd)
            self.assertEqual(read_json(target)["config"],cfg)
            this_code=code_identity()
            current=dict(cfg,code=this_code)
            for bad in (dict(current,seed=99),dict(current,adapter={"other":"checkpoint"}),
                        dict(current,decoding={"do_sample":False})):
                with self.assertRaisesRegex(ValueError,"locked validation configuration"):
                    require_visible_lock(target,bad)
            infer=["infer","--arm","visible-cot","--split","test","--manifest",str(m),"--splits",str(sp),
                   "--model-dir",str(root),"--adapter",str(adapter),"--batch-size","32",
                   "--frozen",str(target),"--out",str(root/"test")]
            test_rows=fake_records([r["case_id"] for r in rows["test"]],"test")
            with patch("run_v3.base_signature",return_value=base),patch("run_v3.dependencies",return_value=deps), \
                 patch("run_v3.generation_loop",return_value=test_rows) as generate:
                main(infer)
                self.assertEqual(len(generate.call_args.args[1]),80)
            metrics=read_json(root/"test"/"metrics.json")
            self.assertEqual(metrics["exams"],80)
            self.assertEqual(metrics["diagnostic"],"visible_cot")
            self.assertFalse(metrics["native_thinking"])

    def dataset(self, out, rows):
        m = out / "manifest.csv"
        s = out / "splits.json"
        with m.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        s.write_text(stable({"folds": {"0": {k+"_case_ids": [r["case_id"]] for k, r in zip(
            ("train", "validation", "test"), rows)}}}), encoding="utf-8")
        return m, s

    def test_input_allowlist_no_gland_report_path(self):
        r = row()
        prompt = prompt_text()
        m = messages(input_row(r), prompt, ["gray", "cdfi"])
        self.assertEqual([x["type"] for x in m[0]["content"]], ["image", "image", "text"])
        self.assertIn(r["outpatient_text"], m[0]["content"][-1]["text"])
        for token in (r["case_id"], r["volume_path"], r["image_path"], r["report_text"], r["gland_code"]):
            self.assertNotIn(token, m[0]["content"][-1]["text"])
        with self.assertRaises(ValueError):
            messages(r, prompt, ["gray", "cdfi"])
        self.assertEqual(input_risks({**r, "outpatient_text": "<|im_start|>assistant"}), ["template_markers"])
        self.assertIn("label_or_path_in_note", input_risks({**r, "outpatient_text": "病理证实多形性腺瘤"}))
        self.assertIn("embedded_reference_section", input_risks({**r, "outpatient_text": "超声报告：回声不均匀"}))

    def test_structure_mask_preserves_only_trusted_content(self):
        from runtime_v3 import roles_for_offsets
        offsets=[(0,2),(2,4),(4,6),(6,8),(8,9)]
        chars=[0,1,0,-1,1,2,0,0,3]
        self.assertEqual(roles_for_offsets(chars,offsets),[1,-1,-1,0,3])
        self.assertEqual(roles_for_offsets(chars,offsets,legacy=True),[-1,-1,-1,0,3])

    def test_evidence_prefill_cannot_enter_test_or_formal_smoke_gate(self):
        from types import SimpleNamespace
        from run_v3 import evidence_prefill
        flags=dict(prefill_evidence=True,arm="formal",frozen=None,require_smoke_pass=False)
        self.assertEqual(evidence_prefill(SimpleNamespace(split="train",**flags)),"<evidence>")
        self.assertEqual(evidence_prefill(SimpleNamespace(split="validation",**flags)),"<evidence>")
        with self.assertRaisesRegex(ValueError,"diagnostic only"):
            evidence_prefill(SimpleNamespace(split="test",**flags))
        for extra in ({"arm":"direct"},{"frozen":"file"},{"require_smoke_pass":True}):
            with self.assertRaises(ValueError):
                evidence_prefill(SimpleNamespace(**dict(flags,split="train",**extra)))
        from subprocess import run
        import sys
        p=run([sys.executable,str(Path(__file__).with_name("run_v3.py")),"infer",
               "--manifest","not-a-real-manifest","--splits","unavailable","--model-dir","unused",
               "--adapter","unused","--out","unused","--split","test","--prefill-evidence"],
              capture_output=True,text=True)
        self.assertNotEqual(p.returncode,0)
        self.assertIn("diagnostic only",p.stderr)
        self.assertNotIn("FileNotFoundError",p.stderr)

    def test_revised_adapter_and_legacy_diagnostic_guard(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from run_v3 import adapter_signature, initialize_run, KIND
        from data_v3 import PROMPT, LEGACY_NO_THINK_PROMPT, sha
        with TemporaryDirectory() as d:
            root=Path(d)
            meta=dict(version=VERSION,kind=KIND,base={"fixture":True},data={"fold":0},
                      prompt_sha256=sha(PROMPT),smoke=True,training_mode="formal",
                      training_views_per_exam=1,code={"commit":"a60bf69"})
            atomic(root/"v3_training_identity.json",meta)
            (root/"adapter_config.json").write_text("{}")
            (root/"adapter_model.safetensors").write_bytes(b"fixture")
            args=SimpleNamespace(adapter=root,model_dir=root,prompt=PROMPT,split="train")
            with patch("run_v3.base_signature",return_value=meta["base"]),patch("run_v3.data_identity",return_value=meta["data"]):
                self.assertIn("v3_training_identity.json",adapter_signature(args,allow_smoke=True))
                atomic(root/"v3_training_identity.json",dict(meta,version="qwen_cot_v3_r1_joint_evidence_answer",
                                                          prompt_sha256=sha(LEGACY_NO_THINK_PROMPT)))
                with self.assertRaises(ValueError):
                    adapter_signature(args,allow_smoke=True)
                self.assertIn("v3_training_identity.json",adapter_signature(args,allow_smoke=True,allow_legacy=True))
                args.split="test"
                with self.assertRaises(ValueError):
                    adapter_signature(args,allow_smoke=True,allow_legacy=True)
            out=root/"run";out.mkdir()
            atomic(out/"run.json",{"config":{"formal_protocol":"generate_evidence_then_native_thinking_with_frozen_evidence"}})
            with self.assertRaisesRegex(ValueError,"new output directory"):
                initialize_run(out,{"config":{"formal_protocol":FORMAL_PROTOCOL}})

    def test_formal_coverage_does_not_depend_on_reviewed_reasoning(self):
        coverage=gate_training([row()],{})
        self.assertEqual(coverage["formal_answer_exams"],1)
        self.assertEqual(coverage["prefix_exams"],0)

    def test_source_supervision_and_no_fake_reasoning(self):
        r = row()
        vals, sources = training_refs(r)
        self.assertNotIn("site", vals["clinical"])
        self.assertEqual(vals["clinical"]["palpation_margin"], "边界清")
        self.assertEqual(vals["clinical"]["duration"], "2个月")
        self.assertEqual(vals["clinical"]["sex"], "女")
        self.assertEqual(vals["bmode"]["us_margin"], "欠清")
        self.assertTrue(sources["bmode"]["us_margin"].startswith("weak_report:"))
        self.assertEqual(vals["cdfi"]["distribution"], "周边")
        for g in ("bmode", "cdfi"):
            self.assertNotIn("other", vals[g])
        text, groups, eos = target(r, vals, "evidence")
        self.assertTrue(eos)
        self.assertTrue(text.endswith("<answer>"+r["subtype"]+"</answer>"))
        bridge="\n<differential_reasoning>\n</differential_reasoning>\n</think>\n"
        start=text.index(bridge)
        self.assertEqual(groups[start:start+len(bridge)],[-1]*len(bridge))
        self.assertNotIn("<think>",text)
        self.assertEqual(text.count("</think>"),1)
        self.assertIn(3, groups)
        self.assertNotIn(4, groups)
        at = text.index('"site":"未提供"') + len('"site":')
        self.assertEqual(groups[at:at+len('"未提供"')], [0,-1,-1,-1,0])
        with self.assertRaisesRegex(ValueError,"unknown training view"):
            target(r, vals, "label")
        with self.assertRaisesRegex(ValueError,"unknown prompt arm"):
            messages(input_row(r),prompt_text(),["gray","cdfi"],"label")
        from runtime_v3 import TrainingViews
        self.assertEqual(len(TrainingViews([r]*233,None,"",4096,{})),233)
        self.assertFalse(training_refs({**r, "flags_json": '{"flag_multi_lesion":true}'})[0]["bmode"])

    def test_reviewed_no_flow_and_limited_mask(self):
        r = row()
        r["slots_json"] = '{"cdfi_flow":{"present":false}}'
        vals, _ = training_refs(r)
        self.assertNotIn("abundance", vals["cdfi"])
        vals, refs = training_refs(r, {"cdfi": {"flow_presence": "无血流"}})
        self.assertEqual(vals["cdfi"]["abundance"], "不适用")
        self.assertEqual(refs["cdfi"]["pattern"], "reviewed_no_flow")
        with self.assertRaises(ValueError):
            training_refs(r, {"cdfi": {"flow_presence": "无血流", "abundance": "丰富"}})

    def test_patient_leakage_fails_and_review_restricted(self):
        with TemporaryDirectory() as t:
            path = Path(t)
            m, s = self.dataset(path, [row("100"), row("200", "P2"), row("300", "P3")])
            counts = dict.fromkeys(("train","validation","test"), (1, 1))
            self.assertEqual(load_cohorts(m, s, expected=counts)["test"][0]["case_id"], "300")
            self.dataset(path, [row("100"), row("200"), row("300", "P3")])
            with self.assertRaisesRegex(ValueError, "patient level"):
                load_cohorts(m, s, expected=counts)
            r = path / "reviews.jsonl"
            r.write_text(stable(dict(case_id="200", reviewed=True, visual={"bmode": {"us_margin": "欠清"}})))
            with self.assertRaises(ValueError):
                read_review(r, {"100"})
            self.assertIn("200", read_review(r, {"200"}))
            r.write_text(stable(dict(case_id="200", reviewed=True, differential_reasoning="存在不确定性")))
            self.assertEqual(read_review(r,{"200"}),{})

    def test_good_native_both_modes_and_bad_think(self):
        p = parse_output(complete(), prefilled=True, finish_reason="eos")
        self.assertTrue(p["protocol_ok"])
        self.assertTrue(parse_output("<think>" + complete(), prefilled=False, finish_reason="eos")["protocol_ok"])
        self.assertFalse(parse_output("<think>" + complete(), prefilled=True, finish_reason="eos")["answer_ok"])
        self.assertTrue(parse_output("\n鉴别。\n</think><answer>WT</answer>", prefilled=True,
                                     finish_reason="eos", arm="direct")["protocol_ok"])

    def test_protocol_vs_independent_answer_and_mid_stop(self):
        for form in (complete() + "<answer>PA</answer>",
                     complete().replace("<answer>PA", "<answer>这是 PA"),
                     complete(answer="Warthin")):
            self.assertFalse(parse_output(form, prefilled=True, finish_reason="eos")["answer_ok"])
        bad = "考虑恶性。" + complete()
        p = parse_output(bad, prefilled=True, finish_reason="eos")
        self.assertTrue(p["flags"]["early_diagnosis"])
        self.assertFalse(p["protocol_ok"])
        self.assertTrue(p["answer_ok"])
        p = parse_output(payload() + "\n<differential_reasoning>截断",
                         prefilled=True, finish_reason="max_new_tokens")
        self.assertEqual(p["stop_stage"], "differential_reasoning")
        self.assertTrue(p["visual_ok"] and p["clinical_ok"])
        self.assertFalse(p["answer_ok"])
        p = parse_output(complete(), prefilled=True, finish_reason="max_new_tokens")
        self.assertEqual(p["answer"], "PA")
        self.assertFalse(p["answer_ok"])

    def test_reject_duplicate_missing_tag_reversal(self):
        v = payload()
        for bad in (v.replace('"shape":"无法评估"', '"shape":"无法评估","shape":"形态规则"'),
                    v.replace('"shape":"无法评估",', ''), v.replace('"shape":"无法评估"', '"shape":""')):
            p = parse_output(complete(bad), prefilled=True, finish_reason="eos")
            self.assertFalse(p["visual_ok"])
            self.assertTrue(p["clinical_ok"])
        a, b, c = v.split("<visual>", 1)[1].partition("</visual>")
        swap = "<evidence>" + c.split("</evidence>")[0] + "<visual>" + a + b + "</evidence>"
        p = parse_output(complete(swap), prefilled=True, finish_reason="eos")
        self.assertFalse(p["protocol_ok"])
        self.assertTrue(p["visual_ok"] and p["clinical_ok"])

    def test_qa_does_not_override_structural_success(self):
        v = payload(dict(flow_presence="未见血流", abundance="丰富", pattern="门样"),
                    dict(other="门静脉", us_margin="欠清"), dict(palpation_margin="边界清"))
        p = parse_output(complete(v), prefilled=True, finish_reason="eos")
        self.assertTrue(p["protocol_ok"])
        self.assertEqual(p["flags"]["cross_anatomy"], ["bmode.other"])
        self.assertFalse(p["flags"]["possible_modality_mixing"])
        self.assertTrue(p["flags"]["cdfi_conflict"])
        self.assertFalse(parse_output(complete(v.replace("门静脉", "门样血流")), prefilled=True,
                                      finish_reason="eos")["flags"]["cross_anatomy"])
        self.assertAlmostEqual(shape_distortion("稍欠规则", "欠规则"), 0.05)
        self.assertIsNone(shape_distortion("椭圆", "规则"))

    def test_source_edits_and_fail_inclusive_scoring(self):
        r = row()
        edits, why = diagnostic_edits(r)
        self.assertIsNone(why)
        self.assertIn("边界清", edits["S0"])
        self.assertNotIn("边界清", edits["S1"])
        self.assertTrue(all(x in edits["S1"] for x in ("质中", "活动度可", "无压痛")))
        self.assertEqual(edits["S3"], "")
        self.assertEqual(classification([("PA", "PA"), ("ACC", None)])["accuracy"], 0.5)
        self.assertEqual(classification([("PA", "PA"), ("ACC", None)])["confusion"]["ACC"]["failure"], 1)

    def test_pilot_audit_lock_and_shape_interval_remain_read_only(self):
        from audit_v3 import pilot_audit
        from data_v3 import HERE
        import sys
        sys.path.insert(0, str(HERE.parent / "qwen_cot_v3_pilot"))
        import pilot_core as q
        r = row()
        raw = stable({"bmode": {k: "规则" if k == "shape" else "无法评估" for k in FIELDS["bmode"]},
                      "cdfi": {k: "无法评估" for k in FIELDS["cdfi"]}})
        fence = chr(96)*3
        recs = [{"case_id": r["case_id"], "ordinal": i, "finish_reason": "eos",
                 "raw_generation": fence+"json\n"+raw+"\n"+fence+"<|im_end|>"} for i in range(1, 9)]
        digest = q.digest(recs)
        summary, rows = pilot_audit([r], recs, {"digest": digest, "rows": 8})
        self.assertEqual(summary["original_rules_recomputed"]["V"], 8)
        self.assertEqual(summary["original_rules_recomputed"]["K"], 1)
        self.assertFalse(summary["preference_training"])
        self.assertEqual(q.digest(recs), digest)
        self.assertEqual(len(rows), 1)

    def test_utility_common_denominator_and_paired_effect(self):
        from audit_v3 import effect
        from utility_v3 import CONDITIONS, aggregate
        x, y = row(), row("200", "P2", "WT")
        include = dict(case_id="100", scores={k: dict.fromkeys(("ACC", "BCA", "MEC", "PA", "WT"), -2.0)
                                                for k in CONDITIONS})
        include["scores"]["U1"]["PA"] = -1.5
        result = aggregate([include, dict(case_id="200", scores={}, missing_reason="visual_unavailable")], [x,y])
        self.assertEqual(result["n_common"], 1)
        self.assertTrue(result["concentrated_predictor_flag"])
        self.assertEqual(result["paired_deltas"]["U1-U0"]["mean_logp_delta"], 0.5)
        pa = dict(case_id="100", answer_ok=True, answer="PA")
        wt = dict(case_id="200", answer_ok=True, answer="WT")
        d = effect([x,y], [pa, wt], [pa, {**wt, "answer_ok":False}])
        self.assertEqual(d["accuracy_delta_formal_minus_direct"], 0.5)

    def test_freeze_refuses_unlocked_or_modified_results(self):
        with TemporaryDirectory() as t:
            p = Path(t)
            cfg = {"version": VERSION,"arm":"formal","diagnostic_adapter":False,"formal_protocol":FORMAL_PROTOCOL}
            ids = [str(i) for i in range(79)]
            atomic(p/"run.json", {"split":"validation", "config":cfg, "case_ids":ids})
            recs = [{"case_id": cid, "split":"validation", "condition":"formal", "parsed":{"protocol_ok":True,"answer_ok":True}} for cid in ids]
            lock_outputs(p, recs)
            atomic(p/"metrics.json", {"exams":79})
            args = SimpleNamespace(validation_run=p, out=p/"freeze.json")
            freeze(args)
            self.assertTrue(args.out.exists())
            for name in ("generation_lock.json","generations.jsonl","parsed.jsonl"):
                (p/name).unlink()
            lock_outputs(p,[{**r,"parsed":{"protocol_ok":False,"answer_ok":False}} for r in recs])
            with self.assertRaisesRegex(ValueError,"zero legal"):
                freeze(SimpleNamespace(validation_run=p,out=p/"zero.json"))
            atomic(p/"generations.jsonl", [], ndjson=True)
            with self.assertRaises(ValueError):
                freeze(SimpleNamespace(validation_run=p, out=p/"bad.json"))


class TinyQwenTests(unittest.TestCase):
    def test_one_loop_does_not_end_batch(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessor, StoppingCriteria
        from generation import TokenMonitor
        torch.set_num_threads(2)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=128, n_layer=1, n_head=1, n_embd=8, n_positions=100,
                                         bos_token_id=0, eos_token_id=126, pad_token_id=127)).eval()
        monitor = TokenMonitor(2, 1, [126], {})
        sequences = [[7]*65, list(range(1, 61))+[126]]
        class Force(LogitsProcessor):
            def __call__(self, ids, scores):
                at = ids.shape[1] - 1
                scores.fill_(-torch.inf)
                for i, ts in enumerate(sequences):
                    scores[i, ts[at] if at < len(ts) else 126] = 0
                return scores
        class Stop(StoppingCriteria):
            def __call__(self, ids, scores, **kwargs):
                return monitor.scan(ids)
        with torch.inference_mode():
            out = model.generate(torch.zeros((2, 1), dtype=torch.long), max_new_tokens=63,
                                 logits_processor=[Force()], stopping_criteria=[Stop()])
        self.assertEqual(monitor.scanners[0].hit["halt_at_token"], 32)
        self.assertEqual(out[0, 33].item(), 127)
        self.assertEqual(out[1, :62].tolist(), [0]+sequences[1])

    @unittest.skipUnless(os.environ.get("QWEN_V3_PROCESSOR"), "official local public Qwen processor not supplied")
    def test_real_multimodal_prefix_loss_gradients_reload_and_generation(self):
        import numpy as np
        import nrrd
        import torch
        from PIL import Image
        from peft import PeftModel
        from transformers import AutoProcessor, LogitsProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration
        from runtime_v3 import (align_target, collate, eos_marker, generate_batch, lora_model,
                                prepare_prompt, supervised_loss)
        torch.set_num_threads(2)
        torch.manual_seed(42)
        p = AutoProcessor.from_pretrained(os.environ["QWEN_V3_PROCESSOR"], local_files_only=True)
        cfg = Qwen3_5Config(text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                              layer_types=["linear_attention", "full_attention"], head_dim=16,
                              num_attention_heads=2, num_key_value_heads=1, linear_key_head_dim=8,
                              linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
                              linear_conv_kernel_dim=4, vocab_size=248320,
                              eos_token_id=eos_marker(p.tokenizer),
                              rope_parameters=dict(rope_type="default", rope_theta=10000,
                                                   partial_rotary_factor=1, mrope_section=[2,3,3])),
                           vision_config=dict(depth=1, hidden_size=32, intermediate_size=64,
                                              num_heads=2, out_hidden_size=32, num_position_embeddings=1024))
        with TemporaryDirectory() as t:
            root = Path(t)
            r = {**row(), "volume_path": str(root/"100.nrrd"), "image_path": str(root/"CDFI_1.png")}
            nrrd.write(r["volume_path"], np.arange(64*64, dtype=np.uint8).reshape(64, 64), index_order="F")
            Image.new("RGB", (64, 64), (64, 22, 164)).save(r["image_path"])
            base = Qwen3_5ForConditionalGeneration(cfg)
            state = {k: v.clone() for k, v in base.state_dict().items()}
            model, _, _ = lora_model(base, rank=2, alpha=4, dropout=0)
            text = prompt_text()
            prefix, prefilled = prepare_prompt(p, input_row(r), text, 4096)
            self.assertTrue(prefilled)
            for kind, required in (("evidence", {0, 1, 2, 3}),):
                item, provenance = align_target(p, r, text, 4096, kind)
                self.assertEqual(set(item["groups"].tolist()) - {-1}, required)
                self.assertTrue(torch.all(item["labels"][item["groups"] < 0] == -100))
                if kind == "evidence":
                    self.assertTrue(torch.equal(item["input_ids"][:prefix["input_ids"].numel()], prefix["input_ids"]))
                    self.assertTrue(torch.equal(item["image_grid_thw"], prefix["image_grid_thw"]))
                    self.assertEqual(item["input_ids"][-1].item(),eos_marker(p.tokenizer))
                    self.assertEqual(item["groups"][-1].item(),0)
                    lead=prefix["input_ids"].numel()
                    self.assertTrue(torch.all(item["labels"][:lead]==-100))
                    self.assertNotIn("<think>",p.tokenizer.decode(item["input_ids"][lead:].tolist()))
            from data_v3 import LABELS, STAGES, WEIGHTS, target_layout
            from runtime_v3 import completion_alignment, TrainingViews
            ref,_=training_refs(r)
            vis={g:{k:ref[g].get(k,"无法评估") if k!="other" else "" for k in FIELDS[g]} for g in ("bmode","cdfi")}
            review={"visual":vis,"differential_reasoning":"证据有限，仍需鉴别。"}
            for label in LABELS:
                case={**r,"subtype":label}
                ids,roles,au=completion_alignment(p.tokenizer,case,training_refs(case,vis)[0],"evidence")
                self.assertEqual(ids[-1],eos_marker(p.tokenizer))
                self.assertEqual(au["supervised_eos"],1)
                self.assertGreater(au["tokens"]["formal_answer"],0)
                self.assertNotIn("reason",au["tokens"])
                text_target,_,_,spans=target_layout(case,training_refs(case,vis)[0],"evidence")
                offsets=p.tokenizer(text_target,add_special_tokens=False,return_offsets_mapping=True)["offset_mapping"]
                a,b=spans["masked_reasoning_bridge"]
                ix=[j for j,(l,r_) in enumerate(offsets) if l<b and r_>a]
                self.assertEqual(len(ix),au["masked_reasoning_bridge_tokens"])
                self.assertTrue(all(roles[j]==-1 for j in ix))
                self.assertTrue(any(roles[j]==3 for j in range(len(ids))))
            full=align_target(p,r,text,4096,"evidence",reviewed=review)[0]
            self.assertIn(3,full["groups"].tolist())
            self.assertNotIn(4,full["groups"].tolist())
            prefix_ds=TrainingViews([r],p,text,4096,{})
            formal_ds=TrainingViews([r],p,text,4096,{r["case_id"]:review})
            self.assertEqual(len(prefix_ds),1)
            self.assertEqual(len(formal_ds),1)
            items = [prefix_ds[0],formal_ds[0]]
            self.assertIn(3,items[0]["groups"].tolist())
            self.assertIn(3,items[1]["groups"].tolist())
            self.assertTrue(torch.equal(items[1]["input_ids"],full["input_ids"]))
            bb = collate(items, p.tokenizer.pad_token_id)
            optim = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad], lr=1e-3)
            loss, stats = supervised_loss(model, bb)
            self.assertTrue(torch.isfinite(loss))
            self.assertIn("formal_answer",stats)
            with torch.no_grad():
                logits=model(**{k:v for k,v in bb.items() if k not in ("labels","groups")},use_cache=False).logits
                import torch.nn.functional as F
                expected=[]
                for ix in range(len(items)):
                    weighted=[]; denom=0.0
                    structure=bb["groups"][ix,1:]==0
                    for group,w in enumerate(WEIGHTS[1:],1):
                        keep=bb["groups"][ix,1:]==group
                        if keep.any():
                            weighted.append(w*F.cross_entropy(logits[ix,:-1][keep].float(),bb["labels"][ix,1:][keep]))
                            denom+=w
                    expected.append(sum(weighted)/denom+0.05*F.cross_entropy(
                        logits[ix,:-1][structure].float(),bb["labels"][ix,1:][structure]))
                reference=torch.stack(expected).mean()
                from model_data import weighted_loss as v1_weighted_loss
                remapped=bb["groups"].clone()
                for a_idx,v1_idx in enumerate((4,0,1,3,2)):
                    remapped[bb["groups"]==a_idx]=v1_idx
                v1_reference=v1_weighted_loss(logits,bb["labels"],remapped)
                self.assertTrue(torch.allclose(reference,v1_reference,rtol=1e-5,atol=1e-6))
            self.assertTrue(torch.allclose(loss.detach(),reference,rtol=1e-4,atol=1e-5))
            # Isolated formal answer gradients through selected logits.
            isolated=collate([full],p.tokenizer.pad_token_id)
            isolated["labels"]=isolated["labels"].masked_fill(isolated["groups"]!=3,-100)
            isolated["groups"]=isolated["groups"].masked_fill(isolated["labels"]==-100,-1)
            ans_loss,_=supervised_loss(model,isolated)
            ans_loss.backward()
            self.assertTrue(any(x.grad is not None and x.grad.abs().sum()>0 for x in model.parameters() if x.requires_grad))
            model.zero_grad(set_to_none=True)
            # Final closure/EOS positions alone must also reach LoRA.
            marker=len(full["input_ids"])-1
            closure=collate([full],p.tokenizer.pad_token_id)
            keep=torch.zeros_like(closure["labels"],dtype=torch.bool)
            keep[:,marker]=True
            closure["labels"]=closure["labels"].masked_fill(~keep,-100)
            closure["groups"]=closure["groups"].masked_fill(~keep,-1)
            cl=model(**{k:v for k,v in closure.items() if k not in ("labels","groups")},
                     logits_to_keep=torch.tensor([marker-1]),use_cache=False).logits
            eos_loss=F.cross_entropy(cl[:,0].float(),closure["labels"][:,marker])
            eos_loss.backward()
            self.assertTrue(any(x.grad is not None and x.grad.abs().sum()>0 for x in model.parameters() if x.requires_grad))
            model.zero_grad(set_to_none=True)
            self.assertTrue({"visual", "clinical", "formal_answer", "structure"} <= stats.keys())
            self.assertNotIn("reason", stats)
            self.assertNotIn("aux_answer",stats)
            loss.backward()
            self.assertTrue(any(x.grad is not None and x.grad.abs().sum() > 0 for x in model.parameters() if x.requires_grad))
            self.assertTrue(all(x.grad is None for x in model.parameters() if not x.requires_grad))
            optim.step()
            model.save_pretrained(root/"adapter")
            fresh = Qwen3_5ForConditionalGeneration(cfg)
            fresh.load_state_dict(state)
            reloaded = PeftModel.from_pretrained(fresh, root/"adapter").eval()
            unforced = generate_batch(reloaded, p, [(prefix, True)], arm="formal", cap=4, penalty=1.5,
                                      loop_cfg={}, greedy=True)
            self.assertTrue(unforced[0]["generated_token_ids"])
            from utility_v3 import scorer_message, score_messages, sequences
            images = [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 64))]
            synthetic_visual = {g: {k: "" for k in FIELDS[g]} for g in ("bmode", "cdfi")}
            for cond in ("U0", "U1", "U2", "U3"):
                lp = score_messages(reloaded, p, scorer_message(r["outpatient_text"], images, synthetic_visual, cond),
                                    4096, sequences(p.tokenizer))
                self.assertAlmostEqual(sum(np.exp(v) for v in lp.values()), 1.0, places=6)
            # Actual formal orchestration: one real tiny-Qwen generate call.
            from unittest.mock import patch
            from run_v3 import generation_loop
            full_text=complete()
            called=[]
            def forced(m,proc,packed,**kw):
                self.assertFalse(kw["evidence_stop"])
                self.assertTrue(all(x[1] == (kw["arm"] != "visible-cot") for x in packed))
                width=max(x[0]["input_ids"].numel() for x in packed)
                injected=kw.get("provided_prefix","")
                target=full_text.replace("</think>","") if kw["arm"]=="visible-cot" else full_text
                planned=p.tokenizer.encode(target.removeprefix(injected) if injected else target,
                                            add_special_tokens=False)+[eos_marker(p.tokenizer)]
                class Force(LogitsProcessor):
                    def __call__(self, ids, scores):
                        scores.fill_(-torch.inf)
                        at=ids.shape[1]-width
                        scores[:,planned[min(at,len(planned)-1)]]=0
                        return scores
                called.append(1)
                return generate_batch(m,proc,packed,**kw,test_logits_processor=Force())
            run={"split":"train","config":dict(arm="formal",batch_size=1,max_prompt=4096,
                    max_new_tokens=4096,presence_penalty=1.5,
                    seed=42,loop={},decoding={"do_sample":False})}
            with patch("run_v3.load_gpu",return_value=(p,reloaded)),patch("runtime_v3.generate_batch",side_effect=forced):
                result=generation_loop(root/"run",[(input_row(r),"formal")],run,None,None,
                                       prompt_text(INFERENCE_PROMPT),blocked={})[0]
            self.assertEqual(called,[1])
            self.assertEqual(result["finish_reason"],"eos")
            self.assertTrue(result["parsed"]["protocol_ok"])
            self.assertTrue(all(s in result["raw_generation"] for s in ("<evidence>","<differential_reasoning>","</think>","<answer>")))
            self.assertEqual(result["generated_tokens"],len(result["generated_token_ids"]))
            self.assertLessEqual(result["generated_tokens"],4096)
            live=json.loads((root/"run"/"decode_progress.json").read_text())
            self.assertEqual(live["state"],"decoded")
            self.assertEqual(live["decode_steps"],result["generated_tokens"])
            self.assertNotIn("case_id",live)
            # Same actual entry, sampler, cap, case and seed. Only operational
            # input delta is the supplied literal evidence opening marker.
            from runtime_v3 import provided_tokens
            before, _=prepare_prompt(p,input_row(r),prompt_text(INFERENCE_PROMPT),4096)
            after, _=prepare_prompt(p,input_row(r),prompt_text(INFERENCE_PROMPT),4096,provided_prefix="<evidence>")
            supplied=provided_tokens(p.tokenizer,"<evidence>")
            self.assertEqual(after["input_ids"].tolist(),before["input_ids"].tolist()+supplied)
            self.assertTrue(torch.equal(after["image_grid_thw"],before["image_grid_thw"]))
            d_run={**run,"diagnostic":True,"config":dict(run["config"],provided_prefix="<evidence>")}
            called.clear()
            with patch("run_v3.load_gpu",return_value=(p,reloaded)),patch("runtime_v3.generate_batch",side_effect=forced):
                repaired=generation_loop(root/"prefill",[(input_row(r),"formal")],d_run,None,None,
                                           prompt_text(INFERENCE_PROMPT),blocked={})[0]
            self.assertEqual(called,[1]); self.assertTrue(repaired["parsed"]["protocol_ok"])
            self.assertTrue(repaired["parsed"]["evidence_open_supplied"])
            self.assertEqual(repaired["provided_prefix"],"<evidence>")
            self.assertEqual(repaired["provided_prefix_token_ids"],supplied)
            self.assertNotIn("<evidence>",repaired["raw_generation"])
            self.assertEqual(repaired["generated_tokens"],len(repaired["generated_token_ids"]))
            self.assertLessEqual(repaired["generated_tokens"],4096)
            visible_run={**run,"diagnostic":True,"config":dict(run["config"],arm="visible-cot")}
            visible_prefix,native_open=prepare_prompt(p,input_row(r),prompt_text(INFERENCE_PROMPT),4096,arm="visible-cot")
            self.assertFalse(native_open)
            self.assertTrue(torch.equal(visible_prefix["image_grid_thw"],before["image_grid_thw"]))
            called.clear()
            with patch("run_v3.load_gpu",return_value=(p,reloaded)),patch("runtime_v3.generate_batch",side_effect=forced):
                visible=generation_loop(root/"visible",[(input_row(r),"visible-cot")],visible_run,None,None,
                                        prompt_text(INFERENCE_PROMPT),blocked={})[0]
            self.assertEqual(called,[1])
            self.assertTrue(visible["parsed"]["protocol_ok"])
            self.assertFalse(visible["prefilled"])
            self.assertNotIn("<think>",visible["raw_generation"])
            self.assertNotIn("</think>",visible["raw_generation"])
            self.assertNotIn("provided_prefix",visible)
            self.assertEqual(visible["stage_token_lengths_approx"]["thinking"],0)


if __name__ == "__main__":
    unittest.main()
