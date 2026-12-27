"""Synthetic isolation/resume tests and optional genuine official tiny-Qwen CPU test."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import run_v2 as v

def evidence():
    e={s:dict.fromkeys(f,"未提供") for s,f in v.FIELDS.items()}
    e["bmode"]["shape"]="轮廓规则"
    e["cdfi"]["flow_presence"]="可见少许血流"
    return e

def fake_result(stage,text,finish="eos"):
    return dict(v.parse_output(stage,text,finish),output_token_ids=[10,20],raw_generation=text)

class Tests(unittest.TestCase):
    def test_prefix_and_parse_status(self):
        t="<evidence>\n"+json.dumps(evidence(),ensure_ascii=False)+"\n</evidence>"
        for fail,status in [("", "missing_evidence"),(t+" {:?}", "invalid_format"),
                            ("<think>abc</think>"+t,"unexpected_thinking"),
                            (t.replace("轮廓规则","考虑 Warthin"),"diagnosis_in_evidence")]:
            self.assertEqual(v.parse_output(1,fail,"eos")["status"],status)
        self.assertEqual(v.parse_output(1,t,"eos")["status"],"success")
        for fail,status in [("PA","missing_thinking"),("辨别</think>","missing_answer"),
                             ("辨别</think>OTHER","invalid_label"),("辨别</think>PA / ACC","invalid_format"),
                             ("辨别</think>PA","success")]:
            self.assertEqual(v.parse_output(2,fail,"eos")["status"],status)
        self.assertEqual(v.parse_output(2,"辨别</think>PA","cap")["status"],"max_tokens")
        self.assertEqual(v.parse_output(2,"辨别</think>PA","loop")["status"],"loop_detected")
        self.assertIsNone(v.parse_output(2,"辨别</think>PA","loop")["prediction"])

    def test_chinese_value_check_ignores_keys_units_and_allowed_codes(self):
        e=evidence()
        e["bmode"]["other"]="大小约 1.2x2.5 cm；声频 8 MHz"
        encode=lambda x:"<evidence>"+json.dumps(x,ensure_ascii=False)+"</evidence>"
        plain=v.parse_output(1,encode(e),"eos")
        self.assertTrue(plain["language_checked"])
        self.assertFalse(plain["language_violation"])
        e["cdfi"]["pattern"]="moderate flow"
        mixed=v.parse_output(1,encode(e),"eos")
        self.assertEqual(mixed["status"],"success")
        self.assertEqual(mixed["language_violation_fields"],["cdfi.pattern"])
        self.assertIn("moderate flow",mixed["visible_answer"])
        self.assertEqual(mixed["evidence"]["cdfi"]["pattern"],"moderate flow")
        chinese=v.parse_output(2,"比较 PA 与 ACC，大小为 20 mm。</think>PA","eos")
        self.assertFalse(chinese["language_violation"])
        mixed=v.parse_output(2,"结论是 PA，however 有局限。</think>PA","eos")
        self.assertEqual(mixed["prediction"],"PA")
        self.assertEqual(mixed["language_violation_fields"],["native_thinking"])
        self.assertIn("however",mixed["reasoning"])
        self.assertFalse(v.parse_output(2,"","eos")["language_checked"])

    def test_messages_are_isolated(self):
        row=dict(case_id="101",gland_code="PG",image_path="SECRET_PATH",volume_path="SECRET_FILE",
                 outpatient_text="SECRET_INITIAL",report_text="SECRET_REPORT",subtype="SECRET_TRUTH")
        msg=v.evidence_messages(v.only_inputs(row),lambda r:("image-A","image-B"))
        s=repr(msg)
        self.assertIn("SECRET_INITIAL",s)
        self.assertLess(s.index("image-A"),s.index("image-B"))
        for term in ("SECRET_PATH","SECRET_REPORT","SECRET_TRUTH","101"):
            self.assertNotIn(term,s)
        m=v.classify_messages(evidence())
        self.assertIsInstance(m[0]["content"],str)
        self.assertNotIn("SECRET",repr(m))
        self.assertIn("轮廓规则",repr(m))
        self.assertIn("WT：沃辛瘤",repr(m));self.assertNotIn("Warthin tumor",repr(m))
        e=evidence();e["bmode"]["other"]="倾向腺样囊性癌"
        with self.assertRaises(ValueError):
            v.classify_messages(e)

    def test_entry_executor_frozen_cache_and_counted_failures(self):
        class Fake:
            def __init__(self):
                self.calls=[]
            def seed(self,s):
                self.seed_value=s
            def __call__(self,rows,stage,cap,limit):
                self.calls.append((stage,len(rows)))
                if stage==1:
                    assert all(set(r)==set(v.CASE_KEYS) for r in rows)
                    return [fake_result(1,"<evidence>"+json.dumps(evidence(),ensure_ascii=False)+"</evidence>"),
                            fake_result(1,"unfinished","cap")]
                assert rows==[evidence()]
                return [fake_result(2,"候选五类逐一对比</think>PA")]
        fake=Fake()
        a=SimpleNamespace(limit=2,batch_size=2,seed=42,evidence_tokens=1024,evidence_prompt=4096,
                          thinking_tokens=4192,thinking_prompt=4096,presence_penalty=1.5)
        records=[dict(case_id=str(i),gland_code="PG",volume_path="nrrd",image_path="png",
                      outpatient_text="初诊私有原文",subtype="PA",report_text="报告不应传入") for i in range(2)]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            e,c=v.run_split(records,"validation","both",path,{},a,fake)
            self.assertEqual(fake.calls,[(1,2),(2,1)])
            self.assertEqual(v.read_json(c/"summary.json")["accuracy_all_cases"],.5)
            es=(e/"predictions.jsonl").read_bytes()
            e2,c2=v.run_split(records,"validation","classify",path,{},a,fake)
            self.assertEqual((e2,c2),(e,c))
            self.assertEqual(len(fake.calls),2)
            a.thinking_tokens=2048
            e3,c3=v.run_split(records,"validation","classify",path,{},a,fake)
            self.assertEqual(e3,e);self.assertNotEqual(c3,c);self.assertEqual(fake.calls[-1],(2,1))
            self.assertEqual((e/"predictions.jsonl").read_bytes(),es)
            for line in (c3/"predictions.jsonl").read_text().splitlines():
                self.assertNotIn("初诊私有原文",line)
            with self.assertRaisesRegex(ValueError,"completed frozen"):
                v.run_split(records,"test","classify",path,{},a,fake)

    def test_cli_smoke(self):
        a=v.cli(["--manifest","m","--splits","s","--model-dir","w","--adapter","a","--out","o",
                 "--batch-size","4","--limit","2"])
        self.assertEqual((a.stage,a.split,a.evidence_tokens,a.thinking_tokens),("both","validation",1024,4192))

    @unittest.skipUnless(os.environ.get("QWEN_V2_PROCESSOR"),"public official processor path not supplied")
    def test_cpu_real_official_multimodal_and_text_generation(self):
        import torch
        from test_v1 import fixture
        from transformers import AutoProcessor,Qwen3_5Config,Qwen3_5ForConditionalGeneration
        torch.set_num_threads(2)
        p=AutoProcessor.from_pretrained(os.environ["QWEN_V2_PROCESSOR"],local_files_only=True)
        cfg=Qwen3_5Config(text_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                    layer_types=["linear_attention","full_attention"],head_dim=16,
                    num_attention_heads=2,num_key_value_heads=1,linear_key_head_dim=8,
                    linear_value_head_dim=8,linear_num_key_heads=2,linear_num_value_heads=2,
                    linear_conv_kernel_dim=4,vocab_size=248320,
                    eos_token_id=p.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                    rope_parameters=dict(rope_type="default",rope_theta=10000,partial_rotary_factor=1,
                                         mrope_section=[2,3,3])),
                    vision_config=dict(depth=1,hidden_size=32,intermediate_size=64,num_heads=2,
                                       out_hidden_size=32,num_position_embeddings=1024))
        m=Qwen3_5ForConditionalGeneration(cfg).eval()
        backend=v.HFBackend(lambda:(p,m),1.5)
        with tempfile.TemporaryDirectory() as d:
            a=v.only_inputs(fixture(Path(d),"100","P1"))
            b=v.only_inputs(fixture(Path(d),"200","P2"))
            from model_data import image_pair
            s=v.template_prefix(p,v.evidence_messages(a,image_pair),1)
            q=v.template_prefix(p,v.classify_messages(evidence()),2)
            self.assertTrue(s.endswith("<think>\n\n</think>\n\n"))
            self.assertTrue(q.endswith("<think>\n"))
            self.assertIn("<|image_pad|>",s)
            self.assertNotIn("<|image_pad|>",q)
            first=backend([a,b],1,3,4096)
            second=backend([evidence(),evidence()],2,3,4096)
            for group in (first,second):
                self.assertEqual(len(group),2)
                self.assertTrue(all(r["output_token_ids"] for r in group))
            self.assertTrue(all(not r["native_thinking_enabled"] for r in first))
            self.assertTrue(all(r["native_thinking_enabled"] for r in second))

if __name__=="__main__":
    unittest.main(verbosity=2)
