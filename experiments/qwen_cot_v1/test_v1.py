"""CPU-only synthetic acceptance. Set QWEN_V1_PROCESSOR for official template/tiny Qwen."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import nrrd
import torch
from PIL import Image

from contract import FIELDS, query, read_data, references, target, inference_inputs
from generation import Scanner, TokenMonitor, run_batch, presence_scores, parse, offline_replay
from metrics import score
from model_data import align_target, collate, image_pair, weighted_loss

def fixture(root, cid, pid, label="PA", text="女，43岁。专科查体：边界清，质中，活动度可，无压痛。"):
    dest=root/cid
    dest.mkdir(exist_ok=True)
    a=np.arange(128*128,dtype=np.uint8).reshape(128,128)
    gray=dest/f"{cid}.nrrd"
    nrrd.write(str(gray),a,index_order="F")
    color=dest/"CDFI_1.png"
    Image.new("RGB",(128,128),(64,22,164)).save(color)
    return dict(case_id=cid, patient_id=pid, gland_code="PG", subtype=label, outpatient_text=text,
                image_path=str(color), volume_path=str(gray), report_text="DO-NOT-PROMPT-302",
                slots_json=json.dumps(dict(shape="浅分叶",boundary="欠清",echo_level="低回声",
                    internal_homogeneity="欠均匀",posterior_echo="增强",cdfi_flow=dict(
                    present=True,distribution="周边",richness_and_pattern="较丰富点、线状血流信号")),ensure_ascii=False),
                flags_json="{}")

def evidence_block():
    e={g:{k:"未知" for k in keys} for g,keys in FIELDS.items()}
    e["bmode"].update(us_margin="欠清",homogeneity="欠均匀",lobulation="见分叶")
    e["cdfi"].update(abundance="较丰富",distribution="周边")
    e["clinical"].update(palpation_margin="清")
    return "<evidence>"+json.dumps(e,ensure_ascii=False)+"</evidence>"

def generation_row(case, *, label="PA", loop=False, ended=True, close=True):
    s = "想法</think>"+evidence_block() if close else "native unfinished"
    if not loop and close:
        s += "<assessment>"+json.dumps(dict(basis="证据",limitations="局限",tumor_subtype=label))+"</assessment>"
    row=parse(s,prefilled=True,finished=ended,loop={"period":8} if loop else None)
    return dict(row,case_id=case,generated_tokens=20,stage_token_lengths_approx=dict(thinking=1,evidence=4,assessment=5),
                finish_reason="loop" if loop else "eos" if ended else "max_new_tokens")

class V1ContractTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.root=Path(self.t.name)
        self.rows=[fixture(self.root,c,p,t) for c,p,t in [("100-1","P1","Warthin"),("200","P2","PA"),("300","P3","ACC")]]
    def dataset(self, rows):
        m=self.root/"manifest.csv"; s=self.root/"splits.json"
        with m.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        spec={f"{k}_case_ids":[r["case_id"]] for k,r in zip(("train","validation","test"),rows)}
        s.write_text(json.dumps(dict(folds={"0":spec})))
        return read_data(m,s,expected=dict.fromkeys(("train","validation","test"),(1,1)))
    def test_manifest_and_prompt_boundary(self):
        c=self.dataset(self.rows)
        r=c["train"][0]
        self.assertEqual(r["case_id"],"100-1");self.assertEqual(r["subtype"],"WT")
        scoped=inference_inputs(r)
        self.assertFalse({"subtype","slots_json","flags_json","report_text","patient_id"} & scoped.keys())
        m=query(scoped,image_pair)
        text="".join(x.get("text","") for x in m[0]["content"])
        self.assertIn("Warthin",text)
        self.assertNotIn(r["case_id"],text);self.assertNotIn(r["report_text"],text)
        self.assertNotIn(r["image_path"],text);self.assertNotIn(str(self.root),text)
        self.assertEqual(len([x for x in m[0]["content"] if x["type"]=="image"]),2)
        self.assertEqual(m[0]["content"][3]["image"].getpixel((0,0)),(64,22,164))
    def test_patient_overlap_and_leakage_are_rejected(self):
        rows=[dict(r) for r in self.rows]
        rows[1]["patient_id"]=rows[0]["patient_id"]
        with self.assertRaisesRegex(ValueError,"patient isolation"):
            self.dataset(rows)
        rows[1].update(patient_id="P2",outpatient_text="术后病理证实多形性腺瘤")
        with self.assertRaisesRegex(ValueError,"possible input leakage"):
            self.dataset(rows)
    def test_weak_labels_provenance(self):
        r=self.dataset(self.rows)["train"][0]
        e,p=references(r)
        self.assertEqual(e["bmode"]["us_margin"],"欠清")
        self.assertEqual(e["clinical"]["palpation_margin"],"边界清")
        self.assertEqual(e["cdfi"]["abundance"],"较丰富")
        self.assertEqual(e["cdfi"]["pattern"],"点、线状")
        self.assertEqual(p["bmode"]["echo"],"v3.slots.echo_level")
        e,_=references(dict(r,flags_json='{"flag_multi_lesion":true}'))
        self.assertEqual(e["bmode"],{});self.assertEqual(e["cdfi"],{})
        e,_=references(dict(r,slots_json='{"cdfi_flow":{"present":false}}'))
        self.assertEqual(e["cdfi"],{"flow_presence":"未见明显血流信号"})
        text,groups,_=target(r)
        self.assertNotIn("DO-NOT-PROMPT",text)
        start=text.index('""',text.index('"basis":'))
        self.assertEqual(groups[start:start+2],[-1,-1]);self.assertNotIn(2,groups)
        self.assertEqual("".join(c for c,g in zip(text,groups) if g==3),"WT")

    def test_scanner_and_row_stop_eos(self):
        ids=torch.tensor([list(range(100,196)),list(range(1,31))*3+[4]*6,
                          [7]*32+[8]*64,
                          list(range(300,330))+[98]*3+list(range(300,330))+list(range(950,983))])
        m=TokenMonitor(4,0,[999],{})
        ids[0,80:]=999
        r=torch.zeros((4,),dtype=torch.bool)
        for step in range(1,97):
            r=m.scan(ids[:,:step],final=step==96)
        self.assertEqual(r.tolist(),[False,True,True,False])
        self.assertEqual(m.scanners[1].hit,dict(halt_at_token=90,period=30,cycles=3,coverage=90))
        self.assertEqual(m.scanners[2].hit["halt_at_token"],32)
        sc=Scanner({})
        for t in (list(range(8))*3):
            sc.append(t)
        self.assertIsNone(sc.hit)
        for t in (list(range(8))*5):
            sc.append(t)
        self.assertEqual(sc.hit["halt_at_token"],64)
    def test_transformers_generation_keeps_non_loop_rows_alive(self):
        from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessor, StoppingCriteria
        torch.set_num_threads(2)
        model=GPT2LMHeadModel(GPT2Config(vocab_size=128,n_layer=1,n_head=1,n_embd=8,n_positions=140,
                                        bos_token_id=0,eos_token_id=126,pad_token_id=127)).eval()
        patterns=[list(range(1,96))+[126],list(range(1,31))*3+[60]*20,
                  [7]*35+list(range(40,109))+[126],
                  list(range(1,31))+[72]+list(range(1,31))+list(range(50,90))+[126]]
        monitor=TokenMonitor(4,1,[126],{})
        class Force(LogitsProcessor):
            def __call__(self, ids, scores):
                at=ids.shape[1]-1
                scores.fill_(float("-inf"))
                for row,stream in enumerate(patterns):
                    scores[row,stream[at] if at<len(stream) else 126]=0
                return scores
        class Stop(StoppingCriteria):
            def __call__(self, ids, scores, **kwargs):
                return monitor.scan(ids)
        with torch.inference_mode():
            x=model.generate(torch.zeros((4,1),dtype=torch.long),max_new_tokens=110,
                             logits_processor=[Force()],stopping_criteria=[Stop()])
        self.assertEqual([s.hit["halt_at_token"] if s.hit else None for s in monitor.scanners],
                         [None,90,32,None])
        self.assertEqual(x[0,:97].tolist(),[0]+patterns[0])
        self.assertEqual(x[3,:103].tolist(),[0]+patterns[3])
        self.assertEqual(x[2,41].item(),127)
        self.assertEqual(x[1,97].item(),127)

    def test_presence_only_after_prompt(self):
        r=presence_scores(torch.tensor([[3,2,1,1],[1,1,2,3]]),torch.zeros((2,5)),2,1.5)
        self.assertEqual(r.tolist(),[[0,-1.5,0,0,0],[0,0,-1.5,-1.5,0]])
    def test_status_matrix_and_evidence_retention(self):
        c=self.dataset(self.rows)
        v=c["validation"][0]; t=c["test"][0]
        failures=[
            generation_row(t["case_id"],loop=True),
            generation_row(t["case_id"],close=False,ended=False),
            generation_row(t["case_id"],close=False),
            generation_row(t["case_id"],label="Warthin"),
            generation_row(t["case_id"],label="ACC")]
        self.assertEqual([r["status"] for r in failures],
                         ["loop_detected","max_tokens","invalid_format","missing_answer","success"])
        self.assertTrue(failures[0]["evidence_valid"]);self.assertIsNone(failures[0]["prediction"])
        self.assertFalse(failures[1]["evidence_valid"])
        self.assertFalse(parse("thought</think><assessment>{}</assessment>"+evidence_block(),
                               prefilled=True,finished=True)["evidence_valid"])
        missing=json.loads(evidence_block().removeprefix("<evidence>").removesuffix("</evidence>"))
        del missing["bmode"]["other"]
        parsed=parse("thought</think><evidence>"+json.dumps(missing)+"</evidence>",
                     prefilled=True,finished=False)
        self.assertIn("bmode.other",parsed["empty_evidence_fields"])
        result,_=score([v,t],[generation_row(v["case_id"]),failures[0]])
        clf=result["classification"]
        self.assertEqual(clf["end_to_end_accuracy"],.5);self.assertEqual(clf["valid_accuracy"],1)
        self.assertEqual(clf["confusion"]["ACC"]["failure"],1)
        self.assertEqual(result["evidence"]["boundary_conflict"]["model_distinguishes_both"],2)
        self.assertEqual(result["evidence"]["signs"]["abnormal_us_margin"]["extraction_all_referenced_positive"],1)

    def test_exact_validation_replay(self):
        rows=self.dataset(self.rows)
        p=self.root/"predictions.jsonl"
        ids=list(range(9,39))*3+[999]
        r=dict(case_id="200", split="validation", generated_token_ids=ids, eos_token_ids=[999],
               finish_reason="eos",parse_status="complete")
        p.write_text(json.dumps(r)+"\n")
        self.assertEqual(offline_replay(p,rows["validation"],{})["hit"],1)
        p.write_text(json.dumps(dict(r,split="test"))+"\n")
        with self.assertRaises(ValueError):
            offline_replay(p,rows["validation"],{})

    def test_finite_segment_weighted_causal_loss_and_gradients(self):
        logits=torch.randn(2,5,8,requires_grad=True)
        gs=torch.tensor([[-1,0,3,4,-1],[-1,-1,1,3,4]])
        labels=torch.tensor([[-100,1,2,3,-100],[-100,-100,4,5,6]])
        out=weighted_loss(logits,labels,gs)
        l=lambda a,i,j: -logits[a,i].log_softmax(0)[j]
        expected=((.35*l(0,0,1)+.40*l(0,1,2))/.75 + .05*l(0,2,3) +
                  (.10*l(1,1,4)+.40*l(1,2,5))/.50 + .05*l(1,3,6))/2
        self.assertTrue(torch.allclose(out,expected))
        out.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[0,3].abs().sum()),0)

    @unittest.skipUnless(os.environ.get("QWEN_V1_PROCESSOR"),"official local public processor files not supplied")
    def test_official_processor_tiny_qwen_training_save_reload_and_sampled_generate(self):
        from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration
        from peft import LoraConfig,get_peft_model,PeftModel
        torch.set_num_threads(2);torch.manual_seed(42)
        p=AutoProcessor.from_pretrained(os.environ["QWEN_V1_PROCESSOR"],local_files_only=True)
        corpus = self.dataset(self.rows)
        row=corpus["train"][0]
        args=dict(text_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                          layer_types=["linear_attention","full_attention"],head_dim=16,
                          num_attention_heads=2,num_key_value_heads=1,linear_key_head_dim=8,
                          linear_value_head_dim=8,linear_num_key_heads=2,linear_num_value_heads=2,
                          linear_conv_kernel_dim=4,vocab_size=248320,
                          eos_token_id=p.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                          rope_parameters=dict(rope_type="default",rope_theta=10000,
                                               partial_rotary_factor=1,mrope_section=[2,3,3])),
                  vision_config=dict(depth=1,hidden_size=32,intermediate_size=64,
                          num_heads=2,out_hidden_size=32,num_position_embeddings=1024))
        cfg=Qwen3_5Config(**args)
        fresh=lambda: Qwen3_5ForConditionalGeneration(cfg)
        base=fresh()
        state={k:v.clone() for k,v in base.state_dict().items()}
        cfg_lora = LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM")
        model=get_peft_model(base,cfg_lora)
        item,pr=align_target(p,row,4096)
        counts=[int(item["groups"].eq(i).sum()) for i in range(5)]
        self.assertTrue(counts[0] and counts[1] and counts[3] and counts[4]);self.assertEqual(counts[2],0)
        self.assertEqual(item["labels"][item["groups"]<0].unique().tolist(),[-100])
        b=collate([item],p.tokenizer.pad_token_id)
        labels,groups=b.pop("labels"),b.pop("groups")
        opt=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=1e-3)
        loss=weighted_loss(model(**b,use_cache=False).logits,labels,groups)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(x.grad is not None for x in model.parameters() if x.requires_grad))
        self.assertTrue(all(x.grad is None for x in model.parameters() if not x.requires_grad))
        opt.step()
        out=self.root/"tiny_adapter"
        model.save_pretrained(out)
        base_load=fresh();base_load.load_state_dict(state)
        reloaded=PeftModel.from_pretrained(base_load,out).eval()
        with torch.no_grad():
            model.eval()
            a=model(**b,use_cache=False).logits[:,-1,:]
            q=reloaded(**b,use_cache=False).logits[:,-1,:]
        self.assertTrue(torch.allclose(a,q,atol=1e-6))
        with self.assertRaisesRegex(ValueError,"outside the input allowlist"):
            run_batch(reloaded,p,[corpus["validation"][0]],torch.device("cpu"),
                      cfg={},max_tokens=4,max_prompt=4096,penalty=1.5)
        generated=run_batch(reloaded,p,[inference_inputs(corpus["validation"][0]),
            inference_inputs(dict(corpus["test"][0],outpatient_text="女性，25岁。专科检查：活动度可，无压痛。"))],
            torch.device("cpu"),
            cfg={},max_tokens=4,max_prompt=4096,penalty=1.5)
        self.assertEqual(len(generated),2)
        self.assertTrue(all(x["generated_token_ids"] for x in generated))
        print("OFFICIAL PROCESSOR CPU 2-ROW GENERATED; finite loss",float(loss.detach()),"SFT group token counts",counts)

if __name__=="__main__":
    unittest.main(verbosity=2)
