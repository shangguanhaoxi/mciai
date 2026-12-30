"""CPU tests with synthetic fixtures; no patient inputs or pretrained weights."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_v4 as cli


class V4Tests(unittest.TestCase):
    def test_freeze_needed_before_reading_cohort(self):
        with self.assertRaises(SystemExit):
            cli.main(["infer","--manifest","missing","--splits","missing","--model-dir","missing",
                      "--adapter","missing","--split","test","--out","missing"])

    def test_structure_failures(self):
        from runtime_v4 import extract_reason, classify_conflict
        self.assertEqual(extract_reason("原文\n</differential_reasoning><answer>WT</answer>","closed"),("原文\n","closed"))
        self.assertEqual(extract_reason("\n</differential_reasoning>","closed")[1],"empty")
        self.assertEqual(extract_reason("<answer>WT</answer></differential_reasoning>","closed")[1],"nested_marker")
        self.assertEqual(extract_reason("没结束","truncated")[1],"truncated")
        self.assertTrue(classify_conflict("综合后最可能为BCA","PA"))
        self.assertIsNone(classify_conflict("BCA需要鉴别","PA"))

    @unittest.skipUnless(os.environ.get("QWEN_V4_PROCESSOR"),"official processor not supplied")
    def test_cli_train_generated_with_tiny_real_model(self):
        import numpy as np
        import nrrd
        from PIL import Image
        import torch
        from transformers import AutoProcessor,LogitsProcessor,Qwen3_5Config,Qwen3_5ForConditionalGeneration
        from runtime_v3 import eos_marker
        from runtime_v4 import prompt_item,ref_prefix,encode,generate_reasons
        from data_v3 import input_row
        from test_v3 import row
        p=AutoProcessor.from_pretrained(os.environ["QWEN_V4_PROCESSOR"],local_files_only=True)
        eos=eos_marker(p.tokenizer)
        config=Qwen3_5Config(text_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
            layer_types=["linear_attention","full_attention"],head_dim=16,num_attention_heads=2,num_key_value_heads=1,
            linear_key_head_dim=8,linear_value_head_dim=8,linear_num_key_heads=2,linear_num_value_heads=2,
            linear_conv_kernel_dim=4,vocab_size=248320,eos_token_id=eos,
            rope_parameters=dict(rope_type="default",rope_theta=10000,partial_rotary_factor=1,mrope_section=[2,3,3])),
            vision_config=dict(depth=1,hidden_size=32,intermediate_size=64,num_heads=2,out_hidden_size=32,num_position_embeddings=1024))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[]
            for i in range(10):
                cid=str(110000+i)
                directory=root/cid
                directory.mkdir()
                vol=directory/f"{cid}.nrrd"; flow=directory/"CDFI_1.png"
                nrrd.write(str(vol),np.arange(64*64,dtype=np.uint8).reshape(64,64),index_order="F")
                Image.new("RGB",(64,64),(64,22,164)).save(flow)
                rows.append(dict(row(cid,f"p{i}",cli.LABELS[i%5]),volume_path=str(vol),image_path=str(flow)))
            base=Qwen3_5ForConditionalGeneration(config)
            prompt=cli.PROMPT.read_text()
            inp=prompt_item(p,input_row(rows[0]),prompt)
            lead,gen,roles,cap=ref_prefix(p,rows[0],prompt,4096,{})
            self.assertTrue(torch.equal(inp["input_ids"],lead["input_ids"]))
            self.assertNotIn("<answer>",p.tokenizer.decode(gen["input_ids"][len(inp["input_ids"]):].tolist()))
            lead_wrong,gen_wrong,_,_=ref_prefix(p,dict(rows[0],subtype="WT"),prompt,4096,{})
            self.assertTrue(torch.equal(gen_wrong["input_ids"],gen["input_ids"]))
            with self.assertRaisesRegex(ValueError,"diagnosis/answer"):
                ref_prefix(p,rows[0],prompt,4096,{"visual":{"bmode":{"other":"病理证实多形性腺瘤"}}})
            initial=generate_reasons(base,p,[gen],[2],1.5)
            self.assertEqual(len(initial),1)
            self.assertLessEqual(len(initial[0]["raw_token_ids"]),2)
            events=[]
            text="证据不足，需结合所见。"
            def forced(model,proc,packed,caps,penalty,**kw):
                events.append(len(packed))
                planned=encode(p.tokenizer,text+"\n</differential_reasoning>")
                class Force(LogitsProcessor):
                    def __init__(self,width,n):
                        self.width,self.n=width,n
                    def __call__(self,ids,scores):
                        step=ids.shape[1]-self.width
                        scores.fill_(-torch.inf)
                        scores[:,planned[min(step,len(planned)-1)]]=0
                        if self.n in (1,2):
                            scores[0].fill_(-torch.inf)
                            scores[0,eos]=0
                        return scores
                return generate_reasons(model,proc,packed,caps,penalty,
                                        force=lambda w:Force(w,len(events)),**kw)
            with patch("run_v4.load_cohorts",return_value={"train":rows,"validation":[],"test":[]}), \
                 patch("run_v4.load_gpu",return_value=(p,base)),patch("run_v4.base_signature",return_value={}), \
                 patch("run_v4.data_identity",return_value={}),patch("runtime_v4.generate_reasons",side_effect=forced):
                cli.main(["train","--manifest","fixture","--splits","fixture","--model-dir","fixture",
                          "--out",str(root/"train"),"--smoke","--epochs","1","--microbatch","4","--grad-accum","2",
                          "--rank","2","--alpha","4","--max-reason-tokens","64"])
            self.assertEqual(events,[4,1,4,2])
            audits=[z for f in (root/"train"/"audit_batches").glob("*.json") for z in json.loads(f.read_text())]
            self.assertEqual(len(audits),10)
            self.assertEqual({x["generation_step"] for x in audits},{0,1})
            self.assertTrue(all(x["supervised_eos"]==1 and x["reason_supervised_tokens"]==0 for x in audits))
            self.assertTrue(all(x["attempts"][-1]["body"]==text+"\n" for x in audits if not x["fallback"]))
            self.assertEqual(sum(x["fallback"] for x in audits),1)
            self.assertEqual(sum(len(x["attempts"])==2 for x in audits),1)
            self.assertTrue((root/"train"/"checkpoint-01"/"adapter_model.safetensors").exists())
            self.assertTrue(json.loads((root/"train"/"gradient_audit.json").read_text())["classification_only_finite_nonzero"])
            from peft import PeftModel
            from runtime_v3 import generate_batch
            from test_v3 import complete
            ckpt=root/"train"/"checkpoint-01"
            reloaded=PeftModel.from_pretrained(Qwen3_5ForConditionalGeneration(config),ckpt).eval()
            actual_prefixes=[]
            def forced_infer(m,proc,packed,**kw):
                actual_prefixes.extend(x[0]["input_ids"].tolist() for x in packed)
                width=max(x["input_ids"].numel() for x,_ in packed)
                ids=encode(p.tokenizer,complete().replace("</think>",""))+[eos]
                class Next(LogitsProcessor):
                    def __call__(self,tok,scores):
                        scores.fill_(-torch.inf)
                        scores[:,ids[min(tok.shape[1]-width,len(ids)-1)]]=0
                        return scores
                return generate_batch(m,proc,packed,**kw,test_logits_processor=Next())
            with patch("run_v4.load_cohorts",return_value={"train":rows,"validation":[],"test":[]}), \
                 patch("run_v4.load_gpu",return_value=(p,reloaded)),patch("run_v4.base_signature",return_value={}), \
                 patch("run_v4.data_identity",return_value={}),patch("runtime_v3.generate_batch",side_effect=forced_infer):
                cli.main(["infer","--manifest","fixture","--splits","fixture","--model-dir","fixture",
                          "--out",str(root/"inference"),"--split","train","--adapter",str(ckpt),
                          "--batch-size","10","--max-new-tokens","256"])
            self.assertEqual(len(actual_prefixes),10)
            output=[json.loads(x) for x in (root/"inference"/"generations.jsonl").read_text().splitlines()]
            self.assertTrue(all(not x["prefilled"] and x["finish_reason"]=="eos" for x in output))
            self.assertTrue(all("<differential_reasoning>" in x["raw_generation"] for x in output))
            self.assertEqual(json.loads((root/"inference"/"metrics.json").read_text())["generation"]["protocol_ok"],10)



if __name__=="__main__":
    unittest.main()
