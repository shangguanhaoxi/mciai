import copy,csv,json,math,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import pilot_core as q
import run_pilot as pilot
from pilot_hf import visual_messages,scoring_messages,score,generate,normalize_loglikelihood,label_suffixes

def visual():
    e={g:dict.fromkeys(fs,"无法评估") for g,fs in q.VISUAL.items()}
    e["bmode"].update(shape="规则",us_margin="清晰",echo="低回声",homogeneity="均匀",posterior="增强")
    e["cdfi"].update(flow_presence="可见血流信号",distribution="内部及周边",abundance="丰富")
    return e
def row(case):
    return dict(case_id=case,patient_id="syntheticP"+case,subtype="PA",gland_code="PG",
                volume_path="DO_NOT_PROMPT.nrrd",image_path="CDFI_DO_NOT_PROMPT.png",
                outpatient_text="女，43岁。专科查体：边界欠清，质中。",report_text="OFFLINE REPORT",
                flags_json="{}",slots_json=json.dumps(dict(shape="规则",boundary="清",echo_level="低回声",
                    internal_homogeneity="均匀",posterior_echo="增强",cdfi_flow=dict(
                    present=True,distribution="内及周边",richness_and_pattern="丰富点、线状血流信号"))))
class Fake:
    def __init__(self):
        self.gen=0;self.scored=[]
    def generate(self,inputs,seeds):
        result=[]
        for r,s in zip(inputs,seeds,strict=True):
            assert set(r)==set(q.IMAGE_KEYS)
            n=next(j for j in range(1,9) if q.seed_for(42,r["case_id"],j)==s)
            e=visual()
            if n in (2,8):e["bmode"]["shape"]="无法评估"
            if n in (3,7):e["cdfi"]["distribution"]="内部"
            if n in (4,6):e["bmode"]["us_margin"]="不清晰"
            if n==5:
                status,e="max_tokens",None
            else:
                status,e=q.parse_visual(json.dumps(e,ensure_ascii=False),"eos")
            raw="" if e is None else json.dumps(e,ensure_ascii=False)
            result.append(dict(status=status,visual=e,raw_generation=raw,output_token_ids=[n],
                        generated_tokens=1,finish_reason="max_tokens" if not raw else "eos",loop=None))
        self.gen+=len(result)
        return result
    def score(self,rows,mode,seq):
        self.scored.append((mode,len(rows)))
        out=[]
        for r in rows:
            assert set(r)=={"images","verified","clinical"}
            assert set(r["images"])==set(q.IMAGE_KEYS)
            assert "other" not in r["verified"]["bmode"]
            assert r["clinical"]["palpation_margin"]=="边界欠清"
            z={k:-3.0 for k in q.LABELS};z["PA"]=(.5 if "shape" not in r["verified"]["bmode"] else -2.)
            out.append(dict(log_likelihood=z,logp=normalize_loglikelihood(z),
                            label_token_ids={k:[1,2] if k in ("BCA","MEC") else [1] for k in q.LABELS}))
        return out
class Tests(unittest.TestCase):
    def test_train_selection_never_materializes_non_train(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m.csv"
            p.write_text('case_id,image_path,secret\nx,one,"可编入多行\n的内容"\nVAL,z,\nTEST,z,"skip\nthis"\n')
            self.assertEqual(q.selected_csv(p,["x"],("case_id","image_path")),[dict(case_id="x",image_path="one")])
            # Short/invalid excluded records are not interpreted.
            self.assertEqual(q.selected_csv(p,["x"])[0]["secret"],"可编入多行\n的内容")
    def test_input_separation_and_masks(self):
        r=row("01")
        x={k:r[k] for k in q.IMAGE_KEYS}
        m=visual_messages(x,lambda t:("B","C"))[0]["content"]
        self.assertNotIn("DO_NOT_PROMPT",repr(m));self.assertNotIn("初诊文本",repr(m))
        self.assertEqual([p["image"] for p in m if p["type"]=="image"],["B","C"])
        c=q.clinical(r)
        self.assertEqual(c["palpation_margin"],"边界欠清")
        self.assertNotIn("OFFLINE",repr(c))
        inp=dict(images=x,clinical=c,verified={"bmode":{"shape":"规则"},"cdfi":{}})
        buf=scoring_messages(inp,"S2")[0]["content"]
        self.assertNotIn("DO_NOT_PROMPT",buf)
        self.assertEqual(scoring_messages(inp,"S1",lambda t:("B","C"))[0]["content"][0]["text"],buf)
        for f in ("subtype","outpatient_text","gland_code","report_text"):
            with self.assertRaises(ValueError):visual_messages(dict(x,**{f:r[f]}),lambda t:("B","C"))
        mask,_=q.mask_for(r)
        self.assertNotIn("lobulation",mask["bmode"])  # unknown never negative
        self.assertEqual(mask["cdfi"]["distribution"][1],"inside+peripheral")
    def test_differentiation_and_deletion_filter(self):
        self.assertEqual(q.norm("distribution","内部见血流"),q.norm("distribution","血流位于内部"))
        self.assertNotEqual(q.norm("distribution","内部"),q.norm("distribution","内部及周边"))
        self.assertNotEqual(q.norm("lobulation","无分叶"),q.norm("lobulation","无法评估"))
        self.assertEqual(q.norm("other","直径约1厘米")[0],"review")
        self.assertEqual(q.norm("other","1cm"),q.norm("other","10 mm"))
        r=row("1");mask,_=q.mask_for(r)
        e=visual();e["cdfi"]["distribution"]="内"
        rated=q.grade(q.semantics(e),mask)
        self.assertEqual(rated["fields"]["cdfi.distribution"]["loss"],.5)
        self.assertEqual(rated["verified"]["cdfi"]["distribution"],"内部")
        e["bmode"]["us_margin"]="不清"
        self.assertTrue(q.grade(q.semantics(e),mask)["hard"])
        e["bmode"]["us_margin"]="可能不清"
        self.assertTrue(q.grade(q.semantics(e),mask)["manual"])
        e=visual();e["bmode"]["other"]="倾向PA"
        self.assertEqual(q.parse_visual(json.dumps(e,ensure_ascii=False),"eos")[0],"diagnostic_or_clinical_leak")
    def test_whole_fenced_visual_json_accepts_only_real_schema(self):
        e=visual()
        e["bmode"].update(lobulation="无",us_margin="清",homogeneity="粗糙",
                          other="无回声区：可见不规则无回声")
        e["cdfi"].update(distribution="内及周边",pattern="点、线状",other="")
        compact=json.dumps(e,ensure_ascii=False,separators=(",",":"))
        pretty=json.dumps(e,ensure_ascii=False,indent=2)
        fence=lambda body,tag="json":"```"+tag+"\n"+body+"\n```"
        for raw in (fence(pretty)+"<|im_end|>",fence(compact)+"\n<|im_end|>",
                    fence(pretty,"JSON").replace("\n","\r\n")+"<|im_end|>",
                    "<evidence>"+fence(compact)+"</evidence><|im_end|>",
                    fence("<evidence>"+compact+"</evidence>")+"<|endoftext|>",
                    compact+"<|im_end|>"):
            with self.subTest(raw=raw[:20]):
                self.assertEqual(q.parse_visual(raw,"eos"),("valid",e))
        for bad in ("说明："+fence(pretty),fence(pretty)+"诊断：PA",fence(compact)+"\n"+fence(compact),
                    "<evidence>"+compact,compact+"<|im_end|><|im_end|>",
                    fence(compact.replace('"shape":"规则"','"shape":"规则","shape":"规则"')),
                    fence(compact.replace('"shape":"规则"','"shape":null')),
                    fence(compact.replace('"shape":"规则"','"diagnostic_hint":"规则"')),
                    fence(compact.replace('"shape":"规则",','')),fence(compact[:-1])):
            self.assertEqual(q.parse_visual(bad,"eos"),("invalid_format",None))
        self.assertEqual(q.parse_visual(fence(compact)+"<|im_end|>","max_tokens"),("max_tokens",None))
        leak=compact.replace("不规则无回声","倾向PA")
        self.assertEqual(q.parse_visual(fence(leak)+"<|im_end|>","eos"),("diagnostic_or_clinical_leak",None))

    def test_recheck_cli_leaves_raw_and_locks_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"old";src.mkdir()
            out=Path(d)/"new"
            payload="```json\n"+json.dumps(visual(),ensure_ascii=False)+"\n```<|im_end|>"
            raw=[dict(case_id="one",ordinal=j,raw_generation=payload,output_token_ids=[1,2],
                      status="invalid_format",finish_reason="eos",visual=None) for j in range(1,9)]
            mask,_=q.mask_for(row("one"));audited=[dict(case_id="one",mask=mask)]
            raw_path=src/"raw_candidates.jsonl";audit_path=src/"audited.json"
            pilot.atomic(raw_path,raw,ndjson=True);pilot.atomic(audit_path,audited)
            pilot.atomic(src/"candidates_lock.json",dict(digest=q.digest(raw),rows=8))
            pilot.atomic(src/"audit_lock.json",dict(digest=q.digest(audited),candidates=q.digest(raw)))
            old={p.name:p.read_bytes() for p in src.iterdir()}
            p=subprocess.run([sys.executable,str(Path(__file__).with_name("recheck_format.py")),
                            "--raw",str(raw_path),"--audited",str(audit_path),"--out",str(out)],
                            capture_output=True,text=True,check=True)
            info=json.loads(p.stdout)
            self.assertEqual(info["before"],{"invalid_format":8})
            self.assertEqual(info["after"],{"valid":8})
            self.assertEqual(info["prefixes"][-1]["V_sum"],8)
            self.assertEqual(info["prefixes"][-1]["G_sum"],1)
            self.assertEqual(info["prefixes"][-1]["B_possible_to_score_exams"],0)
            self.assertEqual(info["B_state"],"not_scored; only distinct verified inputs counted")
            self.assertEqual({p.name:p.read_bytes() for p in src.iterdir()},old)
            rr=pilot.readl(out/"reparsed_candidates.jsonl")
            self.assertTrue(all(x["raw_generation"]==payload and x["output_token_ids"]==[1,2] and
                                x["finish_reason"]=="eos" for x in rr))

    def test_full_pipeline_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            rows=[row("100"),row("200")]
            img=[{k:r[k] for k in q.IMAGE_KEYS} for r in rows]
            cfg=dict(seed=42,generation_batch_size=3,score_candidate_batch_size=2,score_sequence_batch_size=2,smoke=True)
            f=Fake()
            with self.assertRaisesRegex(ValueError,"No matching"):
                pilot.run(out,"audit",cfg,img,lambda:[],f)
            pilot.run(out,"all",cfg,img,lambda:rows,f)
            self.assertEqual(f.gen,16)
            scored=list(f.scored)
            self.assertEqual({k for k,n in scored},{"S1","S2","S3"})
            self.assertEqual(len(pilot.readl(out/"candidates.jsonl")),16)
            with (out/"case_summary.csv").open() as stream:records=list(csv.DictReader(stream))
            full=[r for r in records if r["attempts"]=="8"]
            self.assertEqual(len(full),2)
            self.assertTrue(all(r["V"]=="7" and r["K"]=="4" and r["G"]=="3" and
                                r["selected_A"]=="1" and r["selected_B"]=="2" and r["selected_B_rejected"]=="3" and
                                r["B_before_deletion_filter_effective_pairs"]=="2" and r["B_effective_pairs"]=="1" for r in full))
            blind=pilot.readl(out/"review_blind.jsonl")
            self.assertEqual(len(blind),4);self.assertNotIn('"label"',repr(blind))
            self.assertTrue(all("score" not in r and "chosen" not in r and "case_id" not in r for r in blind))
            pilot.run(out,"all",cfg,img,lambda:rows,f)
            self.assertEqual(f.gen,16);self.assertEqual(scored,f.scored)
            self.assertIn("不能外推全体",(out/"decision.md").read_text())
    def test_multi_token_alignment_and_cli(self):
        class T:
            def __call__(self,x,add_special_tokens=False):
                v=[9,99]
                if x!="fixed":
                    y=x[5:];v+=([2,3] if y in ("BCA","MEC") else [4])
                return dict(input_ids=v)
        out=label_suffixes(T(),"fixed")
        self.assertEqual(out["BCA"],[2,3])
        self.assertEqual(out["MEC"],[2,3])
        z=normalize_loglikelihood({k:-2.0 for k in q.LABELS})
        self.assertAlmostEqual(sum(math.exp(x) for x in z.values()),1)
        a=pilot.cli(["--manifest","m","--splits","s","--model-dir","w","--adapter","a","--out","o",
                     "--generation-batch-size","4","--score-sequence-batch-size","2"])
        self.assertEqual(a.phase,"all")

    @unittest.skipUnless(os.environ.get("QWEN_V3_PROCESSOR"),"official public processor not supplied")
    def test_official_tiny_generate_and_score(self):
        from test_v1 import fixture
        import torch
        from transformers import AutoProcessor,Qwen3_5Config,Qwen3_5ForConditionalGeneration
        torch.set_num_threads(2)
        p=AutoProcessor.from_pretrained(os.environ["QWEN_V3_PROCESSOR"],local_files_only=True)
        cfg=Qwen3_5Config(text_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                    layer_types=["linear_attention","full_attention"],head_dim=16,num_attention_heads=2,
                    num_key_value_heads=1,linear_key_head_dim=8,linear_value_head_dim=8,linear_num_key_heads=2,
                    linear_num_value_heads=2,linear_conv_kernel_dim=4,vocab_size=248320,
                    eos_token_id=p.tokenizer.convert_tokens_to_ids("<|im_end|>"),rope_parameters=dict(
                    rope_type="default",rope_theta=10000,partial_rotary_factor=1,mrope_section=[2,3,3])),
                    vision_config=dict(depth=1,hidden_size=32,intermediate_size=64,num_heads=2,out_hidden_size=32,num_position_embeddings=1024))
        from peft import LoraConfig,get_peft_model
        base=Qwen3_5ForConditionalGeneration(cfg).eval()
        m=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj"],task_type="CAUSAL_LM")).eval()
        with tempfile.TemporaryDirectory() as d:
            r=fixture(Path(d),"311","P1")
            img={k:r[k] for k in q.IMAGE_KEYS}
            rs=generate(p,m,[img,img],[44,45],cap=3)
            self.assertEqual(len(rs),2);self.assertTrue(all(x["output_token_ids"] for x in rs))
            items=[dict(images=img,clinical=q.clinical(r),verified={"bmode":{"shape":"规则"},"cdfi":{}})]
            for mode in ("S1","S2","S3"):
                stat=score(p,m.base_model.model if mode=="S3" else m,items,mode,sequence_batch=2)[0]
                self.assertEqual(len(stat["label_token_ids"]["BCA"]),2)
                self.assertEqual(len(stat["label_token_ids"]["MEC"]),2)
                self.assertAlmostEqual(sum(math.exp(x) for x in stat["logp"].values()),1)
if __name__=="__main__":unittest.main(verbosity=2)
