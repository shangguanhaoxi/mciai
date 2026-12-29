"""Synthetic acceptance tests for the V3 A–F offline reporting entry point."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data_v3 import COUNTS, FIELDS, LABELS, sha, stable
from evidence_report_v3 import blind_exports, collect, image_review, location, outcome
from parse_v3 import parse_output
from report_v3 import cache, failure, main, paired, stability
from run_v3 import VERSION, FORMAL_PROTOCOL, atomic, lock_outputs, read_json
from test_v3 import complete, payload, row


class V3EvaluationTests(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.work=Path(t.name)
        self.cohorts={}
        for split,(n,patients) in COUNTS.items():
            self.cohorts[split]=[row(f"{split}_{i+1000}",f"{split}_{i%patients}",LABELS[i%5]) for i in range(n)]
        flat=[r for seq in self.cohorts.values() for r in seq]
        self.manifest=self.work/"manifest.csv"
        self.splits=self.work/"splits.json"
        with self.manifest.open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
        self.splits.write_text(stable({"folds":{"0":{k+"_case_ids":[r["case_id"] for r in seq] for k,seq in self.cohorts.items()}}}),encoding="utf-8")
        self.input={"manifest_sha256":sha(self.manifest),"splits_sha256":sha(self.splits)}
        self.args=["--manifest",str(self.manifest),"--splits",str(self.splits)]

    def adapter(self,name,step):
        p=self.work/name
        p.mkdir()
        d=dict(kind="fresh_qwen_cot_v3_sft",smoke=False,version=VERSION,training_views_per_exam=1,training_mode="formal",formal_coverage={"formal_answer_exams":10},base={"tiny_fixture":True},data=self.input,
               epoch=step,optimizer_steps_total=step)
        atomic(p/"v3_training_identity.json",d)
        atomic(p/"adapter_config.json",{"fixture":name})
        (p/"adapter_model.safetensors").write_bytes(("test fixture, not weights:"+name).encode())
        return p,{f.name:sha(f) for f in p.iterdir()}

    def run_fixture(self,name,adapter,split="validation",arm="formal",seed=42,weak=False,frozen=None,partial=False):
        p=self.work/name
        ids=[r["case_id"] for r in self.cohorts[split]]
        config=dict(arm=arm,adapter=adapter,data=self.input,base={"tiny_fixture":True},batch_size=4,
                    seed=seed,decoding={"do_sample":True},version=VERSION,formal_protocol=FORMAL_PROTOCOL,diagnostic_adapter=False)
        run=dict(split=split,case_ids=ids,config=config,diagnostic=False,
                 test_freeze_sha256=sha(frozen) if frozen else None)
        atomic(p/"run.json",run)
        records=[]
        for i,r in enumerate(self.cohorts[split]):
            toy=payload(cdfi={"flow_presence":"可见血流","distribution":"内部及周边"},
                        bmode={"shape":"规则","us_margin":"欠清"},
                        clinical={"palpation_margin":"边界清","sex":"女"})
            ans=LABELS[(i+1)%5] if weak else r["subtype"]
            stop="max_new_tokens" if i==0 else "eos"
            if arm=="direct":
                raw=(toy if i==1 else "")+"\n临床支持不足。\n</think><answer>"+ans+"</answer>"
            elif i==0:
                raw=toy+"\n<differential_reasoning>预算不足"
            elif i==1: # legal independent answer, incomplete evidence protocol
                raw=complete(toy.replace('"shape":"规则",',''),ans)
            else:
                raw=complete(toy,ans)
            z=parse_output(raw,prefilled=True,finish_reason=stop,arm=arm)
            records.append(dict(case_id=r["case_id"],condition=arm,split=split,generated_tokens=4192 if i==0 else 66,
                                finish_reason=stop,raw_generation=raw,parsed=z,
                                batch_seconds=0.05,batch_index=i//4+1))
        if partial:
            atomic(p/"batches"/"0001.json",records[:4])
        else:
            lock_outputs(p,records)
        return p

    def test_select_report_compare_through_cli(self):
        early,a=self.adapter("early",10)
        late,b=self.adapter("late",20)
        plan=self.work/"plan.json"
        main(["plan","--candidate",str(late),"--candidate",str(early),"--out",str(plan)])
        v1=self.run_fixture("v1",b,weak=True)
        v2=self.run_fixture("v2",a)
        lock=self.work/"selection.json"
        main(["select",*self.args,"--plan",str(plan),"--validation-run",str(v1),"--validation-run",str(v2),"--out",str(lock)])
        self.assertEqual(read_json(lock)["chosen_candidate"],2)
        test=self.run_fixture("test",a,split="test",frozen=lock)
        out=self.work/"report"
        main(["report",*self.args,"--validation-run",str(v2),"--test-run",str(test),"--frozen",str(lock),
              "--blind-review-queue","--out",str(out)])
        m=read_json(out/"test"/"metrics.json")
        self.assertEqual((m["exams"],m["patients"],m["classification"]["correct"],m["classification"]["valid"]),
                         (80,77,79,79))
        self.assertAlmostEqual(m["classification"]["strict_success_rate"],78/80)
        self.assertEqual(m["failure_count"],{"max_new_tokens":1,"protocol_failure":1})
        for folder in ("validation","test"):
            with (out/folder/"evidence_fields.csv").open(encoding="utf-8") as f:
                rr=list(csv.DictReader(f))
                self.assertEqual(len(rr),23)
                for x in rr:
                    self.assertEqual(int(x["R"]),sum(int(x[k]) for k in "MCOU"))
        with (out/"validation"/"review_queue.csv").open(encoding="utf-8") as f:
            rr=list(csv.DictReader(f))
            self.assertTrue(len(rr)==79 and set(rr[0])=={"review_id","us_margin","peripheral_flow"})
        self.assertTrue((out/"summary.md").is_file())
        d=self.run_fixture("direct",a,arm="direct")
        s43=self.run_fixture("seed43",a,seed=43,weak=True)
        s44=self.run_fixture("seed44",a,seed=44)
        dst=self.work/"D2"
        main(["compare",*self.args,"--primary",str(v2),"--repeat",str(s43),"--repeat",str(s44),
              "--direct",str(d),"--out",str(dst)])
        stab=read_json(dst/"stability.json")
        self.assertEqual(stab["seeds"],[42,43,44])
        self.assertEqual(stab["all_valid"],78)
        self.assertEqual(stab["all_valid_agree"],0)
        self.assertAlmostEqual(read_json(dst/"paired.json")["spontaneous_evidence"],1/79)
        self.assertNotIn("case_id",(dst/"paired.csv").read_text().splitlines()[0])

    def test_historical_only_common_truth_validated(self):
        _, a=self.adapter("current",1)
        val=self.run_fixture("val",a)
        ref=self.cohorts["validation"][:5]
        legacy=self.work/"legacy.jsonl"
        data=[dict(case_id=x["case_id"],split="validation",truth=x["subtype"],
                   prediction=x["subtype"]) for x in ref]
        atomic(legacy,data,ndjson=True)
        out=self.work/"history"
        main(["history",*self.args,"--current",str(val),"--legacy",str(legacy),"--out",str(out)])
        m=read_json(out/"history.json")
        self.assertEqual((m["common_n"],m["v3_n"],m["new_errors"]),(5,79,1))
        data[0]["truth"]="PA"
        atomic(legacy,data,ndjson=True)
        with self.assertRaisesRegex(ValueError,"truth mismatch"):
            main(["history",*self.args,"--current",str(val),"--legacy",str(legacy),"--out",str(out)])

    def test_reject_zero_legal_and_manual_freeze(self):
        early,a=self.adapter("early",10)
        bad=self.run_fixture("bad",a)
        records=[]
        for r in self.cohorts["validation"]:
            raw="<evidence>"
            records.append(dict(case_id=r["case_id"],condition="formal",split="validation",
                 finish_reason="eos",raw_generation=raw,parsed=parse_output(raw,prefilled=True,finish_reason="eos")))
        for n in ("generations.jsonl","parsed.jsonl","generation_lock.json"):
            (bad/n).unlink()
        lock_outputs(bad,records)
        for mode in ("automatic","manual"):
            plan=self.work/f"plan-{mode}.json"
            argv=["plan","--candidate",str(early),"--out",str(plan)]
            if mode=="manual":
                argv+=["--preselected","1"]
            main(argv)
            lock=self.work/f"select-{mode}.json"
            with self.assertRaisesRegex(ValueError,"zero legal"):
                main(["select",*self.args,"--plan",str(plan),"--validation-run",str(bad),"--out",str(lock)])
            self.assertFalse(lock.exists())

    def test_ties_use_registered_training_steps(self):
        later,a=self.adapter("late",50)
        earlier,b=self.adapter("early",20)
        p=self.work/"plan.json"
        main(["plan","--candidate",str(later),"--candidate",str(earlier),"--out",str(p)])
        first=self.run_fixture("first",a)
        second=self.run_fixture("second",b)
        x=self.work/"select.json"
        main(["select",*self.args,"--plan",str(p),"--validation-run",str(first),
              "--validation-run",str(second),"--out",str(x)])
        self.assertEqual(read_json(x)["chosen_candidate"],2)

    def test_partial_is_provisional_and_tamper_refused(self):
        _,sig=self.adapter("v3",1)
        r=self.run_fixture("incomplete",sig,partial=True)
        p=self.work/"partial"
        main(["report",*self.args,"--validation-run",str(r),"--allow-partial","--out",str(p)])
        m=read_json(p/"validation"/"metrics.json")
        self.assertFalse(m["complete"])
        self.assertEqual(m["missing_n"],75)
        self.assertEqual(m["failure_count"]["missing_record"],75)
        with self.assertRaisesRegex(ValueError,"unlocked"):
            cache(r,self.cohorts,self.input)
        locked=self.run_fixture("corruption",sig)
        (locked/"parsed.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError,"changed"):
            cache(locked,self.cohorts,self.input)

    def test_modalities_denominators_and_blind_join(self):
        rr=self.cohorts["validation"][:2]
        x,y=[r["case_id"] for r in rr]
        val=parse_output(complete(payload(bmode={"us_margin":"欠清","lobulation":"无"},
                                          cdfi={"distribution":"仅内部","flow_presence":"可见血流"},
                                          clinical={"palpation_margin":"边界清"})),prefilled=True,finish_reason="eos")
        p={x:val}
        table,audit,q,n=collect(rr,p,{x:"s1",y:"s2"})
        idx={(x["group"],x["field"]):x for x in table}
        self.assertEqual(idx["bmode","us_margin"]["M"],1)
        self.assertEqual(idx["bmode","us_margin"]["O"],1)
        self.assertEqual(idx["cdfi","distribution_peripheral"]["C"],1)
        self.assertIsNone(location("内部","peripheral"))
        self.assertFalse(location("仅内部","peripheral"))
        self.assertEqual(outcome("distribution","内部","周边","answer","peripheral"),"U")
        blank,key=blind_exports(rr)
        self.assertEqual(set(blank[0]),{"review_id","us_margin","peripheral_flow"})
        path=self.work/"human.csv"
        with path.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,list(blank[0]))
            w.writeheader()
            w.writerow(dict(review_id=key[0]["review_id"],us_margin="unclear",peripheral_flow="absent"))
            w.writerow(dict(review_id=key[1]["review_id"],us_margin="unassessable",peripheral_flow=""))
        m=image_review(path,key,p)
        self.assertEqual(m["us_margin"]["assessable_accuracy"],1)
        self.assertEqual(m["us_margin"]["assessable_rate"],0.5)
        self.assertEqual(m["peripheral_flow"]["assessable_accuracy"],1)
        self.assertEqual(failure({"finish_reason":"max_new_tokens"},val),"max_new_tokens")


if __name__=="__main__":
    unittest.main()
