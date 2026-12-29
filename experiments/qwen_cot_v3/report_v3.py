#!/usr/bin/env python3
"""Offline V3 A–F report/weight selection/paired diagnostics from locked outputs."""
import argparse
import csv
import os
import secrets
from collections import Counter
from pathlib import Path

from audit_v3 import read_completed
from data_v3 import COUNTS, LABELS, load_cohorts, sha
from evaluate_v3 import classification, patient_ci, percentile, rate, score
from evidence_report_v3 import blind_exports, collect, image_review, normalize, state
from parse_v3 import parse_output
from run_v3 import VERSION, FORMAL_PROTOCOL, atomic, digest, read_json, readl, safe_output

RULE = ["macro_f1","strict_success_rate","accuracy","earlier_optimizer_step"]
FAIL = "FAIL"


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(rows[0]) if rows else []
    with Path(path).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def new_output(path):
    path=safe_output(path)
    path.mkdir(parents=True,exist_ok=False)
    return path


def match(a,b,ignored=()):
    return {k:v for k,v in a.items() if k not in ignored}=={k:v for k,v in b.items() if k not in ignored}


def cache(path,cohorts,inputs,partial=False):
    run=read_json(path/"run.json")
    split,cfg=run["split"],run["config"]
    if run.get("diagnostic") or cfg.get("provided_prefix") or split not in cohorts or cfg["arm"] not in {"formal","direct"}:
        raise ValueError("expected a V3 generation run, not a diagnostic")
    if any(cfg["data"].get(k)!=v for k,v in inputs.items()):
        raise ValueError("input manifest or split SHA does not match")
    cohort=cohorts[split]
    if split=="train":
        expect=set(run["case_ids"])
        cohort=[r for r in cohort if r["case_id"] in expect]
        by=Counter(r["subtype"] for r in cohort)
        if set(by)!=set(LABELS) or set(by.values())!={2}:
            raise ValueError("train smoke requires two exams per class")
    ids={r["case_id"] for r in cohort}
    if set(run["case_ids"])!=ids or len(run["case_ids"])!=len(ids):
        raise ValueError("run case IDs differ from the manifest")
    locked=(path/"generation_lock.json").is_file()
    if locked:
        _,gen,pars=read_completed(path)
    elif partial:
        gen,pars=[],[]
        for batch in sorted((path/"batches").glob("*.json")):
            for r in read_json(batch):
                gen.append({k:v for k,v in r.items() if k!="parsed"})
                pars.append({**r["parsed"],**{k:r[k] for k in ("case_id","condition","split")}})
    else:
        raise ValueError("cache is unlocked; only --allow-partial can make a provisional report")
    g,p=[{r["case_id"]:r for r in records} for records in (gen,pars)]
    if len(g)!=len(gen) or len(p)!=len(pars) or g.keys()!=p.keys() or not g.keys()<=ids:
        raise ValueError("duplicate, missing matching partner, or out-of-split case ID")
    if not partial and g.keys()!=ids:
        raise ValueError("incomplete cohort cannot select a weight or support a formal comparison")
    for cid in g:
        raw,z=g[cid],p[cid]
        if any(r["split"]!=split or r["condition"]!=cfg["arm"] for r in (raw,z)):
            raise ValueError("mixed split/arm in cache")
        flags=("answer_ok","protocol_ok","visual_ok","clinical_ok","reason_ok","evidence_structural_ok")
        if any(type(z.get(k)) is not bool for k in flags):
            raise ValueError("bad parsed flags")
        eos=raw["finish_reason"]=="eos"
        if "normal_end" in z and z["normal_end"] is not eos:
            raise ValueError("native stop signal mismatch")
        if z["answer_ok"] and (not eos or z.get("answer") not in LABELS):
            raise ValueError("invalid label marked as an answer")
        if z["protocol_ok"] and (not z["answer_ok"] or cfg["arm"]=="formal" and
                not all(z[k] for k in ("visual_ok","clinical_ok","reason_ok","evidence_structural_ok"))):
            raise ValueError("inconsistent protocol flag")
    return run,cohort,g,p,locked


def pred(g,p,c):
    z=p.get(c,{})
    return z["answer"] if z.get("answer_ok") and g[c]["finish_reason"]=="eos" else FAIL


def point(c,g,p):
    pairs=[(r["subtype"],pred(g,p,r["case_id"])) for r in c]
    m=classification(pairs)
    m["strict_success_rate"]=sum(a==b and p.get(r["case_id"],{}).get("protocol_ok",False)
                                 for (a,b),r in zip(pairs,c,strict=True))/len(c)
    m["protocol_count"]=sum(bool(z.get("protocol_ok")) for z in p.values())
    m["selection_eligible"]=m["valid"]>0 and m["protocol_count"]>0
    m["class_evidence_counts"] = {k: {flag: sum(bool(p.get(r["case_id"],{}).get(flag)) for r in c if r["subtype"]==k)
                                     for flag in ("visual_ok","clinical_ok","evidence_structural_ok")}
                                  for k in LABELS}
    return m


def candidate(path):
    f=path/"v3_training_identity.json"
    p=read_json(f)
    if p.get("kind")!="fresh_qwen_cot_v3_sft" or p.get("smoke") is not False:
        raise ValueError("not a full fresh V3 LoRA")
    if p.get("version") != VERSION or p.get("training_views_per_exam") != 1 or p.get("training_mode") != "formal" or p.get("formal_coverage",{}).get("formal_answer_exams",0)<=0:
        raise ValueError("only repaired formal SFT adapters with reviewed formal answer supervision may be selected")
    h=p.get("hyperparameters",{})
    n,e,m,a=p.get("actual_train_exams"),p.get("epoch"),h.get("microbatch"),h.get("grad_accum")
    step=p.get("optimizer_steps_total")
    if step is None and all(type(i) is int and i>0 for i in (n,e,m,a)):
        # A single formal/prefix view per exam, no dropped final windows.
        step=e*(((n+m-1)//m+a-1)//a)
    return dict(adapter={x.name:sha(x) for x in (f,path/"adapter_config.json",path/"adapter_model.safetensors")},
                step=step,epoch=e,base=p["base"],data=p["data"],
                supervision=p.get("supervised_token_audit"),train_code=p.get("code"))


def plan(paths,chosen=None):
    candidates=[{"id":i,**candidate(p)} for i,p in enumerate(paths,1)]
    if not candidates or len({digest(c["adapter"]) for c in candidates})!=len(candidates):
        raise ValueError("candidate list must contain distinct adapter snapshots")
    if any(c["base"]!=candidates[0]["base"] or c["data"]!=candidates[0]["data"] for c in candidates):
        raise ValueError("candidate base and training data must match")
    if chosen is not None and not 1<=chosen<=len(candidates):
        raise ValueError("preselected candidate outside declared list")
    return dict(kind="v3_selection_plan_v1",candidates=candidates,preselected=chosen,rule=RULE)


def select(p,validation,cohorts,inputs):
    if p.get("kind")!="v3_selection_plan_v1" or p.get("rule")!=RULE:
        raise ValueError("expected a registered V3 selection plan")
    fixed=p["preselected"]
    by={digest(c["adapter"]):c for c in p["candidates"]}
    found={}
    cfg=None
    for path in validation:
        run,c,g,z,locked=cache(path,cohorts,inputs)
        now=run["config"]
        if run["split"]!="validation" or now["arm"]!="formal" or not locked or now.get("version") != VERSION or now.get("formal_protocol")!=FORMAL_PROTOCOL or now.get("diagnostic_adapter") is not False:
            raise ValueError("weight selection requires a complete formal validation run per candidate")
        if cfg is not None and not match(cfg,now,("adapter",)):
            raise ValueError("validation configs differ beyond weights")
        solid=by.get(digest(now["adapter"]))
        if not solid or solid["id"] in found or solid["base"]!=now["base"] or solid["data"]!=now["data"]:
            raise ValueError("unregistered/duplicate candidate or provenance mismatch")
        found[solid["id"]]=(solid,run,point(c,g,z),path)
        cfg=now
    if fixed is not None:
        if fixed not in found:
            raise ValueError("preselected candidate lacks a validation run")
        winner=found[fixed]
        if not winner[2]["selection_eligible"]:
            raise ValueError("preselected candidate has zero legal answers or complete protocols")
    else:
        if len(found)!=len(by):
            raise ValueError("complete all registered validation runs before selection")
        def perf(x):
            if x[2]["macro_f1"] is None:
                raise ValueError("selection needs all five true classes")
            return tuple(x[2][k] for k in RULE[:-1])
        eligible=[x for x in found.values() if x[2]["selection_eligible"]]
        if not eligible:
            raise ValueError("all candidates have zero legal answers or complete protocols; no automatic selection")
        top=max(perf(x) for x in eligible)
        tied=[x for x in eligible if perf(x)==top]
        if len(tied)>1:
            steps=[x[0]["step"] for x in tied]
            if any(type(s) is not int or s<1 for s in steps) or steps.count(min(steps))!=1:
                raise ValueError("identical validation results without exactly one verifiably earlier checkpoint")
            tied.sort(key=lambda x:x[0]["step"])
        winner=tied[0]
    c,run,_,path=winner
    return dict(kind="v3_test_selection_v1",version=run["config"]["version"],config=run["config"],
                chosen_candidate=c["id"],candidate_plan=p,
                results=[dict(candidate=k,step=a["step"],**{x:m[x] for x in RULE[:-1]},
                              legal_answers=m["valid"],protocol_count=m["protocol_count"],eligible=m["selection_eligible"],
                              rare_classes={l:{**m["per_class"][l], **m["class_evidence_counts"][l]} for l in ("ACC","BCA","MEC")})
                         for k,(a,_,m,_) in sorted(found.items())],
                validation_generation=read_json(path/"generation_lock.json"),
                planned_test_exams=COUNTS["test"][0],metrics_version=2)


def failure(g,p):
    stop=g.get("finish_reason")
    if stop is None:
        return "missing_record"
    if stop in {"runtime_exception","cuda_error","oom"}:
        return "runtime_exception"
    if stop in {"loop","max_new_tokens"}:
        return stop
    if stop!="eos":
        return stop
    if not p["answer_ok"]:
        return "illegal_answer"
    if not p["protocol_ok"]:
        return "protocol_failure"
    return None


def report(out,r,blind=False,review=None):
    run,cohort,g,p,locked=r
    split,arm=run["split"],run["config"]["arm"]
    if arm!="formal":
        raise ValueError("formal reports must not pool direct controls")
    out.mkdir()
    keys={x["case_id"]:secrets.token_hex(10) for x in cohort}
    atomic(out/"study_keys.private.json",keys)
    gen=[g.get(x["case_id"],{"case_id":x["case_id"],"finish_reason":"missing_record"}) for x in cohort]
    pars=[p.get(x["case_id"],{"case_id":x["case_id"],**parse_output("",prefilled=False,finish_reason="missing_record")}) for x in cohort]
    metrics,_=score(cohort,gen,pars)
    cls=metrics["classification"]
    cls["valid_answer_rate"]=rate(cls["valid"],len(cohort))
    cls["never_predicted"]=[x for x,y in cls["per_class"].items() if not y["predicted"]]
    details, status_time=[],{}
    for row in cohort:
        cid,y=row["case_id"],row["subtype"]
        raw,z=g.get(cid,{}),p.get(cid,{})
        why=failure(raw,z)
        got=pred(g,p,cid)
        details.append(dict(split=split,study_case=keys[cid],truth=y,prediction=got,correct=got==y,
                            main_failure=why,stop_stage=z.get("stop_stage"),finish_reason=raw.get("finish_reason"),
                            visual_ok=z.get("visual_ok",False),clinical_ok=z.get("clinical_ok",False),
                            answer_ok=z.get("answer_ok",False),protocol_ok=z.get("protocol_ok",False),
                            evidence_without_answer=bool(z.get("evidence_structural_ok") and not z.get("answer_ok")),
                            tokens=raw.get("total_generated_tokens",raw.get("generated_tokens"))))
        group="protocol_complete" if z.get("protocol_ok") else why or "other"
        bucket=status_time.setdefault(group,{})
        for k,v in {**raw.get("stage_token_lengths_approx",{}),"total":raw.get("total_generated_tokens",raw.get("generated_tokens"))}.items():
            if v is not None and (v>0 or k=="total"):
                bucket.setdefault(k,[]).append(v)
    metrics.update(split=split,batch_size=run["config"]["batch_size"],complete=locked and len(g)==len(cohort),
                   missing_n=len(cohort)-len(g),failure_count=dict(Counter(x["main_failure"] for x in details if x["main_failure"])),
                   tokens_by_stop={s:{k:dict(n=len(v),median=percentile(v,.5),p95=percentile(v,.95),max=max(v))
                                     for k,v in b.items()} for s,b in status_time.items()},
                   completed_exams_per_measured_generation_second=rate(sum("batch_seconds" in v for v in g.values()),
                                                                      metrics["generation_batch_seconds"]))
    write_csv(out/"cases.csv",details)
    write_csv(out/"failures.csv",[x for x in details if x["main_failure"] or not x["correct"]],list(details[0]))
    write_csv(out/"evidence_without_answer.csv",[x for x in details if x["evidence_without_answer"]],list(details[0]))
    write_csv(out/"per_class.csv",[dict(subtype=x,**v,fail=cls["confusion"][x]["failure"],
                                        wrong_as_pa=cls["confusion"][x]["PA"] if x!="PA" else 0)
                                  for x,v in cls["per_class"].items()])
    matrix=[dict(truth=x,prediction=FAIL if a=="failure" else a,count=n,row_rate=rate(n,cls["per_class"][x]["support"]))
            for x,cols in cls["confusion"].items() for a,n in cols.items()]
    assert sum(x["count"] for x in matrix)==len(cohort)
    write_csv(out/"confusion.csv",matrix)
    fields,audit,reason_queue,recheck=collect(cohort,p,keys)
    write_csv(out/"evidence_fields.csv",fields)
    atomic(out/"field_audit.private.jsonl",audit,ndjson=True)
    atomic(out/"reasoning_review.private.jsonl",reason_queue,ndjson=True)
    metrics["reasoning_screen"]=recheck
    metrics["human_reasoning_quality"]=None
    metrics["frame_blind_review"]=None
    if blind:
        queue,private=blind_exports(cohort)
        write_csv(out/"review_queue.csv",queue)
        atomic(out/"review_key.private.jsonl",private,ndjson=True)
    if review:
        sheet,keypath=review
        keys=readl(keypath)
        if {x["case_id"] for x in keys}!={x["case_id"] for x in cohort}:
            raise ValueError("blind key is from a different cohort")
        metrics["frame_blind_review"]=image_review(sheet,keys,p)
    atomic(out/"metrics.json",metrics)
    return metrics


def paired(cohort,first,second):
    vals,rows=[],[]
    _,_,fg,fp,_=first
    _,_,sg,sp,_=second
    for r in cohort:
        cid,y=r["case_id"],r["subtype"]
        f,s=pred(fg,fp,cid),pred(sg,sp,cid)
        a,b=(r.get("total_generated_tokens",r.get("generated_tokens")) for r in (fg[cid],sg[cid]))
        ft=fg[cid]["finish_reason"]=="max_new_tokens"
        st=sg[cid]["finish_reason"]=="max_new_tokens"
        trans="formal_only_correct" if f==y!=s else "direct_only_correct" if s==y!=f else "both_correct" if f==s==y else "neither_correct"
        raw=sg[cid].get("raw_generation","")
        emerge="<evidence>" in raw or bool(sp[cid].get("visual_ok") or sp[cid].get("clinical_ok"))
        rows.append(dict(case_id=cid,truth=y,formal=f,direct=s,transition=trans,direct_spontaneous_evidence=emerge,
                         formal_truncated=ft,direct_truncated=st,token_difference=a-b if a is not None and b is not None else None))
        vals.append((r["patient_id"],(y,f,s)))
    def delta(v,name):
        f=classification([(y,f) for y,f,s in v])[name]
        s=classification([(y,s) for y,f,s in v])[name]
        return f-s if f is not None and s is not None else None
    metrics={}
    for x in ("accuracy","macro_f1"):
        metrics[x+"_formal_minus_direct"]=delta([v for _,v in vals],x)
        metrics[x+"_paired_ci95"]=patient_ci(vals,lambda v:delta(v,x),counts=True)
    tokens=[x["token_difference"] for x in rows if x["token_difference"] is not None]
    for k in ("formal","direct"):
        metrics[k+"_answer_valid_rate"]=rate(sum(x[k]!=FAIL for x in rows),len(rows))
        metrics[k+"_truncated_rate"]=rate(sum(x[k+"_truncated"] for x in rows),len(rows))
    return dict(n=len(rows),transitions=dict(Counter(x["transition"] for x in rows)),
                spontaneous_evidence=rate(sum(x["direct_spontaneous_evidence"] for x in rows),len(rows)),
                median_token_difference=percentile(tokens,.5),token_pair_n=len(tokens),**metrics),rows


def stability(group):
    first,c,_,_,_=group[0]
    if len(group)!=3:
        raise ValueError("exactly two repeats plus the primary run are required")
    cfg=first["config"]
    for i,(run,_,g,p,locked) in enumerate(group):
        cur=run["config"]
        if (run["split"]!="validation" or cur["arm"]!="formal" or not locked or not cur["decoding"]["do_sample"]
                or not match(cfg,cur,("seed",)) or cur["seed"]!=cfg["seed"]+i or run["case_ids"]!=first["case_ids"]):
            raise ValueError("D2 repeats differ in more than consecutive seeds or are not complete sampled validation")
    outs=[point(c,g,p) for _,_,g,p,_ in group]
    stat={}
    for k in ("accuracy","macro_f1","protocol_pass_rate"):
        v=[o[k] for o in outs] if k!="protocol_pass_rate" else [rate(sum(z["protocol_ok"] for z in p.values()),len(c)) for _,_,g,p,_ in group]
        stat[k]=dict(values=v,mean=sum(v)/3 if None not in v else None,range=[min(v),max(v)] if None not in v else None)
    counts=Counter()
    fields={k:Counter() for k in ("bmode.us_margin","cdfi.distribution","clinical.palpation_margin")}
    rows=[]
    for r in c:
        cid,y=r["case_id"],r["subtype"]
        got=[pred(g,p,cid) for _,_,g,p,_ in group]
        valid=FAIL not in got
        counts["all_valid"]+=valid
        counts["all_valid_agree"]+=valid and len(set(got))==1
        trans=[]
        for i,a in enumerate(got[1:],1):
            x="correct_to_failure" if got[0]==y and a==FAIL else "failure_to_correct" if got[0]==FAIL and a==y else "other"
            counts[f"repeat{i}_{x}"]+=1
            trans.append(x)
        for key,cs in fields.items():
            g,f=key.split(".")
            vals=[p[cid].get("evidence",{}).get(g,{}).get(f) for _,_,_,p,_ in group]
            ok=all(state(x,x is not None)=="answer" for x in vals)
            cs["all_judgeable"]+=ok
            cs["changed"]+=ok and len({normalize(f,x) for x in vals})>1
        rows.append(dict(case_id=cid,truth=y,primary=got[0],repeat1=got[1],repeat2=got[2],
                         repeat1_transition=trans[0],repeat2_transition=trans[1]))
    return dict(n=len(c),seeds=[r[0]["config"]["seed"] for r in group],metrics=stat,**counts,
                all_valid_rate=rate(counts["all_valid"],len(c)),
                agreement_given_all_valid=rate(counts["all_valid_agree"],counts["all_valid"]),
                key_fields={k:{**s,"change_rate":rate(s["changed"],s["all_judgeable"])} for k,s in fields.items()}),rows


def historical(r, path):
    """Compare only an explicitly normalized same-split legacy per-exam export."""
    run,cohort,g,p,locked = r
    if not locked or run["split"] not in ("validation","test") or run["config"]["arm"]!="formal":
        raise ValueError("history needs a complete formal validation or test cache")
    previous=readl(path)
    idx={}
    for z in previous:
        if z.get("split")!=run["split"] or not isinstance(z.get("case_id"),str) or z["case_id"] in idx:
            raise ValueError("legacy records mix splits or have duplicate IDs")
        if z.get("truth") not in LABELS or z.get("prediction") not in (*LABELS,FAIL):
            raise ValueError("legacy predictions must already use the five legal codes or FAIL")
        idx[z["case_id"]]=z
    details,vals=[],[]
    for row in cohort:
        cid,y=row["case_id"],row["subtype"]
        old=idx.get(cid)
        if old is None:
            continue
        if old["truth"]!=y:
            raise ValueError("legacy/manifest truth mismatch on a common case")
        a,b=pred(g,p,cid),old["prediction"]
        vals.append((row["patient_id"],(y,a,b)))
        details.append(dict(case_id=cid,truth=y,v3=a,legacy=b,v3_correct=a==y,legacy_correct=b==y))
    if not vals:
        raise ValueError("no common exam IDs")
    def delta(v,k):
        a=classification([(y,a) for y,a,b in v])[k]
        b=classification([(y,b) for y,a,b in v])[k]
        return a-b if a is not None and b is not None else None
    return dict(common_n=len(vals),v3_n=len(cohort),legacy_n=len(previous),
                corrected=sum(x["v3_correct"] and not x["legacy_correct"] for x in details),
                new_errors=sum(x["legacy_correct"] and not x["v3_correct"] for x in details),
                accuracy_delta=delta([v for _,v in vals],"accuracy"),
                macro_f1_delta=delta([v for _,v in vals],"macro_f1"),
                paired_accuracy_ci95=patient_ci(vals,lambda x:delta(x,"accuracy"),counts=True),
                paired_macro_f1_ci95=patient_ci(vals,lambda x:delta(x,"macro_f1"),counts=True),
                warning="Normalize legacy labels/failures before use; not an isolated SFT effect."),details


def pct(x):
    return "NA" if x is None else f"{x:.2%}"


def overview(results,path):
    s=["# V3 formal evaluation","","Visual automatic measurements are weak report agreement, not frame truth.",""]
    for k,r in results.items():
        cl=r["classification"]
        s+=[f"## {k}",f"- Status: {'complete' if r['complete'] else 'incomplete / provisional'}; N={r['exams']}, patients={r['patients']}, missing={r['missing_n']}.",
            f"- Macro-F1 {pct(cl['macro_f1'])}; Accuracy {cl['correct']}/{r['exams']} ({pct(cl['accuracy'])}); strict {pct(cl['strict_success_rate'])}; Balanced Accuracy {pct(cl['balanced_accuracy'])}.",
            f"- Valid answers {cl['valid']}/{r['exams']}; conditional Accuracy {pct(cl['conditional_accuracy'])}."]
        for q,v in cl["patient_bootstrap"].items():
            c=v["ci95"]
            s.append(f"- {q} patient-clustered 95% CI: "+(f"{pct(c[0])} to {pct(c[1])}" if c else "NA")+f" ({v['valid']}/{v['total']} draws).")
        s+=["- Recall: "+"; ".join(f"{x} {z['true_positive']}/{z['support']}" for x,z in cl["per_class"].items()),
            "- Failures: "+str(r["failure_count"]),
            f"- Generation calls {r['generation_batch_seconds']:.2f}s; batch={r['batch_size']}; allocated peak MiB={r['peak_batch_allocated_mib'] or 'NA'}.",
            "- Evidence: see evidence_fields.csv; human image scores "+("supplied." if r["frame_blind_review"] is not None else "NA, no human review record.")+"\n"]
    s+=["## A–F completion","- A smoke / B validation / C test not reported above were not supplied.",
        "- D source and D2 control summaries are separate commands and do not enter formal denominators.",
        "- E requires a validated scorer/local annotation; S4 lesion masks and independent appraisal are not automated.",
        "- F these tables evaluate the supplied runs. Historical causal attribution is not supported by the internal test split."]
    path.write_text("\n".join(s)+"\n",encoding="utf-8")


def main(argv=None):
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="cmd",required=True)
    def data(p):
        p.add_argument("--manifest",type=Path,required=True)
        p.add_argument("--splits",type=Path,required=True)
        p.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("plan")
    p.add_argument("--candidate",type=Path,action="append",required=True)
    p.add_argument("--preselected",type=int)
    p.add_argument("--out",type=Path,required=True)
    s=sub.add_parser("select")
    data(s)
    s.add_argument("--plan",type=Path,required=True)
    s.add_argument("--validation-run",type=Path,action="append",required=True)
    r=sub.add_parser("report")
    data(r)
    for n in ("smoke-run","validation-run","test-run","frozen","image-review","private-review-key"):
        r.add_argument("--"+n,type=Path)
    r.add_argument("--allow-partial",action="store_true")
    r.add_argument("--blind-review-queue",action="store_true")
    c=sub.add_parser("compare")
    data(c)
    c.add_argument("--primary",type=Path,required=True)
    c.add_argument("--repeat",type=Path,action="append")
    c.add_argument("--direct",type=Path)
    h=sub.add_parser("history",help="matched case-level comparison with pre-normalized V1 or V2")
    data(h)
    h.add_argument("--current",type=Path,required=True)
    h.add_argument("--legacy",type=Path,required=True)
    a=cli.parse_args(argv)
    if a.cmd in ("select","plan"):
        out=safe_output(a.out)
        if out.exists():
            raise ValueError("refuse to overwrite a lock")
    if a.cmd=="plan":
        atomic(out,plan(a.candidate,a.preselected))
        return
    cohorts=load_cohorts(a.manifest,a.splits)
    d={"manifest_sha256":sha(a.manifest),"splits_sha256":sha(a.splits)}
    if a.cmd=="select":
        atomic(out,select(read_json(a.plan),a.validation_run,cohorts,d))
    elif a.cmd=="report":
        runs={"train":a.smoke_run,"validation":a.validation_run,"test":a.test_run}
        q={k:cache(v,cohorts,d,a.allow_partial) for k,v in runs.items() if v}
        if not q or any(g[0]["split"]!=k or g[0]["config"]["arm"]!="formal" for k,g in q.items()):
            cli.error("select one or more matching formal run paths")
        if bool(a.image_review)!=bool(a.private_review_key) or ((a.blind_review_queue or a.image_review) and "validation" not in q):
            cli.error("image review needs validation and a completed sheet needs its private key")
        if a.test_run:
            if not a.frozen:
                cli.error("test report requires the same selection/freeze file used by infer")
            frozen=read_json(a.frozen)
            test=q["test"][0]
            if test.get("test_freeze_sha256")!=sha(a.frozen) or test["config"]!=frozen["config"]:
                raise ValueError("test differs from frozen selection")
            if a.validation_run and (q["validation"][0]["config"]!=frozen["config"] or
                                     read_json(a.validation_run/"generation_lock.json")!=frozen["validation_generation"]):
                raise ValueError("supplied validation cache is not the one locked for test")
        out=new_output(a.out)
        res={k:report(out/k,v,blind=k=="validation" and a.blind_review_queue,
                      review=(a.image_review,a.private_review_key) if k=="validation" and a.image_review else None)
             for k,v in q.items()}
        overview(res,out/"summary.md")
    elif a.cmd=="history":
        current=cache(a.current,cohorts,d)
        summary,rows=historical(current,a.legacy)
        out=new_output(a.out)
        keys={r["case_id"]:secrets.token_hex(10) for r in rows}
        atomic(out/"pair_keys.private.json",keys)
        for row in rows:
            row["study_case"]=keys[row.pop("case_id")]
        atomic(out/"history.json",summary)
        write_csv(out/"paired.csv",rows)
    else:
        if not (a.repeat or a.direct):
            cli.error("provide two repeat runs or one matched direct control")
        first=cache(a.primary,cohorts,d)
        base=first[0]
        if base["split"]!="validation" or base["config"]["arm"]!="formal":
            raise ValueError("D2 primary must be full formal validation")
        res={}
        if a.repeat:
            res["stability"]=stability([first,*[cache(x,cohorts,d) for x in a.repeat]])
        if a.direct:
            control=cache(a.direct,cohorts,d)
            if control[0]["split"]!="validation" or control[0]["config"]["arm"]!="direct" or not match(
                    control[0]["config"],base["config"],("arm",)):
                raise ValueError("direct control changes more than its prompt arm")
            res["paired"]=paired(first[1],first,control)
        out=new_output(a.out)
        keys={x["case_id"]:secrets.token_hex(10) for x in first[1]}
        atomic(out/"pair_keys.private.json",keys)
        for k,(m,rows) in res.items():
            atomic(out/(k+".json"),m)
            for r in rows:
                r["study_case"]=keys[r.pop("case_id")]
            write_csv(out/(k+".csv"),rows)


if __name__=="__main__":
    main()
