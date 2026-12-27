#!/usr/bin/env python3
"""V3-Pilot train-only runner. Never updates parameters or accesses held-out records."""
from __future__ import annotations
import argparse,csv,fcntl,json, math, os, random, statistics, subprocess, tempfile
from collections import Counter
from pathlib import Path
import pilot_core as q
from pilot_hf import Backend, MODES
from run_cot_v1 import adapter_identity,atomic,base_identity,dependencies

HERE=Path(__file__).resolve().parent
PHASES=("generate","audit","score","report","all")

def load(p):
    return json.loads(p.read_text(encoding="utf-8"))
def readl(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s]
def writecsv(p,rows):
    if not rows:return
    tmp=tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",newline="",dir=p.parent,delete=False)
    try:
        with tmp as f:
            hdr=list(dict.fromkeys(k for r in rows for k in r))
            w=csv.DictWriter(f,hdr);w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
        Path(tmp.name).replace(p)
    finally:Path(tmp.name).unlink(missing_ok=True)

def check_config(out,config,phase):
    cfg=out/"run_config.json"
    if cfg.exists():
        if load(cfg)!=config:raise ValueError("Run directory configuration mismatch; use another output")
    else:
        if phase not in ("all","generate") or any(p.name!=".lock" for p in out.iterdir()):
            raise ValueError("No matching V3 candidate run exists")
        atomic(cfg,config)

def attempts(out,image_rows,seed,batch_size,backend):
    flat=[(i,r,j,q.seed_for(seed,r["case_id"],j))
          for i,r in enumerate(image_rows,1) for j in range(1,9)]
    records=[]
    for start in range(0,len(flat),batch_size):
        batch=flat[start:start+batch_size]
        existing=[];paths=[]
        for i,r,j,sd in batch:
            p=out/"raw"/f"{i:04d}"/f"{j:02d}.json"
            paths.append(p)
            key=(r["case_id"],j,sd)
            v=load(p) if p.is_file() else None
            if v is not None and (v["case_id"],v["ordinal"],v["seed"])!=key:
                raise ValueError("Candidate cache identity mismatch")
            existing.append(v)
        if None in existing:
            # Replay the same batch shape, preserving previously committed raw bytes.
            new=backend.generate([r for _,r,_,_ in batch],[sd for *_,sd in batch])
            for k,((i,r,j,sd),g,p) in enumerate(zip(batch,new,paths,strict=True)):
                if existing[k] is None:
                    existing[k]=dict(g,case_id=r["case_id"],ordinal=j,seed=sd)
                    atomic(p,existing[k])
                elif existing[k]["output_token_ids"]!=g["output_token_ids"]:
                    raise ValueError("Partial candidate replay changed raw tokens; cache was not overwritten")
        records.extend(existing)
        print(f"视觉候选：{len(records)}/{len(flat)}",flush=True)
    lock=out/"candidates_lock.json"
    fingerprint=q.digest(records)
    new=dict(digest=fingerprint,rows=len(records),attempts_per_exam=8)
    if lock.exists():
        if load(lock)!=new or q.digest(readl(out/"raw_candidates.jsonl"))!=fingerprint:
            raise ValueError("Previously frozen candidates were changed")
    else:
        atomic(out/"raw_candidates.jsonl",records,ndjson=True)
        atomic(lock,new)
    return records

def audited(out,rows,exclude_path=None):
    lock=load(out/"candidates_lock.json")
    records=readl(out/"raw_candidates.jsonl")
    if len(records)!=8*len(rows) or q.digest(records)!=lock["digest"]:
        raise ValueError("Candidates must be complete and immutable before joining report or pathology")
    cfg=out/"audit_lock.json"
    exclude=load(exclude_path) if exclude_path else {}
    if not isinstance(exclude,dict) or set(exclude)-{r["case_id"] for r in rows} or any(
        not isinstance(x,list) or any(not isinstance(k,str) or k not in
            {f"{g}.{f}" for g,fs in q.SUPERVISED.items() for f in fs} for k in x)
        for x in exclude.values()):
        raise ValueError("Invalid predeclared exclusion manifest")
    config=dict(candidates=lock["digest"],predeclared_exclusion_sha=q.digest(exclude),report_proxy=True)
    path=out/"audited.json"
    if cfg.exists():
        saved=load(cfg);built=load(path)
        if saved!=dict(config,digest=q.digest(built)):
            raise ValueError("Audit mask or reviewed audit artifact changed")
        return built
    built=[]
    for i,r in enumerate(rows):
        batch=records[i*8:(i+1)*8]
        c=r["case_id"]
        if [(x["case_id"],x["ordinal"]) for x in batch]!=[(c,j) for j in range(1,9)]:
            raise ValueError("Candidate case/ordinal mismatch")
        mask,excluded=q.mask_for(r)
        for field in exclude.get(c,[]):
            g,f=field.split(".");mask[g].pop(f,None);excluded[g][f]="predeclared_not_verifiable"
        _,_,g=q.evaluate_candidates(batch,mask)
        built.append(dict(case_id=c,patient_id=r["patient_id"],label=q.label(r),clinical=q.clinical(r),
                          mask=mask,excluded=excluded,candidates=batch,score_ordinals=[x["ordinal"] for x in g]))
    atomic(path,built)
    atomic(cfg,dict(config,digest=q.digest(built)))
    return built

def frozen_audit(out):
    v=load(out/"audited.json");a=load(out/"audit_lock.json");r=load(out/"candidates_lock.json")
    if a["digest"]!=q.digest(v) or a["candidates"]!=r["digest"]:
        raise ValueError("Invalid frozen supervision/cache state")
    return v,a["digest"]

def scores(out,built,image_rows,input_batch,sequence_batch,backend=None):
    audit_id=load(out/"audit_lock.json")["digest"]
    pairs=[]
    for i,c in enumerate(built,1):
        ords=c["score_ordinals"]
        if len(ords)<2:continue
        for ord in ords:
            record=c["candidates"][ord-1]
            inp=dict(images=image_rows[i-1],clinical=c["clinical"],verified=record["quality"]["verified"])
            pairs.append((i,ord,inp))
    all_scores={mode:{} for mode in MODES}
    for mode in MODES:
        for begin in range(0,len(pairs),input_batch):
            batch=pairs[begin:begin+input_batch]
            paths=[out/"scores"/mode/f"{i:04d}-{o:02d}.json" for i,o,_ in batch]
            keys=[q.digest(dict(audit=audit_id,mode=mode,input=inp,i=i,ordinal=o)) for i,o,inp in batch]
            vals=[load(p) if p.is_file() else None for p in paths]
            for v,k in zip(vals,keys,strict=True):
                if v is not None and v["cache_key"]!=k:
                    raise ValueError("Scores do not belong to frozen verified input")
            if None in vals:
                if backend is None:
                    raise ValueError("Missing frozen model scores; run score first")
                val=backend.score([x[2] for x in batch],mode,sequence_batch)
                for j,(r,p,k) in enumerate(zip(val,paths,keys,strict=True)):
                    if vals[j] is None:
                        vals[j]=dict(r,cache_key=k)
                        atomic(p,vals[j])
                    elif vals[j]["logp"]!=r["logp"]:
                        raise ValueError("Partial scoring replay differs; preserve existing score cache")
            for (i,o,_),v in zip(batch,vals,strict=True):
                if set(v["logp"])!=set(q.LABELS) or any(not math.isfinite(s) for s in v["logp"].values()):
                    raise ValueError("Invalid frozen score vector")
                all_scores[mode].setdefault(i,{})[o]=v
            print(f"{mode} 评分：{min(begin+input_batch,len(pairs))}/{len(pairs)}",flush=True)
    return all_scores

def proportion(n,d):
    return n/d if d else "NA"
def summarize_counts(entry):
    if not entry:return dict(mean="NA",median="NA",q1="NA",q3="NA")
    y=sorted(entry)
    def qtile(p):
        x=(len(y)-1)*p;lo=int(x);hi=min(lo+1,len(y)-1)
        return y[lo]+(y[hi]-y[lo])*(x-lo)
    return dict(mean=statistics.mean(y),median=statistics.median(y),q1=qtile(.25),q3=qtile(.75))
def status_name(a,b):
    return "AB" if a and b else "A_only" if a else "B_only" if b else "none"

def coverage(data):
    output=[];prev={}
    for n in (2,4,8):
        for g in ("ALL",*q.LABELS):
            cases=[r for r in data if r["attempts"]==n and (g=="ALL" or r["subtype"]==g)]
            for level in ("exam","patient"):
                flags={}
                for r in cases:
                    pid=r["case_id"] if level=="exam" else r["patient_id"]
                    a,b,b0=flags.get(pid,(False,False,False))
                    flags[pid]=(a or bool(r["selected_A"]), b or bool(r["selected_B"]), b0 or bool(r["B_before_deletion_filter"]))
                counts=Counter(status_name(a,b) for a,b,_ in flags.values())
                denom=len(flags)
                aa=counts["A_only"]+counts["AB"];bb=counts["B_only"]+counts["AB"]
                bb0=sum(x[2] for x in flags.values())
                covered={p for p,f in flags.items() if any(f[:2])}
                new=covered-prev.get((g,level),set())
                prev[(g,level)]=covered
                member=dict(attempts=n,subtype=g,level=level,n=denom,
                            only_A=counts["A_only"],only_B=counts["B_only"],both=counts["AB"],
                            neither=counts["none"],A_n=aa,A_rate=proportion(aa,denom),
                            B_n=bb,B_rate=proportion(bb,denom),B_before_filter_n=bb0,
                            B_before_filter_rate=proportion(bb0,denom),any_n=len(covered),
                            any_rate=proportion(len(covered),denom),new_any_since_previous=len(new))
                assert sum(counts.values())==denom
                if level=="exam":
                    for v in "VKHG":
                        member.update({f"{v}_{k}":x for k,x in summarize_counts([r[v] for r in cases]).items()})
                    for label,flt in (("K0",lambda r:r["K"]==0),("K1",lambda r:r["K"]==1),("K2plus",lambda r:r["K"]>=2),
                                      ("H2plus",lambda r:r["H"]>=2),("G2plus",lambda r:r["G"]>=2)):
                        member[label+"_n"]=sum(flt(r) for r in cases);member[label+"_rate"]=proportion(member[label+"_n"],denom)
                    for k,b in (("A","K"),("B","G"),("B_before_deletion_filter","G")):
                        cnt=sum(r[k+"_effective_pairs"] for r in cases)
                        den=sum(math.comb(r[b],2) for r in cases)
                        member.update({k+"_combo_n":cnt,k+"_combo_den":den,k+"_combo_rate":proportion(cnt,den)})
                output.append(member)
    total={(r["attempts"],r["level"]):r for r in output if r["subtype"]=="ALL"}
    for r in output:
        d=total[(r["attempts"],r["level"])]
        r["share_of_all_any_covered"]=proportion(r["any_n"],d["any_n"])
        r["share_of_population"]=proportion(r["n"],d["n"])
    return output

def blind_sample(pairs,built,seed,out):
    rng=random.Random(seed+333)
    blind=[];keys=[]
    for kind in ("A","B"):
        pool=[r for r in pairs if r["kind"]==kind and r["attempts"]==8 and r["selected"]]
        rng.shuffle(pool)
        chosen=[];patients=set()
        def extend(eligible,target):
            start=len(chosen)
            for p in eligible:
                pid=built[p["exam_pos"]-1]["patient_id"]
                if len(chosen)-start>=target or len(chosen)>=30:break
                if pid in patients:continue
                chosen.append(p);patients.add(pid)
        for y in q.LABELS:
            extend([p for p in pool if built[p["exam_pos"]-1]["label"]==y],5)
        extend(pool,30-len(chosen))
        for j,p in enumerate(chosen,1):
            c=built[p["exam_pos"]-1]
            a,b=p["chosen"],p["rejected"]
            flip=rng.randrange(2)
            if flip:a,b=b,a
            def desc(n):
                r=c["candidates"][n-1]
                return r["visual"] if kind=="A" else r["quality"]["verified"]
            review_id=f"{kind}{j:03d}"
            blind.append(dict(review_id=review_id,kind=kind,image_handle=f"exam-{p['exam_pos']:04d}",
                              left=desc(a),right=desc(b),verdict=None))
            keys.append(dict(review_id=review_id,image_handle=f"exam-{p['exam_pos']:04d}",case_id=c["case_id"],
                             orientation="right" if flip else "left",candidate_left=a,candidate_right=b))
    atomic(out/"review_blind.jsonl",blind,ndjson=True)
    atomic(out/"review_private_key.jsonl",keys,ndjson=True)
    return dict(Counter(r["kind"] for r in blind))

def combined_report(out,built,all_scores,seed,smoke):
    audited_pairs=[];rs=[];diagnostics=[];every_candidate=[]
    for i,c in enumerate(built,1):
        truth=c["label"]
        s={m:all_scores[m].get(i,{}) for m in MODES}
        originals=[dict(r,patient_id=c["patient_id"]) for r in c["candidates"]]
        every_candidate.extend(originals)
        for n in (2,4,8):
            rr=[dict(r) for r in originals[:n]]
            K,H,G=q.evaluate_candidates(rr,c["mask"])
            V=sum(r["status"]=="valid" for r in rr)
            assert 0<=len(G)<=len(H)<=len(K)<=V<=n
            ap=q.a_pairs(K);bp=q.b_pairs(G,s["S1"],truth)
            threshold=[p for p in bp if p["meets_delta"]]
            filtered=[p for p in threshold if not p["deletion_only"]]
            ca=dict(case_id=c["case_id"],patient_id=c["patient_id"],subtype=truth,attempts=n,V=V,K=len(K),H=len(H),G=len(G),
                    selected_A=ap[0]["chosen"] if ap else None,selected_A_rejected=ap[0]["rejected"] if ap else None,
                    selected_B=filtered[0]["chosen"] if filtered else None,selected_B_rejected=filtered[0]["rejected"] if filtered else None,
                    B_before_deletion_filter=bool(threshold),A_effective_pairs=len(ap),B_effective_pairs=len(filtered),
                    B_before_deletion_filter_effective_pairs=len(threshold),max_b_delta=bp[0]["delta"] if bp else None)
            if not V:reason="generation_failed"
            elif len(K)<2:reason="semantically_repeated"
            elif any(not m for m in c["mask"].values()):reason="insufficient_report_supervision"
            elif not H:reason="all_ineligible_or_need_manual_review"
            elif len(H)==len(K):reason="all_eligible"
            else:reason="mixed_quality"
            ca["A_unpaired_reason"]=None if ap else reason
            ca["B_unpaired_reason"]=(None if filtered else reason if len(H)<2 else
                "verified_scoring_input_identical" if len(G)<2 else "score_delta_too_small" if not threshold else "deletion_only")
            rs.append(ca)
            def audit_pair(kind,p,selected):
                audit=dict(p,kind=kind,selected=selected,attempts=n,exam_pos=i,case_id=c["case_id"],
                           fixed_mask=c["mask"],masked_out=c["excluded"],reason=(
                           "selected" if selected else "eligible_not_selected"))
                by={r["ordinal"]:r for r in rr};o=(p["chosen"],p["rejected"])
                audit["candidate_details"]={j:dict(quality=by[j]["quality"],scores={
                    m:s[m].get(j) for m in MODES}) for j in o}
                if kind=="B" and not selected:
                    audit["reason"]="score_delta_too_small" if not p["meets_delta"] else "deletion_only" if p["deletion_only"] else "eligible_not_selected"
                audited_pairs.append(audit)
            # Every enumerated combination is traceable, including rejected A combinations.
            valid_A={frozenset((x["chosen"],x["rejected"])):x for x in ap}
            from itertools import combinations
            for x,y in combinations(K,2):
                key=frozenset((x["ordinal"],y["ordinal"]))
                if key in valid_A:
                    p=valid_A[key];audit_pair("A",p,p is ap[0])
                else:
                    audited_pairs.append(dict(kind="A",selected=False,attempts=n,exam_pos=i,case_id=c["case_id"],
                        fixed_mask=c["mask"],masked_out=c["excluded"],candidate_ordinals=[x["ordinal"],y["ordinal"]],
                        candidate_details={z["ordinal"]:z["quality"] for z in (x,y)},
                        reason="no_supported_quality_preference"))
            for p in bp:audit_pair("B",p,bool(filtered and p is filtered[0]))
            for m in MODES:
                active={g["ordinal"]:s[m][g["ordinal"]] for g in G if g["ordinal"] in s[m]}
                if len(G)>=2 and len(active)!=len(G):
                    raise ValueError("Scoring condition missing unique verified candidates")
                probs=[math.exp(v["logp"][truth]) for v in active.values()]
                mm=q.b_pairs(G,s[m],truth)
                mm_eligible=[p for p in mm if p["meets_delta"] and not p["deletion_only"]]
                pairs_common=non_ties=agree=0
                for x,y in combinations(active,2):
                    v=active[x]["logp"][truth]-active[y]["logp"][truth]
                    w=s["S1"][x]["logp"][truth]-s["S1"][y]["logp"][truth]
                    pairs_common+=1
                    if v!=0 and w!=0:non_ties+=1;agree+=(v>0)==(w>0)
                diagnostics.append(dict(attempts=n,subtype=truth,case_id=c["case_id"],patient_id=c["patient_id"],mode=m,
                    scored=len(probs),mean_true_prob=statistics.mean(probs) if probs else None,
                    true_prob_distribution=summarize_counts(probs),saturated_n=sum(p>=.99 for p in probs),saturated_threshold=.99,
                    max_delta=mm[0]["delta"] if mm else None,n_combo=len(mm),
                    n_effective=len(mm_eligible),n_before_deletion=sum(p["meets_delta"] for p in mm),
                    n_delete_only_thresholded=sum(p["meets_delta"] and p["deletion_only"] for p in mm),
                    common_order_pairs=pairs_common,ordered_non_ties=non_ties,agree_S1=agree))
    atomic(out/"candidates.jsonl",every_candidate,ndjson=True)
    atomic(out/"pair_audit.jsonl",audited_pairs,ndjson=True)
    writecsv(out/"case_summary.csv",rs)
    cv=coverage(rs);writecsv(out/"coverage.csv",cv)
    unpaired=[]
    for n in (2,4,8):
        for subtype in ("ALL",*q.LABELS):
            rr=[r for r in rs if r["attempts"]==n and (subtype=="ALL" or r["subtype"]==subtype)]
            for kind in ("A","B"):
                cnt=Counter(r[f"{kind}_unpaired_reason"] or "selected" for r in rr)
                for reason,reported in sorted(cnt.items()):
                    unpaired.append(dict(attempts=n,subtype=subtype,kind=kind,reason=reason,count=reported,total_cases=len(rr)))
    writecsv(out/"unpaired_reasons.csv",unpaired)
    atomic(out/"scorer_diagnostics.jsonl",diagnostics,ndjson=True)
    diag=[]
    for n in (2,4,8):
        for t in ("ALL",*q.LABELS):
            for m in MODES:
                rr=[r for r in diagnostics if r["attempts"]==n and r["mode"]==m and (t=="ALL" or t==r["subtype"])]
                st=dict(attempts=n,subtype=t,mode=m,n_cases=len(rr),scored_cases=sum(x["scored"]>0 for x in rr),
                    scored_candidates=sum(x["scored"] for x in rr),saturated_candidates=sum(x["saturated_n"] for x in rr),
                    ordering_agreement_n=sum(x["agree_S1"] for x in rr),ordering_agreement_den=sum(x["ordered_non_ties"] for x in rr),
                    cases_with_B=sum(x["n_effective"]>0 for x in rr),
                    deletion_only_n=sum(x["n_delete_only_thresholded"] for x in rr),
                    deletion_only_den=sum(x["n_before_deletion"] for x in rr))
                st["ordering_agreement_rate"]=proportion(st["ordering_agreement_n"],st["ordering_agreement_den"])
                st["saturation_rate"]=proportion(st["saturated_candidates"],st["scored_candidates"])
                st["coverage_rate"]=proportion(st["cases_with_B"],st["n_cases"])
                st["deletion_only_rate"]=proportion(st["deletion_only_n"],st["deletion_only_den"])
                st.update({"max_delta_"+k:v for k,v in summarize_counts([x["max_delta"] for x in rr if x["max_delta"] is not None]).items()})
                st.update({"case_mean_true_prob_"+k:v for k,v in summarize_counts([x["mean_true_prob"] for x in rr if x["mean_true_prob"] is not None]).items()})
                diag.append(st)
    writecsv(out/"scorer_summary.csv",diag)
    counts=blind_sample(audited_pairs,built,seed,out)
    if smoke:
        lines=["# 小样本调试，不据此决定训练","", "以下产物只验证执行链路，不能外推全体。"]
    else:
        lines=["# 暂不启动 DPO：等待独立盲审", "", "本阶段只评估自动配对可用性，不把报告代理或分类打分当成图像真值。"]
    for r in cv:
        if r["level"]=="patient":
            lines.append(f"- {r['attempts']} 份 · {r['subtype']}：A {r['A_n']}/{r['n']}，B {r['B_n']}/{r['n']}（过滤前 {r['B_before_filter_n']}），"
                         f"任一 {r['any_n']}/{r['n']}，较前一采样预算新增 {r['new_any_since_previous']} 人。")
    lines+=["",f"盲审候选数：A {counts.get('A',0)}，B {counts.get('B',0)}。尚无独立图像盲审结论。"]
    # Atomic text; no fabricated results on an unexecuted experiment.
    p=out/"decision.md"
    tmp=tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=out,delete=False)
    with tmp as f:f.write("\n".join(lines)+"\n");f.flush();os.fsync(f.fileno())
    Path(tmp.name).replace(p)

def run(out,phase,config,images,private_loader,backend,exclude_path=None):
    out.mkdir(parents=True,exist_ok=True)
    with (out/".lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_config(out,config,phase)
        if phase in ("generate","all"):attempts(out,images,config["seed"],config["generation_batch_size"],backend)
        if phase in ("audit","all"):
            if not (out/"candidates_lock.json").is_file():raise ValueError("Candidate lock required before reading training reports/labels")
            lk_meta=load(out/"candidates_lock.json")
            all_candidate_records=readl(out/"raw_candidates.jsonl")
            if len(all_candidate_records)!=8*len(images) or q.digest(all_candidate_records)!=lk_meta["digest"]:
                raise ValueError("Candidate integrity must pass before joining training reports/labels")
            audited(out,private_loader(),exclude_path)
        if phase in ("score","report","all"):
            built,_=frozen_audit(out)
            all_scores=scores(out,built,images,config["score_candidate_batch_size"],config["score_sequence_batch_size"],
                             backend if phase in ("score","all") else None)
            if phase in ("all","report"):
                combined_report(out,built,all_scores,config["seed"],config["smoke"])

def pos(s):
    i=int(s)
    if i<1:raise argparse.ArgumentTypeError("must be positive")
    return i
def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=PHASES,default="all")
    for k in ("manifest","splits","model-dir","adapter","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--reference-manifest",type=Path)
    p.add_argument("--mask-exclusions",type=Path)
    p.add_argument("--limit",type=pos,help="Smoke subset only; no formal pilot conclusions")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--generation-batch-size",type=pos,required=True)
    p.add_argument("--score-candidate-batch-size",type=pos,default=4)
    p.add_argument("--score-sequence-batch-size",type=pos,required=True)
    return p.parse_args(argv)
def main(argv=None):
    a=cli(argv)
    import torch
    ids=q.train_ids(a.splits)
    source=q.verified_source(a.manifest,a.splits,a.adapter,a.reference_manifest,ids)
    base=base_identity(a.model_dir);adapter=adapter_identity(a.adapter)
    train=load(a.adapter/"v1_training_identity.json")
    if train["model"]!=base:
        raise ValueError("The base snapshot must match V1 training provenance")
    selected=ids if a.limit is None else ids[:a.limit]
    membership=q.selected_csv(a.manifest,ids,("case_id","patient_id"))
    patient_set={r["patient_id"] for r in membership}
    if "" in patient_set or len(patient_set)!=230:
        raise ValueError("Training patient metadata does not match 230 audited patient IDs")
    images=q.selected_csv(a.manifest,selected,q.IMAGE_KEYS)
    def private_data():
        rows=q.selected_csv(a.manifest,selected)
        if a.limit is None:q.verify_full_train(rows)
        return rows
    if a.phase in ("generate","score","all") and (
            not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError("Frozen real-model execution requires BF16 CUDA. CPU fake/tiny acceptance is in test_pilot.py")
    existing=load(a.out/"run_config.json") if (a.out/"run_config.json").is_file() else None
    config=dict(protocol="qwen-v3-train-only-pilot-v1",source=source,splits_sha256=q.sha(a.splits),
                base=base,adapter=adapter,ids=selected,commit=subprocess.check_output(
                    ["git","rev-parse","HEAD"],cwd=HERE,text=True).strip(),
                sources={p.name:q.sha(p) for p in HERE.glob("pilot_*.py")}|{"run_pilot.py":q.sha(HERE/"run_pilot.py")},
                dependencies=existing["dependencies"] if existing and a.phase in ("audit","report") else dependencies(),
                seed=a.seed,generation_batch_size=a.generation_batch_size,
                score_candidate_batch_size=a.score_candidate_batch_size,score_sequence_batch_size=a.score_sequence_batch_size,
                smoke=a.limit is not None,cap=1024,attempts=8,enable_thinking=False,
                temperature=.8,top_p=.95,top_k=20,visual_prompt=q.VISUAL_PROMPT,score_prompt=q.SCORE_PROMPT,
                gpu=torch.cuda.get_device_name() if a.phase in ("generate","score","all") else existing.get("gpu") if existing else None)
    backend=Backend(a.model_dir,a.adapter)
    run(a.out,a.phase,config,images,private_data,backend,a.mask_exclusions)
    print(a.out,flush=True)

if __name__=="__main__":main()
