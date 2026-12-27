#!/usr/bin/env python3
"""Offline V3 format recheck: frozen raw generations + original report masks."""
from __future__ import annotations
import argparse,json,math
from collections import Counter
from pathlib import Path
import pilot_core as q
from run_pilot import atomic, readl

def recheck(raw_path,audited_path,out):
    raw=readl(raw_path)
    audited=json.loads(audited_path.read_text(encoding="utf-8"))
    if not audited or len(raw)!=8*len(audited):
        raise ValueError("Expected eight original locked attempts per audited case")
    source_lock=raw_path.with_name("candidates_lock.json")
    audit_lock=audited_path.with_name("audit_lock.json")
    if source_lock.exists():
        lock=json.loads(source_lock.read_text(encoding="utf-8"))
        if lock["digest"]!=q.digest(raw) or lock["rows"]!=len(raw):
            raise ValueError("Original raw data does not match its lock")
    if audit_lock.exists():
        lock=json.loads(audit_lock.read_text(encoding="utf-8"))
        if lock["digest"]!=q.digest(audited) or lock["candidates"]!=q.digest(raw):
            raise ValueError("Original audited mask artifact does not match its lock")
    if len({r["case_id"] for r in audited})!=len(audited):
        raise ValueError("Duplicate audited case")
    before=Counter(r["status"] for r in raw)
    after=Counter()
    prefixes=[]
    rechecked=[]
    for i,record in enumerate(audited,1):
        case=record["case_id"]
        rows=raw[(i-1)*8:i*8]
        if [(r["case_id"],r["ordinal"]) for r in rows]!=[(case,j) for j in range(1,9)]:
            raise ValueError("Raw case/ordinal order does not match frozen masks")
        parsed=[]
        for r in rows:
            status,visual=q.parse_visual(r["raw_generation"],r["finish_reason"])
            new=dict(r,original_status=r["status"],status=status,visual=visual)
            parsed.append(new);after[status]+=1
        rechecked+=parsed
        for n in (2,4,8):
            inp=[dict(r) for r in parsed[:n]]
            k,h,g=q.evaluate_candidates(inp,record["mask"])
            v=sum(r["status"]=="valid" for r in inp)
            assert 0<=len(g)<=len(h)<=len(k)<=v<=n
            a=q.a_pairs(k)
            prefixes.append(dict(case_order=i,attempts=n,V=v,K=len(k),H=len(h),G=len(g),
                                 A_supported_pairs=len(a),A_available=bool(a),
                                 B_input_combinations_unscored=math.comb(len(g),2),B_possible_to_score=len(g)>=2))
    stats=[]
    for n in (2,4,8):
        items=[r for r in prefixes if r["attempts"]==n]
        stats.append(dict(attempts=n,exams=len(items),V_sum=sum(r["V"] for r in items),
                          K_sum=sum(r["K"] for r in items),H_sum=sum(r["H"] for r in items),
                          G_sum=sum(r["G"] for r in items),A_available_exams=sum(r["A_available"] for r in items),
                          B_possible_to_score_exams=sum(r["B_possible_to_score"] for r in items),
                          B_input_combinations_unscored=sum(r["B_input_combinations_unscored"] for r in items)))
    summary=dict(raw_sha256=q.sha(raw_path),audited_sha256=q.sha(audited_path),
                 raw_lock_verified=source_lock.exists(),audit_lock_verified=audit_lock.exists(),
                 before=dict(before),after=dict(after),prefixes=stats,cases=prefixes,
                 B_state="not_scored; only distinct verified inputs counted")
    out.mkdir(parents=True,exist_ok=False)
    atomic(out/"reparsed_candidates.jsonl",rechecked,ndjson=True)
    atomic(out/"format_recheck_summary.json",summary)
    return summary

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","audited","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args(argv)
    result=recheck(a.raw,a.audited,a.out)
    print(json.dumps({k:v for k,v in result.items() if k!="cases"},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
