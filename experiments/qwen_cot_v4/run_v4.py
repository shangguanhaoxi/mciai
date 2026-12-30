#!/usr/bin/env python3
"""Isolated MCIAI V4 online generated-rationale context experiment."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"qwen_cot_v3"))
from data_v3 import COUNTS, LABELS, balanced_smoke, input_row, load_cohorts, read_review, sha
from evaluate_v3 import score
from generation import DEFAULT_PRESENCE, SAMPLE, loop_config
from run_cot_v1 import atomic, dependencies
from run_v3 import (base_signature, code_identity as inherited_identity, data_identity, digest,
                    exclusions, initialize_run, invalid_input, load_gpu, lock_outputs,
                    locked_directory, positive, read_json, readl, safe_output)

PROMPT=HERE/"MCIAI_V4_visible_zh.txt"
VERSION="qwen_cot_v4_online_visible_v1"
MODES=("generated","empty","empty-matched-tags")
INK="visible-cot"


def code_identity():
    return dict(inherited=inherited_identity(),files={p.name:sha(p) for p in sorted(HERE.glob("*.py"))})


def common_identity(a):
    return dict(version=VERSION,data=data_identity(a),base=base_signature(a.model_dir),
                prompt_sha256=sha(PROMPT),enable_thinking=False, deps=dependencies())


def emit(out,event,name="progress.json"):
    atomic(out/name,event)
    print(json.dumps(event,ensure_ascii=False),flush=True)


def train(a,rows,blocked):
    import torch
    from transformers import set_seed
    from runtime_v3 import lora_model, supervised_loss
    from runtime_v4 import build_target, classify_conflict, collate, generate_reasons, ref_prefix
    review=read_review(a.reviewed_train,{r["case_id"] for r in rows})
    cohort=balanced_smoke(rows) if a.smoke else rows
    bad=sum(r["case_id"] in blocked for r in cohort)
    if bad:
        raise ValueError(f"{bad} training examples failed input screening; stop rather than silently drop")
    if not math.isfinite(a.lr) or a.lr<=0 or not 0<=a.dropout<1:
        raise ValueError("invalid optimizer parameters")
    out=safe_output(a.out)
    with locked_directory(out):
        if any(p.name!=".lock" for p in out.iterdir()):
            raise ValueError("training requires a fresh output directory")
        set_seed(a.seed)
        p,base=load_gpu(a.model_dir)
        model,names,targets=lora_model(base,rank=a.rank,alpha=a.alpha,dropout=a.dropout)
        params=[x for x in model.parameters() if x.requires_grad]
        device=model.get_input_embeddings().weight.device
        optimizer=torch.optim.AdamW(params,lr=a.lr)
        t=p.tokenizer
        prompt=PROMPT.read_text()
        info=dict(**common_identity(a),code=code_identity(),mode=a.mode,smoke=a.smoke,
                  train_exams=len(cohort),case_ids=[r["case_id"] for r in cohort],
                  sampling=SAMPLE,presence_penalty=a.presence_penalty,training_views_per_exam=1,
                  rationale_refresh="current_weight_for_each_optimizer_update",
                  hyperparameters={k:getattr(a,k) for k in ("rank","alpha","dropout","lr","seed","max_length",
                                                         "max_reason_tokens","epochs","microbatch","grad_accum")},
                  reviewed_sha256=sha(a.reviewed_train) if a.reviewed_train else None,
                  trainable_names=names,targets=targets)
        atomic(out/"train_config.json",info)
        (out/"audit_batches").mkdir()
        log=[]
        step=0
        for epoch in range(1,a.epochs+1):
            rng=torch.Generator().manual_seed(a.seed+epoch-1)
            order=torch.randperm(len(cohort),generator=rng).tolist()
            per_class={k:Counter() for k in LABELS}
            model.train()
            for start in range(0,len(order),a.microbatch*a.grad_accum):
                update=order[start:start+a.microbatch*a.grad_accum]
                optimizer.zero_grad(set_to_none=True)
                for m in range(0,len(update),a.microbatch):
                    subset=[cohort[i] for i in update[m:m+a.microbatch]]
                    packed=[ref_prefix(p,r,prompt,a.max_length,review.get(r["case_id"],{})) for r in subset]
                    attempts=[[] for _ in subset]
                    if a.mode=="generated":
                        for retry in (0,1):
                            ids=[i for i,x in enumerate(packed) if x[3]>0 and
                                 (not attempts[i] or not attempts[i][-1]["body_ids"])]
                            if not ids:
                                break
                            def on_decode(event):
                                emit(out,dict(epoch=epoch,generation_step=step,microbatch=start+m,
                                              attempt=retry+1,**event),"decode_progress.json")
                            records=generate_reasons(model,p,[packed[i][1] for i in ids],
                                    [min(a.max_reason_tokens,packed[i][3]) for i in ids],
                                    a.presence_penalty,progress=on_decode)
                            for i,obj in zip(ids,records,strict=True):
                                attempts[i].append(obj)
                    items,audits=[],[]
                    for r,pack,history in zip(subset,packed,attempts,strict=True):
                        lead,prefix,groups,cap=pack
                        chosen=history[-1] if history else {}
                        body_ids=chosen.get("body_ids",[])
                        success=bool(body_ids)
                        item,audit=build_target(t,prefix,[-1]*lead["input_ids"].numel()+groups,r["subtype"],body_ids,
                                               supervise_tags=success or a.mode=="empty-matched-tags",max_length=a.max_length)
                        if not item["input_ids"][:lead["input_ids"].numel()].equal(lead["input_ids"]):
                            raise AssertionError("the exact inference prompt token prefix was modified")
                        context_text=t.decode(body_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                        if context_text!=chosen.get("body",""):
                            raise AssertionError("generated rationale was not copied exactly")
                        conflict=classify_conflict(context_text,r["subtype"])
                        fallback=a.mode=="generated" and not success
                        audits.append(dict(case_id=r["case_id"],label=r["subtype"],generation_step=step,
                            epoch=epoch,attempts=history,reason_token_count=len(body_ids),fallback=fallback,
                            finish_reason=chosen.get("finish_reason","no_reason_budget" if fallback else "empty_control"),
                            prompt_tokens=lead["input_ids"].numel(),prompt_prefix_verified=True,
                            prompt_token_prefix_sha256=digest(lead["input_ids"].tolist()),
                            explicit_reason_truth_conflict=conflict,**audit))
                        c=per_class[r["subtype"]]
                        c.update(dict(expected=1,answer_supervised=1,eos_supervised=audit["supervised_eos"],
                                      generated=int(success),retried=int(len(history)>1),fallback=int(fallback),
                                      explicit_conclusion_conflict=int(conflict is True),reason_tokens=len(body_ids)))
                        items.append(item)
                    gpu=lambda b:{k:x.to(device) for k,x in b.items()}
                    if epoch==1 and start==0 and m==0:
                        # Isolate classification gradient on a single row, then
                        # use the normal multi-group loss for the actual update.
                        audit_item=dict(items[0])
                        audit_item["labels"]=audit_item["labels"].masked_fill(audit_item["groups"]!=3,-100)
                        cl,_=supervised_loss(model,gpu(collate([audit_item],t.pad_token_id)))
                        grads=torch.autograd.grad(cl,params,allow_unused=True)
                        if (not all(g is None or bool(torch.isfinite(g).all()) for g in grads)
                                or not any(g is not None and bool(g.ne(0).any()) for g in grads)):
                            raise RuntimeError("classification-only LoRA gradient not finite and nonzero")
                        del cl,grads
                        atomic(out/"gradient_audit.json",dict(classification_only_finite_nonzero=True))
                    batch=gpu(collate(items,t.pad_token_id))
                    loss,stats=supervised_loss(model,batch)
                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError("non-finite V4 loss")
                    (loss*len(subset)/len(update)).backward()
                    atomic(out/"audit_batches"/f"e{epoch:02d}_{start+m:04d}.json",audits)
                    emit(out,dict(epoch=epoch,epochs=a.epochs,samples_done=start+m+len(subset),
                         samples_total=len(order),generation_step=step,loss=float(loss.detach()),stages=stats))
                torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                optimizer.step()
                step+=1
            if sum(v["answer_supervised"] for v in per_class.values())!=len(cohort) or sum(
                    v["eos_supervised"] for v in per_class.values())!=len(cohort):
                raise RuntimeError("a train exam missed class or EOS supervision")
            log.append(dict(epoch=epoch,optimizer_steps=step,subtypes=per_class))
            atomic(out/"training_summary.json",log)
            tmp=out/f"checkpoint-{epoch:02d}.partial"
            model.save_pretrained(tmp)
            atomic(tmp/"v4_training_identity.json",dict(**info,epoch=epoch,optimizer_steps=step))
            tmp.rename(out/f"checkpoint-{epoch:02d}")
        total_generated=sum(sum(x["generated"] for x in z["subtypes"].values()) for z in log)
        if a.mode=="generated" and not total_generated:
            raise RuntimeError("zero generated training contexts; inspect failure audit before scaling")


def infer_identity(a):
    base=common_identity(a)
    p=a.adapter/"v4_training_identity.json"
    meta=read_json(p)
    if any(meta.get(k)!=base[k] for k in ("version","data","base","prompt_sha256","enable_thinking")):
        raise ValueError("not a compatible V4 checkpoint")
    if (meta.get("mode") not in MODES or meta.get("training_views_per_exam")!=1 or
        (meta.get("smoke") and a.split!="train")):
        raise ValueError("invalid V4 checkpoint provenance for split")
    return dict(**base,code=code_identity(),mode=meta["mode"],adapter={
            x:sha(a.adapter/x) for x in ("v4_training_identity.json","adapter_config.json","adapter_model.safetensors")},
            batch_size=a.batch_size,max_prompt=a.max_prompt,max_new_tokens=a.max_new_tokens,
            seed=a.seed,decoding=dict(do_sample=False) if a.greedy else SAMPLE,
            presence_penalty=a.presence_penalty,loop=loop_config({}))


def inference(a,rows,blocked):
    from transformers import set_seed
    from runtime_v3 import generate_batch
    from runtime_v4 import prompt_item, classify_conflict
    cfg=infer_identity(a)
    if a.split=="test":
        lock=read_json(a.frozen)
        if (lock.get("version")!=VERSION or lock.get("config")!=cfg
                or lock.get("validation",{}).get("records")!=COUNTS["validation"][0]):
            raise ValueError("test needs exactly the locked V4 validation configuration")
    cohort=balanced_smoke(rows) if a.split=="train" else rows
    out=safe_output(a.out)
    with locked_directory(out):
        initialize_run(out,dict(split=a.split,config=cfg,case_ids=[r["case_id"] for r in cohort],
                               freeze_sha256=sha(a.frozen) if a.frozen else None))
        prompt=PROMPT.read_text()
        (out/"batches").mkdir(exist_ok=True)
        records=[]
        p=model=None
        for start in range(0,len(cohort),a.batch_size):
            batch=cohort[start:start+a.batch_size]
            index=start//a.batch_size
            file=out/"batches"/f"{index:04d}.json"
            if file.exists():
                saved=read_json(file)
                if [r["case_id"] for r in batch]!=[r["case_id"] for r in saved]:
                    raise ValueError("mismatched resume batch")
            else:
                saved=[]; items=[]; valid=[]
                for row in batch:
                    cid=row["case_id"]
                    rec=dict(case_id=cid,condition=INK,split=a.split,batch_index=index+1)
                    saved.append(rec)
                    if cid in blocked:
                        rec.update(invalid_input("input_quarantine",INK,blocked[cid]))
                        continue
                    if model is None:
                        p,model=load_gpu(a.model_dir,adapter=a.adapter)
                    inp=prompt_item(p,input_row(row),prompt)
                    if inp["input_ids"].numel()>a.max_prompt:
                        rec.update(invalid_input("prompt_limit",INK))
                        continue
                    rec.update(prompt_token_prefix_sha256=digest(inp["input_ids"].tolist()),prompt_prefix_verified=True)
                    items.append((inp,False)); valid.append(rec)
                if items:
                    set_seed((a.seed+index)%2**32)
                    result=generate_batch(model,p,items,arm=INK,cap=a.max_new_tokens,penalty=a.presence_penalty,
                            loop_cfg=cfg["loop"],greedy=a.greedy,
                            progress=lambda e:emit(out,dict(split=a.split,batch=index+1,completed=start,total=len(cohort),**e),
                                                   "decode_progress.json"))
                    for rec,gen in zip(valid,result,strict=True):
                        rec.update(gen)
                atomic(file,saved)
            records.extend(saved)
            emit(out,dict(split=a.split,batch=index+1,completed=len(records),total=len(cohort)))
        gen,parsed=lock_outputs(out,records)
        metrics,audits=score(cohort,gen,parsed,arm=INK)
        truth={r["case_id"]:r["subtype"] for r in cohort}
        failures=[]; derived=[]; acct=Counter()
        for rec in parsed:
            cid=rec["case_id"]; label=truth[cid]
            prediction=rec["answer"] if rec["answer_ok"] else None
            conclusion=rec["differential_reasoning"] or ""
            derived.append(dict(case_id=cid,label=label,prediction=prediction,
                reason_truth_conflict=classify_conflict(conclusion,label),
                reason_prediction_conflict=classify_conflict(conclusion,prediction) if prediction else None))
            if not rec["protocol_ok"]:
                failures.append(dict(case_id=cid,label=label,prediction=prediction,
                                     status=rec["status"],stop_stage=rec["stop_stage"]))
            if label in ("BCA","MEC"):
                acct[f"{label}_exams"]+=1
                acct[f"{label}_to_PA"]+=int(prediction=="PA")
        metrics.update(arm=INK,split=a.split,v4_mode=cfg["mode"],native_thinking=False,minority_to_pa=acct)
        atomic(out/"audit.jsonl",audits,ndjson=True)
        atomic(out/"diagnostic_consistency.jsonl",derived,ndjson=True)
        atomic(out/"protocol_failures.jsonl",failures,ndjson=True)
        atomic(out/"metrics.json",metrics)


def freeze(a):
    v=a.validation_run
    run=read_json(v/"run.json"); cfg=run["config"]
    gen,parsed=[readl(v/n) for n in ("generations.jsonl","parsed.jsonl")]
    locked=read_json(v/"generation_lock.json"); metrics=read_json(v/"metrics.json")
    ids=run.get("case_ids",[])
    n=COUNTS["validation"][0]
    if (run.get("split")!="validation" or run.get("freeze_sha256") is not None or cfg.get("version")!=VERSION
            or cfg.get("enable_thinking") is not False or cfg.get("code")!=code_identity()
            or cfg.get("prompt_sha256")!=sha(PROMPT) or len(ids)!=n or len(set(ids))!=n
            or metrics.get("split")!="validation" or metrics.get("v4_mode")!=cfg.get("mode")
            or metrics.get("exams")!=n or locked!={"records":n,"generation_digest":digest(gen),"parsed_digest":digest(parsed)}
            or any([r.get("case_id") for r in arr]!=ids or any(r.get("split")!="validation" or r.get("condition")!=INK
                                                              for r in arr) for arr in (gen,parsed))
            or any(r.get("prefilled") is not False or "provided_prefix" in r for r in gen)):
        raise ValueError("freeze requires complete unchanged V4 validation")
    out=safe_output(a.out)
    if out.exists():
        raise ValueError("freeze output already exists")
    atomic(out,dict(version=VERSION,config=cfg,validation=locked,validation_metrics_sha256=sha(v/"metrics.json")))


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="cmd",required=True)
    t=sub.add_parser("train"); i=sub.add_parser("infer"); f=sub.add_parser("freeze")
    for p in (t,i,f):
        p.add_argument("--out",type=Path,required=True)
    for p in (t,i):
        for key in ("manifest","splits","model-dir"):
            p.add_argument("--"+key,type=Path,required=True)
        p.add_argument("--excluded-cases",type=Path)
        p.add_argument("--seed",type=int,default=42)
        p.add_argument("--presence-penalty",type=float,default=DEFAULT_PRESENCE)
    t.add_argument("--mode",choices=MODES,default="generated")
    t.add_argument("--smoke",action="store_true")
    t.add_argument("--reviewed-train",type=Path)
    t.add_argument("--lr",type=float,default=1e-4)
    t.add_argument("--dropout",type=float,default=.05)
    for arg,val in (("microbatch",4),("grad-accum",4),("epochs",3),("rank",32),("alpha",64),
                    ("max-length",4096),("max-reason-tokens",4096)):
        t.add_argument("--"+arg,type=positive,default=val)
    i.add_argument("--adapter",type=Path,required=True)
    i.add_argument("--split",choices=("train","validation","test"),required=True)
    i.add_argument("--frozen",type=Path)
    i.add_argument("--greedy",action="store_true")
    for arg,val in (("batch-size",1),("max-new-tokens",4096),("max-prompt",4096)):
        i.add_argument("--"+arg,type=positive,default=val)
    f.add_argument("--validation-run",type=Path,required=True)
    a=cli.parse_args(argv)
    if a.cmd=="freeze":
        return freeze(a)
    if a.cmd=="infer" and (bool(a.frozen)!=(a.split=="test")):
        cli.error("test requires --frozen and no other split accepts it")
    if not math.isfinite(a.presence_penalty) or a.presence_penalty<0 or not 0<=a.seed<2**32:
        cli.error("invalid seed or presence penalty")
    cohorts=load_cohorts(a.manifest,a.splits)
    if a.cmd=="train":
        rows=cohorts["train"]
        train(a,rows,exclusions(a,[r for rs in cohorts.values() for r in rs]))
    else:
        rows=cohorts[a.split]
        inference(a,rows,exclusions(a,[r for rs in cohorts.values() for r in rs]))


if __name__=="__main__":
    main()
