#!/usr/bin/env python3
"""Frozen EchoVLM Fold 0 layered and modality diagnostics."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ("ACC", "BCA", "MEC", "PA", "Warthin")
CLASSES = tuple(range(len(LABELS)))
CONDITIONS = ("full", "clinical_only", "image_only", "bmode_clinical", "cdfi_clinical")

def json_write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)

def csv_write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(temp, path)

def macro(y, pred):
    actual=np.bincount(y,minlength=5)[:5]
    guessed=np.bincount(pred[pred>=0],minlength=5)[:5]
    hits=np.bincount(y[y==pred],minlength=5)[:5]
    total=actual+guessed
    return float(np.divide(2*hits,total,out=np.zeros(5),where=total!=0).mean())

def probs(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)

def probe(c, weight):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000, class_weight=weight))

def choose_c(x, y, group, seed):
    if min(len(set(group[y == k])) for k in CLASSES) < 2:
        return 0.1
    for n in (5,4,3,2):
        if min(len(set(group[y == k])) for k in CLASSES) < n:
            continue
        folds = list(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(x, y, group))
        if not all(len(set(y[a])) == len(CLASSES) for a,b in folds):
            continue
        return max((0.001,0.01,0.1,1.,10.), key=lambda c: np.mean([
            macro(y[b], probe(c, "balanced").fit(x[a], y[a]).predict(x[b])) for a,b in folds]))
    return 0.1

def metric(y, scores, selected=None):
    pred = np.argmax(scores, axis=1) if selected is None else np.asarray(selected)
    cm = confusion_matrix(y, pred, labels=[*CLASSES,-1])[:5].tolist()
    auc = [
        roc_auc_score(y == c, scores[:,c]) for c in CLASSES if 0 < (y == c).sum() < len(y)
    ] if selected is None else []
    malignant = np.isin(y, [0,2])
    pred_mal = np.isin(pred, [0,2])
    return dict(n=len(y), macro_f1=macro(y,pred),
                macro_ovr_auroc=float(np.mean(auc)) if len(auc) == len(CLASSES) else None,
                recalls={LABELS[i]:cm[i][i]/sum(cm[i]) if sum(cm[i]) else None for i in CLASSES},
                confusion=cm, pa_rate=float(np.mean(pred==3)),
                malignant_missed=int(np.sum(malignant & ~pred_mal)),
                benign_false_positive=int(np.sum(~malignant & pred_mal)),
                invalid=int(np.sum(pred < 0)))

def records(meta, y, scores, split, condition, layer, readout):
    pred = scores.argmax(-1)
    ranks = 1 + (scores > scores[np.arange(len(y)), y, None]).sum(1)
    return [dict(**row, split=split, condition=condition, layer=layer,
                 readout=readout, prediction=LABELS[pred[i]], correct_rank=int(ranks[i]),
                 **{f"score_{lab}":float(scores[i,j]) for j,lab in enumerate(LABELS)})
            for i,row in enumerate(meta)]

def transition(y, before, after):
    b, a = before == y, after == y
    return dict(improved=int(sum(~b & a)), worsened=int(sum(b & ~a)),
                wrong_changed=int(sum(~a & ~b & (before != after))))

def bootstrap(y, group, arrays, n, seed):
    rng=np.random.default_rng(seed)
    groups=[np.flatnonzero(group==g) for g in np.unique(group)]
    def delta(idx):
        a,b,c,d=(macro(y[idx],a[idx]) for a in arrays)
        return (a-b,c-d,(a-b)-(c-d))
    intervals=np.percentile([delta(np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]))
                             for _ in range(n)], [2.5,97.5], axis=0).T if n else [[None,None]]*3
    return dict(zip(("internal_gain","native_gain","gap"),[
        dict(delta=v, ci95=list(ci)) for v,ci in zip(delta(np.arange(len(y))),intervals)]))

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def cache_rows(folder, recs, runtime, condition, offline):
    out=[]
    for i,r in enumerate(recs):
        key=hashlib.sha256(str(r["case_id"]).encode()).hexdigest()
        p=folder/(key+".npz")
        if not p.exists():
            if offline:
                raise ValueError("Offline mode requires complete inference cache")
            result=runtime.score(r, condition=condition)
            values={k:np.asarray(result[k],dtype=np.float32) for k in ("states","native","fp32","lens")}
            values["prompt_tokens"]=int(result["prompt_tokens"])
            values["candidate_ids"]=json.dumps([list(map(int,x)) for x in result["candidate_ids"]])
            with p.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, **values)
            os.replace(p.with_suffix(".tmp"),p)
            if (i+1)%10==0 or i+1==len(recs):
                print(f"{condition}: {i+1}/{len(recs)}",flush=True)
        with np.load(p) as z:
            row={k:z[k] for k in z.files}
        if any(not np.isfinite(row[k]).all() for k in ("states","native","fp32","lens")):
            raise ValueError("Non-finite cached scores")
        if row["states"].ndim!=2 or row["native"].shape!=(5,) or row["fp32"].shape!=(5,) or row["lens"].shape!=(len(row["states"]),5):
            raise ValueError("Malformed inference cache")
        out.append(row)
    return {k:np.stack([r[k] for r in out]) for k in out[0]}

def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","splits","model-dir","adapter-path","output-dir"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--joint-predictions",type=Path)
    p.add_argument("--run-config",type=Path)
    p.add_argument("--checkpoint-label",default="echovlm-fold0-step150")
    p.add_argument("--offline",action="store_true")
    p.add_argument("--smoke-count",type=int,default=0)
    p.add_argument("--bootstrap",type=int,default=5000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--parity-atol",type=float,default=.25)
    return p

def main(argv=None):
    args=build_parser().parse_args(argv)
    echo_dir=Path(__file__).resolve().parent
    baseline_dir=echo_dir.parent/"qwen35_baseline"
    for path in (baseline_dir,echo_dir):
        key=str(path)
        if key in sys.path:
            sys.path.remove(key)
        sys.path.insert(0,key)
    from data_access import load_fold_records, load_manifest_records
    raw=load_fold_records(load_manifest_records(args.manifest),args.splits,0)
    split_names=("train","validation","test")
    if args.smoke_count<0 or args.bootstrap<0 or not np.isfinite(args.parity_atol) or args.parity_atol<0:
        raise ValueError("Invalid smoke, bootstrap, or parity parameter")
    parts=dict(zip(split_names,raw))
    patients=[{str(r["patient_id"]) for r in parts[s]} for s in split_names]
    all_ids=[str(r["case_id"]) for rr in parts.values() for r in rr]
    if len(set(all_ids))!=len(all_ids) or any(patients[i] & patients[j] for i in range(3) for j in range(i)):
        raise ValueError("Fold 0 must have unique cases and disjoint patients")
    if args.smoke_count:
        parts={k:v[:args.smoke_count] for k,v in parts.items()}
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    files=[args.manifest,args.splits,args.adapter_path/"adapter_config.json",
           args.adapter_path/"adapter_model.safetensors",args.model_dir/"config.json",Path(__file__),
           Path(__file__).with_name("echo_diagnostic_runtime.py")]
    files += [folder/name for folder in (args.model_dir,args.adapter_path)
              for name in ("tokenizer.json","tokenizer_config.json","chat_template.jinja","chat_template.json",
                           "processor_config.json","preprocessor_config.json","model.safetensors.index.json") if (folder/name).is_file()]
    if args.run_config:
        files.append(args.run_config)
        cfg=json.loads(args.run_config.read_text())
        if str(cfg.get("fold",0))!="0" or ("input_protocol" in cfg and "dual" not in str(cfg["input_protocol"])):
            raise ValueError("Expected Fold 0 dual-image run config")
    meta=dict(fold=0, checkpoint_label=args.checkpoint_label, seed=args.seed,
              smoke_count=args.smoke_count, labels=list(LABELS), conditions=list(CONDITIONS),
              files={str(f):digest(f) for f in files}, split_counts={s:len(v) for s,v in parts.items()})
    mp=out/"cache_provenance.json"
    if mp.exists() and json.loads(mp.read_text())!=meta:
        raise ValueError("Cache provenance differs. Use another output directory.")
    json_write(mp,meta)
    json_write(out/"run.json",dict(meta,status="in_progress"))
    runtime=None
    if not args.offline:
        from echo_diagnostic_runtime import EchoDiagnosticRuntime
        runtime=EchoDiagnosticRuntime.from_pretrained(args.model_dir,args.adapter_path)
    data={}
    for split in split_names:
        for cond in (CONDITIONS if split!="train" else ("full",)):
            p=out/"cache"/split/cond
            p.mkdir(parents=True,exist_ok=True)
            data[split,cond]=cache_rows(p,parts[split],runtime,cond,args.offline)
    if args.smoke_count:
        json_write(out/"run.json",dict(meta,status="smoke_complete"))
        return
    stats(parts,data,out,args,meta)

def write_layer_curve(path, summaries, nlayer, anchors):
    """Fixed depth conventions and honest missing values."""
    colors={"linear":"#2563eb","balanced":"#00804b","lens":"#af2b82","native":"#111827"}
    records=[r for r in summaries if r["split"]=="test" and r["condition"]=="full"]
    x=lambda layer: 58+600*(layer/nlayer)
    y=lambda val: 320-265*val
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 400">',
         '<title>Fold 0 test Full Macro-F1 by relative decoder depth</title>',
         '<path d="M58 55 V320 H658" stroke="#333" fill="none"/>']
    for k in range(6):
        yy=y(k/5)
        svg.append(f'<line x1="58" x2="658" y1="{yy}" y2="{yy}" stroke="#ddd"/>')
        svg.append(f'<text x="20" y="{yy+4}" font-size="11">{k/5:.1f}</text>')
    for layer in anchors:
        xx=x(layer)
        svg.append(f'<text x="{xx}" y="341" font-size="11" text-anchor="middle">{100*layer/nlayer:.0f}%</text>')
    for i,(name,color) in enumerate(colors.items()):
        rows=sorted((r for r in records if r["readout"]==name),key=lambda r:r["layer"])
        pts=[(x(r["layer"]),y(r["macro_f1"])) for r in rows]
        xy=" ".join(f"{a:.2f},{b:.2f}" for a,b in pts)
        if len(pts)>1:
            svg.append(f'<polyline points="{xy}" stroke="{color}" stroke-width="2" fill="none"/>')
        elif pts:
            a,b=pts[0]
            svg.append(f'<circle cx="{a}" cy="{b}" r="4" fill="{color}"/>')
        svg.append(f'<text x="{65+138*i}" y="375" fill="{color}" font-size="13">{name}</text>')
    path.write_text("".join(svg)+"</svg>",encoding="utf-8")


def stats(parts,data,out,args,meta):
    x=data["train","full"]["states"]
    truth=lambda recs: np.asarray([LABELS.index(r["subtype"]) for r in recs])
    ytr=truth(parts["train"])
    if set(ytr)!=set(CLASSES):
        raise ValueError("Fold 0 train lacks a subtype")
    nlayer=x.shape[1]
    c=choose_c(x[:,max(0,round(nlayer*.375)-1),:],ytr,np.asarray([r["patient_id"] for r in parts["train"]]),args.seed)
    heads={name:[probe(c, weight).fit(x[:,l,:],ytr) for l in range(nlayer)]
           for name,weight in (("linear",None),("balanced","balanced"))}
    joint={}
    if args.joint_predictions:
        for line in args.joint_predictions.read_text(encoding="utf-8").splitlines():
            row=json.loads(line)
            cid=str(row["case_id"])
            if cid in joint:
                raise ValueError("Duplicate historical joint case")
            joint[cid]=row
    case_rows, summaries, deltas, decisions, prompts, parity, paired, endpoint=[],[],[],[],[],[],[],[]
    def export(split,cond,name,layer,score,y,meta_rows):
        summaries.append(dict(split=split,condition=cond,layer=layer,readout=name,**metric(y,score)))
        case_rows.extend(records(meta_rows,y,score,split,cond,layer,name))
    for split in ("validation","test"):
        recs=parts[split]
        y=truth(recs)
        group=np.asarray([str(r["patient_id"]) for r in recs])
        meta_rows=[dict(case_id=str(r["case_id"]),patient_id=str(r["patient_id"]),
                        truth=r["subtype"],gland=r["gland_code"]) for r in recs]
        predictions={}
        for cond in CONDITIONS:
            d=data[split,cond]
            native=d["native"]
            native_pred=native.argmax(-1)
            predictions[cond]={}
            for name,score in (("native",native),("fp32",d["fp32"])):
                export(split,cond,name,nlayer,probs(score),y,meta_rows)
            predictions[cond]["native"]=native_pred
            for l in range(nlayer):
                export(split,cond,"lens",l+1,probs(d["lens"][:,l,:]),y,meta_rows)
                for name,model in heads.items():
                    score=model[l].predict_proba(d["states"][:,l,:])
                    export(split,cond,name,l+1,score,y,meta_rows)
                    if l==nlayer-1 or l==max(0,round(nlayer*.375)-1):
                        predictions[cond][name,l+1]=score.argmax(-1)
            for i,row in enumerate(meta_rows):
                endpoint.append(dict(**row,split=split,condition=cond,
                                     **{f"logp_{lab}":float(native[i,j]) for j,lab in enumerate(LABELS)}))
                prompts.append(dict(**row,split=split,condition=cond,prompt_tokens=int(d["prompt_tokens"][i]),
                                    candidate_ids=str(d["candidate_ids"][i])))
                parity.append(dict(**row,split=split,condition=cond,
                                   max_abs_delta=float(abs(native[i]-d["fp32"][i]).max()),
                                   argmax_changed=bool(native_pred[i]!=d["fp32"][i].argmax())))
            if cond=="full":
                for name in heads:
                    chosen=predictions[cond][name,nlayer]
                    decisions.append(dict(split=split,scope="all",readout=name,
                                          **transition(y,native_pred,chosen)))
            pg=np.asarray([r["gland_code"]=="PG" and r["subtype"] in ("BCA","PA") for r in recs])
            if pg.any():
                a=native[pg,1]-native[pg,3]
                yy=y[pg]==1
                decisions.append(dict(split=split,condition=cond,scope="PG_BCA_PA",readout="native",
                                      n=int(pg.sum()), bca=int(yy.sum()), pa=int((~yy).sum()),
                                      paired_bca_first=int((a>0).sum()), paired_pa_first=int((a<0).sum()),
                                      tied=int((a==0).sum()), native_bca_first=int((native_pred[pg]==1).sum()),
                                      native_pa_first=int((native_pred[pg]==3).sum()),
                                      auroc=float(roc_auc_score(yy,a)) if len(set(yy))==2 else None))
            for gland in sorted({r["gland_code"] for r in recs}):
                mask=np.asarray([r["gland_code"]==gland and r["subtype"]=="ACC" for r in recs])
                decisions.append(dict(split=split,condition=cond,scope="ACC_"+gland,readout="native",
                                      n=int(mask.sum()), correct=int((native_pred[mask]==0).sum())))
        full,cl=predictions["full"],predictions["clinical_only"]
        for layer in sorted({max(1,round(nlayer*.375)),nlayer}):
            for name in heads:
                arrays=(full[name,layer],cl[name,layer],full["native"],cl["native"])
                for i,row in enumerate(meta_rows):
                    paired.append(dict(**row,split=split,layer=layer,readout=name,
                                       internal_full=LABELS[arrays[0][i]],internal_clinical=LABELS[arrays[1][i]],
                                       native_full=LABELS[arrays[2][i]],native_clinical=LABELS[arrays[3][i]]))
                bs=bootstrap(y,group,arrays,args.bootstrap,args.seed)
                for k,v in bs.items():
                    delta=dict(split=split,layer=layer,readout=name,quantity=k,
                               delta=v["delta"],ci_low=v["ci95"][0],ci_high=v["ci95"][1])
                    if k!="gap":
                        a,b=arrays[:2] if k=="internal_gain" else arrays[2:]
                        delta.update(transition(y,b,a))
                    deltas.append(delta)
        if joint and split=="test":
            if set(joint)!={m["case_id"] for m in meta_rows}:
                raise ValueError("Historical joint must match the exact Fold 0 test case set")
            predictions_joint=[]
            for m in meta_rows:
                jr=joint[m["case_id"]]
                if str(jr["patient_id"])!=m["patient_id"] or jr["true_label"]!=m["truth"]:
                    raise ValueError("Historical joint failed case/patient/truth alignment")
                v=jr["joint_predicted_label"]
                predictions_joint.append(LABELS.index(v) if v in LABELS else -1)
            summaries.append(dict(split=split,condition="full",layer=None,readout="historical_joint",
                                  **metric(y,None,predictions_joint)))
    for name,rows in (("layer_cases",case_rows),("layer_summary",summaries),("prompt_audit",prompts),
                      ("native_fp32_parity",parity),("native_endpoint_cases",endpoint),("modality_delta",deltas),("decision_gap",decisions),("paired_cases",paired)):
        csv_write(out/(name+".csv"),rows)
    maxd=max(r["max_abs_delta"] for r in parity)
    mismatches=sum(r["max_abs_delta"]>args.parity_atol for r in parity)
    changed=sum(r["argmax_changed"] for r in parity)
    anchors=sorted({max(1,round(nlayer*d)) for d in (.25,.375,.5,.75,1)})
    write_layer_curve(out/"layer_curve.svg",summaries,nlayer,anchors)
    lines=["# EchoVLM Fold 0 diagnostic","",
           "Exploratory only. Historical joint generation is a separate endpoint.",
           "The visual-encoder comparison is a separate five-fold experiment.",
           "Input removal changes the distribution; an interval crossing zero is not evidence of no visual use.",
           "",f"Native/FP32: max score difference {maxd:.4g}; {changed} argmax changes; {mismatches} cases/conditions exceeded tolerance.", ""]
    for row in summaries:
        if row["split"]=="test" and row["condition"]=="full" and (row["layer"]==nlayer or row["layer"] is None):
            lines.append("- Test {}: Macro-F1 {:.3f}".format(row["readout"],row["macro_f1"]))
    for row in deltas:
        if row["split"]=="test" and row["layer"]==nlayer and row["readout"]=="linear":
            lines.append("- Test {}: {:.3f} (95% CI {} to {})".format(row["quantity"],row["delta"],row["ci_low"],row["ci_high"]))
    (out/"llm_findings.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    json_write(out/"run.json",dict(meta,status="complete",layers=nlayer,relative_depth_anchors=anchors,
                                 shared_regularization_c=c, parity_atol=args.parity_atol,
                                 parity_max_abs_delta=maxd, parity_mismatches=mismatches,
                                 parity_argmax_changed=changed,joint_prediction_source=str(args.joint_predictions or ""),
                                 bootstrap=args.bootstrap))

if __name__=="__main__":
    main()
