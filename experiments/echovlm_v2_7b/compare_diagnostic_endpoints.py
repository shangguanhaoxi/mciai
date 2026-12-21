"""Offline Fold 0 paired comparison, never mixing generation and candidate scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

LABELS = ("ACC", "BCA", "MEC", "PA", "Warthin")
KEY = ["case_id", "patient_id"]


def macro(y, p):
    c = np.bincount(5*y+p, minlength=25).reshape(5, 5)
    den = c.sum(1)+c.sum(0)
    return float(np.divide(2*c.diagonal(), den, out=np.zeros(5), where=den!=0).mean())


def read(path):
    return pd.read_csv(path, dtype={k:str for k in KEY}, keep_default_na=False)


def align(frame, test):
    if frame.case_id.duplicated().any() or set(frame.case_id) != set(test.case_id):
        raise ValueError("Not the exact unique Fold 0 test case set")
    keyed = frame.set_index("case_id").loc[test.case_id]
    if list(keyed.patient_id) != list(test.patient_id):
        raise ValueError("Patient IDs do not match")
    return keyed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("visual-oof", "echo-cases", "qwen-cases", "manifest", "splits", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=5000)
    a = p.parse_args()
    if a.bootstrap < 1:
        p.error("bootstrap must be positive")
    from data_access import load_fold_records, load_manifest_records
    _, _, records = load_fold_records(load_manifest_records(a.manifest), a.splits, 0)
    test = pd.DataFrame(records)
    y = test.subtype.map(LABELS.index).to_numpy()
    visual = read(a.visual_oof)
    visual = visual[(visual.fold==0) & (visual.layer=="last") &
                    (visual.modality=="dual") & (visual.task=="five_class")]
    ech = read(a.echo_cases)
    ech = align(ech[(ech.split=="test") & (ech.condition=="full")], test)
    qraw = read(a.qwen_cases)
    qraw = qraw[(qraw.split=="test") & (qraw.native_logprob!="")].copy()
    if qraw.layer.nunique()!=1 or set(qraw.label)!=set(LABELS):
        raise ValueError("Qwen native endpoint must have exactly one layer and five candidates")
    qids = qraw[[*KEY,"truth","gland"]].drop_duplicates()
    qnative = qraw.pivot(index="case_id",columns="label",values="native_logprob")
    qnative = align(qids.merge(qnative, on="case_id", validate="one_to_one"), test)
    for part in (ech, qnative):
        if list(part.truth)!=list(test.subtype) or list(part.gland)!=list(test.gland_code):
            raise ValueError("Native labels and glands do not match the manifest")
    escores = ech[["logp_"+c for c in LABELS]].to_numpy(dtype=float)
    qscores = qnative[list(LABELS)].to_numpy(dtype=float)
    if not np.isfinite(escores).all() or not np.isfinite(qscores).all():
        raise ValueError("Invalid native scores")
    p_echo = escores.argmax(1)
    p_qwen = qscores.argmax(1)
    features = []
    for name in ("EchoVLM","Qwen"):
        part = align(visual[visual.model==name],test)
        if not np.array_equal(part.label.to_numpy(dtype=int),y):
            raise ValueError("Visual labels do not match the manifest")
        probs = part[["p_"+c for c in LABELS]].to_numpy(dtype=float)
        if not np.isfinite(probs).all():
            raise ValueError("Invalid visual scores")
        features.append(probs.argmax(1))
    pv_e,pv_q = features
    groups = [np.flatnonzero(test.patient_id.to_numpy()==pid) for pid in test.patient_id.unique()]
    def deltas(i):
        v = macro(y[i],pv_e[i])-macro(y[i],pv_q[i])
        n = macro(y[i],p_echo[i])-macro(y[i],p_qwen[i])
        return v,n,v-n
    rng=np.random.default_rng(42)
    boots=np.array([deltas(np.concatenate([groups[k] for k in rng.integers(len(groups),size=len(groups))]))
                    for _ in range(a.bootstrap)])
    result = {"scope":"Fold 0 test, same exams, patient-cluster bootstrap; exploratory",
              "inference_endpoints":"Full input, exact candidate continuation; model-native prompts",
              "exams":len(y), "patients":len(groups), "bootstrap_n":a.bootstrap,
              "macro_f1":dict(echo_vision=macro(y,pv_e),qwen_vision=macro(y,pv_q),
                              echo_native=macro(y,p_echo),qwen_native=macro(y,p_qwen))}
    for k,v,ci in zip(("visual_delta","native_delta","visual_minus_native_gap"),
                      deltas(np.arange(len(y))), np.quantile(boots,[.025,.975],axis=0).T):
        result[k]={"estimate":v,"ci95":ci.tolist()}
    pg=(test.gland_code=="PG").to_numpy() & np.isin(y,[1,3])
    if len(set(y[pg]))==2:
        e=escores[pg,1]-escores[pg,3]
        q=qscores[pg,1]-qscores[pg,3]
        result["parotid_bca_pa"]={"n":int(pg.sum()),"echo_auc":float(roc_auc_score(y[pg]==1,e)),
                                 "qwen_auc":float(roc_auc_score(y[pg]==1,q))}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temp=a.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result,indent=2)+"\n")
    temp.replace(a.output)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
