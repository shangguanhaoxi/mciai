"""Frozen vision representation probes. Only lightweight sklearn heads are fitted."""
from __future__ import annotations
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_pipeline import evidence_payload, make_messages, apply_chat_template


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def tensor_output(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    if torch.is_tensor(getattr(output, "last_hidden_state", None)):
        return output.last_hidden_state
    raise RuntimeError("Unsupported vision hook output type")


def pool_tokens(output):
    x = tensor_output(output).detach().float()
    if x.ndim != 2 or x.shape[0] < 1:
        raise RuntimeError(f"Expected [tokens,channels], got {tuple(x.shape)}")
    pooled = torch.cat([x.mean(0), x.std(0, unbiased=False)], dim=0).cpu().numpy()
    if not np.isfinite(pooled).all():
        raise RuntimeError("Non-finite vision feature")
    return pooled


@torch.inference_mode()
def extract_features(model, processor, partitions, root):
    """Collect four levels from one vision-only forward per case; no text leakage."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    visual = model.get_base_model().model.visual
    if not hasattr(visual, "blocks") or not len(visual.blocks):
        raise RuntimeError("Qwen3.5 visual.blocks unavailable")
    modules = {
        "patch_embed": visual.patch_embed,
        "middle_block": visual.blocks[(len(visual.blocks)-1)//2],
        "last_block": visual.blocks[-1],
        "post_merger": visual.merger,
    }
    captures = {}
    handles = []
    for name,module in modules.items():
        def hook(m, i, o, name=name):
            captures[name] = pool_tokens(o)
        handles.append(module.register_forward_hook(hook))
    # Patch embedding convolution is not a quantized Linear; use its real dtype/device.
    projection = visual.patch_embed.proj
    device, dtype = projection.weight.device, projection.weight.dtype
    result = {}
    grids = []
    try:
        for split, records in partitions.items():
            folder = root/split
            folder.mkdir(exist_ok=True)
            collected = {k: [] for k in modules}
            for i,r in enumerate(records,1):
                case = str(r["case_id"])
                # Numeric/hyphen identifiers in this dataset; reject path traversal.
                if not case or "/" in case or "\\" in case or case in (".",".."):
                    raise ValueError(f"Invalid case identifier: {case}")
                path = folder/(case+".npz")
                if not path.exists():
                    captures.clear()
                    with Image.open(r["image_path"]) as src:
                        image = src.convert("RGB")
                    batch = apply_chat_template(processor,make_messages(r,image,"classify"),True)
                    grid = batch["image_grid_thw"].to(device)
                    pixels = batch["pixel_values"].to(device=device,dtype=dtype)
                    output = visual(pixels,grid_thw=grid)
                    if set(captures)!=set(modules):
                        raise RuntimeError(f"Missing vision features: {set(modules)-set(captures)}")
                    tmp = path.with_name(path.name+".tmp")
                    with tmp.open("wb") as f:
                        np.savez_compressed(f,**captures,grid=grid.cpu().numpy())
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp,path)
                    del output,pixels,batch
                with np.load(path,allow_pickle=False) as f:
                    for name in modules:
                        collected[name].append(f[name])
                    grid_values = f["grid"].tolist()
                    grids.append({"split":split,"case_id":case,"grid_thw":json.dumps(grid_values),
                                  "unmerged_tokens":int(np.prod(grid_values[0])),
                                  "merged_tokens":int(np.prod(grid_values[0])//(visual.spatial_merge_size**2))})
                if i%20==0 or i==len(records):
                    print(f"[vision features {split}] {i}/{len(records)}",flush=True)
            result[split] = {name:np.stack(values) for name,values in collected.items()}
    finally:
        for handle in handles:
            handle.remove()
    pd.DataFrame(grids).to_csv(root/"grid_statistics.csv",index=False)
    atomic_json(root/"feature_definition.json",{"pooling":"global token mean + population std; no spatial reshaping",
                "middle_block_index":(len(visual.blocks)-1)//2,
                "last_block_index":len(visual.blocks)-1,
                "dimensions":{k:int(v.shape[1]) for k,v in result["train"].items()},
                "note":"Frozen NF4 encoder of saved baseline; ROSE is not implemented. A weak pooled probe cannot prove absence of information."})
    return result


def targets(records):
    """Observed string classes; keep absent/unknown distinct. No test-defined relabeling."""
    rows = []
    for r in records:
        ev = evidence_payload(r["slots"])
        row = {"subtype":r["subtype"]}
        for k,v in ev.items():
            if k=="cdfi_flow":
                for f,x in v.items():
                    row["cdfi_"+f]=json.dumps(x,ensure_ascii=False,sort_keys=True)
            row[k]=json.dumps(v,ensure_ascii=False,sort_keys=True)
        rows.append(row)
    return {k:[r[k] for r in rows] for k in rows[0]}


def run_probes(features, partitions, root, seed, workers=4):
    """Fixed hyperparameters, fit only train, report validation/test; never tune on test."""
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    y = {split:targets(records) for split,records in partitions.items()}
    from concurrent.futures import ThreadPoolExecutor
    from threadpoolctl import threadpool_limits
    def fit_target(item):
        target,train_y=item
        metrics,preds=[],[]
        counts = Counter(train_y)
        # A one-class training target can still be evaluated by a majority prior.
        for layer,train_x in features["train"].items():
            estimators = {"majority":DummyClassifier(strategy="most_frequent")}
            if len(counts)>1:
                estimators.update(
                    linear=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=1000,random_state=seed)),
                    mlp=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,),alpha=1.0,
                                              max_iter=300,random_state=seed,early_stopping=False)))
            for name,est in estimators.items():
                est.fit(train_x,train_y)
                for split in partitions:
                    true=y[split][target]
                    predicted=est.predict(features[split][layer]).tolist()
                    labels=sorted(set(true)|set(predicted))
                    metrics.append(dict(target=target,layer=layer,probe=name,split=split,n=len(true),
                        train_classes=len(counts),eval_classes=len(set(true)),
                        unseen_target_fraction=float(np.mean([v not in counts for v in true])),
                        accuracy=float(accuracy_score(true,predicted)),
                        macro_f1=float(f1_score(true,predicted,labels=labels,average="macro",zero_division=0)),
                        balanced_accuracy=float(recall_score(true,predicted,labels=sorted(set(true)),average="macro",zero_division=0))))
                    for r,t,p in zip(partitions[split],true,predicted):
                        preds.append(dict(target=target,layer=layer,probe=name,split=split,
                                          case_id=r["case_id"],true=t,predicted=p))
        return target,metrics,preds
    metrics,preds=[],[]
    # Independent estimators; fixed random_state per fit, retain original row order.
    # Limit native BLAS oversubscription when four CPU jobs run concurrently.
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        for target,m,p in pool.map(fit_target,y["train"].items()):
            metrics.extend(m)
            preds.extend(p)
            print(f"[probe] {target}",flush=True)
            pd.DataFrame(metrics).to_csv(root/"metrics.csv",index=False,encoding="utf-8-sig")
            pd.DataFrame(preds).to_csv(root/"predictions.csv",index=False,encoding="utf-8-sig")
    atomic_json(root/"protocol.json",{"fit_split":"train","evaluation_splits":list(partitions),"workers":workers,"blas_threads_per_worker":1,
                "linear":"StandardScaler + logistic regression C=0.1",
                "mlp":"StandardScaler + MLP(32), alpha=1.0, max_iter=300, no early stopping",
                "targets":"Raw evidence string categories + CDFI subfields; unknown labels retained",
                "limitations":"No hyperparameter search; rare exact-string classes may be unseen in training. Pooled probes diagnose accessible information, not spatial decoding or causal use by the LLM."})
