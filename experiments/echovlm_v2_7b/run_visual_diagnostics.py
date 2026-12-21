"""Frozen EchoVLM visual extraction and matched patient-level OOF probes."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ECHO = Path(__file__).resolve().parent
sys.path.append(str(ECHO.parent / "qwen35_baseline"))
from data_access import load_fold_records, load_manifest_records

CLASSES = ("ACC", "BCA", "MEC", "PA", "Warthin")
LAYERS = ("middle", "last", "merged")
MODS = ("bmode", "cdfi", "dual")
FIELDS = {
    "boundary": ("bmode", {"清": 0, "欠清": 1, "不清": 1}),
    "shape": ("bmode", {"规则": 0, "不规则": 1}),
    "internal_homogeneity": ("bmode", {"均匀": 0, "不均匀": 1, "欠均匀": 1}),
    "cystic_anechoic": ("bmode", {"无": 0, "有": 1}),
    "cdfi_richness": ("cdfi", {"无": 0, "未见": 0, "少量": 0, "稀少": 0, "丰富": 1, "较丰富": 1}),
    "cdfi_peripheral": ("cdfi", {"仅内部": 0, "内部": 0, "仅病灶内部": 0, "周边": 1, "仅周边": 1,
                                 "周边及内部": 1, "内部及周边": 1, "内及周边": 1}),
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

def fname(case):
    return hashlib.sha256(case.encode()).hexdigest() + ".npz"

def pool(tensor):
    if tensor.ndim != 2 or tensor.shape[0] == 0:
        raise ValueError("Expected a non-empty token-by-channel visual tensor")
    return np.concatenate((tensor.mean(0), tensor.std(0, ddof=0))).astype(np.float32)

def extract(a, records):
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from dual_image_io import load_bmode
    from model_utils import load_echovlm_model
    if a.limit is not None and a.limit <= 0:
        raise ValueError("--limit must be positive")
    a.features_dir.mkdir(parents=True, exist_ok=True)
    model_config = a.model_dir / "config.json"
    provenance = {"manifest": digest(a.manifest), "config": digest(model_config),
                  "model_dir": str(a.model_dir.resolve()), "processor_pixels": [64 * 28**2, 256 * 28**2],
                  "pool": "mean+population_std", "adapter": None,
                  "code_sha256": digest(Path(__file__))}
    metadata = a.features_dir / "feature_run.json"
    if metadata.exists() and json.loads(metadata.read_text())["provenance"] != provenance:
        raise ValueError("Feature directory belongs to a different configuration")
    dump(metadata, {"status": "partial", "provenance": provenance})
    processor = AutoProcessor.from_pretrained(str(a.model_dir), local_files_only=True,
                                              min_pixels=64 * 28**2, max_pixels=256 * 28**2)
    model = load_echovlm_model(a.model_dir, training=False, force_gpu=True).eval().requires_grad_(False)
    vision = getattr(getattr(model, "model", model), "visual", None)
    if vision is None or len(vision.blocks) < 2:
        raise RuntimeError("Expected EchoVLM Qwen2.5-VL visual.blocks")
    mid, last = (len(vision.blocks) - 1)//2, len(vision.blocks)-1
    device, dtype = next(vision.parameters()).device, next(vision.parameters()).dtype
    observed = {}
    def capture(name):
        def hook(_module, _inputs, output):
            observed[name] = (output[0] if isinstance(output, tuple) else output).detach().float().cpu().numpy()
        return hook
    hooks = [vision.blocks[mid].register_forward_hook(capture("middle")),
             vision.blocks[last].register_forward_hook(capture("last")),
             vision.merger.register_forward_hook(capture("merged"))]
    try:
        for i, r in enumerate(records[:a.limit], 1):
            cid = r["case_id"]
            path = a.features_dir / fname(cid)
            if path.exists():
                read_vectors(a.features_dir, cid)
                continue
            bmode = load_bmode(r)
            with Image.open(r["image_path"]) as im:
                cdfi = im.convert("RGB")
            data = {"case_id": np.asarray(cid), "layer_indices_zero_based": np.asarray([mid, last])}
            for modality, image in (("bmode", bmode), ("cdfi", cdfi)):
                vision_input = processor.image_processor(images=[image], return_tensors="pt")
                grid = vision_input["image_grid_thw"]
                observed.clear()
                with torch.inference_mode():
                    vision(vision_input["pixel_values"].to(device=device, dtype=dtype), grid_thw=grid.to(device))
                if set(observed) != set(LAYERS):
                    raise ValueError("Visual capture did not cover all positions")
                data[modality + "_size"] = np.asarray(image.size)
                data[modality + "_grid"] = grid.cpu().numpy()
                data[modality + "_tokens"] = np.asarray([len(observed[l]) for l in LAYERS])
                data[modality + "_dims"] = np.asarray([observed[l].shape[-1] for l in LAYERS])
                for layer in LAYERS:
                    data[f"{modality}_{layer}"] = pool(observed[layer])
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **data)
            temp.replace(path)
            if i % 20 == 0:
                print(f"Visual cache: {i}/{len(records[:a.limit])}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    complete = all((a.features_dir / fname(r["case_id"])).is_file() for r in records)
    dump(metadata, {"status": "complete" if complete else "partial", "provenance": provenance,
                    "layer_indices_zero_based": [mid, last]})

def read_vectors(folder, cid):
    path = folder / fname(cid)
    if not path.is_file():
        path = folder / (cid + ".npz")
    if not path.is_file():
        matches = [folder / sub / (cid + ".npz") for sub in ("train", "validation", "test")]
        matches = [p for p in matches if p.is_file()]
        if len(matches) > 1:
            raise ValueError("Duplicated feature cache case across original split folders")
        if matches:
            path = matches[0]
    if not path.is_file():
        raise FileNotFoundError(f"Missing per-case feature cache under {folder}; see supported schema")
    with np.load(path, allow_pickle=False) as data:
        if "case_id" in data and str(data["case_id"].item()) != cid:
            raise ValueError("Feature cache case mismatch")
        legacy = dict(middle="middle_block", last="last_block", merged="post_merger")
        values = {(m, l): np.asarray(data[f"{m}_{l}" if f"{m}_{l}" in data else f"{m}__{legacy[l]}"], dtype=np.float32)
                  for m in MODS[:2] for l in LAYERS}
    if any(x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() for x in values.values()):
        raise ValueError("Invalid pooled feature")
    return values

def matrix(vectors, mode, layer):
    return np.stack([np.concatenate((v["bmode", layer], v["cdfi", layer]))
                     if mode == "dual" else v[mode, layer] for v in vectors])

def crossfit(x, y, ids, folds, n):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.empty((len(y), n))
    p.fill(np.nan)
    for train, test in folds:
        tr = np.flatnonzero(np.isin(ids, train))
        te = np.flatnonzero(np.isin(ids, test))
        if not len(te):
            continue
        if not np.isnan(p[te]).all() or set(y[tr]) != set(range(n)):
            raise ValueError("Fold repeats an OOF case or lacks training class support")
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, class_weight=None))
        p[te] = model.fit(x[tr], y[tr]).predict_proba(x[te])
    if not np.isfinite(p).all():
        raise ValueError("Missing OOF probabilities")
    return p

def patient_probs(ids, y, prob):
    people, inverse = np.unique(ids, return_inverse=True)
    out_y, out_p = [], []
    for i in range(len(people)):
        choose = inverse == i
        labels = np.unique(y[choose])
        if len(labels) != 1:
            raise ValueError("Inconsistent patient reference labels")
        out_y.append(labels[0])
        out_p.append(prob[choose].mean(0))
    return people, np.asarray(out_y), np.stack(out_p)

def score(y, p):
    from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, recall_score, roc_auc_score
    if p.shape[1] == 2:
        return {"auroc": roc_auc_score(y, p[:, 1]), "ap": average_precision_score(y, p[:, 1]),
                "positive_recall": recall_score(y, p.argmax(1), zero_division=0)}
    return {"macro_f1": f1_score(y, p.argmax(1), labels=list(range(5)), average="macro", zero_division=0),
            "macro_ovr_auroc": roc_auc_score(y, p, multi_class="ovr", labels=list(range(5))),
            "per_class_recall": json.dumps(recall_score(y, p.argmax(1), labels=list(range(5)), average=None,
                                                       zero_division=0).tolist()),
            "confusion": json.dumps(confusion_matrix(y, p.argmax(1), labels=list(range(5))).tolist())}

def validate_qwen_cache(a):
    if (a.qwen_features_dir / "feature_run.json").exists():
        meta = json.loads((a.qwen_features_dir / "feature_run.json").read_text())
        if meta.get("status") == "complete" and meta.get("provenance", {}).get("adapter", "unknown") is None:
            return
    if not a.qwen_adapter_path:
        raise ValueError("Legacy Qwen cache requires --qwen-adapter-path for provenance checks")
    adapter = a.qwen_adapter_path
    config = json.loads((adapter / "adapter_config.json").read_text())
    targets = config.get("target_modules")
    if (not isinstance(targets, list) or not targets or not all(isinstance(x, str) and
           not any(k in x.lower() for k in ("vision", "visual", "merger")) for x in targets)
            or config.get("modules_to_save") or config.get("bias", "none") != "none"):
        raise ValueError("Cannot verify language-only Qwen adapter; use audited frozen-base features instead")
    # PEFT configs can store short suffixes; only the actual tensor paths establish scope.
    from safetensors import safe_open
    weights = adapter / "adapter_model.safetensors"
    with safe_open(weights, framework="np") as reader:
        if not reader.keys() or any("language_model" not in k or
               any(x in k.lower() for x in ("vision", "visual", "merger")) for k in reader.keys()):
            raise ValueError("Qwen adapter file is not restricted to language-model weights")
    h = hashlib.sha256()
    with weights.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    metadata = {}
    for path in a.qwen_features_dir.parent.glob("*.json"):
        try:
            doc = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        if isinstance(doc, dict) and ("adapter_sha256" in doc or
                "adapter_sha256" in doc.get("provenance", {})):
            metadata = doc
            break
    if metadata.get("adapter_sha256", metadata.get("provenance", {}).get("adapter_sha256")) != h.hexdigest():
        raise ValueError("Qwen cache metadata does not match the audited adapter SHA256")
    print("Using verified language-only Qwen adapter cache; vision unchanged", flush=True)

def report_value(slots, field):
    if field.startswith("cdfi_"):
        flow = slots.get("cdfi_flow")
        if not isinstance(flow, dict):
            return ""
        key = "richness_and_pattern" if field == "cdfi_richness" else "distribution"
        return str(flow.get(key, "")).strip()
    return str(slots.get(field, "")).strip()

def stat(a, records, signs=False):
    import pandas as pd
    from sklearn.metrics import f1_score
    from collections import Counter
    ids = np.array([r["case_id"] for r in records])
    people = np.array([r["patient_id"] for r in records])
    y = np.array([CLASSES.index(r["subtype"]) for r in records])
    folds = []
    by_fold = {}
    for k in range(5):
        tr, _, te = load_fold_records(records, a.splits, k)
        folds.append(([r["case_id"] for r in tr], [r["case_id"] for r in te]))
        by_fold.update({r["case_id"]: k for r in te})
    if Counter(i for _, te in folds for i in te) != Counter(ids):
        raise ValueError("Expected each exam in one and only one test fold")
    model_dirs = {"EchoVLM": a.features_dir}
    if not signs:
        validate_qwen_cache(a)
        model_dirs["Qwen"] = a.qwen_features_dir
    a.output_dir.mkdir(parents=True, exist_ok=False)
    raw, summary, primary = [], [], {}
    for model, folder in model_dirs.items():
        print(f"Loading {model} feature cache", flush=True)
        vectors = [read_vectors(folder, cid) for cid in ids]
        for layer in LAYERS:
            for mode in MODS:
                if signs and mode == "dual":
                    continue
                x = matrix(vectors, mode, layer)
                if signs:
                    tests = []
                    for field, (src, mapping) in FIELDS.items():
                        if src != mode:
                            continue
                        values = np.asarray([mapping.get(report_value(r["slots"], field), -1) for r in records])
                        tests.append((field, values >= 0, values, 2))
                else:
                    pg = np.array([r["gland_code"] == "PG" for r in records])
                    tests = [("five_class", np.ones(len(ids), dtype=bool), y, 5),
                             ("parotid_bca_pa", pg & np.isin(y, [1, 3]), (y == 1).astype(int), 2),
                             ("malignancy", np.ones(len(ids), dtype=bool), np.isin(y, [0, 2]).astype(int), 2)]
                for task, q, targets, n in tests:
                    base = dict(model=model, layer=layer, modality=mode, task=task, exams=int(q.sum()))
                    if signs and any(len(set(targets[q & np.isin(ids, tr)])) < 2
                                     for tr, te in folds if np.any(q & np.isin(ids, te))):
                        summary.append(dict(base, status="insufficient_fold_support", positives=int(targets[q].sum())))
                        continue
                    pred = crossfit(x[q], targets[q], ids[q], folds, n)
                    if signs:
                        # Findings belong to specific exams, not necessarily all exams from a person.
                        metric_y, metric_p = targets[q], pred
                    else:
                        pid, metric_y, metric_p = patient_probs(people[q], targets[q], pred)
                    names = CLASSES if n == 5 else ("negative", "positive")
                    raw.extend(dict(base, case_id=cid, patient_id=person, fold=by_fold[cid], label=int(yy),
                                    **{f"p_{label}": pp[j] for j, label in enumerate(names)})
                               for cid, person, yy, pp in zip(ids[q], people[q], targets[q], pred))
                    metrics = score(metric_y, metric_p) if len(np.unique(metric_y)) == n else {}
                    summary.append(dict(base, patients=len(set(people[q])), positives=int(metric_y.sum()) if n == 2 else None,
                                        reference="report_weak" if signs else "pathology", **metrics))
                    if (layer, mode, task) == ("last", "dual", "five_class"):
                        primary[model] = pid, metric_y, metric_p.argmax(1)
    if not signs:
        e, q = primary["EchoVLM"], primary["Qwen"]
        if not np.array_equal(e[0], q[0]) or not np.array_equal(e[1], q[1]):
            raise ValueError("Primary cohorts are not aligned")
        true, ep, qp = e[1], e[2], q[2]
        f1 = lambda x, ix: f1_score(true[ix], x[ix], labels=list(range(5)), average="macro", zero_division=0)
        all_ix = np.arange(len(true))
        delta = lambda ix: f1(ep, ix) - f1(qp, ix)
        rng = np.random.default_rng(42)
        bounds = np.quantile([delta(rng.integers(len(true), size=len(true))) for _ in range(a.bootstrap)], [.025,.975])
        fold_by_person = dict(zip(people, [by_fold[i] for i in ids]))
        fold_idx = np.asarray([fold_by_person[p] for p in e[0]])
        dump(a.output_dir / "visual_paired_delta.json",
             {"macro_f1_delta": delta(all_ix), "ci95": bounds.tolist(), "bootstrap_n": a.bootstrap,
              "fold_delta": {str(k): delta(np.flatnonzero(fold_idx == k)) for k in range(5)}})
    stem = "sign" if signs else "visual"
    pd.DataFrame(raw).to_csv(a.output_dir / (stem+"_oof.csv"), index=False)
    pd.DataFrame(summary).to_csv(a.output_dir / (stem+"_summary.csv"), index=False)
    dump(a.output_dir / "run.json", {"status": "complete", "mode": stem, "seed": 42,
         "code_sha256": digest(Path(__file__)), "manifest_sha256": digest(a.manifest), "splits_sha256": digest(a.splits),
         "features_dir": str(a.features_dir), "qwen_features_dir": str(getattr(a, "qwen_features_dir", None)),
         "cases": len(ids), "patients": len(set(people))})

def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="cmd", required=True)
    for name in ("extract", "probe", "signs"):
        c = subs.add_parser(name)
        c.add_argument("--manifest", required=True, type=Path)
        c.add_argument("--features-dir", required=True, type=Path)
        if name == "extract":
            c.add_argument("--model-dir", required=True, type=Path)
            c.add_argument("--limit", type=int)
        else:
            c.add_argument("--splits", required=True, type=Path)
            c.add_argument("--output-dir", required=True, type=Path)
        if name == "probe":
            c.add_argument("--qwen-features-dir", required=True, type=Path)
            c.add_argument("--qwen-adapter-path", type=Path)
            c.add_argument("--bootstrap", type=int, default=5000)
    a = p.parse_args()
    if getattr(a, "bootstrap", 1) < 1:
        p.error("--bootstrap must be positive")
    records = load_manifest_records(a.manifest)
    if a.cmd == "extract":
        extract(a, records)
    else:
        stat(a, records, signs=a.cmd == "signs")

if __name__ == "__main__":
    main()
