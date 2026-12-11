#!/usr/bin/env python
"""Read-only diagnostic suite for a completed Qwen3.5 baseline adapter."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from scipy.stats import spearmanr

from data_pipeline import LABELS, evidence_payload, make_messages, apply_chat_template
from model_utils import load_qwen_model
from train import load_manifest_records, load_fold_records
from evaluate import parse_label, extract_json_object, rouge_l_char, to_device

CODES = [x["code"] for x in LABELS]
FIELDS = list(evidence_payload({}))
CDFI = ["present", "distribution", "richness_and_pattern"]
VERSION = "diagnostics_v1"
VARIANTS = ["full", "no_image", "no_clinical", "gland_only", "shuffle_image", "no_gland", "image_only"]
MISSING = "<MISSING_OUTPUT>"


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def mean(values):
    return float(np.mean(values)) if len(values) else None


def norm(v, field=""):
    """Conservative normalization; no merging clinically distinct severity grades."""
    if isinstance(v, dict):
        return {k: norm(x, k) for k, x in v.items()}
    if not isinstance(v, str):
        return v
    v = unicodedata.normalize("NFKC", v)
    v = re.sub(r"[\s,，。;；、]+", "", v)
    aliases = {
        "boundary": {"清晰": "清", "边界清晰": "清", "边界清": "清",
                     "边界欠清": "欠清", "边界不清": "不清"},
        "posterior_echo": {"后方回声增强": "增强", "后方回声稍增强": "稍增强",
                           "后方回声未见明显改变": "未见明显改变"},
        "echo_level": {"呈低回声": "低回声", "呈高回声": "高回声"},
        "distribution": {"病灶内": "内", "病灶内及周边": "内及周边",
                         "病灶周边": "周边"},
    }
    return aliases.get(field, {}).get(v, v)


def key(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def evidence_row(ref, pred):
    pred = pred if isinstance(pred, dict) else {}
    raw, normalized = {}, {}
    for f in FIELDS:
        raw[f] = int(f in pred and key(ref[f]) == key(pred[f]))
        normalized[f] = int(f in pred and key(norm(ref[f], f)) == key(norm(pred[f], f)))
    a = ref["cdfi_flow"]
    b = pred.get("cdfi_flow")
    b = b if isinstance(b, dict) else {}
    parts = {f: int(f in b and key(a[f]) == key(b[f])) for f in CDFI}
    parts_norm = {f: int(f in b and key(norm(a[f], f)) == key(norm(b[f], f))) for f in CDFI}
    return raw, normalized, parts, parts_norm


def label_metrics(y, p):
    labels = CODES + (["INVALID"] if any(x not in CODES for x in p) else [])
    p = [x if x in CODES else "INVALID" for x in p]
    report = classification_report(y, p, labels=CODES, output_dict=True, zero_division=0)
    supported = [c for c in CODES if c in y]
    return dict(n=len(y), accuracy=float(accuracy_score(y, p)),
                macro_f1=float(f1_score(y, p, labels=CODES, average="macro", zero_division=0)),
                weighted_f1=float(f1_score(y, p, labels=CODES, average="weighted", zero_division=0)),
                balanced_accuracy=mean([report[c]["recall"] for c in supported]),
                invalid_count=p.count("INVALID"), labels=labels,
                confusion_matrix=confusion_matrix(y, p, labels=labels).tolist(),
                per_class={c: report[c] for c in CODES})


def records_metrics(rows):
    y = [r["true_label"] for r in rows]
    cls = label_metrics(y, [r["predicted_label"] for r in rows])
    joint = label_metrics(y, [r["joint_label"] for r in rows])
    raw = [evidence_row(r["reference_evidence"], r["predicted_evidence"]) for r in rows]
    metrics = dict(classification=cls, joint_classification=joint,
                   report_rouge_l=mean([r["rouge_l"] for r in rows]),
                   json_parse_rate=mean([int(r["json_ok"]) for r in rows]),
                   schema_valid_rate=mean([int(r["schema_ok"]) for r in rows]),
                   report_evidence_exact=mean([int(all(x[0].values())) for x in raw]),
                   report_evidence_normalized_exact=mean([int(all(x[1].values())) for x in raw]),
                   field_accuracy={f: mean([x[0][f] for x in raw]) for f in FIELDS},
                   normalized_field_accuracy={f: mean([x[1][f] for x in raw]) for f in FIELDS},
                   cdfi_accuracy={f: mean([x[2][f] for x in raw]) for f in CDFI},
                   cdfi_normalized_accuracy={f: mean([x[3][f] for x in raw]) for f in CDFI},
                   task_label_agreement=mean([int(r["predicted_label"] == r["joint_label"]) for r in rows]))
    metrics["mean_field_accuracy"] = mean(list(metrics["field_accuracy"].values()))
    metrics["mean_normalized_field_accuracy"] = mean(list(metrics["normalized_field_accuracy"].values()))
    return metrics


def schema_ok(obj):
    if not isinstance(obj, dict) or set(obj) != {"ultrasound_report", "tumor_subtype", "evidence_summary"}:
        return False
    e = obj["evidence_summary"]
    return (isinstance(obj["ultrasound_report"], str) and bool(obj["ultrasound_report"].strip())
            and obj["tumor_subtype"] in CODES and isinstance(e, dict)
            and set(e) == set(FIELDS) and all(isinstance(e[f], str) for f in FIELDS if f != "cdfi_flow")
            and isinstance(e["cdfi_flow"], dict) and set(e["cdfi_flow"]) == set(CDFI)
            and (e["cdfi_flow"]["present"] is None or isinstance(e["cdfi_flow"]["present"], bool))
            and all(isinstance(e["cdfi_flow"][f], str) for f in CDFI if f != "present"))


def row_from_raw(record, cls, joint, donor=None):
    obj = extract_json_object(joint)
    obj = obj if isinstance(obj, dict) else {}
    report = obj.get("ultrasound_report")
    report = report if isinstance(report, str) else ""
    ev = obj.get("evidence_summary")
    return dict(case_id=str(record["case_id"]), patient_id=str(record["patient_id"]),
                gland_code=str(record["gland_code"]), true_label=record["subtype"],
                predicted_label=parse_label(cls), joint_label=parse_label(str(obj.get("tumor_subtype", ""))),
                raw_classification=cls, raw_joint=joint, reference_report=record["report_text"],
                predicted_report=report, reference_evidence=evidence_payload(record["slots"]),
                predicted_evidence=ev, rouge_l=rouge_l_char(record["report_text"], report),
                json_ok=extract_json_object(joint) is not None, schema_ok=schema_ok(obj),
                donor_case_id=donor)


def load_existing(folder, records):
    """Never silently reuse incomplete or mismatched historical predictions."""
    c = pd.read_csv(folder / "classification_predictions.csv", dtype={"case_id": str}, keep_default_na=False)
    j = pd.read_csv(folder / "joint_predictions.csv", dtype={"case_id": str}, keep_default_na=False)
    expected = {str(r["case_id"]) for r in records}
    if c.case_id.duplicated().any() or j.case_id.duplicated().any() or set(c.case_id) != expected or set(j.case_id) != expected:
        raise ValueError(f"Existing predictions do not cover split exactly: {folder}")
    c, j = c.set_index("case_id"), j.set_index("case_id")
    out = []
    for r in records:
        i = str(r["case_id"])
        if c.loc[i, "true_label"] != r["subtype"] or j.loc[i, "true_label"] != r["subtype"]:
            raise ValueError("Historical prediction labels do not match manifest")
        out.append(row_from_raw(r, c.loc[i, "raw_generation"], j.loc[i, "raw_generation"]))
    return out


def donor_map(records, seed):
    """Cyclic derangement with no same-patient donor. No use of class labels."""
    ids = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(ids)
    for shift in range(1, len(ids)):
        if all(records[a]["patient_id"] != records[ids[(i+shift)%len(ids)]]["patient_id"]
               for i, a in enumerate(ids)):
            return {str(records[a]["case_id"]): records[ids[(i+shift)%len(ids)]] for i, a in enumerate(ids)}
    raise ValueError("Cannot create a patient-disjoint image shuffle")


def messages_for(record, task, variant, donor=None):
    use_image = variant not in ("no_image", "gland_only")
    # make_messages needs an image object but does not inspect it; remove it entirely for text-only.
    image = None
    if use_image:
        with Image.open((donor or record)["image_path"]) as source:
            image = source.convert("RGB")
    messages = make_messages(record, image, task)
    content = messages[1]["content"]
    if not use_image:
        content[:] = [v for v in content if v["type"] != "image"]
    for item in content:
        if item["type"] == "text":
            lines = item["text"].splitlines()
            # Clinical text may span several lines; reconstruct from original prompt components.
            instruction = lines[-1]
            original = item["text"]
            gland_line = original.split("\n", 1)[0]
            clinical = str(record.get("outpatient_text", "")).strip()
            if variant in ("no_gland", "image_only"):
                gland_line = "腺体部位：未提供。"
            if variant in ("no_clinical", "gland_only", "image_only"):
                clinical = "未提供。"
            item["text"] = gland_line + "\n门诊初诊信息：" + clinical + "\n" + instruction
    return messages


@torch.inference_mode()
def generate(model, processor, messages, max_tokens):
    inputs = to_device(apply_chat_template(processor, messages, True), model.device)
    pad = processor.tokenizer.pad_token_id
    if pad is None:
        pad = processor.tokenizer.eos_token_id
    output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                            use_cache=True, pad_token_id=pad)
    return processor.batch_decode(output[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0].strip()


@torch.inference_mode()
def candidate_scores(model, processor, record):
    messages = messages_for(record, "classify", "full")
    prompt = apply_chat_template(processor, messages, True)["input_ids"]
    n = prompt.shape[-1]
    scores = {}
    for label in CODES:
        inputs = apply_chat_template(processor, messages + [{"role": "assistant", "content": label}], False)
        ids = inputs["input_ids"]
        if ids.shape[-1] <= n or not torch.equal(ids[:, :n], prompt):
            raise RuntimeError("Candidate prompt prefix mismatch; refuse misaligned scoring")
        inputs = to_device(inputs, model.device)
        outputs = model(**inputs, use_cache=False)
        # Score the complete assistant suffix (including template terminators).
        targets = inputs["input_ids"][:, n:]
        logits = outputs.logits[:, n-1:-1, :].float()
        logp = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        scores[label] = {"sum_logp": float(logp.sum().cpu()), "mean_logp": float(logp.mean().cpu()),
                         "suffix_tokens": int(targets.numel())}
        del outputs, logits, logp
    return dict(case_id=str(record["case_id"]), true_label=record["subtype"], scores=scores,
                predicted_sum=max(CODES, key=lambda c: scores[c]["sum_logp"]),
                predicted_mean=max(CODES, key=lambda c: scores[c]["mean_logp"]))


def cached_stage(path, records, fn):
    """Atomic checkpoint every case. Interrupt/resume does not touch original run."""
    rows = json.loads(path.read_text()) if path.exists() else []
    ids = [str(r["case_id"]) for r in records]
    if [r["case_id"] for r in rows] != ids[:len(rows)] or len(rows) > len(ids):
        raise RuntimeError(f"Resume cache does not match input order: {path}")
    for i, record in enumerate(records[len(rows):], start=len(rows)+1):
        rows.append(fn(record))
        dump(path, rows)
        if i % 10 == 0 or i == len(records):
            print(f"[{path.stem}] {i}/{len(records)}", flush=True)
    return rows


def prior_rows(train, target):
    label = Counter(r["subtype"] for r in train).most_common(1)[0][0]
    report = Counter(r["report_text"] for r in train).most_common(1)[0][0]
    fields = {f: json.loads(Counter(key(evidence_payload(r["slots"])[f]) for r in train).most_common(1)[0][0])
              for f in FIELDS}
    gland_prior = {}
    for gland in sorted({r["gland_code"] for r in train}):
        gland_prior[gland] = Counter(r["subtype"] for r in train if r["gland_code"] == gland).most_common(1)[0][0]
    rows = []
    for r in target:
        p = gland_prior.get(r["gland_code"], label)
        joint = json.dumps(dict(ultrasound_report=report, tumor_subtype=p, evidence_summary=fields), ensure_ascii=False)
        rows.append(row_from_raw(r, label, joint))
    return rows, dict(report_template=report, field_modes=fields, global_label=label, gland_label=gland_prior)


def association(rows, path):
    data = []
    for r in rows:
        raw, normalized, parts, _ = evidence_row(r["reference_evidence"], r["predicted_evidence"])
        data.append(dict(case_id=r["case_id"], patient_id=r["patient_id"], gland=r["gland_code"],
                         true_label=r["true_label"], predicted_label=r["predicted_label"], joint_label=r["joint_label"],
                         correct=int(r["true_label"] == r["predicted_label"]),
                         joint_correct=int(r["true_label"] == r["joint_label"]),
                         rouge_l=r["rouge_l"], evidence_correct=sum(raw.values()),
                         normalized_evidence_correct=sum(normalized.values()),
                         **{f"match_{k}": v for k,v in raw.items()}, **{f"cdfi_{k}": v for k,v in parts.items()}))
    frame = pd.DataFrame(data)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    groups = {}
    for name, f in [("all", frame)] + [(f"label:{k}",v) for k,v in frame.groupby("true_label")] + [(f"gland:{k}",v) for k,v in frame.groupby("gland")]:
        groups[name] = {"n": len(f), "accuracy": float(f.correct.mean()), "joint_accuracy": float(f.joint_correct.mean()),
                        "rouge_l": float(f.rouge_l.mean()), "mean_evidence_correct": float(f.evidence_correct.mean())}
    by_correct = {str(int(k)): {"n": len(f), "mean_evidence_correct": float(f.evidence_correct.mean()),
                  "mean_rouge_l": float(f.rouge_l.mean()),
                  "field_match": {c: float(f[c].mean()) for c in frame.columns if c.startswith("match_")}}
                  for k,f in frame.groupby("correct")}
    correlations = {}
    for c in ["rouge_l", "evidence_correct", "normalized_evidence_correct"] + [c for c in frame if c.startswith("match_")]:
        rho = spearmanr(frame.correct, frame[c]).statistic if frame.correct.nunique()>1 and frame[c].nunique()>1 else np.nan
        correlations[c] = float(rho) if np.isfinite(rho) else None
    return dict(groups=groups, by_classification_correctness=by_correct, spearman_descriptive=correlations,
                note="Unadjusted association; small samples, not causal. No significance claims.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline"))
    p.add_argument("--model-dir", type=Path, default=Path("/content/models/Qwen3.5-9B"))
    p.add_argument("--run-id", default="qwen35_4bit_qlora_v2_seed42_fold0")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--mode", choices=["4bit_qlora","bf16_lora"], default="4bit_qlora")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--splits", nargs="+", choices=["validation","test"], default=["validation","test"])
    p.add_argument("--limit", type=int, default=0, help="Smoke only; isolated output.")
    p.add_argument("--tag", default=VERSION)
    p.add_argument("--skip-probes", action="store_true")
    args = p.parse_args()
    if args.limit < 0 or not re.fullmatch(r"[A-Za-z0-9_-]+",args.tag):
        p.error("Invalid limit/tag")
    from diagnostic_probes import extract_features, run_probes
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 GPU required")
    run = args.root / args.run_id
    adapter = run / "final_adapter"
    manifest = args.root / "data_manifest/manifest.csv"
    splits = args.root / "data_manifest/splits.json"
    config = json.loads((run / "metadata/run_config.json").read_text())
    if config["finetune_mode"] != args.mode or int(config["fold"]) != args.fold:
        raise RuntimeError("Run mode/fold mismatch")
    tr, va, te = load_fold_records(load_manifest_records(manifest), splits, args.fold)
    partitions = dict(train=tr, validation=va, test=te)
    if args.limit:
        if args.limit < 2:
            p.error("Smoke limit must be at least 2")
        partitions = {k:v[:args.limit] for k,v in partitions.items()}
    output = run / (args.tag + (f"_smoke_{args.limit}" if args.limit else ""))
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = dict(version=VERSION, adapter_sha256=digest(adapter/"adapter_model.safetensors"),
                       adapter_config_sha256=digest(adapter/"adapter_config.json"),
                       manifest_sha256=digest(manifest), splits_sha256=digest(splits),
                       script_sha256=digest(Path(__file__)), probe_sha256=digest(Path(__file__).with_name("diagnostic_probes.py")),
                       fold=args.fold, mode=args.mode, seed=args.seed, limit=args.limit, run_id=args.run_id,
                       diagnostic_splits=sorted(set(args.splits)), skip_probes=args.skip_probes)
    meta = output/"config.json"
    if meta.exists() and json.loads(meta.read_text()) != fingerprint:
        raise RuntimeError("Existing diagnostic cache has a different configuration; use a new --tag")
    dump(meta, fingerprint)
    dump(output/"status.json", {"status":"running"})
    # No training, no optimizer, no writes to baseline directories.
    processor = AutoProcessor.from_pretrained(str(adapter), local_files_only=True)
    model = PeftModel.from_pretrained(load_qwen_model(args.model_dir, args.mode, training=False),
                                     str(adapter), is_trainable=False)
    model.eval()
    summary = {}
    for split, records in partitions.items():
        if split != "train" and split not in args.splits:
            continue
        directory = output/split
        directory.mkdir(exist_ok=True)
        variants = ["full"] if split == "train" else VARIANTS
        donors = donor_map(records, args.seed) if split != "train" else {}
        summary[split] = {}
        for variant in variants:
            path = directory/f"{variant}.json"
            if variant == "full" and not args.limit and split in ("train","test") and not path.exists():
                historical = run/("evaluation_train" if split=="train" else "evaluation")
                if (historical/"_SYNC_COMPLETE.json").is_file():
                    existing = load_existing(historical, records)
                    dump(path, existing)
            def infer(r):
                donor = donors[str(r["case_id"])] if variant=="shuffle_image" else None
                cls = generate(model, processor, messages_for(r,"classify",variant,donor),16)
                joint = generate(model, processor, messages_for(r,"joint",variant,donor),512)
                return row_from_raw(r,cls,joint,str(donor["case_id"]) if donor else None)
            rows = cached_stage(path,records,infer)
            summary[split][variant] = records_metrics(rows)
            dump(directory/f"{variant}_metrics.json",summary[split][variant])
            if variant=="full":
                dump(directory/"association.json",association(rows,directory/"case_analysis.csv"))
                baseline = rows
            else:
                # Compare corresponding cases against full inputs, not only aggregate scores.
                summary[split][variant]["prediction_change_rate"] = mean([int(a["predicted_label"]!=b["predicted_label"]) for a,b in zip(baseline,rows)])
                summary[split][variant]["report_similarity_to_full"] = mean([rouge_l_char(a["predicted_report"],b["predicted_report"]) for a,b in zip(baseline,rows)])
            dump(output/"summary.json",summary)
        prior, prior_definition = prior_rows(partitions["train"],records)
        summary[split]["input_free_prior"] = records_metrics(prior)
        # Joint label in prior uses gland-only statistical mode; classification uses global mode.
        dump(directory/"prior_definition.json",prior_definition)
        if split != "train":
            candidates = cached_stage(directory/"candidate_scores.json",records,lambda r:candidate_scores(model,processor,r))
            summary[split]["candidate_sum"] = label_metrics([r["true_label"] for r in candidates],[r["predicted_sum"] for r in candidates])
            summary[split]["candidate_mean"] = label_metrics([r["true_label"] for r in candidates],[r["predicted_mean"] for r in candidates])
        dump(output/"summary.json",summary)
    if not args.skip_probes:
        features = extract_features(model,processor,partitions,output/"features")
        del model
        torch.cuda.empty_cache()
        run_probes(features,partitions,output/"probes",args.seed)
    # Flat metrics for analysis without parsing nested JSON.
    table = []
    for split, variants in summary.items():
        for name, m in variants.items():
            c = m.get("classification",m)
            table.append(dict(split=split,variant=name,accuracy=c.get("accuracy"),macro_f1=c.get("macro_f1"),
                              balanced_accuracy=c.get("balanced_accuracy"),rouge_l=m.get("report_rouge_l"),
                              mean_field_accuracy=m.get("mean_field_accuracy"),
                              normalized_field_accuracy=m.get("mean_normalized_field_accuracy"),
                              joint_accuracy=m.get("joint_classification",{}).get("accuracy")))
    pd.DataFrame(table).to_csv(output/"comparison.csv",index=False,encoding="utf-8-sig")
    dump(output/"status.json",{"status":"completed","note":"Exploratory test diagnostics; no baseline weights changed."})
    print(f"[完成] {output}",flush=True)


if __name__ == "__main__":
    main()
