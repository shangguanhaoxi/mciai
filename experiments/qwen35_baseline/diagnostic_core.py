"""Pure diagnostic metrics, prompts and resumable cache; no GPU model imports."""
from __future__ import annotations
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from scipy.stats import spearmanr
from data_pipeline import LABELS, evidence_payload, make_messages

def parse_label(text: str) -> str:
    normalized = str(text or "").strip()
    for label in ("Warthin", "ACC", "BCA", "MEC", "PA"):
        if re.search(rf"(?<![A-Za-z]){re.escape(label)}(?![A-Za-z])", normalized, flags=re.IGNORECASE):
            return label
    return "INVALID"


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = str(text or "").strip()
    fence = chr(96) * 3
    text = re.sub(r"^" + fence + r"(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*" + fence + r"$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def rouge_l_char(reference: str, prediction: str) -> float:
    ref = re.sub(r"\s+", "", str(reference or ""))
    pred = re.sub(r"\s+", "", str(prediction or ""))
    if not ref or not pred:
        return 0.0
    previous = [0] * (len(pred) + 1)
    for char in ref:
        current = [0]
        for j, pred_char in enumerate(pred, start=1):
            if char == pred_char:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


CODES = [x["code"] for x in LABELS]
FIELDS = list(evidence_payload({}))
CDFI = ["present", "distribution", "richness_and_pattern"]
VERSION = "diagnostics_v1"
VARIANTS = ["full", "no_image", "no_clinical", "gland_only", "shuffle_image", "no_gland", "image_only"]
MISSING = "<MISSING_OUTPUT>"
# Exploratory grades, not expert-adjudicated equivalence.
ORDINAL = {
    "shape": {"规则":0,"稍欠规则":1,"欠规则":2,"不规则":3},
    "boundary": {"清":0,"欠清":1,"不清":2},
    "internal_homogeneity": {"均匀":0,"尚均匀":1,"稍欠均匀":2,"欠均匀":3,"不均匀":4},
    "posterior_echo": {"明显衰减":-3,"衰减":-2,"稍衰减":-1,"未见明显改变":0,"稍增强":1,"增强":2,"明显增强":3},
}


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


def ordinal_diagnostics(rows):
    result = {}
    for field, mapping in ORDINAL.items():
        distances = []
        ref_covered = 0
        for r in rows:
            ref = norm(r["reference_evidence"][field], field)
            pred = r["predicted_evidence"]
            pred = norm(pred.get(field), field) if isinstance(pred, dict) else None
            if isinstance(ref, str) and ref in mapping:
                ref_covered += 1
                if isinstance(pred, str) and pred in mapping:
                    distances.append(abs(mapping[ref]-mapping[pred]))
        result[field] = dict(reference_coverage=ref_covered/len(rows),
                             paired_coverage=len(distances)/len(rows),
                             paired_n=len(distances),
                             mean_absolute_grade_error=mean(distances),
                             adjacent_or_equal_rate=mean([int(d<=1) for d in distances]),
                             exact_grade_rate=mean([int(d==0) for d in distances]),
                             mapping=mapping)
    return result


def strict_label(raw):
    s = str(raw or "").strip()
    return next((c for c in CODES if s.lower()==c.lower()), "INVALID")


def binary_metrics(y, p):
    malignant = {"ACC","MEC"}
    tp = sum(a in malignant and b in malignant for a,b in zip(y,p))
    fn = sum(a in malignant and b in CODES and b not in malignant for a,b in zip(y,p))
    tn = sum(a not in malignant and b in CODES and b not in malignant for a,b in zip(y,p))
    fp = sum(a not in malignant and b in malignant for a,b in zip(y,p))
    inv_pos = sum(a in malignant and b not in CODES for a,b in zip(y,p))
    inv_neg = sum(a not in malignant and b not in CODES for a,b in zip(y,p))
    div = lambda n,d: n/d if d else None
    sensitivity = div(tp,tp+fn+inv_pos)
    specificity = div(tn,tn+fp+inv_neg)
    return dict(tp=tp,fn=fn,tn=tn,fp=fp,invalid_malignant=inv_pos,invalid_benign=inv_neg,
                accuracy=div(tp+tn,len(y)),sensitivity=sensitivity,specificity=specificity,
                precision=div(tp,tp+fp),f1=div(2*tp,2*tp+fn+fp+inv_pos),
                balanced_accuracy=mean([sensitivity,specificity]) if sensitivity is not None and specificity is not None else None)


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
    metrics["strict_classification"] = label_metrics(y,[strict_label(r["raw_classification"]) for r in rows])
    metrics["malignancy_from_subtype"] = binary_metrics(y,[r["predicted_label"] for r in rows])
    metrics["joint_malignancy_from_subtype"] = binary_metrics(y,[r["joint_label"] for r in rows])
    metrics["ordinal_diagnostics"] = ordinal_diagnostics(rows)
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
    global_rows, gland_rows = [], []
    for r in target:
        for predicted, rows in [(label,global_rows),(gland_prior.get(r["gland_code"],label),gland_rows)]:
            joint = json.dumps(dict(ultrasound_report=report, tumor_subtype=predicted, evidence_summary=fields),ensure_ascii=False)
            rows.append(row_from_raw(r,predicted,joint))
    return global_rows, gland_rows, dict(report_template=report, field_modes=fields, global_label=label, gland_label=gland_prior)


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


