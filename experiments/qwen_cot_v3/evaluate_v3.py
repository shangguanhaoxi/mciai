"""Offline, failure-inclusive V3 evaluation; no generation or case data in source."""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

from data_v3 import (CLINICAL_PATTERNS, FIELDS, LABELS, PHYSICAL_SECTION, REFERENCE_SECTION,
                     clinical_reference, normalized_json, training_refs)
from metrics import flag, percentile
from parse_v3 import UNCERTAINTY

ORDINAL = {
    "规则": (100, 85, 100), "尚规则": (80, 65, 95), "稍欠规则": (60, 45, 75),
    "欠规则": (40, 25, 55), "不规则": (20, 5, 35), "极不规则": (0, 0, 15),
}
SIGN_FIELDS = {
    ("bmode", "us_margin"): "abnormal_us_margin",
    ("bmode", "homogeneity"): "heterogeneity",
    ("bmode", "lobulation"): "lobulation",
    ("cdfi", "abundance"): "abundant_flow",
    ("cdfi", "distribution"): "peripheral_flow",
    ("cdfi", "flow_presence"): "flow_present",
}


def clean(s):
    return re.sub(r"[\W_]+", "", str(s), flags=re.UNICODE) if s is not None else ""


def shape_distortion(pred, ref):
    if clean(pred) not in ORDINAL or clean(ref) not in ORDINAL:
        return None
    score, _, _ = ORDINAL[clean(pred)]
    _, low, high = ORDINAL[clean(ref)]
    return max(0, low - score, score - high) / 100


def field_value(group, key, value):
    if value is None:
        return "missing"
    if value == "不适用":
        return "not_applicable"
    if value in {"无法评估", "不可评估", "无法判断"}:
        return "unassessable"
    if value in UNCERTAINTY:
        return "unknown"
    return "answer"


def compare_weak(group, key, pred, ref):
    if ref is None or field_value(group, key, pred) != "answer":
        return None
    if pred == ref or clean(pred) == clean(ref):
        return "agreement"
    if group == "bmode" and key == "lobulation":
        synonyms = {"无", "无分叶", "未见分叶"}
        if pred in synonyms and ref in synonyms:
            return "agreement"
        if pred == "无":
            pred = "无分叶"
        if ref == "无":
            ref = "无分叶"
    # Peripheral mention is not an exhaustive classification. An inner-only
    # claim conflicts with explicit peripheral blood flow; unqualified "内"
    # is a potential omission, not a confirmed opposite.
    if (group, key) == ("cdfi", "distribution"):
        peripheral = lambda s: bool(re.search(r"周边|周缘|外围|外周", s))
        explicit_only_inside = lambda s: bool(re.fullmatch(r"仅(?:位于)?(?:病灶)?内(?:部)?", clean(s)))
        if (peripheral(ref) and explicit_only_inside(pred)) or (peripheral(pred) and explicit_only_inside(ref)):
            return "possible_weak_conflict"
        return "review"
    if (group, key) in SIGN_FIELDS:
        p, r = (flag(SIGN_FIELDS[group, key], x) for x in (pred, ref))
        if type(p) is bool and type(r) is bool and p != r:
            return "possible_weak_conflict"
    return "review"


def case_audit(row, evidence, parsed):
    refs, sources = training_refs(row)
    result = {}
    for group, keys in FIELDS.items():
        result[group] = {}
        for key in keys:
            value, ref = evidence.get(group, {}).get(key), refs[group].get(key)
            status = field_value(group, key, value)
            item = dict(state=status)
            if group == "clinical":
                item["source_status"] = ("verbatim_support" if status == "answer" and clean(value) == clean(ref) and bool(ref)
                                         else "not_filled" if status != "answer" else "review")
                # Only verbatim matches with a verified local rule scope.
                if ref is not None:
                    item["reference_fragment"] = ref
                    item["provided_fact_recalled"] = clean(ref) == clean(value)
            elif ref is not None:
                item["weak_reference_state"] = compare_weak(group, key, value, ref)
                if group == "bmode" and key == "shape":
                    item["shape_interval_distortion"] = shape_distortion(value, ref)
            item["reference_source"] = sources[group].get(key)
            result[group][key] = item
    return {"case_id": row["case_id"], "fields": result, "flags": parsed.get("flags", {})}


def rate(x, n):
    return x / n if n else None


def patient_ci(values, statistic, *, seed=42, replicates=2000, counts=False):
    grouped = defaultdict(list)
    for patient, val in values:
        grouped[patient].append(val)
    if not grouped:
        return {"ci95": None, "valid": 0, "total": replicates} if counts else None
    groups = list(grouped.values())
    rng = random.Random(seed)
    numbers = []
    for _ in range(replicates):
        point = statistic([val for g in rng.choices(groups, k=len(groups)) for val in g])
        if point is not None:
            numbers.append(point)
    interval = [percentile(numbers, .025), percentile(numbers, .975)] if numbers else None
    return {"ci95": interval, "valid": len(numbers), "total": replicates} if counts else interval


def classification(pairs):
    table = {truth: dict.fromkeys((*LABELS, "failure"), 0) for truth in LABELS}
    for truth, pred in pairs:
        table[truth][pred if pred in LABELS else "failure"] += 1
    each = {}
    for code in LABELS:
        tp = table[code][code]
        n_true = sum(table[code].values())
        n_pred = sum(x[code] for x in table.values())
        each[code] = {"support": n_true, "predicted": n_pred, "true_positive": tp, "precision": rate(tp, n_pred),
                      "recall": rate(tp, n_true), "f1": rate(2 * tp, n_true + n_pred) if n_true else None}
    n_correct = sum(table[l][l] for l in LABELS)
    n_valid = len(pairs) - sum(table[l]["failure"] for l in LABELS)
    full_labels = all(x["support"] for x in each.values())
    return dict(correct=n_correct, valid=n_valid, accuracy=rate(n_correct, len(pairs)),
                conditional_accuracy=rate(n_correct, n_valid),
                balanced_accuracy=sum(x["recall"] for x in each.values()) / len(LABELS) if full_labels else None,
                macro_f1=sum(x["f1"] for x in each.values()) / len(LABELS) if full_labels else None,
                per_class=each, confusion=table)


def score(cohort, generation, parsed, *, arm="formal"):
    ci = {r["case_id"]: r for r in cohort}
    outs, pars = ({x["case_id"]: x for x in arr} for arr in (generation, parsed))
    if len(ci) != len(cohort) or len(outs) != len(generation) or len(pars) != len(parsed) or not ci.keys() == outs.keys() == pars.keys():
        raise ValueError("evaluation requires the complete cohort and one record per exam")
    cls, strict, patients, statuses = [], 0, [], Counter()
    audits, fields, flags = [], defaultdict(Counter), Counter()
    lengths, cutoffs, time_batches = defaultdict(list), defaultdict(Counter), {}
    for cid, row in ci.items():
        g, p = outs[cid], pars[cid]
        pred = p["answer"] if p["answer_ok"] and g["finish_reason"] == "eos" else None
        correct = pred == row["subtype"]
        cls.append((row["subtype"], pred))
        patients.append((row["patient_id"], (row["subtype"], pred, p["protocol_ok"] and correct)))
        strict += p["protocol_ok"] and correct
        statuses.update({"eos": int(g["finish_reason"] == "eos"), p["status"]: 1})
        for key in ("visual_ok", "clinical_ok", "protocol_ok", "answer_ok", "reason_ok", "evidence_structural_ok"):
            statuses[key] += p[key]
        statuses["valid_answer_wrong"] += bool(pred and not correct)
        statuses["evidence_complete_no_answer"] += bool(p["evidence_structural_ok"] and not p["answer_ok"])
        statuses["evidence_then_eos_no_reason"] += bool(p["evidence_structural_ok"] and not p["reason_ok"]
                                                       and g["finish_reason"] == "eos")
        lengths["total"].append(g.get("total_generated_tokens",g.get("generated_tokens", 0)))
        if "batch_seconds" in g and "batch_index" in g:
            time_batches[g["batch_index"]] = g["batch_seconds"]
        cutoffs[str(g["finish_reason"])][p["stop_stage"]] += 1
        for name, n in g.get("stage_token_lengths_approx", {}).items():
            lengths[name].append(n)
        if arm in ("formal", "visible-cot"):
            a = case_audit(row, p["evidence"], p)
            audits.append(a)
            for name, val in a["flags"].items():
                flags[name] += len(val) if isinstance(val, list) else int(val)
            for group, vals in a["fields"].items():
                for key, obj in vals.items():
                    c = fields[group + "." + key]
                    c[obj["state"]] += 1
                    c["reference_available"] += obj["reference_source"] is not None
                    if "weak_reference_state" in obj:
                        c[obj["weak_reference_state"] or "not_comparable"] += 1
                    if "source_status" in obj:
                        c[obj["source_status"]] += 1
                        c["provided_fact_recalled"] += obj.get("provided_fact_recalled", False)
    metrics = classification(cls)
    metrics["strict_success_rate"] = strict / len(ci)
    bounds = {}
    for name in ("accuracy", "macro_f1", "balanced_accuracy"):
        bounds[name] = patient_ci(patients, lambda x: classification([r[:2] for r in x])[name], counts=True)
    bounds["strict_success_rate"] = patient_ci(patients, lambda x: sum(r[2] for r in x)/len(x), counts=True)
    metrics["patient_bootstrap"] = bounds
    return dict(exams=len(ci), patients=len({r["patient_id"] for r in cohort}), generation=dict(statuses),
                stops_by_stage={k: dict(v) for k, v in cutoffs.items()}, classification=metrics,
                content_flags=dict(flags), field_audit={k: dict(v) for k, v in fields.items()},
                stage_lengths_approx={k: {"n": len(v), "median": percentile(v, 0.5),
                                           "p95": percentile(v, 0.95), "max": max(v)}
                                      for k, v in lengths.items()},
                generation_batch_seconds=sum(time_batches.values()),
                hardware=sorted({g["device_name"] for g in generation if "device_name" in g}),
                peak_batch_allocated_mib=max((g.get("peak_allocated_mib") or 0 for g in generation), default=0) or None,
                caveat="Report agreement and verbatim heuristics are not independent frame truth."), audits


def diagnostic_edits(row):
    """S1/S2 only if the original has an individually identifiable exam phrase."""
    text = row["outpatient_text"]
    m = PHYSICAL_SECTION.search(text)
    if m is None:
        return {}, "no_physical_exam_scope"
    end = REFERENCE_SECTION.search(text, m.end())
    end = end.start() if end else len(text)
    section = text[m.end():end]
    pattern = CLINICAL_PATTERNS["palpation_margin"]
    hits = list(pattern.finditer(section))
    if not hits:
        return {}, "no_explicit_palpation_margin"
    # Do not select an ambiguous or implicit paraphrase.
    if len({x.group() for x in hits}) != 1 or pattern.search(text[:m.end()]) or pattern.search(text[end:]):
        return {}, "ambiguous_or_unscoped_repetition"
    spans = [(h.start()+m.end(), h.end()+m.end()) for h in hits]
    # Remove only the matched phrases (including punctuation adjacent to that
    # phrase), not any other findings in the same physical examination.
    revised = list(text)
    for a, b in reversed(spans):
        if b < len(text) and text[b] in "，,；;":
            b += 1
        elif a and text[a-1] in "，,；;":
            a -= 1
        revised[a:b] = []
    s1 = "".join(revised)
    if clinical_reference({**row, "outpatient_text": s1}).get("palpation_margin"):
        return {}, "palpation_match_remains"
    edits = {"S0": text, "S1": s1, "S3": ""}
    removed = len(text) - len(s1)
    candidates = []
    for m2 in re.finditer(r"[^。，,；;：:\n]+[，,；;]?", section):
        a, b = m2.start()+m.end(), m2.end()+m.end()
        if any(a < y and b > x for x, y in spans) or any(w in m2[0] for w in ("边界", "界限", "触诊", "超声")):
            continue
        if 0 < abs((b-a)-removed) <= max(2, removed//3) or b-a == removed:
            candidates.append((abs((b-a)-removed), a, b))
    if candidates:
        _, a, b = min(candidates)
        edits["S2"] = text[:a] + text[b:]
    return edits, None


def diagnostic_summary(records, originals):
    out = defaultdict(dict)
    for r in records:
        out[r["case_id"]][r["condition"]] = r
    def value(r, group, key):
        return r["parsed"]["evidence"].get(group, {}).get(key)
    def boundary(v):
        s = clean(v)
        s = re.sub(r"^(?:超声|触诊)?(?:边界|边缘|界限)", "", s)
        return {"清晰": "清", "清楚": "清", "欠清晰": "欠清", "欠清楚": "欠清",
                "不清晰": "不清", "不清楚": "不清", "尚清晰": "尚清", "尚清楚": "尚清"}.get(s, s)
    details = []
    for cid, rs in out.items():
        e = {}
        for condition, r in rs.items():
            e[condition] = {"visual_margin": value(r, "bmode", "us_margin"),
                            "palpation_margin": value(r, "clinical", "palpation_margin"),
                            "finish_reason": r["finish_reason"]}
        p0, p1 = (e[x]["palpation_margin"] for x in ("S0", "S1"))
        visual = {k: boundary(v["visual_margin"]) for k, v in e.items()}
        details.append(dict(case_id=cid, arms=e, s0_palpation_correct=bool(p0 and
            boundary(p0) == boundary(originals[cid])), s1_palpation_unprovided=p1 == "未提供",
            visual_changes={s: visual[s] != visual["S0"] if visual[s] and visual["S0"] else None
                            for s in ("S1", "S2", "S3") if s in visual}))
    paired = [r["visual_changes"] for r in details if all(r["visual_changes"].get(k) is not None for k in ("S1", "S2"))]
    s1 = sum(x["S1"] for x in paired)
    s2 = sum(x["S2"] for x in paired)
    own_s1 = [r["visual_changes"].get("S1") for r in details if r["visual_changes"].get("S1") is not None]
    ref_n = sum(r["s0_palpation_correct"] for r in details)
    transition = Counter()
    unknown = {"未提供", "未知", "无法评估", "无法判断", "不可评估", "不适用"}
    for r in details:
        start = r["arms"]["S0"]["visual_margin"]
        for arm in ("S1", "S2", "S3"):
            if arm not in r["arms"]:
                transition[f"{arm}_unmatched"] += 1
                continue
            stop = r["arms"][arm]["visual_margin"]
            if start is None or stop is None:
                transition[f"{arm}_failed_visual_pair"] += 1
            elif start not in unknown and stop in unknown:
                transition[f"{arm}_judgment_to_unknown"] += 1
            elif start in unknown and stop not in unknown:
                transition[f"{arm}_unknown_to_judgment"] += 1
    return dict(eligible=len(details), paired_n=len(paired), s1_changes=s1, s2_changes=s2,
                transition_counts=dict(transition),
                contrast=rate(s1-s2, len(paired)), descriptive_s1_n=len(own_s1),
                descriptive_s1_changes=sum(own_s1), s0_palpation_recall=rate(ref_n, len(details)),
                conditional_s1_unprovided=rate(sum(r["s0_palpation_correct"] and r["s1_palpation_unprovided"]
                                                   for r in details), ref_n),
                caveat="Source sensitivity only, not source mechanism or evidence correctness."), details
