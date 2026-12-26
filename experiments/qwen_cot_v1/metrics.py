"""Offline stability, weak report comparison, and end-to-end subtype scoring."""
from __future__ import annotations
from collections import Counter
import math
import re

from contract import LABELS, FIELDS, references, UNCERTAIN, UNKNOWN

STATES = ("loop_detected","max_tokens","invalid_format","missing_answer","success")
SIGNS = {
    "heterogeneity": ("bmode","homogeneity"),
    "lobulation": ("bmode","lobulation"),
    "abnormal_us_margin": ("bmode","us_margin"),
    "abundant_flow": ("cdfi","abundance"),
    "peripheral_flow": ("cdfi","distribution"),
}
VALUE_SIGNATURES = {
    "heterogeneity": (r"不均匀|欠均匀|杂乱|不均质|粗糙", r"未见(?:明显)?不均匀|均匀|均质"),
    "lobulation": (r"分叶", r"未见(?:明显)?分叶|无(?:明显)?分叶"),
    "abnormal_us_margin": (r"欠清|不清|模糊|毛刺|蟹足", r"清晰|清楚|尚清|清"),
    "abundant_flow": (r"丰富|血供旺盛|血流较多", r"不丰富|欠丰富|血流较少|少许|少量|稀少|未见|无血流"),
    "peripheral_flow": (r"周边|外围|外周|周缘|边缘|环绕", r"无周边|未见(?:明显)?周边|仅(?:内部|内)|^(?:内|内部|低回声内|壁上|分隔上)$"),
    "flow_present": (r"可见.*血流|有.*血流|血流阳性", r"未见.*血流|无.*血流|血流阴性"),
}
def ratio(x, y):
    return x/y if y else None

def flag(sign, text):
    if not isinstance(text,str) or text.strip().lower() in UNKNOWN:
        return None
    if UNCERTAIN.search(text):
        return "suspected"
    # Treat boundaries that explicitly describe two different anatomical interfaces as ambiguous.
    if sign == "abnormal_us_margin" and re.search(r"清[，,；;].{0,12}(?:欠清|不清)", text):
        return "suspected"
    pos, neg = VALUE_SIGNATURES[sign]
    # Negated focus phrases override matches inside those phrases.
    explicit_negative = {"heterogeneity":r"未见(?:明显)?不均匀", "lobulation":r"未见(?:明显)?分叶|无(?:明显)?分叶",
                         "abundant_flow":r"不丰富|欠丰富", "peripheral_flow":r"无周边|未见(?:明显)?周边",
                         "flow_present":r"未见.*血流|无.*血流"}.get(sign)
    if explicit_negative and re.search(explicit_negative, text):
        return False
    if re.search(pos,text):
        return True
    if re.search(neg,text):
        return False
    return None

def uncertainty(text):
    if isinstance(text,str) and re.search(r"无法判断|无法评估|看不清|难以判断|难以评估|不可评估",text):
        return "unassessable"
    if not isinstance(text,str) or text.strip().lower() in UNKNOWN:
        return "unknown"
    if UNCERTAIN.search(text):
        return "suspected"
    return "answer"

def field_support(pred, ref, sign=None):
    if sign:
        a, b = flag(sign, pred), flag(sign, ref)
        return a == b if type(a) is bool and type(b) is bool else None
    norm = lambda t: re.sub(r"[\W_]+","",str(t),flags=re.UNICODE).lower()
    a,b = norm(pred), norm(ref)
    if not a or not b:
        return None
    return a == b

def percentile(values, rel):
    if not values:
        return None
    seq = sorted(values)
    x = (len(seq)-1)*rel
    lo, hi = math.floor(x), math.ceil(x)
    return seq[lo]+(seq[hi]-seq[lo])*(x-lo)

def score(cohort, generated):
    fits = {r["case_id"]:r for r in generated}
    cids = {r["case_id"] for r in cohort}
    if len(fits)!=len(generated) or cids!=set(fits) or len(cohort)!=len(cids):
        raise ValueError("Incomplete or duplicate case predictions")
    states = Counter(r["status"] for r in generated)
    if set(states)-set(STATES):
        raise ValueError("Unknown status")
    if any((r.get("prediction") not in LABELS if r["status"]=="success"
            else r.get("prediction") is not None) for r in generated):
        raise ValueError("Prediction availability contradicts status")
    columns = [*LABELS,"failure"]
    confusion = {t:dict.fromkeys(columns,0) for t in LABELS}
    detailed = []
    all_fields = {g:{k:Counter() for k in fields} for g,fields in FIELDS.items()}
    signs = {k:Counter() for k in SIGNS}
    conflict = Counter()
    for r in cohort:
        g = fits[r["case_id"]]
        refs, sources = references(r)
        if g["status"]=="success":
            confusion[r["subtype"]][g["prediction"]] += 1
        else:
            confusion[r["subtype"]]["failure"] += 1
        e = g["evidence"] if g["evidence_valid"] else {}
        for group, fields in FIELDS.items():
            for k in fields:
                b, a = refs[group].get(k), e.get(group,{}).get(k)
                c = all_fields[group][k]
                c["reference_available"] += b is not None
                if not g["evidence_valid"]:
                    continue
                c["evidence_valid"] += 1
                c["reference_in_valid"] += b is not None
                state = uncertainty(a)
                c[state] += 1
                c["reference_and_answer"] += b is not None and state=="answer"
                tag = next((s for s, field in SIGNS.items() if field == (group,k)),None)
                if (group,k)==("cdfi","flow_presence"):
                    tag="flow_present"
                if tag is not None and flag(tag,b) is True:
                    c["defined_positive_reference"] += 1
                    c["positive_hits"] += flag(tag,a) is True
                if b and state=="answer":
                    support = field_support(a,b,tag)
                    if support is not None:
                        c["comparison_available"] += 1
                        c["report_supported"] += support
        normalized = {}
        for sign,(group,key) in SIGNS.items():
            b, a = flag(sign,refs[group].get(key)), flag(sign,e.get(group,{}).get(key))
            c = signs[sign]
            c["full_positive"] += b is True
            c["full_negative"] += b is False
            c["stage1_positive_count"] += a is True
            c["valid_positive"] += g["evidence_valid"] and b is True
            c["valid_negative"] += g["evidence_valid"] and b is False
            c["true_positive"] += b is True and a is True
            c["reference_negative_positive_prediction"] += b is False and a is True
            c["reference_known_positive_prediction"] += type(b) is bool and a is True
            c["unknown"] += g["evidence_valid"] and a is None
            c["suspected"] += g["evidence_valid"] and a == "suspected"
            normalized[sign] = dict(reference=b, observed=a)
        report = flag("abnormal_us_margin",refs["bmode"].get("us_margin"))
        clinical = flag("abnormal_us_margin",refs["clinical"].get("palpation_margin"))
        if type(report) is bool and type(clinical) is bool and report != clinical:
            conflict["reference_conflict"] += 1
            x = flag("abnormal_us_margin",e.get("bmode",{}).get("us_margin"))
            y = flag("abnormal_us_margin",e.get("clinical",{}).get("palpation_margin"))
            conflict["model_follows_us"] += x is report
            conflict["model_us_follows_palpation"] += x is clinical
            conflict["model_palpation_follows_clinic"] += y is clinical
            conflict["model_distinguishes_both"] += x is report and y is clinical
        detailed.append(dict(case_id=r["case_id"], truth=r["subtype"], prediction=g["prediction"],
                             evidence_valid=g["evidence_valid"], status=g["status"],
                             references=refs, reference_sources=sources, normalized_signs=normalized))
    n = len(cohort)
    n_evidence = sum(r["evidence_valid"] for r in generated)
    per_class = {}
    for t in LABELS:
        true = sum(confusion[t].values()); pred = sum(confusion[y][t] for y in LABELS); tp = confusion[t][t]
        per_class[t] = dict(support=true, predicted=pred, tp=tp, recall=ratio(tp,true),
                            precision=ratio(tp,pred), f1=ratio(2*tp,true+pred))
    correct = sum(confusion[t][t] for t in LABELS)
    suc = states["success"]
    acc, eff, rate = ratio(correct,n), ratio(correct,suc), ratio(suc,n)
    if suc and not math.isclose(acc,eff*rate):
        raise ValueError("inconsistent classification denominators")
    lengths = {}
    for reason in ("eos","max_new_tokens","loop"):
        sample = [x for x in generated if x["finish_reason"]==reason]
        lengths[reason] = {}
        for kind in ("total","thinking","evidence","assessment"):
            vals = [r["generated_tokens"] if kind=="total" else r["stage_token_lengths_approx"][kind] for r in sample]
            lengths[reason][kind] = dict(n=len(vals), median=percentile(vals,.5), p90=percentile(vals,.9))
    bysign = {}
    for k,c in signs.items():
        bysign[k] = dict(c, recall_among_valid=ratio(c["true_positive"],c["valid_positive"]),
                         extraction_all_referenced_positive=ratio(c["true_positive"],c["full_positive"]),
                         report_supported_positive=ratio(c["true_positive"],c["reference_known_positive_prediction"]),
                         false_positive_rate=ratio(c["reference_negative_positive_prediction"],c["valid_negative"]))
    metrics = dict(rows=n, states={s:states[s] for s in STATES},
        generation=dict(success_rate=rate, loop_rate=ratio(states["loop_detected"],n),
                        evidence_valid=n_evidence, evidence_valid_rate=ratio(n_evidence,n),
                        early_diagnosis_rate=ratio(sum(r["early_diagnosis"] for r in generated),n_evidence),
                        lengths=lengths),
        classification=dict(level="exam", patient_metric="undefined: no patient aggregation rule for failed generations",
                            correct=correct, end_to_end_accuracy=acc, valid_accuracy=eff, success_rate=rate,
                            macro_f1=ratio(sum(per_class[t]["f1"] or 0 for t in LABELS),len(LABELS)),
                            per_class=per_class, confusion=confusion),
        evidence=dict(fields={g:{k:dict(c, coverage=ratio(c["answer"],c["evidence_valid"]),
                       report_supported_ratio=ratio(c["report_supported"],c["comparison_available"]),
                       suspected_rate=ratio(c["suspected"],c["evidence_valid"]),
                       unassessable_rate=ratio(c["unassessable"],c["evidence_valid"]),
                       explicit_positive_recall=ratio(c["positive_hits"],c["defined_positive_reference"]),
                       unknown_rate=ratio(c["unknown"],c["evidence_valid"]))
                       for k,c in fields.items()} for g,fields in all_fields.items()},
                      signs=bysign, boundary_conflict=dict(conflict),
                      scope="V3 weak report agreement; flagged ambiguous/inapplicable values excluded, not image ground truth"))
    return metrics,detailed

def select_validation(rows):
    if not rows:
        raise ValueError("No validation artifacts")
    if any(x["split"]!="validation" or x["rows"]!=79 for x in rows):
        raise ValueError("Only full 79-case validation artifacts can select a checkpoint")
    comparable = [k for k in SIGNS if all(r["evidence"]["signs"][k]["extraction_all_referenced_positive"] is not None for r in rows)]
    highest = max(x["generation"]["success_rate"] for x in rows)
    opts = [x for x in rows if x["generation"]["success_rate"] >= highest-.02-1e-12]
    def key(x):
        results = [x["evidence"]["signs"][k]["extraction_all_referenced_positive"] for k in comparable]
        return (sum(results)/len(results) if results else 0,
                x["classification"]["macro_f1"], x["generation"]["success_rate"])
    return max(opts,key=key),comparable
