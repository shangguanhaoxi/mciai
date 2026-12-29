"""Strict V3 output parser. Protocol and medical QA are separate axes."""
from __future__ import annotations

import re

from data_v3 import FIELDS, LABELS, OUTSIDE_SITE, PHYSICAL_SECTION, words_ok
from contract import early_diagnosis
from generation import normalized_json

THINK = "<think>"
CLOSE = "</think>"
STAGES = ("evidence", "visual", "clinical", "differential_reasoning", "answer")
EVIDENCE = re.compile(r"\A\s*<visual>\s*(.*?)\s*</visual>\s*<clinical>\s*(.*?)\s*</clinical>\s*\Z", re.S)
THOUGHT = re.compile(r"\A\s*<evidence>\s*(.*?)\s*</evidence>\s*<differential_reasoning>\s*(.*?)\s*</differential_reasoning>\s*\Z", re.S)
ANSWER = re.compile(r"\s*<answer>\s*(" + "|".join(LABELS) + r")\s*</answer>\s*\Z")
ABSENT = {"无", "无血流", "无血流信号", "未见血流", "未见血流信号", "未见明显血流", "未见明显血流信号"}
UNCERTAINTY = {"", "未提供", "未提及", "无法判断", "无法评估", "不可评估", "不适用", "未知", "待复核"}
PROTOCOL_MARKERS = re.compile(r"</?(?:think|evidence|visual|clinical|differential_reasoning|answer)>", re.I)
REVIEW_SOURCE = re.compile(r"灰阶|彩色多普勒|初诊|门诊|图[12一二]|CDFI", re.I)
REVIEW = re.compile(r"回看(?:补充|修正)[^。；\n]*")


def unique_block(s, tag):
    a, b = f"<{tag}>", f"</{tag}>"
    if s.count(a) != 1 or s.count(b) != 1:
        return None
    i = s.index(a) + len(a)
    j = s.index(b)
    return s[i:j].strip() if j >= i else None


def valid_fields(obj, group):
    return (isinstance(obj, dict) and set(obj) == set(FIELDS[group]) and all(
        isinstance(v, str) and (v.strip() or (k == "other" and v == "")) and not PROTOCOL_MARKERS.search(v)
        for k, v in obj.items()
    ))


def parse_output(raw, *, prefilled, finish_reason, arm="formal"):
    # The native template can already contain <think>; never strip a second.
    text = THINK + raw if prefilled else raw
    normalized = text.lstrip()
    correct_start = normalized.startswith(THINK)
    body = normalized[len(THINK):] if correct_start else normalized
    visible_mode = arm == "visible-cot"
    if visible_mode:
        thought, opening, tail = normalized.partition("<answer>")
        closing = opening
        visible = opening + tail
        think_ok = False  # No native thinking is expected in this arm.
        boundary_ok = not prefilled and not re.search(r"</?think\s*>", raw, re.I)
    else:
        thought, closing, visible = body.partition(CLOSE)
        think_ok = correct_start and text.count(THINK) == 1 and text.count(CLOSE) == 1 and bool(closing)
        boundary_ok = think_ok
    a = ANSWER.fullmatch(visible) if boundary_ok else None
    answer = a[1] if a else None
    answer_ok = bool(answer and finish_reason == "eos")
    matching = THOUGHT.fullmatch(thought) if correct_start or visible_mode else None
    shape_ok = bool(matching and EVIDENCE.fullmatch(matching[1]))
    evidence_container = unique_block(thought, "evidence")
    # Retain independently complete blocks even if the later generation or
    # outer evidence closure fails. Never restore missing or duplicate tags.
    partial = evidence_container if evidence_container is not None else thought
    v_text, c_text = (unique_block(partial, tag) for tag in ("visual", "clinical"))
    visual, clinical = (normalized_json(s) if s is not None else None for s in (v_text, c_text))
    visual_ok = bool(isinstance(visual, dict) and set(visual) == {"bmode", "cdfi"}
                     and all(valid_fields(visual[g], g) for g in ("bmode", "cdfi")))
    clinical_ok = bool(valid_fields(clinical, "clinical"))
    reason = unique_block(thought, "differential_reasoning")
    reason_ok = bool(reason and not PROTOCOL_MARKERS.search(reason))
    lead, _, _ = thought.partition("<evidence>")
    exact_blocks = all(thought.count(f"<{tag}>") == thought.count(f"</{tag}>") == 1 for tag in STAGES[:-1])
    protocol_ok = (bool(boundary_ok and answer_ok and shape_ok and exact_blocks and visual_ok and clinical_ok and reason_ok)
                   if arm != "direct" else bool(think_ok and answer_ok and thought.strip() and not re.search(r"</?answer>", thought)))
    flags = dict(
        early_diagnosis=bool(arm != "direct" and (early_diagnosis(lead) or early_diagnosis(visual) or early_diagnosis(clinical))),
        cross_anatomy=[],
        possible_modality_mixing=[],
        cdfi_conflict=False,
        no_flow_attributes_not_applicable=False,
        value_language=[],
        key_order=[],
        named_review_events=0,
        review_events_with_source=0,
    )
    if visual_ok:
        if list(visual) != ["bmode", "cdfi"]:
            flags["key_order"].append("visual")
        for g in ("bmode", "cdfi"):
            if list(visual[g]) != list(FIELDS[g]):
                flags["key_order"].append(g)
            for key, val in visual[g].items():
                if OUTSIDE_SITE.search(val):
                    flags["cross_anatomy"].append(f"{g}.{key}")
                if PHYSICAL_SECTION.search(val) or re.search(r"触诊|门诊|查体|初诊|患者年龄", val):
                    flags["possible_modality_mixing"].append(f"{g}.{key}")
                if not words_ok(val):
                    flags["value_language"].append(f"{g}.{key}")
        cd = visual["cdfi"]
        if cd["flow_presence"].strip(" 。；，") in ABSENT:
            attributes = [cd[k].strip() for k in ("abundance", "distribution", "pattern")]
            flags["cdfi_conflict"] = any(v not in UNCERTAINTY for v in attributes)
            flags["no_flow_attributes_not_applicable"] = all(v == "不适用" for v in attributes)
    if clinical_ok:
        if list(clinical) != list(FIELDS["clinical"]):
            flags["key_order"].append("clinical")
        for key, val in clinical.items():
            if re.search(r"超声所见|彩色多普勒|血流信号|低回声|高回声", val):
                flags["possible_modality_mixing"].append(f"clinical.{key}")
            if not words_ok(val):
                flags["value_language"].append(f"clinical.{key}")
    if reason_ok:
        events = REVIEW.findall(reason)
        flags["named_review_events"] = len(events)
        flags["review_events_with_source"] = sum(bool(REVIEW_SOURCE.search(event)) for event in events)
    if finish_reason != "eos":
        status = finish_reason
    elif not boundary_ok:
        status = "unexpected_think_marker" if visible_mode else "invalid_think_boundary"
    elif not answer_ok:
        status = "invalid_answer"
    elif not protocol_ok:
        status = "invalid_protocol"
    else:
        status = "complete"
    if closing:
        last = "answer"
    elif "<differential_reasoning>" in thought or arm == "direct":
        last = "differential_reasoning"
    elif "<clinical>" in thought:
        last = "clinical"
    elif "<visual>" in thought:
        last = "visual"
    elif "<evidence>" in thought:
        last = "evidence"
    else:
        last = "evidence" if visible_mode else "thinking_prefix"
    return dict(status=status, normal_end=finish_reason == "eos", think_ok=think_ok, visual_ok=visual_ok, clinical_ok=clinical_ok,
                evidence_structural_ok=bool(evidence_container is not None and EVIDENCE.fullmatch(evidence_container) and visual_ok and clinical_ok),
                reason_ok=reason_ok, answer_ok=answer_ok, protocol_ok=protocol_ok,
                evidence={**(visual if visual_ok else {}), **({"clinical": clinical} if clinical_ok else {})},
                differential_reasoning=reason if reason_ok else None,
                answer=answer, stop_stage=last, flags=flags)


def segment_lengths(tokenizer, text, prefilled, arm):
    # Section counts are re-encoded estimates; raw generated IDs are saved.
    thought, _, visible = text.partition(CLOSE)
    if arm == "visible-cot":
        thought, opening, tail = text.partition("<answer>")
        visible = opening + tail
    elif not prefilled:
        thought = thought.removeprefix(THINK)
    def count(segment):
        return len(tokenizer.encode(segment, add_special_tokens=False)) if segment else 0
    def extract(buf, tag):
        before, op, after = buf.partition(f"<{tag}>")
        if not op:
            return ""
        part, end, _ = after.partition(f"</{tag}>")
        return op + part + end
    return {"thinking": 0 if arm == "visible-cot" else count(thought),
            **{tag: count(extract(thought, tag)) for tag in STAGES[:-1]},
            "answer": count(extract(visible, "answer"))}
