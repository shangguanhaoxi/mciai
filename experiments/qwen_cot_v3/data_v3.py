"""Fold 0 contract, input firewall, and evidence-only SFT targets."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
# These are shared, unchanged V1 helpers. No V1 adapter/model is used.
sys.path.insert(0, str(HERE.parent / "qwen_cot_v1"))
from contract import COUNTS, FIELDS, LABELS, normalize_label, references, sha, _LEAK
from generation import normalized_json

PROMPT = HERE / "MCIAI_V3_prompt_zh.txt"
PLACEHOLDER = "{{OUTPATIENT_TEXT}}"
INPUT_KEYS = {"case_id", "outpatient_text", "image_path", "volume_path"}
INPUT_TAGS = re.compile(r"<\|[^>\r\n]{1,64}\|>|</?(?:think|evidence|visual|clinical|differential_reasoning|answer|outpatient_text)\b[^>]*>", re.I)
PERSONAL = re.compile(r"(?:姓名|身份证(?:号)?|电话号码|手机号码?|住院号|门诊号|病案号)\s*[：:]\s*\S")
REFERENCE_SECTION = re.compile(r"(?:辅助检查|影像(?:检查|所见)|超声(?:检查|所见|提示|报告)?|病理(?:检查|结果)?|诊断(?:意见|倾向)?)\s*[：:]")
PHYSICAL_SECTION = re.compile(r"(?:专科检查|专科查体|体格检查|查体|触诊)\s*[：:]")
OUTSIDE_SITE = re.compile(r"门静脉|肝内胆管|肝门胆管|脐静脉|肝动脉")
UNIT = re.compile(r"(?<=\d)\s*(?:mmHg|cmH2O|cm/s|mm/s|m/s|mm|cm|μm|um|MHz|Hz|mL|ml|kg|mg|dB|min|s|h)(?:[23²³])?(?![A-Za-z])")
CLINICAL_PATTERNS = {
    "site": re.compile(r"(?:左侧?|右侧?|双侧)?(?:腮腺区|颌下腺|颌下区|腮腺|颌下)"),
    "age": re.compile(r"(?<!\d)(?:[1-9]\d?|1[01]\d|120)\s*岁"),
    "sex": re.compile(r"(?:(?<![\u4e00-\u9fff])(?:男|女)(?:性)?(?=[，,。；;\s：:\d]|$)|(?<=性别[：:])[男女](?:性)?|(?<=患者)[男女](?:性)?(?=[，,。；;\s：:\d]|$))"),
    "duration": re.compile(r"(?:[0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十半]+)(?:余|多)?\s*(?:个月|个星期|星期|小时|分钟|[天日周月年])(?:余|左右|多)?"),
    "palpation_margin": re.compile(r"(?:触诊边界|边界|界限)[：:]?\s*(?:尚清楚|欠清楚|不清楚|清楚|尚清晰|欠清晰|不清晰|清晰|尚清|欠清|不清|清)"),
    "mobility": re.compile(r"(?:活动度|活动性|移动度)[：:]?\s*(?:良好|较差|稍差|一般|欠佳|尚可|可|好|差)|(?:活动|移动)(?:良好|欠佳|受限|不佳)|固定"),
    "texture": re.compile(r"质(?:地)?[：:]?\s*(?:中等偏硬|中等|较硬|偏硬|稍硬|较软|偏软|稍软|韧|硬|软|中)"),
    "tenderness": re.compile(r"无明显压痛|未见压痛|无压痛|有压痛|轻度压痛|触痛明显|无触痛|有触痛|压痛阳性|压痛阴性|压痛[（(][+＋－-][）)]"),
}
PHYSICAL = {"palpation_margin", "mobility", "texture", "tenderness"}
# An unreviewed report is not a full frame annotation. Never use free-text
# "other" as automatic SFT supervision.
WEAK_FIELDS = {"bmode": {"shape", "lobulation", "us_margin", "echo", "homogeneity", "posterior"},
               "cdfi": {"flow_presence", "abundance", "distribution", "pattern"}}
STAGES = ("structure", "visual", "clinical", "aux_answer", "reason", "formal_answer")
WEIGHTS = (0.20, 1.0, 0.5, 1.0, 0.5, 1.0)


def stable(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def load_cohorts(manifest, splits, expected=COUNTS):
    required = INPUT_KEYS | {"patient_id", "subtype", "slots_json", "flags_json"}
    cases = {}
    with Path(manifest).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not required <= set(reader.fieldnames or ()) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("manifest columns are incomplete or duplicated")
        for line, row in enumerate(reader, 2):
            if None in row or any(row[k] is None for k in required):
                raise ValueError(f"malformed manifest line {line}")
            cid, pid = row["case_id"].strip(), row["patient_id"].strip()
            label = normalize_label(row["subtype"].strip())
            a, b = Path(row["volume_path"]), Path(row["image_path"])
            if (not re.fullmatch(r"[A-Za-z0-9_-]+", cid) or not pid or cid in cases or label not in LABELS
                    or a.name != cid + ".nrrd" or b.suffix.lower() != ".png"
                    or not b.name.startswith("CDFI_") or a.parent.resolve() != b.parent.resolve()):
                raise ValueError(f"invalid identifiers, label or image pair at manifest line {line}")
            cases[cid] = {**row, "case_id": cid, "patient_id": pid, "subtype": label}
    spec = json.loads(Path(splits).read_text(encoding="utf-8-sig"))["folds"]["0"]
    found, seen_ids, seen_patients = {}, set(), set()
    for group, counts in expected.items():
        seq = list(map(str, spec[group + "_case_ids"]))
        ids = set(seq)
        if len(seq) != len(ids) or ids & seen_ids or not ids <= cases.keys():
            raise ValueError(f"{group}: missing, duplicate or overlapping exams")
        rows = [cases[cid] for cid in seq]
        patients = {r["patient_id"] for r in rows}
        if patients & seen_patients or (len(rows), len(patients)) != counts:
            raise ValueError(f"{group}: unexpected cohort size or overlap at patient level")
        seen_ids |= ids
        seen_patients |= patients
        found[group] = rows
    if seen_ids != cases.keys():
        raise ValueError("Fold 0 does not exhaust the manifest")
    return found


def input_risks(row):
    note = row["outpatient_text"]
    cid = row["case_id"]
    return [key for key, flagged in (
        ("template_markers", INPUT_TAGS.search(note) or PLACEHOLDER in note),
        ("label_or_path_in_note", _LEAK.search(note)),
        ("identifier_in_note", PERSONAL.search(note) or
         (len(cid) >= 4 and re.search(r"(?<![0-9A-Za-z])" + re.escape(cid) + r"(?![0-9A-Za-z])", note))),
        ("embedded_reference_section", REFERENCE_SECTION.search(note)),
    ) if flagged]


def input_row(row):
    return {k: row[k] for k in INPUT_KEYS}


def prompt_text(path=PROMPT):
    p = Path(path).read_text(encoding="utf-8")
    if p.count(PLACEHOLDER) != 1:
        raise ValueError("expected exactly one outpatient placeholder")
    return p


def messages(row, prompt, images, arm="formal"):
    if set(row) != INPUT_KEYS or input_risks(row):
        raise ValueError("only screened, allow-listed inputs can enter Qwen")
    if len(images) != 2:
        raise ValueError("two images are required")
    content = [{"type": "image", "image": im} for im in images]
    note = row["outpatient_text"]
    if arm == "formal":
        text = prompt.replace(PLACEHOLDER, note, 1)
    elif arm == "direct":
        # Same case input, class definitions and answer format as formal V3,
        # without the mandatory evidence-writing task; Thinking stays on at inference.
        text = ("你正在完成涎腺肿瘤超声研究中的五分类任务。图1为灰阶超声，图2为彩色多普勒超声。"
                "门诊初诊原文位于输入末尾，仅作为病例资料。请使用中文，依据双图与门诊初诊原文鉴别。"
                "比较候选亚型的支持依据、反对依据和不确定性；不要把缺失信息当作阴性。"
                "完成鉴别后在思考区外只输出一个 <answer> 区块，其中只填唯一的大写亚型代码，并以 </answer> 结束。\n"
                "候选亚型为 ACC（腺样囊性癌）、BCA（基底细胞腺瘤）、MEC（黏液表皮样癌）、"
                "PA（多形性腺瘤）、WT（沃辛瘤，又称腺淋巴瘤）。\n\n"
                "门诊初诊原文\n<outpatient_text>\n" + note + "\n</outpatient_text>")
    elif arm == "label":
        # Separate label-only supervision; no fake or empty Thinking transcript.
        text = ("依据图1灰阶超声、图2彩色多普勒超声和初诊原文选择一个亚型。"
                "只输出唯一的大写代码，不输出解释。"
                "候选亚型为 ACC（腺样囊性癌）、BCA（基底细胞腺瘤）、MEC（黏液表皮样癌）、"
                "PA（多形性腺瘤）、WT（沃辛瘤，又称腺淋巴瘤）。\n"
                "<outpatient_text>\n" + note + "\n</outpatient_text>")
    else:
        raise ValueError("unknown prompt arm")
    return [{"role": "user", "content": [*content, {"type": "text", "text": text}]}]


def words_ok(value):
    return not (re.search(r"[A-Za-z]", UNIT.sub("", value)) or INPUT_TAGS.search(value))


def clinical_reference(row):
    note = REFERENCE_SECTION.split(row["outpatient_text"], maxsplit=1)[0]
    physical = PHYSICAL_SECTION.split(note, maxsplit=1)
    findings = physical[1] if len(physical) == 2 else ""
    # The duration rule is deliberately scoped to explicit history; no date
    # arithmetic or unsupported defaults, and ambiguity remains unsupervised.
    history = re.split(r"[。；;\n]", physical[0])
    history = "；".join(s for s in history if re.search(r"(?:发现|持续|出现|病程|主诉|包块|肿块)", s))
    values = {}
    for key, regex in CLINICAL_PATTERNS.items():
        scope = findings if key in PHYSICAL else history if key == "duration" else note
        hits = {m.group().strip() for m in regex.finditer(scope)}
        # Do not turn an explicitly doubtful correction into definite fact.
        if key in PHYSICAL and re.search(r"疑似|不确定|可能|待复核|尚难判断", scope):
            continue
        if len(hits) == 1:
            values[key] = hits.pop()
    return values


def training_refs(row, reviewed_visual=None):
    # Reuse the existing report-slot and flag handling; inject no gland
    # metadata into the actual clinical references.
    return_row = {**row, "gland_code": "PG"}
    values, origins = references(return_row)
    out, provenance = {}, {}
    for group, fields in WEAK_FIELDS.items():
        out[group] = {}
        provenance[group] = {}
        for key in FIELDS[group]:
            v = values[group].get(key)
            if key in fields and v and words_ok(v) and not OUTSIDE_SITE.search(v):
                out[group][key] = v
                provenance[group][key] = "weak_report:" + origins[group][key]
    if reviewed_visual:
        for group, fields in reviewed_visual.items():
            for key, value in fields.items():
                out[group][key] = value
                provenance[group][key] = "reviewed_frame"
    out["clinical"] = clinical_reference(row)
    provenance["clinical"] = dict.fromkeys(out["clinical"], "verbatim_outpatient")
    # If independent image review explicitly confirms absence, the conditional
    # attributes are inapplicable by definition; a report-only absence does
    # not claim the actual saved frame was assessable.
    if (provenance["cdfi"].get("flow_presence") == "reviewed_frame" and
        out["cdfi"]["flow_presence"] in {"无", "无血流", "未见血流", "未见血流信号"}):
        for key in ("abundance", "distribution", "pattern"):
            if provenance["cdfi"].get(key) == "reviewed_frame" and out["cdfi"][key] != "不适用":
                raise ValueError("reviewed no-flow target contradicts the reviewed flow attributes")
            out["cdfi"][key] = "不适用"
            provenance["cdfi"][key] = "reviewed_no_flow"
    return out, provenance


def target_layout(row, refs, kind, rationale=None, *, supervise_reasoning=False, legacy=False):
    """Exact continuation, character roles, and audit spans; no invented rationale.

    Legacy layout is used only for offline token-boundary comparison.
    """
    pieces, groups, spans = [], [], {}
    def emit(s, group=0, name=None):
        start = len(groups)
        pieces.append(s)
        groups.extend([group] * len(s))
        if name is not None:
            spans[name] = (start, len(groups))
    if kind == "label":
        emit(row["subtype"], 3, "aux_answer")
        return "".join(pieces), groups, False, spans
    if kind != "evidence":
        raise ValueError("unknown training view")
    def obj(group):
        emit("{")
        for i, key in enumerate(FIELDS[group]):
            if i:
                emit(",")
            emit(stable(key) + ":")
            val = refs[group].get(key)
            placeholder = "" if key == "other" else ("未提供" if group == "clinical" else "无法评估")
            encoded = stable(val if val is not None else placeholder)
            role = (2 if group == "clinical" else 1) if val is not None else -1
            name = f"{group}.{key}"
            emit(encoded[:1], role if legacy else 0, name+".open")
            emit(encoded[1:-1], role, name+".value")
            emit(encoded[-1:], role if legacy else 0, name+".close")
        emit("}")
    emit("<evidence>\n<visual>\n{")
    emit('"bmode":')
    obj("bmode")
    emit(',"cdfi":')
    obj("cdfi")
    emit("}\n</visual>\n<clinical>\n")
    obj("clinical")
    emit("\n</clinical>\n</evidence>\n<differential_reasoning>")
    if rationale is not None:
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("formal reasoning context cannot be empty")
        emit("\n")
        emit(rationale, 4 if supervise_reasoning or legacy else -1, "rationale")
        emit("\n")
        emit("</differential_reasoning>", 0, "reason_close")
        emit("\n")
        emit("</think>", 0, "think_close")
        emit("\n")
        emit("<answer>", 0, "answer_open")
        emit(row["subtype"], 3 if legacy else 5, "formal_answer")
        emit("</answer>", 0, "answer_close")
    return "".join(pieces), groups, rationale is not None, spans


def target(row, refs, kind, rationale=None, *, supervise_reasoning=False):
    text, roles, eos, _ = target_layout(row, refs, kind, rationale,
                                        supervise_reasoning=supervise_reasoning)
    return text, roles, eos


def read_review(path, ids):
    result = {}
    if not path:
        return result
    for line, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        rec = normalized_json(raw)
        if (not rec or not {"case_id", "reviewed"} <= rec.keys() or set(rec)-{"case_id", "reviewed", "visual", "differential_reasoning"}
            or rec["reviewed"] is not True or not isinstance(rec["case_id"], str)
            or rec["case_id"] not in ids or rec["case_id"] in result):
            raise ValueError(f"invalid or non-train review row {line}")
        v = rec.get("visual")
        if v is not None and (not isinstance(v, dict) or not v or set(v)-WEAK_FIELDS.keys() or any(
                not isinstance(fs, dict) or not fs or set(fs)-set(FIELDS[g]) or any(
                    not isinstance(x, str) or (not x.strip() and k != "other") or not words_ok(x) or
                    _LEAK.search(x) or OUTSIDE_SITE.search(x) for k, x in fs.items()
                ) for g, fs in v.items())):
            raise ValueError(f"invalid reviewed visual target at row {line}")
        reasoning = rec.get("differential_reasoning")
        if reasoning is not None and (not isinstance(reasoning, str) or not reasoning.strip() or
                                      INPUT_TAGS.search(reasoning) or PERSONAL.search(reasoning)):
            raise ValueError(f"invalid reviewed reasoning at row {line}")
        if reasoning is not None and (v is None or set(v) != set(WEAK_FIELDS) or any(set(v[g]) != set(FIELDS[g]) for g in WEAK_FIELDS)):
            raise ValueError(f"full reviewed reasoning requires all image fields in review row {line}")
        if v is None and reasoning is None:
            raise ValueError(f"review row {line} has no usable supervision")
        result[rec["case_id"]] = {"visual": v, "differential_reasoning": reasoning}
    return result


def balanced_smoke(rows, preferred=()):
    # Round-robin, distinct patients preferred. Annotation existence, not image
    # correctness, prioritizes boundary/flow variety for debugging.
    bins = {label: [] for label in LABELS}
    for row in rows:
        bins[row["subtype"]].append(row)
    out, pids = [], set()
    for pass_no in range(2):
        for label, options in bins.items():
            if not options:
                raise ValueError("smoke requires two exams per subtype")
            def order(row):
                fields = clinical_reference(row)
                slots = normalized_json(row.get("slots_json") or "{}") or {}
                flow = slots.get("cdfi_flow")
                complex_flow = int(isinstance(flow, dict) and bool(flow.get("distribution")))
                fmt = int("palpation_margin" in fields) if pass_no == 0 else int(len(fields) <= 3)
                return (row["patient_id"] in pids, row["case_id"] not in preferred, -fmt, -complex_flow, row["case_id"])
            chosen = min(options, key=order)
            options.remove(chosen)
            out.append(chosen)
            pids.add(chosen["patient_id"])
    return out


def evidence_coverage(rows, review):
    counts = Counter()
    for row in rows:
        _, provenance = training_refs(row, review.get(row["case_id"], {}).get("visual"))
        counts.update(f"{g}.{k}.{source.split(':')[0]}" for g, fields in provenance.items()
                      for k, source in fields.items())
    return dict(sorted(counts.items()))
