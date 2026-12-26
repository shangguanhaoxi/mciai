"""Strict Fold0 data contract and weak evidence target construction."""
from __future__ import annotations
import csv
import json
import re
import hashlib
from collections import Counter
from pathlib import Path

LABELS = ("ACC", "BCA", "MEC", "PA", "WT")
LABEL_NAMES = (
    ("腺样囊性癌", "Adenoid cystic carcinoma", "恶性"),
    ("基底细胞腺瘤", "Basal cell adenoma", "良性"),
    ("黏液表皮样癌", "Mucoepidermoid carcinoma", "恶性"),
    ("多形性腺瘤", "Pleomorphic adenoma", "良性"),
    ("Warthin 瘤（腺淋巴瘤）", "Warthin tumor", "良性"),
)
GROUPS = ("train", "validation", "test")
COUNTS = {"train": (233, 230), "validation": (79, 76), "test": (80, 77)}
FIELDS = {
    "bmode": ("shape", "lobulation", "us_margin", "echo", "homogeneity", "posterior", "other"),
    "cdfi": ("flow_presence", "abundance", "distribution", "pattern", "other"),
    "clinical": ("site", "age", "sex", "duration", "palpation_margin", "mobility", "texture", "tenderness", "other"),
}
STAGES = ("visual", "clinical", "reason", "label", "structure")
STAGE_WEIGHTS = (0.35, 0.10, 0.15, 0.40, 0.05)
GLANDS = {"PG": "腮腺", "SMG": "颌下腺"}
GLOSSARY = "\n".join(f"{k}：{zh} / {en}（{g}）" for k, (zh, en, g) in zip(LABELS, LABEL_NAMES))
TEMPLATE = (
    "图1为灰阶超声，图2为CDFI。请按以下词表完成同一次两阶段输出：\n"
    + GLOSSARY
    + "\n第一阶段只描述观察，不写候选病名、缩写或良恶性结论。分别记录超声边界和触诊边界，允许冲突。"
      "初诊所见不得冒充图像所见。血流分布和丰富度分别判断；看不清时说明无法判断，未提供的临床信息写未提供。"
      "可以补充可见细节，区分明确有、明确无、疑似。"
      "第二阶段只引用第一阶段记录的证据，简述支持、冲突或局限，不增添观察、不重复整段所见，并选一个亚型。"
      "仅输出按顺序排列的两个区块，每个区块内只放一个合法JSON对象。字段名如下：\n"
      "<evidence>\n"
    + json.dumps({g: dict.fromkeys(keys, "简短所见") for g, keys in FIELDS.items()}, ensure_ascii=False, separators=(",", ":"))
    + "\n</evidence>\n<assessment>\n"
      '{"basis":"简短依据","limitations":"局限","tumor_subtype":"唯一亚型代码"}'
      "\n</assessment>"
)
_EARLY = re.compile(
    r"腺样囊性癌|基底细胞腺瘤|[黏粘]液表皮样癌|多形性腺瘤|腺淋巴瘤|沃辛瘤|腺样囊性|"
    r"Warthin|pleomorphic adenoma|adenoid cystic carcinoma|basal cell adenoma|mucoepidermoid carcinoma|"
    r"(?<![A-Za-z])(?:ACC|BCA|MEC|PA|WT)(?![A-Za-z])|良性|恶性", re.I)
_LEAK = re.compile(
    r"腺样囊性癌|基底细胞腺瘤|[黏粘]液表皮样癌|多形性腺瘤|腺淋巴瘤|沃辛瘤|Warthin|"
    r"pleomorphic adenoma|adenoid cystic carcinoma|basal cell adenoma|mucoepidermoid carcinoma|"
    r"(?:术后病理|组织病理|病理(?:诊断|回报|结果|结论|证实))|"
    r"(?<![A-Za-z])(?:ACC|BCA|MEC|PA|WT)(?![A-Za-z])|"
    r"(?:/[^\s，。；]+){2,}|[A-Za-z]:\\|[A-Za-z0-9_/-]+\.(?:nrrd|png|jpg|jpeg)\b", re.I)
UNKNOWN = {"", "未提及", "未记载", "未提供", "无描述", "不详", "未知", "不适用", "无法判断", "无法评估", "待复核", "不明确", "null", "none", "na", "n/a", "-"}
UNCERTAIN = re.compile(r"疑似|可能|待复核|不能排除|不除外|无法判断|无法评估|难以判断|不确定")
_VIS_MAP = {"shape": "shape", "us_margin": "boundary", "echo": "echo_level",
            "homogeneity": "internal_homogeneity", "posterior": "posterior_echo"}
_ABUNDANCE = re.compile(r"不丰富|未见明显|较丰富|稍丰富|丰富|少许|少量|稀少|较少|较多|少量|未见")
_PATTERN = re.compile(r"(?:点(?:[、，和及]线|[、，和及]条)?|线|条|树枝|门|束|团|网)状|门样|斑片状")
_CLINICAL = {
    "age": r"(?<!\d)(?:[1-9]\d?|1[01]\d|120)\s*岁",
    "sex": r"(?:^|[，,。；;\s：:])(?:男性|女性|男|女)(?=$|[，,。；;\s：:])",
    "duration": r"(?:发现|持续|出现|病程)[^。；;\n]{0,25}?(?:\d+|[一二两三四五六七八九十半]+)\s*(?:天|日|周|个月|月|年)(?:余|左右)?",
    "palpation_margin": r"(?:触诊边界|边界|界限)[：:]?\s*(?:尚清楚|欠清楚|不清楚|清楚|尚清晰|欠清晰|不清晰|清晰|尚清|欠清|不清|清)",
    "mobility": r"(?:活动度|活动性|移动度)[：:]?\s*(?:良好|较差|稍差|一般|可|好|差|欠佳|尚可)|(?:活动|移动)(?:良好|欠佳|受限|不佳)|固定",
    "texture": r"质(?:地)?[：:]?\s*(?:中等偏硬|中等|较硬|偏硬|稍硬|较软|偏软|稍软|韧|硬|软|中)",
    "tenderness": r"无明显压痛|未见压痛|无压痛|有压痛|轻度压痛|触痛明显|无触痛|触痛阳性|压痛阳性|压痛阴性|压痛（[+－-]）",
}
def normalize_label(value):
    return "WT" if value == "Warthin" else value

def map_object(raw):
    if not raw:
        return {}
    obj = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(obj, dict):
        raise ValueError("expected an object")
    return obj

def read_data(manifest, splits, *, expected=COUNTS):
    required = {"case_id", "patient_id", "gland_code", "subtype", "outpatient_text",
                "image_path", "volume_path", "slots_json", "flags_json", "report_text"}
    cases, errors = {}, []
    with Path(manifest).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if required.difference(reader.fieldnames or ()):
            raise ValueError("manifest has missing required columns: " + ", ".join(sorted(required.difference(reader.fieldnames or ()))))
        for i, row in enumerate(reader, 2):
            cid, uid = row["case_id"].strip(), row["patient_id"].strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]+", cid) or not uid or cid in cases:
                errors.append((i, "empty, invalid, or duplicate identifiers"))
                continue
            row.update(case_id=cid, patient_id=uid, subtype=normalize_label(row["subtype"].strip()))
            cases[cid] = row
            if row["gland_code"] not in GLANDS or row["subtype"] not in LABELS:
                errors.append((i, "invalid gland or subtype"))
            clinical = row["outpatient_text"].strip()
            if not clinical or _LEAK.search(clinical) or re.search(r"(?<!\d)" + re.escape(cid) + r"(?!\d)", clinical):
                errors.append((i, "empty outpatient note or possible input leakage"))
            p, q = Path(row["volume_path"]), Path(row["image_path"])
            if p.name != cid+".nrrd" or not q.name.startswith("CDFI_") or q.suffix.lower() != ".png" or p.parent.resolve() != q.parent.resolve():
                errors.append((i, "wrong B-mode/CDFI pair"))
            try:
                map_object(row["slots_json"]); map_object(row["flags_json"])
            except ValueError:
                errors.append((i, "malformed private reference metadata"))
    if errors:
        raise ValueError(f"Manifest rejected; CSV line numbers and reasons only: {errors}")
    spec = json.loads(Path(splits).read_text())["folds"]["0"]
    cohorts, uids, cids = {}, set(), set()
    for split in GROUPS:
        ids = list(map(str, spec[split+"_case_ids"]))
        if len(set(ids)) != len(ids) or cids.intersection(ids) or not set(ids) <= cases.keys():
            raise ValueError(f"{split}: invalid or overlapping case IDs")
        cohort = [cases[cid] for cid in ids]
        patients = {r["patient_id"] for r in cohort}
        actual = (len(cohort), len(patients))
        if uids.intersection(patients) or actual != expected[split]:
            raise ValueError(f"{split}: patient isolation or count mismatch (found {actual}, expected {expected[split]})")
        cids.update(ids); uids.update(patients)
        cohorts[split] = cohort
    if set(cases) != cids:
        raise ValueError("Fold0 does not exhaust the manifest")
    return cohorts

def audit_images(cohorts, image_loader):
    details, sizes = [], Counter()
    for name, cohort in cohorts.items():
        for i, row in enumerate(cohort, 1):
            try:
                g, c = image_loader(row)
                sizes[f"{g.size[0]}x{g.size[1]}/{c.size[0]}x{c.size[1]}"] += 1
            except (OSError, ValueError, RuntimeError) as exc:
                details.append((name, i, type(exc).__name__))
    if details:
        raise ValueError(f"Paired-image preflight failed (split, position, error): {details}")
    return dict(sizes)

INFERENCE_KEYS = ("case_id", "gland_code", "outpatient_text", "image_path", "volume_path")

def inference_inputs(row):
    return {k:row[k] for k in INFERENCE_KEYS}

def query(row, load_images):
    gray, color = load_images(row)
    # Only the allow-listed clinical payload and detached image objects enter the processor.
    clinical = row["outpatient_text"].strip()
    return [{"role": "user", "content": [
        {"type": "text", "text": TEMPLATE + "\n图1（灰阶）："},
        {"type": "image", "image": gray},
        {"type": "text", "text": "图2（CDFI）："},
        {"type": "image", "image": color},
        {"type": "text", "text": f"部位：{GLANDS[row['gland_code']]}\n门诊初诊：{clinical}"}
    ]}]

def known(v):
    if not isinstance(v, str) or v.strip().lower() in UNKNOWN or UNCERTAIN.search(v) or _EARLY.search(v):
        return False
    # Exclude visibly corrupted weak text before teacher forcing; not a training loss.
    return not (len(v) >= 64 and re.search(r"(.{22,256})\1{2,}|(.)\2{31,}", v, re.S))

def references(row):
    """Only explicit, attributable V3 facts; unknown fields never become negatives."""
    slots, flags = map_object(row.get("slots_json")), map_object(row.get("flags_json"))
    refs = {g: {} for g in FIELDS}
    provenance = {g: {} for g in FIELDS}
    blocked = set()
    flagged = lambda k: flags.get(k) is True
    if any(flagged(k) for k in ("needs_manual_check", "flag_needs_manual_check", "flag_multi_lesion", "flag_postop")):
        blocked.update(("bmode", "cdfi"))
    if flagged("flag_special_cdfi"):
        blocked.add("cdfi")
    uncertain = flags.get("uncertain_fields", ())
    if not isinstance(uncertain, (list, tuple)) or any(not isinstance(v, str) for v in uncertain):
        blocked.update(("bmode", "cdfi"))
        uncertain = ()
    def add(group, key, val, source):
        if group not in blocked and key not in uncertain and source not in uncertain and source.split(".")[-1] not in uncertain and known(val):
            refs[group][key] = val.strip()
            provenance[group][key] = source
    for dest, origin in _VIS_MAP.items():
        add("bmode", dest, slots.get(origin), f"v3.slots.{origin}")
    shape = refs["bmode"].get("shape", "")
    if "分叶" in shape:
        add("bmode", "lobulation", "未见分叶" if re.search(r"未见(?:明显)?分叶|无(?:明显)?分叶", shape) else "见分叶", "v3.slots.shape")
    if known(slots.get("cystic_anechoic")):
        add("bmode", "other", "无回声区："+slots["cystic_anechoic"], "v3.slots.cystic_anechoic")
    if known(slots.get("calcification_hyperechoic")) and "other" not in refs["bmode"]:
        add("bmode", "other", "强回声："+slots["calcification_hyperechoic"], "v3.slots.calcification_hyperechoic")
    flow = slots.get("cdfi_flow") or {}
    if not isinstance(flow, dict):
        flow = {}
    fs = "v3.slots.cdfi_flow."
    if flow.get("present") is True:
        add("cdfi", "flow_presence", "可见血流信号", fs+"present")
        add("cdfi", "distribution", flow.get("distribution"), fs+"distribution")
        desc = flow.get("richness_and_pattern")
        if known(desc):
            a, p = _ABUNDANCE.search(desc), _PATTERN.search(desc)
            if a:
                add("cdfi", "abundance", a.group(), fs+"richness_and_pattern")
            if p:
                add("cdfi", "pattern", p.group(), fs+"richness_and_pattern")
    elif flow.get("present") is False:
        add("cdfi", "flow_presence", "未见明显血流信号", fs+"present")
    note = row["outpatient_text"]
    add("clinical", "site", GLANDS[row["gland_code"]], "outpatient.gland_code")
    for dest, pattern in _CLINICAL.items():
        # Boundary, mobility, texture and tenderness are physical-exam fields, never ultrasound.
        scope = note
        if dest in {"palpation_margin", "mobility", "texture", "tenderness"}:
            tails = re.split(r"(?:专科检查|专科查体|体格检查|触诊)[：:]", note, maxsplit=1)
            scope = re.split(r"(?:辅助检查|超声检查|超声|病理|影像)[：:]", tails[1], maxsplit=1)[0] if len(tails) > 1 else ""
        hits = {m.group().strip(" ,，。；;：:") for m in re.finditer(pattern, scope)}
        if len(hits) == 1:
            add("clinical", dest, hits.pop(), "outpatient.text")
    return refs, provenance

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def target(row):
    """String and character group map. Missing values including quotes are masked."""
    refs, sources = references(row)
    pieces, groups = [], []
    def emit(s, group=4):
        pieces.append(s); groups.extend([group]*len(s))
    def value(x, group):
        emit(json.dumps(x, ensure_ascii=False), group if x else -1)
    emit("<evidence>\n{")
    for i, (g, keys) in enumerate(FIELDS.items()):
        if i: emit(",")
        emit(json.dumps(g)+":{")
        for j, k in enumerate(keys):
            if j: emit(",")
            emit(json.dumps(k)+":")
            value(refs[g].get(k, ""), 1 if g == "clinical" else 0)
        emit("}")
    emit("}\n</evidence>\n<assessment>\n{\"basis\":")
    # No verified diagnostic rationale is present in the repository or V3.
    value("", 2)
    emit(",\"limitations\":")
    value("", 2)
    emit(",\"tumor_subtype\":\"")
    emit(row["subtype"], 3)
    emit("\"}\n</assessment>")
    text = "".join(pieces)
    return text, groups, sources

def early_diagnosis(evidence):
    return bool(_EARLY.search(json.dumps(evidence, ensure_ascii=False))) if evidence else False
