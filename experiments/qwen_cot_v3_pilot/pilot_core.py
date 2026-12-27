"""Frozen V3-Pilot contract; no model training, validation or test generation."""
from __future__ import annotations
import csv, hashlib, io, itertools, json, re, sys, unicodedata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"qwen_cot_v2"))
from run_v2 import FIELDS, GLANDS, LABELS, UNKNOWN, diagnostic_terms, has_non_allowed_latin, normalized_json
from contract import _CLINICAL, references, sha

VISUAL={k:FIELDS[k] for k in ("bmode","cdfi")}
IMAGE_KEYS=("case_id","volume_path","image_path")
SUPERVISED={"bmode":("shape","lobulation","us_margin","echo","homogeneity","posterior"),
            "cdfi":("flow_presence","distribution","abundance")}
COUNTS={"ACC":(13,13),"BCA":(21,21),"MEC":(13,11),"PA":(151,150),"WT":(35,35)}
VISUAL_PROMPT=(
    "图1是灰阶超声，图2是彩色多普勒。只据静态图像写全局肉眼可见征象。不写临床信息、报告、诊断、病名或亚型。"
    "不能判断则写无法评估；视觉阴性与无法评估分开。区分血流有无、丰富度、位置和形式。"
    "未核实的信息不猜测，补充见于图像的描述可写入对应的other。只输出下面两个对象组成的JSON，不要解释、标记或额外字段。"
    "固定字段名不变，值用中文，允许数字和必要计量单位。\n"
    +json.dumps({k:dict.fromkeys(v,"") for k,v in VISUAL.items()},ensure_ascii=False,separators=(",",":"))
)
SCORE_PROMPT=(
    "依据请求中可用的视觉资料和以下已整理的21字段证据，选择一个病理亚型。空白项表示没有提供。"
    "附图时图1灰阶、图2彩色多普勒。只输出一个类别代码：ACC（腺样囊性癌）、BCA（基底细胞腺瘤）、"
    "MEC（黏液表皮样癌）、PA（多形性腺瘤）、WT（沃辛瘤）。不要输出解释。"
)
IMG_FIELDS=set(IMAGE_KEYS)
A_CAP=8
CUTOFF=1/3
DELTA=.2

def stable(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
def digest(v):
    return hashlib.sha256(stable(v).encode()).hexdigest()
def seed_for(global_seed,case_id,ordinal):
    return int(digest([global_seed,case_id,ordinal])[:16],16)

def train_ids(splits):
    f=json.loads(Path(splits).read_text(encoding="utf-8-sig"))["folds"]["0"]
    ids=list(map(str,f["train_case_ids"]))
    if len(ids)!=233 or len(set(ids))!=233:
        raise ValueError("Expected the 233 distinct original Fold0 train exam IDs")
    for other in ("validation_case_ids","test_case_ids"):
        if set(ids).intersection(map(str,f[other])):
            raise ValueError("Fold0 train overlaps held-out IDs")
    return ids

def selected_csv(path, ids, columns=None):
    """Only materialize allowed records. Unselected lines are streamed for CSV
    quote framing and first-column routing, never interpreted as private fields."""
    wanted=set(ids); found={}
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        header=next(csv.reader([next(stream)]))
        if not header or header[0]!="case_id" or len(set(header))!=len(header):
            raise ValueError("Expected canonical CSV with case_id first and unique headers")
        if columns and not set(columns)<=set(header):
            raise ValueError("Manifest missing required columns")
        pending=False; keep=False; buf=[]; key=None
        for line in stream:
            state=line.count('"')%2
            if not pending:
                match=re.match(r'^"?([A-Za-z0-9_-]+)"?,',line)
                if not match:
                    raise ValueError("Bad initial CSV record framing")
                key=match.group(1); keep=key in wanted; buf=[]
            pending=bool(pending ^ state)
            if keep:
                buf.append(line)
            if not pending and keep:
                vals=next(csv.reader(io.StringIO("".join(buf),newline=""),strict=True))
                if len(vals)!=len(header) or key in found or vals[0]!=key:
                    raise ValueError("Malformed or duplicated selected exam")
                row=dict(zip(header,vals,strict=True))
                found[key]={k:row[k] for k in columns} if columns else row
        if pending or set(found)!=wanted:
            raise ValueError("Incomplete CSV or selected cohort")
    return [found[c] for c in ids]

def verify_full_train(rows):
    pts={r["patient_id"] for r in rows}
    if "" in pts or len(rows)!=233 or len(pts)!=230:
        raise ValueError("Expected 233 exams / 230 train patients")
    for y,(n,p) in COUNTS.items():
        q=[r for r in rows if label(r)==y]
        if len(q)!=n or len({r["patient_id"] for r in q})!=p:
            raise ValueError("Training subtype distribution differs from the audited cohort")

def label(row):
    v=row["subtype"].strip()
    if v=="Warthin":v="WT"
    if v not in LABELS: raise ValueError("Unknown train label")
    return v

def verified_source(manifest,splits,adapter,reference_manifest,ids):
    p=Path(adapter)
    ident=json.loads((p/"v1_training_identity.json").read_text())
    if p.name!="checkpoint-02" or ident.get("kind")!="cot_v1_sft" or ident.get("epoch")!=2:
        raise ValueError("Only the verified full V1 checkpoint-02 is supported")
    ident_data=ident["data"]
    if ident_data["splits_sha256"]!=sha(splits):
        raise ValueError("Split SHA differs from the checkpoint training split")
    actual=sha(manifest)
    if actual==ident_data["manifest_sha256"]:
        return dict(manifest_sha256=actual,training_manifest_sha256=actual,kind="exact")
    if reference_manifest is None or sha(reference_manifest)!=ident_data["manifest_sha256"]:
        raise ValueError("Manifest SHA mismatch: provide --reference-manifest whose bytes match checkpoint training metadata")
    # No loose path-only bypass: every train field except canonical path and
    # each original paired image byte must compare equal.
    a=selected_csv(manifest,ids);b=selected_csv(reference_manifest,ids)
    omit={"image_path","volume_path"}
    for old,new in zip(b,a,strict=True):
        if {k:v for k,v in old.items() if k not in omit}!={k:v for k,v in new.items() if k not in omit}:
            raise ValueError("Training metadata changed; cannot establish a path-only relocation")
        for k in omit:
            x,y=Path(old[k]),Path(new[k])
            if x.name!=y.name or sha(x)!=sha(y):
                raise ValueError("Rebased paired-image names or content differ")
    return dict(manifest_sha256=actual,training_manifest_sha256=ident_data["manifest_sha256"],
                kind="verified_train_fields_and_image_bytes")

def clinical(row):
    """One deterministic extraction from the first note. Never reads reports/y."""
    text=row["outpatient_text"]
    result=dict.fromkeys(FIELDS["clinical"],"未提供")
    result["site"]=GLANDS.get(row["gland_code"],"未提供")
    tails=re.split(r"(?:专科检查|专科查体|体格检查|触诊)[：:]",text,maxsplit=1)
    phys=re.split(r"(?:辅助检查|超声检查|超声|病理|影像)[：:]",tails[1],maxsplit=1)[0] if len(tails)>1 else ""
    present=set()
    for k,pat in _CLINICAL.items():
        scope=phys if k in ("palpation_margin","mobility","texture","tenderness") else text
        matches={m.group().strip(" ,，。；;：:") for m in re.finditer(pat,scope)}
        if len(matches)==1:
            fragment=matches.pop()
            if not diagnostic_terms(fragment):
                result[k]=fragment;present.add(fragment)
    # Conservatively preserve short, direct examination snippets if a related
    # field was not captured; do not replay whole raw notes or unscoped histories.
    fragments=[]
    for seg in re.split(r"[；。;\n，]",phys):
        seg=seg.strip()
        if (0<len(seg)<=36 and re.search(r"边界|活动|移动|质地|压痛|触痛",seg)
            and not any(x in seg for x in present) and not diagnostic_terms(seg)
            and not re.search(r"住院|姓名|电话|编号|病理|超声|诊断|术后",seg)):
            fragments.append(seg)
    if fragments:result["other"]="；".join(dict.fromkeys(fragments[:3]))
    return result

_VISUAL_END=re.compile(r"[ \t\r\n]*<\|(?:im_end|endoftext)\|>\Z")
_VISUAL_FENCE=re.compile(r"\A```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\Z",re.S|re.I)
_VISUAL_TAG=re.compile(r"\A<evidence>\s*(.*?)\s*</evidence>\Z",re.S)

def unwrap_visual(raw):
    # Only peel an entire recognized envelope (max one fence and one tag).
    # No scanning for a JSON-looking substring inside prose or another object.
    text=_VISUAL_END.sub("",raw.strip(),count=1).strip()
    seen=set()
    for _ in range(2):
        for name,pattern in (("fence",_VISUAL_FENCE),("evidence",_VISUAL_TAG)):
            m=pattern.fullmatch(text)
            if m:
                if name in seen:return None
                seen.add(name)
                text=m.group(1).strip()
                break
        else:break
    return text

def parse_visual(raw,finish):
    if finish!="eos":return finish,None
    if "<think>" in raw or "</think>" in raw:return "unexpected_thinking",None
    payload=unwrap_visual(raw)
    e=normalized_json(payload) if payload is not None else None
    if e is None or set(e)!=set(VISUAL) or any(
            not isinstance(e[g],dict) or set(e[g])!=set(fs) or any(not isinstance(e[g][f],str) for f in fs)
            for g,fs in VISUAL.items()):
        return "invalid_format",None
    if diagnostic_terms(e) or re.search(r"触诊|初诊|患者(?:年龄|为[男女])|[0-9]{1,3}岁",raw):
        return "diagnostic_or_clinical_leak",None
    if any(has_non_allowed_latin(x) for group in e.values() for x in group.values()):
        return "language_violation",None
    return "valid",e

# Strict, versioned lexical normalization. No probabilistic semantic guesses.
# Values retain polarity, family and degree rather than deleting modifiers.
TERMS={
"shape":{"规则":("regular","full"),"椭圆":("oval","full"),"圆":("round","full"),"欠规则":("irregular","mild"),
         "稍欠规则":("irregular","mild"),"不规则":("irregular","full"),"尚规则":("regular","near")},
"lobulation":{"分叶":("present","full"),"浅分叶":("present","shallow"),"多分叶":("present","multi"),
              "无分叶":("absent","full"),"未见分叶":("absent","full"),"未见明显分叶":("absent","near")},
"us_margin":{"清":("clear","full"),"清晰":("clear","full"),"清楚":("clear","full"),"尚清":("clear","near"),
             "欠清":("unclear","mild"),"欠清晰":("unclear","mild"),"不清":("unclear","full"),"不清晰":("unclear","full"),
             "模糊":("unclear","full"),"部分欠清":("unclear","partial")},
"echo":{"低回声":("low","full"),"稍低回声":("low","mild"),"极低回声":("low","strong"),
        "等回声":("iso","full"),"高回声":("high","full"),"强回声":("high","full"),"稍强回声":("high","mild"),
        "无回声":("anechoic","full"),"混合回声":("mixed","full"),"囊实混合回声":("mixed","cystic-solid")},
"homogeneity":{"均匀":("uniform","full"),"均质":("uniform","full"),"尚均匀":("uniform","near"),
               "欠均匀":("heterogeneous","mild"),"不均匀":("heterogeneous","full"),"不均质":("heterogeneous","full"),
               "稍欠均匀":("heterogeneous","mild"),"粗糙、不均匀":("heterogeneous","coarse"),
               "粗糙、欠均匀":("heterogeneous","coarse"),"杂乱":("heterogeneous","chaotic")},
"posterior":{"增强":("enhanced","full"),"稍增强":("enhanced","mild"),"明显增强":("enhanced","strong"),
             "衰减":("attenuated","full"),"稍衰减":("attenuated","mild"),"未见明显改变":("unchanged","full"),
             "无明显改变":("unchanged","full"),"无改变":("unchanged","full")},
"flow_presence":{"有":("present","full"),"可见":("present","full"),"可见血流信号":("present","full"),
                 "见血流信号":("present","full"),"可见血流":("present","full"),"可见少许血流":("present","few"),
                 "无":("absent","full"),"未见":("absent","near"),"未见血流":("absent","full"),
                 "未见明显血流":("absent","near"),"未见明显血流信号":("absent","near"),"无血流":("absent","full")},
"abundance":{"丰富":("rich","full"),"较丰富":("rich","moderate"),"稍丰富":("rich","mild"),
             "少许":("sparse","full"),"少量":("sparse","full"),"稀少":("sparse","sparse"),
             "不丰富":("sparse","nonrich"),"较少":("sparse","moderate"),"较多":("rich","moderate")},
"pattern":{"点状":("dotted","full"),"线状":("linear","full"),"条状":("linear","full"),
           "点、线状":("dotted-linear","full"),"点、条状":("dotted-linear","full"),"门样":("hilar","full")},
}
RENDER={}
for field,vals in TERMS.items():
    RENDER[field]={}
    for zh,v in vals.items(): RENDER[field].setdefault(v,zh)
PREFIX={
    "shape":r"^(?:病灶|肿块)?(?:形态|轮廓)?(?:为|呈)?",
    "lobulation":r"^(?:呈|见|可见)","us_margin":r"^(?:病灶|肿块)?(?:超声)?(?:边缘|边界)(?:为|呈)?",
    "echo":r"^(?:呈|表现为)","homogeneity":r"^(?:内部|内)?(?:回声|内部回声)",
    "posterior":r"^后方(?:回声|声效)?","abundance":r"^(?:血流信号|血流)(?:为|呈)?",
    "pattern":r"^(?:见|可见|呈)"
}
def norm(field,raw):
    s=unicodedata.normalize("NFKC",str(raw)).strip().strip("。；;，,")
    s=re.sub(r"\s+","",s)
    if s.lower() in UNKNOWN or s in ("未知","不确定","不可评估","看不清"):return ("unknown",)
    if any(x in s for x in ("疑似","可能","不除外","不能排除")):return ("uncertain",s)
    if field=="distribution":
        s=re.sub(r"^(?:血流(?:信号)?(?:分布|位于|在)|(?:见|可见))","",s)
        s=re.sub(r"(?:可见|见)?(?:血流|血流信号)$","",s)
        s=s.replace("内部","内").replace("外周","周边").replace("周缘","周边").replace("外围","周边")
        s=s.replace("、","及").replace("和","及").replace("与","及")
        if s in ("内及周边","周边及内","内及外周"):return ("known","inside+peripheral","full")
        if s in ("内","周边","仅内","仅周边"):
            return ("known","inside" if "内" in s else "peripheral","only" if "仅" in s else "full")
        return ("review",)
    if field in PREFIX:s=re.sub(PREFIX[field],"",s)
    if field=="shape":s=re.sub(r"[,，、](?:呈|略呈|见)?(?:浅|深|多)?分叶(?:形|状)?$","",s)
    if field=="lobulation":s=re.sub(r"[形状]$","",s)
    if field in ("shape",):s=re.sub(r"[形状]$","",s)
    if field=="abundance":s=re.sub(r"(?:血流信号|血流)$","",s)
    if field=="pattern":s=re.sub(r"(?:血流信号|血流)$","",s);s=s.replace("和线","、线").replace("及线","、线")
    if field=="echo" and s.startswith("混合回声(") and s.endswith(")"):
        sub=s.removeprefix("混合回声(").removesuffix(")")
        return ("known","mixed",sub)
    if field=="other":
        m=re.fullmatch(r"(?:见|可见)?(?:片状|小片状|散在)?(?:无回声区|强回声灶|点状强回声|粗大钙化)",s)
        if m:return ("known",s,"full")
        # Canonicalize interpretable measurement units. Still unverified in B.
        m=re.fullmatch(r"(?:大小(?:约)?|直径(?:约)?)?(\d+(?:\.\d+)?)(cm|mm)",s)
        if m:
            from decimal import Decimal
            x=Decimal(m[1])*(10 if m[2]=="cm" else 1)
            return ("known","measurement_mm",format(x.normalize(),"f"))
        return ("review",)
    value=TERMS.get(field,{}).get(s)
    return ("known",*value) if value else ("review",)

def rendered(field,n):
    _,fam,degree=n
    if field=="distribution":
        value={"inside":"内部","peripheral":"周边","inside+peripheral":"内部及周边"}[fam]
        return ("仅" if degree=="only" else "")+value
    if field=="echo" and fam=="mixed" and (fam,degree) not in RENDER[field]:
        return f"混合回声（{degree}）"
    return RENDER[field][(fam,degree)]

def semantics(e):
    return {g:{f:norm(f,x) for f,x in group.items()} for g,group in e.items()}
def mask_for(row):
    ref,_=references(row)
    mask,excluded={},{}
    for g,fields in SUPERVISED.items():
        mask[g]={};excluded[g]={}
        for f in fields:
            if g=="cdfi" and f in ("distribution","abundance") and norm("flow_presence",ref[g].get("flow_presence",""))[1:2]==("absent",):
                excluded[g][f]="not_applicable_no_flow";continue
            n=norm(f,ref[g].get(f,""))
            if n[0]=="known":mask[g][f]=n
            else:excluded[g][f]="no_reliable_reference" if n[0]=="unknown" else "reference_needs_review"
    return mask,excluded

OPPOSITES={"shape":("regular","irregular"),"lobulation":("present","absent"),"us_margin":("clear","unclear"),
           "homogeneity":("uniform","heterogeneous"),"posterior":("enhanced","attenuated"),
           "flow_presence":("present","absent"),"abundance":("rich","sparse")}
def assess(field,ref,n):
    if n[0]=="unknown":return 1.,False,"omission",None
    if n[0]!="known":return None,False,"manual_review",None
    if n==ref:return 0.,False,"match",rendered(field,n)
    if field=="distribution":
        a,b=set(ref[1].split("+")),set(n[1].split("+"))
        if a&b:
            inter="+".join(sorted(a&b))
            return .5,False,"partial",rendered(field,("known",inter,"full"))
        if ref[2]==n[2]=="only":return 1.,True,"opposite",None
        return None,False,"manual_review",None
    if n[1]==ref[1]:
        if field in ("shape","us_margin","homogeneity","flow_presence","posterior","lobulation","echo","abundance"):
            return .5,False,"partial",None
    if field in OPPOSITES and {n[1],ref[1]}==set(OPPOSITES[field]):
        uncertain_degrees={"near","partial","mild","nonrich"}
        if not ({n[2],ref[2]}&uncertain_degrees):return 1.,True,"opposite",None
    if field=="echo" and {n[1],ref[1]} in ({"low","high"},{"iso","anechoic"}):
        if n[2]==ref[2]=="full":return 1.,True,"opposite",None
    return None,False,"manual_review",None
def grade(semantic,mask):
    items={};by={};v={g:{} for g in VISUAL};hard=omission=manual=False
    for g,refs in mask.items():
        ds=[]
        for f,r in refs.items():
            l,h,k,x=assess(f,tuple(r),semantic[g][f])
            items[f"{g}.{f}"]=dict(loss=l,contradiction=h,reason=k)
            hard|=h;omission|=k=="omission";manual|=l is None
            ds.append(l)
            if x is not None:v[g][f]=x
        by[g]=sum(ds)/len(ds) if ds and None not in ds else None
    d=max(by.values()) if None not in by.values() else None
    # Explicit no-flow conflicts with an asserted positive location/abundance.
    cf=semantic["cdfi"]
    conflict=(cf["flow_presence"][0]=="known" and cf["flow_presence"][1]=="absent"
              and any(cf[x][0]=="known" for x in ("distribution","abundance","pattern")))
    eligible=d is not None and d<=CUTOFF and not hard and not conflict
    return dict(fields=items,modality=by,maximum=d,hard=hard,omission=omission,
                manual=manual,internal_conflict=conflict,eligible=eligible,verified=v)

def evaluate_candidates(rows,mask):
    K=[];H=[];G=[];sem_seen={};score_seen={}
    for r in rows:
        if r["status"]!="valid":continue
        semantic=semantics(r["visual"])
        # Unresolved terms never distinguish two valid canonical groups by wording.
        key=digest({g:{f:n if n[0] in ("known","unknown") else ("unresolved",n[0])
                       for f,n in x.items()} for g,x in semantic.items()})
        quality=grade(semantic,mask)
        r.update(semantic=semantic,quality=quality,semantic_group=sem_seen.setdefault(key,r["ordinal"]))
        if r["semantic_group"]!=r["ordinal"]:continue
        K.append(r)
        if not quality["eligible"]:continue
        H.append(r)
        sk=digest(quality["verified"])
        r["scoring_group"]=score_seen.setdefault(sk,r["ordinal"])
        if r["scoring_group"]==r["ordinal"]:G.append(r)
    return K,H,G

def a_pairs(k):
    pairs=[]
    for x,y in itertools.combinations(k,2):
        if x["quality"]["eligible"]==y["quality"]["eligible"]:continue
        p,n=(x,y) if x["quality"]["eligible"] else (y,x)
        q=n["quality"]
        if q["maximum"] is None or q["internal_conflict"] or not(q["hard"] or (q["omission"] and q["maximum"]>CUTOFF)):continue
        pairs.append(dict(chosen=p["ordinal"],rejected=n["ordinal"],hard=q["hard"],
                          max_distortion_improvement=q["maximum"]-p["quality"]["maximum"]))
    return sorted(pairs,key=lambda r:(not r["hard"],-r["max_distortion_improvement"],r["chosen"],r["rejected"]))

def atoms(e):
    return {(g,f,v0) for g,items in e.items() for f,v in items.items()
            for v0 in (v.split("及") if f=="distribution" and "及" in v else [v])}
def b_pairs(g,scores,truth):
    result=[]
    for x,y in itertools.combinations(g,2):
        i,j=x["ordinal"],y["ordinal"]
        a,b=scores.get(i),scores.get(j)
        if a is None or b is None:continue
        v,w=a["logp"][truth],b["logp"][truth]
        p,n=(x,y) if v>=w else (y,x)
        d=abs(v-w)
        high,low=atoms(p["quality"]["verified"]),atoms(n["quality"]["verified"])
        result.append(dict(chosen=p["ordinal"],rejected=n["ordinal"],delta=d,meets_delta=d>=DELTA,
                           deletion_only=high<low,distortion_increases=p["quality"]["maximum"]>n["quality"]["maximum"]))
    return sorted(result,key=lambda r:(-r["delta"],r["chosen"],r["rejected"]))
