"""Conservative field audit: weak visual reports, scoped textual facts, and independent review."""
import csv
import re
import secrets
from collections import Counter
from random import SystemRandom

from data_v3 import FIELDS, OUTSIDE_SITE, PHYSICAL_SECTION, REFERENCE_SECTION, training_refs
from evaluate_v3 import clean, rate, shape_distortion

NA = {"未提供":"not_provided", "未记载":"not_provided", "未提及":"not_provided",
      "无法评估":"unassessable", "不可评估":"unassessable", "无法判断":"unassessable",
      "不适用":"not_applicable", "未知":"uncertain", "待复核":"uncertain"}
MARGIN = {"清":"清晰","清楚":"清晰","尚清":"尚清晰","尚清楚":"尚清晰",
          "欠清":"欠清晰","欠清楚":"欠清晰","不清":"不清晰","不清楚":"不清晰"}
SYN = {"lobulation":{"无":"无分叶","未见分叶":"无分叶","有分叶":"见分叶"},
       "homogeneity":{"均质":"均匀","不均质":"不均匀"},
       "flow_presence":{"有":"可见血流","可见":"可见血流","可见血流信号":"可见血流",
                        "无":"无血流","未见血流":"无血流","未见血流信号":"无血流","无血流信号":"无血流"},
       "sex":{"男生":"男","男性":"男","女性":"女","女生":"女"},
       "tenderness":{"压痛阴性":"无压痛","压痛阳性":"有压痛"}}
OPPOSITE = {"shape":({"规则"},{"不规则","极不规则"}),
            "lobulation":({"无分叶"},{"见分叶","浅分叶","深分叶","多分叶"}),
            "us_margin":({"清晰"},{"不清晰","欠清晰"}),"palpation_margin":({"清晰"},{"不清晰","欠清晰"}),
            "posterior":({"增强","后方增强"},{"衰减","减弱","后方衰减","后方减弱"}),
            "homogeneity":({"均匀"},{"欠均匀","不均匀"}),"echo":({"低回声"},{"高回声","强回声"}),
            "flow_presence":({"无血流"},{"可见血流"}),
            "abundance":({"丰富","较丰富"},{"少许","少量","稀少"}),
            "sex":({"女"},{"男"}),"tenderness":({"无压痛"},{"有压痛","明显压痛","轻度压痛"})}
FIELDS_ALL = [(g,f) for g,fs in FIELDS.items() for f in fs] + [
    ("cdfi","distribution_inside"),("cdfi","distribution_peripheral")]
STATES = ("parse_failed","empty","not_provided","unassessable","not_applicable","uncertain","answer")
EXPLICIT_CHOICE = re.compile(r"(?:最终(?:选择|考虑|诊断|倾向)|首选|最可能)[：:\s]{0,5}(ACC|BCA|MEC|PA|WT|腺样囊性癌|基底细胞腺瘤|[黏粘]液表皮样癌|多形性腺瘤|沃辛瘤|腺淋巴瘤)")
NAMES = {"腺样囊性癌":"ACC","基底细胞腺瘤":"BCA","黏液表皮样癌":"MEC","粘液表皮样癌":"MEC",
         "多形性腺瘤":"PA","沃辛瘤":"WT","腺淋巴瘤":"WT"}


def state(x, valid=True):
    if not valid:
        return "parse_failed"
    value = clean(x)
    if not value:
        return "empty"
    return NA.get(value, "uncertain" if re.search(r"疑似|不确定|可能",value) else "answer")


def normalize(f,x):
    y=clean(x)
    if f in ("us_margin","palpation_margin"):
        y=re.sub(r"^(?:超声|触诊|查体)?(?:边界|边缘|界限)","",y)
        return MARGIN.get(y,y)
    return SYN.get(f,{}).get(y,y)


def location(x,side):
    if state(x)!="answer":
        return None
    v=clean(x)
    inside=r"(?:内部|中心|中央|病灶内|瘤内|肿物内|结节内)"
    rim=r"(?:周边|周缘|外周|外围|边缘|周围)"
    own,other=(inside,rim) if side=="inside" else (rim,inside)
    if re.search(r"(?:无|未见|没有)"+own+r"(?:血流|信号|$)",v):
        return False
    if re.fullmatch(r"(?:仅|只)(?:见|有|位于|在)?"+other+r"(?:血流|信号)?",v):
        return False
    if side=="peripheral" and v in {"仅内","仅见内","只在内"}:
        return False
    if re.search(own,v) or (side=="inside" and (v in {"内","仅内","仅见内","只在内"} or v.startswith(("内及","内和")))):
        return True
    return None


def outcome(f,pred,ref,s,side=None):
    if state(ref)!="answer" or (side and location(ref,side) is None):
        return None
    if s in {"parse_failed","empty","not_provided","unassessable","not_applicable"}:
        return "O"
    if s!="answer":
        return "U"
    if side:
        p,r=location(pred,side),location(ref,side)
        return "U" if p is None else "M" if p==r else "C"
    p,r=normalize(f,pred),normalize(f,ref)
    if p==r:
        return "M"
    opp=OPPOSITE.get(f)
    if (opp and any(p in opp[i] and r in opp[1-i] for i in (0,1))) or (
        f=="age" and re.fullmatch(r"\d+岁",p) and re.fullmatch(r"\d+岁",r)):
        return "C"
    return "U"


def literal_screen(row,f,value,ref,judge):
    if state(value)!="answer":
        return "not_filled"
    note=REFERENCE_SECTION.split(row["outpatient_text"],maxsplit=1)[0]
    if f in {"palpation_margin","mobility","texture","tenderness"}:
        parts=PHYSICAL_SECTION.split(note,maxsplit=1)
        note=parts[1] if len(parts)>1 else ""
    if judge=="C":
        return "conflicting_reference"
    if judge=="M" or clean(value) in clean(note):
        return "supported_literal"
    return "no_reference_support_review" if not ref else "nonverbatim_review"


def collect(cohort,ps,keys):
    counts={key:Counter() for key in FIELDS_ALL}
    modes={key:Counter() for key in FIELDS_ALL}
    audit,queue=[],[]
    reasoning=Counter()
    for row in cohort:
        cid=row["case_id"]
        p=ps.get(cid,{})
        vals=p.get("evidence",{})
        refs,origin=training_refs(row)
        flags=p.get("flags",{})
        warnings=[]
        for g,f in FIELDS_ALL:
            base,side=("distribution",f.split("_")[-1]) if f.startswith("distribution_") else (f,None)
            val,ref=vals.get(g,{}).get(base),refs[g].get(base)
            s=state(val,p.get("clinical_ok" if g=="clinical" else "visual_ok",False))
            j=None if f=="other" else outcome(f,val,ref,s,side)
            n=location(val,side) if side else normalize(f,val) if val is not None else None
            c=counts[g,f]
            c[s]+=1
            if j:
                c["R"]+=1
                c[j]+=1
            if s=="answer" and n is not None and f!="other":
                modes[g,f][str(n)]+=1
            if side and j:
                y=location(ref,side)
                c["positive" if y else "negative"]+=1
                c["positive_hit"]+=y is True and n is True
                c["negative_false_positive"]+=y is False and n is True
            lit=""
            if g=="clinical":
                lit=literal_screen(row,f,val,ref,j)
                c[lit]+=1
                if lit in {"conflicting_reference","no_reference_support_review","nonverbatim_review"}:
                    warnings.append(f"{g}.{f}:{lit}")
            if f=="other" and s=="answer":
                c["extra_review"]+=1
                if OUTSIDE_SITE.search(val):
                    c["cross_anatomy"]+=1
            audit.append(dict(study_case=keys[cid],group=g,field=f,prediction_original=val,prediction_normalized=n,
                              prediction_state=s,reference_original=ref,reference_source=origin[g].get(base),
                              evaluation=j,clinical_screen=lit,
                              shape_interval=shape_distortion(val,ref) if (g,f)==("bmode","shape") else None))
        diff=p.get("differential_reasoning") if p.get("reason_ok") else None
        hits=EXPLICIT_CHOICE.findall(diff or "")
        discrepancy=bool(hits and p.get("answer_ok") and NAMES.get(hits[-1],hits[-1])!=p.get("answer"))
        reasoning.update(parsed=int(bool(diff)), reinspection_cases=int(bool(flags.get("named_review_events"))),
                         reinspection_events=flags.get("named_review_events",0),
                         events_with_source=flags.get("review_events_with_source",0),
                         choice_conflict_candidates=int(discrepancy))
        warnings+=flags.get("cross_anatomy",[])+flags.get("possible_modality_mixing",[])
        warnings += [k for k in ("early_diagnosis","cdfi_conflict") if flags.get(k)]
        if discrepancy:
            warnings.append("possible_differential_final_choice_conflict")
        if diff or warnings:
            queue.append(dict(study_case=keys[cid], flags=sorted(set(warnings)),evidence=vals,differential=diff,
                              annotator_source="",annotator_disposition=""))
    table=[]
    for (g,f),c in counts.items():
        d=c["R"]
        assert d==sum(c[k] for k in "MCOU")
        top=modes[g,f].most_common(1)
        table.append(dict(group=g,field=f,reference_kind="scoped_outpatient" if g=="clinical" else "weak_report_proxy",
                          n=len(cohort),R=d,M=c["M"],C=c["C"],O=c["O"],U=c["U"],coverage=rate(c["M"]+c["C"],d),
                          match_all=rate(c["M"],d),match_judged=rate(c["M"],c["M"]+c["C"]),conflict=rate(c["C"],d),
                          omission=rate(c["O"],d),review_fraction=rate(c["U"],d),
                          top_prediction=top[0][0] if top else None,top_share=rate(top[0][1],sum(modes[g,f].values())) if top else None,
                          positive_n=c["positive"],negative_n=c["negative"],positive_recall=rate(c["positive_hit"],c["positive"]),
                          negative_false_positive_rate=rate(c["negative_false_positive"],c["negative"]),
                          literal_support_fraction=rate(c["supported_literal"],c["answer"]) if g=="clinical" else None,
                          unverified_no_reference=c["no_reference_support_review"],literal_conflict=c["conflicting_reference"],
                          nonverbatim_review=c["nonverbatim_review"],nonempty_other_rate=rate(c["extra_review"],len(cohort)) if f=="other" else None,
                          cross_anatomy=c["cross_anatomy"],**{k:c[k] for k in STATES}))
    return table,audit,queue,dict(reasoning)


def blind_exports(cohort):
    private=[dict(review_id=secrets.token_hex(12),case_id=r["case_id"],image_path=r["image_path"],volume_path=r["volume_path"])
             for r in cohort]
    blank=[dict(review_id=r["review_id"],us_margin="",peripheral_flow="") for r in private]
    SystemRandom().shuffle(blank)
    return blank,private


def image_review(path,keys,ps):
    idx={r["review_id"]:r["case_id"] for r in keys}
    vocab={"us_margin":{"clear","unclear","unassessable"},"peripheral_flow":{"present","absent","unassessable"}}
    if len(idx)!=len(keys) or len(set(idx.values()))!=len(idx):
        raise ValueError("duplicate blind review keys")
    counts={k:Counter() for k in vocab}
    with open(path,encoding="utf-8-sig",newline="") as f:
        rr=csv.DictReader(f)
        if set(rr.fieldnames or ())!={"review_id",*vocab}:
            raise ValueError("unexpected blindsheet columns")
        seen=set()
        for a in rr:
            rid=a["review_id"]
            if rid not in idx or rid in seen:
                raise ValueError("unknown or repeated blind review ID")
            seen.add(rid)
            e=ps.get(idx[rid],{}).get("evidence",{})
            m=normalize("us_margin",e.get("bmode",{}).get("us_margin"))
            rim=location(e.get("cdfi",{}).get("distribution"),"peripheral")
            if rim is None and normalize("flow_presence",e.get("cdfi",{}).get("flow_presence"))=="无血流":
                rim=False
            candidate={"us_margin":{"清晰":"clear","尚清晰":"clear","不清晰":"unclear","欠清晰":"unclear"}.get(m),
                       "peripheral_flow":("present" if rim else "absent") if rim is not None else None}
            for k,vs in vocab.items():
                x=a[k].strip()
                if not x:
                    continue
                if x not in vs:
                    raise ValueError("review uses an undeclared value")
                c=counts[k]
                c["reviewed"]+=1
                if x!="unassessable":
                    c["assessable"]+=1
                    c["correct"]+=candidate[k]==x
                    c["omitted"]+=candidate[k] is None
    return {k:{**c,"invited":len(idx),"assessable_rate":rate(c["assessable"],c["reviewed"]),
               "assessable_accuracy":rate(c["correct"],c["assessable"]),
               "assessable_omission":rate(c["omitted"],c["assessable"])} for k,c in counts.items()}
