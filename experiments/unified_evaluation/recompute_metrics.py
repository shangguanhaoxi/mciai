"""CPU-only, immutable-source, case-aligned joint evaluation."""
import argparse
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

LABELS = ["ACC", "BCA", "MEC", "PA", "Warthin"]
KEYS = ["echo_level", "boundary", "shape", "internal_homogeneity",
        "cystic_anechoic", "calcification_hyperechoic", "posterior_echo"]
CDFI = ["present", "distribution", "richness_and_pattern"]
ROOT = Path("/content/drive/MyDrive/data/experiments")
MODELS = {
    "qwen35_dual_bf16": "qwen35_baseline/qwen35_bf16_lora_r64_dual_image_v1_seed42_fold0/evaluation_joint_gpu_v1/joint_predictions.csv",
    "echovlm": "echovlm_v2_7b/echovlm_v2_7b_bf16_lora_r64_dual_image_v1_seed42_fold0/evaluation_joint_v1/joint_predictions.csv",
    "hulumed": "hulumed_7b/hulumed_7b_bf16_lora_r64_dual_image_v1_warmupfix_seed42_fold0/evaluation_test_test_v1/joint_predictions.csv",
    "medgemma": "medgemma_1_5_4b/medgemma_1_5_4b_bf16_lora_r64_dual_image_v1_seed42_fold0/evaluation_test_test_v2/predictions.jsonl",
    "qwen35_single_bf16": "qwen35_baseline/qwen35_bf16_lora_r64_v1_seed42_fold0/parallel_test/test/full.json",
    "qwen35_single_qlora": "qwen35_baseline/qwen35_4bit_qlora_v2_seed42_fold0/evaluation/joint_predictions.csv",
}
PRIMARY = list(MODELS)[:4]

def reject_constant(value):
    raise ValueError("Non-JSON constant: " + value)

def unique_object(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("Duplicate JSON key: " + k)
        out[k] = v
    return out

DECODER = json.JSONDecoder(parse_constant=reject_constant, object_pairs_hook=unique_object)

def parse(raw):
    raw = raw.strip()
    start = raw.find("{")
    if start < 0:
        return None, False
    try:
        obj, end = DECODER.raw_decode(raw[start:])
    except ValueError:
        return None, False
    return obj, start == 0 and not raw[start+end:].strip()

def label(value):
    return next((x for x in LABELS if isinstance(value, str) and value.strip().lower() == x.lower()), "INVALID")

def flatten(obj):
    obj = obj if isinstance(obj, dict) else {}
    flow = obj.get("cdfi_flow")
    flow = flow if isinstance(flow, dict) else {}
    return {**{k:obj.get(k) for k in KEYS}, **{"cdfi_flow."+k:flow.get(k) for k in CDFI}}

def schema_ok(obj):
    if not isinstance(obj, dict) or set(obj) != {"ultrasound_report","tumor_subtype","evidence_summary"}:
        return False
    e = obj["evidence_summary"]
    return (isinstance(obj["ultrasound_report"], str) and bool(obj["ultrasound_report"].strip())
            and obj["tumor_subtype"] in LABELS and isinstance(e, dict)
            and set(e) == set(KEYS+["cdfi_flow"])
            and isinstance(e["cdfi_flow"],dict) and set(e["cdfi_flow"]) == set(CDFI))

def rouge(ref, pred):
    a,b = re.sub(r"\s+","",ref), re.sub(r"\s+","",pred)
    if not a or not b:
        return 0.0
    prev = [0]*(len(b)+1)
    for x in a:
        cur = [0]
        for j,y in enumerate(b,1):
            cur.append(prev[j-1]+1 if x==y else max(cur[-1],prev[j]))
        prev=cur
    return 2*prev[-1]/(len(a)+len(b))

def read_rows(path):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    return json.loads(path.read_text(encoding="utf-8-sig"))

def index(rows):
    out={}
    for row in rows:
        case=str(row["case_id"]).strip()
        if not case or case in out:
            raise ValueError("Empty/duplicate case ID: "+case)
        out[case]=row
    return out

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def csv_dump(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def divide(a,b):
    return a/b if b else None

def evaluate(rows, refs, ids):
    source=index(rows)
    if set(source)!=set(ids):
        raise ValueError(f"Case mismatch: missing={sorted(set(ids)-set(source))}, extra={sorted(set(source)-set(ids))}")
    details=[]
    counts={k:[0,0] for k in flatten({})}
    matrix={x:{y:0 for y in LABELS+["INVALID"]} for x in LABELS}
    for case in ids:
        row,ref=source[case],refs[case]
        true=ref["subtype"].strip()
        if true not in LABELS:
            raise ValueError("Unknown reference label")
        if str(row.get("true_label",row.get("true_subtype",""))).strip()!=true:
            raise ValueError("Source/reference label mismatch: "+case)
        if str(row.get("patient_id","")).strip()!=str(ref["patient_id"]).strip():
            raise ValueError("Patient ID mismatch: "+case)
        raw=row.get("raw_generation",row.get("raw_joint"))
        if not isinstance(raw,str):
            raise ValueError("Missing/non-string raw generation: "+case)
        obj,strict=parse(raw)
        obj_dict=obj if isinstance(obj,dict) else {}
        pred=label(obj_dict.get("tumor_subtype"))
        report=obj_dict.get("ultrasound_report")
        report=report if isinstance(report,str) else ""
        ev=obj_dict.get("evidence_summary")
        ev_ref=flatten(json.loads(ref["slots_json"]))
        ev_pred=flatten(ev)
        observed=[k for k,v in ev_ref.items() if v is not None and v!="未提及"]
        correct=0
        for k in observed:
            ok=json.dumps(ev_ref[k],sort_keys=True,ensure_ascii=False)==json.dumps(ev_pred[k],sort_keys=True,ensure_ascii=False)
            counts[k][0]+=int(ok)
            counts[k][1]+=1
            correct+=int(ok)
        matrix[true][pred]+=1
        details.append(dict(case_id=case,patient_id=ref["patient_id"],true_label=true,
            predicted_label=pred,raw_nonempty=bool(raw.strip()),json_extracted=isinstance(obj,dict),
            strict_json=strict,schema_valid=schema_ok(obj),strict_schema=strict and schema_ok(obj),
            rouge_l=rouge(ref["report_text"],report),evidence_parsed=isinstance(ev,dict),
            evidence_correct=correct,evidence_total=len(observed),
            evidence_exact=bool(observed) and correct==len(observed),
            old_prediction=row.get("joint_predicted_label",row.get("joint_label",row.get("predicted_subtype",""))),
            raw_generation=raw,report_prediction=report,evidence_prediction=ev))
    n=len(details)
    per={}
    for x in LABELS:
        tp=matrix[x][x]
        support=sum(matrix[x].values())
        fp=sum(matrix[y][x] for y in LABELS if y!=x)
        fn=support-tp
        per[x]=dict(support=support,precision=divide(tp,tp+fp) or 0,
                    recall=divide(tp,support) or 0,f1=divide(2*tp,2*tp+fp+fn) or 0)
    rate=lambda k:sum(bool(d[k]) for d in details)/n
    malignant={"ACC","MEC"}
    mal=[d for d in details if d["true_label"] in malignant]
    benign=[d for d in details if d["true_label"] not in malignant]
    summary=dict(case_count=n,accuracy=sum(matrix[x][x] for x in LABELS)/n,
        macro_f1=statistics.mean(v["f1"] for v in per.values()),
        weighted_f1=sum(v["f1"]*v["support"] for v in per.values())/n,
        balanced_accuracy=statistics.mean(v["recall"] for v in per.values() if v["support"]),
        invalid_count=sum(d["predicted_label"]=="INVALID" for d in details),
        raw_nonempty_rate=rate("raw_nonempty"),json_extraction_rate=rate("json_extracted"),
        strict_json_rate=rate("strict_json"),schema_valid_rate=rate("schema_valid"),
        strict_schema_rate=rate("strict_schema"),
        char_rouge_l_mean=statistics.mean(d["rouge_l"] for d in details),
        char_rouge_l_median=statistics.median(d["rouge_l"] for d in details),
        evidence_parse_rate=rate("evidence_parsed"),
        evidence_micro_accuracy=divide(sum(v[0] for v in counts.values()),sum(v[1] for v in counts.values())),
        evidence_case_exact=divide(sum(d["evidence_exact"] for d in details),sum(d["evidence_total"]>0 for d in details)),
        malignant_sensitivity_all=divide(sum(d["predicted_label"] in malignant for d in mal),len(mal)),
        benign_specificity_all=divide(sum(d["predicted_label"] in set(LABELS)-malignant for d in benign),len(benign)),
        changed_label_count=sum(bool(d["old_prediction"]) and d["old_prediction"]!=d["predicted_label"] for d in details))
    return summary,per,matrix,counts,details

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--models",nargs="+",choices=list(MODELS),default=PRIMARY)
    p.add_argument("--medgemma-tag",default="test_v2")
    p.add_argument("--tag",default="fold0_v1")
    args=p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.tag) or not re.fullmatch(r"[A-Za-z0-9_-]+",args.medgemma_tag):
        p.error("Unsafe tag")
    if len(set(args.models))!=len(args.models):
        p.error("Duplicate model")
    root=args.root
    manifest=root/"qwen35_baseline/data_manifest/manifest.csv"
    splits=root/"qwen35_baseline/data_manifest/splits.json"
    refs=index(read_rows(manifest))
    ids=[str(x) for x in json.loads(splits.read_text(encoding="utf-8-sig"))["folds"]["0"]["test_case_ids"]]
    if len(refs)!=392 or len(ids)!=80 or len(set(ids))!=80 or not set(ids)<=set(refs):
        raise ValueError("Expected frozen 392-case manifest and 80 unique Fold 0 test cases")
    paths={m:root/MODELS[m] for m in args.models}
    if "medgemma" in paths:
        paths["medgemma"]=paths["medgemma"].parent.parent/("evaluation_test_"+args.medgemma_tag)/"predictions.jsonl"
    out=root/"unified_evaluation"/args.tag
    if out.exists():
        raise FileExistsError(f"{out} already exists; use another --tag")
    results={}
    for m,path in paths.items():
        results[m]=evaluate(read_rows(path),refs,ids)
        print("[validated]",m,results[m][0],flush=True)
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"protocol.json",dict(fold=0,split="test",parser="first_object_raw_decode_no_repair_unique_keys_v1",
        prediction_source="joint_json.tumor_subtype",manifest_sha256=digest(manifest),splits_sha256=digest(splits),
        evaluator_sha256=digest(Path(__file__)),sources={m:dict(path=str(p),sha256=digest(p)) for m,p in paths.items()},
        evidence_missing="Exclude reference null and 未提及 only; exact match; no synonym normalization",
        note="Offline reparse only. Native generation configurations may differ. Single-image models are ablations."))
    comparison=[]
    for m,(summary,per,matrix,counts,details) in results.items():
        dest=out/m
        dest.mkdir()
        dump(dest/"summary.json",summary)
        dump(dest/"classification_report.json",per)
        dump(dest/"evidence_fields.json",{k:dict(correct=v[0],total=v[1],accuracy=divide(*v)) for k,v in counts.items()})
        csv_dump(dest/"confusion_matrix.csv",[dict(true_label=x,**matrix[x]) for x in LABELS])
        with (dest/"predictions.jsonl").open("w",encoding="utf-8") as f:
            for row in details:
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
        comparison.append(dict(model=m,group="dual_image" if m in PRIMARY else "single_image_ablation",**summary))
    csv_dump(out/"comparison.csv",comparison)
    dump(out/"status.json",dict(status="completed",models=args.models))
    print("[Complete]",out,flush=True)

if __name__=="__main__":
    main()
