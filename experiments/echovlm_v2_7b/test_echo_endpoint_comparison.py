import json
import sys

import pandas as pd

from compare_diagnostic_endpoints import LABELS, main


def test_paired_exact_fold0(tmp_path, monkeypatch):
    records, vectors, echo, qwen = [], [], [], []
    for i in range(10):
        lab = LABELS[i % 5]
        meta = dict(case_id=f"00{i}-1", patient_id=f"000{i}")
        records.append(dict(**meta, subtype=lab, gland_code="PG", label_id=i % 5,
                            outpatient_text="", report_text="", slots_json="{}", image_path="", volume_path=""))
        for model in ("EchoVLM", "Qwen"):
            vectors.append(dict(**meta, model=model, fold=0, layer="last", modality="dual", task="five_class",
                                label=i%5, **{f"p_{c}":int(c==lab) for c in LABELS}))
        echo.append(dict(**meta, split="test", truth=lab, gland="PG", condition="full",
                         **{f"logp_{c}":-1. if c==lab else -5. for c in LABELS}))
        for c in LABELS:
            qwen.append(dict(**meta, split="test", truth=lab, gland="PG", layer=32,
                             label=c, native_logprob=-1. if c==lab else -5.))
    argv = ["compare"]
    for name, rows in (("manifest",records),("visual-oof",vectors),("echo-cases",echo),("qwen-cases",qwen)):
        path=tmp_path/(name+".csv")
        pd.DataFrame(rows).to_csv(path,index=False)
        argv.extend(["--"+name,str(path)])
    splits=tmp_path/"splits.json"; out=tmp_path/"report.json"
    splits.write_text(json.dumps({"folds":{"0":{"train_case_ids":[],"validation_case_ids":[],
                                                "test_case_ids":[r["case_id"] for r in records]}}}))
    monkeypatch.setattr(sys,"argv",argv+["--splits",str(splits),"--output",str(out),"--bootstrap","5"])
    main()
    result=json.loads(out.read_text())
    assert result["exams"]==10 and result["native_delta"]["estimate"]==0
    assert result["parotid_bca_pa"]["qwen_auc"]==1
