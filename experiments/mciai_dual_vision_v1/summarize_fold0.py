"""Matched patient-level summaries for the existing single-fold experiment."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

GROUPS=['A_prime','C','D1','D2','D3']
CONTRASTS={'vision':{'C':1,'A_prime':-1},'mask':{'D1':1,'C':-1},'report':{'D2':1,'C':-1},
           'report_given_mask':{'D3':1,'D1':-1},'mask_given_report':{'D3':1,'D2':-1},
           'interaction':{'D3':1,'D1':-1,'D2':-1,'C':1}}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output-root',type=Path,default=Path('/content/drive/MyDrive/data/experiments/mciai_dual_vision_v1/v1'))
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();root=a.output_root
    rows=[];pred={};truth=None;ids=None
    for g in GROUPS:
        d=root/g/'fold_0'/f'seed_{a.seed}'
        if not (d/'status.json').is_file() or json.loads((d/'status.json').read_text()).get('phase')!='evaluation' or json.loads((d/'status.json').read_text()).get('status')!='completed':
            raise RuntimeError(f'{g} not completely evaluated')
        m=json.loads((d/'metrics.json').read_text())
        x=pd.read_csv(d/'test_patient.csv',dtype={'patient_id':str}).sort_values('patient_id')
        assert len(x)==77 and x.patient_id.is_unique
        if ids is None:ids=x.patient_id.tolist();truth=x.label_id.to_numpy()
        assert ids==x.patient_id.tolist() and np.array_equal(truth,x.label_id.to_numpy())
        pred[g]=x.prediction.to_numpy()
        for level in ('test_patient','test_exam'):
            q=m[level];rows.append(dict(group=g,level=level,best_epoch=m['best_epoch'],n=q['n'],macro_f1=q['macro_f1'],accuracy=q['accuracy'],balanced_accuracy=q['balanced_accuracy'],malignant_auroc=q['malignant_auroc'],malignant_ap=q['malignant_ap'],malignant_sensitivity=q['malignant_argmax']['sensitivity'],malignant_specificity=q['malignant_argmax']['specificity'],**{f'{k}_hits':v['hits'] for k,v in q['per_class'].items()}))
    def scores(idx):
        return {g:100*f1_score(truth[idx],p[idx],labels=range(5),average='macro',zero_division=0) for g,p in pred.items()}
    point=scores(np.arange(len(truth)))
    rng=np.random.default_rng(42);samples={k:[] for k in CONTRASTS}
    for _ in range(5000):
        f=scores(rng.integers(0,len(truth),len(truth)))
        for k,c in CONTRASTS.items():samples[k].append(sum(w*f[g] for g,w in c.items()))
    contrasts=[]
    for k,c in CONTRASTS.items():
        lo,hi=np.percentile(samples[k],[2.5,97.5])
        contrasts.append(dict(contrast=k,delta_pp=sum(w*point[g] for g,w in c.items()),ci_low_pp=lo,ci_high_pp=hi,bootstrap_n=5000,n_patients=77))
    pd.DataFrame(rows).to_csv(root/'fold0_summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(root/'fold0_contrasts.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(contrasts).to_string(index=False))

if __name__=='__main__':main()
