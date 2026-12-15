import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score, average_precision_score)
from data_pipeline import LABELS
PCOLS=['p_'+x for x in LABELS]

def patient_predictions(df):
    assert (df.groupby('patient_id').label_id.nunique()==1).all()
    agg=df.groupby('patient_id',sort=True).agg({'label_id':'first',**{c:'mean' for c in PCOLS}}).reset_index()
    return decorate(agg)

def decorate(df):
    df=df.copy()
    p=df[PCOLS].to_numpy()
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
    df['prediction']=p.argmax(1)
    df['malignant_score']=p[:,0]+p[:,2]
    return df

def threshold(val):
    neg=np.sort(val.loc[~val.label_id.isin([0,2]),'malignant_score'])
    assert len(neg)
    return float(neg[int(np.ceil(.9*len(neg)))-1])

def metrics(df,cut=None):
    y=df.label_id.to_numpy(); p=df[PCOLS].to_numpy(); pred=p.argmax(1)
    pr,re,f,s=precision_recall_fscore_support(y,pred,labels=range(5),zero_division=0)
    mal=np.isin(y,[0,2]); score=p[:,0]+p[:,2]
    def binary(d):
        tp=int((mal&d).sum()); fp=int((~mal&d).sum())
        return dict(tp=tp,fp=fp,sensitivity=tp/int(mal.sum()) if mal.any() else None,
                    specificity=1-fp/int((~mal).sum()) if (~mal).any() else None)
    return dict(n=len(y),macro_f1=float(f1_score(y,pred,labels=range(5),average='macro',zero_division=0)),
        accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        nll=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),
        per_class={k:dict(precision=float(pr[i]),recall=float(re[i]),f1=float(f[i]),support=int(s[i]),hits=int(((y==i)&(pred==i)).sum())) for i,k in enumerate(LABELS)},
        confusion_matrix=confusion_matrix(y,pred,labels=range(5)).tolist(),
        malignant_auroc=float(roc_auc_score(mal,score)) if len(set(mal))==2 else None,
        malignant_ap=float(average_precision_score(mal,score)) if len(set(mal))==2 else None,
        malignant_argmax=binary(np.isin(pred,[0,2])),
        malignant_threshold=binary(score>cut) if cut is not None else None)
