import hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
from PIL import Image
LABELS=['ACC','BCA','MEC','PA','Warthin']

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def load_data(root,manifest,splits,fold):
    if fold!=0: raise ValueError('This experiment is restricted to Fold 0')
    df=pd.read_csv(root/manifest,dtype={'case_id':str,'patient_id':str},keep_default_na=False)
    assert len(df)==392 and df.patient_id.nunique()==383 and df.case_id.is_unique
    assert (df.groupby('patient_id').label_id.nunique()==1).all()
    assert all(LABELS[int(x.label_id)]==x.subtype for x in df.itertuples())
    assert df.label_id.value_counts().sort_index().tolist()==[17,34,18,259,64]
    spec=json.loads((root/splits).read_text())['folds']['0']
    by=df.set_index('case_id',drop=False)
    parts={k:by.loc[spec[k+'_case_ids']].reset_index(drop=True) for k in ['train','validation','test']}
    sets=[set(x.patient_id) for x in parts.values()]
    assert [len(x) for x in parts.values()]==[233,79,80]
    assert [len(x) for x in sets]==[230,76,77]
    assert sum(map(len,sets))==len(set.union(*sets))==383
    assert set.union(*(set(x.case_id) for x in parts.values()))==set(df.case_id)
    for p in parts.values():
        assert p.case_id.is_unique
    train=parts['train']
    per_patient=Counter(train.patient_id)
    per_class=Counter(train.drop_duplicates('patient_id').label_id)
    w=np.array([1/(per_patient[r.patient_id]*np.sqrt(per_class[r.label_id])) for r in train.itertuples()])
    parts['train']=train.assign(weight=w/w.mean())
    return parts

def images(row,root):
    case=str(row.case_id)
    directory=root/'重新标注_按编号整理'/case
    # Manifest path suffix is checked against the canonical case path.
    paths=[directory/(case+'.nrrd'),directory/'CDFI_224.png']
    for p,field in zip(paths,('volume_path','image_path')):
        original=Path(str(getattr(row,field)))
        assert original.name==p.name and original.parent.name==case, f'Path mismatch {case} {field}'
    im=sitk.ReadImage(str(paths[0]))
    a=sitk.GetArrayFromImage(im)
    if a.shape==(1,224,224): a=a[0]
    if a.shape!=(224,224) or a.dtype!=np.uint8 or np.ptp(a)==0:
        raise ValueError(f'Invalid B-mode: {case}: {a.shape} {a.dtype}')
    b=Image.fromarray(a).convert('RGB')
    with Image.open(paths[1]) as im2: c=im2.convert('RGB')
    assert c.size==(224,224) and np.ptp(np.asarray(c))>0, f'Invalid CDFI {case}'
    return b,c,paths
