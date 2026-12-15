"""Shared M/R supervision. Reference labels never enter the image model."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import SimpleITK as sitk
from data_pipeline import images

FIELDS=['eval_echo','eval_boundary','eval_shape','eval_cdfi_level']
POSITIVES=[{'混合回声'},{'欠清','不清'},{'不规则'},{'丰富','较丰富'}]
KNOWN=[{'低回声','混合回声','无回声','极低回声','等回声'},
       {'清','欠清','尚清','不清'},
       {'欠规则','稍欠规则','不规则','规则','尚规则'},
       {'线状或条状','少许或点状','较丰富','丰富','无血流'}]

def switches(group):
    return group in ('D1','D3'), group in ('D2','D3')

def install_heads(model,group,seed):
    m,r=switches(group)
    # Do not perturb shared RNG streams or common initialization.
    with torch.random.fork_rng(devices=[]):
        # Seed only CPU generator; preserve CUDA LoRA dropout RNG.
        torch.random.default_generator.manual_seed(seed+1000)
        if m:model.head.mask_head=nn.Linear(128,1).to(next(model.parameters()).device)
        torch.random.default_generator.manual_seed(seed+2000)
        if r:
            model.head.report_bmode=nn.Linear(128,3).to(next(model.parameters()).device)
            model.head.report_cdfi=nn.Linear(128,1).to(next(model.parameters()).device)
    return model

def forward_all(model,x,group):
    m,r=switches(group)
    z=model.head.projection(model.tokens(x).float())
    b=model.head.bmode_pool(z[:,0]);c=model.head.cdfi_pool(z[:,1])
    logits=model.head.classifier(torch.cat((b,c),dim=-1))
    mask=model.head.mask_head(z[:,0]).reshape(-1,16,16) if m else None
    report=torch.cat((model.head.report_bmode(b),model.head.report_cdfi(c)),dim=-1) if r else None
    return logits,mask,report

def read_reports(path,parts):
    records=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    assert isinstance(records,list)
    by={}
    for row in records:
        case=str(row['编号'])
        if case in by:raise ValueError('Duplicate report: '+case)
        by[case]=row
    ids={str(x) for df in parts.values() for x in df.case_id}
    if set(by)!=ids:raise ValueError(f'Report IDs mismatch: missing={len(ids-set(by))}, extra={len(set(by)-ids)}')
    conflicts=[]
    for df in parts.values():
        for row in df.itertuples(index=False):
            if json.loads(row.slots_json)!=by[row.case_id]['slots']:conflicts.append(row.case_id)
    if conflicts:raise ValueError(f'Report slots mismatch ({len(conflicts)}): {conflicts}')
    return by

def report_target(record,cdfi):
    y=torch.zeros(4);v=torch.zeros(4,dtype=torch.bool)
    unknown={}
    manual=record.get('needs_manual_check')
    if not isinstance(manual,bool):raise ValueError('Invalid needs_manual_check')
    a=np.asarray(cdfi)
    gray=bool(np.all(a[:,:,0]==a[:,:,1]) and np.all(a[:,:,1]==a[:,:,2]))
    if not manual:
        for j,k in enumerate(FIELDS):
            value=record['eval_labels'].get(k)
            if not isinstance(value,str) or value not in KNOWN[j]:
                unknown[k]=value
                continue
            if j==3 and gray:continue
            y[j]=float(value in POSITIVES[j]);v[j]=True
    return y,v,dict(manual=manual,gray_cdfi=gray,unknown=unknown)

def _scalar_mask(seg):
    # Accept only unambiguous single-segment scalar volumes. For Slicer
    # vector/overlapping layers, require explicit human selection.
    if seg.GetNumberOfComponentsPerPixel()!=1 or seg.GetDimension() not in (2,3):
        raise ValueError('Ambiguous vector or multidimensional segmentation')
    segment_ids=[k for k in seg.GetMetaDataKeys() if k.startswith('Segment') and k.endswith('_ID')]
    if len(segment_ids)>1:raise ValueError('Multiple Slicer segments require lesion selection')
    a=sitk.GetArrayFromImage(seg)
    if not np.isfinite(a).all():raise ValueError('Nonfinite segmentation')
    labels=np.unique(a[a!=0])
    if len(labels)!=1 or labels[0]<0:raise ValueError(f'Expected one nonzero lesion label, got {labels.tolist()}')
    return sitk.Cast(seg!=0,sitk.sitkUInt8)

def mask_target(row,root,processor):
    case=row.case_id
    folder=root/'重新标注_按编号整理'/case
    path=folder/(case+'.seg.nrrd')
    original=Path(str(row.mask_path))
    if original.name!=path.name or original.parent.name!=case:raise ValueError('Mask manifest path mismatch')
    ref=sitk.ReadImage(str(folder/(case+'.nrrd')))
    seg=sitk.ReadImage(str(path))
    seg=_scalar_mask(seg)
    if ref.GetDimension()!=seg.GetDimension():raise ValueError('Reference/segmentation dimension mismatch')
    if not np.isfinite(ref.GetSpacing()).all() or min(ref.GetSpacing())<=0 or min(seg.GetSpacing())<=0:
        raise ValueError('Invalid spacing')
    # Resample in physical space, including cropped Slicer labelmaps.
    same=(ref.GetSize()==seg.GetSize() and
          np.allclose(ref.GetSpacing(),seg.GetSpacing(),rtol=0,atol=1e-6) and
          np.allclose(ref.GetOrigin(),seg.GetOrigin(),rtol=0,atol=1e-5) and
          np.allclose(ref.GetDirection(),seg.GetDirection(),rtol=0,atol=1e-6))
    aligned=seg if same else sitk.Resample(seg,ref,sitk.Transform(ref.GetDimension(),sitk.sitkIdentity),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
    a=sitk.GetArrayFromImage(aligned)
    if a.shape==(1,224,224):a=a[0]
    if a.shape!=(224,224) or not a.any() or a.all():raise ValueError('Empty/full mask or invalid reference size')
    # Reject foreground lost outside the field of view rather than silently
    # accepting an incorrectly positioned/cropped segmentation.
    if not same:
        src=sitk.GetArrayFromImage(seg)
        indices=np.argwhere(src>0)
        d=ref.GetDimension()
        matrix=np.asarray(seg.GetDirection()).reshape(d,d)
        points=(indices[:,::-1]*np.asarray(seg.GetSpacing()))@matrix.T+np.asarray(seg.GetOrigin())
        inv=np.linalg.inv(np.asarray(ref.GetDirection()).reshape(d,d))
        coord=((points-np.asarray(ref.GetOrigin()))@inv.T)/np.asarray(ref.GetSpacing())
        if np.any(coord<-.50001) or np.any(coord>np.asarray(ref.GetSize())-.49999):
            raise ValueError('Mask foreground outside reference field of view')
    # The actual processor grid must be 16x16, with resize-only 256x256
    # geometry (validated by the same image processor on the real B-mode).
    b,_,_=images(row,root)
    enc=processor(images=[b],return_tensors='pt')
    if enc['image_grid_thw'].tolist()!=[[1,16,16]]:raise ValueError('Unexpected B-mode grid')
    if getattr(processor,'do_center_crop',False) or getattr(processor,'do_pad',False) or not getattr(processor,'do_resize',True):
        raise ValueError('Unsupported processor geometry; mask transform requires resize-only')
    # Nearest-neighbor geometric transform, then foreground occupancy.
    full=F.interpolate(torch.from_numpy(a.copy()).float()[None,None],size=(256,256),mode='nearest-exact')
    target=F.avg_pool2d(full,16,16)[0,0]
    return target,dict(resampled=not same,foreground=int(a.sum()),reference_size=list(ref.GetSize()),
                       reference_origin=list(ref.GetOrigin()),reference_spacing=list(ref.GetSpacing()),
                       reference_direction=list(ref.GetDirection())),a

def prepare_aux(parts,root,processor,group,report_path,out):
    m,r=switches(group)
    if not (m or r):return {}
    reports=read_reports(report_path,parts) if r else None
    data={};audit=[];bad=[]
    for split,df in parts.items():
        masks=[];mv=[];ys=[];vs=[]
        for i,row in enumerate(df.itertuples(index=False)):
            item={'split':split,'case_id':row.case_id}
            if m:
                try:
                    target,info,a=mask_target(row,root,processor)
                    masks.append(target);mv.append(True);item['mask']=info
                    if i<4:
                        from PIL import Image
                        b,_,_=images(row,root)
                        rgb=np.asarray(b).copy()
                        rgb[a>0]=(rgb[a>0]*.55+np.array([0,255,0])*.45).astype(np.uint8)
                        preview=out/'mask_previews';preview.mkdir(exist_ok=True)
                        Image.fromarray(rgb).save(preview/f'{split}_{i:03d}.png')
                except Exception as exc:
                    masks.append(torch.zeros(16,16));mv.append(False)
                    item['mask_error']=str(exc);bad.append(row.case_id)
            if r:
                _,cdfi,_=images(row,root)
                y,v,info=report_target(reports[row.case_id],cdfi)
                ys.append(y);vs.append(v);item['report']=info
            audit.append(item)
        data[split]={}
        if m:data[split].update(mask=torch.stack(masks),mask_valid=torch.tensor(mv))
        if r:data[split].update(report=torch.stack(ys),report_valid=torch.stack(vs))
    summary={'records':audit,'mask_invalid':bad}
    if r:
        yy=torch.cat([d['report'] for d in data.values()])
        vv=torch.cat([d['report_valid'] for d in data.values()])
        valid=vv.sum(0).tolist();pos=(yy*vv).sum(0).int().tolist()
        summary.update(report_valid=valid,report_positive=pos,manual=sum(x['report']['manual'] for x in audit),gray_cdfi=sum(x['report']['gray_cdfi'] for x in audit))
        # Current locked cohort. Changes require explicit review.
        summary['expected_counts_match']=(valid==[320,320,319,304] and pos==[29,25,50,80] and summary['manual']==72 and summary['gray_cdfi']==17)
    (out/'aux_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    if bad:raise RuntimeError(f'{len(bad)} masks require review; see aux_audit.json. No silent exclusion.')
    if r and not summary['expected_counts_match']:raise RuntimeError('Report audit counts differ; see aux_audit.json')
    print('Auxiliary audit passed',flush=True)
    return data

def report_weights(aux):
    if 'report' not in aux:return None
    y=aux['report'];v=aux['report_valid']
    pos=(y*v).sum(0);neg=((1-y)*v).sum(0)
    enabled=(pos>0)&(neg>0)
    n=pos+neg
    weights=torch.stack([n/(2*neg.clamp_min(1)),n/(2*pos.clamp_min(1))],dim=0)
    return weights,enabled

def auxiliary_losses(mask,report,aux,idx,rw,device):
    lm=lr=None
    if mask is not None:
        y=aux['mask'][idx].to(device);valid=aux['mask_valid'][idx].to(device)
        p=mask.float().sigmoid()
        bce=F.binary_cross_entropy_with_logits(mask.float(),y,reduction='none').mean((1,2))
        dice=(2*(p*y).sum((1,2))+1e-6)/(p.sum((1,2))+y.sum((1,2))+1e-6)
        lm=((.5*bce+.5*(1-dice))*valid).sum()/valid.sum().clamp_min(1)
    if report is not None:
        y=aux['report'][idx].to(device);v=aux['report_valid'][idx].to(device)
        weights,enabled=rw;weights=weights.to(device);enabled=enabled.to(device)
        v=v&enabled
        w=torch.where(y.bool(),weights[1],weights[0])*v
        per=(F.binary_cross_entropy_with_logits(report.float(),y,reduction='none')*w).sum(0)/w.sum(0).clamp_min(1e-12)
        fields=v.any(0)
        lr=(per*fields).sum()/fields.sum().clamp_min(1)
    return lm,lr

def auxiliary_metrics(mask_logits,report_logits,aux):
    from sklearn.metrics import roc_auc_score,average_precision_score,f1_score
    rows=[]
    if mask_logits is not None:
        p=mask_logits.float().sigmoid();y=aux['mask'];v=aux['mask_valid']
        d=(2*(p*y).sum((1,2))+1e-6)/(p.sum((1,2))+y.sum((1,2))+1e-6)
        rows.append(dict(field='mask',n=int(v.sum()),soft_dice=float(d[v].mean()) if v.any() else None))
    if report_logits is not None:
        p=report_logits.float().sigmoid();y=aux['report'];v=aux['report_valid']
        for j,k in enumerate(FIELDS):
            yy=y[v[:,j],j].numpy();pp=p[v[:,j],j].numpy()
            defined=len(set(yy))==2
            rows.append(dict(field=k,n=len(yy),positive=int(yy.sum()),auroc=float(roc_auc_score(yy,pp)) if defined else None,ap=float(average_precision_score(yy,pp)) if defined else None,f1=float(f1_score(yy,pp>.5,zero_division=0)) if defined else None))
    return rows
