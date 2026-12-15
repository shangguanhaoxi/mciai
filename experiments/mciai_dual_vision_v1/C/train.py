"""Fold 0 C group training; reuse A-prime data and metrics unchanged."""
import argparse, hashlib, json, math, os, platform, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
import SimpleITK as sitk
import yaml
from data_pipeline import load_data, images, sha, LABELS
from metrics import PCOLS, decorate, patient_predictions, metrics, threshold
from run import atomic_save, write_json, seed_all, rng_state, restore_rng
from online_model import build_model, pixels, delta_state, load_delta, check_pair_order, LoRALinear
from auxiliary import switches, install_heads, forward_all, prepare_aux, report_weights, auxiliary_losses, auxiliary_metrics

def prepare(df,root,processor):
    chunks=[]
    for i,row in enumerate(df.itertuples(index=False)):
        b,c,_=images(row,root)
        if i==0:
            check_pair_order(processor,[b,c])
        chunks.append(pixels(processor,[b,c]))
        if i==0 or (i+1)%40==0 or i+1==len(df):
            print(f'Prepare pixels: {i+1}/{len(df)}',flush=True)
    return torch.stack(chunks)

@torch.no_grad()
def predict(model,x,df,batch,device,group='C',aux=None):
    model.eval()
    probs=[]; masks=[]; reports=[]
    for v in x.split(batch):
        logits,m,r=forward_all(model,v.to(device),group)
        probs.append(logits.float().softmax(-1).cpu())
        if m is not None:masks.append(m.cpu())
        if r is not None:reports.append(r.cpu())
    p=torch.cat(probs).numpy()
    ret=df[['case_id','patient_id','label_id']].copy()
    ret[PCOLS]=p
    return decorate(ret), (auxiliary_metrics(torch.cat(masks) if masks else None,torch.cat(reports) if reports else None,aux) if aux is not None else [])

def optimizer_for(model,cfg):
    groups={}
    for n,p in model.named_parameters():
        if not p.requires_grad:continue
        lr=cfg['lr_heads'] if n.startswith('head.') else cfg['lr_lora']
        wd=0. if p.ndim==1 or n.endswith('.bias') else cfg['weight_decay']
        groups.setdefault((lr,wd),[]).append(p)
    return torch.optim.AdamW([dict(params=v,lr=k[0],weight_decay=k[1]) for k,v in groups.items()])

def initial_check(model,x,parts,out,root,device):
    # Strict comparison against the base on the same GPU and same forward shape.
    model.eval()
    adapters=[m for m in model.modules() if isinstance(m,LoRALinear)]
    assert len(adapters)==24 and all(torch.count_nonzero(m.lora_B)==0 for m in adapters)
    with torch.no_grad():
        z=model.tokens(x[:1].to(device)).cpu()
        try:
            for m in adapters:m.enabled=False
            ref=model.tokens(x[:1].to(device)).cpu()
        finally:
            for m in adapters:m.enabled=True
    assert torch.isfinite(z).all()
    torch.testing.assert_close(z.float(),ref.float(),rtol=0,atol=0)
    print('Zero-initialized LoRA exactly matches disabled adapters on this device',flush=True)
    # Historical A-prime cache is an optional numerical diagnostic only:
    # hardware/library changes may prevent bitwise equality across runtimes.
    run_dir=out.parent if out.name=='smoke' else out
    path=run_dir.parent.parent.parent/'A_prime'/'fold_0'/run_dir.name/'frozen_tokens.pt'
    if path.is_file():
        cache=torch.load(path,map_location='cpu',weights_only=True)
        assert cache['train']['ids']==parts['train'].case_id.tolist()
        ref=cache['train']['tokens'][:1].float()
        rel=float((z.float()-ref).norm()/ref.norm().clamp_min(1e-12))
        cos=float(F.cosine_similarity(z.float().flatten(),ref.flatten(),dim=0))
        write_json(dict(relative_l2=rel,cosine=cos,exact=bool(torch.equal(z.float(),ref))),out/'initial_A_prime_comparison.json')
        print(f'A-prime cache diagnostic: relative_l2={rel:.6g}, cosine={cos:.8f}',flush=True)
        del cache
    else:
        print('A-prime cache not found; historical comparison skipped',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.yaml'))
    p.add_argument('--mode',choices=['smoke','train','evaluate'],required=True)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    c=yaml.safe_load(args.config.read_text());t=c['train']
    group=c['group']; assert group in ('C','D1','D2','D3') and c['fold']==0 and c['label_order']==LABELS
    use_m,use_r=switches(group)
    report_path=None
    assert t['precision']=='bf16' and not t['random_augmentation']
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    device=torch.device('cuda')
    root=args.data_root or Path(c['data_root'])
    model_dir=root/c['model_dir']
    run_dir=root/c['output_root']/group/'fold_0'/f"seed_{c['seed']}"
    if use_r:report_path=root/c['reports']
    smoke=args.mode=='smoke'
    out=run_dir/'smoke' if smoke else run_dir
    out.mkdir(parents=True,exist_ok=True)
    if args.mode=='train' and (out/'last.pt').exists() and not args.resume:
        raise RuntimeError('Existing C run: use --resume or new output_root')
    if args.mode=='evaluate' and not (out/'last.pt').is_file():
        raise FileNotFoundError(out/'last.pt')
    parts=load_data(root,c['manifest'],c['splits'],c['fold'])
    hashes={k:sha(root/c[k]) for k in ('manifest','splits')}
    for f in ('config.json','preprocessor_config.json','model.safetensors.index.json'):
        hashes['model/'+f]=sha(model_dir/f)
    for df in parts.values():
        for row in df.itertuples():
            case=row.case_id
            for f in (case+'.nrrd','CDFI_224.png'):
                hashes['images/'+case+'/'+f]=sha(root/'重新标注_按编号整理'/case/f)
    if use_m:
        for df in parts.values():
            for case in df.case_id:
                f=case+'.seg.nrrd'; hashes['masks/'+case+'/'+f]=sha(root/'重新标注_按编号整理'/case/f)
    if use_r:hashes['reports']=sha(report_path)
    parent=Path(__file__).resolve().parents[1]
    sources=[Path(__file__).resolve(),Path(__file__).with_name('online_model.py'),Path(__file__).with_name('auxiliary.py')]+[parent/f for f in ('run.py','model.py','vision_encoder.py','data_pipeline.py','metrics.py')]
    code={str(f.relative_to(parent)):sha(f) for f in sources}
    shard_names=set(json.loads((model_dir/'model.safetensors.index.json').read_text())['weight_map'].values())
    shards={s:[(model_dir/s).stat().st_size,(model_dir/s).stat().st_mtime_ns] for s in sorted(shard_names)}
    env=dict(python=platform.python_version(),torch=str(torch.__version__),transformers=transformers.__version__,simpleitk=sitk.Version_VersionString(),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    fingerprint=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes,code=code,shards=shards,env=env),sort_keys=True).encode()).hexdigest()
    if (out/'audit.json').exists():
        assert json.loads((out/'audit.json').read_text())['fingerprint']==fingerprint,'Run fingerprint differs; use new output_root'
    write_json(dict(fingerprint=fingerprint,hashes=hashes,code=code,shards=shards,split_counts={k:dict(exams=len(v),patients=v.patient_id.nunique()) for k,v in parts.items()}),out/'audit.json')
    (out/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    seed_all(c['seed'])
    model,processor=build_model(model_dir,device,c)
    install_heads(model,group,c['seed'])
    aux=prepare_aux(parts,root,processor,group,report_path,out)
    rw=report_weights(aux['train']) if use_r else None
    if rw is not None:
        weights,enabled=rw
        write_json(dict(weights=weights.tolist(),enabled=enabled.tolist()),out/'report_weights.json')
    trainable={n:p.numel() for n,p in model.named_parameters() if p.requires_grad}
    write_json(dict(**env,targets=model.targets,trainable=trainable),out/'environment.json')
    print('LoRA targets:',model.targets,flush=True)
    print('Trainable heads:',sum(p.numel() for p in model.head.parameters()),'LoRA:',sum(v for n,v in trainable.items() if n.startswith('vision.')),flush=True)
    batch=int(t['micro_batch_exams']);accum=int(t['grad_accumulation'])
    if args.mode=='evaluate':
        # Best state lives in the atomic last checkpoint, so a crash between
        # last.pt and best.pt publication cannot select a stale model.
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert ck['fingerprint']==fingerprint and ck['epoch']==t['epochs'],'Training not complete'
        load_delta(model,ck['best_state'])
        atomic_save(dict(delta=ck['best_state'],epoch=ck['best_epoch'],fingerprint=fingerprint),out/'best.pt')
        val,va=predict(model,prepare(parts['validation'],root,processor),parts['validation'],batch,device,group,aux.get('validation'))
        test,ta=predict(model,prepare(parts['test'],root,processor),parts['test'],batch,device,group,aux.get('test'))
        if use_m or use_r:pd.DataFrame([dict(split='validation',**x) for x in va]+[dict(split='test',**x) for x in ta]).to_csv(out/'aux_metrics.csv',index=False,na_rep='NA')
        vp=patient_predictions(val);tp=patient_predictions(test);cut=threshold(vp)
        for name,df in [('val_predictions',val),('test_predictions',test),('val_patient',vp),('test_patient',tp)]:
            df=df.assign(fold=0,seed=c['seed'],threshold=cut,malignant_decision=df.malignant_score>cut)
            df.to_csv(out/(name+'.csv'),index=False)
        write_json(dict(best_epoch=ck['best_epoch'],threshold=cut,validation=metrics(vp,cut),test_patient=metrics(tp,cut),test_exam=metrics(test,cut)),out/'metrics.json')
        write_json(dict(status='completed',phase='evaluation'),out/'status.json')
        print((out/'metrics.json').read_text(),flush=True);return
    df=parts['train'].iloc[:batch*accum*2] if smoke else parts['train']
    x=prepare(df,root,processor)
    y=torch.tensor(df.label_id.to_numpy(),dtype=torch.long)
    w=torch.tensor(df.weight.to_numpy(),dtype=torch.float32)
    xv=None if smoke else prepare(parts['validation'],root,processor)
    opt=optimizer_for(model,t)
    epochs=1 if smoke else int(t['epochs'])
    updates=math.ceil(len(df)/(batch*accum));total=epochs*updates
    warm=max(1,math.ceil(total*t['warmup_ratio']))
    def lr(step):
        if step<warm:return (step+1)/warm
        return .5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr)
    start=0;best=(-1.,float('-inf'));best_state=None;best_epoch=0;history=[]
    if args.resume and (out/'last.pt').is_file():
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert ck['fingerprint']==fingerprint
        load_delta(model,ck['delta']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler'])
        start=ck['epoch'];best=tuple(ck['best']);best_state=ck['best_state'];best_epoch=ck['best_epoch'];history=ck['history'];restore_rng(ck['rng'])
    else:
        initial_check(model,x,parts,out,root,device)
    for epoch in range(start,epochs):
        begin=time.monotonic();model.train();torch.cuda.reset_peak_memory_stats()
        order=torch.randperm(len(df),generator=torch.Generator().manual_seed(c['seed']+epoch))
        sum_loss=0.;sum_cls=0.;sum_m=0.;sum_r=0.
        for step,window in enumerate(order.split(batch*accum),1):
            opt.zero_grad(set_to_none=True)
            for idx in window.split(batch):
                logits,mask,report=forward_all(model,x[idx].to(device),group)
                cls=(F.cross_entropy(logits.float(),y[idx].to(device),reduction='none')*w[idx].to(device)).sum()
                lm,lrp=auxiliary_losses(mask,report,aux.get('train',{}),idx,rw,device)
                loss=cls
                if lm is not None:loss=loss+c['loss']['lambda_mask']*lm*len(idx);sum_m+=lm.item()*len(idx)
                if lrp is not None:loss=loss+c['loss']['lambda_report']*lrp*len(idx);sum_r+=lrp.item()*len(idx)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                (loss/len(window)).backward();sum_loss+=loss.item();sum_cls+=cls.item()
            for name,param in model.named_parameters():
                if param.requires_grad:
                    if param.grad is None or not torch.isfinite(param.grad).all():raise RuntimeError('Missing or invalid gradient: '+name)
                elif param.grad is not None:raise RuntimeError('Frozen parameter received gradient: '+name)
            if smoke and step>=2:
                for name,param in model.named_parameters():
                    if 'lora_' in name and not torch.any(param.grad!=0):
                        raise RuntimeError('LoRA gradient remained zero: '+name)
                if use_m and not torch.any(model.head.mask_head.weight.grad!=0):raise RuntimeError('Mask head gradient zero')
                if use_r:
                    for module in (model.head.report_bmode,model.head.report_cdfi):
                        if not torch.any(module.weight.grad!=0):raise RuntimeError('Report head gradient zero; check valid smoke labels')
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],t['grad_clip_norm'],error_if_nonfinite=True)
            opt.step();sched.step()
            if step==1 or step%5==0 or step==updates:
                print(f'Epoch {epoch+1}/{epochs} update {step}/{updates} loss={sum_loss/min(step*batch*accum,len(df)):.5f} peak_GiB={torch.cuda.max_memory_allocated()/2**30:.3f}',flush=True)
        if smoke:
            model.eval()
            with torch.no_grad(): before=model(x[:1].to(device)).softmax(-1)
            atomic_save(delta_state(model),out/'smoke_delta.pt')
            load_delta(model,torch.load(out/'smoke_delta.pt',weights_only=True,map_location='cpu'))
            with torch.no_grad():torch.testing.assert_close(before,model(x[:1].to(device)).softmax(-1),rtol=0,atol=0)
            write_json(dict(status='completed',loss=sum_loss/len(df),peak_gpu_bytes=torch.cuda.max_memory_allocated(),updates=updates),out/'status.json')
            # Verify label-independent classification and finite all-invalid auxiliary losses.
            with torch.no_grad():
                logits,ml,rl=forward_all(model,x[:1].to(device),group)
                torch.testing.assert_close(logits,model(x[:1].to(device)),rtol=0,atol=0)
                if use_m or use_r:
                    invalid={k:v[:1].clone() for k,v in aux['train'].items()}
                    for k in invalid:
                        if k.endswith('_valid'):invalid[k].zero_()
                    for loss in auxiliary_losses(ml,rl,invalid,torch.tensor([0]),rw,device):
                        if loss is not None:assert torch.isfinite(loss) and loss.item()==0
            print(group+' smoke passed',flush=True);return
        val,_=predict(model,xv,parts['validation'],batch,device,group)
        m=metrics(patient_predictions(val));score=(m['macro_f1'],-m['nll'])
        state=delta_state(model)
        if score>best:best=score;best_state=state;best_epoch=epoch+1
        record=dict(epoch=epoch+1,loss=sum_loss/len(df),cls_loss=sum_cls/len(df),mask_loss=sum_m/len(df) if use_m else None,report_loss=sum_r/len(df) if use_r else None,val_macro_f1=m['macro_f1'],val_nll=m['nll'],lr_heads=t['lr_heads']*lr(sched.last_epoch),lr_lora=t['lr_lora']*lr(sched.last_epoch),seconds=time.monotonic()-begin,peak_gpu_bytes=torch.cuda.max_memory_allocated())
        history.append(record)
        atomic_save(dict(delta=state,optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=epoch+1,best=best,best_state=best_state,best_epoch=best_epoch,history=history,rng=rng_state(),fingerprint=fingerprint),out/'last.pt')
        atomic_save(dict(delta=best_state,epoch=best_epoch,fingerprint=fingerprint),out/'best.pt')
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        write_json(dict(status='running',epoch=epoch+1,best_epoch=best_epoch),out/'status.json')
        print(record,flush=True)
    write_json(dict(status='completed',phase='training',epochs=epochs,best_epoch=best_epoch),out/'status.json')

if __name__=='__main__':main()
