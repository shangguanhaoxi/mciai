import argparse,gc,hashlib,json,math,os,random,platform,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
import transformers
import SimpleITK as sitk
from data_pipeline import load_data,images,sha,LABELS
from vision_encoder import load_vision,check_processor,check_pair_order,encode
from model import DualVisionHead
from metrics import PCOLS,decorate,patient_predictions,metrics,threshold

def atomic_save(obj,path):
    tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)

def write_json(obj,path):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
    os.replace(tmp,path)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def rng_state():
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),python=random.getstate(),numpy=np.random.get_state())

def restore_rng(x):
    torch.set_rng_state(x['torch']); torch.cuda.set_rng_state_all(x['cuda']); random.setstate(x['python']); np.random.set_state(x['numpy'])

def extract(parts,root,model_dir,out,fingerprint,device,batch,smoke):
    path=out/'frozen_tokens.pt'
    if path.exists() and not smoke:
        cache=torch.load(path,map_location='cpu',weights_only=True)
        assert cache['fingerprint']==fingerprint,'Cache fingerprint differs'
        for split,df in parts.items():
            assert cache[split]['ids']==df.case_id.tolist()
            assert cache[split]['tokens'].shape==(len(df),2,256,1152)
        return cache
    vision,processor=load_vision(model_dir,device)
    check_processor(processor)
    print('Vision frozen parameters:',sum(p.numel() for p in vision.parameters()),flush=True)
    cache={'fingerprint':fingerprint}
    for split,df in parts.items():
        if smoke and split!='train': continue
        rows=list(df.itertuples(index=False))
        if smoke: rows=rows[:batch*5]
        chunks=[]
        for i in range(0,len(rows),batch):
            ims=[]
            for row in rows[i:i+batch]:
                b,c,_=images(row,root); ims.extend([b,c])
            z=encode(vision,processor,ims,device).reshape(-1,2,256,1152)
            # Check exact processor ordering and repeat single-image encoding.
            if i==0:
                check_pair_order(processor,ims)
                separate=torch.cat([encode(vision,processor,[im],device) for im in ims[:2]])
                torch.testing.assert_close(z[0].float(),separate.float(),rtol=0,atol=0)
            chunks.append(z)
            if i%(batch*10)==0: print(f'Extract {split}: {min(i+batch,len(rows))}/{len(rows)}',flush=True)
        cache[split]=dict(ids=[r.case_id for r in rows],tokens=torch.cat(chunks))
    del vision,processor
    gc.collect();torch.cuda.empty_cache()
    if not smoke: atomic_save(cache,path)
    return cache

@torch.no_grad()
def predict(head,tokens,df,batch,device):
    head.eval()
    probs=torch.cat([head(x.to(device)).softmax(-1).cpu() for x in tokens.split(batch)]).numpy()
    ret=df[['case_id','patient_id','label_id']].copy()
    ret[PCOLS]=probs
    return decorate(ret)

def optimizer_for(head,cfg):
    decay=[]; no=[]
    for name,p in head.named_parameters():
        (no if p.ndim==1 or name.endswith('.bias') else decay).append(p)
    return torch.optim.AdamW([{'params':decay,'weight_decay':cfg['weight_decay']},{'params':no,'weight_decay':0}],lr=cfg['lr_heads'])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.yaml'))
    p.add_argument('--mode',choices=['smoke','train','evaluate'],required=True)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    c=yaml.safe_load(args.config.read_text()); t=c['train']
    assert c['group']=='A_prime' and c['fold']==0 and c['label_order']==LABELS
    assert t['precision']=='bf16' and not t['random_augmentation']
    root=args.data_root or Path(c['data_root'])
    model_dir=root/c['model_dir']; out=root/c['output_root']/'A_prime'/'fold_0'/f"seed_{c['seed']}"
    if args.mode=='smoke': out=out/'smoke_single_image_v2'
    out.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 CUDA GPU required'
    device=torch.device('cuda')
    seed_all(c['seed'])
    parts=load_data(root,c['manifest'],c['splits'],c['fold'])
    model_files=['config.json','preprocessor_config.json','model.safetensors.index.json']
    hashes={str(root/c[k]):sha(root/c[k]) for k in ('manifest','splits')}
    hashes.update({str(model_dir/f):sha(model_dir/f) for f in model_files})
    # Record actual image hashes; no Mask or report is read by A-prime.
    for df in parts.values():
        for row in df.itertuples():
            case=row.case_id; directory=root/'重新标注_按编号整理'/case
            for f in (directory/(case+'.nrrd'),directory/'CDFI_224.png'):
                hashes[str(f)]=sha(f)
    code_hashes={f.name:sha(f) for f in Path(__file__).parent.glob('*.py')}
    shard_names=set(json.loads((model_dir/'model.safetensors.index.json').read_text())['weight_map'].values())
    shard_meta={s:( (model_dir/s).stat().st_size,(model_dir/s).stat().st_mtime_ns) for s in sorted(shard_names)}
    env=dict(python=platform.python_version(),torch=str(torch.__version__),transformers=transformers.__version__,simpleitk=sitk.Version_VersionString(),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    fingerprint=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes,code=code_hashes,shards=shard_meta,env=env),sort_keys=True).encode()).hexdigest()
    if (out/'audit.json').exists():
        assert json.loads((out/'audit.json').read_text())['fingerprint']==fingerprint,'Run fingerprint differs; use new output_root'
    write_json(dict(fingerprint=fingerprint,hashes=hashes,shards=shard_meta,code_hashes=code_hashes,split_counts={k:dict(exams=len(v),patients=v.patient_id.nunique()) for k,v in parts.items()}),out/'audit.json')
    write_json(env,out/'environment.json')
    (out/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    batch=int(t['micro_batch_exams']); accumulation=int(t['grad_accumulation'])
    seed_all(c['seed'])
    head=DualVisionHead().to(device)
    print('Trainable heads:',sum(p.numel() for p in head.parameters()),flush=True)
    if args.mode=='train' and (out/'last.pt').exists() and not args.resume:
        raise RuntimeError('Existing run: use --resume; no overwrite')
    if args.mode=='evaluate' and not (out/'best.pt').exists():
        raise FileNotFoundError(out/'best.pt')
    cache=extract(parts,root,model_dir,out,fingerprint,device,batch,args.mode=='smoke')
    if args.mode=='evaluate':
        ck=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
        assert ck['fingerprint']==fingerprint
        head.load_state_dict(ck['head'])
        val=predict(head,cache['validation']['tokens'],parts['validation'],batch,device)
        test=predict(head,cache['test']['tokens'],parts['test'],batch,device)
        vp=patient_predictions(val); tp=patient_predictions(test); cut=threshold(vp)
        for name,df in [('val_predictions',val),('test_predictions',test),('val_patient',vp),('test_patient',tp)]:
            df=df.assign(fold=0,seed=c['seed'],threshold=cut,malignant_decision=df.malignant_score>cut)
            df.to_csv(out/(name+'.csv'),index=False)
        write_json(dict(best_epoch=ck['epoch'],threshold=cut,validation=metrics(vp,cut),test_patient=metrics(tp,cut),test_exam=metrics(test,cut)),out/'metrics.json')
        write_json(dict(status='completed',phase='evaluation'),out/'status.json')
        print((out/'metrics.json').read_text(),flush=True);return
    x=cache['train']['tokens']; df=parts['train'].iloc[:len(x)]
    y=torch.tensor(df.label_id.to_numpy(),dtype=torch.long)
    w=torch.tensor(df.weight.to_numpy(),dtype=torch.float32)
    opt=optimizer_for(head,t)
    epochs=1 if args.mode=='smoke' else int(t['epochs'])
    updates=math.ceil(len(x)/(batch*accumulation)); total=epochs*updates
    warm=max(1,math.ceil(total*t['warmup_ratio']))
    def lr(step):
        if step<warm:return (step+1)/warm
        return .5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr)
    start=0; best=(-1.,float('-inf')); history=[]
    if args.resume and (out/'last.pt').exists():
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert ck['fingerprint']==fingerprint
        head.load_state_dict(ck['head']);opt.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
        start=ck['epoch'];best=tuple(ck['best']);history=ck['history'];restore_rng(ck['rng'])
    for epoch in range(start,epochs):
        begin=time.monotonic(); head.train();torch.cuda.reset_peak_memory_stats()
        order=torch.randperm(len(x),generator=torch.Generator().manual_seed(c['seed']+epoch))
        sum_loss=0.
        for window in order.split(batch*accumulation):
            opt.zero_grad(set_to_none=True)
            for idx in window.split(batch):
                logits=head(x[idx].to(device))
                loss=(F.cross_entropy(logits,y[idx].to(device),reduction='none')*w[idx].to(device)).sum()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                (loss/len(window)).backward();sum_loss+=loss.item()
            for name,param in head.named_parameters():
                if param.grad is None or not torch.isfinite(param.grad).all():raise RuntimeError('Missing or invalid gradient '+name)
            torch.nn.utils.clip_grad_norm_(head.parameters(),t['grad_clip_norm'],error_if_nonfinite=True)
            opt.step();scheduler.step()
        if args.mode=='smoke':
            head.eval()
            with torch.no_grad(): before=head(x[:1].to(device)).softmax(-1)
            atomic_save(head.state_dict(),out/'smoke_head.pt')
            clone=DualVisionHead().to(device).eval();clone.load_state_dict(torch.load(out/'smoke_head.pt',weights_only=True))
            with torch.no_grad():torch.testing.assert_close(before,clone(x[:1].to(device)).softmax(-1))
            write_json(dict(status='completed',loss=sum_loss/len(x),peak_gpu_bytes=torch.cuda.max_memory_allocated(),updates=updates),out/'status.json')
            print('A-prime smoke passed',flush=True);return
        val=predict(head,cache['validation']['tokens'],parts['validation'],batch,device)
        m=metrics(patient_predictions(val))
        score=(m['macro_f1'],-m['nll'])
        if score>best:
            best=score
            atomic_save(dict(head=head.state_dict(),epoch=epoch+1,fingerprint=fingerprint),out/'best.pt')
        record=dict(epoch=epoch+1,loss=sum_loss/len(x),val_macro_f1=m['macro_f1'],val_nll=m['nll'],lr=opt.param_groups[0]['lr'],seconds=time.monotonic()-begin,peak_gpu_bytes=torch.cuda.max_memory_allocated())
        history.append(record)
        atomic_save(dict(head=head.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch+1,best=best,history=history,rng=rng_state(),fingerprint=fingerprint),out/'last.pt')
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        write_json(dict(status='running',epoch=epoch+1),out/'status.json')
        print(record,flush=True)
    write_json(dict(status='completed',phase='training',epochs=epochs),out/'status.json')

if __name__=='__main__': main()
