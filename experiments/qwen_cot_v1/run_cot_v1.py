#!/usr/bin/env python3
"""Fold0 two-stage CoT V1: preflight, train, infer, score, select, replay."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import subprocess
import tempfile
import os

from contract import (read_data, audit_images, references, sha, STAGES, STAGE_WEIGHTS,
                      TEMPLATE, LABELS, inference_inputs)
from generation import DEFAULT_LOOP, DEFAULT_PRESENCE, SAMPLE, loop_config

ROOT = Path(__file__).resolve().parent

def atomic(path, data, *, ndjson=False):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    p = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
            p = Path(f.name)
            if ndjson:
                for obj in data:
                    f.write(json.dumps(obj, ensure_ascii=False)+"\n")
            else:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write("\n")
            f.flush(); os.fsync(f.fileno())
        p.replace(path)
    finally:
        if p:
            p.unlink(missing_ok=True)

def parse_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def dependencies():
    versions = {p:version(p) for p in ("torch","torchvision","transformers","peft","accelerate","pynrrd","Pillow")}
    for name in ("causal-conv1d","flash-linear-attention"):
        try:
            versions[name]=version(name)
        except PackageNotFoundError:
            versions[name]=None
    return versions

def code_identity():
    changed = subprocess.run(["git","status","--porcelain","--untracked-files=no","--",
                              "experiments/qwen_cot_v1","experiments/qwen35_baseline"], cwd=ROOT.parents[1],
                             capture_output=True,text=True,check=True).stdout.strip()
    commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip()
    paths = sorted(ROOT.glob("*.py"))
    return dict(commit=commit, dirty=bool(changed), files={p.name:sha(p) for p in paths})

def base_identity(root):
    p = Path(root)
    if not p.is_dir() or (p/"adapter_config.json").exists():
        raise ValueError("Pass the original local Qwen3.5-9B snapshot directory, not an adapter")
    cfg = parse_json(p/"config.json")
    if cfg.get("model_type")!="qwen3_5":
        raise ValueError("Not a Qwen3.5 multimodal model")
    # 9B configuration identity; do not permissively accept tiny test or alternate base models.
    text = cfg.get("text_config",{})
    if (text.get("hidden_size"),text.get("num_hidden_layers")) != (4096,32):
        raise ValueError("Base config does not match the Qwen3.5-9B language tower")
    files = sorted(p.glob("*.safetensors"))
    if not files:
        raise ValueError("Local model does not contain base weights")
    return dict(path=str(p.resolve()), small={f.name:sha(f) for f in sorted(p.iterdir())
            if f.is_file() and f.suffix in (".json",".jinja",".txt")}, weights=[
                [f.name,f.stat().st_size,f.stat().st_mtime_ns] for f in files])

def adapter_identity(path):
    p = Path(path)
    if not (p/"adapter_model.safetensors").is_file() or not (p/"adapter_config.json").is_file():
        raise ValueError("Expected a saved V1 PEFT adapter")
    if not (p/"v1_training_identity.json").is_file():
        raise ValueError("Adapter has no V1 training provenance")
    return dict(path=str(p.resolve()), files={f.name:sha(f) for f in sorted(p.iterdir()) if
                f.is_file() and f.name in {"adapter_model.safetensors","adapter_config.json","v1_training_identity.json"}})

def dataset_identity(args):
    return dict(manifest_sha256=sha(args.manifest),splits_sha256=sha(args.splits),fold=0)

def preflight(args, cohorts):
    from model_data import image_pair
    sizes = audit_images(cohorts, image_pair)
    coverage = Counter()
    for r in cohorts["train"]:
        weak,_ = references(r)
        for group, fields in weak.items():
            coverage.update(f"{group}.{key}" for key in fields)
    result = dict(cohorts={k:dict(exams=len(v),patients=len({r["patient_id"] for r in v}))
                           for k,v in cohorts.items()}, weak_target_coverage=dict(coverage),
                  reviewed_rationale_count=0, image_sizes=sizes,
                  preprocessing="2D uint8 NRRD stored orientation preserved, RGB CDFI, no manual crop, official processor",
                  data=dataset_identity(args))
    atomic(args.out,result)
    print(json.dumps(result,ensure_ascii=False))

def processor_metadata(processor):
    config = processor.image_processor.to_dict()
    return {k:v for k,v in config.items() if k in {"size","crop_size","do_center_crop","do_resize",
             "do_rescale","rescale_factor","do_normalize","image_mean","image_std","patch_size","merge_size"}}

def load_model(root, *, train, adapter=None, r=None, alpha=None, dropout=None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor
    import model_data  # registers the unchanged sibling baseline imports
    from model_utils import load_qwen_model, find_language_linear_targets
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Real 9B BF16 execution requires CUDA; use tests/test_v1.py for CPU smoke")
    processor = AutoProcessor.from_pretrained(str(root), local_files_only=True)
    base = load_qwen_model(root,"bf16_lora",training=train,force_gpu=True)
    if train:
        targets = find_language_linear_targets(base,"bf16_lora")
        if not targets or any("language_model" not in p or "visual" in p or "merger" in p for p in targets):
            raise ValueError("LoRA targets do not verify as language-only")
        base.requires_grad_(False)
        model = get_peft_model(base,LoraConfig(r=r,lora_alpha=alpha,lora_dropout=dropout,bias="none",
                                               target_modules=targets,task_type="CAUSAL_LM"))
        # Nonreentrant checkpointing preserves adapter gradients with frozen input embeddings.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        actual = [p for p,w in model.named_parameters() if w.requires_grad]
        if not actual or any("lora_" not in p or "language_model" not in p or "visual" in p or "merger" in p for p in actual):
            raise ValueError("Trainable parameters outside approved language LoRA")
    else:
        model = PeftModel.from_pretrained(base,str(adapter),is_trainable=False,local_files_only=True).eval()
        actual = []
        targets = []
    emb = model.get_input_embeddings().weight
    if emb.device.type != "cuda" or emb.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 embeddings on CUDA")
    return processor,model,actual,targets

def run_train(args, train_rows):
    import torch
    from transformers import set_seed
    from torch.utils.data import DataLoader
    from model_data import TrainingData, collate, weighted_loss
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Training output directory must be new; never overwrite checkpoints")
    if not 0 <= args.dropout < 1 or args.lr <= 0:
        raise ValueError("invalid train configuration")
    args.out.mkdir(parents=True,exist_ok=True)
    set_seed(args.seed)
    ident = dict(kind="cot_v1_sft_smoke" if args.smoke_count else "cot_v1_sft", code=code_identity(),data=dataset_identity(args), model=base_identity(args.model_dir),
                 deps=dependencies(),stage_weights=dict(zip(STAGES,STAGE_WEIGHTS)),seed=args.seed,
                 microbatch=args.microbatch,grad_accum=args.grad_accum,epochs=args.epochs,
                 r=args.rank,alpha=args.alpha,dropout=args.dropout,lr=args.lr,max_length=args.max_length,
                 hardware=torch.cuda.get_device_name(),template=TEMPLATE,labels=LABELS,reviewed_rationale_count=0)
    processor,model,names,targets = load_model(args.model_dir,train=True,r=args.rank,alpha=args.alpha,dropout=args.dropout)
    ident.update(processor=processor_metadata(processor),trainable_names=names,lora_targets=targets)
    assert len(train_rows)==233
    if args.smoke_count and args.smoke_count >= len(train_rows):
        raise ValueError("A training smoke must use a strict subset")
    ds = TrainingData(train_rows[:args.smoke_count] if args.smoke_count else train_rows,processor,args.max_length)
    ident.update(training_rows=len(ds))
    token_audit = Counter()
    length_audit = []
    for i in range(len(ds)):
        item=ds[i]
        length_audit.append(item["input_ids"].numel())
        token_audit.update(STAGES[g] for g in item["groups"].tolist() if g>=0)
    if token_audit["reason"] != 0 or token_audit["label"] == 0:
        raise ValueError("unexpected training supervision coverage")
    example = ds[0]
    # Print counts plus non-sensitive label/structure preview; visual/clinical values are redacted.
    print("SFT token audit:",dict(token_audit),"length min/max",min(length_audit),max(length_audit),flush=True)
    for i,stage in enumerate(STAGES):
        ids=example["input_ids"][example["groups"].eq(i)].tolist()
        decoded = processor.tokenizer.decode(ids) if stage in ("label","structure") else "[redacted clinical content]"
        print(stage, len(ids), decoded[:300], flush=True)
    ident.update(token_audit=dict(token_audit),min_length=min(length_audit),max_observed_length=max(length_audit))
    atomic(args.out/"train_config.json",ident)
    pad = processor.tokenizer.pad_token_id
    if pad is None:
        raise ValueError("Expected tokenizer pad token")
    loader = DataLoader(ds,batch_size=args.microbatch,shuffle=True,num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed),collate_fn=partial(collate,pad_id=pad))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    device=model.get_input_embeddings().weight.device
    log=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        sums=0.0
        for i,b in enumerate(loader):
            b={k:v.to(device) for k,v in b.items()}
            labels,groups=b.pop("labels"),b.pop("groups")
            first_in_window=(i//args.grad_accum)*args.grad_accum*args.microbatch
            window=min(len(ds)-first_in_window,args.grad_accum*args.microbatch)
            weight=labels.shape[0]/window
            output=model(**b,use_cache=False)
            loss=weighted_loss(output.logits,labels,groups)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite training loss")
            (loss*weight).backward()
            sums+=float(loss.detach())*labels.shape[0]
            if epoch==1 and i==0 and any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise ValueError("Frozen parameters received gradients")
            if (i+1)%args.grad_accum==0 or i+1==len(loader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
        epoch_cfg=dict(ident,epoch=epoch)
        tmp=args.out/f"checkpoint-{epoch:02d}_partial"
        model.save_pretrained(tmp)
        atomic(tmp/"v1_training_identity.json",epoch_cfg)
        tmp.rename(args.out/f"checkpoint-{epoch:02d}")
        log.append(dict(epoch=epoch,steps=len(loader),mean_loss=sums/len(ds)))
        atomic(args.out/"training_log.json",log)
        print(log[-1],flush=True)

def infer(args, cohort):
    import fcntl
    import torch
    from transformers import set_seed
    from generation import run_batch
    spec=loop_config(parse_json(args.loop_config) if args.loop_config else {})
    model_info, adapter = base_identity(args.model_dir),adapter_identity(args.adapter)
    training = parse_json(args.adapter/"v1_training_identity.json")
    if training["kind"]!="cot_v1_sft" or training["model"]!=model_info or training["data"]!=dataset_identity(args):
        raise ValueError("Adapter base or data differs from the V1 training provenance")
    ident=dict(kind="cot_v1_generation", split=args.split, rows=len(cohort), model=model_info, adapter=adapter,
               data=dataset_identity(args), code=code_identity(), deps=dependencies(), max_tokens=args.max_tokens,
               max_prompt=args.max_prompt, seed=args.seed,batch_size=args.batch_size,template=TEMPLATE,
               backend="transformers, BF16, SDPA, fixed-size row-local stopping",
               sampling=dict(SAMPLE,presence_penalty=args.presence_penalty,enable_thinking=True),loop=spec,
               hardware=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    if args.split=="test":
        if not args.selection:
            raise ValueError("Test requires locked validation selection")
        locked=parse_json(args.selection)["generate_config"]
        if {k:v for k,v in ident.items() if k not in {"split","rows"}} != {
                k:v for k,v in locked.items() if k not in {"split","rows","processor"}}:
            raise ValueError("Test configuration differs from the locked validation selection")
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".lock").open("w") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=args.out/"generate_config.json"
        if config.exists():
            saved=parse_json(config)
            if not args.resume or {k:v for k,v in saved.items() if k!="processor"}!=ident:
                raise ValueError("Resume requires identical run settings and --resume")
        elif any(p.name!=".lock" for p in args.out.iterdir()):
            raise ValueError("Nonempty unrecognized output directory")
        processor,model,_,_=load_model(args.model_dir,train=False,adapter=args.adapter)
        ident["processor"]=processor_metadata(processor)
        if config.exists() and parse_json(config)!=ident:
            raise ValueError("Resume processor mismatch")
        atomic(config,ident)
        device=model.get_input_embeddings().weight.device
        records=[]
        for first in range(0,len(cohort),args.batch_size):
            rows=cohort[first:first+args.batch_size]
            case_ids=[r["case_id"] for r in rows]
            path=args.out/"batches"/f"{first+1:04d}.json"
            if path.exists():
                rec=parse_json(path)
                if [g["case_id"] for g in rec]!=case_ids:
                    raise ValueError("Corrupt saved batch identity")
            else:
                set_seed(args.seed+first+(100000 if args.split=="test" else 0))
                rec=run_batch(model,processor,[inference_inputs(r) for r in rows],device,cfg=spec,max_tokens=args.max_tokens,
                              max_prompt=args.max_prompt,penalty=args.presence_penalty)
                rec=[dict(g,case_id=c,split=args.split) for c,g in zip(case_ids,rec,strict=True)]
                atomic(path,rec)
            records.extend(rec)
            print(f"{args.split}: {len(records)}/{len(cohort)}",dict(Counter(g["status"] for g in rec)),flush=True)
        atomic(args.out/"predictions.jsonl",records,ndjson=True)
        print("GENERATION COMPLETE",args.split,len(records),flush=True)

def evaluate(args, cohorts):
    from metrics import score
    ident=parse_json(args.result/"generate_config.json")
    if ident["data"]!=dataset_identity(args) or ident["split"] not in ("validation","test"):
        raise ValueError("Invalid split or incompatible dataset")
    cross = [json.loads(line) for line in (args.result/"predictions.jsonl").read_text().splitlines() if line.strip()]
    if any(x["split"]!=ident["split"] for x in cross):
        raise ValueError("Cross-split prediction records")
    metrics, details=score(cohorts[ident["split"]],cross)
    metrics.update(split=ident["split"],generate_config=ident)
    atomic(args.result/"evaluation_cases.jsonl",details,ndjson=True)
    atomic(args.result/"metrics.json",metrics)
    print(json.dumps(dict(states=metrics["states"],classification=metrics["classification"]),ensure_ascii=False))

def select(args):
    from metrics import select_validation
    data=[parse_json(p) for p in args.metrics]
    identities={(d["generate_config"]["data"]["manifest_sha256"],d["generate_config"]["data"]["splits_sha256"]) for d in data}
    if len(identities)!=1 or args.out.exists():
        raise ValueError("Select once into a new lock on a common validation cohort")
    best, signs=select_validation(data)
    locked=dict(generate_config=best["generate_config"],comparable_signs=signs,
                rule="within 2 pp of best validation success, then max mean full-positive extraction, then macro F1",
                input_metrics_sha256={str(p):sha(p) for p in args.metrics})
    atomic(args.out,locked)
    print("VALIDATION SELECTION LOCKED")

def integer(x):
    n=int(x)
    if n<1:
        raise argparse.ArgumentTypeError("must be positive")
    return n

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(required=True,dest="action")
    for mode in ("preflight","train","infer","evaluate","replay"):
        q=sub.add_parser(mode)
        q.add_argument("--manifest",type=Path,required=True)
        q.add_argument("--splits",type=Path,required=True)
        if mode!="evaluate":
            q.add_argument("--out",type=Path,required=True)
        if mode in ("train","infer"):
            q.add_argument("--model-dir",type=Path,required=True)
            q.add_argument("--seed",type=int,default=42)
        if mode=="train":
            for k,v in dict(rank=16,alpha=32,epochs=3,microbatch=1,grad_accum=16,max_length=4096).items():
                q.add_argument("--"+k.replace("_","-"),type=integer,default=v)
            q.add_argument("--smoke-count",type=integer,help="Train a short smoke subset; its adapter cannot enter formal evaluation")
            q.add_argument("--dropout",type=float,default=.05)
            q.add_argument("--lr",type=float,default=1e-4)
        elif mode=="infer":
            q.add_argument("--adapter",type=Path,required=True)
            q.add_argument("--split",choices=("validation","test"),required=True)
            q.add_argument("--selection",type=Path)
            q.add_argument("--batch-size",type=integer,required=True)
            q.add_argument("--max-tokens",type=integer,default=6144)
            q.add_argument("--max-prompt",type=integer,default=4096)
            q.add_argument("--presence-penalty",type=float,default=DEFAULT_PRESENCE)
            q.add_argument("--resume",action="store_true")
        elif mode=="evaluate":
            q.add_argument("--result",type=Path,required=True)
        elif mode=="replay":
            q.add_argument("--validation-predictions",type=Path,required=True)
        if mode in ("infer","replay"):
            q.add_argument("--loop-config",type=Path)
    q=sub.add_parser("select")
    q.add_argument("--metrics",type=Path,nargs="+",required=True)
    q.add_argument("--out",type=Path,required=True)
    args=p.parse_args(argv)
    if args.action=="select":
        select(args);return
    cohorts=read_data(args.manifest,args.splits)
    if args.action=="preflight":
        preflight(args,cohorts)
    elif args.action=="train":
        run_train(args,cohorts["train"])
    elif args.action=="infer":
        if not -2<=args.presence_penalty<=2:
            p.error("presence penalty outside [-2,2]")
        infer(args,cohorts[args.split])
    elif args.action=="evaluate":
        evaluate(args,cohorts)
    else:
        from generation import offline_replay
        spec=loop_config(parse_json(args.loop_config) if args.loop_config else {})
        r=offline_replay(args.validation_predictions,cohorts["validation"],spec)
        atomic(args.out,r)
        print({k:v for k,v in r.items() if k!="cases"})

if __name__=="__main__":
    main()
