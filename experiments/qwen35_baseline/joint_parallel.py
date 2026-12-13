"""Four concurrent preparation workers, one GPU owner, joint-only evaluation.

Four independent 9B BF16 replicas do not have safe headroom on one A100 80GB.
Use a bounded four-worker preparation pipeline and batched GPU generation;
never shorten the output or omit invalid cases. Cache one raw result per case.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image
from data_pipeline import make_messages, apply_chat_template
from dual_image_io import check_grid

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def prepare(record):
    with Image.open(record["image_path"]) as src:
        image=src.convert("RGB")
    return make_messages(record,image,"joint")

def collate(items,pad):
    lengths=[x["input_ids"].shape[-1] for x in items]
    width=max(lengths)
    keys=set(items[0])
    if any(set(x)!=keys for x in items):
        raise ValueError("Processor keys differ")
    out={}
    for k in keys:
        vals=[x[k] for x in items]
        if not all(torch.is_tensor(v) for v in vals):
            raise ValueError(f"Unexpected non-tensor {k}")
        if k=="pixel_values" or k.endswith("_grid_thw"):
            out[k]=torch.cat(vals,dim=0)
        elif k in {"input_ids","attention_mask","mm_token_type_ids","token_type_ids"}:
            if any(v.shape!=(1,n) for v,n in zip(vals,lengths)):
                raise ValueError(f"Unexpected shape {k}")
            out[k]=torch.cat([torch.nn.functional.pad(v,(width-n,0),value=pad if k=="input_ids" else 0)
                              for v,n in zip(vals,lengths)],dim=0)
        else:
            raise ValueError(f"Unsupported processor field {k}")
    if out["image_grid_thw"].shape!=(2*len(items),3):
        raise ValueError("Batch does not contain two grids per case")
    return out

class JointEngine:
    def __init__(self,model,processor,max_tokens,workers=4,batch_size=8):
        self.model,self.processor=model,processor
        self.max_tokens,self.batch_size=max_tokens,batch_size
        self.pool=ThreadPoolExecutor(max_workers=workers)
        self.pad=processor.tokenizer.pad_token_id
        if self.pad is None:
            self.pad=processor.tokenizer.eos_token_id
        self.batch_enabled=False

    def close(self):
        self.pool.shutdown(wait=True)

    @torch.inference_mode()
    def generate(self,messages,batched):
        items=[apply_chat_template(self.processor,m,True) for m in messages]
        for x in items:
            check_grid(x)
        if batched and len(items)>1:
            inputs=collate(items,self.pad)
        elif len(items)==1:
            inputs=items[0]
        else:
            raise ValueError("Serial generation requires one case")
        inputs={k:v.to(self.model.device) if torch.is_tensor(v) else v for k,v in inputs.items()}
        output=self.model.generate(**inputs,max_new_tokens=self.max_tokens,
                                  do_sample=False,use_cache=True,pad_token_id=self.pad)
        return [s.strip() for s in self.processor.batch_decode(
            output[:,inputs["input_ids"].shape[-1]:],skip_special_tokens=True)]

    def parity(self,records,path):
        if self.batch_size==1 or len(records)<2:
            atomic_json(path,{"enabled":False,"reason":"batch size or validation count < 2"})
            return
        messages=list(self.pool.map(prepare,records))
        torch.cuda.synchronize()
        t=time.monotonic()
        reference=[self.generate([m],False)[0] for m in messages]
        torch.cuda.synchronize()
        serial=time.monotonic()-t
        elapsed=None
        match=False
        reason=None
        try:
            t=time.monotonic()
            batched=self.generate(messages,True)
            torch.cuda.synchronize()
            elapsed=time.monotonic()-t
            match=reference==batched
            if not match:
                reason="raw output mismatch"
        except (RuntimeError,ValueError,TypeError) as e:
            reason=f"{type(e).__name__}: {str(e)[:300]}"
        torch.cuda.empty_cache()
        self.batch_enabled=bool(match and elapsed is not None and elapsed<serial)
        atomic_json(path,{"enabled":self.batch_enabled,"exact_match":match,"n":len(records),
                         "serial_seconds":serial,"batch_seconds":elapsed,
                         "speedup":serial/elapsed if elapsed else None,"reason":reason})
        print(f"[validation parity] batch_enabled={self.batch_enabled}, reason={reason}",flush=True)

    def safe_generate(self,messages):
        if not self.batch_enabled or len(messages)==1:
            return [self.generate([m],False)[0] for m in messages]
        try:
            return self.generate(messages,True)
        except (torch.cuda.OutOfMemoryError,ValueError) as e:
            print(f"[batch fallback] {type(e).__name__}",flush=True)
        torch.cuda.empty_cache()
        # Do not silently use a different batch shape that has not passed parity.
        self.batch_enabled=False
        return [self.generate([m],False)[0] for m in messages]

    def run(self,records,cache,progress_prefix='joint'):
        cache.mkdir(parents=True,exist_ok=True)
        rows=[]
        start=time.monotonic()
        pending=[]
        for r in records:
            case=str(r["case_id"])
            if not case or any(c not in "0123456789-_" for c in case):
                raise ValueError(f"Unsafe case id {case}")
            p=cache/(case+".json")
            if p.exists():
                x=json.loads(p.read_text())
                if x["case_id"]!=case or not isinstance(x["raw"],str):
                    raise RuntimeError(f"Invalid cache {p}")
                rows.append(x)
            else:
                pending.append(r)
        done=len(rows)
        # Four-worker prefetch of the next chunk overlaps CPU preparation with GPU decoding.
        chunks=[pending[i:i+self.batch_size] for i in range(0,len(pending),self.batch_size)]
        futures=[self.pool.submit(prepare,r) for r in chunks[0]] if chunks else []
        for i,chunk in enumerate(chunks):
            messages=[f.result() for f in futures]
            futures=[self.pool.submit(prepare,r) for r in chunks[i+1]] if i+1<len(chunks) else []
            raw=self.safe_generate(messages)
            if len(raw)!=len(chunk):
                raise RuntimeError("Output count mismatch")
            for r,s in zip(chunk,raw):
                case=str(r["case_id"])
                row={"case_id":case,"raw":s}
                atomic_json(cache/(case+".json"),row)
                rows.append(row)
            n=len(rows)
            rate=(n-done)/max(time.monotonic()-start,1e-6)
            print(f"[{progress_prefix}] {n}/{len(records)} ETA={(len(records)-n)/rate/60:.1f} min",flush=True)
        by_id={r["case_id"]:r["raw"] for r in rows}
        if len(by_id)!=len(records) or set(by_id)!={str(r["case_id"]) for r in records}:
            raise RuntimeError("Incomplete or duplicate evaluation coverage")
        return [by_id[str(r["case_id"])] for r in records]
