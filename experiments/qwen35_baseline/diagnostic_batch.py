"""Conservative batched greedy inference for diagnostic runs.

Single GPU owner, four CPU input workers by default. No precision, prompt,
generation-budget or metric changes. Validation-only raw-output parity gate.
"""
from concurrent.futures import ThreadPoolExecutor
import time
import torch
from data_pipeline import apply_chat_template
from diagnostic_core import dump, messages_for, row_from_raw
from evaluate import to_device

class BatchUnsupported(RuntimeError):
    pass

def collate(items, pad):
    # Preserve the exact independently processed prompt and vision tensors.
    lengths = [x["input_ids"].shape[-1] for x in items]
    width = max(lengths)
    keys = set(items[0])
    if any(set(x) != keys for x in items):
        raise BatchUnsupported("heterogeneous processor keys")
    out = {}
    for k in keys:
        vals = [x[k] for x in items]
        if not all(torch.is_tensor(v) for v in vals):
            raise BatchUnsupported(f"non-tensor field: {k}")
        if k == "pixel_values" or k.endswith("_grid_thw"):
            out[k] = torch.cat(vals, dim=0)
        elif k in {"input_ids","attention_mask","token_type_ids","mm_token_type_ids"}:
            if any(v.ndim != 2 or v.shape != (1,n) for v,n in zip(vals,lengths)):
                raise BatchUnsupported(f"unexpected sequence shape: {k}")
            out[k] = torch.cat([torch.nn.functional.pad(v,(width-n,0),
                value=pad if k=="input_ids" else 0) for v,n in zip(vals,lengths)],dim=0)
        else:
            raise BatchUnsupported(f"unhandled processor field: {k}")
    return out

class Engine:
    def __init__(self, model, processor, single, batch_size, workers):
        self.model, self.processor, self.single = model, processor, single
        self.batch_size = batch_size
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.enabled = {}
        self.pad = processor.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = processor.tokenizer.eos_token_id

    def messages(self, records, task, variant, donors):
        return list(self.pool.map(lambda r: messages_for(r,task,variant,
            donors.get(str(r["case_id"])) if variant=="shuffle_image" else None),records))

    @torch.inference_mode()
    def raw_batch(self, messages, max_tokens):
        if len(messages)==1:
            return [self.single(self.model,self.processor,messages[0],max_tokens)]
        # Processor remains on one thread; only image decoding/message construction is parallel.
        items = [apply_chat_template(self.processor,m,True) for m in messages]
        inputs = to_device(collate(items,self.pad),self.model.device)
        output = self.model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False,
                                     use_cache=True,pad_token_id=self.pad)
        return [s.strip() for s in self.processor.batch_decode(
            output[:,inputs["input_ids"].shape[-1]:],skip_special_tokens=True)]

    def safe_batch(self, messages, max_tokens, variant):
        if not self.enabled.get((variant,max_tokens),False):
            return [self.single(self.model,self.processor,m,max_tokens) for m in messages]
        try:
            return self.raw_batch(messages,max_tokens)
        except (torch.cuda.OutOfMemoryError, BatchUnsupported) as exc:
            print(f"[batch fallback] {variant}/{max_tokens}: {type(exc).__name__}",flush=True)
        # Outside exception scope, so traceback-held tensors can be freed.
        torch.cuda.empty_cache()
        if len(messages)<=1:
            return [self.single(self.model,self.processor,m,max_tokens) for m in messages]
        mid=len(messages)//2
        return self.safe_batch(messages[:mid],max_tokens,variant)+self.safe_batch(messages[mid:],max_tokens,variant)

    def validate(self, records, variants, donors, path):
        # Check exact decoded strings, including JSON and evidence, not accuracy alone.
        # A finite gate is not proof of equality on every unseen case.
        report={}
        for variant in variants:
            for task,limit in (("classify",16),("joint",512)):
                messages=self.messages(records,task,variant,donors)
                torch.cuda.synchronize()
                t=time.perf_counter()
                single=[self.single(self.model,self.processor,m,limit) for m in messages]
                torch.cuda.synchronize()
                serial=time.perf_counter()-t
                reason=None
                try:
                    t=time.perf_counter()
                    batched=self.raw_batch(messages,limit)
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-t
                    passed=single==batched
                    if not passed: reason="raw output mismatch"
                except (RuntimeError, ValueError, TypeError, BatchUnsupported) as exc:
                    passed=False
                    elapsed=None
                    reason=f"{type(exc).__name__}: {str(exc)[:300]}"
                torch.cuda.empty_cache()
                # Also reject slower batching; compare on same validation messages.
                use=passed and elapsed is not None and elapsed<serial and len(messages)>1
                self.enabled[(variant,limit)]=use
                report[f"{variant}/{task}"]=dict(exact_match=passed,enabled=use,
                    serial_seconds=serial,batch_seconds=elapsed,
                    speedup=serial/elapsed if elapsed else None,reason=reason,
                    n=len(messages))
                dump(path,report)
                print(f"[parity] {variant}/{task} {report[f'{variant}/{task}']}",flush=True)

    def stage(self,path,records,variant,donors):
        import json
        rows=json.loads(path.read_text()) if path.exists() else []
        ids=[str(r["case_id"]) for r in records]
        if [r["case_id"] for r in rows]!=ids[:len(rows)] or len(rows)>len(ids):
            raise RuntimeError(f"Resume cache mismatch: {path}")
        while len(rows)<len(records):
            chunk=records[len(rows):len(rows)+self.batch_size]
            cls=self.safe_batch(self.messages(chunk,"classify",variant,donors),16,variant)
            joint=self.safe_batch(self.messages(chunk,"joint",variant,donors),512,variant)
            if len(cls)!=len(chunk) or len(joint)!=len(chunk):
                raise RuntimeError("Batch output count mismatch")
            rows.extend(row_from_raw(r,c,j,str(donors[str(r["case_id"])]["case_id"])
                        if variant=="shuffle_image" else None)
                        for r,c,j in zip(chunk,cls,joint))
            dump(path,rows)
            print(f"[{path.stem}] {len(rows)}/{len(records)}",flush=True)
        return rows
