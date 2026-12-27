"""Frozen GPU inference and full code-sequence scoring. Tiny CPU test injects runtimes."""
from __future__ import annotations
import json, math, random
from pilot_core import LABELS,VISUAL_PROMPT,SCORE_PROMPT,IMAGE_KEYS,parse_visual
from run_v2 import template_prefix
from generation import TokenMonitor

MODES=("S1","S2","S3")
def clean_images(row):
    from PIL import Image
    from model_data import image_pair
    if set(row)!=set(IMAGE_KEYS):raise ValueError("image loader received private non-image fields")
    a,b=image_pair(row)
    # Copy only pixels, never hand the processor a path, filename or PNG metadata.
    return tuple(Image.frombytes(i.mode,i.size,i.tobytes()) for i in (a,b))

def visual_messages(row,loader=clean_images):
    if set(row)!=set(IMAGE_KEYS):raise ValueError("visual generation accepts only image transport keys")
    x,y=loader(row)
    return [{"role":"user","content":[{"type":"text","text":VISUAL_PROMPT},
                                     {"type":"image","image":x},{"type":"image","image":y}]}]

def scoring_messages(spec,mode,loader=clean_images):
    if mode not in MODES or set(spec)!={"images","clinical","verified"}:
        raise ValueError("scoring request may not carry labels, reports, original notes or candidate IDs")
    text=SCORE_PROMPT+"\n"+json.dumps(dict(**spec["verified"],clinical=spec["clinical"]),
                                        ensure_ascii=False,separators=(",",":"))
    if mode=="S2":
        return [{"role":"user","content":text}]
    a,b=loader(spec["images"])
    return [{"role":"user","content":[{"type":"text","text":text},{"type":"image","image":a},{"type":"image","image":b}]}]

def eos_pad(p,m):
    eos=m.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else list(eos or [])
    eom=p.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eom,int) or p.tokenizer.convert_ids_to_tokens(eom)!="<|im_end|>":
        raise ValueError("Invalid original assistant message terminator")
    eos=sorted(set(eos+[eom]))
    pad=p.tokenizer.pad_token_id
    return eos,eos[0] if pad is None else pad

def sampler_uniform(seed,cap):
    rng=random.Random(seed)
    return [rng.random() for _ in range(cap)]

def choose_sample(scores,u):
    """Explicit row-local sampling after temperature, top-k and HF-style top-p."""
    top=scores.float().div(.8).topk(min(20,scores.shape[-1]),dim=-1)
    probs=top.values.softmax(-1)
    keep=(probs.cumsum(-1)-probs)<.95
    probs=probs.masked_fill(~keep,0)
    cut=probs.cumsum(-1)
    selected=(cut<=u.unsqueeze(-1)*cut[:,-1:]).sum(-1).clamp_max(cut.shape[-1]-1)
    return top.indices.gather(-1,selected.unsqueeze(-1))

def generate(p,m,inputs,seeds,cap=1024):
    import torch
    from transformers import GenerationConfig,LogitsProcessor,StoppingCriteria
    from model_data import collate,preprocess,SEQ
    d=m.get_input_embeddings().weight.device
    eos,pad=eos_pad(p,m)
    examples=[]
    for row in inputs:
        msg=visual_messages(row)
        template_prefix(p,msg,1)
        item=preprocess(p,msg,generate=True,thinking=False)
        examples.append({k:v.squeeze(0) if k in SEQ else v for k,v in item.items()})
    x={k:v.to(d) for k,v in collate(examples,pad,left=True).items()}
    width=x["input_ids"].shape[-1]
    monitor=TokenMonitor(len(inputs),width,eos,{})
    uniforms=torch.tensor([sampler_uniform(s,cap) for s in seeds],device=d,dtype=torch.float32).clamp_max(1-2**-24)
    class Sample(LogitsProcessor):
        def __call__(self,ids,scores):
            idx=choose_sample(scores,uniforms[:,ids.shape[-1]-width])
            return torch.full_like(scores,float("-inf")).scatter_(1,idx,0)
    class Stop(StoppingCriteria):
        def __call__(self,ids,scores,**kw):
            return monitor.scan(ids)
    with torch.inference_mode():
        out=m.generate(**x,generation_config=GenerationConfig(do_sample=False,eos_token_id=eos,
                 pad_token_id=pad,max_new_tokens=cap,num_beams=1,use_cache=True),
                 logits_processor=[Sample()],stopping_criteria=[Stop()])
    monitor.scan(out,final=True)
    records=[]
    for i,tokens in enumerate(out[:,width:].tolist()):
        first=next((j for j,t in enumerate(tokens) if t in eos),None)
        use=tokens if first is None else tokens[:first+1]
        hit=monitor.scanners[i].hit
        hit=dict(hit,notified_at_step=monitor.notified[i]) if hit else None
        if hit:
            use=use[:hit["notified_at_step"]]
            payload=use[:hit["halt_at_token"]]
            finish="loop"
        else:
            payload=use if first is None else use[:-1]
            finish="eos" if first is not None else "max_tokens"
        decode=lambda ts:p.tokenizer.decode(ts,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        status,e=parse_visual(decode(payload),finish)
        records.append(dict(status=status,visual=e,raw_generation=decode(use),output_token_ids=use,
                            generated_tokens=len(use),finish_reason=finish,loop=hit))
    return records

def label_suffixes(tokenizer,prefix):
    a=tokenizer(prefix,add_special_tokens=False)["input_ids"]
    out={}
    for label in LABELS:
        b=tokenizer(prefix+label,add_special_tokens=False)["input_ids"]
        if b[:len(a)]!=a or len(b)<=len(a):
            raise ValueError(f"Answer-prefix token boundary merges for {label}")
        out[label]=b[len(a):]
    return out

def normalize_loglikelihood(scores):
    if set(scores)!=set(LABELS) or any(not math.isfinite(x) for x in scores.values()):
        raise ValueError("Invalid five-code sequence scoring")
    peak=max(scores.values())
    z=peak+math.log(sum(math.exp(x-peak) for x in scores.values()))
    return {k:v-z for k,v in scores.items()}

def score(p,m,inputs,mode,sequence_batch):
    """Teacher-force all label tokens; stream flattened rows in small batches."""
    import torch
    from model_data import collate,preprocess,SEQ,VISION
    d=m.get_input_embeddings().weight.device
    _,pad=eos_pad(p,m)
    results=[{} for _ in inputs]
    suffix_audit=[{} for _ in inputs]
    queue=[]
    def flush():
        if not queue:return
        data={k:v.to(d) for k,v in collate([q[3] for q in queue],pad,left=True).items()}
        maxkeep=1+max(len(q[2]) for q in queue)
        with torch.inference_mode():
            out=m(**data,use_cache=False,logits_to_keep=maxkeep).logits
            width=out.shape[1]
            for j,(i,y,code,_) in enumerate(queue):
                n=len(code)
                logits=out[j,width-n-1:width-1].float().log_softmax(-1)
                code_ids=torch.tensor(code,device=d)
                results[i][y]=float(logits.gather(1,code_ids[:,None]).sum().item())
        queue.clear()
    for i,req in enumerate(inputs):
        msg=scoring_messages(req,mode)
        rendered=template_prefix(p,msg,1)
        suffix=label_suffixes(p.tokenizer,rendered)
        suffix_audit[i]=suffix
        if mode=="S2":
            pre=p.tokenizer(rendered,return_tensors="pt",add_special_tokens=False)
            pre={k:v for k,v in pre.items() if k in ("input_ids","attention_mask")}
        else:
            pre=preprocess(p,msg,generate=True,thinking=False)
        # End of the official assistant prefix must survive processor vision token expansion.
        marker=rendered.rfind("<|im_start|>assistant")
        if marker<0:raise ValueError("Official assistant generation prefix not found")
        suffix_text=p.tokenizer(rendered[marker:],add_special_tokens=False)["input_ids"]
        if pre["input_ids"][0,-len(suffix_text):].tolist()!=suffix_text:
            raise ValueError("Processor changed the assistant answer suffix")
        for y,ids in suffix.items():
            item={k:torch.cat((v.squeeze(0),v.new_tensor(ids if k=="input_ids" else [1 if k=="attention_mask" else 0]*len(ids))))
                  if k in SEQ else v for k,v in pre.items()}
            queue.append((i,y,ids,item))
            if len(queue)==sequence_batch:flush()
    flush()
    return [dict(log_likelihood=r,logp=normalize_loglikelihood(r),label_token_ids=s)
            for r,s in zip(results,suffix_audit,strict=True)]

class Backend:
    def __init__(self,model_dir,adapter):
        self.base_dir=model_dir;self.adapter=adapter;self.runtime=None;self.current=None
    def load(self,mode):
        if self.current==mode:return self.runtime
        import gc,torch
        from run_cot_v1 import load_model
        from model_data import BASE
        from model_utils import load_qwen_model
        from transformers import AutoProcessor
        self.runtime=None;gc.collect();torch.cuda.empty_cache()
        if mode=="base":
            p=AutoProcessor.from_pretrained(str(self.base_dir),local_files_only=True)
            m=load_qwen_model(self.base_dir,"bf16_lora",training=False,force_gpu=True).eval()
        else:
            p,m,_,_=load_model(self.base_dir,train=False,adapter=self.adapter)
        self.runtime=(p,m);self.current=mode
        return self.runtime
    def generate(self,rows,seeds):
        return generate(*self.load("adapter"),rows,seeds)
    def score(self,rows,mode,sequence_batch):
        return score(*self.load("base" if mode=="S3" else "adapter"),rows,mode,sequence_batch)
