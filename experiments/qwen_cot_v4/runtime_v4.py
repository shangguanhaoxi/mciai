"""V4 training continuations; truth is added only after generation."""
from __future__ import annotations

import hashlib
import re
from time import perf_counter

import torch
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from contract import early_diagnosis
from data_v3 import INPUT_KEYS, LABELS, PLACEHOLDER, _LEAK, input_risks, input_row, target_layout, training_refs
from generation import SAMPLE, TokenMonitor, presence_scores
from model_data import SEQ, collate, image_pair
from runtime_v3 import eos_marker, native_prefix, roles_for_offsets, text_decode

OP = "\n<differential_reasoning>\n"
CLOSE = "</differential_reasoning>"
AFTER = "\n<answer>"
MARKER = re.compile(r"</?(?:think|evidence|visual|clinical|differential_reasoning|answer)\s*>|<\|[^>]*\|>", re.I)


def encode(t, text):
    ids = t.encode(text, add_special_tokens=False)
    if text_decode(t, ids) != text or eos_marker(t) in ids:
        raise ValueError("a continuation failed exact tokenizer round-trip")
    return ids


def prompt_item(processor, row, prompt, loader=image_pair):
    if set(row) != INPUT_KEYS or input_risks(row) or prompt.count(PLACEHOLDER) != 1:
        raise ValueError("unscreened input or invalid prompt")
    images = loader(row)
    if len(images) != 2:
        raise ValueError("expected two images")
    msgs = [{"role": "user", "content": [
        *[{"type": "image", "image": im} for im in images],
        {"type": "text", "text": prompt.replace(PLACEHOLDER, row["outpatient_text"], 1)}]}]
    base, opened = native_prefix(processor, msgs, thinking=False)
    if opened:
        raise AssertionError("native Thinking unexpectedly open")
    return base


def append(item, ids):
    return {k: (torch.cat((v,v.new_tensor(ids if k == "input_ids" else
                         [int(k=="attention_mask")]*len(ids)))) if k in SEQ else v)
            for k,v in item.items()}


def classify_conflict(body, expected):
    # Deliberately conservative: only explicit self-declared conclusions.
    found = re.findall(r"(?:最终(?:判断|诊断|选择)|最可能|首选)(?:的亚型)?(?:是|为|[:：])?\s*(ACC|BCA|MEC|PA|WT)(?![A-Za-z])",body)
    return None if not found else found[-1]!=expected


def ref_prefix(processor, row, prompt, max_length, reviewed, loader=None):
    t=processor.tokenizer
    refs, _=training_refs(row,reviewed.get("visual"))
    if early_diagnosis(refs) or any(_LEAK.search(v) or MARKER.search(v)
              for group in refs.values() for v in group.values() if isinstance(v,str)):
        raise ValueError("diagnosis/answer/markup in training reference evidence")
    # V3 layout is used for evidence character roles only. Never read this
    # case's true category or report narrative into a generation message.
    scaffold, roles, _, spans=target_layout({"subtype":"PA"},refs,"evidence")
    end=spans["masked_reasoning_bridge"][0]
    evidence=scaffold[:end]
    z=t(evidence,add_special_tokens=False,return_offsets_mapping=True)
    assert z["input_ids"]==encode(t,evidence)
    ev_groups=roles_for_offsets(roles[:end],z["offset_mapping"])
    lead=prompt_item(processor,input_row(row),prompt,**({"loader":loader} if loader else {}))
    prefix_ids=z["input_ids"]+encode(t,OP)
    lead_gen=append(lead,prefix_ids)
    reserved=len(encode(t,CLOSE))+len(encode(t,AFTER))+max(len(encode(t,x)) for x in LABELS)+len(encode(t,"</answer>"))+1
    cap=max_length-lead_gen["input_ids"].numel()-reserved
    if cap<0:
        raise ValueError("reference evidence, complete classification and EOS do not fit; no cases dropped")
    return lead,lead_gen,[*ev_groups,*([0]*len(encode(t,OP)))],cap


def extract_reason(raw, cause):
    body,close,_=raw.partition(CLOSE)
    if not close:
        return "",cause
    if not body.strip():
        return "","empty"
    if MARKER.search(body):
        return "","nested_marker"
    return body,"closed"


def generate_reasons(model, processor, packed, caps, penalty, *, progress=None, force=None):
    """Generate each body in eval/no-grad, independently stop at first close/EOS/cap/loop."""
    t=processor.tokenizer
    if len(packed)!=len(caps) or not packed or min(caps)<1:
        raise ValueError("invalid generation batch/caps")
    native_eos=model.generation_config.eos_token_id
    eos=set(([native_eos] if isinstance(native_eos,int) else list(native_eos or []))+[eos_marker(t)])
    pad=t.pad_token_id
    batch=collate(packed,pad,left=True)
    device=model.get_input_embeddings().weight.device
    batch={k:v.to(device) for k,v in batch.items()}
    width=batch["input_ids"].shape[1]
    monitor=TokenMonitor(len(packed),width,eos,{})
    done=[None]*len(packed)
    tick=perf_counter()
    last=(0,tick)
    class Penalty(LogitsProcessor):
        def __call__(self, ids, scores):
            return presence_scores(ids,scores,width,penalty)
    class Stop(StoppingCriteria):
        def __call__(self, ids, scores, **kwargs):
            nonlocal last
            n=ids.shape[1]-width
            hits=monitor.scan(ids).tolist()
            tails=ids[:,max(width,ids.shape[1]-24):].tolist()
            for i,tail in enumerate(tails):
                if done[i] is not None:
                    continue
                if CLOSE in text_decode(t,tail):
                    done[i]=(n,"closed")
                elif tail[-1] in eos:
                    done[i]=(n,"eos_missing_close")
                elif hits[i]:
                    done[i]=(n,"loop")
                elif n>=caps[i]:
                    done[i]=(n,"truncated")
            now=perf_counter()
            if progress and (n-last[0]>=64 or now-last[1]>=5 or all(done)):
                total=sum(x[0] if x else n for x in done)
                progress(dict(decode_steps=n,active_cases=sum(x is None for x in done),
                              generated_tokens=total,elapsed_seconds=round(now-tick,3),
                              tokens_per_second=round(total/max(now-tick,1e-5),2)))
                last=(n,now)
            return torch.tensor([x is not None for x in done],device=ids.device,dtype=torch.bool)
    was=model.training
    model.eval()
    try:
        # HF generates PAD for previously stopped rows when EOS-aware.
        with torch.no_grad():
            result=model.generate(**batch,generation_config=GenerationConfig(
                **SAMPLE,max_new_tokens=max(caps),pad_token_id=pad,eos_token_id=sorted(eos),use_cache=True),
                logits_processor=LogitsProcessorList([Penalty()]+([force(width)] if force else [])),
                stopping_criteria=StoppingCriteriaList([Stop()]))
    finally:
        model.train(was)
    ans=[]
    for i,ids in enumerate(result[:,width:].tolist()):
        n,cause=done[i] or (min(len(ids),caps[i]),"truncated")
        ids=ids[:n]
        raw=text_decode(t,ids)
        body,finish=extract_reason(raw,cause)
        if cause=="loop":
            body,finish="","loop"
        body_ids=encode(t,body) if body else []
        if len(body_ids)>caps[i]:
            body,finish,body_ids="","retokenized_over_budget",[]
        ans.append(dict(raw_token_ids=ids,raw_text=raw,body=body,body_ids=body_ids,
                        reason_token_count=len(body_ids),finish_reason=finish,elapsed_seconds=round(perf_counter()-tick,3)))
    return ans


def build_target(t, prefix, prefix_groups, label, body_ids, *, supervise_tags, max_length):
    close=encode(t,CLOSE)
    ans_open=encode(t,AFTER)
    answer=encode(t,label)
    eos=eos_marker(t)
    assert label in LABELS and answer
    ids=body_ids+close+ans_open+answer+encode(t,"</answer>")+[eos]
    groups=torch.tensor([*prefix_groups,*([-1]*len(body_ids)),*([0 if supervise_tags else -1]*len(close)),
                        *([0]*len(ans_open)),*([3]*len(answer)),
                        *([0]*(len(encode(t,"</answer>"))+1))],dtype=torch.long)
    if not supervise_tags:
        groups[len(prefix_groups)-len(encode(t,OP)):len(prefix_groups)]=-100
    item=append(prefix,ids)
    head=prefix["input_ids"].numel()
    assert item["input_ids"].numel()<=max_length and item["input_ids"].numel()==groups.numel()
    assert item["input_ids"][head:head+len(body_ids)].tolist()==body_ids
    assert bool(item["attention_mask"][head:head+len(body_ids)].all())
    assert text_decode(t,item["input_ids"][groups==3].tolist())==label
    assert groups[-1]==0 and item["input_ids"][-1]==eos and 4 not in groups
    item["groups"]=groups
    item["labels"]=item["input_ids"].masked_fill(groups<0,-100)
    assert bool(item["labels"][head:head+len(body_ids)].eq(-100).all())
    return item,dict(reason_supervised_tokens=0, supervised_eos=1, class_tokens=len(answer),
                     reason_structure_tokens=(len(close)+len(encode(t,OP))) if supervise_tags else 0,
                     reason_context_attention_verified=True, context_matches_generation=True,
                     context_sha256=hashlib.sha256(text_decode(t,body_ids).encode()).hexdigest())
