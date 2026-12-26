"""Native Thinking capture with row-local exact token-loop termination."""
from __future__ import annotations
import json
import re
from pathlib import Path
from time import perf_counter

from contract import LABELS, FIELDS, INFERENCE_KEYS, early_diagnosis

DEFAULT_LOOP = dict(min_period=8, max_period=512, min_cycles=3, min_coverage=64,
                    check_interval=8, single_token_run=32)
SAMPLE = dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=20,
              min_p=0.0, repetition_penalty=1.0)
DEFAULT_PRESENCE = 1.5
EV = re.compile(r"<evidence>\s*(.*?)\s*</evidence>", re.S)
ORDER = re.compile(r"\s*<evidence>\s*(.*?)\s*</evidence>\s*<assessment>\s*(.*?)\s*</assessment>\s*\Z", re.S)

def loop_config(params):
    d = dict(DEFAULT_LOOP, **params)
    if set(d) != set(DEFAULT_LOOP) or any(type(v) is not int or v < 1 for v in d.values()):
        raise ValueError("loop settings must be positive integer values with known names")
    if d["min_period"] > d["max_period"] or d["min_cycles"] < 3:
        raise ValueError("invalid window or cycles < 3")
    return d

class Scanner:
    """Scan every appended endpoint; rolling hash only prefilters exact comparisons."""
    def __init__(self, spec):
        self.cfg = loop_config(spec)
        self.tokens, self.prefix, self.powers = [], [0], [1]
        self.repeat = 0
        self.hit = None
        self.mask = (1 << 64) - 1

    def append(self, token):
        if self.hit is not None:
            return self.hit
        c = self.cfg
        self.repeat = self.repeat+1 if self.tokens and token == self.tokens[-1] else 1
        self.tokens.append(token)
        self.prefix.append((self.prefix[-1]*1000003 + token+1) & self.mask)
        self.powers.append(self.powers[-1]*1000003 & self.mask)
        end = len(self.tokens)
        def hit(p, k):
            return dict(halt_at_token=end, period=p, cycles=k, coverage=p*k)
        if self.repeat >= c["single_token_run"]:
            self.hit = hit(1, self.repeat)
            return self.hit
        first = max(c["min_cycles"]*c["min_period"], c["min_coverage"])
        if end < first:
            return None
        ts = self.tokens
        def digest(lo, hi):
            return (self.prefix[hi] - self.prefix[lo]*self.powers[hi-lo]) & self.mask
        for p in range(c["min_period"], min(c["max_period"], end//c["min_cycles"])+1):
            k = max(c["min_cycles"], (c["min_coverage"]+p-1)//p)
            if end < k*p or ts[-1] != ts[-p-1] or ts[-1] != ts[-2*p-1]:
                continue
            last = digest(end-p, end)
            if all(digest(end-i*p, end-(i-1)*p) == last for i in range(2, k+1)):
                base = ts[end-p:]
                if ts[end-k*p:end] == base*k:
                    self.hit = hit(p, k)
                    return self.hit
        return None

class TokenMonitor:
    def __init__(self, batch, width, eos, cfg):
        self.cfg = loop_config(cfg)
        self.width = width
        self.eos = set(eos)
        self.scanners = [Scanner(cfg) for _ in range(batch)]
        self.ended = [False]*batch
        self.notified = [None]*batch
        self.seen = 0
    def scan(self, ids, *, final=False):
        import torch
        n = ids.shape[-1]-self.width
        if n >= self.seen+ self.cfg["check_interval"] or final:
            suffix = ids[:, self.width+self.seen:].tolist()
            for i, ts in enumerate(suffix):
                if self.ended[i] or self.scanners[i].hit:
                    continue
                for tok in ts:
                    if tok in self.eos:
                        self.ended[i] = True
                        break
                    if self.scanners[i].append(tok):
                        self.notified[i] = n
                        break
            self.seen = n
        return torch.tensor([s.hit is not None for s in self.scanners], device=ids.device, dtype=torch.bool)

def presence_scores(ids, scores, width, penalty):
    import torch
    if ids.shape[-1] == width or penalty == 0:
        return scores
    seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, ids[:, width:], True)
    return scores - seen.to(scores.dtype)*penalty

def normalized_json(s):
    def distinct(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj
    try:
        v = json.loads(s, object_pairs_hook=distinct, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, RecursionError):
        return None
    return v if isinstance(v, dict) else None

def valid_evidence(x):
    return isinstance(x, dict) and all(
        isinstance(x.get(g), dict) and all(isinstance(x[g][k], str) for k in fields if k in x[g])
        for g, fields in FIELDS.items())

def parse(raw, *, prefilled, finished, loop=None):
    original = raw.strip()
    thought = None
    answer = original
    if prefilled or answer.startswith("<think>"):
        answer = answer.removeprefix("<think>")
        thought, close, answer = answer.partition("</think>")
        if not close:
            answer = ""
    evidence_hit = EV.match(answer.lstrip())
    evidence = normalized_json(evidence_hit[1]) if evidence_hit else None
    evidence_valid = valid_evidence(evidence)
    form = ORDER.fullmatch(answer)
    assessment = normalized_json(form[2]) if form else None
    label = assessment.get("tumor_subtype") if assessment else None
    if loop:
        status = "loop_detected"
    elif not finished:
        status = "max_tokens"
    elif not (form and evidence_valid and assessment is not None and
              all(isinstance(assessment.get(k), str) for k in ("basis", "limitations"))):
        status = "invalid_format"
    elif not isinstance(label, str) or label not in LABELS:
        status = "missing_answer"
    else:
        status = "success"
    return dict(status=status, evidence_valid=evidence_valid, evidence=evidence if evidence_valid else None,
                early_diagnosis=early_diagnosis(evidence) if evidence_valid else False,
                empty_evidence_fields=[f"{g}.{k}" for g, ks in FIELDS.items()
                                       for k in ks if evidence_valid and not evidence[g].get(k, "").strip()],
                assessment=assessment if status == "success" else None,
                prediction=label if status == "success" else None,
                native_thinking=thought, visible_text=answer)

def make_record(tokenizer, ids, eos, cap, hit, prefilled):
    effective = list(ids)
    eos_index = next((i for i,t in enumerate(effective) if t in eos), None)
    finished = eos_index is not None
    if finished:
        effective = effective[:eos_index+1]
    observed = effective[:hit["notified_at_step"]] if hit else effective
    if hit:
        effective = observed[:hit["halt_at_token"]]
    decode = lambda ts: tokenizer.decode(ts, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    raw = decode(observed)
    content = decode(effective[:-1] if finished and not hit else effective)
    if not hit and not finished and len(effective) != cap:
        raise ValueError("generation ended before its limit without EOS or loop")
    record = parse(content, prefilled=prefilled, finished=finished, loop=hit)
    if hit:
        hit = dict(hit, stage=("native_thinking" if (prefilled or "<think>" in content) and "</think>" not in content
                               else "assessment" if "<assessment>" in record["visible_text"]
                               else "evidence" if "<evidence>" in record["visible_text"] else "visible_unstructured"))
    # Re-encoded section lengths are explicitly approximate because boundary BPE merges can differ.
    def section(tag):
        text = record["visible_text"]
        a = text.find(f"<{tag}>")
        if a < 0:
            return ""
        close = f"</{tag}>"
        b = text.find(close,a+len(tag)+2)
        return text[a:b+len(close)] if b >= 0 else text[a:]
    count = lambda s: len(tokenizer.encode(s, add_special_tokens=False)) if s else 0
    return dict(record, raw_generation=raw, generated_token_ids=observed, generated_tokens=len(observed),
                finish_reason="loop" if hit else "eos" if finished else "max_new_tokens",
                stage_token_lengths_approx=dict(thinking=count(record["native_thinking"]),
                                               evidence=count(section("evidence")),
                                               assessment=count(section("assessment"))),
                loop=hit)

def run_batch(model, processor, rows, device, *, cfg, max_tokens, max_prompt, penalty):
    import torch
    from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
    from contract import query
    from model_data import preprocess, collate, image_pair, SEQ

    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos,int) else list(eos or [])
    eom = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eom,int) or processor.tokenizer.convert_ids_to_tokens(eom) != "<|im_end|>":
        raise ValueError("official tokenizer has no assistant termination marker")
    eos = sorted(set(eos + [eom]))
    pad = processor.tokenizer.pad_token_id
    if pad is None:
        pad = eos[0]
    examples = []
    for row in rows:
        if set(row) != set(INFERENCE_KEYS):
            raise ValueError("Inference received fields outside the input allowlist")
        m = query(row, image_pair)
        on, off = (processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=mode) for mode in (True, False))
        if on == off or not on.rstrip().endswith("<think>") or off.rstrip().endswith("<think>"):
            raise ValueError("Qwen native Thinking chat template did not roundtrip")
        item = preprocess(processor, m, generate=True, thinking=True)
        if item["input_ids"].shape[-1] > max_prompt:
            raise ValueError("input would be truncated; increase max_prompt")
        examples.append({k: v.squeeze(0) if k in SEQ else v for k,v in item.items()})
    x = {k:v.to(device) for k,v in collate(examples, pad, left=True).items()}
    width = x["input_ids"].shape[1]
    monitor = TokenMonitor(len(rows), width, eos, cfg)
    class StopLoop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return monitor.scan(input_ids)
    class Presence(LogitsProcessor):
        def __call__(self, input_ids, scores):
            return presence_scores(input_ids, scores, width, penalty)
    start = perf_counter()
    with torch.inference_mode():
        effective = GenerationConfig(**SAMPLE, eos_token_id=eos, pad_token_id=pad,
                                     num_beams=1, use_cache=True, max_new_tokens=max_tokens,
                                     return_dict_in_generate=False)
        output = model.generate(
            **x, generation_config=effective,
            stopping_criteria=StoppingCriteriaList([StopLoop()]),
            logits_processor=LogitsProcessorList([Presence()]))
    monitor.scan(output, final=True)
    elapsed = perf_counter()-start
    return [dict(make_record(processor.tokenizer, ids, eos, max_tokens,
                                 dict(s.hit,notified_at_step=monitor.notified[i]) if s.hit else None,
                                 prefilled=True),
                 batch_seconds=elapsed, eos_token_ids=eos, pad_token_id=pad)
            for i,(ids,s) in enumerate(zip(output[:,width:].tolist(), monitor.scanners, strict=True))]

def offline_replay(raw_file, validation_rows, cfg):
    raw_rows = [json.loads(l) for l in Path(raw_file).read_text().splitlines() if l.strip()]
    valid_ids = {r["case_id"] for r in validation_rows}
    keys = [str(r["case_id"]) for r in raw_rows]
    if not keys or len(keys) != len(set(keys)) or not set(keys) <= valid_ids or any(r.get("split") != "validation" for r in raw_rows):
        raise ValueError("Replay is restricted to the original validation split and unique cases")
    result = []
    for i,r in enumerate(raw_rows,1):
        tok = r.get("generated_token_ids")
        if not isinstance(tok, list) or not all(type(t) is int for t in tok):
            raise ValueError("Exact replay requires saved raw token IDs")
        eos = set(r.get("eos_token_ids") or [])
        scanner = Scanner(cfg)
        for t in tok:
            if t in eos or scanner.append(t):
                break
        hit = scanner.hit
        result.append(dict(position=i, hit=hit, original_finish=r.get("finish_reason"),
                           original_parse=r.get("parse_status"),
                           tokens_avoided=max(0,len(tok)-hit["halt_at_token"]) if hit else 0))
    return dict(rows=len(result), hit=sum(x["hit"] is not None for x in result),
                hits_on_original_complete=sum(x["hit"] is not None and x["original_parse"]=="complete" for x in result),
                tokens_avoided=sum(x["tokens_avoided"] for x in result), cases=result)
