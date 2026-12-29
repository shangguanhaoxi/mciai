"""Official processor, real multimodal token alignment, fresh LoRA, and batched generation."""
from __future__ import annotations

from collections import Counter
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from data_v3 import EVIDENCE_PREFILL, STAGES, WEIGHTS, input_row, messages, target_layout, training_refs
from generation import SAMPLE, TokenMonitor, presence_scores
from model_data import SEQ, collate, image_pair, preprocess
from parse_v3 import parse_output, segment_lengths, unique_block


def text_decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def native_prefix(processor, msgs, *, thinking):
    rendered = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=thinking)
    marker = "<|im_start|>assistant"
    at = rendered.rfind(marker)
    if at < 0:
        raise ValueError("cannot find the native assistant generation prefix")
    suffix = rendered[at:]
    prefilled = suffix.rstrip().endswith("<think>")
    if thinking != prefilled or (not thinking and not suffix.endswith("<think>\n\n</think>\n\n")):
        raise ValueError("unexpected native Thinking prefix; verify the official template")
    item = preprocess(processor, msgs, generate=True, thinking=thinking)
    p = processor.tokenizer
    suffix_ids = p.encode(suffix, add_special_tokens=False)
    ids = item["input_ids"][0]
    if not suffix_ids or len(suffix_ids) > ids.numel() or ids[-len(suffix_ids):].tolist() != suffix_ids:
        raise ValueError("rendered assistant prefix differs from multimodal token suffix")
    return {k: v.squeeze(0) if k in SEQ else v for k, v in item.items()}, prefilled


def eos_marker(p):
    s = "<|im_end|>"
    token = p.convert_tokens_to_ids(s)
    if not isinstance(token, int) or p.convert_ids_to_tokens(token) != s:
        raise ValueError("expected native assistant termination token")
    return token


def roles_for_offsets(chars, offsets, *, legacy=False):
    """Keep structural + one trusted semantic role; never unmask unknown content."""
    result = []
    for a, b in offsets:
        roles = set(chars[a:b])
        semantic = roles - {0}
        if not roles or -1 in roles or len(semantic) > 1 or (legacy and len(roles) != 1):
            result.append(-1)
        else:
            result.append(next(iter(semantic)) if semantic else 0)
    return result


def completion_alignment(p, row, refs, kind):
    text, chars, eos, spans = target_layout(row, refs, kind)
    if not p.is_fast:
        raise ValueError("training requires tokenizer offset mapping")
    m = p(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = m["input_ids"], m["offset_mapping"]
    if not ids or text_decode(p, ids) != text:
        raise ValueError("completion does not round-trip through native tokenizer")
    g = roles_for_offsets(chars, offsets)
    old_text, old_chars, _, _ = target_layout(row, refs, kind, legacy=True)
    if old_text != text:
        raise AssertionError("boundary correction must not change target text")
    old = roles_for_offsets(old_chars, offsets, legacy=True)
    def touching(name):
        a,b = spans[name]
        return [i for i,(l,r) in enumerate(offsets) if l < b and r > a]
    def check_span(name, allowed):
        a,b = spans[name]
        ii = touching(name)
        covered = {pos for i in ii for pos in range(max(a,offsets[i][0]), min(b,offsets[i][1]))}
        if covered != set(range(a,b)) or any(g[i] not in allowed for i in ii):
            raise ValueError(f"required supervision lost at {name}")
    if eos:
        check_span("formal_answer", {3})
        check_span("answer_close", {0,3})
        bridge=touching("masked_reasoning_bridge")
        if not bridge or any(g[i]>=0 for i in bridge) or 4 in g or "<think>" in text:
            raise ValueError("reasoning bridge and its mixed boundary tokens must be fully masked")
        # At least one unmasked structural answer-open token must survive even
        # if its first token also touches the masked preceding newline.
        if not any(g[i]==0 for i in touching("answer_open")):
            raise ValueError("answer opening structure lost alignment")
    if kind == "evidence" and 0 not in g:
        raise ValueError("evidence structure lost tokenizer alignment")
    boundary = []
    for name in spans:
        if name.endswith((".open", ".close")):
            ii = touching(name)
            boundary.append(dict(boundary=name, tokens=len(ii),
                                 old_supervised=sum(old[i]>=0 for i in ii),
                                 new_supervised=sum(g[i]>=0 for i in ii)))
    end = eos_marker(p)
    if end in ids:
        raise ValueError("a target unexpectedly contains an embedded end token")
    if eos:
        ids = [*ids, end]
        g.append(0)
    audit = dict(view="formal" if eos else "prefix",
                 tokens=dict(Counter(STAGES[x] for x in g if x>=0)),
                 supervised_eos=int(eos),
                 rationale_context_tokens=0,
                 masked_reasoning_bridge_tokens=len(touching("masked_reasoning_bridge")),
                 boundaries=boundary, continuation_tokens=len(ids))
    return ids, g, audit


def align_target(processor, row, prompt, max_length, kind, *, reviewed=None, loader=image_pair):
    review = reviewed or {}
    refs, origins = training_refs(row, review.get("visual"))
    if kind!="evidence":
        raise ValueError("Only the formal CoT training view is supported")
    ids, g, audit = completion_alignment(processor.tokenizer, row, refs, kind)
    prefix, _ = native_prefix(processor, messages(input_row(row), prompt, loader(input_row(row)),
                                                 "formal"), thinking=True)
    lead = prefix["input_ids"].clone()
    n = lead.numel() + len(ids)
    if n > max_length:
        raise ValueError(f"training sequence of {n} tokens exceeds --max-length={max_length}; not truncated")
    for k in list(prefix):
        if k in SEQ:
            new = ids if k == "input_ids" else [1 if k == "attention_mask" else 0] * len(ids)
            prefix[k] = torch.cat([prefix[k], prefix[k].new_tensor(new)])
    if not torch.equal(lead, prefix["input_ids"][:lead.numel()]):
        raise AssertionError("multimodal training prefix was mutated")
    groups = torch.tensor([-1] * lead.numel() + g, dtype=torch.long)
    prefix["groups"] = groups
    prefix["labels"] = prefix["input_ids"].masked_fill(groups < 0, -100)
    return prefix, origins


class TrainingViews(Dataset):
    def __init__(self, rows, processor, prompt, max_length, reviewed):
        self.rows, self.processor, self.prompt = rows, processor, prompt
        self.max_length, self.reviewed = max_length, reviewed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        kind = "evidence"
        try:
            return align_target(self.processor, row, self.prompt, self.max_length, kind,
                                reviewed=self.reviewed.get(row["case_id"]))[0]
        except (OSError, ValueError, RuntimeError) as exc:
            detail = str(exc) if str(exc).startswith("training sequence") else type(exc).__name__
            raise RuntimeError(f"training position {index + 1}, view {kind}: {detail}") from None


def lora_model(base, *, rank, alpha, dropout, checkpointing=True):
    from peft import LoraConfig, get_peft_model
    from model_utils import find_language_linear_targets
    targets = find_language_linear_targets(base, "bf16_lora")
    base.requires_grad_(False)
    model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                                          bias="none", target_modules=targets, task_type="CAUSAL_LM"))
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    if not names or any("lora_" not in name or "language_model" not in name or "visual" in name for name in names):
        raise ValueError("trainable parameters outside the approved language-only LoRA")
    return model, names, targets


def supervised_loss(model, batch, *, with_views=False):
    """Compute causal loss only on positions with an actual target token."""
    labels, groups = batch["labels"][:, 1:], batch["groups"][:, 1:]
    selected = labels.ne(-100)
    if not bool(selected.any(1).all()):
        raise ValueError("training view without supervised tokens")
    pos = selected.any(0).nonzero().flatten()  # positions of causal predictors, not target IDs
    labels, groups = labels[:, pos], groups[:, pos]
    selected = labels.ne(-100)
    inputs = {k: v for k, v in batch.items() if k not in ("labels", "groups")}
    logits = model(**inputs, logits_to_keep=pos, use_cache=False).logits
    if logits.shape[:2] != labels.shape:
        raise RuntimeError("model did not honor the supervised predictor positions")
    ce = F.cross_entropy(logits[selected].float(), labels[selected], reduction="none")
    bidx = selected.nonzero()[:, 0]
    gidx = groups[selected]
    sums = ce.new_zeros((labels.shape[0], len(STAGES))).index_put_((bidx, gidx), ce, accumulate=True)
    counts = ce.new_zeros(sums.shape).index_put_((bidx, gidx), torch.ones_like(ce), accumulate=True)
    # Exact V1: stage means first; normalize only present semantic groups.
    # Structure is a separate additive term, never in the normalizer.
    means = sums / counts.clamp_min(1)
    w = counts[:, 1:].gt(0) * ce.new_tensor(WEIGHTS[1:])
    normalizer=w.sum(1)
    if not bool(normalizer.gt(0).all()):
        raise ValueError("missing all factual/label groups")
    loss = ((w * means[:, 1:]).sum(1) / normalizer + WEIGHTS[0]*means[:, 0]).mean()
    stats = {name: [float(sums[:, i].sum().detach()), int(counts[:, i].sum())]
             for i, name in enumerate(STAGES) if bool(counts[:, i].sum())}
    if with_views:
        view_stats = {}
        for name, mask in (("formal",counts[:,3]>0),("prefix",counts[:,3]==0)):
            if bool(mask.any()):
                view_stats[name] = dict(exams=int(mask.sum()),
                    stages={stage:[float(sums[mask,i].sum().detach()),int(counts[mask,i].sum())]
                            for i,stage in enumerate(STAGES) if bool(counts[mask,i].sum())},
                    supervised_eos=int(mask.sum()) if name=="formal" else 0)
        return loss, stats, view_stats
    return loss, stats


def provided_tokens(tokenizer,prefix):
    if prefix not in ("",EVIDENCE_PREFILL):
        raise ValueError("only the fixed evidence opener may be supplied")
    ids=tokenizer.encode(prefix,add_special_tokens=False) if prefix else []
    if prefix and (not ids or text_decode(tokenizer,ids)!=prefix or eos_marker(tokenizer) in ids):
        raise ValueError("evidence opener does not exactly roundtrip as a continuation")
    return ids


def prepare_prompt(processor, row, prompt, max_prompt, *, arm="formal", loader=image_pair, provided_prefix=""):
    item, prefilled = native_prefix(processor, messages(row, prompt, loader(row), arm), thinking=arm != "visible-cot")
    extra=provided_tokens(processor.tokenizer,provided_prefix)
    if extra:
        if arm!="formal" or not prefilled:
            raise ValueError("evidence prefill requires native formal Thinking")
        # Append exactly the supplied continuation to the verified native
        # assistant prefix; do not retokenize existing prompt/vision IDs.
        for key in item.keys() & SEQ:
            vals=extra if key=="input_ids" else [1 if key=="attention_mask" else 0]*len(extra)
            item[key]=torch.cat((item[key],item[key].new_tensor(vals)))
    if item["input_ids"].numel() > max_prompt:
        raise ValueError("native image+text prompt exceeds max_prompt; no truncation")
    return item, prefilled


def generate_batch(model, processor, packed, *, arm, cap, penalty, loop_cfg, greedy=False,
                   evidence_stop=False, test_logits_processor=None, progress=None, provided_prefix=""):
    """Call generate exactly once; stop repetition/evidence at row granularity."""
    from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
    p = processor.tokenizer
    injected=provided_tokens(p,provided_prefix)
    if injected and (arm!="formal" or evidence_stop or any(
            not native or item["input_ids"][-len(injected):].tolist()!=injected
            for item,native in packed)):
        raise ValueError("explicit prefill does not match the packed native input")
    eos = model.generation_config.eos_token_id
    eos = sorted(set(([eos] if isinstance(eos, int) else list(eos or [])) + [eos_marker(p)]))
    pad = p.pad_token_id
    if pad is None:
        raise ValueError("official processor must supply padding token")
    device = model.get_input_embeddings().weight.device
    batch = {k: v.to(device) for k, v in collate([item for item, _ in packed], pad, left=True).items()}
    width = batch["input_ids"].shape[-1]
    monitor = TokenMonitor(len(packed), width, eos, loop_cfg)
    stopped = [None] * len(packed)
    last_check = 0
    start = report_at = perf_counter()
    report_step = report_tokens = 0

    def report(step, *, done=False):
        nonlocal report_at, report_step, report_tokens
        if progress is None:
            return
        now=perf_counter()
        if not done and step and step-report_step<64 and now-report_at<5:
            return
        count=sum(len(s.tokens) for s in monitor.scanners)
        active=sum(not end and not s.hit for end,s in zip(monitor.ended,monitor.scanners))
        progress(dict(state='decoded' if done else 'generating', decode_steps=step,
                      active_cases=0 if done else active, observed_output_tokens=count,
                      tokens_per_second=round((count-report_tokens)/max(1e-9,now-report_at),2) if step else 0,
                      elapsed_seconds=round(now-start,2)))
        report_at,report_step,report_tokens=now,step,count

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            nonlocal last_check
            hits = monitor.scan(input_ids)
            step = input_ids.shape[-1] - width
            if not evidence_stop:
                report(step)
                return hits
            if step >= last_check + 8:
                suffix = input_ids[:, width:].tolist()
                for i, ids in enumerate(suffix):
                    if stopped[i] is None and not monitor.ended[i] and not monitor.scanners[i].hit:
                        text = text_decode(p, ids)
                        if unique_block(text.split("</think>", 1)[0], "evidence") is not None:
                            stopped[i] = step
                            monitor.ended[i] = True
                last_check = step
            report(step)
            return hits | torch.tensor([at is not None for at in stopped], device=input_ids.device)

    class Presence(LogitsProcessor):
        def __call__(self, ids, scores):
            return presence_scores(ids, scores, width, penalty)

    sampling = {"do_sample": False} if greedy else SAMPLE
    cfg = GenerationConfig(**sampling, eos_token_id=eos, pad_token_id=pad, num_beams=1,
                           max_new_tokens=cap, use_cache=True, return_dict_in_generate=False)
    processors = [Presence()]
    if test_logits_processor is not None:  # injected only by the tiny CPU test
        processors.append(test_logits_processor)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = report_at = perf_counter()
    report(0)
    with torch.inference_mode():
        output = model.generate(**batch, generation_config=cfg,
                                logits_processor=LogitsProcessorList(processors),
                                stopping_criteria=StoppingCriteriaList([Stop()]))
    monitor.scan(output, final=True)
    report(output.shape[-1]-width,done=True)
    seconds = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else None
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    result = []
    for i, ids in enumerate(output[:, width:].tolist()):
        end = next((j for j, token in enumerate(ids) if token in eos), None)
        hit = monitor.scanners[i].hit
        if hit:
            observed = ids[:monitor.notified[i]]
            effective = observed[:hit["halt_at_token"]]
            hit = {**hit, "notified_at_step": monitor.notified[i]}
            finish = "loop"
        elif stopped[i] is not None:
            observed = effective = ids[:stopped[i]]
            finish = "evidence_stop"
        elif end is not None:
            observed, effective, finish = ids[:end + 1], ids[:end], "eos"
        else:
            observed = effective = ids
            finish = "max_new_tokens" if len(ids) == cap else "unexpected_stop"
        suffix = text_decode(p, effective)
        raw = text_decode(p, observed)
        prefilled = packed[i][1]
        continuation=provided_prefix+suffix
        parsed = parse_output(continuation, prefilled=prefilled, finish_reason=finish, arm=arm)
        lengths=segment_lengths(p,continuation,prefilled,arm)
        if injected:
            parsed["evidence_open_supplied"]=True
            for k in ("thinking","evidence"):
                lengths[k]=max(0,lengths[k]-len(injected))
        result.append(dict(parsed=parsed, raw_generation=raw, generated_token_ids=observed,
                           generated_tokens=len(observed), finish_reason=finish, prefilled=prefilled,
                           eos_token_ids=eos, pad_token_id=pad, loop=hit, batch_seconds=seconds,
                           peak_allocated_mib=peak, device_name=device_name,
                           stage_token_lengths_approx=lengths,
                           **(dict(provided_prefix=provided_prefix,provided_prefix_token_ids=injected,
                                   provided_prefix_tokens=len(injected)) if injected else {})))
    return result


def token_audit(ds):
    counts, lengths = Counter(), []
    for i in range(len(ds)):
        item = ds[i]
        lengths.append(item["input_ids"].numel())
        counts.update(STAGES[g] for g in item["groups"].tolist() if g >= 0)
    return {"tokens": dict(counts), "min_length": min(lengths), "max_length": max(lengths)}
