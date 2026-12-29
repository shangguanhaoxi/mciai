#!/usr/bin/env python3
"""Fresh joint evidence+answer SFT and single-call V3 native-Thinking evaluation."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
from collections import Counter
from functools import partial
from pathlib import Path

from data_v3 import (COUNTS, HERE, LABELS, PROMPT, LEGACY_NO_THINK_PROMPT, EVIDENCE_PREFILL, STAGES, WEIGHTS, balanced_smoke,
                     clinical_reference, evidence_coverage, input_risks, input_row,
                     load_cohorts, prompt_text, read_review, sha)
from evaluate_v3 import diagnostic_edits, diagnostic_summary, score
from generation import DEFAULT_PRESENCE, SAMPLE, loop_config
from parse_v3 import parse_output
from run_cot_v1 import atomic, base_identity, dependencies, processor_metadata

VERSION = "qwen_cot_v3_r1_native_masked_bridge"
LEGACY_VERSIONS = {"qwen_cot_v3_v1", "qwen_cot_v3_r1", "qwen_cot_v3_r1_single_view",
                   "qwen_cot_v3_r1_joint_evidence_answer"}
KIND = "fresh_qwen_cot_v3_sft"
INFERENCE_PROMPT=PROMPT  # a single canonical prompt for new train and formal inference
FORMAL_PROTOCOL="single_native_thinking_evidence_reason_answer_v1"
VISIBLE_PROTOCOL="single_visible_evidence_reason_answer_v1"
VISIBLE_FREEZE="locked_visible_cot_comparison_v1"
VISIBLE_VALIDATION_COMMIT="4fa610ba62b7f0e74a3a5405112787d3d849e6e3"
VISIBLE_VALIDATION_CODE_DIGEST="deff61aad58b47e232da598c3311e8585c14258716afbe7dbae4bf4f6ac32e78"
# The migration changes only CLI/lock plumbing and its tests, not generation.
VISIBLE_MIGRATION_FILES={"qwen_cot_v3/run_v3.py","qwen_cot_v3/test_v3.py"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def readl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def data_identity(a):
    return {"manifest_sha256": sha(a.manifest), "splits_sha256": sha(a.splits), "fold": 0,
            "exclusions_sha256": sha(a.excluded_cases) if a.excluded_cases else None}


def code_identity():
    roots = [HERE, HERE.parent / "qwen_cot_v1", HERE.parent / "qwen35_baseline"]
    support = {"contract.py", "generation.py", "model_data.py", "metrics.py", "run_cot_v1.py",
               "dual_image_io.py", "model_utils.py", "finetune_config.py"}
    files = {f"{root.name}/{f.name}": sha(f) for root in roots for f in sorted(root.glob("*.py"))
             if root == HERE or f.name in support}
    return {"files": files, "commit": subprocess.check_output(
        ["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()}


def base_signature(where):
    meta = base_identity(where)
    return {"small_file_sha256": meta["small"], "weight_names_and_sizes": [w[:2] for w in meta["weights"]]}


def safe_output(path):
    path = Path(path)
    if path.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("write data, model and run outputs outside the source checkout")
    return path


def locked_directory(out):
    out.mkdir(parents=True, exist_ok=True)
    f = (out / ".lock").open("a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        f.close()
        raise
    return f


def exclusions(a, all_rows):
    known = {r["case_id"] for r in all_rows}
    manual = read_json(a.excluded_cases) if a.excluded_cases else {}
    if (not isinstance(manual, dict) or not set(manual) <= known or
        any(not isinstance(v, str) or not v.strip() for v in manual.values())):
        raise ValueError("exclusions must map known case IDs to nonempty generic reason codes")
    result = {}
    for r in all_rows:
        reasons = input_risks(r)
        if r["case_id"] in manual:
            reasons = [*reasons, "manual_input_quarantine"]
        if reasons:
            result[r["case_id"]] = reasons
    return result


def load_gpu(model_dir, *, adapter=None):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor
    from runtime_v3 import image_pair  # registers unchanged sibling model helpers
    from model_utils import load_qwen_model
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("actual 9B execution requires a CUDA GPU with BF16")
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = load_qwen_model(model_dir, "bf16_lora", training=adapter is None, force_gpu=True)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True).eval()
    w = model.get_input_embeddings().weight
    if w.device.type != "cuda" or w.dtype != torch.bfloat16:
        raise ValueError("expected BF16 embedding weights on CUDA")
    return processor, model


def supervision_coverage(rows, review):
    counts = {k: {"exams":0, "formal":0, "prefix":0} for k in LABELS}
    for r in rows:
        c = counts[r["subtype"]]
        c["exams"] += 1
        c["formal"] += 1
    return {"by_subtype": counts, "formal_answer_exams":sum(c["formal"] for c in counts.values()),
            "prefix_exams":sum(c["prefix"] for c in counts.values()),
            "training_views":len(rows)}


def supervision_audit(tokenizer, rows, review):
    from runtime_v3 import completion_alignment
    from data_v3 import training_refs
    result = supervision_coverage(rows, review)
    roles, by_view, by_boundary = Counter(), {}, {}
    for ordinal,r in enumerate(rows,1):
        reviewed = review.get(r["case_id"], {})
        refs, _ = training_refs(r, reviewed.get("visual"))
        for kind in ("evidence",):
            try:
                _,_,a = completion_alignment(tokenizer,r,refs,kind)
            except ValueError as exc:
                raise ValueError(f"supervision audit failed at train ordinal {ordinal}, {kind}: {exc}") from None
            view = by_view.setdefault(a["view"], Counter())
            view.update(a["tokens"])
            view.update(exams=1, eos=a["supervised_eos"], rationale_context_tokens=a["rationale_context_tokens"],
                        masked_reasoning_bridge_tokens=a["masked_reasoning_bridge_tokens"])
            roles.update(a["tokens"])
            for b in a["boundaries"]:
                c = by_boundary.setdefault(b["boundary"],Counter())
                c.update(occurrences=1,tokens=b["tokens"],old_supervised=b["old_supervised"],
                         new_supervised=b["new_supervised"],old_fully_supervised=int(b["old_supervised"]==b["tokens"]),
                         new_fully_supervised=int(b["new_supervised"]==b["tokens"]))
    result.update(tokens=dict(roles), views={k:dict(v) for k,v in by_view.items()},
                  supervise_reasoning=False)
    return result, [dict(boundary=k,**v,old_masked=v["tokens"]-v["old_supervised"],
                         new_masked=v["tokens"]-v["new_supervised"]) for k,v in sorted(by_boundary.items())]


def save_supervision(out, p, rows, review):
    audit, boundary = supervision_audit(p.tokenizer,rows,review)
    atomic(out / "supervision_audit.json",audit)
    with (out/"boundary_audit.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(boundary[0]))
        w.writeheader()
        w.writerows(boundary)
    return audit


def gate_training(rows, review):
    coverage = supervision_coverage(rows,review)
    if not rows or coverage["formal_answer_exams"]!=len(rows):
        raise ValueError("every trained case requires a real label and EOS")
    return coverage


def train(a, rows, blocked):
    import torch
    from torch.utils.data import DataLoader
    from transformers import set_seed
    from runtime_v3 import TrainingViews, collate, lora_model, supervised_loss, token_audit
    all_ids = {r["case_id"] for r in rows}
    review = read_review(a.reviewed_train, all_ids)
    selected = balanced_smoke(rows, preferred=set(review)) if a.smoke else rows
    usable = [r for r in selected if r["case_id"] not in blocked]
    if not usable or set(r["subtype"] for r in usable) != set(LABELS):
        raise ValueError("input quarantine left fewer than five covered subtypes")
    coverage = gate_training(usable,review)
    out = safe_output(a.out)
    with locked_directory(out):
        if any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError("training output must be an empty new directory; no overwrite or implicit resume")
        atomic(out / "input_quarantine.json", {r["case_id"]: blocked[r["case_id"]]
                                              for r in selected if r["case_id"] in blocked})
        if not usable or set(r["subtype"] for r in usable) != set(LABELS):
            raise ValueError("input quarantine left fewer than five covered subtypes")
        if not (math.isfinite(a.lr) and a.lr > 0 and math.isfinite(a.dropout) and 0 <= a.dropout < 1):
            raise ValueError("invalid optimization parameters")
        set_seed(a.seed)
        info = dict(kind=KIND, version=VERSION, data=data_identity(a), base=base_signature(a.model_dir),
                    code=code_identity(), deps=dependencies(), prompt_sha256=sha(a.prompt), smoke=a.smoke,
                    training_mode="formal", target_protocol="native_evidence_masked_empty_reasoning_bridge_then_true_answer",
                    training_views_per_exam=1,
                    supervise_reasoning=False, formal_coverage=coverage,
                    intended_train_exams=len(selected), actual_train_exams=len(usable),
                    actual_train_patients=len({r["patient_id"] for r in usable}),
                    subtype_counts=dict(Counter(r["subtype"] for r in usable)),
                    reviewed_sha256=sha(a.reviewed_train) if a.reviewed_train else None,
                    reviewed_reasoning_exams=0,
                    supervision_coverage=evidence_coverage(usable, review), loss_weights=dict(zip(STAGES, WEIGHTS)),
                    hyperparameters={k: getattr(a, k) for k in ("seed", "microbatch", "grad_accum", "max_length",
                                                                "epochs", "lr", "dropout", "rank", "alpha")})
        # Audit with the exact tokenizer before loading 9B weights.
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(str(a.model_dir),local_files_only=True)
        audit = save_supervision(out,processor,usable,review)
        print(json.dumps({"supervision_audit":audit},ensure_ascii=False),flush=True)
        p, base = load_gpu(a.model_dir)
        model, names, targets = lora_model(base, rank=a.rank, alpha=a.alpha, dropout=a.dropout)
        ds = TrainingViews(usable, p, prompt_text(a.prompt), a.max_length, review)
        info.update(processor=processor_metadata(p), trainable_names=names, lora_targets=targets,
                    supervised_token_audit=token_audit(ds), completion_supervision=audit, optimizer="AdamW",
                    hardware=torch.cuda.get_device_name() if model.get_input_embeddings().weight.is_cuda else "cpu")
        atomic(out / "train_config.json", info)
        print(json.dumps({"train_exams": len(usable), "training_views": len(ds),
                          "token_audit": info["supervised_token_audit"]}, ensure_ascii=False), flush=True)
        if p.tokenizer.pad_token_id is None:
            raise ValueError("expected native padding token")
        loader = DataLoader(ds, batch_size=a.microbatch, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(a.seed),
                            collate_fn=partial(collate, pad_id=p.tokenizer.pad_token_id))
        params = [x for x in model.parameters() if x.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr)
        device = model.get_input_embeddings().weight.device
        logs = []
        for epoch in range(1, a.epochs + 1):
            opt.zero_grad(set_to_none=True)
            model.train()
            ce_sums, counts = Counter(), Counter()
            view_logs = {}
            total = 0.0
            for i, cpu in enumerate(loader):
                b = {k: v.to(device) for k, v in cpu.items()}
                loss, stats, by_view = supervised_loss(model, b, with_views=True)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite SFT loss")
                if epoch == 1 and i == 0 and not any(n for n, stats_val in stats.items() if stats_val[1]):
                    raise RuntimeError("no supervised tokens in first batch")
                seen = b["labels"].shape[0]
                chunk = min(len(ds) - (i // a.grad_accum) * a.grad_accum * a.microbatch,
                            a.grad_accum * a.microbatch)
                (loss * seen / chunk).backward()
                if epoch == 1 and i == 0 and (not any(x.grad is not None for x in params) or
                    any(x.grad is not None for x in model.parameters() if not x.requires_grad)):
                    raise RuntimeError("unexpected gradient routing")
                total += float(loss.detach()) * seen
                for stage, (loss_sum, n) in stats.items():
                    ce_sums[stage] += loss_sum
                    counts[stage] += n
                for name,v in by_view.items():
                    rec=view_logs.setdefault(name,dict(exams=0,supervised_eos=0,sums=Counter(),counts=Counter()))
                    rec["exams"]+=v["exams"]
                    rec["supervised_eos"]+=v["supervised_eos"]
                    for group,(ls,n) in v["stages"].items():
                        rec["sums"][group]+=ls
                        rec["counts"][group]+=n
                if (i + 1) % a.grad_accum == 0 or i + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                progress = {"epoch": epoch, "epochs": a.epochs, "microbatch": i + 1,
                            "microbatches": len(loader), "loss": float(loss.detach())}
                atomic(out / "progress.json", progress)
                if (i + 1) % a.log_every == 0 or i + 1 == len(loader):
                    print(json.dumps(progress), flush=True)
            tmp = out / f"checkpoint-{epoch:02d}.partial"
            model.save_pretrained(tmp)
            atomic(tmp / "v3_training_identity.json", {**info, "epoch": epoch,
                   "optimizer_steps_total": epoch*((len(loader)+a.grad_accum-1)//a.grad_accum)})
            tmp.rename(out / f"checkpoint-{epoch:02d}")
            logs.append({"epoch": epoch, "mean_loss": total / len(ds), "supervised_tokens": dict(counts),
                         "stage_loss": {k: ce_sums[k] / n for k, n in counts.items()},
                         "views":{k:dict(exams=v["exams"],supervised_eos=v["supervised_eos"],
                                         supervised_tokens=dict(v["counts"]),
                                         stage_loss={g:v["sums"][g]/n for g,n in v["counts"].items()})
                                   for k,v in view_logs.items()},
                         "optimizer_steps_total":epoch*((len(loader)+a.grad_accum-1)//a.grad_accum)})
            atomic(out / "training_log.json", logs)


def adapter_signature(a, *, allow_smoke=False, allow_legacy=False):
    cfg = a.adapter / "v3_training_identity.json"
    if not cfg.is_file():
        raise ValueError("expected a fresh V3 SFT adapter; previous experiment adapters are unsupported")
    doc = read_json(cfg)
    v=doc.get("version")
    # An old adapter may only be inspected on train/validation via the
    # explicit legacy flag; existing test/selection gates check VERSION.
    legacy=bool(v in LEGACY_VERSIONS and allow_legacy and getattr(a,"split",None) in ("train","validation"))
    acceptable_prompt_shas={sha(a.prompt)}
    if legacy:
        acceptable_prompt_shas.update({sha(PROMPT),sha(LEGACY_NO_THINK_PROMPT)})
    if ((v!=VERSION and not legacy) or doc.get("kind") != KIND or doc.get("base") != base_signature(a.model_dir)
        or doc.get("data") != data_identity(a) or doc.get("prompt_sha256") not in acceptable_prompt_shas
        or (doc.get("smoke") and not allow_smoke)):
        raise ValueError("fresh V3 adapter provenance, prompt or cohort does not match")
    if doc.get("training_mode") == "boundary_only" and getattr(a,"split",None) == "test":
        raise ValueError("boundary-only diagnostic adapter cannot run the test set")
    return {p.name: sha(p) for p in (cfg, a.adapter / "adapter_model.safetensors", a.adapter / "adapter_config.json")}


def evidence_prefill(a):
    if getattr(a,"arm",None) == "visible-cot":
        frozen=getattr(a,"frozen",None)
        if a.split=="test" and not frozen:
            raise ValueError("visible-cot test requires its complete validation freeze lock")
        if ((a.split!="test" and frozen) or getattr(a,"require_smoke_pass",False)
                or getattr(a,"legacy_diagnostic",False)):
            raise ValueError("visible-cot requires a current adapter and separate validation/test workflow")
    if not getattr(a,"prefill_evidence",False):
        return ""
    if a.split not in ("train","validation") or a.arm!="formal" or getattr(a,"frozen",None):
        raise ValueError("--prefill-evidence is a train/validation formal-arm diagnostic only")
    if getattr(a,"require_smoke_pass",False):
        raise ValueError("An evidence-prefill diagnostic cannot satisfy the formal smoke gate")
    return EVIDENCE_PREFILL


def config(a, *, allow_smoke=False, arm="formal", diagnostic=False):
    supplied=evidence_prefill(a)
    if getattr(a,"legacy_diagnostic",False) and a.split=="test":
        raise ValueError("legacy diagnostics cannot access test")
    if not math.isfinite(a.presence_penalty) or a.presence_penalty < 0:
        raise ValueError("presence penalty must be finite and nonnegative")
    identity = read_json(a.adapter / "v3_training_identity.json")
    return dict(version=VERSION, diagnostic_adapter=(identity.get("training_mode")!="formal" or identity.get("version")!=VERSION or identity.get("training_views_per_exam")!=1),
                base=base_signature(a.model_dir),
                adapter=adapter_signature(a, allow_smoke=allow_smoke, allow_legacy=getattr(a,"legacy_diagnostic",False)), data=data_identity(a),
                code=code_identity(), deps=dependencies(), prompt_sha256=sha(a.prompt), arm=arm,
                batch_size=a.batch_size, max_prompt=a.max_prompt, max_new_tokens=a.max_new_tokens, seed=a.seed,
                decoding=dict(do_sample=False) if diagnostic or a.greedy else SAMPLE,
                presence_penalty=a.presence_penalty, loop=loop_config({}),
                input_pairing="native image pair, no gland_code or offline references",
                formal_protocol=VISIBLE_PROTOCOL if arm=="visible-cot" else FORMAL_PROTOCOL,
                **(dict(native_thinking=False,diagnostic_mode="visible_cot") if arm=="visible-cot" else {}),
                inference_prompt_sha256=sha(a.prompt),
                **(dict(provided_prefix=supplied,generated_budget_rule="new_tokens_only_excludes_provided_prefix")
                   if supplied else {}))


def initialize_run(out, run):
    path = out / "run.json"
    if path.exists():
        if read_json(path) != run:
            raise ValueError("new output directory required for any run configuration change")
    elif any(p.name != ".lock" for p in out.iterdir()):
        raise ValueError("refusing to adopt a non-empty untracked run directory")
    else:
        atomic(path, run)


def invalid_input(reason, arm, details=None):
    return dict(parsed=parse_output("", prefilled=False, finish_reason=reason, arm=arm),
                raw_generation="", generated_token_ids=[], generated_tokens=0, prefilled=False,
                finish_reason=reason, reason_codes=list(details or []))


def generation_loop(out, entries, run, model_dir, adapter, prompt, *, blocked, diagnostic=False):
    """Whole-batch immutable saves; deterministic restart at the same batch boundary."""
    from transformers import set_seed
    from runtime_v3 import generate_batch, prepare_prompt
    cfg = run["config"]
    supplied=cfg.get("provided_prefix","")
    raw = []
    p = model = None
    step = cfg["batch_size"]
    for start in range(0, len(entries), step):
        batch = entries[start:start + step]
        path = out / "batches" / f"{start // step + 1:04d}.json"
        keys = [(row["case_id"], condition) for row, condition in batch]
        if path.exists():
            saved = read_json(path)
            if keys != [(r["case_id"], r["condition"]) for r in saved]:
                raise ValueError("resume batch identity mismatch")
        else:
            packed, valid, saved = [], [], []
            for i, (row, condition) in enumerate(batch):
                base = dict(case_id=row["case_id"], condition=condition,
                            split=run["split"], ordinal=start + i + 1, batch_index=start // step + 1)
                saved.append(base)
                risks = blocked.get(row["case_id"])
                if risks:
                    base.update(invalid_input("input_quarantine", cfg["arm"], risks))
                    continue
                if p is None:
                    p, model = load_gpu(model_dir, adapter=adapter)
                    model.eval()
                try:
                    item = prepare_prompt(p, row, prompt, cfg["max_prompt"], arm=cfg["arm"],provided_prefix=supplied)
                except (OSError, ValueError) as exc:
                    if str(exc).startswith("native image+text prompt"):
                        base.update(invalid_input("prompt_limit", cfg["arm"]))
                        continue
                    # Template mismatch or corrupted image must be fixed rather than
                    # silently counting a whole run of failed infrastructure as cases.
                    raise RuntimeError(f"input preparation failed at ordinal {start + i + 1}") from None
                packed.append(item)
                valid.append(i)
            if packed:
                # The same entire batch (or no batch) is rerun after interruption.
                set_seed((cfg["seed"] + start // step) % 2**32)
                def live_decode(update):
                    event=dict(split=run["split"],batch=start // step + 1, completed=len(raw),
                               total=len(entries), generating_cases=len(packed), **update)
                    atomic(out/"decode_progress.json", event)
                    print(json.dumps(event,ensure_ascii=False),flush=True)
                generated = generate_batch(model, p, packed, arm=cfg["arm"], cap=cfg["max_new_tokens"],
                                           penalty=cfg["presence_penalty"], loop_cfg=cfg["loop"],
                                           greedy=not cfg["decoding"]["do_sample"], evidence_stop=diagnostic,
                                           progress=live_decode,provided_prefix=supplied)
                for i, g in zip(valid, generated, strict=True):
                    saved[i].update(g)
            atomic(path, saved)
        raw.extend(saved)
        progress = {"split": run["split"], "completed": len(raw), "total": len(entries),
                    "batch": start // step + 1, "finish_counts_in_batch": dict(Counter(r["finish_reason"] for r in saved)),
                    "generated_tokens_in_batch": sum(r["generated_tokens"] for r in saved)}
        atomic(out / "progress.json", progress)
        print(json.dumps(progress, ensure_ascii=False), flush=True)
    return raw


def lock_outputs(out, records):
    generation = [{k: v for k, v in r.items() if k != "parsed"} for r in records]
    parsed = [{**r["parsed"], "case_id": r["case_id"], "split": r["split"], "condition": r["condition"]} for r in records]
    lock_path = out / "generation_lock.json"
    expect = {"records": len(records), "generation_digest": digest(generation), "parsed_digest": digest(parsed)}
    if lock_path.exists():
        if (read_json(lock_path) != expect or digest(readl(out / "generations.jsonl")) != expect["generation_digest"]
            or digest(readl(out / "parsed.jsonl")) != expect["parsed_digest"]):
            raise ValueError("locked generation files differ")
    else:
        atomic(out / "generations.jsonl", generation, ndjson=True)
        atomic(out / "parsed.jsonl", parsed, ndjson=True)
        atomic(lock_path, expect)
    return generation, parsed


def compatible_visible_source(source, target):
    if source==target:
        return True
    if source.get("commit")!=VISIBLE_VALIDATION_COMMIT or digest(source)!=VISIBLE_VALIDATION_CODE_DIGEST:
        return False
    def stable(code):
        return {k:v for k,v in code["files"].items() if k not in VISIBLE_MIGRATION_FILES}
    return stable(source)==stable(target)


def visible_config_ok(cfg):
    return (cfg.get("version")==VERSION and cfg.get("arm")=="visible-cot"
            and cfg.get("formal_protocol")==VISIBLE_PROTOCOL and cfg.get("native_thinking") is False
            and cfg.get("diagnostic_mode")=="visible_cot" and cfg.get("diagnostic_adapter") is False
            and "provided_prefix" not in cfg and "generated_budget_rule" not in cfg
            and cfg.get("prompt_sha256")==cfg.get("inference_prompt_sha256")==sha(PROMPT))


def freeze_visible(a):
    if not a.manifest or not a.splits:
        raise ValueError("visible-cot freeze requires --manifest and --splits")
    val=a.validation_run
    run=read_json(val/"run.json")
    cfg=run["config"]
    if (run.get("split")!="validation" or run.get("diagnostic") is not True
            or run.get("test_freeze_sha256") is not None or not visible_config_ok(cfg)
            or not compatible_visible_source(cfg.get("code",{}),code_identity())
            or cfg.get("data")!=data_identity(a)):
        raise ValueError("not a compatible visible-cot validation run")
    n=COUNTS["validation"][0]
    expected=[r["case_id"] for r in load_cohorts(a.manifest,a.splits)["validation"]]
    gen,parsed=(readl(val/f) for f in ("generations.jsonl","parsed.jsonl"))
    locked=read_json(val/"generation_lock.json")
    m=read_json(val/"metrics.json")
    if (len(expected)!=n or len(set(expected))!=n or run.get("case_ids")!=expected
            or m.get("exams")!=n or m.get("split")!="validation" or m.get("arm")!="visible-cot"
            or m.get("native_thinking") is not False or m.get("diagnostic")!="visible_cot"
            or locked!={"records":n,"generation_digest":digest(gen),"parsed_digest":digest(parsed)}
            or any([row.get("case_id") for row in arr]!=expected or any(
                row.get("split")!="validation" or row.get("condition")!="visible-cot" for row in arr)
                for arr in (gen,parsed))
            or any(row.get("prefilled") is not False or "provided_prefix" in row
                   or "provided_prefix_token_ids" in row or "provided_prefix_tokens" in row for row in gen)):
        raise ValueError("visible-cot freeze requires all 79 unchanged locked validation records")
    out=safe_output(a.out)
    if out.exists():
        raise ValueError("freeze lock already exists; will not overwrite")
    atomic(out,{"version":VERSION,"kind":VISIBLE_FREEZE,"config":cfg,"validation_generation":locked,
                "validation_metrics_sha256":sha(val/"metrics.json"),"validation_run_sha256":sha(val/"run.json"),
                "metrics_version":1,"planned_test_exams":COUNTS["test"][0]})


def require_visible_lock(frozen, cfg):
    doc=read_json(frozen)
    source=doc.get("config",{})
    except_code=lambda d:{k:v for k,v in d.items() if k!="code"}
    if (doc.get("version")!=VERSION or doc.get("kind")!=VISIBLE_FREEZE
            or doc.get("planned_test_exams")!=COUNTS["test"][0]
            or doc.get("validation_generation",{}).get("records")!=COUNTS["validation"][0]
            or not visible_config_ok(source) or not visible_config_ok(cfg)
            or not compatible_visible_source(source.get("code",{}),cfg["code"])
            or except_code(source)!=except_code(cfg)):
        raise ValueError("visible-cot test requires exactly the locked validation configuration")


def freeze(a):
    if getattr(a,"arm","formal")=="visible-cot":
        return freeze_visible(a)
    validation = a.validation_run
    r = read_json(validation / "run.json")
    lock = read_json(validation / "generation_lock.json")
    m = read_json(validation / "metrics.json")
    if r["split"] != "validation" or r.get("diagnostic") or r["config"].get("provided_prefix") or r["config"]["version"] != VERSION or r["config"].get("formal_protocol")!=FORMAL_PROTOCOL or (
        len(r["case_ids"]) != COUNTS["validation"][0] or
        lock["records"] != COUNTS["validation"][0] or m["exams"] != COUNTS["validation"][0]
    ) or lock["generation_digest"] != digest(readl(validation / "generations.jsonl")) or (
        lock["parsed_digest"] != digest(readl(validation / "parsed.jsonl"))
    ):
        raise ValueError("only complete, unchanged official V3 validation runs can be frozen")
    parsed = readl(validation / "parsed.jsonl")
    if not any(z.get("answer_ok") for z in parsed) or not any(z.get("protocol_ok") for z in parsed):
        raise ValueError("zero legal answers or complete protocols: refusing to freeze")
    if r["config"].get("arm")!="formal" or r["config"].get("diagnostic_adapter") is not False:
        raise ValueError("diagnostic adapter cannot be frozen")
    out = safe_output(a.out)
    if out.exists():
        raise ValueError("freeze lock already exists; will not overwrite")
    atomic(out, {"version": VERSION, "config": r["config"], "validation_generation": lock,
                 "validation_metrics_sha256": sha(validation / "metrics.json"),
                 "metrics_version": 1, "planned_test_exams": COUNTS["test"][0]})


def infer(a, cohort, blocked):
    prefix=evidence_prefill(a)
    if a.require_smoke_pass and (a.split!="train" or a.arm!="formal"):
        raise ValueError("--require-smoke-pass is only for formal train smoke")
    if a.split == "train":
        cohort = balanced_smoke(cohort)
    cfg = config(a, allow_smoke=a.split == "train", arm=a.arm)
    if a.split == "test":
        if cfg["diagnostic_adapter"]:
            raise ValueError("diagnostic adapter cannot enter test")
        if a.arm=="visible-cot":
            require_visible_lock(a.frozen,cfg)
        elif not a.frozen or read_json(a.frozen).get("config") != cfg:
            raise ValueError("test requires a validation-derived freeze lock with exactly this model and configuration")
    elif a.frozen:
        raise ValueError("a test freeze lock is only used with --split test")
    out = safe_output(a.out)
    run = dict(split=a.split, config=cfg, case_ids=[r["case_id"] for r in cohort], diagnostic=bool(prefix) or a.arm=="visible-cot",
               test_freeze_sha256=sha(a.frozen) if a.frozen else None)
    with locked_directory(out):
        initialize_run(out, run)
        entries = [(input_row(r), a.arm) for r in cohort]
        records = generation_loop(out, entries, run, a.model_dir, a.adapter, prompt_text(a.prompt), blocked=blocked)
        # Pathology labels and clinical/report reference values are joined only
        # after the entire generation and parsed records have been locked.
        g, p = lock_outputs(out, records)
        metrics, audits = score(cohort, g, p, arm=a.arm)
        metrics.update(smoke=a.split == "train", split=a.split, arm=a.arm)
        if a.arm=="visible-cot":
            metrics.update(diagnostic="visible_cot", native_thinking=False, model_generated_token_cap=cfg["max_new_tokens"])
        if prefix:
            metrics.update(diagnostic="evidence_open_prefill",provided_prefix=prefix,
                           provided_prefix_token_counts=dict(Counter(r.get("provided_prefix_tokens",0) for r in g)),
                           model_generated_token_cap=cfg["max_new_tokens"],
                           evidence_opener_model_generated=False)
        atomic(out / "audit.jsonl", audits, ndjson=True)
        atomic(out / "metrics.json", metrics)
        failed = [r for r in p if not r["protocol_ok"]]
        truth = {r["case_id"]: r["subtype"] for r in cohort}
        atomic(out / "protocol_failures.jsonl", [{k: r[k] for k in ("case_id", "split", "status", "stop_stage",
                "normal_end", "visual_ok", "clinical_ok", "answer_ok", "answer", "evidence_structural_ok")} |
                {"label": truth[r["case_id"]]} for r in failed], ndjson=True)
        lookup={r["case_id"]:r for r in g}
        failure_rows=[]
        for z in failed:
            r=lookup[z["case_id"]]
            t=r["raw_generation"]
            thought,closing,visible=t.partition("</think>")
            if a.arm=="visible-cot":
                visible=t
            loop=r.get("loop") or {}
            failure_rows.append(dict(case_id=z["case_id"],status=z["status"],stop_stage=z["stop_stage"],
                tokens=r.get("total_generated_tokens",r["generated_tokens"]),detected_repeat_start=(loop["halt_at_token"]-loop["coverage"] if loop else ""),
                repeat_period=loop.get("period",""),repeat_cycles=loop.get("cycles",""),
                missing_think_close="" if a.arm=="visible-cot" else int(not closing),answer_inside_think="" if a.arm=="visible-cot" else int(bool(re.search(r"<answer>\s*(?:ACC|BCA|MEC|PA|WT)\s*</answer>",thought))),
                answer_open_count=t.count("<answer>"),answer_close_count=t.count("</answer>"),
                extra_after_answer=int(bool(visible.partition("</answer>")[2].replace("<|im_end|>","").strip())) if "</answer>" in visible else 0,
                eos=int(r["finish_reason"]=="eos")))
        columns=("case_id","status","stop_stage","tokens","detected_repeat_start","repeat_period","repeat_cycles",
                 "missing_think_close","answer_inside_think","answer_open_count","answer_close_count","extra_after_answer","eos")
        with (out/"generation_failures.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=columns); w.writeheader(); w.writerows(failure_rows)
        print(json.dumps({"split": a.split, "exams": metrics["exams"], "generation": metrics["generation"],
                          "accuracy": metrics["classification"]["accuracy"]}, ensure_ascii=False), flush=True)
        if a.split=="train" and a.arm=="formal" and not prefix:
            counts=metrics["generation"]
            n=metrics["exams"]
            gate=dict(exams=n,legal_answers=counts.get("answer_ok",0),protocols=counts.get("protocol_ok",0),
                      loops=counts.get("loop",0),evidence_complete=counts.get("evidence_structural_ok",0))
            gate["pass"]=all(gate[k]>=math.ceil(.8*n) for k in ("legal_answers","protocols","evidence_complete")) and gate["loops"]<=math.floor(.2*n)
            atomic(out/"smoke_gate.json",gate)
            print(json.dumps({"smoke_gate":gate},ensure_ascii=False),flush=True)
            if a.require_smoke_pass and not gate["pass"]:
                raise ValueError("smoke failed: requires >=80% legal answers, protocols, evidence and <=20% loops")


def draft_review(a, rows, blocked):
    """Train-only blind base-model drafts, never marked as reviewed."""
    # Choose balanced train exams, prefer distinct patients. Label is used
    # for stratification only and never included in the model message.
    by = {k:[] for k in LABELS}
    for r in rows:
        if r["case_id"] not in blocked:
            by[r["subtype"]].append(r)
    if any(len(v)<a.per_class for v in by.values()):
        raise ValueError("not enough screened train exams in at least one subtype")
    selected, patients = [], set()
    for _ in range(a.per_class):
        for k in LABELS:
            pick=min(by[k],key=lambda r:(r["patient_id"] in patients,r["case_id"]))
            by[k].remove(pick)
            patients.add(pick["patient_id"])
            selected.append(pick)
    if not math.isfinite(a.presence_penalty) or a.presence_penalty < 0:
        raise ValueError("invalid presence penalty")
    cfg=dict(version=VERSION,base=base_signature(a.model_dir),adapter=None,data=data_identity(a),
             code=code_identity(),deps=dependencies(),prompt_sha256=sha(a.prompt),arm="formal",
             batch_size=a.batch_size,max_prompt=a.max_prompt,max_new_tokens=a.max_new_tokens,seed=a.seed,
             decoding=dict(do_sample=False) if a.greedy else SAMPLE,presence_penalty=a.presence_penalty,
             loop=loop_config({}),diagnostic_adapter=True)
    run=dict(split="train",config=cfg,case_ids=[r["case_id"] for r in selected],diagnostic=True,purpose="unreviewed_drafts")
    out=safe_output(a.out)
    with locked_directory(out):
        initialize_run(out,run)
        records=generation_loop(out,[(input_row(r),"formal") for r in selected],run,a.model_dir,None,
                                prompt_text(a.prompt),blocked={})
        lock_outputs(out,records)
        # Keep even failures for audit; never label a model draft as human reviewed.
        draft=[dict(case_id=r["case_id"],reviewed=False,visual={k:v for k,v in r["parsed"]["evidence"].items() if k!="clinical"},
                    differential_reasoning=r["parsed"]["differential_reasoning"],status=r["parsed"]["status"])
               for r in records]
        atomic(out/"unreviewed_drafts.jsonl",draft,ndjson=True)
        atomic(out/"draft_summary.json",dict(exams=len(records),complete=sum(r["parsed"]["protocol_ok"] for r in records),
                                            statuses=dict(Counter(r["parsed"]["status"] for r in records)),
                                            reviewed=0,warning="Model drafts. Only independently reviewed visual evidence is optional SFT input; draft reasoning is never used."))
        print(json.dumps(read_json(out/"draft_summary.json"),ensure_ascii=False),flush=True)


def source_diagnostic(a, rows, blocked):
    cfg = config(a, diagnostic=True)
    entries, originals, excluded = [], {}, {}
    for row in rows:
        cid = row["case_id"]
        if cid in blocked:
            excluded[cid] = "input_quarantine"
            continue
        edits, why = diagnostic_edits(row)
        if not edits:
            excluded[cid] = why
            continue
        originals[cid] = clinical_reference(row).get("palpation_margin")
        entries.extend(({**input_row(row), "outpatient_text": text}, k) for k, text in sorted(edits.items()))
    if not entries:
        raise ValueError("no eligible training cases for source intervention")
    run = dict(split=a.split, config=cfg, diagnostic=True, eligible_exam_count=len(originals),
               entries=[(r["case_id"], tag, digest(r["outpatient_text"])) for r, tag in entries])
    # Canonicalize lists before comparing against JSON on a restart.
    run = json.loads(json.dumps(run))
    out = safe_output(a.out)
    with locked_directory(out):
        initialize_run(out, run)
        recs = generation_loop(out, entries, run, a.model_dir, a.adapter, prompt_text(a.prompt),
                               blocked={}, diagnostic=True)
        lock_outputs(out, recs)
        result, details = diagnostic_summary(recs, originals)
        result["eligible_patients"] = len({r["patient_id"] for r in rows if r["case_id"] in originals})
        result["exclusion_counts"] = dict(Counter(excluded.values()))
        atomic(out / "diagnostic_metrics.json", result)
        atomic(out / "diagnostic_cases.jsonl", details, ndjson=True)
        atomic(out / "exclusions.json", excluded)


def positive(x):
    if int(x) < 1:
        raise argparse.ArgumentTypeError("positive integer required")
    return int(x)


def main(argv=None):
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    p = cli.add_subparsers(dest="cmd", required=True)
    def common(sub):
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--splits", type=Path, required=True)
        sub.add_argument("--excluded-cases", type=Path)
        sub.add_argument("--out", type=Path, required=True)
    def model(sub):
        common(sub)
        sub.add_argument("--model-dir", type=Path, required=True)
        sub.add_argument("--prompt", type=Path, default=PROMPT)
        sub.add_argument("--seed", type=int, default=42)
    def generation(sub):
        model(sub)
        sub.add_argument("--adapter", type=Path, required=True)
        sub.add_argument("--batch-size", type=positive, default=1)
        sub.add_argument("--max-new-tokens", type=positive, default=4096)
        sub.add_argument("--max-prompt", type=positive, default=4096)
        sub.add_argument("--presence-penalty", type=float, default=DEFAULT_PRESENCE)
        sub.add_argument("--greedy", action="store_true")
        sub.add_argument("--legacy-diagnostic",action="store_true",help="read old V3 adapter on train/validation only")
    check = p.add_parser("preflight", help="cohort/schema/weak-reference audit, no weights")
    common(check)
    t = p.add_parser("train", help="fresh language-only BF16 LoRA")
    model(t)
    t.add_argument("--reviewed-train", type=Path)
    au=p.add_parser("audit-supervision",help="train-only tokenizer audit, no weights or GPU")
    model(au)
    au.add_argument("--reviewed-train", type=Path)
    t.add_argument("--smoke", action="store_true")
    t.add_argument("--microbatch", type=positive, default=1)
    t.add_argument("--grad-accum", type=positive, default=8)
    t.add_argument("--max-length", type=positive, default=4096)
    t.add_argument("--epochs", type=positive, default=3)
    t.add_argument("--rank", type=positive, default=32)
    t.add_argument("--alpha", type=positive, default=64)
    t.add_argument("--dropout", type=float, default=0.05)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--log-every", type=positive, default=10)
    dr=p.add_parser("review-drafts",help="base Qwen train-only draft generation; never a reviewed target")
    model(dr)
    dr.add_argument("--per-class",type=positive,default=2)
    dr.add_argument("--batch-size",type=positive,default=4)
    dr.add_argument("--max-new-tokens",type=positive,default=4096)
    dr.add_argument("--max-prompt",type=positive,default=4096)
    dr.add_argument("--presence-penalty",type=float,default=DEFAULT_PRESENCE)
    dr.add_argument("--greedy",action="store_true")
    i = p.add_parser("infer", help="10-exam train smoke, validation, or locked test")
    generation(i)
    i.add_argument("--split", required=True, choices=("train", "validation", "test"))
    i.add_argument("--arm", choices=("formal", "direct", "visible-cot"), default="formal")
    i.add_argument("--frozen", type=Path)
    i.add_argument("--require-smoke-pass",action="store_true")
    i.add_argument("--prefill-evidence",action="store_true",help="train/validation diagnostic: provide only the evidence opener")
    d = p.add_parser("source-diagnostic", help="paired S0-S3, greedy with evidence stop")
    generation(d)
    d.add_argument("--split", choices=("train", "validation"), default="train")
    f = p.add_parser("freeze", help="record completed validation configuration for a later test run")
    f.add_argument("--validation-run", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--arm", choices=("formal","visible-cot"), default="formal")
    f.add_argument("--manifest",type=Path,help="required for visible-cot")
    f.add_argument("--splits",type=Path,help="required for visible-cot")
    f.add_argument("--excluded-cases",type=Path,help="same exclusions manifest, if used at validation")
    a = cli.parse_args(argv)
    if hasattr(a,"prompt") and sha(a.prompt)!=sha(PROMPT):
        cli.error("provide the approved native prompt unchanged; training and inference share it")
    if a.cmd == "freeze":
        return freeze(a)
    if hasattr(a, "seed") and not (0 <= a.seed < 2**32):
        cli.error("--seed must be a nonnegative 32-bit integer")
    if a.cmd=="infer":
        evidence_prefill(a)  # fail forbidden test/selection mode before touching input files
    data = load_cohorts(a.manifest, a.splits)
    selected = data[a.split] if a.cmd in ("infer", "source-diagnostic") else data["train"]
    blocked = exclusions(a, [r for rows in data.values() for r in rows])
    if a.cmd == "preflight":
        from model_data import image_pair
        phases = {k: {"exams": len(rows), "patients": len({r["patient_id"] for r in rows})}
                  for k, rows in data.items()}
        sizes = Counter()
        for ordinal, row in enumerate(selected, 1):
            if row["case_id"] in blocked:
                continue
            try:
                a0, a1 = image_pair(input_row(row))
            except (ValueError, OSError, RuntimeError):
                raise ValueError(f"train image preflight failed at exam ordinal {ordinal}") from None
            sizes[(a0.size, a1.size)] += 1
        atomic(safe_output(a.out), dict(cohorts=phases, data=data_identity(a),
              train_quarantine={r["case_id"]: blocked[r["case_id"]] for r in selected if r["case_id"] in blocked},
              weak_evidence_coverage=evidence_coverage([r for r in selected if r["case_id"] not in blocked], {}),
              train_image_sizes={str(k): v for k, v in sizes.items()},
              note="Image pairing verified; burned-in identifying/label text requires an independent local review." ))
    elif a.cmd == "audit-supervision":
        from transformers import AutoProcessor
        out=safe_output(a.out)
        out.mkdir(parents=True,exist_ok=False)
        review=read_review(a.reviewed_train,{r["case_id"] for r in selected})
        proc=AutoProcessor.from_pretrained(str(a.model_dir),local_files_only=True)
        audit=save_supervision(out,proc,[r for r in selected if r["case_id"] not in blocked],review)
        print(json.dumps(audit,ensure_ascii=False),flush=True)
    elif a.cmd == "train":
        train(a, selected, blocked)
    elif a.cmd == "infer":
        infer(a, selected, blocked)
    elif a.cmd == "source-diagnostic":
        source_diagnostic(a, selected, blocked)
    elif a.cmd == "review-drafts":
        draft_review(a, selected, blocked)


if __name__ == "__main__":
    main()
