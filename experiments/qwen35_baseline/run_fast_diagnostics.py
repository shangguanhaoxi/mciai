#!/usr/bin/env python
"""Read-only diagnostic suite for a completed Qwen3.5 baseline adapter."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import random
import re
from collections import Counter
from pathlib import Path
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoProcessor
from data_pipeline import apply_chat_template
from model_utils import load_qwen_model
from train import load_manifest_records, load_fold_records
from evaluate import to_device
from diagnostic_core import (
    CODES, FIELDS, CDFI, VERSION, VARIANTS, MISSING, dump, digest, mean, key,
    messages_for, cached_stage, row_from_raw, load_existing, donor_map, records_metrics,
    prior_rows, association, label_metrics, rouge_l_char,
)

@torch.inference_mode()
def generate(model, processor, messages, max_tokens):
    inputs = to_device(apply_chat_template(processor, messages, True), model.device)
    pad = processor.tokenizer.pad_token_id
    if pad is None:
        pad = processor.tokenizer.eos_token_id
    output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                            use_cache=True, pad_token_id=pad)
    return processor.batch_decode(output[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0].strip()


@torch.inference_mode()
def candidate_scores(model, processor, record):
    messages = messages_for(record, "classify", "full")
    prompt = apply_chat_template(processor, messages, True)["input_ids"]
    n = prompt.shape[-1]
    scores = {}
    for label in CODES:
        inputs = apply_chat_template(processor, messages + [{"role": "assistant", "content": label}], False)
        ids = inputs["input_ids"]
        if ids.shape[-1] <= n or not torch.equal(ids[:, :n], prompt):
            raise RuntimeError("Candidate prompt prefix mismatch; refuse misaligned scoring")
        inputs = to_device(inputs, model.device)
        outputs = model(**inputs, use_cache=False)
        targets = inputs["input_ids"][:, n:]
        logits = outputs.logits[:, n-1:-1, :].float()
        logp = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        # Keep both label-only and full assistant-suffix scores. Decode to locate
        # the label end instead of assuming all labels have identical token counts.
        label_tokens = next((k for k in range(1,targets.shape[-1]+1)
                            if processor.tokenizer.decode(targets[0,:k].tolist(),skip_special_tokens=True).strip()==label),None)
        if label_tokens is None:
            raise RuntimeError(f"Cannot identify candidate label token boundary: {label}")
        scores[label] = {"sum_logp": float(logp[:,:label_tokens].sum().cpu()),
                         "mean_logp": float(logp[:,:label_tokens].mean().cpu()),
                         "full_suffix_sum_logp": float(logp.sum().cpu()),
                         "full_suffix_mean_logp": float(logp.mean().cpu()),
                         "label_tokens": label_tokens, "suffix_tokens": int(targets.numel())}
        del outputs, logits, logp
    return dict(case_id=str(record["case_id"]), true_label=record["subtype"], scores=scores,
                predicted_sum=max(CODES, key=lambda c: scores[c]["sum_logp"]),
                predicted_mean=max(CODES, key=lambda c: scores[c]["mean_logp"]),
                predicted_full_suffix=max(CODES,key=lambda c:scores[c]["full_suffix_sum_logp"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline"))
    p.add_argument("--model-dir", type=Path, default=Path("/content/drive/MyDrive/data/Qwen3.5-9B"))
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--splits-file", type=Path, default=None)
    p.add_argument("--image-root", type=Path, default=None)
    p.add_argument("--adapter-dir", type=Path, default=None)
    p.add_argument("--run-id", default="qwen35_4bit_qlora_v2_seed42_fold0")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--mode", choices=["4bit_qlora","bf16_lora"], default="4bit_qlora")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--splits", nargs="+", choices=["validation","test"], default=["validation","test"])
    p.add_argument("--limit", type=int, default=0, help="Smoke only; isolated output.")
    p.add_argument("--tag", default="diagnostics_fast_v1")
    p.add_argument("--skip-probes", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4, help="CPU image preparation workers; one GPU model")
    p.add_argument("--parity-cases", type=int, default=8)
    p.add_argument("--strict-serial", action="store_true", help="Use original batch-1 inference on every case")
    args = p.parse_args()
    if min(args.batch_size,args.workers,args.parity_cases)<1:
        p.error("batch-size/workers/parity-cases must be positive")
    if args.limit < 0 or not re.fullmatch(r"[A-Za-z0-9_-]+",args.tag):
        p.error("Invalid limit/tag")
    from diagnostic_probes import extract_features, run_probes
    from drive_sync import require_drive_mount
    require_drive_mount(args.root)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 GPU required")
    run = args.root / args.run_id
    adapter = args.adapter_dir or (run / "final_adapter")
    if not (adapter/"_SYNC_COMPLETE.json").is_file():
        raise RuntimeError("Final adapter lacks completed Drive sync marker")
    if args.model_dir == Path("/content/models/Qwen3.5-9B") and args.root == Path("/content/drive/MyDrive/data/experiments/qwen35_baseline"):
        from run_experiment import ensure_model_local
        ensure_model_local()
    if not (args.model_dir/"config.json").is_file():
        raise FileNotFoundError(f"Model snapshot missing: {args.model_dir}")
    manifest = args.manifest or (args.root / "data_manifest/manifest.csv")
    splits = args.splits_file or (args.root / "data_manifest/splits.json")
    if not manifest.is_file() or not splits.is_file():
        raise FileNotFoundError(f"Manifest/splits missing: {manifest}, {splits}")
    if args.image_root is not None and not args.image_root.is_dir():
        raise FileNotFoundError(f"Local image root missing: {args.image_root}")
    config = json.loads((run / "metadata/run_config.json").read_text())
    if config["finetune_mode"] != args.mode or int(config["fold"]) != args.fold:
        raise RuntimeError("Run mode/fold mismatch")
    records = load_manifest_records(manifest)
    if args.image_root is not None:
        for record in records:
            relative = record.get("image_relative_path")
            if not relative:
                raise RuntimeError(f"Manifest lacks image_relative_path for case {record.get('case_id')}")
            local_image = (args.image_root / relative).resolve()
            if not local_image.is_file():
                raise FileNotFoundError(f"Local image missing: {local_image}")
            record["image_path"] = str(local_image)
    tr, va, te = load_fold_records(records, splits, args.fold)
    partitions = dict(train=tr, validation=va, test=te)
    if args.limit:
        if args.limit < len(CODES):
            p.error("Smoke limit must be at least 5 to cover available labels")
        def smoke_subset(records):
            rng = random.Random(args.seed)
            shuffled = list(records)
            rng.shuffle(shuffled)
            selected = [next((r for r in shuffled if r["subtype"]==c),None) for c in CODES]
            selected = [r for r in selected if r is not None]
            used = {str(r["case_id"]) for r in selected}
            selected.extend(r for r in shuffled if str(r["case_id"]) not in used)
            return selected[:args.limit]
        partitions = {k:smoke_subset(v) for k,v in partitions.items()}
    output = run / (args.tag + (f"_smoke_{args.limit}" if args.limit else ""))
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = dict(version=VERSION, adapter_sha256=digest(adapter/"adapter_model.safetensors"),
                       adapter_config_sha256=digest(adapter/"adapter_config.json"),
                       manifest_sha256=digest(manifest), splits_sha256=digest(splits),
                       script_sha256=digest(Path(__file__)), probe_sha256=digest(Path(__file__).with_name("diagnostic_probes.py")),
                       core_sha256=digest(Path(__file__).with_name("diagnostic_core.py")),
                       base_config_sha256=digest(args.model_dir/"config.json"),
                       model_dir=str(args.model_dir.resolve()),
                       library_versions={n:importlib.metadata.version(n) for n in ("torch","transformers","peft","bitsandbytes","scikit-learn","numpy","pandas","scipy")},
                       fold=args.fold, mode=args.mode, seed=args.seed, limit=args.limit, run_id=args.run_id,
                       diagnostic_splits=sorted(set(args.splits)), skip_probes=args.skip_probes,
                       batch_size=args.batch_size, workers=args.workers, parity_cases=args.parity_cases,
                       strict_serial=args.strict_serial, fast_probe_sha256=digest(Path(__file__).with_name("diagnostic_probes_fast.py")), batch_sha256=digest(Path(__file__).with_name("diagnostic_batch.py")),
                       image_root=str(args.image_root.resolve()) if args.image_root else None,
                       adapter_dir=str(adapter.resolve()))
    meta = output/"config.json"
    if meta.exists() and json.loads(meta.read_text()) != fingerprint:
        raise RuntimeError("Existing diagnostic cache has a different configuration; use a new --tag")
    dump(meta, fingerprint)
    dump(output/"status.json", {"status":"running"})
    # No training, no optimizer, no writes to baseline directories.
    processor = AutoProcessor.from_pretrained(str(adapter), local_files_only=True)
    model = PeftModel.from_pretrained(load_qwen_model(args.model_dir, args.mode, training=False),
                                     str(adapter), is_trainable=False)
    model.eval()
    from diagnostic_batch import Engine
    engine = Engine(model,processor,generate,1 if args.strict_serial else args.batch_size,args.workers)
    # Verify the most fragile GPU interfaces before spending hours generating reports.
    # Use validation rather than a test case for this interface check.
    preflight_record = partitions["validation"][0]
    if not (output/"preflight.json").exists():
        generate(model,processor,messages_for(preflight_record,"classify","no_image"),4)
        generate(model,processor,messages_for(preflight_record,"classify","full"),4)
        candidate_scores(model,processor,preflight_record)
        if not args.skip_probes:
            extract_features(model,processor,{"train":[preflight_record]},output/"preflight_features")
        dump(output/"preflight.json",{"status":"passed","case_id":str(preflight_record["case_id"]),
                                      "vision_probe_interface_checked":not args.skip_probes})
        print("[preflight] GPU interfaces passed",flush=True)
    if not args.strict_serial and args.batch_size>1:
        # Keep parity sample fixed on validation; cover available subtypes before filling.
        # Shuffle donors drawn from full validation partition, not from the sample.
        parity_path=output/"batch_parity.json"
        if parity_path.exists():
            parity=json.loads(parity_path.read_text())
            if len(parity)==2*len(VARIANTS):
                for variant in VARIANTS:
                    for task,n in (("classify",16),("joint",512)):
                        engine.enabled[(variant,n)]=parity[f"{variant}/{task}"]["enabled"]
            else:
                parity_path.unlink()
        if not parity_path.exists():
            vals=partitions["validation"]
            selected=[next((r for r in vals if r["subtype"]==c),None) for c in CODES]
            selected=[r for r in selected if r is not None]
            used={str(r["case_id"]) for r in selected}
            selected.extend(r for r in vals if str(r["case_id"]) not in used)
            engine.validate(selected[:min(args.parity_cases,args.batch_size)],VARIANTS,donor_map(vals,args.seed),parity_path)
    summary = {}
    for split, records in partitions.items():
        if split != "train" and split not in args.splits:
            continue
        directory = output/split
        directory.mkdir(exist_ok=True)
        variants = ["full"] if split == "train" else VARIANTS
        donors = donor_map(records, args.seed) if split != "train" else {}
        summary[split] = {}
        for variant in variants:
            path = directory/f"{variant}.json"
            if variant == "full" and not args.limit and split in ("train","test") and not path.exists():
                historical = run/("evaluation_train" if split=="train" else "evaluation")
                if (historical/"_SYNC_COMPLETE.json").is_file():
                    existing = load_existing(historical, records)
                    dump(path, existing)
            def infer(r):
                donor = donors[str(r["case_id"])] if variant=="shuffle_image" else None
                cls = generate(model, processor, messages_for(r,"classify",variant,donor),16)
                joint = generate(model, processor, messages_for(r,"joint",variant,donor),512)
                return row_from_raw(r,cls,joint,str(donor["case_id"]) if donor else None)
            rows = engine.stage(path,records,variant,donors) if not args.strict_serial else cached_stage(path,records,infer)
            summary[split][variant] = records_metrics(rows)
            dump(directory/f"{variant}_metrics.json",summary[split][variant])
            if variant=="full":
                dump(directory/"association.json",association(rows,directory/"case_analysis.csv"))
                baseline = rows
            else:
                # Compare corresponding cases against full inputs, not only aggregate scores.
                summary[split][variant]["prediction_change_rate"] = mean([int(a["predicted_label"]!=b["predicted_label"]) for a,b in zip(baseline,rows)])
                summary[split][variant]["report_similarity_to_full"] = mean([rouge_l_char(a["predicted_report"],b["predicted_report"]) for a,b in zip(baseline,rows)])
                summary[split][variant]["joint_label_change_rate"] = mean([int(a["joint_label"]!=b["joint_label"]) for a,b in zip(baseline,rows)])
                summary[split][variant]["field_prediction_change_rate"] = {
                    f:mean([int(key(a["predicted_evidence"].get(f,MISSING) if isinstance(a["predicted_evidence"],dict) else MISSING)!=
                               key(b["predicted_evidence"].get(f,MISSING) if isinstance(b["predicted_evidence"],dict) else MISSING))
                            for a,b in zip(baseline,rows)]) for f in FIELDS}
                paired = Counter()
                for a,b in zip(baseline,rows):
                    paired[f'{int(a["predicted_label"]==a["true_label"])}->{int(b["predicted_label"]==b["true_label"])}'] += 1
                summary[split][variant]["paired_classification_correctness"] = dict(paired)
                dump(directory/f"{variant}_metrics.json",summary[split][variant])
            dump(output/"summary.json",summary)
        prior, gland_prior, prior_definition = prior_rows(partitions["train"],records)
        summary[split]["input_free_prior"] = records_metrics(prior)
        summary[split]["gland_statistical_prior"] = records_metrics(gland_prior)
        dump(directory/"prior_definition.json",prior_definition)
        if split != "train":
            candidates = cached_stage(directory/"candidate_scores.json",records,lambda r:candidate_scores(model,processor,r))
            summary[split]["candidate_sum"] = label_metrics([r["true_label"] for r in candidates],[r["predicted_sum"] for r in candidates])
            summary[split]["candidate_mean"] = label_metrics([r["true_label"] for r in candidates],[r["predicted_mean"] for r in candidates])
            summary[split]["candidate_full_suffix"] = label_metrics([r["true_label"] for r in candidates],[r["predicted_full_suffix"] for r in candidates])
        dump(output/"summary.json",summary)
    engine.pool.shutdown(wait=True)
    del engine
    if not args.skip_probes:
        probe_partitions = {k:v for k,v in partitions.items() if k=="train" or k in args.splits}
        features = extract_features(model,processor,probe_partitions,output/"features")
        del model
        torch.cuda.empty_cache()
        if args.strict_serial:
            run_probes(features,probe_partitions,output/"probes",args.seed)
        else:
            from diagnostic_probes_fast import run_probes as fast_probes
            fast_probes(features,probe_partitions,output/"probes",args.seed,args.workers)
    # Flat metrics for analysis without parsing nested JSON.
    table = []
    for split, variants in summary.items():
        for name, m in variants.items():
            c = m.get("classification",m)
            table.append(dict(split=split,variant=name,accuracy=c.get("accuracy"),macro_f1=c.get("macro_f1"),
                              balanced_accuracy=c.get("balanced_accuracy"),rouge_l=m.get("report_rouge_l"),
                              mean_field_accuracy=m.get("mean_field_accuracy"),
                              normalized_field_accuracy=m.get("mean_normalized_field_accuracy"),
                              joint_accuracy=m.get("joint_classification",{}).get("accuracy")))
    pd.DataFrame(table).to_csv(output/"comparison.csv",index=False,encoding="utf-8-sig")
    dump(output/"status.json",{"status":"completed","note":"Exploratory test diagnostics; no baseline weights changed.",
                                "probe_status":"skipped" if args.skip_probes else "completed"})
    print(f"[完成] {output}",flush=True)


if __name__ == "__main__":
    main()
