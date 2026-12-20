#!/usr/bin/env python3
"""Frozen Qwen3.5 visual-use diagnostics: Logit Lens, dose, patch, transfer, signs."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mechanism_core import ANCHORS, MechanismResult, MechanismRuntime
from mechanism_metrics import FIVE_LABELS
from mechanism_multiclass import (export_multiclass_lens, export_multiclass_transfer, fit_multiclass_heads)
from run_llm_probe import Case, LABELS, PROTOCOLS, digest, read_fold, synthetic_fold, validate_checkpoint, write_table

EXPERIMENTS = ("2a", "3", "4a", "2b", "4b")
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


def targets(cases, task="bca-pa", *, fit=False):
    if task == "five-class":
        cohort = list(cases)
        unexpected = {c.subtype for c in cohort} - set(FIVE_LABELS)
        if unexpected:
            raise ValueError(f"Unexpected five-class subtype labels: {sorted(unexpected)}")
    else:
        cohort = [c for c in cases if c.target]
        if fit and {c.subtype for c in cohort} != set(LABELS):
            raise ValueError("Training split must contain both parotid BCA and PA")
    if not cohort:
        raise ValueError("No cases in the requested cohort")
    return cohort


def truth(cases):
    return np.asarray([c.subtype == "BCA" for c in cases], dtype=np.int64)


def probe_pipeline(c, seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced",
                                                               solver="liblinear", random_state=seed,
                                                               max_iter=1000))


def select_l2(states, labels, groups, seed):
    for n in range(5, 1, -1):
        if min(len(set(groups[labels == y])) for y in (0, 1)) < n:
            continue
        folds = list(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(states, labels, groups))
        if all(len(np.unique(labels[i])) == len(np.unique(labels[j])) == 2 for i, j in folds):
            model = GridSearchCV(probe_pipeline(1.0, seed), {"logisticregression__C": C_GRID},
                                 cv=folds, scoring="roc_auc", error_score="raise", refit=False)
            model.fit(states, labels)
            return float(model.best_params_["logisticregression__C"]), n
    raise ValueError("Need patient-disjoint validation folds containing both classes for L12 regularization")


def raw_direction(probe):
    scaler = probe.named_steps["standardscaler"]
    w = probe.named_steps["logisticregression"].coef_[0].astype(np.float64)
    return w / scaler.scale_


def cosine(a, b):
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / d) if d else None


def fit_binary_heads(train, train_states, seed):
    y_train = truth(train)
    groups = np.asarray([c.patient_id for c in train])
    if train_states.ndim != 3 or train_states.shape[:2] != (len(train), 32):
        raise ValueError("Expected aligned 32-layer training states")
    if not np.isfinite(train_states).all():
        raise ValueError("Non-finite decoder states")
    c, n_folds = select_l2(train_states[:, 11, :], y_train, groups, seed)
    heads = [probe_pipeline(c, seed).fit(train_states[:, layer, :], y_train) for layer in range(32)]
    return heads, c, n_folds


def score_summary(scores, y):
    return dict(auroc=float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
                mean_bca=float(scores[y == 1].mean()) if (y == 1).any() else None,
                mean_pa=float(scores[y == 0].mean()) if (y == 0).any() else None)


def layer_export(out, cases, results, external, y, parity_atol, split, split_by_case):
    if any(r.lens_scores is None or r.native_scores is None or not np.isfinite(r.lens_scores).all()
           for r in results):
        raise ValueError("Missing or invalid native Logit Lens records")
    scores = np.stack([r.lens_scores for r in results]).transpose(1, 0, 2)
    lens = scores[:, :, 0] - scores[:, :, 1]
    native = np.array([r.native_scores for r in results])
    parity = np.abs(scores[-1] - native)
    if not np.isfinite(parity).all() or parity.max() > parity_atol:
        raise RuntimeError(f"L32 FP32 vs native per-candidate parity exceeds {parity_atol:g}: "
                           f"largest absolute difference is {parity.max():.6g}")
    aggregate = []
    each = []
    for i in range(32):
        ll, ep = score_summary(lens[i], y), score_summary(external[i], y)
        aggregate.append(dict(split=split, gland="PG", layer=i + 1, full_attention=i + 1 in ANCHORS, test_count=len(y),
                              lens_auroc=ll["auroc"], lens_mean_bca=ll["mean_bca"],
                              lens_mean_pa=ll["mean_pa"], external_auroc=ep["auroc"],
                              external_mean_bca=ep["mean_bca"], external_mean_pa=ep["mean_pa"],
                              external_minus_lens_auroc=ep["auroc"] - ll["auroc"]
                              if ep["auroc"] is not None and ll["auroc"] is not None else None))
        for j, c in enumerate(cases):
            each.append(dict(case_id=c.case_id, patient_id=c.patient_id, truth=c.subtype,
                             gland=c.gland, split=split_by_case[c.case_id],
                             layer=i + 1, lens_bca_logprob=scores[i, j, 0], lens_pa_logprob=scores[i, j, 1],
                             lens_margin=lens[i, j], external_margin=external[i, j],
                             native_bca_logprob=native[j, 0] if i == 31 else "",
                             native_pa_logprob=native[j, 1] if i == 31 else ""))
    write_table(out / "logit_lens_layers.csv", aggregate)
    write_table(out / "logit_lens_cases.csv", each)
    curve(out / "logit_lens_layers.svg", "BCA versus PA: Logit Lens vs external probes", aggregate,
          (("lens_auroc", "Native Logit Lens", "#a21caf"), ("external_auroc", "External linear probe", "#1d4ed8")))
    return {"native_l32_max_abs_candidate_score_difference": float(parity.max()),
            "native_parity_atol": parity_atol,
            "l32_lens_auroc": aggregate[-1]["lens_auroc"],
            "native_endpoint_auroc": score_summary(native[:, 0] - native[:, 1], y)["auroc"]}


def transfer_export(out, cases, test_states, heads, y, split, split_by_case):
    frozen = heads[11]
    reference = raw_direction(frozen)
    rows, per_case = [], []
    for i in range(11, 32):
        scores = frozen.decision_function(test_states[:, i, :])
        summary = score_summary(scores, y)
        rows.append(dict(split=split, gland="PG", layer=i + 1, full_attention=i + 1 in ANCHORS, test_count=len(y),
                         frozen_l12_auroc=summary["auroc"], score_variance=float(np.var(scores)),
                         score_std=float(np.std(scores)), mean_bca=summary["mean_bca"],
                         mean_pa=summary["mean_pa"], bca_minus_pa=summary["mean_bca"] - summary["mean_pa"]
                         if summary["mean_bca"] is not None and summary["mean_pa"] is not None else None,
                         raw_space_cosine=cosine(reference, raw_direction(heads[i]))))
        per_case.extend(dict(case_id=c.case_id, patient_id=c.patient_id, truth=c.subtype,
                             gland=c.gland, split=split_by_case[c.case_id],
                             layer=i + 1, frozen_l12_score=scores[j]) for j, c in enumerate(cases))
    write_table(out / "cross_layer_transfer.csv", rows)
    write_table(out / "cross_layer_transfer_cases.csv", per_case)
    curve(out / "cross_layer_transfer.svg", "Frozen L12 direction across layers", rows,
          (("frozen_l12_auroc", "Frozen L12 probe", "#1d4ed8"),))


def curve(path, title, rows, specs):
    """Small dependency-free SVG shared by layer-wise probe diagnostics."""
    from html import escape

    start, end = rows[0]["layer"], rows[-1]["layer"]
    x = lambda layer: 61 + 624 * (layer - start) / max(1, end - start)
    y = lambda value: 336 - 280 * value
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 925 400">',
           '<rect width="925" height="400" fill="white"/>',
           '<g font-family="sans-serif" fill="#172554" font-size="13">',
           f'<text x="58" y="28" font-weight="bold">{escape(title)}</text>']
    for value in (0, 0.25, 0.5, 0.75, 1):
        yy = y(value)
        line_type = ' stroke-dasharray="5 3"' if value == 0.5 else ""
        svg += [f'<line x1="61" x2="685" y1="{yy}" y2="{yy}" stroke="#cbd5e1"{line_type}/>',
                f'<text x="16" y="{yy+4}">{value:g}</text>']
    for layer in ANCHORS:
        if start <= layer <= end:
            xx = x(layer)
            svg += [f'<line x1="{xx:.2f}" x2="{xx:.2f}" y1="56" y2="336" stroke="#94a3b8" stroke-dasharray="3 4"/>',
                    f'<text x="{xx:.2f}" y="358" text-anchor="middle">L{layer}</text>']
    for i, (key, label, color) in enumerate(specs):
        points = " ".join(f'{x(r["layer"]):.2f},{y(r[key]):.2f}' for r in rows if r[key] is not None)
        if points:
            svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" fill="none"/>')
        shown = label if points else f"{label} (not estimable)"
        svg.append(f'<text x="704" y="{68+24*i}" fill="{color}">{escape(shown)}</text>')
    svg += ['<text x="370" y="383" text-anchor="middle">Decoder layer (dashed: full attention)</text>',
            '</g></svg>']
    path.write_text("\n".join(svg), encoding="utf-8")


class SyntheticRuntime:
    """Deterministic numerical fixture (does not emulate the real transformer)."""
    full_attention_layers = ANCHORS

    def __init__(self, args):
        self.protocol = args.protocol
        self.candidates = FIVE_LABELS if args.task == "five-class" else LABELS

    def run_case(self, case, *, capture=True, lens=False, **kwargs):
        if len(self.candidates) == 5:
            lab = self.candidates.index(case.subtype)
            phase = np.arange(32, dtype=np.float32)
            signs = np.eye(5, dtype=np.float32)[lab]
            offset = (sum(map(ord, case.case_id)) % 7 - 3) / 100
            class_offsets = np.linspace(-0.5, 0.5, 5, dtype=np.float32)
            states = (1 - 0.03 * phase[:, None]) * signs + offset * class_offsets
            token_scores = -4 + np.cos(phase[:, None] / 12) * signs + offset * class_offsets
            endpoint = tuple(map(float, token_scores[-1]))
            return MechanismResult(endpoint, states if capture else None, token_scores if lens else None,
                                   endpoint, ((10,), (11, 12), (13,), (14,), (15, 16)), (4, (), "fixture"))
        direction = (1 if case.subtype == "BCA" else -1)
        offset = (sum(map(ord, case.case_id)) % 7 - 3) / 10
        phase = np.arange(32, dtype=np.float32)
        states = np.stack([direction * (1 - 0.06 * (phase - 11)) + offset,
                           direction * (phase / 32) + offset / 2,
                           np.full(32, offset)], axis=1)
        semantics = direction * np.cos(phase / 12) + offset
        token_scores = np.stack([-4 + semantics / 2, -4 - semantics / 2], axis=1)
        endpoint = tuple(map(float, token_scores[-1]))
        return MechanismResult(endpoint, states if capture else None, token_scores if lens else None,
                               endpoint, ((10, 11), (12,)), (4, (), "fixture"))


def synthetic_partitions(task):
    if task == "bca-pa":
        train, test = synthetic_fold()
        validation = [replace(c, case_id="validation-" + c.case_id, patient_id="val-" + c.patient_id) for c in test]
        return train, validation, test

    def make(prefix, size):
        return [Case(f"{prefix}{i}", f"{prefix}_patient{i}", "PG" if i % 3 else "SMG",
                     FIVE_LABELS[i % 5], "synthetic", f"cdfi_{prefix}{i}", f"bmode_{prefix}{i}")
                for i in range(size)]

    return make("train", 30), make("validation", 10), make("test", 15)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiments", nargs="+", choices=EXPERIMENTS)
    p.add_argument("--protocol", required=True, choices=tuple(PROTOCOLS))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--splits", type=Path)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--task", choices=("bca-pa", "five-class"), default="bca-pa")
    p.add_argument("--eval-split", choices=("test", "validation", "both"), default="test")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--processor-dir", type=Path)
    weight = p.add_mutually_exclusive_group()
    weight.add_argument("--adapter-path", type=Path)
    weight.add_argument("--no-lora", action="store_true")
    p.add_argument("--checkpoint-label")
    p.add_argument("--run-config", type=Path)
    p.add_argument("--objective-annotations", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--parity-atol", type=float, default=0.25,
                   help="Per-candidate absolute tolerance for FP32 Logit Lens vs the native BF16 path")
    p.add_argument("--vocab-chunk", type=int, default=8192)
    p.add_argument("--max-prompt-tokens", type=int, default=8192)
    p.add_argument("--attention-joint", action="store_true")
    p.add_argument("--attention-layers", nargs="+", type=int, choices=(16, 20, 24, 28, 32),
                   default=(16, 20, 24, 28, 32))
    p.add_argument("--attention-parity-atol", type=float, default=0.15)
    p.add_argument("--synthetic", action="store_true")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    requested = args.experiments or (["2a", "4a"] if args.synthetic else ["2a", "3"])
    if len(set(requested)) != len(requested):
        p.error("Experiments must not be repeated")
    if args.fold < 0 or (not np.isfinite(args.parity_atol) or args.parity_atol < 0) or min(args.vocab_chunk, args.max_prompt_tokens) < 1:
        p.error("Invalid fold, projection chunk, maximum prompt or parity tolerance")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        p.error("--output-dir must be empty or not exist")
    if "3" in requested and args.protocol == "single":
        p.error("Experiment 3 is a dual-image comparison; remove 3 for the single-image reference")
    if ("4b" in requested) != bool(args.objective_annotations):
        p.error("Experiment 4b requires --objective-annotations; do not supply it to other experiments")

    if args.synthetic:
        if set(requested) - {"2a", "4a"} or any((args.manifest, args.splits, args.model_dir,
                                                args.processor_dir, args.adapter_path, args.run_config,
                                                args.no_lora, args.checkpoint_label)):
            p.error("Synthetic CLI supports 2a/4a, and cannot use real paths or checkpoints")
        provenance = {"checkpoint_label": "synthetic"}
        train, validation, test = synthetic_partitions(args.task)
        runtime = SyntheticRuntime(args)
    else:
        if not all((args.manifest, args.splits, args.model_dir, args.checkpoint_label)):
            p.error("Real runs require --manifest, --splits, --model-dir, and --checkpoint-label")
        if not (args.adapter_path or args.no_lora):
            p.error("Explicitly provide --adapter-path or --no-lora")
        provenance = validate_checkpoint(args)
        provenance.update(checkpoint_label=args.checkpoint_label, adapter_enabled=bool(args.adapter_path),
                          manifest_sha256=digest(args.manifest), splits_sha256=digest(args.splits))
        for label, folder in (("model", args.model_dir), ("processor", args.processor_dir or args.model_dir)):
            for name in ("model.safetensors.index.json", "chat_template.jinja", "tokenizer.json"):
                path = folder / name
                if path.is_file():
                    provenance[f"{label}_{name}_sha256"] = digest(path)
        train, validation, test = read_fold(args.manifest, args.splits, args.fold, args.protocol != "single",
                                            include_validation=True)
        runtime = MechanismRuntime(args)

    all_parts = {"test": test, "validation": validation}
    selection = ("test", "validation") if args.eval_split == "both" else (args.eval_split,)
    split_by_case = {case.case_id: split for split, cases in all_parts.items() for case in cases}
    five = args.task == "five-class"
    labels = tuple(runtime.candidates)
    if labels != (FIVE_LABELS if five else LABELS):
        raise RuntimeError("Model candidate order disagrees with the requested task")
    train_targets = targets(train, args.task, fit=True) if set(requested) & {"2a", "4a"} else []
    eval_parts = {split: targets(all_parts[split], args.task) for split in selection} if set(requested) - {"4b"} else {}
    eval_cases = [case for cases in eval_parts.values() for case in cases]
    if {c.patient_id for c in train_targets} & {c.patient_id for c in eval_cases}:
        raise ValueError("Train and evaluation patients overlap")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    paths = {split: out / split if args.eval_split == "both" else out for split in selection}
    if args.eval_split == "both":
        paths["pooled_exploratory"] = out / "pooled_exploratory"
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    exports = dict(eval_parts)
    if args.eval_split == "both" and eval_parts:
        exports["pooled_exploratory"] = eval_cases

    details, split_details = {}, {split: {} for split in paths}
    clean_by_case = None
    if set(requested) & {"2a", "4a"}:
        print("Extracting frozen train and held-out decoder states", flush=True)
        train_states = np.stack([runtime.run_case(c, capture=True).states for c in train_targets])
        test_results = [runtime.run_case(c, capture=True, lens="2a" in requested) for c in eval_cases]
        if any(r.candidate_ids != test_results[0].candidate_ids for r in test_results):
            raise ValueError("Candidate token sequences changed in the evaluation cohorts")
        clean_by_case = {c.case_id: result for c, result in zip(eval_cases, test_results)}
        fit = fit_multiclass_heads if five else fit_binary_heads
        heads, chosen_c, folds = (fit(train_targets, train_states, labels, args.seed) if five
                                  else fit(train_targets, train_states, args.seed))
        details.update(probe_c=chosen_c, l12_l2_cv_folds=folds,
                       probe_regularization_source="training_patient_cv" if folds else "fixed_train_only_default",
                       candidate_token_ids=list(test_results[0].candidate_ids))
        for split, cases in exports.items():
            results = [clean_by_case[c.case_id] for c in cases]
            states = np.stack([r.states for r in results])
            if states.shape[1:] != train_states.shape[1:] or not np.isfinite(states).all():
                raise ValueError("Evaluated decoder states disagree with the training layout")
            path = paths[split]
            if five:
                if "2a" in requested:
                    split_details[split].update(export_multiclass_lens(path, cases, results, states, heads,
                                                                        labels, split, split_by_case,
                                                                        args.parity_atol, curve))
                if "4a" in requested:
                    export_multiclass_transfer(path, cases, states, heads, labels, split, split_by_case, curve)
            else:
                y = truth(cases)
                if "2a" in requested:
                    external = np.stack([head.decision_function(states[:, i]) for i, head in enumerate(heads)])
                    split_details[split].update(layer_export(path, cases, results, external, y, args.parity_atol,
                                                            split, split_by_case))
                if "4a" in requested:
                    transfer_export(path, cases, states, heads, y, split, split_by_case)
    if "3" in requested:
        print("Starting paired attention-dose scan", flush=True)
        from mechanism_attention import run_attention

        if args.eval_split == "both":
            details.update(run_attention(runtime, eval_parts["test"], args, out,
                                         validation_cases=eval_parts["validation"]))
        else:
            details.update(run_attention(runtime, eval_parts[args.eval_split], args, out))
    if "2b" in requested:
        from mechanism_followups import run_activation_patching, summarize_activation_rows

        patches = []
        for split in selection:
            rows, aggregate = run_activation_patching(runtime, eval_parts[split], clean_by_case=clean_by_case,
                                                      labels=labels, split=split)
            write_table(paths[split] / "activation_patching_cases.csv", rows)
            write_table(paths[split] / "activation_patching.csv", aggregate)
            patches.extend(rows)
        if args.eval_split == "both":
            path = paths["pooled_exploratory"]
            write_table(path / "activation_patching_cases.csv", patches)
            write_table(path / "activation_patching.csv",
                        summarize_activation_rows(patches, labels, split="pooled_exploratory"))
    if "4b" in requested:
        from mechanism_followups import run_objective_signs

        rows, aggregate = run_objective_signs(runtime, [*test, *validation], args.objective_annotations,
                                              split_by_case=split_by_case, pooled=args.eval_split == "both",
                                              selected_splits=selection)
        for split, path in paths.items():
            chosen = [r for r in rows if r["split"] == split or split == "pooled_exploratory"]
            summary_rows = [r for r in aggregate if r["split"] == split]
            if chosen:
                write_table(path / "objective_signs_cases.csv", chosen)
            if summary_rows:
                write_table(path / "objective_signs_eval.csv", summary_rows)
            split_details[split].update(objective_case_sign_rows=len(chosen), objective_summary_rows=len(summary_rows))
        provenance["objective_annotations_sha256"] = digest(args.objective_annotations)

    def describe(cases):
        return dict(exams=len(cases), patients=len({c.patient_id for c in cases}),
                    gland_counts={gland: sum(c.gland == gland for c in cases)
                                  for gland in sorted({c.gland for c in cases})},
                    label_counts={label: sum(c.subtype == label for c in cases) for label in labels})

    summary = dict(status="complete", synthetic=args.synthetic, experiments=requested, protocol=args.protocol,
                   task=args.task, eval_split=args.eval_split, candidate_order=labels, fold=args.fold,
                   seed=args.seed, full_attention_layers=runtime.full_attention_layers,
                   train_patients=len({c.patient_id for c in train_targets}),
                   test_patients=len({c.patient_id for c in eval_parts.get("test", ())}),
                   test_exams=len(eval_parts.get("test", ())),
                   target_bca_vs_pa="parotid paired candidate sequence scores" if not five else None,
                   cohort="all gland sites, five subtype candidates" if five else "parotid BCA versus PA",
                   native_score_precision="Float32 vocabulary projection and log probability; BF16 backbone",
                   provenance=provenance, **details)
    summary["split_summaries"] = {
        split: dict(results=describe(exports.get(split, all_parts.get(split, [*test, *validation]))),
                    exploratory=(split == "pooled_exploratory"), **split_details[split])
        for split in paths
    }
    if args.eval_split != "both":
        summary.update(split_details[args.eval_split])
    else:
        for split, path in paths.items():
            local = dict(summary, output_split=split, split_summaries={split: summary["split_summaries"][split]})
            (path / "mechanism_run.json").write_text(json.dumps(local, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
    (out / "mechanism_run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {', '.join(requested)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
