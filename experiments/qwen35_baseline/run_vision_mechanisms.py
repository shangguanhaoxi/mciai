#!/usr/bin/env python3
"""Frozen Qwen3.5 visual-use diagnostics: Logit Lens, dose, patch, transfer, signs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mechanism_core import ANCHORS, MechanismResult, MechanismRuntime
from run_llm_probe import PROTOCOLS, digest, read_fold, synthetic_fold, validate_checkpoint, write_table

EXPERIMENTS = ("2a", "3", "4a", "2b", "4b")
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


def targets(cases):
    cohort = [c for c in cases if c.target]
    if {c.subtype for c in cohort} != {"BCA", "PA"}:
        raise ValueError("The target cohort must contain both parotid BCA and PA")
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


def compute_layer_probes(train, holdout, train_states, test_states, seed):
    y_train, y = truth(train), truth(holdout)
    groups = np.asarray([c.patient_id for c in train])
    if set(groups) & {c.patient_id for c in holdout}:
        raise ValueError("Patient overlap across probe fit and evaluation")
    if train_states.shape[1] != 32 or train_states.shape[1:] != test_states.shape[1:]:
        raise ValueError("Expected aligned 32-layer state arrays")
    if not np.isfinite(train_states).all() or not np.isfinite(test_states).all():
        raise ValueError("Non-finite decoder states")
    c, n_folds = select_l2(train_states[:, 11, :], y_train, groups, seed)
    heads = [probe_pipeline(c, seed).fit(train_states[:, l, :], y_train) for l in range(32)]
    scores = np.stack([head.decision_function(test_states[:, l, :]) for l, head in enumerate(heads)])
    return heads, scores, y, c, n_folds


def score_summary(scores, y):
    return dict(auroc=float(roc_auc_score(y, scores)), mean_bca=float(scores[y == 1].mean()),
                mean_pa=float(scores[y == 0].mean()))


def layer_export(out, cases, results, external, y, parity_atol):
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
        aggregate.append(dict(layer=i + 1, full_attention=i + 1 in ANCHORS, test_count=len(y),
                              lens_auroc=ll["auroc"], lens_mean_bca=ll["mean_bca"],
                              lens_mean_pa=ll["mean_pa"], external_auroc=ep["auroc"],
                              external_mean_bca=ep["mean_bca"], external_mean_pa=ep["mean_pa"],
                              external_minus_lens_auroc=ep["auroc"] - ll["auroc"]))
        for j, c in enumerate(cases):
            each.append(dict(case_id=c.case_id, patient_id=c.patient_id, truth=c.subtype,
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


def transfer_export(out, cases, test_states, heads, y):
    frozen = heads[11]
    reference = raw_direction(frozen)
    rows, per_case = [], []
    for i in range(11, 32):
        scores = frozen.decision_function(test_states[:, i, :])
        summary = score_summary(scores, y)
        rows.append(dict(layer=i + 1, full_attention=i + 1 in ANCHORS, test_count=len(y),
                         frozen_l12_auroc=summary["auroc"], score_variance=float(np.var(scores)),
                         score_std=float(np.std(scores)), mean_bca=summary["mean_bca"],
                         mean_pa=summary["mean_pa"], bca_minus_pa=summary["mean_bca"] - summary["mean_pa"],
                         raw_space_cosine=cosine(reference, raw_direction(heads[i]))))
        per_case.extend(dict(case_id=c.case_id, patient_id=c.patient_id, truth=c.subtype,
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
        points = " ".join(f'{x(r["layer"]):.2f},{y(r[key]):.2f}' for r in rows)
        svg += [f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" fill="none"/>',
                f'<text x="704" y="{68+24*i}" fill="{color}">{escape(label)}</text>']
    svg += ['<text x="370" y="383" text-anchor="middle">Decoder layer (dashed: full attention)</text>',
            '</g></svg>']
    path.write_text("\n".join(svg), encoding="utf-8")


class SyntheticRuntime:
    """Deterministic numerical fixture (does not emulate the real transformer)."""
    full_attention_layers = ANCHORS

    def __init__(self, args):
        self.protocol = args.protocol

    def run_case(self, case, *, capture=True, lens=False, **kwargs):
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


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiments", nargs="+", choices=EXPERIMENTS)
    p.add_argument("--protocol", required=True, choices=tuple(PROTOCOLS))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--splits", type=Path)
    p.add_argument("--fold", type=int, default=0)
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
        train, test = synthetic_fold()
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
        train, test = read_fold(args.manifest, args.splits, args.fold, args.protocol != "single")
        runtime = MechanismRuntime(args)

    train_targets, test_targets = (targets(train), targets(test)) if set(requested) - {"4b"} else ([], [])
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    details = {}
    clean_by_case = None
    if set(requested) & {"2a", "4a"}:
        print("Extracting frozen train and held-out decoder states", flush=True)
        train_states = np.stack([runtime.run_case(c, capture=True).states for c in train_targets])
        test_results = [runtime.run_case(c, capture=True, lens="2a" in requested) for c in test_targets]
        if any(r.candidate_ids != test_results[0].candidate_ids for r in test_results):
            raise ValueError("Candidate token sequences changed in the held-out cohort")
        clean_by_case = {c.case_id: result for c, result in zip(test_targets, test_results)}
        test_states = np.stack([r.states for r in test_results])
        heads, external, y, chosen_c, folds = compute_layer_probes(train_targets, test_targets,
                                                                  train_states, test_states, args.seed)
        details.update(probe_c=chosen_c, l12_l2_cv_folds=folds,
                       candidate_token_ids=list(test_results[0].candidate_ids))
        if "2a" in requested:
            details.update(layer_export(out, test_targets, test_results, external, y, args.parity_atol))
        if "4a" in requested:
            transfer_export(out, test_targets, test_states, heads, y)
    if "3" in requested:
        print("Starting paired attention-dose scan", flush=True)
        from mechanism_attention import run_attention

        details.update(run_attention(runtime, test_targets, args, out))
    if "2b" in requested:
        from mechanism_followups import run_activation_patching

        rows, aggregate = run_activation_patching(runtime, test_targets, clean_by_case=clean_by_case)
        write_table(out / "activation_patching_cases.csv", rows)
        write_table(out / "activation_patching.csv", aggregate)
    if "4b" in requested:
        from mechanism_followups import run_objective_signs

        rows, aggregate = run_objective_signs(runtime, test, args.objective_annotations)
        write_table(out / "objective_signs_cases.csv", rows)
        write_table(out / "objective_signs_eval.csv", aggregate)
        details.update(objective_case_sign_rows=len(rows), objective_summary_rows=len(aggregate))
        provenance["objective_annotations_sha256"] = digest(args.objective_annotations)

    summary = dict(status="complete", synthetic=args.synthetic, experiments=requested, protocol=args.protocol,
                   fold=args.fold, seed=args.seed, full_attention_layers=runtime.full_attention_layers,
                   train_patients=len({c.patient_id for c in train_targets}),
                   test_patients=len({c.patient_id for c in test_targets}),
                   test_exams=len(test_targets), target_bca_vs_pa="parotid paired candidate sequence scores",
                   native_score_precision="Float32 vocabulary projection and log probability; BF16 backbone",
                   provenance=provenance, **details)
    (out / "mechanism_run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    print(f"Completed {', '.join(requested)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
