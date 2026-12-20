"""Experiment 3: Qwen3.5 per-modality attention odds intervention.

Use the stock eager attention kernel. The decoder supplies an additive causal
mask to full attention; adding a bias to that mask reaches the logits *before*
softmax, without changing Q/K projections, the gated output, or other modules.
"""

from __future__ import annotations

import math
import html
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ANCHORS = (16, 20, 24, 28, 32)
GAMMAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)


def dose_bias(gamma):
    """Additive bias implementing gamma times the attention odds."""
    gamma = float(gamma)
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("attention gamma must be finite and non-negative")
    return -math.inf if gamma == 0 else math.log(gamma)


def image_token_masks(batch, image_token_id, spatial_merge_size):
    """Map processor-expanded image runs to B-mode (first), CDFI (second)."""
    import torch

    ids = batch["input_ids"]
    valid = batch["attention_mask"].bool()
    grid = batch["image_grid_thw"]
    if ids.ndim != 2 or valid.shape != ids.shape or tuple(grid.shape) != (2 * ids.shape[0], 3):
        raise ValueError("paired attention expects exactly two image grids per batch row")
    merge = int(spatial_merge_size)
    if merge < 1:
        raise ValueError("vision spatial_merge_size must be positive")
    image = ids.eq(int(image_token_id)) & valid
    types = batch.get("mm_token_type_ids")
    if types is not None and (types.shape != ids.shape or not torch.equal(types.eq(1) & valid, image)):
        raise ValueError("multimodal token types disagree with actual image-token positions")
    bmode, cdfi = torch.zeros_like(image), torch.zeros_like(image)
    for r, positions in enumerate(image.nonzero(as_tuple=False).split(image.sum(1).tolist())):
        places = positions[:, 1].tolist()
        runs = []
        for index in places:
            if not runs or index != runs[-1][-1] + 1:
                runs.append([])
            runs[-1].append(index)
        if len(runs) != 2:
            raise ValueError("expected exactly two separate contiguous image-token runs")
        for j, (run, mask) in enumerate(zip(runs, (bmode, cdfi))):
            t, h, w = [int(x) for x in grid[2 * r + j].tolist()]
            if min(t, h, w) < 1 or h % merge or w % merge or len(run) != t * (h // merge) * (w // merge):
                raise ValueError("vision run length disagrees with processor grid and merge size")
            mask[r, run] = True
    return {"bmode": bmode, "cdfi": cdfi}


def validate_queries(valid, target, positions):
    """Validate zero-based query positions for a batch of candidate continuations."""
    if len(positions) != valid.shape[0]:
        raise ValueError("one query-position list is required per batch row")
    selected = []
    for r, row in enumerate(positions):
        queries = tuple(int(q) for q in row)
        keys = target[r].nonzero(as_tuple=True)[0]
        if not queries or len(queries) != len(set(queries)) or not len(keys):
            raise ValueError("positions must be nonempty, unique, and point after nonempty image runs")
        if any(q < 0 or q >= valid.shape[1] or not bool(valid[r, q]) or q <= int(keys[-1]) for q in queries):
            raise ValueError("decision query must be valid text strictly after target image tokens")
        selected.append((queries, keys))
    return selected


def biased_causal_mask(mask, *, shape, selected, bias):
    """Alter only selected query/key entries; preserve native causal and padding mask."""
    bsz, tokens = shape
    if (
        mask is None or mask.ndim != 4 or mask.shape[0] not in (1, bsz)
        or mask.shape[1] != 1 or tuple(mask.shape[-2:]) != (tokens, tokens)
        or not mask.is_floating_point()
    ):
        raise RuntimeError("expected Qwen stock eager additive no-cache causal mask [B,1,L,L]")
    if bias == 0:
        return mask
    # Preserve every other row/entry and do not mutate the model-shared mask.
    import torch

    out = mask.expand(bsz, -1, -1, -1).to(dtype=torch.float32, copy=True)
    for r, (queries, keys) in enumerate(selected):
        keys = keys.to(out.device)
        for q in queries:
            original = out[r, 0, q, keys]
            if not bool((original == 0).all()):
                raise RuntimeError("targeted visual keys must already be causally visible and unpadded")
            out[r, 0, q, keys] = original + bias
    return out


class AttentionTrace:
    """Post-softmax target probability, averaged over heads and score queries."""

    def __init__(self):
        self._rows = defaultdict(list)

    def collect(self, layer, weights, selected):
        for r, (queries, keys) in enumerate(selected):
            qidx = weights.new_tensor(queries, dtype=keys.dtype)
            block = weights[r].index_select(1, qidx).float()
            # weights are after softmax in the stock kernel, cast to model dtype.
            mass = block.index_select(-1, keys.to(block.device)).sum(dim=-1)
            mean = float(mass.mean().item())
            if not math.isfinite(mean) or not -1e-5 <= mean <= 1.02:
                raise RuntimeError("invalid measured attention probability")
            self._rows[layer].extend(mass.mean(dim=0).tolist())

    def summary(self):
        return {
            layer: {"mean_target_attention_mass": float(np.mean(rows)), "measured_queries": len(rows)}
            for layer, rows in sorted(self._rows.items())
        }


@contextmanager
def attention_intervention(runtime, batch, positions, modality_masks=None, *, layers, modality, gamma):
    """Apply a single-modality intervention to selected 1-based decoder layers.

    The model must be in evaluation mode and run without a KV cache. The text
    attention backend is set to eager for this pass (not the vision encoder or
    recurrent Gated DeltaNet layers) and restored even on exceptions.
    """
    if modality not in ("bmode", "cdfi"):
        raise ValueError("modality must be bmode or cdfi")
    indices = tuple(int(i) for i in layers)
    if not indices or len(set(indices)) != len(indices) or any(i not in ANCHORS for i in indices):
        raise ValueError(f"intervention layers must be unique members of {ANCHORS}")
    bias = dose_bias(gamma)
    if runtime.model.training:
        raise ValueError("attention intervention requires eval mode")
    config = runtime.model.config
    masks = image_token_masks(batch, config.image_token_id, config.vision_config.spatial_merge_size)
    # If the runtime already mapped image tokens, assert both interpretations coincide.
    if modality_masks is not None:
        import torch

        for name, mask in masks.items():
            if name not in modality_masks or not torch.equal(mask, modality_masks[name].to(mask.device).bool()):
                raise ValueError("attention module and runtime disagree on modality token spans")
    target = masks[modality]
    valid = batch["attention_mask"].bool()
    selected = validate_queries(valid, target, positions)
    modules = {}
    for i in indices:
        if i > len(runtime.layers):
            raise ValueError(f"model has no decoder layer L{i}")
        decoder = runtime.layers[i - 1]
        module = getattr(decoder, "self_attn", None)
        if getattr(decoder, "block_type", None) != "full_attention" or module is None:
            raise RuntimeError(f"L{i} is not Qwen3.5 full attention")
        modules[i] = module
    configs = {id(m.config): m.config for m in modules.values()}
    if len(configs) != 1:
        raise RuntimeError("expected shared Qwen text config for targeted attention modules")
    text_config = next(iter(configs.values()))
    if config.text_config is not text_config:
        raise RuntimeError("selected blocks do not share the model's text configuration")
    old_backend = text_config._attn_implementation
    handles, trace = [], AttentionTrace()

    def alter(_module, args, kwargs):
        if "attention_mask" not in kwargs or kwargs.get("cache") is not None:
            raise RuntimeError("unexpected Qwen attention signature or use of KV cache")
        altered = biased_causal_mask(
            kwargs["attention_mask"], shape=valid.shape, selected=selected, bias=bias,
        )
        if altered is kwargs["attention_mask"]:
            return None
        return args, dict(kwargs, attention_mask=altered)

    def observe(layer):
        def hook(_module, _args, output):
            weights = output[1] if isinstance(output, tuple) and len(output) == 2 else None
            if weights is None or weights.ndim != 4 or tuple(weights.shape[-2:]) != (valid.shape[1],) * 2:
                raise RuntimeError("Qwen eager attention failed to expose actual attention weights")
            trace.collect(layer, weights, selected)
        return hook

    try:
        text_config._attn_implementation = "eager"
        for index, module in modules.items():
            handles.append(module.register_forward_pre_hook(alter, with_kwargs=True))
            handles.append(module.register_forward_hook(observe(index)))
        yield trace
    finally:
        for handle in reversed(handles):
            handle.remove()
        text_config._attn_implementation = old_backend


def summarize_dose(rows):
    """Summarize paired per-exam margins with a separate curve per target layer."""
    from sklearn.metrics import roc_auc_score

    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["modality"], row["layer_set"], row["gamma"])].append(row)
    out = []
    for (modality, layer_set, gamma), group in sorted(buckets.items()):
        y = np.array([row["truth"] == "BCA" for row in group])
        scores = np.array([row["margin"] for row in group])
        deltas = scores - np.array([row["eager_baseline_margin"] for row in group])
        gain = np.array([row["mean_target_attention_mass"] - row["eager_baseline_mass"] for row in group])
        out.append({
            "modality": modality, "layer_set": layer_set, "gamma": gamma,
            "endpoint_auroc": roc_auc_score(y, scores),
            "mean_bca_margin": float(scores[y].mean()), "mean_pa_margin": float(scores[~y].mean()),
            "mean_bca_margin_delta": float(deltas[y].mean()),
            "mean_pa_margin_delta": float(deltas[~y].mean()),
            "mean_target_attention_mass": float(np.mean([row["mean_target_attention_mass"] for row in group])),
            "mean_target_attention_mass_delta": float(gain.mean()),
            "test_cases": int(len(y)), "test_bca": int(y.sum()),
        })
    return out


def write_dose_svg(path, rows):
    panels = (("endpoint_auroc", "BCA vs PA AUROC"), ("mean_bca_margin", "Mean BCA margin"),
              ("mean_pa_margin", "Mean PA margin"))
    palette = ("#1d4ed8", "#058660", "#c44216", "#8b3aa2", "#5e666d", "#c20f68")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["modality"], row["layer_set"])].append(row)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 990 610" role="img">',
           '<rect width="990" height="610" fill="white"/>',
           '<g font-family="sans-serif" font-size="12" fill="#172554">']
    for mi, modality in enumerate(("bmode", "cdfi")):
        series = [(key, values) for (mod, key), values in sorted(grouped.items()) if mod == modality]
        for pi, (field, title) in enumerate(panels):
            left, top = 50 + pi * 318, 44 + mi * 294
            width, height = 255, 195
            vals = [row[field] for _, values in series for row in values]
            lo, hi = (0.0, 1.0) if pi == 0 else (min(vals), max(vals))
            pad = (hi - lo or 1.0) * 0.07 if pi else 0.0
            if lo == hi:
                pad = 0.07
            lo, hi = lo - pad, hi + pad
            px = lambda g: left + width * g / max(GAMMAS)
            py = lambda v: top + height * (hi - v) / (hi - lo)
            svg.append(f'<text x="{left}" y="{top - 12}" font-weight="bold">{modality.upper()} · {title}</text>')
            for i in range(5):
                v = lo + (hi - lo) * i / 4
                y = py(v)
                svg.extend((f'<line x1="{left}" x2="{left+width}" y1="{y:g}" y2="{y:g}" stroke="#dce3f0"/>',
                            f'<text x="{left-4}" y="{y+4:g}" text-anchor="end">{v:.2f}</text>'))
            for g in GAMMAS:
                x = px(g)
                svg.append(f'<text x="{x:g}" y="{top+height+17}" text-anchor="middle">{g:g}</text>')
            svg.append(f'<line x1="{px(1):g}" x2="{px(1):g}" y1="{top}" y2="{top+height}" stroke="#95a4ba" stroke-dasharray="4 4"/>')
            for i, (key, values) in enumerate(series):
                color = palette[i % len(palette)]
                points = " ".join(f'{px(row["gamma"]):g},{py(row[field]):g}' for row in sorted(values, key=lambda r: r["gamma"]))
                svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.8"/>')
                for row in values:
                    x, y = px(row["gamma"]), py(row[field])
                    svg.append(f'<circle cx="{x:g}" cy="{y:g}" r="2.4" fill="{color}"/>')
                if pi == 0:
                    svg.append(f'<text x="{left+39*i}" y="{top+height+49}" fill="{color}">{html.escape(key)}</text>')
            svg.append(f'<text x="{left+width/2}" y="{top+height+33}" text-anchor="middle">Attention odds multiplier γ (0 = mask)</text>')
    svg.append("</g></svg>")
    Path(path).write_text("\n".join(svg), encoding="utf-8")


def run_attention(runtime, test, args, output):
    """Full E3 paired scan; call once per frozen dual-input checkpoint."""
    from run_llm_probe import write_table

    if args.protocol not in ("dual-v1", "dual-v2"):
        raise ValueError("attention dose scan is for native dual-input protocols")
    test = list(test)
    if {case.subtype for case in test} != {"BCA", "PA"}:
        raise ValueError("attention scan requires both BCA and PA held-out exams")
    layers = tuple(sorted(set(getattr(args, "attention_layers", ANCHORS))))
    if not layers or any(i not in ANCHORS for i in layers):
        raise ValueError(f"attention scan layer choices must be a subset of {ANCHORS}")
    parity_atol = float(getattr(args, "attention_parity_atol", 0.15))
    if not math.isfinite(parity_atol) or parity_atol < 0:
        raise ValueError("attention parity tolerance must be finite and non-negative")
    groups = [(i,) for i in layers]
    if getattr(args, "attention_joint", False) and len(layers) > 1:
        groups.append(layers)

    def measured(case, modality, group, gamma):
        cache = {}

        @contextmanager
        def apply(rt, batch, positions, masks):
            with attention_intervention(rt, batch, positions, masks, layers=group, modality=modality, gamma=gamma) as trace:
                yield
            cache.update(trace.summary())

        margin = float(runtime.run_case(case, intervention=apply, capture=False).margin)
        if set(cache) != set(group) or not math.isfinite(margin):
            raise RuntimeError("missing attention measurements or non-finite decision score")
        return margin, cache

    scans, weights, parity = [], [], []
    for index, case in enumerate(test, 1):
        native = float(runtime.run_case(case, capture=False).margin)
        eager_margins = {}
        for modality in ("bmode", "cdfi"):
            eager, base = measured(case, modality, layers, 1.0)
            eager_margins[modality] = eager
            for group in groups:
                key = "joint" if len(group) > 1 else f"L{group[0]}"
                for gamma in GAMMAS:
                    margin, actual = (eager, {l: base[l] for l in group}) if gamma == 1 else measured(case, modality, group, gamma)
                    layer_masses = []
                    for layer in group:
                        mass = actual[layer]["mean_target_attention_mass"]
                        original = base[layer]["mean_target_attention_mass"]
                        if gamma == 0 and abs(mass) > 1e-7:
                            raise RuntimeError("fully masked visual tokens have positive attention mass")
                        if len(group) == 1 and ((gamma > 1 and mass + 0.01 < original)
                                                or (0 < gamma < 1 and mass - 0.01 > original)):
                            raise RuntimeError("solo-layer attention dose did not move observed target mass as expected")
                        layer_masses.append((mass, original))
                        weights.append({
                            "case_id": case.case_id, "patient_id": case.patient_id,
                            "modality": modality, "layer_set": key, "layer": layer, "gamma": gamma,
                            **actual[layer], "eager_baseline_mass": original,
                        })
                    scans.append({
                        "case_id": case.case_id, "patient_id": case.patient_id, "truth": case.subtype,
                        "modality": modality, "layer_set": key, "gamma": gamma,
                        "margin": margin, "eager_baseline_margin": eager,
                        "mean_target_attention_mass": float(np.mean([p[0] for p in layer_masses])),
                        "eager_baseline_mass": float(np.mean([p[1] for p in layer_masses])),
                    })
        eager_bmode, eager_cdfi = eager_margins["bmode"], eager_margins["cdfi"]
        if abs(eager_bmode - eager_cdfi) > 1e-5:
            raise RuntimeError("gamma=1 no-op is not consistent across two eager attention trace passes")
        if not math.isfinite(native):
            raise RuntimeError("non-finite native endpoint")
        parity.append({"case_id": case.case_id, "patient_id": case.patient_id, "truth": case.subtype,
                       "native_margin": native, "eager_gamma1_margin": eager_bmode,
                       "abs_margin_diff": abs(eager_bmode - native),
                       "within_parity_atol": abs(eager_bmode - native) <= parity_atol,
                       "parity_atol": parity_atol})
        print(f"[attention] completed exam {index}/{len(test)}", flush=True)
    summary = summarize_dose(scans)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "attn_dose_response.csv", summary)
    write_table(output / "attn_dose_cases.csv", scans)
    write_table(output / "attn_dose_attention_mass.csv", weights)
    write_table(output / "attn_dose_backend_parity.csv", parity)
    write_dose_svg(output / "attn_dose_response.svg", summary)
    mismatches = sum(not row["within_parity_atol"] for row in parity)
    if mismatches:
        print(f"[attention] WARNING: {mismatches}/{len(test)} SDPA/eager cases exceed the "
              f"{parity_atol:g} margin tolerance. Interpret curves relative to their eager gamma=1 baseline.",
              flush=True)
    return {"attention_groups": [list(group) for group in groups],
            "attention_backend_parity_mismatches": mismatches,
            "attention_backend_max_margin_diff": max(r["abs_margin_diff"] for r in parity)}
