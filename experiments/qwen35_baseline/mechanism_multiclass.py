"""Train-only external probes and stratified five-class diagnostic exports."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mechanism_core import ANCHORS
from mechanism_metrics import class_margins, class_predictions, class_summary
from run_llm_probe import write_table


C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


def fit_multiclass_heads(cases, states, labels, seed):
    """Fit one fixed-order multinomial probe per layer; select C on train only."""
    mapping = {label: i for i, label in enumerate(labels)}
    y = np.asarray([mapping[c.subtype] for c in cases], dtype=np.int64)
    groups = np.asarray([c.patient_id for c in cases])
    if set(y) != set(range(len(labels))):
        missing = [label for i, label in enumerate(labels) if i not in y]
        raise ValueError(f"Training split lacks five-class probe labels: {', '.join(missing)}")
    if states.ndim != 3 or states.shape[:2] != (len(cases), 32) or not np.isfinite(states).all():
        raise ValueError("Expected aligned finite train example × 32-layer states")

    def pipeline(c):
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, solver="lbfgs", max_iter=1000,
                                                                   class_weight="balanced", random_state=seed))

    chosen_c, n_folds = 1.0, 0  # Fixed in advance when grouped CV support is insufficient.
    max_folds = min(5, *(len(set(groups[y == i])) for i in range(len(labels))))
    for n in range(max_folds, 1, -1):
        split = list(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(states[:, 11], y, groups))
        if all(len(np.unique(y[a])) == len(np.unique(y[b])) == len(labels) for a, b in split):
            search = GridSearchCV(pipeline(1.0), {"logisticregression__C": C_GRID}, scoring="roc_auc_ovr",
                                  cv=split, error_score="raise", refit=False)
            search.fit(states[:, 11], y)
            chosen_c, n_folds = float(search.best_params_["logisticregression__C"]), n
            break
    heads = [pipeline(chosen_c).fit(states[:, i], y) for i in range(32)]
    if any(list(head.classes_) != list(range(len(labels))) for head in heads):
        raise RuntimeError("External probe class ordering disagrees with the candidate vector")
    return heads, chosen_c, n_folds


def probe_log_probs(head, states):
    # Stable even when a frozen L12 head is moved to a very different layer.
    logits = np.asarray(head.decision_function(states), dtype=np.float64)
    if logits.ndim != 2 or not np.isfinite(logits).all():
        raise ValueError("Multiclass external probe returned non-finite or malformed logits")
    return logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)


def subgroup_masks(cases):
    gland = np.array([c.gland for c in cases])
    yield "all", np.ones(len(cases), dtype=bool)
    for code in sorted(set(gland)):
        yield str(code), gland == code


def deltas(a, b):
    return a - b if a is not None and b is not None else None


def case_keys(case, split_by_case, **more):
    return dict(case_id=case.case_id, patient_id=case.patient_id, truth=case.subtype, gland=case.gland,
                split=split_by_case[case.case_id], **more)


def lens_scores(results, atol):
    if any(r.lens_scores is None or r.native_scores is None or not np.isfinite(r.lens_scores).all()
           for r in results):
        raise ValueError("Missing or invalid native Logit Lens scores")
    lens = np.stack([r.lens_scores for r in results]).transpose(1, 0, 2)
    native = np.array([r.native_scores for r in results])
    if lens.shape[0] != 32 or lens[-1].shape != native.shape:
        raise ValueError("Unexpected native Logit Lens dimensions")
    parity = np.abs(lens[-1] - native)
    if not np.isfinite(parity).all() or parity.max() > atol:
        raise RuntimeError(f"L32 FP32 vs native per-candidate parity exceeds {atol:g}: "
                           f"largest absolute difference is {parity.max():.6g}")
    return lens, native, float(parity.max())


def export_multiclass_lens(out, cases, results, states, heads, labels, split, split_by_case, atol, curve):
    lens, native, parity_max = lens_scores(results, atol)
    ext = np.stack([probe_log_probs(head, states[:, i]) for i, head in enumerate(heads)])
    truths = np.array([c.subtype for c in cases])
    lens_margin, ext_margin = class_margins(lens), class_margins(ext)
    native_margin = class_margins(native)
    aggregate, individual = [], []
    for i in range(32):
        for gland, selected in subgroup_masks(cases):
            ll = class_summary(truths[selected], lens[i, selected], labels)
            ep = {r["label"]: r for r in class_summary(truths[selected], ext[i, selected], labels)}
            for lin in ll:
                lab = lin["label"]
                row = dict(split=split, gland=gland, layer=i + 1, full_attention=i + 1 in ANCHORS,
                           label=lab, support=lin["support"], negative_support=lin["negative_support"],
                           n_samples=lin["n_samples"])
                for key in ("auroc", "recall", "mean_margin_positive", "mean_margin_negative",
                            "most_confused_with", "most_confused_count", "evaluable_classes"):
                    row[f"lens_{key}"] = lin[key]
                    row[f"external_{key}"] = ep[lab][key]
                row["external_minus_lens_auroc"] = deltas(ep[lab]["auroc"], lin["auroc"])
                aggregate.append(row)
        lens_pred, ext_pred = class_predictions(lens[i], labels), class_predictions(ext[i], labels)
        for j, c in enumerate(cases):
            for k, lab in enumerate(labels):
                individual.append(case_keys(c, split_by_case, layer=i + 1, label=lab,
                                            lens_logprob=lens[i, j, k], lens_ovr_margin=lens_margin[i, j, k],
                                            external_logprob=ext[i, j, k], external_ovr_margin=ext_margin[i, j, k],
                                            native_logprob=native[j, k] if i == 31 else "",
                                            native_ovr_margin=native_margin[j, k] if i == 31 else "",
                                            lens_prediction=lens_pred[j], external_prediction=ext_pred[j]))
    write_table(out / "logit_lens_layers.csv", aggregate)
    write_table(out / "logit_lens_cases.csv", individual)
    macro = [r for r in aggregate if r["gland"] == "all" and r["label"] == "macro"]
    styles = (("lens_auroc", "Native Logit Lens", "#a21caf"), ("external_auroc", "External linear probe", "#1d4ed8"))
    curve(out / "logit_lens_layers.svg", "Five classes: macro one-vs-rest AUROC", macro, styles)
    for label in labels:
        rows = [r for r in aggregate if r["gland"] == "all" and r["label"] == label]
        curve(out / f"logit_lens_{label}.svg", f"{label} vs rest: Logit Lens vs external probe", rows, styles)
    return {"native_l32_max_abs_candidate_score_difference": parity_max, "native_parity_atol": atol,
            "l32_lens_macro_auroc": macro[-1]["lens_auroc"],
            "native_endpoint_metrics": class_summary(truths, native, labels)}


def raw_directions(head):
    """Class-v-rest-average linear directions, in unstandardized coordinates."""
    scaler = head.named_steps["standardscaler"]
    w = head.named_steps["logisticregression"].coef_.astype(np.float64) / scaler.scale_
    return (w * len(w) - w.sum(axis=0)) / (len(w) - 1)


def safe_cosine(a, b):
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / norm) if norm else None


def export_multiclass_transfer(out, cases, states, heads, labels, split, split_by_case, curve):
    frozen = heads[11]
    reference = raw_directions(frozen)
    truths = np.array([c.subtype for c in cases])
    rows, individual = [], []
    for i in range(11, 32):
        scores = probe_log_probs(frozen, states[:, i])
        margins = class_margins(scores)
        direction = raw_directions(heads[i])
        for gland, selected in subgroup_masks(cases):
            stats = class_summary(truths[selected], scores[selected], labels)
            for stat in stats:
                k = labels.index(stat["label"]) if stat["label"] != "macro" else None
                col = margins[selected, k] if k is not None else None
                rows.append(dict(split=split, gland=gland, layer=i + 1, full_attention=i + 1 in ANCHORS,
                                 label=stat["label"], support=stat["support"], negative_support=stat["negative_support"],
                                 n_samples=stat["n_samples"],
                                 frozen_l12_auroc=stat["auroc"], frozen_l12_recall=stat["recall"],
                                 mean_margin_positive=stat["mean_margin_positive"],
                                 mean_margin_negative=stat["mean_margin_negative"],
                                 mean_margin_gap=deltas(stat["mean_margin_positive"], stat["mean_margin_negative"]),
                                 score_variance=float(np.var(col)) if col is not None else None,
                                 score_std=float(np.std(col)) if col is not None else None,
                                 most_confused_with=stat["most_confused_with"], most_confused_count=stat["most_confused_count"],
                                 evaluable_classes=stat["evaluable_classes"],
                                 raw_space_cosine=safe_cosine(reference[k], direction[k]) if k is not None else None))
        prediction = class_predictions(scores, labels)
        for j, c in enumerate(cases):
            for k, lab in enumerate(labels):
                individual.append(case_keys(c, split_by_case, layer=i + 1, label=lab,
                                            frozen_l12_logprob=scores[j, k], frozen_l12_ovr_margin=margins[j, k],
                                            frozen_l12_prediction=prediction[j]))
    write_table(out / "cross_layer_transfer.csv", rows)
    write_table(out / "cross_layer_transfer_cases.csv", individual)
    macro = [r for r in rows if r["gland"] == "all" and r["label"] == "macro"]
    curve(out / "cross_layer_transfer.svg", "Five classes: frozen L12 macro one-vs-rest AUROC", macro,
          (("frozen_l12_auroc", "Frozen L12 probe", "#1d4ed8"),))
