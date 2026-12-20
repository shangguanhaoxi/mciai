"""Fixed candidate metrics for frozen five-subtype diagnostics."""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

FIVE_LABELS = ("ACC", "BCA", "MEC", "PA", "Warthin")


def class_margins(scores):
    """One-v-rest log odds within the candidate set; scores may be raw logits."""
    scores = np.asarray(scores, dtype=np.float64)
    if not scores.ndim or scores.shape[-1] < 2 or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores with two or more candidate columns")
    # Directly reduce the other candidates to avoid cancellation when one wins by a lot.
    margins = [
        scores[..., i] - np.logaddexp.reduce(np.delete(scores, i, axis=-1), axis=-1)
        for i in range(scores.shape[-1])
    ]
    return np.stack(margins, axis=-1)


def class_predictions(scores, labels):
    """Top-score prediction; report exact ties rather than favoring label order."""
    score_matrix = np.asarray(scores, dtype=np.float64)
    labels = tuple(labels)
    if (score_matrix.ndim != 2 or score_matrix.shape[1] != len(labels) or len(labels) < 2
            or len(set(labels)) != len(labels) or not np.isfinite(score_matrix).all()):
        raise ValueError("Candidate prediction shape or labels are invalid")
    maxima = score_matrix == score_matrix.max(axis=1, keepdims=True)
    return np.asarray([labels[int(index)] if count == 1 else "TIE"
                       for index, count in zip(maxima.argmax(axis=1), maxima.sum(axis=1))])


def class_summary(truth, scores, labels):
    """Report equally weighted macro and evaluable one-v-rest classes separately."""
    labels = tuple(labels)
    y = np.asarray(list(truth))
    scores = np.asarray(scores, dtype=np.float64)
    if (not len(y) or y.ndim != 1 or scores.shape != (len(y), len(labels))
            or not set(y) <= set(labels)):
        raise ValueError("Truth must be nonempty and match candidate labels and rows")
    pred = class_predictions(scores, labels)
    margins = class_margins(scores)
    rows = []
    for i, label in enumerate(labels):
        positive = y == label
        support = int(positive.sum())
        neg = len(y) - support
        errors = Counter(pred[positive & (pred != label)])
        # Specify a tie-break solely for this display field, not for predictions.
        confusion = min(errors, key=lambda x: (-errors[x], x)) if errors else None
        rows.append(dict(
            label=label, n_samples=len(y), support=support, negative_support=neg,
            auroc=float(roc_auc_score(positive, margins[:, i])) if support and neg else None,
            recall=float(np.mean(pred[positive] == label)) if support else None,
            mean_margin_positive=float(np.mean(margins[positive, i])) if support else None,
            mean_margin_negative=float(np.mean(margins[~positive, i])) if neg else None,
            most_confused_with=confusion,
            most_confused_count=errors[confusion] if confusion is not None else 0,
            evaluable_classes=int(bool(support and neg)),
        ))

    def macro(key):
        supported = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(supported)) if supported else None

    return rows + [dict(
        label="macro", n_samples=len(y), support=len(y), negative_support=None,
        auroc=macro("auroc"), recall=macro("recall"),
        mean_margin_positive=macro("mean_margin_positive"),
        mean_margin_negative=macro("mean_margin_negative"),
        most_confused_with=None, most_confused_count=None,
        evaluable_classes=sum(r["evaluable_classes"] for r in rows),
    )]
