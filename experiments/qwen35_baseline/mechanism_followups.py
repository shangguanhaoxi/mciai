"""Frozen-model residual interventions (2B) and image-only sign checks (4B)."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

PATCH_LAMBDAS = (0.0, 0.2, 0.5, 0.8, 1.0)
PATCH_LAYERS = (24, 28, 32)
PATCH_SOURCE_LAYER = 12
OBJECTIVE_COLUMNS = ("case_id", "split", "sign", "human_verified", "visibility", "label")


def _finite_margin(result):
    value = float(result.margin)
    if not math.isfinite(value):
        raise ValueError("Non-finite candidate margin")
    return value


def make_residual_patch(source_state, destination_layer, weight):
    """Replace only the shared decision-token output of one decoder block."""
    if not 0.0 <= weight <= 1.0 or destination_layer < 1:
        raise ValueError("Invalid interpolation weight or decoder layer")
    source_state = np.asarray(source_state, dtype=np.float32)
    if source_state.ndim != 1 or not np.isfinite(source_state).all():
        raise ValueError("Patch source must be a finite one-dimensional residual state")

    @contextmanager
    def intervention(runtime, batch, positions, modality_masks):
        del modality_masks
        if len(runtime.layers) < destination_layer:
            raise ValueError("Patch destination exceeds decoder depth")
        if (len(positions) != batch["input_ids"].shape[0]
                or any(not row for row in positions)
                or len({row[0] for row in positions}) != 1):
            raise ValueError("Candidate rows must share one decision-token index")
        position = positions[0][0]
        if not 0 <= position < batch["input_ids"].shape[1]:
            raise ValueError("Decision-token index is outside the prompt")
        if weight == 0.0:
            yield
            return
        called = False

        def patch(_layer, _inputs, output):
            nonlocal called
            is_sequence = isinstance(output, (tuple, list))
            hidden = output[0] if is_sequence else output
            if (hidden.ndim != 3 or hidden.shape[0] != len(positions)
                    or position >= hidden.shape[1] or source_state.size != hidden.shape[-1]):
                raise ValueError("Unexpected residual stream shape")
            source = runtime.torch.as_tensor(source_state, device=hidden.device,
                                             dtype=runtime.torch.float32)
            replacement = hidden.clone()
            replacement[:, position, :] = (
                (1.0 - weight) * hidden[:, position, :].float() + weight * source
            ).to(hidden.dtype)
            called = True
            if isinstance(output, tuple):
                return (replacement, *output[1:])
            if isinstance(output, list):
                return [replacement, *output[1:]]
            return replacement

        handle = runtime.layers[destination_layer - 1].register_forward_hook(patch)
        try:
            yield
            if not called:
                raise RuntimeError("Decoder patch hook did not run")
        finally:
            handle.remove()

    return intervention


PAIR_LABELS = ("BCA", "PA")
HOLDOUT_SPLITS = ("validation", "test")
POOLED_SPLIT = "pooled_exploratory"


def _candidate_scores(result, labels):
    scores = np.asarray(result.scores, dtype=np.float64)
    if scores.shape != (len(labels),) or not np.isfinite(scores).all():
        raise ValueError("Unexpected or non-finite candidate scores")
    return scores


def _auc(truth, values):
    return float(roc_auc_score(truth, values)) if len(set(truth)) == 2 else None


def _mean(values):
    return float(values.mean()) if values.size else None


def summarize_activation_rows(rows, labels, *, split):
    """Aggregate already computed margins; pooling does not call the model."""
    labels = tuple(labels)
    if split not in (*HOLDOUT_SPLITS, POOLED_SPLIT):
        raise ValueError("Invalid summary split")
    rows = list(rows)
    original_splits = {row["split"] for row in rows}
    if (split == POOLED_SPLIT and not original_splits <= set(HOLDOUT_SPLITS)
            or split != POOLED_SPLIT and original_splits - {split}):
        raise ValueError("Activation rows do not match the selected split")
    if split == POOLED_SPLIT:
        split_by_patient = {}
        for row in rows:
            original = split_by_patient.setdefault(row["patient_id"], row["split"])
            if original != row["split"]:
                raise ValueError("One patient cannot enter multiple holdout splits")
    panels = defaultdict(list)
    for row in rows:
        panels[row["source_layer"], row["target_layer"], row["weight"]].append(row)
    summary_rows = []
    for (source_layer, layer, weight), panel in panels.items():
        if len({row["case_id"] for row in panel}) != len(panel):
            raise ValueError("Duplicate case ID within an activation panel")
        common = dict(
            split=split, source_layer=source_layer, target_layer=layer, weight=weight,
            model_input="checkpoint_native", patch_site="post_block_decision_token",
            patch_source="same_case_clean", cases=len(panel),
            patients=len({row["patient_id"] for row in panel}),
        )
        if labels == PAIR_LABELS:
            truth = np.array([row["truth"] == "BCA" for row in panel], dtype=bool)
            margins = np.array([row["margin"] for row in panel])
            clean = np.array([row["clean_margin"] for row in panel])
            auroc, clean_auroc = _auc(truth, margins), _auc(truth, clean)
            delta = margins - clean
            summary_rows.append(dict(
                **common, bca=int(truth.sum()), pa=int((~truth).sum()),
                endpoint_auroc=auroc, clean_auroc=clean_auroc,
                delta_auroc=auroc - clean_auroc if auroc is not None else None,
                mean_bca_margin=_mean(margins[truth]), mean_pa_margin=_mean(margins[~truth]),
                mean_bca_delta=_mean(delta[truth]), mean_pa_delta=_mean(delta[~truth]),
            ))
        else:
            from mechanism_metrics import class_summary

            truth = [row["truth"] for row in panel]
            keys = [f"{label.lower()}_logprob" for label in labels]
            scores = np.array([[row[key] for key in keys] for row in panel])
            clean_scores = np.array([[row[f"clean_{key}"] for key in keys] for row in panel])
            computed = class_summary(truth, scores, labels)
            clean = class_summary(truth, clean_scores, labels)
            for after, before in zip(computed, clean, strict=True):
                # Same truth and label order guarantee corresponding metric rows.
                row = dict(common)
                row.update(after)
                for key in ("auroc", "recall", "mean_margin_positive", "mean_margin_negative"):
                    value, old = after[key], before[key]
                    row[f"clean_{key}"] = old
                    row[f"delta_{key}"] = value - old if value is not None and old is not None else None
                summary_rows.append(row)
    return summary_rows


def run_activation_patching(runtime, cases, *, clean_by_case=None, labels=None, split="test",
                            source_layer=PATCH_SOURCE_LAYER, layers=PATCH_LAYERS,
                            lambdas=PATCH_LAMBDAS):
    """Use same-case clean L12 states; no labels enter the model inputs."""
    runtime_labels = tuple(getattr(runtime, "candidates", PAIR_LABELS))
    labels = tuple(labels if labels is not None else runtime_labels)
    if labels != runtime_labels and hasattr(runtime, "candidates"):
        raise ValueError("Requested labels do not match runtime candidate order")
    if split not in HOLDOUT_SPLITS:
        raise ValueError("Activation patching requires validation or test")
    if labels == PAIR_LABELS:
        cases = [case for case in cases if case.target]
    else:
        from mechanism_metrics import FIVE_LABELS, class_margins, class_predictions

        if labels != tuple(FIVE_LABELS):
            raise ValueError("Use the canonical five-label order")
        cases = list(cases)
    if (not cases or any(case.subtype not in labels for case in cases)
            or len({case.case_id for case in cases}) != len(cases)):
        raise ValueError("Need nonempty held-out cases with unique IDs and valid labels")
    layers, lambdas = tuple(layers), tuple(lambdas)
    if (not layers or len(set(layers)) != len(layers)
            or not 1 <= source_layer < min(layers) <= max(layers) <= len(runtime.layers)):
        raise ValueError("Require valid, unique destination blocks after the source")
    if not lambdas or len(set(lambdas)) != len(lambdas) or 0.0 not in lambdas:
        raise ValueError("Use unique patch weights and include the no-patch control")
    if any(not 0 <= weight <= 1 for weight in lambdas):
        raise ValueError("Patch weights must be in [0, 1]")

    case_rows = []
    for case in cases:
        if clean_by_case is None:
            clean = runtime.run_case(case, capture=True)
        else:
            clean = clean_by_case[case.case_id]
        clean_scores = _candidate_scores(clean, labels)
        if labels != PAIR_LABELS:
            clean_margins = class_margins(clean_scores)
            clean_prediction = str(class_predictions(clean_scores[None], labels)[0])
        states = np.asarray(clean.states)
        if states.ndim != 2 or states.shape[0] < source_layer:
            raise ValueError("Clean states do not include the requested source block")
        source = states[source_layer - 1]
        if not np.isfinite(source).all():
            raise ValueError("Non-finite clean residual state")
        for layer in layers:
            for weight in lambdas:
                if weight == 0:
                    scores = clean_scores
                else:
                    hook = make_residual_patch(source, layer, weight)
                    result = runtime.run_case(case, intervention=hook, capture=False)
                    scores = _candidate_scores(result, labels)
                row = dict(case_id=case.case_id, patient_id=case.patient_id, split=split,
                           gland=case.gland, truth=case.subtype, source_layer=source_layer,
                           target_layer=layer, patch_site="post_block_decision_token",
                           patch_source="same_case_clean", weight=weight)
                if labels == PAIR_LABELS:
                    margin = float(scores[0] - scores[1])
                    clean_margin = float(clean_scores[0] - clean_scores[1])
                    row.update(bca_logprob=float(scores[0]), pa_logprob=float(scores[1]),
                               margin=margin, clean_margin=clean_margin,
                               delta_margin=margin - clean_margin)
                else:
                    margins = class_margins(scores)
                    row.update(prediction=str(class_predictions(scores[None], labels)[0]),
                               clean_prediction=clean_prediction)
                    for k, label in enumerate(labels):
                        prefix = label.lower()
                        row.update({f"{prefix}_logprob": float(scores[k]),
                                    f"clean_{prefix}_logprob": float(clean_scores[k]),
                                    f"{prefix}_ovr_margin": float(margins[k]),
                                    f"clean_{prefix}_ovr_margin": float(clean_margins[k]),
                                    f"delta_{prefix}_ovr_margin": float(margins[k] - clean_margins[k])})
                case_rows.append(row)
    return case_rows, summarize_activation_rows(case_rows, labels, split=split)


@dataclass(frozen=True)
class Sign:
    modality: str
    question: str


SIGNS = {
    "microcyst_or_cleft": Sign("bmode", "当前图像的病灶内是否可见微囊或裂隙？"),
    "margin_clear": Sign("bmode", "当前图像中病灶边界是否清晰？"),
    "echo_homogeneous": Sign("bmode", "当前图像中病灶内部的回声是否均匀？"),
    "color_flow_present": Sign("cdfi", "当前彩色多普勒图像的病灶内是否可见彩色血流信号？"),
}


@dataclass(frozen=True)
class Annotation:
    case_id: str
    sign: str
    label: int | None  # None = not assessable from this saved frame.
    split: str = "test"


def read_sign_annotations(annotation_path, heldout_case_ids, *, split_by_case=None):
    """Read clinician-reviewed labels and match CSV splits to the frozen holdout map."""
    heldout_case_ids = set(heldout_case_ids)
    splits = (dict.fromkeys(heldout_case_ids, "test") if split_by_case is None
              else dict(split_by_case))
    if (set(splits) != heldout_case_ids
            or any(split not in HOLDOUT_SPLITS for split in splits.values())):
        raise ValueError("Expected a complete validation/test mapping for held-out cases")
    annotations, seen = [], set()
    with Path(annotation_path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(OBJECTIVE_COLUMNS) <= set(reader.fieldnames or ()):
            raise ValueError("Annotation CSV requires: " + ", ".join(OBJECTIVE_COLUMNS))
        for line, row in enumerate(reader, start=2):
            if any(row.get(key) is None for key in OBJECTIVE_COLUMNS):
                raise ValueError(f"Malformed annotation in row {line}")
            case_id = row["case_id"].strip()
            sign = row["sign"].strip()
            split = row["split"].strip()
            if (case_id not in heldout_case_ids or split != splits[case_id]
                    or (case_id, sign) in seen or sign not in SIGNS):
                raise ValueError(f"Expected a unique held-out case/sign with matching split in row {line}")
            if row["human_verified"].strip().lower() not in {"true", "1", "yes"}:
                raise ValueError(f"Annotation row {line} is not human-verified")
            label = row["label"].strip()
            visibility = row["visibility"].strip()
            if visibility == "assessable" and label in {"0", "1"}:
                value = int(label)
            elif visibility == "not_assessable" and not label:
                value = None
            else:
                raise ValueError(f"Invalid visibility or label in annotation row {line}")
            annotations.append(Annotation(case_id, sign, value, split))
            seen.add((case_id, sign))
    if not annotations:
        raise ValueError("No human-reviewed annotations in input")
    return annotations


def sign_messages(image, sign, *, yes_is_a):
    option_text = "A=是，B=否。" if yes_is_a else "A=否，B=是。"
    return [
        {"role": "system", "content": "只判断图中可见的征象。只回答一个字母 A 或 B。"},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": sign.question + "\n" + option_text},
        ]},
    ]


def load_sign_image(case, modality):
    if modality == "bmode":
        from dual_image_io import load_bmode
        return load_bmode({"case_id": case.case_id, "image_path": case.cdfi,
                           "volume_path": case.bmode})
    from PIL import Image
    with Image.open(case.cdfi) as raw:
        return raw.convert("RGB")


def run_objective_signs(runtime, cases, annotation_path, *, image_loader=load_sign_image,
                        split_by_case=None, selected_splits=None, pooled=False):
    """Counterbalance positions; audit all annotations before filtering selected holdouts.

    A nonselected annotation is ignored only if it matches a known holdout's
    actual origin in split_by_case and meets all annotation requirements.
    """
    cases = list(cases)
    by_case = {case.case_id: case for case in cases}
    if len(by_case) != len(cases):
        raise ValueError("Duplicate case ID in held-out inputs")
    annotations = read_sign_annotations(annotation_path, by_case, split_by_case=split_by_case)
    if split_by_case is not None:
        patient_splits = {}
        for case in cases:
            split = split_by_case[case.case_id]
            if patient_splits.setdefault(case.patient_id, split) != split:
                raise ValueError("One patient cannot enter multiple holdout splits")
    if selected_splits is not None:
        wanted = {selected_splits} if isinstance(selected_splits, str) else set(selected_splits)
        if not wanted or not wanted <= set(HOLDOUT_SPLITS):
            raise ValueError("Invalid selection of holdout splits for objective annotations")
        annotations = [annotation for annotation in annotations if annotation.split in wanted]
        if not annotations:
            raise ValueError("No human-reviewed annotations for requested holdout selection")
    rows, panels = [], defaultdict(list)
    for annotation in annotations:
        case = by_case[annotation.case_id]
        sign = SIGNS[annotation.sign]
        row = dict(case_id=case.case_id, patient_id=case.patient_id, split=annotation.split,
                   sign=annotation.sign,
                   modality=sign.modality, visibility="assessable" if annotation.label is not None
                   else "not_assessable", truth=annotation.label, yes_margin_a=None,
                   yes_margin_b=None, yes_margin=None, prediction=None)
        supported = getattr(runtime, "protocol", None) != "single" or sign.modality == "cdfi"
        row["status"] = ("not_supported_by_checkpoint" if not supported else
                         "not_assessable" if annotation.label is None else "scored")
        if row["status"] == "scored":
            image = image_loader(case, sign.modality)
            a = runtime.run_messages(sign_messages(image, sign, yes_is_a=True), ("A", "B"),
                                     modalities=(sign.modality,))
            b = runtime.run_messages(sign_messages(image, sign, yes_is_a=False), ("A", "B"),
                                     modalities=(sign.modality,))
            a_margin, b_margin = _finite_margin(a), -_finite_margin(b)
            margin = (a_margin + b_margin) / 2.0
            row.update(yes_margin_a=a_margin, yes_margin_b=b_margin, yes_margin=margin,
                       prediction=(1 if margin > 0 else 0) if margin != 0 else "TIE")
        rows.append(row)
        panels[annotation.split, annotation.sign].append(row)
        if pooled:
            panels[POOLED_SPLIT, annotation.sign].append(row)
    summary = []
    for (split, sign), group in panels.items():
        observed = [row for row in group if row["status"] == "scored"]
        truth = [row["truth"] for row in observed]
        margins = [row["yes_margin"] for row in observed]
        correct = sum(row["truth"] == row["prediction"] for row in observed)
        summary.append(dict(
            split=split, sign=sign, modality=SIGNS[sign].modality, reviewed=len(group),
            assessable=sum(row["truth"] is not None for row in group),
            not_assessable=sum(row["truth"] is None for row in group),
            unsupported=sum(row["status"] == "not_supported_by_checkpoint" for row in group),
            scored=len(observed),
            patients=len({row["patient_id"] for row in observed}),
            positive=sum(truth), negative=len(observed) - sum(truth),
            correct=correct, ties=sum(row["prediction"] == "TIE" for row in observed),
            accuracy=correct / len(observed) if observed else None,
            auroc=float(roc_auc_score(truth, margins)) if len(set(truth)) == 2 else None,
        ))
    return rows, summary
