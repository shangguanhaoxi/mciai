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


def run_activation_patching(runtime, cases, *, clean_by_case=None,
                            source_layer=PATCH_SOURCE_LAYER, layers=PATCH_LAYERS,
                            lambdas=PATCH_LAMBDAS):
    """Use same-case clean L12 states; no labels enter the model inputs."""
    cases = [case for case in cases if case.target]
    layers, lambdas = tuple(layers), tuple(lambdas)
    if ({case.subtype for case in cases} != {"BCA", "PA"}
            or len({case.case_id for case in cases}) != len(cases)):
        raise ValueError("Need unique held-out parotid cases from both classes")
    if (not layers or len(set(layers)) != len(layers)
            or not 1 <= source_layer < min(layers) <= max(layers) <= len(runtime.layers)):
        raise ValueError("Require valid, unique destination blocks after the source")
    if not lambdas or len(set(lambdas)) != len(lambdas) or 0.0 not in lambdas:
        raise ValueError("Use unique patch weights and include the no-patch control")
    if any(not 0 <= weight <= 1 for weight in lambdas):
        raise ValueError("Patch weights must be in [0, 1]")

    case_rows = []
    panels = defaultdict(list)
    for case in cases:
        if clean_by_case is None:
            clean = runtime.run_case(case, capture=True)
        else:
            clean = clean_by_case[case.case_id]
        clean_margin = _finite_margin(clean)
        states = np.asarray(clean.states)
        if states.ndim != 2 or states.shape[0] < source_layer:
            raise ValueError("Clean states do not include the requested source block")
        source = states[source_layer - 1]
        if not np.isfinite(source).all():
            raise ValueError("Non-finite clean residual state")
        for layer in layers:
            for weight in lambdas:
                if weight == 0:
                    result, margin = clean, clean_margin
                else:
                    hook = make_residual_patch(source, layer, weight)
                    result = runtime.run_case(case, intervention=hook, capture=False)
                    margin = _finite_margin(result)
                row = dict(case_id=case.case_id, patient_id=case.patient_id,
                           truth=case.subtype, source_layer=source_layer, target_layer=layer,
                           patch_site="post_block_decision_token", patch_source="same_case_clean",
                           weight=weight, bca_logprob=float(result.scores[0]),
                           pa_logprob=float(result.scores[1]), margin=margin,
                           clean_margin=clean_margin, delta_margin=margin - clean_margin)
                case_rows.append(row)
                panels[layer, weight].append(row)
    summary_rows = []
    for (layer, weight), rows in panels.items():
        y = np.array([row["truth"] == "BCA" for row in rows], dtype=bool)
        margins = np.array([row["margin"] for row in rows])
        clean = np.array([row["clean_margin"] for row in rows])
        auroc = float(roc_auc_score(y, margins))
        clean_auroc = float(roc_auc_score(y, clean))
        delta = margins - clean
        summary_rows.append(dict(
            source_layer=source_layer, target_layer=layer, weight=weight,
            model_input="checkpoint_native", patch_site="post_block_decision_token",
            patch_source="same_case_clean", cases=len(rows),
            patients=len({row["patient_id"] for row in rows}),
            bca=int(y.sum()), pa=int((~y).sum()), endpoint_auroc=auroc,
            clean_auroc=clean_auroc, delta_auroc=auroc - clean_auroc,
            mean_bca_margin=float(margins[y].mean()), mean_pa_margin=float(margins[~y].mean()),
            mean_bca_delta=float(delta[y].mean()), mean_pa_delta=float(delta[~y].mean()),
        ))
    return case_rows, summary_rows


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


def read_sign_annotations(annotation_path, heldout_case_ids):
    """Read only a clinician-reviewed CSV, never a report-derived label."""
    heldout_case_ids = set(heldout_case_ids)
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
            if (row["split"].strip() != "test" or case_id not in heldout_case_ids
                    or (case_id, sign) in seen or sign not in SIGNS):
                raise ValueError(f"Expected a unique held-out case/sign in row {line}")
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
            annotations.append(Annotation(case_id, sign, value))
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


def run_objective_signs(runtime, cases, annotation_path, *, image_loader=load_sign_image):
    """Assess one relevant saved frame per question; counterbalance answer positions."""
    cases = list(cases)
    by_case = {case.case_id: case for case in cases}
    if len(by_case) != len(cases):
        raise ValueError("Duplicate case ID in held-out inputs")
    annotations = read_sign_annotations(annotation_path, by_case)
    rows, panels = [], defaultdict(list)
    for annotation in annotations:
        case = by_case[annotation.case_id]
        sign = SIGNS[annotation.sign]
        row = dict(case_id=case.case_id, patient_id=case.patient_id, sign=annotation.sign,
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
        panels[annotation.sign].append(row)
    summary = []
    for sign, group in panels.items():
        observed = [row for row in group if row["status"] == "scored"]
        truth = [row["truth"] for row in observed]
        margins = [row["yes_margin"] for row in observed]
        correct = sum(row["truth"] == row["prediction"] for row in observed)
        summary.append(dict(
            sign=sign, modality=SIGNS[sign].modality, reviewed=len(group),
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
