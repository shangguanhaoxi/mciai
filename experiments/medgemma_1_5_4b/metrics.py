#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared Hulu-Med classification, report, JSON and structured-evidence metrics."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

LABEL_CODES = ["ACC", "BCA", "MEC", "PA", "Warthin"]
INVALID_LABEL = "INVALID"


def extract_label(text: str) -> str:
    value = str(text or "").strip()
    match = re.search(r"(?<![A-Za-z])(ACC|BCA|MEC|PA|Warthin)(?![A-Za-z])", value, flags=re.IGNORECASE)
    if not match:
        return INVALID_LABEL
    candidate = match.group(1)
    for label in LABEL_CODES:
        if candidate.lower() == label.lower():
            return label
    return INVALID_LABEL


def extract_json_object(text: str) -> dict[str, Any] | None:
    value = str(text or "").strip()
    fence = chr(96) * 3
    value = re.sub(r"^" + fence + r"(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*" + fence + r"$", "", value)
    start = value.find("{")
    if start < 0:
        return None
    try:
        # Parse the first complete object, ignoring any trailing commentary.
        # Do not repair malformed JSON or recover a later nested dictionary.
        parsed, _ = json.JSONDecoder().raw_decode(value[start:])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def rouge_l_char(reference: str, prediction: str) -> float:
    ref = re.sub(r"\s+", "", str(reference or ""))
    pred = re.sub(r"\s+", "", str(prediction or ""))
    if not ref or not pred:
        return 0.0
    previous = [0] * (len(pred) + 1)
    for char in ref:
        current = [0]
        for index, pred_char in enumerate(pred, start=1):
            current.append(
                previous[index - 1] + 1
                if char == pred_char
                else max(previous[index], current[-1])
            )
        previous = current
    lcs = previous[-1]
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def classification_metrics(
    y_true: list[str],
    y_pred: list[str],
) -> dict[str, Any]:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and have equal length.")
    matrix_labels = LABEL_CODES + [INVALID_LABEL]
    report = classification_report(
        y_true,
        y_pred,
        labels=LABEL_CODES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=matrix_labels)
    valid_pairs = [
        (true, pred)
        for true, pred in zip(y_true, y_pred)
        if pred in LABEL_CODES
    ]
    malignant = {"ACC", "MEC"}
    binary_true = [int(true in malignant) for true, _ in valid_pairs]
    binary_pred = [int(pred in malignant) for _, pred in valid_pairs]
    if binary_true:
        tn, fp, fn, tp = confusion_matrix(binary_true, binary_pred, labels=[0, 1]).ravel()
        sensitivity = float(tp / (tp + fn)) if tp + fn else None
        specificity = float(tn / (tn + fp)) if tn + fp else None
    else:
        sensitivity = specificity = None

    return {
        "case_count": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABEL_CODES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABEL_CODES, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "invalid_prediction_count": int(sum(label == INVALID_LABEL for label in y_pred)),
        "labels": matrix_labels,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "malignancy_binary": {
            "valid_prediction_count": len(valid_pairs),
            "malignant_recall_sensitivity": sensitivity,
            "specificity": specificity,
            "benign_labels": ["PA", "Warthin", "BCA"],
            "malignant_labels": ["MEC", "ACC"],
            "note": "Binary metrics are computed on valid five-class predictions only.",
        },
    }


def flatten_evidence(payload: dict[str, Any] | None) -> dict[str, Any]:
    payload = payload or {}
    cdfi = payload.get("cdfi_flow") or {}
    return {
        "echo_level": payload.get("echo_level"),
        "boundary": payload.get("boundary"),
        "shape": payload.get("shape"),
        "internal_homogeneity": payload.get("internal_homogeneity"),
        "cystic_anechoic": payload.get("cystic_anechoic"),
        "calcification_hyperechoic": payload.get("calcification_hyperechoic"),
        "posterior_echo": payload.get("posterior_echo"),
        "cdfi_flow.present": cdfi.get("present"),
        "cdfi_flow.distribution": cdfi.get("distribution"),
        "cdfi_flow.richness_and_pattern": cdfi.get("richness_and_pattern"),
    }


def _equal_json(left: Any, right: Any) -> bool:
    return json.dumps(left, ensure_ascii=False, sort_keys=True) == json.dumps(
        right, ensure_ascii=False, sort_keys=True
    )


def evidence_metrics(
    references: list[dict[str, Any]],
    predictions: list[dict[str, Any] | None],
) -> dict[str, Any]:
    if len(references) != len(predictions):
        raise ValueError("Evidence references and predictions must have equal length.")

    correct: dict[str, int] = {}
    total: dict[str, int] = {}
    parsed_count = 0
    exact_count = 0
    eligible_case_count = 0

    for reference, prediction in zip(references, predictions):
        reference_flat = flatten_evidence(reference)
        prediction_flat = flatten_evidence(prediction)
        if isinstance(prediction, dict):
            parsed_count += 1

        observed = {
            key: value
            for key, value in reference_flat.items()
            if value is not None and not (isinstance(value, str) and value.strip() == "未提及")
        }
        if not observed:
            continue
        eligible_case_count += 1
        case_exact = True
        for key, value in observed.items():
            total[key] = total.get(key, 0) + 1
            is_correct = isinstance(prediction, dict) and key in prediction_flat and _equal_json(
                prediction_flat[key], value
            )
            if is_correct:
                correct[key] = correct.get(key, 0) + 1
            else:
                case_exact = False
        if case_exact:
            exact_count += 1

    field_accuracy = {
        key: (correct.get(key, 0) / count if count else None)
        for key, count in sorted(total.items())
    }
    total_fields = sum(total.values())
    total_correct = sum(correct.values())
    exact_rate = exact_count / eligible_case_count if eligible_case_count else None
    parse_rate = parsed_count / len(references) if references else None
    note = "Reference fields equal to 未提及 or null are excluded from field-level denominators."
    return {
        # Names aligned with the completed EchoVLM evaluator.
        "parsed_count": parsed_count,
        "exact_match_count": exact_count,
        "exact_match_rate": exact_rate,
        "exact_match_case_denominator": eligible_case_count,
        "field_accuracy": field_accuracy,
        "field_denominator": total,
        "note": note,
        # Additional explicit aliases for auditability.
        "parsed_evidence_count": parsed_count,
        "evidence_parse_rate": parse_rate,
        "eligible_case_count": eligible_case_count,
        "field_correct": correct,
        "field_total": total,
        "micro_field_accuracy": total_correct / total_fields if total_fields else None,
        "case_exact_match": exact_rate,
        "case_exact_match_count": exact_count,
        "missing_reference_semantics": note,
    }


def report_metrics(
    references: list[str],
    predictions: list[str],
) -> dict[str, Any]:
    if len(references) != len(predictions):
        raise ValueError("Report references and predictions must have equal length.")
    scores = [rouge_l_char(ref, pred) for ref, pred in zip(references, predictions)]
    return {
        "case_count": len(scores),
        "char_rouge_l_mean": float(np.mean(scores)) if scores else None,
        "char_rouge_l_median": float(np.median(scores)) if scores else None,
        "char_rouge_l_per_case": scores,
    }
