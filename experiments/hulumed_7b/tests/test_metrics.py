from metrics import (
    classification_metrics,
    evidence_metrics,
    extract_json_object,
    extract_label,
    report_metrics,
)


def test_classification_metrics_count_invalid_predictions():
    result = classification_metrics(["ACC", "BCA", "MEC"], ["ACC", "INVALID", "MEC"])
    assert result["case_count"] == 3
    assert result["invalid_prediction_count"] == 1
    assert 0 <= result["macro_f1"] <= 1


def test_extract_label_and_json():
    assert extract_label("ACC") == "ACC"
    assert extract_label("The predicted label is Warthin.") == "Warthin"
    assert extract_label("not a valid label") == "INVALID"
    assert extract_json_object('prefix {"tumor_subtype":"PA"} suffix') == {"tumor_subtype": "PA"}


def test_evidence_metrics_exclude_unmentioned_reference_fields():
    refs = [{
        "echo_level": "低回声",
        "boundary": "未提及",
        "shape": "规则",
        "cdfi_flow": {"present": True, "distribution": "未提及", "richness_and_pattern": "少量"},
    }]
    preds = [{
        "echo_level": "低回声",
        "boundary": "边界清晰",
        "shape": "不规则",
        "cdfi_flow": {"present": True, "distribution": "丰富", "richness_and_pattern": "少量"},
    }]
    result = evidence_metrics(refs, preds)
    assert result["field_total"]["echo_level"] == 1
    assert "boundary" not in result["field_total"]
    assert result["micro_field_accuracy"] == 3 / 4


def test_report_metrics_returns_char_rouge_l():
    result = report_metrics(["低回声结节"], ["低回声结节"])
    assert result["char_rouge_l_mean"] == 1.0
