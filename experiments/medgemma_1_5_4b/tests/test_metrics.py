from metrics import classification_metrics, evidence_metrics, extract_json_object, extract_label


def test_classification_metrics_cover_all_five_classes():
    result = classification_metrics(
        ["ACC", "BCA", "MEC", "PA", "Warthin"],
        ["ACC", "PA", "MEC", "PA", "Warthin"],
    )
    assert result["case_count"] == 5
    assert 0.0 <= result["accuracy"] <= 1.0
    assert len(result["confusion_matrix"]) == 6
    assert result["labels"][-1] == "INVALID"


def test_json_and_label_parsing():
    payload = extract_json_object('prefix {"tumor_subtype":"PA"} suffix')
    assert payload["tumor_subtype"] == "PA"
    assert extract_label(payload["tumor_subtype"]) == "PA"
    assert extract_label("not a valid class") == "INVALID"


def test_evidence_metrics_exclude_unmentioned_reference_fields():
    reference = {
        "echo_level": "低回声",
        "boundary": "清晰",
        "shape": "未提及",
        "cdfi_flow": {
            "present": True,
            "distribution": "周边",
            "richness_and_pattern": "未提及",
        },
    }
    prediction = {
        "echo_level": "低回声",
        "boundary": "清晰",
        "shape": "不规则",
        "cdfi_flow": {
            "present": True,
            "distribution": "周边",
            "richness_and_pattern": "丰富",
        },
    }
    result = evidence_metrics([reference], [prediction])
    assert result["field_denominator"]["echo_level"] == 1
    assert result["field_denominator"]["boundary"] == 1
    assert "shape" not in result["field_denominator"]
    assert "cdfi_flow.richness_and_pattern" not in result["field_denominator"]
    assert result["micro_field_accuracy"] == 1.0
