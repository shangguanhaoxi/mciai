import torch
import nrrd
import numpy as np
from PIL import Image

from data_pipeline import (
    HuluMedCollator,
    HuluMedSFTDataset,
    build_task_examples,
    make_conversation,
    make_target,
)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2


class FakeProcessor:
    tokenizer = FakeTokenizer()

    def __init__(self):
        self.last_call = None

    def __call__(self, **kwargs):
        self.last_call = kwargs
        return {
            "input_ids": torch.tensor([1, 2, 3, 4, 5, 6]),
            "labels": torch.tensor([-100, -100, -100, 4, 5, 6]),
            "pixel_values": torch.ones((8, 588), dtype=torch.float32),
            "grid_sizes": torch.tensor([[1, 2, 2], [1, 2, 2]]),
            "merge_sizes": torch.tensor([1, 1]),
            "modals": ["image", "image"],
        }


def _record(tmp_path, case_id="case1"):
    array = np.arange(64, dtype=np.uint8).reshape(8, 8)
    volume_path = tmp_path / f"{case_id}.nrrd"
    nrrd.write(str(volume_path), array)
    image_path = tmp_path / f"{case_id}.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_path)
    return {
        "case_id": case_id,
        "patient_id": "patient1",
        "gland_code": "PG",
        "subtype": "ACC",
        "label_id": 0,
        "outpatient_text": "门诊信息",
        "report_text": "低回声结节",
        "slots": {"echo_level": "低回声"},
        "image_path": str(image_path),
        "volume_path": str(volume_path),
    }


def test_two_tasks_and_targets_are_constructed(tmp_path):
    record = _record(tmp_path)
    examples = build_task_examples([record])
    assert [item["task"] for item in examples] == ["classify", "joint"]
    assert make_target(record, "classify") == "ACC"
    joint = make_target(record, "joint")
    assert '"tumor_subtype":"ACC"' in joint
    assert "evidence_summary" in joint


def test_conversation_has_two_images_in_fixed_order(tmp_path):
    record = _record(tmp_path)
    conversation = make_conversation(record, "classify", include_assistant=True)
    user_content = conversation[1]["content"]
    image_positions = [i for i, item in enumerate(user_content) if item["type"] == "image"]
    assert len(image_positions) == 2
    assert image_positions[0] < image_positions[1]
    assert conversation[-1]["content"] == "ACC"


def test_dataset_calls_official_hulumed_processor_and_collator(tmp_path):
    record = _record(tmp_path)
    processor = FakeProcessor()
    dataset = HuluMedSFTDataset([record], processor, max_length=2048, include_joint=True)
    first = dataset[0]

    assert processor.last_call["return_labels"] is True
    assert processor.last_call["return_tensors"] == "pt"
    assert processor.last_call["conversation"][-1]["role"] == "assistant"
    assert len(processor.last_call["images"]) == 2
    assert first["input_ids"].ndim == 1
    assert int((first["labels"] != -100).sum()) == 3

    collator = HuluMedCollator(processor)
    batch = collator([first, dataset[1]])
    assert batch["input_ids"].shape == (2, 6)
    assert batch["labels"].shape == (2, 6)
    assert batch["pixel_values"].dtype == torch.bfloat16
    assert batch["grid_sizes"].shape == (4, 3)
    assert batch["merge_sizes"].shape == (4,)
    assert batch["modals"] == ["image", "image", "image", "image"]


def test_dataset_refuses_silent_target_truncation(tmp_path):
    record = _record(tmp_path)
    processor = FakeProcessor()
    dataset = HuluMedSFTDataset([record], processor, max_length=5, include_joint=False)
    try:
        dataset[0]
    except RuntimeError as exc:
        assert "No silent truncation" in str(exc)
    else:
        raise AssertionError("Expected an overlength sample to fail.")
