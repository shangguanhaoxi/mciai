import numpy as np
import nrrd
import torch
from PIL import Image

from data_pipeline import (
    MedGemmaCollator,
    MedGemmaSFTDataset,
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
        self.calls = []

    def apply_chat_template(
        self, messages, add_generation_prompt, tokenize, return_dict, return_tensors
    ):
        self.calls.append({
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
            "tokenize": tokenize,
            "return_dict": return_dict,
            "return_tensors": return_tensors,
        })
        has_assistant = messages[-1]["role"] == "assistant"
        ids = [1, 2, 3, 4, 5, 6, 7] if has_assistant else [1, 2, 3, 4, 5]
        token_type_ids = [0, 0, 1, 1, 0, 0, 0][:len(ids)]
        return {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            "token_type_ids": torch.tensor([token_type_ids]),
            "pixel_values": torch.ones((1, 2, 3, 8, 8), dtype=torch.float32),
        }


def make_record(tmp_path, case_id="case001"):
    volume_path = tmp_path / f"{case_id}.nrrd"
    nrrd.write(str(volume_path), np.arange(64, dtype=np.uint8).reshape(8, 8))
    image_path = tmp_path / f"{case_id}_CDFI.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_path)
    return {
        "case_id": case_id,
        "patient_id": "patient001",
        "gland_code": "PG",
        "subtype": "ACC",
        "label_id": 0,
        "outpatient_text": "门诊初诊信息",
        "report_text": "低回声结节",
        "slots": {"echo_level": "低回声"},
        "image_path": str(image_path),
        "volume_path": str(volume_path),
    }


def test_two_tasks_and_targets_are_constructed(tmp_path):
    record = make_record(tmp_path)
    examples = build_task_examples([record])
    assert [item["task"] for item in examples] == ["classify", "joint"]
    assert make_target(record, "classify") == "ACC"
    joint = make_target(record, "joint")
    assert '"tumor_subtype":"ACC"' in joint
    assert '"evidence_summary"' in joint


def test_gemma_conversation_contains_two_ordered_images(tmp_path):
    record = make_record(tmp_path)
    bmode = Image.new("RGB", (8, 8))
    cdfi = Image.new("RGB", (8, 8))
    conversation = make_conversation(
        record, "classify", bmode, cdfi, include_assistant=True
    )
    content = conversation[1]["content"]
    images = [item for item in content if item["type"] == "image"]
    assert len(images) == 2
    assert images[0]["image"] is bmode
    assert images[1]["image"] is cdfi
    assert conversation[-1]["content"] == "ACC"


def test_dataset_masks_prompt_and_collator_stacks_two_images(tmp_path):
    record = make_record(tmp_path)
    processor = FakeProcessor()
    dataset = MedGemmaSFTDataset(
        [record], processor, max_length=2048, include_joint=True
    )
    first = dataset[0]
    assert len(processor.calls) == 2
    assert processor.calls[0]["add_generation_prompt"] is True
    assert processor.calls[1]["add_generation_prompt"] is False
    assert first["input_ids"].ndim == 1
    assert torch.all(first["labels"][:5] == -100)
    assert torch.equal(first["labels"][5:], first["input_ids"][5:])
    assert first["pixel_values"].shape == (2, 3, 8, 8)

    batch = MedGemmaCollator(processor)([first, dataset[1]])
    assert batch["input_ids"].shape == (2, 7)
    assert batch["labels"].shape == (2, 7)
    assert batch["pixel_values"].shape == (2, 2, 3, 8, 8)
    assert batch["pixel_values"].dtype == torch.bfloat16
    assert batch["token_type_ids"].shape == (2, 7)


def test_dataset_refuses_silent_truncation(tmp_path):
    record = make_record(tmp_path)
    dataset = MedGemmaSFTDataset(
        [record], FakeProcessor(), max_length=6, include_joint=False
    )
    try:
        dataset[0]
    except RuntimeError as exc:
        assert "No silent truncation" in str(exc)
    else:
        raise AssertionError("Expected an overlength sample to fail.")
