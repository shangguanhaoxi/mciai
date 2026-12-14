#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MedGemma dual-image SFT data pipeline using the official Gemma 3 chat template."""

from __future__ import annotations

import json
from typing import Any

import torch
from torch.utils.data import Dataset

from data_access import LABEL_TO_ID
from dual_image_io import load_case_images

LABELS = [
    {"id": 0, "code": "ACC", "name_zh": "腺样囊性癌"},
    {"id": 1, "code": "BCA", "name_zh": "基底细胞腺瘤"},
    {"id": 2, "code": "MEC", "name_zh": "黏液表皮样癌"},
    {"id": 3, "code": "PA", "name_zh": "多形性腺瘤"},
    {"id": 4, "code": "Warthin", "name_zh": "Warthin瘤（沃辛瘤）"},
]

SYSTEM_CLASSIFY = """你是唾液腺超声辅助分析模型。根据用户提供的门诊初诊信息、二维灰阶超声（B-mode）和彩色多普勒血流成像（CDFI），预测病理亚型。
只允许从以下五个标签中选择一个，并且只输出标签代码，不输出解释或其他文字：
ACC、BCA、MEC、PA、Warthin。
不得将病理标签或病理结果作为输入；不得臆造图像中不可见的特征。"""

SYSTEM_JOINT = """你是唾液腺超声辅助分析模型。根据用户提供的门诊初诊信息、二维灰阶超声（B-mode）和彩色多普勒血流成像（CDFI），完成超声描述、病理亚型预测和影像证据摘要。
必须只输出一个合法JSON对象，不要使用Markdown代码围栏。JSON必须包含且仅包含以下三个键：
1. ultrasound_report：中文超声影像描述，只描述图像能够支持的超声表现，不要把触诊信息写入超声报告。
2. tumor_subtype：只能是ACC、BCA、MEC、PA、Warthin之一。
3. evidence_summary：超声观察要点的结构化摘要，包含echo_level、boundary、shape、internal_homogeneity、cystic_anechoic、calcification_hyperechoic、posterior_echo、cdfi_flow。未提及的信息必须写“未提及”，不能推断为阴性。
evidence_summary是观察要点摘要，不是经过临床专家标注的病理因果解释。不得编造证据。"""


def evidence_payload(slots: dict[str, Any] | None) -> dict[str, Any]:
    slots = slots or {}
    cdfi = slots.get("cdfi_flow") or {}
    return {
        "echo_level": slots.get("echo_level", "未提及"),
        "boundary": slots.get("boundary", "未提及"),
        "shape": slots.get("shape", "未提及"),
        "internal_homogeneity": slots.get("internal_homogeneity", "未提及"),
        "cystic_anechoic": slots.get("cystic_anechoic", "未提及"),
        "calcification_hyperechoic": slots.get("calcification_hyperechoic", "未提及"),
        "posterior_echo": slots.get("posterior_echo", "未提及"),
        "cdfi_flow": {
            "present": cdfi.get("present"),
            "distribution": cdfi.get("distribution", "未提及"),
            "richness_and_pattern": cdfi.get("richness_and_pattern", "未提及"),
        },
    }


def make_target(record: dict[str, Any], task: str) -> str:
    label = str(record["subtype"]).strip()
    if label not in LABEL_TO_ID:
        raise ValueError(f"Unknown pathology subtype in case {record.get('case_id')}: {label}")
    if task == "classify":
        return label
    if task != "joint":
        raise ValueError(f"Unknown task: {task}")
    slots = record.get("slots", {})
    if isinstance(slots, str):
        slots = json.loads(slots) if slots else {}
    payload = {
        "ultrasound_report": str(record.get("report_text", "")).strip(),
        "tumor_subtype": label,
        "evidence_summary": evidence_payload(slots),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def make_conversation(
    record: dict[str, Any],
    task: str,
    bmode=None,
    cdfi=None,
    *,
    include_assistant: bool,
) -> list[dict[str, Any]]:
    """Create Gemma 3 messages; image content order is [B-mode, CDFI]."""
    if task not in {"classify", "joint"}:
        raise ValueError(f"Unknown task: {task}")
    clinical = str(record.get("outpatient_text", "")).strip()
    system = SYSTEM_CLASSIFY if task == "classify" else SYSTEM_JOINT
    instruction = (
        "任务：判断肿瘤病理亚型，只输出一个类别代码。"
        if task == "classify"
        else "任务：生成超声影像描述、五分类亚型判断和结构化影像证据摘要，严格遵循系统要求的JSON格式。"
    )
    content = [
        {"type": "text", "text": "图像1：二维灰阶超声（B-mode）。"},
        {"type": "image", "image": bmode},
        {"type": "text", "text": "图像2：彩色多普勒血流成像（CDFI）。"},
        {"type": "image", "image": cdfi},
        {"type": "text", "text": f"门诊初诊信息：{clinical}\n{instruction}"},
    ]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]
    if include_assistant:
        messages.append({"role": "assistant", "content": make_target(record, task)})
    return messages


def _single_example_tensor(value: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise TypeError(f"Processor field {name} must be a torch.Tensor, got {type(value)}")
    if value.ndim >= 2 and value.shape[0] == 1:
        value = value.squeeze(0)
    return value


def _apply_chat_template(processor: Any, messages: list[dict[str, Any]], *, generation: bool):
    return processor.apply_chat_template(
        messages,
        add_generation_prompt=generation,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )


def encode_training_example(
    record: dict[str, Any],
    task: str,
    processor: Any,
    max_length: int = 2048,
) -> dict[str, Any]:
    bmode, cdfi = load_case_images(record)
    prompt_messages = make_conversation(
        record, task, bmode, cdfi, include_assistant=False
    )
    full_messages = make_conversation(
        record, task, bmode, cdfi, include_assistant=True
    )
    prompt = _apply_chat_template(processor, prompt_messages, generation=True)
    full = _apply_chat_template(processor, full_messages, generation=False)

    input_ids = _single_example_tensor(full["input_ids"], "input_ids").long()
    prompt_ids = _single_example_tensor(prompt["input_ids"], "prompt input_ids").long()
    if input_ids.ndim != 1 or prompt_ids.ndim != 1:
        raise RuntimeError("Expected one-dimensional input_ids for a single training sample.")
    prompt_length = int(prompt_ids.numel())
    if prompt_length >= input_ids.numel():
        raise RuntimeError(
            f"Assistant target is empty for case={record['case_id']} task={task}."
        )
    if not torch.equal(input_ids[:prompt_length], prompt_ids):
        raise RuntimeError(
            "Gemma chat template prompt is not an exact prefix of the full conversation; "
            "refusing to construct incorrectly masked labels."
        )
    if input_ids.numel() > int(max_length):
        raise RuntimeError(
            f"Dual-image sample exceeds max_length={max_length}: "
            f"case={record['case_id']} task={task} tokens={input_ids.numel()}. "
            "No silent truncation is allowed."
        )

    labels = input_ids.clone()
    labels[:prompt_length] = -100
    attention_mask = _single_example_tensor(
        full.get("attention_mask", torch.ones_like(full["input_ids"])),
        "attention_mask",
    ).long()
    if attention_mask.shape != input_ids.shape:
        raise RuntimeError("attention_mask and input_ids have different shapes.")

    if "pixel_values" not in full:
        raise RuntimeError("MedGemma processor did not return pixel_values for the two images.")
    pixel_values = _single_example_tensor(full["pixel_values"], "pixel_values")
    if pixel_values.ndim != 4 or pixel_values.shape[0] != 2:
        raise RuntimeError(
            "Expected exactly two image tensors [2,3,H,W] after removing the single-example "
            f"batch dimension; got {tuple(pixel_values.shape)}."
        )

    item = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "pixel_values": pixel_values,
        "_class_id": LABEL_TO_ID[str(record["subtype"]).strip()],
        "_task": task,
        "_case_id": str(record["case_id"]),
        "_supervised_tokens": int((labels != -100).sum().item()),
    }
    if "token_type_ids" in full:
        item["token_type_ids"] = _single_example_tensor(
            full["token_type_ids"], "token_type_ids"
        ).long()
        if item["token_type_ids"].shape != input_ids.shape:
            raise RuntimeError("token_type_ids and input_ids have different shapes.")
    return item


def encode_generation_prompt(
    record: dict[str, Any],
    task: str,
    processor: Any,
    max_length: int = 2048,
) -> dict[str, Any]:
    bmode, cdfi = load_case_images(record)
    messages = make_conversation(
        record, task, bmode, cdfi, include_assistant=False
    )
    encoded = _apply_chat_template(processor, messages, generation=True)
    input_ids = _single_example_tensor(encoded["input_ids"], "input_ids").long()
    if input_ids.ndim != 1 or input_ids.numel() > int(max_length):
        raise RuntimeError(
            f"Evaluation prompt has invalid shape/length for case={record['case_id']}: "
            f"{tuple(input_ids.shape)}, max_length={max_length}."
        )
    if "pixel_values" not in encoded:
        raise RuntimeError("MedGemma processor omitted pixel_values during generation.")
    pixel_values = _single_example_tensor(encoded["pixel_values"], "pixel_values")
    if pixel_values.ndim != 4 or pixel_values.shape[0] != 2:
        raise RuntimeError(f"Expected two image tensors, got {tuple(pixel_values.shape)}.")
    result = {"input_ids": input_ids, "pixel_values": pixel_values}
    if "attention_mask" in encoded:
        result["attention_mask"] = _single_example_tensor(
            encoded["attention_mask"], "attention_mask"
        ).long()
    else:
        result["attention_mask"] = torch.ones_like(input_ids)
    if "token_type_ids" in encoded:
        result["token_type_ids"] = _single_example_tensor(
            encoded["token_type_ids"], "token_type_ids"
        ).long()
    return result


def build_task_examples(
    records: list[dict[str, Any]],
    *,
    include_joint: bool = True,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for record in records:
        examples.append({"record": record, "task": "classify"})
        if include_joint:
            examples.append({"record": record, "task": "joint"})
    return examples


class MedGemmaSFTDataset(Dataset):
    """Two SFT examples per case: classification and joint report/evidence generation."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        processor: Any,
        max_length: int = 2048,
        include_joint: bool = True,
    ) -> None:
        self.processor = processor
        self.max_length = int(max_length)
        self.examples = build_task_examples(records, include_joint=include_joint)
        self.class_ids = [
            LABEL_TO_ID[str(item["record"]["subtype"]).strip()]
            for item in self.examples
        ]
        if self.max_length < 1:
            raise ValueError("max_length must be positive.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        item = encode_training_example(
            example["record"], example["task"], self.processor, self.max_length
        )
        return item


class MedGemmaCollator:
    """Right-pad text and stack two-image tensors; training batch size is one."""

    def __init__(self, processor: Any) -> None:
        tokenizer = processor.tokenizer
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id
        if pad_token_id is None:
            raise RuntimeError("MedGemma tokenizer has neither pad_token_id nor eos_token_id.")
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("Cannot collate an empty batch.")
        max_len = max(int(item["input_ids"].numel()) for item in features)
        batch: dict[str, Any] = {}
        for key, pad_value in (
            ("input_ids", self.pad_token_id),
            ("attention_mask", 0),
            ("labels", -100),
        ):
            batch[key] = torch.stack([
                torch.nn.functional.pad(
                    item[key], (0, max_len - int(item[key].numel())), value=pad_value
                )
                for item in features
            ], dim=0)

        batch["pixel_values"] = torch.cat(
            [item["pixel_values"].to(dtype=torch.bfloat16) for item in features],
            dim=0,
        )
        if all("token_type_ids" in item for item in features):
            batch["token_type_ids"] = torch.stack([
                torch.nn.functional.pad(
                    item["token_type_ids"],
                    (0, max_len - int(item["token_type_ids"].numel())),
                    value=0,
                )
                for item in features
            ], dim=0)
        elif any("token_type_ids" in item for item in features):
            raise RuntimeError("token_type_ids are inconsistently present within a batch.")

        if batch["pixel_values"].ndim != 4 or batch["pixel_values"].shape[0] != 2 * len(features):
            raise RuntimeError(
                f"Expected two images per case in the batch, got {tuple(batch['pixel_values'].shape)}."
            )
        return batch
