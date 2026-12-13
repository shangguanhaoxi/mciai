#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Hulu-Med SFT examples using the official conversation/images/return_labels API."""

from __future__ import annotations

import json
from typing import Any

import torch
from torch.utils.data import Dataset

from dual_image_io import load_case_images
from data_access import LABEL_TO_ID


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
    *,
    include_assistant: bool,
) -> list[dict[str, Any]]:
    """Create a Hulu-Med conversation; image markers align with images=[B-mode,CDFI]."""
    clinical = str(record.get("outpatient_text", "")).strip()
    if task == "classify":
        system = SYSTEM_CLASSIFY
        instruction = "任务：判断肿瘤病理亚型，只输出一个类别代码。"
    elif task == "joint":
        system = SYSTEM_JOINT
        instruction = "任务：生成超声影像描述、五分类亚型判断和结构化影像证据摘要，严格遵循系统要求的JSON格式。"
    else:
        raise ValueError(f"Unknown task: {task}")

    user_content = [
        {"type": "text", "text": "图像1：二维灰阶超声（B-mode）。"},
        {"type": "image"},
        {"type": "text", "text": "图像2：彩色多普勒血流成像（CDFI）。"},
        {"type": "image"},
        {
            "type": "text",
            "text": f"门诊初诊信息：{clinical}\n{instruction}",
        },
    ]
    conversation = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    if include_assistant:
        conversation.append(
            {"role": "assistant", "content": make_target(record, task)}
        )
    return conversation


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


def _one_dimensional(value: torch.Tensor, name: str) -> torch.Tensor:
    if value.ndim == 2 and value.shape[0] == 1:
        value = value.squeeze(0)
    if value.ndim != 1:
        raise RuntimeError(f"Expected {name} to be 1D for one conversation, got {tuple(value.shape)}")
    return value


class HuluMedSFTDataset(Dataset):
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
        if self.max_length < 8:
            raise ValueError("max_length is too small for multimodal SFT.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        record = example["record"]
        task = example["task"]
        bmode, cdfi = load_case_images(record)
        conversation = make_conversation(record, task, include_assistant=True)

        # Official Hulu-Med API: conversation + ordered images + return_labels=True.
        encoded = self.processor(
            conversation=conversation,
            images=[bmode, cdfi],
            return_labels=True,
            return_tensors="pt",
        )
        if "input_ids" not in encoded or "labels" not in encoded:
            raise RuntimeError("HulumedProcessor(return_labels=True) did not return input_ids and labels.")

        input_ids = _one_dimensional(encoded["input_ids"], "input_ids").long()
        labels = _one_dimensional(encoded["labels"], "labels").long()
        if input_ids.shape != labels.shape:
            raise RuntimeError(
                f"input_ids/labels shape mismatch for case={record['case_id']} task={task}: "
                f"{tuple(input_ids.shape)} vs {tuple(labels.shape)}"
            )
        if input_ids.numel() > self.max_length:
            raise RuntimeError(
                f"Dual-image sample exceeds max_length={self.max_length}: "
                f"case={record['case_id']} task={task} tokens={input_ids.numel()}. "
                "No silent truncation is allowed; inspect Hulu-Med image token grids and "
                "joint target length before changing the comparison protocol."
            )
        supervised_tokens = int((labels != -100).sum().item())
        if supervised_tokens <= 0:
            raise RuntimeError(
                f"Processor produced no supervised Assistant tokens for case={record['case_id']} task={task}."
            )

        required_visual = {"pixel_values", "grid_sizes", "merge_sizes"}
        missing_visual = required_visual - set(encoded.keys())
        if missing_visual:
            raise RuntimeError(f"HulumedProcessor omitted multimodal fields: {sorted(missing_visual)}")

        grid_sizes = torch.as_tensor(encoded["grid_sizes"], dtype=torch.long)
        merge_sizes = torch.as_tensor(encoded["merge_sizes"], dtype=torch.long).reshape(-1)
        # The official GitHub Processor currently returns pixel_values/grid_sizes/merge_sizes;
        # the model forward also requires the modality labels, which are unambiguously images here.
        modals = list(encoded.get("modals", ["image"] * int(grid_sizes.shape[0])))
        if grid_sizes.ndim != 2 or grid_sizes.shape[1] != 3:
            raise RuntimeError(f"Unexpected grid_sizes shape: {tuple(grid_sizes.shape)}")
        if grid_sizes.shape[0] != 2 or merge_sizes.numel() != 2 or len(modals) != 2:
            raise RuntimeError(
                f"Expected exactly two visual inputs in B-mode/CDFI order; "
                f"grid_sizes={tuple(grid_sizes.shape)}, merge_sizes={tuple(merge_sizes.shape)}, modals={modals}"
            )
        if modals != ["image", "image"]:
            raise RuntimeError(f"Expected two image modalities, got {modals}")

        item: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
            "pixel_values": torch.as_tensor(encoded["pixel_values"]),
            "grid_sizes": grid_sizes,
            "merge_sizes": merge_sizes,
            "modals": modals,
            "_class_id": LABEL_TO_ID[str(record["subtype"]).strip()],
            "_task": task,
            "_case_id": str(record["case_id"]),
            "_supervised_tokens": supervised_tokens,
        }
        return item


class HuluMedCollator:
    """Right-pad text; concatenate the two-image visual tensors in sample order."""

    def __init__(self, processor: Any) -> None:
        tokenizer = processor.tokenizer
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id
        if pad_token_id is None:
            raise RuntimeError("Hulu-Med tokenizer has neither pad_token_id nor eos_token_id.")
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
            padded = [
                torch.nn.functional.pad(
                    item[key],
                    (0, max_len - int(item[key].numel())),
                    value=pad_value,
                )
                for item in features
            ]
            batch[key] = torch.stack(padded, dim=0)

        batch["pixel_values"] = torch.cat(
            [item["pixel_values"].to(dtype=torch.bfloat16) for item in features],
            dim=0,
        )
        batch["grid_sizes"] = torch.cat([item["grid_sizes"] for item in features], dim=0)
        batch["merge_sizes"] = torch.cat([item["merge_sizes"] for item in features], dim=0)
        batch["modals"] = [modal for item in features for modal in item["modals"]]

        expected_images = int(batch["grid_sizes"].shape[0])
        if expected_images != len(batch["modals"]):
            raise RuntimeError(
                f"Visual metadata mismatch: {expected_images} grid rows vs {len(batch['modals'])} modals."
            )
        return batch
