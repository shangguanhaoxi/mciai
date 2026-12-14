#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3.5 多模态 SFT 的数据、提示词和批处理工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # 允许在轻量 CI 环境中测试纯数据函数
    torch = None
    class Dataset:  # type: ignore[no-redef]
        pass

try:
    from PIL import Image
except ImportError:  # 训练环境通过 requirements-colab.txt 安装 Pillow
    Image = None


LABELS = [
    {"id": 0, "code": "ACC", "name_zh": "腺样囊性癌"},
    {"id": 1, "code": "BCA", "name_zh": "基底细胞腺瘤"},
    {"id": 2, "code": "MEC", "name_zh": "黏液表皮样癌"},
    {"id": 3, "code": "PA", "name_zh": "多形性腺瘤"},
    {"id": 4, "code": "Warthin", "name_zh": "Warthin瘤（沃辛瘤）"},
]
LABEL_TO_ID = {item["code"]: item["id"] for item in LABELS}
ID_TO_LABEL = {item["id"]: item["code"] for item in LABELS}
GLAND_NAMES = {"PG": "腮腺", "SMG": "颌下腺"}

# Shared modality contract for both classification and joint SFT.
MODALITY_CONTEXT = """你是唾液腺超声辅助分析模型。用户提供同一病例的三种输入：
1. 图像1为二维灰阶超声（B-mode），主要用于观察病灶回声、边界、形态、内部均匀性、囊性或无回声区、钙化或强回声及后方回声。
2. 图像2为彩色多普勒血流成像（CDFI），主要用于观察病灶血流是否存在、血流分布及丰富程度与形态。两张图像属于同一病例，但不应假设像素级严格对齐。
3. 门诊初诊信息为临床文本，包括患者病史、腺体部位及专科查体等已记录的信息，不是超声报告或病理结果。
应区分各模态的证据来源。综合两张图像与门诊初诊信息进行病理亚型预测；不得将触诊体征当作超声征象，不得编造图像不可见的特征或临床未提供的信息。"""

SYSTEM_CLASSIFY = MODALITY_CONTEXT + """
任务：预测病理亚型。
只允许从以下五个标签中选择一个，并且只输出标签代码，不输出解释或其他文字：
ACC、BCA、MEC、PA、Warthin。"""

SYSTEM_JOINT = MODALITY_CONTEXT + """
任务：完成超声描述、病理亚型预测和影像证据摘要。
必须只输出一个合法JSON对象，不要使用Markdown代码围栏。JSON必须包含且仅包含以下三个键：
1. ultrasound_report：中文超声影像描述，只依据两张图像能够支持的超声表现，不写入门诊病史或触诊信息。
2. tumor_subtype：综合两张超声图像和门诊初诊信息，预测ACC、BCA、MEC、PA、Warthin之一。
3. evidence_summary：仅依据图像提取结构化超声观察要点，包含echo_level、boundary、shape、internal_homogeneity、cystic_anechoic、calcification_hyperechoic、posterior_echo、cdfi_flow。其中cdfi_flow包含present、distribution、richness_and_pattern，present使用true、false或null；无法判断时使用null，不能视为无血流。其他无法判断或未提及的字段写“未提及”，不能推断为阴性。
evidence_summary是观察要点摘要，不是经过临床专家标注的病理因果解释。不得编造证据。"""

def gland_name(code: str) -> str:
    code = str(code or "").strip()
    return GLAND_NAMES.get(code, f"未知腺体部位（{code}）")


def evidence_payload(slots: dict[str, Any]) -> dict[str, Any]:
    """只保留病灶超声观察字段，原样保留“未提及”等缺失语义。"""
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


def make_user_content(record: dict[str, Any], image: Image.Image, task: str) -> list[dict[str, Any]]:
    clinical = str(record.get("outpatient_text", "")).strip()
    if task == "classify":
        instruction = "任务：综合图像1、图像2和门诊初诊信息，判断肿瘤病理亚型，只输出一个类别代码。"
    elif task == "joint":
        instruction = "任务：依据图像1和图像2生成超声影像描述及结构化影像证据摘要；结合两张图像与门诊初诊信息进行五分类亚型判断。严格遵循系统要求的JSON格式。"
    else:
        raise ValueError(f"未知任务类型：{task}")

    text = (
        f"输入3：门诊初诊信息（临床文本，非超声报告）：\n{clinical}\n"
        f"{instruction}"
    )
    from dual_image_io import load_bmode
    return [
        {"type": "text", "text": "输入1：图像1为二维灰阶超声（B-mode），用于观察病灶灰阶形态与回声特征。"},
        {"type": "image", "image": load_bmode(record)},
        {"type": "text", "text": "输入2：图像2为彩色多普勒血流成像（CDFI），用于观察病灶血流特征。"},
        {"type": "image", "image": image},
        {"type": "text", "text": text},
    ]


def make_messages(record: dict[str, Any], image: Image.Image, task: str) -> list[dict[str, Any]]:
    system = SYSTEM_CLASSIFY if task == "classify" else SYSTEM_JOINT
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": make_user_content(record, image, task)},
    ]


def make_target(record: dict[str, Any], task: str) -> str:
    label = str(record["subtype"]).strip()
    if label not in LABEL_TO_ID:
        raise ValueError(f"未知病理亚型：{label}")
    if task == "classify":
        return label
    if task != "joint":
        raise ValueError(f"未知任务类型：{task}")

    slots = record.get("slots", {})
    if isinstance(slots, str):
        slots = json.loads(slots) if slots else {}
    payload = {
        "ultrasound_report": str(record.get("report_text", "")).strip(),
        "tumor_subtype": label,
        "evidence_summary": evidence_payload(slots),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def apply_chat_template(processor: Any, messages: list[dict[str, Any]], add_generation_prompt: bool):
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
        "return_dict": True,
        "return_tensors": "pt",
    }
    try:
        return processor.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return processor.apply_chat_template(messages, **kwargs)


def build_task_examples(
    records: list[dict[str, Any]],
    include_joint: bool = True,
) -> list[dict[str, Any]]:
    """为每例构建分类任务，并默认构建联合报告/证据生成任务；不读取质检标记。"""
    examples: list[dict[str, Any]] = []
    for record in records:
        examples.append({"record": record, "task": "classify"})
        if include_joint:
            examples.append({"record": record, "task": "joint"})
    return examples


class MultimodalSFTDataset(Dataset):
    """每例同时构建一个分类样本和一个联合报告/证据生成样本。"""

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

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        record = example["record"]
        task = example["task"]
        if torch is None or Image is None:
            raise RuntimeError("图像 SFT 需要安装 torch 和 Pillow。")
        image_path = Path(str(record["image_path"]))
        if not image_path.is_file():
            raise FileNotFoundError(f"图像不存在：{image_path}")

        with Image.open(image_path) as source:
            image = source.convert("RGB")
        messages = make_messages(record, image, task)
        prompt = apply_chat_template(self.processor, messages, add_generation_prompt=True)
        full_messages = messages + [{"role": "assistant", "content": make_target(record, task)}]
        full = apply_chat_template(self.processor, full_messages, add_generation_prompt=False)

        from dual_image_io import check_grid
        check_grid(prompt)
        check_grid(full)
        if full["input_ids"].shape[-1] > self.max_length:
            raise RuntimeError(f"Dual-image sample would truncate target: {record.get('case_id')} {task}; increase max_length")
        prompt_ids = prompt["input_ids"]
        full_ids = full["input_ids"]
        if prompt_ids.ndim != 2 or full_ids.ndim != 2:
            raise RuntimeError("Processor 返回的 input_ids 维度异常。")
        prompt_length = int(prompt_ids.shape[-1])
        if full_ids.shape[-1] <= prompt_length:
            raise RuntimeError(
                f"目标文本为空或模板前缀不匹配：case={record.get('case_id')} task={task}"
            )
        if not torch.equal(full_ids[:, :prompt_length], prompt_ids):
            raise RuntimeError(
                "完整对话的 token 前缀与 prompt-only 前缀不一致，拒绝错误地计算 prompt loss。"
                f" case={record.get('case_id')} task={task}"
            )
        if prompt_length >= self.max_length:
            raise RuntimeError(
                f"prompt 已达到 max_length={self.max_length}，无法保留目标文本：{record.get('case_id')}"
            )

        item: dict[str, Any] = {}
        sequence_keys = {"input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"}
        for key, value in full.items():
            if not torch.is_tensor(value):
                continue
            if key in sequence_keys and value.ndim >= 2 and value.shape[0] == 1:
                item[key] = value.squeeze(0)
            elif key == "pixel_values" or key.endswith("_grid_thw"):
                item[key] = value
            elif value.ndim >= 2 and value.shape[0] == 1 and value.shape[-1] == full_ids.shape[-1]:
                item[key] = value.squeeze(0)
            else:
                item[key] = value

        # 所有与序列长度对齐的字段必须同步截断，避免多模态 token 辅助字段与 input_ids 错位。
        for key, value in list(item.items()):
            if key not in {"pixel_values"} and torch.is_tensor(value) and value.ndim >= 1:
                if value.shape[-1] == full_ids.shape[-1]:
                    item[key] = value[..., : self.max_length]
        input_ids = item["input_ids"][: self.max_length]
        attention_mask = item.get("attention_mask", torch.ones_like(input_ids))[: self.max_length]
        labels = input_ids.clone()
        labels[:prompt_length] = -100
        labels[attention_mask == 0] = -100
        item["input_ids"] = input_ids
        item["attention_mask"] = attention_mask
        item["labels"] = labels
        item["_class_id"] = LABEL_TO_ID[str(record["subtype"]).strip()]
        item["_task"] = task
        item["_case_id"] = str(record.get("case_id", ""))
        return item


class MultimodalCollator:
    """对文本序列 padding；将每张图像的视觉 patch/grid 信息拼接。"""

    def __init__(self, processor: Any) -> None:
        if torch is None:
            raise RuntimeError("多模态批处理需要安装 torch。")
        self.pad_token_id = processor.tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = processor.tokenizer.eos_token_id
        if self.pad_token_id is None:
            raise RuntimeError("Tokenizer 同时缺少 pad_token_id 和 eos_token_id。")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(int(x["input_ids"].shape[-1]) for x in features)
        batch: dict[str, torch.Tensor] = {}
        for key, pad_value in (
            ("input_ids", int(self.pad_token_id)),
            ("attention_mask", 0),
            ("labels", -100),
        ):
            padded = []
            for item in features:
                value = item[key]
                amount = max_len - int(value.shape[-1])
                padded.append(torch.nn.functional.pad(value, (0, amount), value=pad_value))
            batch[key] = torch.stack(padded, dim=0)

        other_keys = set().union(*(set(x.keys()) for x in features)) - {
            "input_ids", "attention_mask", "labels"
        }
        for key in sorted(other_keys):
            values = [x[key] for x in features if key in x]
            if len(values) != len(features):
                raise RuntimeError(f"同一批次的多模态字段不一致：{key}")
            if key.startswith("_"):
                continue
            if key == "pixel_values" or key.endswith("_grid_thw"):
                batch[key] = torch.cat(values, dim=0)
                continue
            if all(v.ndim >= 1 and v.shape[-1] == features[i]["input_ids"].shape[-1]
                   for i, v in enumerate(values)):
                padded = [
                    torch.nn.functional.pad(v, (0, max_len - v.shape[-1]), value=0)
                    for v in values
                ]
                batch[key] = torch.stack(padded, dim=0)
            elif all(v.shape == values[0].shape for v in values):
                batch[key] = torch.stack(values, dim=0)
            else:
                try:
                    batch[key] = torch.cat(values, dim=0)
                except Exception as exc:
                    raise RuntimeError(f"无法合并多模态字段 {key}：{[tuple(v.shape) for v in values]}") from exc
        return batch
