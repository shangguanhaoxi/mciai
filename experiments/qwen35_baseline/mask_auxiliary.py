#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Training-only binary-mask supervision for Qwen3.5 vision patch features."""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from data_pipeline import MultimodalSFTDataset


_NRRD_DTYPES = {
    "unsigned char": np.dtype("u1"),
    "uchar": np.dtype("u1"),
    "uint8": np.dtype("u1"),
    "signed char": np.dtype("i1"),
    "char": np.dtype("i1"),
    "int8": np.dtype("i1"),
    "unsigned short": np.dtype("<u2"),
    "ushort": np.dtype("<u2"),
    "uint16": np.dtype("<u2"),
    "short": np.dtype("<i2"),
    "short int": np.dtype("<i2"),
    "int16": np.dtype("<i2"),
    "unsigned int": np.dtype("<u4"),
    "uint": np.dtype("<u4"),
    "uint32": np.dtype("<u4"),
    "int": np.dtype("<i4"),
    "int32": np.dtype("<i4"),
    "float": np.dtype("<f4"),
    "double": np.dtype("<f8"),
}


def nrrd_array_to_image_mask(array: np.ndarray, expected_size: tuple[int, int]) -> np.ndarray:
    """Convert NRRD's x-first (Fortran/index) array to a PIL-compatible [y, x] mask."""
    array = np.asarray(array)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"Mask 必须是单张二维切片，读取到 shape={array.shape}")
    # NRRD index_order='F' stores the first axis as x and second as y;
    # image arrays use [y, x], so transpose exactly once.
    mask = (array.T > 0).astype(np.uint8)
    expected_height, expected_width = int(expected_size[1]), int(expected_size[0])
    if mask.shape != (expected_height, expected_width):
        raise ValueError(
            f"Mask 与 CDFI 尺寸不一致：mask={mask.shape}, "
            f"expected={(expected_height, expected_width)}"
        )
    foreground = int(mask.sum())
    if foreground == 0 or foreground == mask.size:
        raise ValueError(
            f"Mask 前景无效：foreground={foreground}, total={mask.size}"
        )
    return mask


def read_nrrd_binary_mask(mask_path: str | Path, expected_size: tuple[int, int]) -> torch.Tensor:
    """Read the inline binary-labelmap NRRD files used by this dataset."""
    path = Path(mask_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mask 文件不存在：{path}")

    raw = path.read_bytes()
    separator = re.search(rb"\r?\n\r?\n", raw)
    if separator is None:
        raise ValueError(f"不是有效的 NRRD 文件（缺少 header separator）：{path}")
    header_bytes = raw[: separator.start()]
    payload = raw[separator.end() :]
    header_text = header_bytes.decode("latin1")
    if not header_text.startswith("NRRD"):
        raise ValueError(f"不是有效的 NRRD 文件：{path}")

    fields: dict[str, str] = {}
    for line in header_text.splitlines()[1:]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":=" in line:
            key, value = line.split(":=", 1)
            fields[key.strip()] = value.strip()
        elif ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip().lower()] = value.strip()

    if "data file" in fields or "datafile" in fields:
        raise ValueError(f"当前 Mask 使用外部 detached data file，暂不支持：{path}")

    try:
        dimension = int(fields["dimension"])
        sizes = tuple(int(x) for x in fields["sizes"].split())
        dtype_name = fields["type"].strip().lower()
        dtype = _NRRD_DTYPES[dtype_name]
    except (KeyError, ValueError) as exc:
        raise ValueError(f"无法解析 NRRD 的 dimension/sizes/type：{path}") from exc

    if dimension != len(sizes) or dimension not in (2, 3):
        raise ValueError(f"Mask NRRD 必须为 2D 或单切片 3D，dimension={dimension}, sizes={sizes}")
    expected_width, expected_height = int(expected_size[0]), int(expected_size[1])
    if dimension == 3 and not (sizes == (expected_width, expected_height, 1)):
        raise ValueError(
            "当前数据要求 NRRD 为 [x,y,1] 单切片布局；"
            f"实际 sizes={sizes}, expected={(expected_width, expected_height, 1)}"
        )
    if dimension == 2 and sizes != (expected_width, expected_height):
        raise ValueError(
            f"NRRD sizes 与 CDFI 不一致：sizes={sizes}, expected={(expected_width, expected_height)}"
        )

    encoding = fields.get("encoding", "raw").strip().lower()
    if encoding in {"gzip", "gz"}:
        payload = gzip.decompress(payload)
    elif encoding == "raw":
        pass
    elif encoding in {"ascii", "text", "txt"}:
        values = np.fromstring(payload.decode("ascii"), sep=" ", dtype=dtype)
        expected_values = int(np.prod(sizes))
        if values.size != expected_values:
            raise ValueError(f"NRRD ASCII 数据长度不匹配：{values.size} != {expected_values}")
        array = values.reshape(sizes, order="F")
        mask = nrrd_array_to_image_mask(array, expected_size)
        return torch.from_numpy(mask.astype(np.float32, copy=False)).unsqueeze(0)
    else:
        raise ValueError(f"暂不支持 NRRD encoding={encoding!r}：{path}")

    expected_values = int(np.prod(sizes))
    values = np.frombuffer(payload, dtype=dtype)
    if values.size != expected_values:
        raise ValueError(
            f"NRRD payload 长度不匹配：values={values.size}, expected={expected_values}, "
            f"sizes={sizes}, dtype={dtype}"
        )
    array = values.reshape(sizes, order="F")
    mask = nrrd_array_to_image_mask(array, expected_size)
    return torch.from_numpy(mask.astype(np.float32, copy=False)).unsqueeze(0)


class MaskSFTDataset(MultimodalSFTDataset):
    """Baseline SFT examples plus a mask target; use only for the training split."""

    def __init__(self, records, processor, max_length: int = 2048, include_joint: bool = True):
        super().__init__(records, processor, max_length=max_length, include_joint=include_joint)
        self._mask_cache: dict[str, torch.Tensor] = {}

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        record = self.examples[index]["record"]
        mask_path = str(record.get("mask_path", "")).strip()
        if not mask_path:
            raise ValueError(f"Manifest 缺少 mask_path：case={record.get('case_id')}")
        if not bool(record.get("mask_exists", False)):
            raise ValueError(f"Manifest 标记 Mask 不存在：case={record.get('case_id')}")

        if mask_path not in self._mask_cache:
            width = int(record.get("image_width", 0))
            height = int(record.get("image_height", 0))
            if width <= 0 or height <= 0:
                raise ValueError(f"Manifest 缺少有效图像尺寸：case={record.get('case_id')}")
            self._mask_cache[mask_path] = read_nrrd_binary_mask(mask_path, (width, height))
        item["mask_targets"] = self._mask_cache[mask_path]
        return item


class VisionFeatureCapture:
    """Capture the Qwen3.5 VisionModel output without detaching its autograd graph."""

    def __init__(self, visual_module: nn.Module):
        self.features: torch.Tensor | None = None
        self.handle = visual_module.register_forward_hook(self._hook)

    def _hook(self, module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        features = getattr(output, "last_hidden_state", None)
        if features is None and isinstance(output, (tuple, list)) and output:
            features = output[0]
        if not torch.is_tensor(features):
            raise RuntimeError("无法从 Qwen Vision Encoder 输出中取得 last_hidden_state。")
        self.features = features

    def clear(self) -> None:
        self.features = None

    def close(self) -> None:
        self.handle.remove()


def patch_tokens_to_feature_maps(
    patch_tokens: torch.Tensor,
    image_grid_thw: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct per-image spatial maps from Qwen's unmerged vision patch tokens."""
    if patch_tokens.ndim != 2:
        raise ValueError(f"Vision patch tokens 应为 [N,C]，实际为 {tuple(patch_tokens.shape)}")
    if image_grid_thw.ndim == 1:
        image_grid_thw = image_grid_thw.unsqueeze(0)

    maps: list[torch.Tensor] = []
    offset = 0
    for grid in image_grid_thw.tolist():
        temporal, height, width = (int(x) for x in grid)
        count = temporal * height * width
        if temporal != 1:
            raise ValueError(f"当前数据是一张静态 CDFI 图像，预期 temporal=1，实际 grid={grid}")
        tokens = patch_tokens[offset : offset + count]
        if tokens.shape[0] != count:
            raise ValueError(
                f"Vision token/grid 数量不一致：tokens={tokens.shape[0]}, grid={grid}"
            )
        feature_map = tokens.reshape(temporal, height, width, -1).mean(dim=0)
        maps.append(feature_map.permute(2, 0, 1).contiguous())
        offset += count

    if offset != patch_tokens.shape[0]:
        raise ValueError(
            f"未被 image_grid_thw 消费的 Vision tokens：{patch_tokens.shape[0] - offset}"
        )
    if not maps or any(x.shape != maps[0].shape for x in maps):
        raise ValueError("同一 batch 中的视觉 patch 网格尺寸不一致；当前 Mask Decoder 要求统一尺寸。")
    return torch.stack(maps, dim=0)


def find_vision_linear_targets(model: nn.Module, finetune_mode: str) -> list[str]:
    """Return exact module paths for LoRA injection into Qwen's visual encoder."""
    linear_types: tuple[type, ...] = (nn.Linear,)
    if finetune_mode == "4bit_qlora":
        try:
            from bitsandbytes.nn import Linear4bit
        except ImportError as exc:
            raise RuntimeError("4bit_qlora 需要 bitsandbytes.nn.Linear4bit。") from exc
        linear_types = linear_types + (Linear4bit,)

    targets = []
    for name, module in model.named_modules():
        lowered = name.lower()
        if (
            name
            and "visual" in lowered
            and isinstance(module, linear_types)
            and not lowered.endswith("lm_head")
        ):
            targets.append(name)
    targets = sorted(set(targets))
    if not targets:
        raise RuntimeError("没有找到 Qwen Vision Encoder 内可注入 LoRA 的 Linear 模块。")
    return targets


class MaskDecoder(nn.Module):
    """Lightweight spatial decoder operating on unmerged Qwen vision patch features."""

    def __init__(self, in_channels: int, hidden_channels: int = 128):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_channels // 2),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(hidden_channels // 2, 1, kernel_size=1)

    def forward(self, feature_maps: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        x = feature_maps.float()
        x = self.project(x)
        x = F.interpolate(
            x,
            size=(max(1, output_size[0] // 4), max(1, output_size[1] // 4)),
            mode="bilinear",
            align_corners=False,
        )
        x = self.refine(x)
        logits = self.classifier(x)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


def binary_mask_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    targets = targets.to(device=logits.device, dtype=torch.float32)
    logits = logits.float()
    if logits.shape != targets.shape:
        raise ValueError(f"Mask logits/targets shape 不一致：{logits.shape} vs {targets.shape}")
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probabilities = torch.sigmoid(logits)
    dimensions = tuple(range(1, probabilities.ndim))
    intersection = (probabilities * targets).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + targets.sum(dim=dimensions)
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
    return 0.5 * bce + 0.5 * dice.mean()
