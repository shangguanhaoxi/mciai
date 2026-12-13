#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Transformers compatibility helpers specific to the Qwen2.5-VL-based EchoVLM."""

from __future__ import annotations
from typing import Any


def apply_echovlm_chat_template(
    processor: Any,
    messages: list[dict[str, Any]],
    add_generation_prompt: bool,
):
    """Apply EchoVLM's native Qwen2.5-VL template without Qwen3-only kwargs.

    The shared Qwen3.5 helper passes enable_thinking=False. EchoVLM's shipped
    Qwen2.5-VL template does not expose that flag; on Transformers 5 this is
    misclassified as a processor kwarg and produces a warning for every sample.
    """
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=True,
        return_tensors="pt",
    )
