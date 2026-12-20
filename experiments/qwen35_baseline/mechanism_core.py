"""Frozen Qwen3.5 runtime shared by visual-mechanism diagnostics."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib

import numpy as np

from run_llm_probe import LABELS, prompt_messages

ANCHORS = tuple(range(4, 33, 4))


@dataclass
class MechanismResult:
    scores: tuple[float, ...]
    states: np.ndarray | None = None
    lens_scores: np.ndarray | None = None
    native_scores: tuple[float, ...] | None = None
    candidate_ids: tuple[tuple[int, ...], ...] = ()
    layout: tuple = ()
    resized: bool = False

    @property
    def margin(self):
        if len(self.scores) != 2:
            raise ValueError("Pair margin requires two candidates; use class_margins for five-class")
        return self.scores[0] - self.scores[1]


def encode_candidates(tokenizer, rendered, candidates):
    prefix = tokenizer.encode(rendered, add_special_tokens=False)
    encoded = []
    for label in candidates:
        full = tokenizer.encode(rendered + label, add_special_tokens=False)
        suffix = tuple(full[len(prefix):])
        if full[:len(prefix)] != prefix or not suffix or tokenizer.decode(list(suffix)) != label:
            raise ValueError(f"Unstable token boundary for candidate {label!r}")
        encoded.append(suffix)
    if len(set(encoded)) != len(encoded):
        raise ValueError("Candidate token sequences must differ")
    return tuple(encoded)


def score_layout(length, ids):
    """Return per-row predictor positions, their flattened indexes, and target IDs."""
    if length < 1 or len(ids) < 2 or any(not suffix for suffix in ids):
        raise ValueError("A prompt and at least two nonempty candidate continuations are required")
    base = length - 1
    if max(map(len, ids)) == 1:
        return ((base,),), tuple((0,) for _ in ids), tuple(map(tuple, ids))
    positions = tuple(tuple(range(base, base + len(suffix))) for suffix in ids)
    cuts = np.cumsum([0, *map(len, ids)])
    indexes = tuple(tuple(range(int(a), int(b))) for a, b in zip(cuts[:-1], cuts[1:]))
    return positions, indexes, tuple(map(tuple, ids))


def image_token_runs(values, token_id, expected):
    indices = np.flatnonzero(np.asarray(values) == token_id)
    runs = tuple(np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)) if indices.size else ()
    if len(runs) != expected:
        raise ValueError(f"Expected {expected} visual spans, got {len(runs)}")
    return runs


def prepare_score_batch(torch, prompt, ids, pad_id, image_token_id, modalities, max_prompt_tokens):
    tokens = prompt["input_ids"]
    grid = prompt.get("image_grid_thw")
    length = tokens.shape[-1]
    if tuple(tokens.shape) != (1, length) or not 1 <= length <= max_prompt_tokens:
        raise ValueError(f"Unexpected or oversize input shape {tuple(tokens.shape)}")
    if not bool(prompt["attention_mask"].all()):
        raise ValueError("The common prompt must be unpadded")
    if len(modalities):
        if grid is None or tuple(grid.shape) != (len(modalities), 3):
            raise ValueError("Image grids do not match the requested modalities")
    elif grid is not None:
        raise ValueError("Unexpected image grid in a text-only prompt")
    runs = image_token_runs(tokens[0].detach().cpu().numpy(), image_token_id, len(modalities))
    positions, score_indices, targets = score_layout(length, ids)
    rows, keep = len(positions), max(map(len, ids))
    seq_length = length + keep - 1
    extended = tokens.new_full((rows, seq_length), pad_id)
    extended[:, :length] = tokens
    mask = prompt["attention_mask"].new_zeros((rows, seq_length))
    for i, pos in enumerate(positions):
        continuation = ids[i][:-1]
        if continuation:
            extended[i, length:length + len(continuation)] = tokens.new_tensor(continuation)
        mask[i, :pos[-1] + 1] = 1

    batch = {"input_ids": extended, "attention_mask": mask}
    for key, value in prompt.items():
        if key in batch:
            continue
        if key in {"mm_token_type_ids", "token_type_ids"}:
            expanded = value.new_zeros((rows, seq_length))
            expanded[:, :length] = value
            batch[key] = expanded
        elif key in {"pixel_values", "image_grid_thw"}:
            batch[key] = torch.cat([value] * rows, dim=0) if rows > 1 else value
        else:
            raise ValueError(f"Unexpected processor tensor {key!r}")
    modality_masks = {}
    for modality, run in zip(modalities, runs):
        visual = torch.zeros((rows, seq_length), dtype=torch.bool, device=tokens.device)
        visual[:, run.tolist()] = True
        modality_masks[modality] = visual
    layout = (length, tuple(map(tuple, grid.tolist())) if grid is not None else (),
              hashlib.sha256(tokens.detach().cpu().numpy().tobytes()).hexdigest())
    return batch, positions, score_indices, targets, modality_masks, layout


def scores_from_log_probs(log_probs, score_indices, targets):
    """Reduction preserving exact candidate lengths (stop token excluded)."""
    return tuple(float(sum(float(log_probs[i, tok]) for i, tok in zip(indexes, candidate)))
                 for indexes, candidate in zip(score_indices, targets))


def project_fp32(torch, norm, head, hidden, score_indices, targets, vocab_chunk=8192):
    """Project exactly in FP32, streaming vocabulary for exact denominators.

    Hidden is [layer, predictor position, width]. Work is in float32 even if
    model weights/activations are BF16. Vocabulary streaming avoids retaining
    a 32×positions×vocab tensor and a full float32 copy of the model head.
    """
    import torch.nn.functional as F

    if vocab_chunk < 1 or hidden.ndim != 3 or head.weight.ndim != 2:
        raise ValueError("Invalid FP32 projection dimensions or vocabulary chunk size")
    if not isinstance(head, torch.nn.Linear):
        raise TypeError("Expected an unmodified torch.nn.Linear vocabulary head")
    tf32 = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        h = norm(hidden.float()).float()
        denom = h.new_full(h.shape[:2], float("-inf"))
        selected = h.new_zeros((h.shape[0], len(targets)))
        for first in range(0, head.weight.shape[0], vocab_chunk):
            last = min(first + vocab_chunk, head.weight.shape[0])
            weight = head.weight[first:last].float()
            bias = head.bias[first:last].float() if head.bias is not None else None
            logits = F.linear(h, weight, bias)
            denom = torch.logaddexp(denom, torch.logsumexp(logits, dim=-1))
            for j, (indexes, candidate) in enumerate(zip(score_indices, targets)):
                for index, tok in zip(indexes, candidate):
                    if first <= tok < last:
                        selected[:, j] += logits[:, index, tok - first]
        for j, (indexes, candidate) in enumerate(zip(score_indices, targets)):
            if any(tok < 0 or tok >= head.weight.shape[0] for tok in candidate):
                raise ValueError("Candidate token is outside the vocabulary head")
            selected[:, j] -= denom[:, list(indexes)].sum(dim=-1)
        return selected.cpu().numpy()
    finally:
        torch.set_float32_matmul_precision(tf32)


class MechanismRuntime:
    """Run exact candidate prefixes with optional hooks and FP32 scoring."""

    def __init__(self, args):
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor
        from model_utils import load_qwen_model

        from mechanism_metrics import FIVE_LABELS

        self.torch, self.protocol = torch, args.protocol
        self.candidates = FIVE_LABELS if getattr(args, "task", "bca-pa") == "five-class" else LABELS
        self.max_prompt_tokens = args.max_prompt_tokens
        self.vocab_chunk = getattr(args, "vocab_chunk", 8192)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Real evaluation needs a CUDA GPU with BF16 support")
        self.processor = AutoProcessor.from_pretrained(str(getattr(args, "processor_dir", None) or args.model_dir),
                                                       local_files_only=True)
        base = load_qwen_model(args.model_dir, "bf16_lora", training=False, force_gpu=True)
        self.layers = base.model.language_model.layers
        self.norm = base.model.language_model.norm
        self.head = base.get_output_embeddings()
        self.image_token_id = int(base.config.image_token_id)
        embedding = base.get_input_embeddings().weight
        self.device = embedding.device
        config = base.config.text_config
        self.full_attention_layers = tuple(i + 1 for i, t in enumerate(config.layer_types) if t == "full_attention")
        if embedding.dtype != torch.bfloat16 or len(self.layers) != 32 or self.full_attention_layers != ANCHORS:
            raise RuntimeError("Expected BF16 Qwen3.5-9B with the documented hybrid decoder")
        self.model = (PeftModel.from_pretrained(base, str(args.adapter_path), is_trainable=False,
                                                local_files_only=True) if args.adapter_path else base)
        if base.get_output_embeddings() is not self.head:
            raise RuntimeError("Unexpected adapter modification of the vocabulary head")
        self.model.requires_grad_(False).eval()

    @staticmethod
    def _image(case, modality):
        from PIL import Image
        from dual_image_io import load_bmode

        if modality == "bmode":
            return load_bmode({"case_id": case.case_id, "image_path": case.cdfi, "volume_path": case.bmode})
        with Image.open(case.cdfi) as raw:
            return raw.convert("RGB")

    def run_case(self, case, *, intervention=None, capture=True, lens=False,
                 modality=None, donor=None, vision_only=False):
        from dataclasses import replace
        from PIL import Image

        modalities = ("cdfi",) if self.protocol == "single" else ("bmode", "cdfi")
        images = {m: self._image(case, m) for m in modalities}
        resized = False
        if donor is not None:
            if modality not in images:
                raise ValueError("Swap modality must be present in the prompt")
            alt = self._image(donor, modality)
            resized = alt.size != images[modality].size
            if resized:
                alt = alt.resize(images[modality].size, Image.Resampling.BILINEAR)
            images[modality] = alt
        if vision_only:
            messages = [{"role":"system", "content":"根据超声图像判断肿瘤病理亚型。仅输出一个类别代码：ACC、BCA、MEC、PA、Warthin。"},
                        {"role":"user", "content":[]}]
            for m, image in images.items():
                messages[1]["content"].extend([
                    {"type":"text", "text":"二维灰阶超声（B-mode）：" if m == "bmode" else "彩色多普勒血流成像（CDFI）："},
                    {"type":"image", "image":image}])
        else:
            messages = prompt_messages(case, self.protocol, images.get("bmode"), images["cdfi"])
        result = self.run_messages(messages, self.candidates, modalities=modalities, intervention=intervention,
                                   capture=capture, lens=lens)
        return replace(result, resized=resized)

    def run_messages(self, messages, candidates, *, modalities=None, intervention=None,
                     capture=False, lens=False):
        from data_pipeline import apply_chat_template

        if modalities is None:
            modalities = ("cdfi",) if self.protocol == "single" else ("bmode", "cdfi")
        opts = dict(tokenize=False, add_generation_prompt=True)
        try:
            rendered = self.processor.apply_chat_template(messages, enable_thinking=False, **opts)
        except TypeError:
            rendered = self.processor.apply_chat_template(messages, **opts)
        ids = encode_candidates(self.processor.tokenizer, rendered, candidates)
        prompt = apply_chat_template(self.processor, messages, add_generation_prompt=True)
        return self._forward(prompt, ids, modalities, intervention, capture, lens)

    def _forward(self, prompt, ids, modalities, intervention, capture, lens):
        torch = self.torch
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is None:
            raise ValueError("Tokenizer must define pad_token_id")
        batch, positions, score_indices, targets, masks, layout = prepare_score_batch(
            torch, prompt, ids, pad_id, self.image_token_id, modalities, self.max_prompt_tokens)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        masks = {k: v.to(self.device) for k, v in masks.items()}
        flat_rows = [r for r, points in enumerate(positions) for _ in points]
        flat_pos = [p for points in positions for p in points]
        keep = max(map(len, ids))
        captured = {}
        collect = tuple(range(len(self.layers))) if (lens or capture) else (len(self.layers) - 1,)

        def hook(layer):
            def save(_m, _ins, output):
                value = output[0] if isinstance(output, (list, tuple)) else output
                if value.ndim != 3:
                    raise RuntimeError("Unexpected decoder block output")
                captured[layer] = value[flat_rows, flat_pos, :].detach().clone()
            return save

        context = intervention(self, batch, positions, masks) if intervention else nullcontext()
        with torch.inference_mode():
            handles = []
            try:
                with context:
                    # Register after the intervention so a patched residual is captured.
                    for index in collect:
                        handles.append(self.layers[index].register_forward_hook(hook(index)))
                    out = self.model(**batch, return_dict=True, use_cache=False, logits_to_keep=keep)
                    if set(captured) != set(collect):
                        raise RuntimeError("Incomplete decoder capture")
                    logits = out.logits[:, -keep:, :]
                    native = logits[flat_rows, [p - (layout[0] - 1) for p in flat_pos], :]
                    native = scores_from_log_probs(native.float().log_softmax(-1), score_indices, targets)
                hidden = torch.stack([captured[i] for i in collect])
                states = hidden[:, 0, :].float().cpu().numpy() if capture else None
                all_scores = project_fp32(torch, self.norm, self.head, hidden if lens else hidden[-1:],
                                          score_indices, targets, self.vocab_chunk)
            finally:
                for handle in handles:
                    handle.remove()
        return MechanismResult(tuple(map(float, all_scores[-1])), states, all_scores if lens else None,
                               native, ids, layout)
