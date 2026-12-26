"""Multimodal token alignment and group-weighted supervised cross-entropy."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from PIL import Image
from contract import query, target, STAGE_WEIGHTS

BASE = Path(__file__).resolve().parents[1] / "qwen35_baseline"
sys.path.insert(0, str(BASE))
from dual_image_io import load_bmode  # unchanged baseline preprocessing

SEQ = {"input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"}
VISION = {"pixel_values", "image_grid_thw"}

def image_pair(row):
    gray = load_bmode(row)
    with Image.open(row["image_path"]) as im:
        if im.format != "PNG":
            raise ValueError("CDFI is not PNG")
        color = im.convert("RGB")
    return gray, color

def preprocess(processor, messages, *, generate, thinking):
    item = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=generate, enable_thinking=thinking)
    n = item["input_ids"].shape[-1]
    if not {"input_ids", "attention_mask", *VISION} <= set(item) <= SEQ | VISION:
        raise ValueError("unexpected processor fields")
    if tuple(item["image_grid_thw"].shape) != (2, 3) or any(
            tuple(item[k].shape) != (1, n) for k in SEQ.intersection(item)):
        raise ValueError("expected two visual grids and one unpadded text sequence")
    if not bool(item["attention_mask"].all()):
        raise ValueError("unexpected single-case padding")
    return item

def align_target(processor, row, max_length, loader=image_pair):
    text, chars, provenance = target(row)
    messages = query(row, loader)
    messages.append({"role": "assistant", "content": text})
    item = preprocess(processor, messages, generate=False, thinking=False)
    n = item["input_ids"].shape[-1]
    if n > max_length:
        raise ValueError(f"training sequence ({n}) would truncate target; increase max_length ({max_length})")
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    marker = "<|im_start|>assistant"
    start, at = rendered.rfind(marker), rendered.rfind(text)
    if start < 0 or at <= start or rendered[at:at+len(text)] != text:
        raise ValueError("training target missing or changed by native chat template")
    suffix = rendered[start:]
    off = at-start
    termination = suffix.find("<|im_end|>", off+len(text))
    if termination < 0:
        raise ValueError("assistant message has no supervised termination marker")
    mapped = processor.tokenizer(suffix, add_special_tokens=False, return_offsets_mapping=True)
    ids = mapped["input_ids"]
    if not ids or len(ids) > n or item["input_ids"][0, -len(ids):].tolist() != ids:
        raise ValueError("assistant suffix tokenization differs from actual multimodal sequence")
    groups = torch.full((n,), -1, dtype=torch.long)
    for j, (a, b) in enumerate(mapped["offset_mapping"], n-len(ids)):
        if a >= off+len(text):
            if a <= termination < b or termination <= a < termination+len("<|im_end|>"):
                groups[j] = 4
            continue
        if b <= off:
            continue
        c = chars[max(a-off, 0):min(len(chars), b-off)]
        semantic = set(c)-{4}
        if not c or -1 in semantic or len(semantic) > 1:
            continue
        groups[j] = next(iter(semantic)) if semantic else 4
    flag = item["input_ids"][0].eq(processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    if not bool((flag & groups.eq(4)).any()) or not bool(groups.eq(3).any()):
        raise ValueError("classification or EOS supervision lost during token alignment")
    item = {k: v.squeeze(0) if k in SEQ else v for k, v in item.items()}
    item["groups"] = groups
    item["labels"] = item["input_ids"].masked_fill(groups.lt(0), -100)
    return item, provenance

class TrainingData(Dataset):
    def __init__(self, rows, processor, max_length):
        self.rows, self.processor, self.max_length = rows, processor, max_length
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        try:
            return align_target(self.processor, self.rows[index], self.max_length)[0]
        except (ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"training position {index+1}: {type(exc).__name__}: {exc}" if
                             str(exc).startswith("training sequence") else
                             f"training position {index+1}: {type(exc).__name__}; check pairing/template") from None

def collate(examples, pad_id, *, left=False):
    keys = set(examples[0])
    if any(set(x) != keys for x in examples):
        raise ValueError("inconsistent processor fields within batch")
    maxlen = max(x["input_ids"].numel() for x in examples)
    batch = {}
    for k in keys:
        if k in VISION:
            batch[k] = torch.cat([x[k] for x in examples], dim=0)
            continue
        value = pad_id if k == "input_ids" else -100 if k == "labels" else -1 if k == "groups" else 0
        chunks = []
        for x in examples:
            t = x[k]
            d = maxlen-t.numel()
            chunks.append(F.pad(t, (d, 0) if left else (0, d), value=value))
        batch[k] = torch.stack(chunks, dim=0)
    return batch

def weighted_loss(logits, labels, groups, weights=STAGE_WEIGHTS):
    # Apply the causal shift exactly once; normalize each available segment per sample.
    labels, groups = labels[:, 1:], groups[:, 1:]
    tracked = labels.ne(-100)
    if not bool(tracked.any(dim=1).all()):
        raise ValueError("empty supervisory row")
    # Select only supervised logits before conversion to fp32.
    losses = F.cross_entropy(logits[:, :-1][tracked].float(), labels[tracked], reduction="none")
    pos = tracked.nonzero()
    sums = losses.new_zeros((labels.shape[0], len(weights)))
    counts = losses.new_zeros(sums.shape)
    indices = (pos[:, 0], groups[tracked])
    sums.index_put_(indices, losses, accumulate=True)
    counts.index_put_(indices, torch.ones_like(losses), accumulate=True)
    means = sums / counts.clamp_min(1)
    w_main = counts[:, :-1].gt(0) * losses.new_tensor(weights[:-1])
    if not bool(w_main.sum(dim=1).gt(0).all()):
        raise ValueError("missing all factual/label groups")
    loss = (w_main*means[:, :-1]).sum(dim=1) / w_main.sum(dim=1)
    return (loss + weights[-1]*means[:, -1]).mean()
