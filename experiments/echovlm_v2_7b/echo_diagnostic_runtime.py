"""Frozen EchoVLM exact candidate and decoder state diagnostics."""
from __future__ import annotations

import inspect
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

BASELINE = Path(__file__).resolve().parent.parent / "qwen35_baseline"
if str(BASELINE) not in sys.path:
    sys.path.insert(1, str(BASELINE))

LABELS = ("ACC", "BCA", "MEC", "PA", "Warthin")
CONDITIONS = ("full", "clinical_only", "image_only", "bmode_clinical", "cdfi_clinical")


def build_messages(record, condition):
    from PIL import Image
    from data_pipeline import SYSTEM_CLASSIFY, make_messages
    from dual_image_io import load_bmode

    if condition not in CONDITIONS:
        raise ValueError(f"Unknown input condition: {condition}")
    cdfi = None
    if condition in {"full", "image_only", "cdfi_clinical"}:
        with Image.open(record["image_path"]) as image:
            cdfi = image.convert("RGB")
    if condition == "full":
        return make_messages(record, cdfi, "classify")
    content = []
    if condition in {"image_only", "bmode_clinical"}:
        content += [{"type": "text", "text": "图像1：二维灰阶超声（B-mode）。"},
                    {"type": "image", "image": load_bmode(record)}]
    if cdfi is not None:
        index = 2 if condition == "image_only" else 1
        content += [{"type": "text", "text": f"图像{index}：彩色多普勒血流成像（CDFI）。"},
                    {"type": "image", "image": cdfi}]
    instruction = "任务：判断肿瘤病理亚型，只输出一个类别代码。"
    if condition != "image_only":
        clinical = str(record.get("outpatient_text", "")).strip()
        instruction = f"门诊初诊信息：{clinical}\n{instruction}"
    content.append({"type": "text", "text": instruction})
    available = {
        "clinical_only": "门诊初诊信息",
        "image_only": "二维灰阶超声（B-mode）和彩色多普勒血流成像（CDFI）",
        "bmode_clinical": "门诊初诊信息和二维灰阶超声（B-mode）",
        "cdfi_clinical": "门诊初诊信息和彩色多普勒血流成像（CDFI）",
    }[condition]
    system = SYSTEM_CLASSIFY.replace("门诊初诊信息、二维灰阶超声（B-mode）和彩色多普勒血流成像（CDFI）", available, 1)
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def candidate_tokens(tokenizer, rendered):
    prefix = tokenizer.encode(rendered, add_special_tokens=False)
    out = []
    special = set(tokenizer.all_special_ids)
    for label in LABELS:
        joined = tokenizer.encode(rendered + label, add_special_tokens=False)
        suffix = tuple(joined[len(prefix):])
        if joined[:len(prefix)] != prefix or not suffix or special.intersection(suffix):
            raise ValueError(f"Unstable or special-token candidate suffix: {label}")
        out.append(suffix)
    if len(set(out)) != len(out):
        raise ValueError("Candidate tokens collide")
    return tuple(out)


def _decoder(model):
    root = model.model
    for obj in (getattr(root, "language_model", None), root):
        if obj is not None and hasattr(obj, "layers") and hasattr(obj, "norm"):
            return obj
    raise ValueError("Could not find the EchoVLM decoder layers and final norm")


def _extend_inputs(prompt, suffix):
    result = dict(prompt)
    if not suffix:
        return result
    ids = prompt["input_ids"]
    result["input_ids"] = torch.cat((ids, ids.new_tensor([suffix])), dim=1)
    for key, fill in (("attention_mask", 1), ("mm_token_type_ids", 0), ("token_type_ids", 0)):
        if key in prompt:
            value = prompt[key]
            result[key] = torch.cat((value, value.new_full((1, len(suffix)), fill)), dim=1)
    if "position_ids" in prompt:
        raise ValueError("Expected EchoVLM to infer multimodal position IDs")
    return result


class EchoDiagnosticRuntime:
    def __init__(self, model, processor, *, vocab_chunk=8192, max_prompt_tokens=8192):
        self.model, self.processor = model.eval().requires_grad_(False), processor
        self.base = model.get_base_model() if hasattr(model, "peft_config") else model
        self.decoder = _decoder(self.base)
        self.device = self.base.get_input_embeddings().weight.device
        self.head = self.base.get_output_embeddings()
        self.layers = tuple(self.decoder.layers)
        self.num_layers = len(self.layers)
        self.candidates = LABELS
        self.vocab_chunk, self.max_prompt_tokens = vocab_chunk, max_prompt_tokens
        if min(vocab_chunk, max_prompt_tokens, self.num_layers) < 1:
            raise ValueError("Invalid diagnostic dimensions")
        params = inspect.signature(self.base.forward).parameters
        self.keep_kw = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)

    @classmethod
    def from_pretrained(cls, model_dir, adapter_path, **kwargs):
        from peft import PeftModel
        from transformers import AutoProcessor
        from model_utils import load_echovlm_model

        adapter = Path(adapter_path)
        source = adapter if any((adapter / n).is_file() for n in ("processor_config.json", "preprocessor_config.json")) else model_dir
        processor = AutoProcessor.from_pretrained(str(source), local_files_only=True,
                                                  min_pixels=64 * 28**2, max_pixels=256 * 28**2)
        base = load_echovlm_model(Path(model_dir), training=False, force_gpu=True)
        model = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=False, local_files_only=True)
        return cls(model, processor, **kwargs)

    def _project(self, states, targets):
        norm = self.decoder.norm
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
        if eps is None or not hasattr(norm, "weight") or "rms" not in type(norm).__name__.lower():
            raise ValueError("Expected a final RMSNorm")
        x = states.to(device=self.head.weight.device, dtype=torch.float32)
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * norm.weight.float().to(x.device)
        targets = targets.to(x.device)
        weight, bias = self.head.weight, getattr(self.head, "bias", None)
        logz = x.new_full(x.shape[:-1], -torch.inf)
        for start in range(0, weight.shape[0], self.vocab_chunk):
            stop = min(weight.shape[0], start + self.vocab_chunk)
            logits = F.linear(x, weight[start:stop].float(), None if bias is None else bias[start:stop].float())
            logz = torch.logaddexp(logz, logits.logsumexp(-1))
        selected = (x * weight[targets].float()).sum(-1)
        return selected + (0 if bias is None else bias[targets].float()) - logz

    @torch.inference_mode()
    def score(self, record, condition="full"):
        from transformers_compat import apply_echovlm_chat_template

        messages = build_messages(record, condition)
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = candidate_tokens(self.processor.tokenizer, rendered)
        prompt = {k: v.to(self.device) for k, v in apply_echovlm_chat_template(self.processor, messages, True).items()}
        n = prompt["input_ids"].shape[1]
        if prompt["input_ids"].shape[0] != 1 or n < 1 or n > self.max_prompt_tokens:
            raise ValueError(f"Invalid prompt batch/token count: {n}")
        groups = defaultdict(list)
        for k, suffix in enumerate(ids):
            groups[suffix[:-1]].append(k)
        # Extract the external-probe state with no label tokens in this forward.
        branches = [(), *(branch for branch in groups if branch)]
        native = prompt["input_ids"].new_empty(len(ids), dtype=torch.float32)
        lens = native.new_empty((self.num_layers, len(ids)))
        first_states = None
        state_slices, target_slices, indexed = [], [], []
        for branch in branches:
            steps = len(branch) + 1
            inputs = _extend_inputs(prompt, branch)
            captured = {}
            handles = []
            def capture(index):
                def hook(_module, _args, result):
                    hidden = result[0] if isinstance(result, (tuple, list)) else result
                    captured[index] = hidden[0, n - 1:n - 1 + steps].clone()
                return hook
            try:
                for i, layer in enumerate(self.layers):
                    handles.append(layer.register_forward_hook(capture(i)))
                keep = {self.keep_kw: steps} if self.keep_kw else {}
                output = self.model(**inputs, use_cache=False, return_dict=True, **keep)
            finally:
                for h in handles:
                    h.remove()
            hidden = torch.stack([captured[i] for i in range(self.num_layers)])
            if not branch:
                first_states = hidden[:, 0, :].float().cpu().numpy()
            native_logprobs = output.logits[0, -steps:].float().log_softmax(-1)
            for k in groups[branch]:
                target = torch.as_tensor(ids[k], device=native_logprobs.device)
                native[k] = native_logprobs.gather(-1, target[:, None]).sum()
                state_slices.append(hidden)
                target_slices.append(target)
                indexed.append((k, steps))
        projected = self._project(torch.cat(state_slices, dim=1), torch.cat(target_slices))
        offset = 0
        for k, steps in indexed:
            lens[:, k] = projected[:, offset:offset + steps].sum(-1)
            offset += steps
        if not (torch.isfinite(native).all() and torch.isfinite(lens).all()):
            raise ValueError("Non-finite EchoVLM scores")
        native, lens = native.cpu().numpy(), lens.cpu().numpy()
        return dict(states=first_states, native=native, fp32=lens[-1].copy(), lens=lens,
                    candidate_ids=ids, prompt_tokens=n,
                    parity_max_abs=float(abs(native-lens[-1]).max()),
                    parity_top_changed=bool(native.argmax() != lens[-1].argmax()))
