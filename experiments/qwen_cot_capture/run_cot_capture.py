#!/usr/bin/env python3
"""Capture observable Qwen3.5 diagnostic rationales on MCIAI Fold0 holdouts."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
import tempfile

# The existing baseline helpers use sibling imports inside their directory.
# Reuse them without moving or changing earlier experiments.
_BASELINE_DIR = Path(__file__).resolve().parents[1] / "qwen35_baseline"
sys.path.insert(0, str(_BASELINE_DIR))

LABELS = ("ACC", "BCA", "MEC", "PA", "Warthin")
PROTOCOL = "dual_bmode_cdfi_clinical_v1"
COUNTS = {"validation": 79, "test": 80}
SYSTEM = """你是唾液腺超声研究中的辅助分析模型。仅依据给出的灰阶超声、CDFI和门诊初诊文本，先记录证据，再比较候选亚型并给出一个预测。不要使用或猜测未提供的报告与病理结果。图像不可评估的特征应明确标为不可评估，不把初诊文本的描述冒充图像所见。
最终回答输出一个 JSON 对象，按顺序包含以下键：
"evidence_observation": {"bmode": "灰阶所见与局限", "cdfi": "血流所见与局限", "clinical": "初诊所见与局限"}；
"differential_reasoning": "综合三类证据，比较最可能的候选及主要替代亚型，说明各自支持、反对和不确定的证据"；
"tumor_subtype": "以下其中一个类别代码：ACC、BCA、MEC、PA、Warthin"。
不要在最终 JSON 外添加任何答复格式或说明。"""


@dataclass(frozen=True)
class Query:
    case_id: str
    clinical: str
    bmode: str
    cdfi: str


def messages_for(clinical, bmode, cdfi):
    def txt(s):
        return {"type": "text", "text": s}
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [
            txt("图像1：二维灰阶超声（B-mode）。"), {"type": "image", "image": bmode},
            txt("图像2：彩色多普勒血流成像（CDFI）。"), {"type": "image", "image": cdfi},
            txt("门诊初诊信息（不是超声报告）：\n" + clinical.strip()),
        ]},
    ]


def parse_generation(raw, *, prefilled_open=False):
    """Separate native think text from the visible answer without changing raw."""
    s = raw.strip()
    native, state = None, "absent"
    if prefilled_open or s.startswith("<think>"):
        if s.startswith("<think>"):
            s = s.removeprefix("<think>")
        native, stop, s = s.partition("</think>")
        state = ("closed" if native.strip() else "empty") if stop else "unclosed"
    elif "</think>" in s or "<think>" in s:
        state = "unexpected_marker"
    result = dict(native_think=native, native_think_status=state,
                  evidence_observation=None, differential_reasoning=None, tumor_subtype=None)
    if state in ("unclosed", "unexpected_marker"):
        return dict(result, parse_status="invalid_think_boundary")
    # Clean answer-only special end markers, without altering the archived decode.
    s = re.sub(r"(?:\s*<\|(?:im_end|endoftext)\|>)+\s*$", "", s).strip()
    if s.startswith("\x60\x60\x60"):
        fenced = re.fullmatch(r"\x60{3}(?:json)?\s*([\s\S]*?)\s*\x60{3}", s)
        if fenced:
            s = fenced[1]
    try:
        obj = json.loads(s)
    except (ValueError, RecursionError):
        return dict(result, parse_status="invalid_json")
    if not isinstance(obj, dict):
        return dict(result, parse_status="invalid_json")
    obs = obj.get("evidence_observation")
    reason = obj.get("differential_reasoning")
    label = obj.get("tumor_subtype")
    result["evidence_observation"] = obs
    result["differential_reasoning"] = reason
    result["tumor_subtype"] = label
    nonempty = lambda x: isinstance(x, str) and bool(x.strip())
    valid_fields = (isinstance(obs, dict) and all(nonempty(obs.get(k)) for k in ("bmode", "cdfi", "clinical"))
                    and nonempty(reason))
    status = "invalid_subtype" if not isinstance(label, str) or label not in LABELS else "complete" if valid_fields else "missing_sections"
    return dict(result, parse_status=status)


def generation_record(raw, ids, eos, cap, *, prefilled_open=False, answer_text=None):
    if ids and ids[-1] in eos:
        finish = "eos"
    elif len(ids) >= cap:
        finish = "max_new_tokens"
    else:
        finish = "unknown"
    return dict(raw_generation=raw, generated_token_ids=ids, generated_tokens=len(ids),
                finish_reason=finish, possibly_truncated=finish != "eos",
                template_prefilled_open_think=prefilled_open,
                **parse_generation(raw if answer_text is None else answer_text, prefilled_open=prefilled_open))


def select_splits(validation, test, args):
    cohorts = {"validation": validation, "test": test}
    for name, expected in COUNTS.items():
        if len(cohorts[name]) != expected:
            raise ValueError(f"Fold0 {name} must have {expected} original cases; got {len(cohorts[name])}")
    return {k: rows[:args.smoke_count] if args.smoke_count else rows
            for k, rows in cohorts.items() if args.eval_split in ("both", k)}


def read_inputs(args):
    from run_llm_probe import read_fold
    _, val, test = read_fold(args.manifest, args.splits, 0, True, include_validation=True)
    return {split: [(c.case_id, Query(c.case_id, c.clinical, c.bmode, c.cdfi)) for c in group]
            for split, group in select_splits(val, test, args).items()}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def file_signature(path):
    st = path.stat()
    return [path.name, st.st_size, st.st_mtime_ns]


def checkpoint_signature(path):
    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix in
                   {".json", ".jinja", ".safetensors", ".bin", ".txt", ".model"})
    if not files:
        raise ValueError(f"No model or tokenizer files found: {path}")
    return [file_signature(p) + ([sha(p)] if p.suffix not in {".safetensors", ".bin"} else [])
            for p in files]


def run_identity(args, cohorts):
    cfg = json.loads(args.run_config.read_text(encoding="utf-8"))
    if (cfg.get("input_protocol") != PROTOCOL or cfg.get("fold") != 0
            or cfg.get("finetune_mode") != "bf16_lora" or cfg.get("precision") not in ("bf16", "bfloat16")
            or cfg.get("model_id") != "Qwen/Qwen3.5-9B"):
        raise ValueError("Expected original Fold0 Qwen3.5-9B BF16 dual-v1 run metadata")
    if not (args.adapter_path / "adapter_config.json").is_file() or not any(
            (args.adapter_path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        raise ValueError("Expected a local PEFT LoRA adapter checkpoint")
    return dict(
        schema=1, runner_sha256=sha(Path(__file__)), prompt_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),
        protocol=PROTOCOL, fold=0, checkpoint_label=args.checkpoint_label,
        model_dir=str(args.model_dir.resolve()), adapter_path=str(args.adapter_path.resolve()),
        model_files=checkpoint_signature(args.model_dir), adapter_files=checkpoint_signature(args.adapter_path),
        manifest_sha256=sha(args.manifest), split_sha256=sha(args.splits),
        run_config_sha256=sha(args.run_config), mode=args.thinking, do_sample=False,
        max_new_tokens=args.max_new_tokens, max_prompt_tokens=args.max_prompt_tokens, smoke_count=args.smoke_count,
        dependency_versions={p: version(p) for p in ("torch", "transformers", "peft")},
        cases={split: [{"case_id": cid, "bmode_sha256": sha(Path(q.bmode)), "cdfi_sha256": sha(Path(q.cdfi))}
                       for cid, q in group] for split, group in cohorts.items()},
    )


class Runtime:
    def __init__(self, args):
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor
        from model_utils import load_qwen_model

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Real inference requires a BF16-capable CUDA GPU")
        self.torch, self.args = torch, args
        self.processor = AutoProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
        base = load_qwen_model(args.model_dir, "bf16_lora", training=False, force_gpu=True)
        self.model = PeftModel.from_pretrained(base, str(args.adapter_path), is_trainable=False,
                                              local_files_only=True).requires_grad_(False).eval()
        w = self.model.get_input_embeddings().weight
        if w.device.type != "cuda" or w.dtype != torch.bfloat16:
            raise RuntimeError("Unexpected model placement or precision")
        self.device = w.device
        config = self.model.generation_config
        eos = config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos or [])
        if not self.eos:
            raise RuntimeError("Snapshot generation_config does not specify EOS")
        self.pad = config.pad_token_id
        if self.pad is None:
            self.pad = self.processor.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.eos[0]

    def __call__(self, q):
        from PIL import Image
        from dual_image_io import load_bmode

        bmode = load_bmode({"case_id": q.case_id, "image_path": q.cdfi, "volume_path": q.bmode})
        with Image.open(q.cdfi) as im:
            cdfi = im.convert("RGB")
        messages = messages_for(q.clinical, bmode, cdfi)
        kwargs = dict(add_generation_prompt=True)
        p = self.processor
        render = lambda enabled: p.apply_chat_template(messages, tokenize=False, enable_thinking=enabled, **kwargs)
        on, off = render(True), render(False)
        if on == off or not on.rstrip().endswith("<think>") or off.rstrip().endswith("<think>"):
            raise RuntimeError("Local chat template did not expose distinct native thinking on/off prompts")
        enabled = self.args.thinking == "native"
        rendered = on if enabled else off
        x = p.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt",
                                  enable_thinking=enabled, **kwargs)
        n = x["input_ids"].shape[-1]
        if (tuple(x["input_ids"].shape) != (1, n) or not 1 <= n <= self.args.max_prompt_tokens
                or tuple(x["image_grid_thw"].shape) != (2, 3) or not bool(x["attention_mask"].all())):
            raise ValueError("Expected one unpadded prompt with two images within the token budget")
        with self.torch.inference_mode():
            output = self.model.generate(**x.to(self.device), do_sample=False, num_beams=1,
                                         max_new_tokens=self.args.max_new_tokens, pad_token_id=self.pad,
                                         eos_token_id=self.eos, use_cache=True, return_dict_in_generate=False)
        ids = output[0, n:].tolist()
        if not ids:
            raise RuntimeError("Model generated zero tokens")
        raw = p.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        content_ids = ids[:-1] if ids[-1] in self.eos else ids
        answer = p.tokenizer.decode(content_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return dict(prompt_tokens=n, eos_token_ids=self.eos, pad_token_id=self.pad,
                    **generation_record(raw, ids, self.eos, self.args.max_new_tokens,
                                        prefilled_open=rendered.rstrip().endswith("<think>"), answer_text=answer))


def atomic_json(path, obj, *, lines=False):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".partial-", delete=False) as f:
        temp = Path(f.name)
        try:
            if lines:
                for row in obj:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            else:
                json.dump(obj, f, ensure_ascii=False, indent=2)
                f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def run(args, cohorts, identity, runtime_factory=Runtime):
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    # flock is advisory; run only one writer per Drive output directory.
    with (root / ".cot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = root / "cot_run_config.json"
        if meta.exists():
            if not args.resume:
                raise ValueError("Existing CoT run: pass --resume or use a fresh output directory")
            if json.loads(meta.read_text(encoding="utf-8")) != identity:
                raise ValueError("Resume refused: inputs, checkpoint, cohort or settings changed")
        else:
            if any(not (p.name == ".cot.lock" or p.name.startswith(".partial-")) for p in root.iterdir()):
                raise ValueError("Output directory is not empty and has no CoT run manifest")
            atomic_json(meta, identity)
        runtime = None
        split_summary = {}
        for split, group in cohorts.items():
            out = root / split
            cache = out / "cases"
            cache.mkdir(parents=True, exist_ok=True)
            rows = []
            for index, (cid, q) in enumerate(group, 1):
                path = cache / f"{index:04d}.json"
                if path.exists():
                    row = json.loads(path.read_text(encoding="utf-8"))
                    if (row["case_id"], row["split"]) != (cid, split) or "raw_generation" not in row:
                        raise ValueError(f"Malformed cache entry: {split}/{index}")
                else:
                    if runtime is None:
                        runtime = runtime_factory(args)
                    row = dict(case_id=cid, split=split, **runtime(q))
                    atomic_json(path, row)
                rows.append(row)
                print(f"{split}: {index}/{len(group)} [{row['finish_reason']}/{row['parse_status']}]", flush=True)
            atomic_json(out / "cot_predictions.jsonl", rows, lines=True)
            split_summary[split] = dict(rows=len(rows), finish_counts=dict(Counter(r["finish_reason"] for r in rows)),
                                         parse_counts=dict(Counter(r["parse_status"] for r in rows)),
                                         native_think_counts=dict(Counter(r["native_think_status"] for r in rows)),
                                         complete_eos=sum(r["parse_status"] == "complete" and
                                                          r["finish_reason"] == "eos" for r in rows))
        atomic_json(root / "cot_run_summary.json", dict(smoke=bool(args.smoke_count), splits=split_summary))


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "splits", "model-dir", "adapter-path", "run-config", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--checkpoint-label", required=True)
    p.add_argument("--eval-split", choices=("validation", "test", "both"), default="both")
    p.add_argument("--thinking", choices=("native", "explicit-only"), default="native")
    p.add_argument("--max-new-tokens", type=positive_int, default=3072)
    p.add_argument("--max-prompt-tokens", type=positive_int, default=4096)
    p.add_argument("--smoke-count", type=positive_int, help="First N examples per selected split; use a separate directory")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if args.smoke_count and args.smoke_count >= min(COUNTS.values()):
        p.error("smoke must be smaller than the holdout splits")
    cohorts = read_inputs(args)
    run(args, cohorts, run_identity(args, cohorts))


if __name__ == "__main__":
    main()
