#!/usr/bin/env python3
"""Independent BF16 batched Qwen CoT runner; preserve the serial protocol and outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
from time import perf_counter

import run_cot_capture as serial


def clip_at_eos(ids, eos):
    for i, token in enumerate(ids):
        if token in eos:
            return ids[:i + 1]
    return ids


def progress_snapshot(ids_batch, eos, elapsed, *, done=False):
    tokens = sum(len(clip_at_eos(ids, eos)) for ids in ids_batch)
    return dict(state="complete" if done else "generating",
                decode_steps=max(map(len, ids_batch), default=0),
                generated_tokens=tokens,
                active_cases=0 if done else sum(not any(t in eos for t in ids) for ids in ids_batch),
                elapsed_seconds=round(elapsed, 2),
                output_tokens_per_second=round(tokens / elapsed, 2) if elapsed > 0 else 0.0)


class Progress:
    """Generation callback that samples only every 32 steps and never stops rows."""

    def __init__(self, torch, width, eos, path, context, *, interval=32):
        self.torch, self.width, self.eos = torch, width, set(eos)
        self.path, self.context, self.interval = path, context, interval
        self.start = perf_counter()

    def publish(self, ids_batch, *, done=False):
        elapsed = perf_counter() - self.start
        serial.atomic_json(self.path, {**self.context, **progress_snapshot(
            ids_batch, self.eos, elapsed, done=done)})

    def __call__(self, input_ids, scores, **kwargs):
        steps = input_ids.shape[-1] - self.width
        if steps > 0 and steps % self.interval == 0:
            self.publish(input_ids[:, self.width:].tolist())
        return self.torch.zeros(input_ids.shape[0], dtype=self.torch.bool, device=input_ids.device)


def collate(torch, examples, pad_id):
    sequence = {"input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"}
    vision = {"pixel_values", "image_grid_thw"}
    keys = set(examples[0])
    if keys - sequence - vision or not {"input_ids", "attention_mask", *vision} <= keys:
        raise ValueError(f"Unexpected processor tensor keys: {sorted(keys)}")
    width = max(x["input_ids"].shape[-1] for x in examples)
    for x in examples:
        n = x["input_ids"].shape[-1]
        if set(x) != keys or any(tuple(x[k].shape) != (1, n) for k in keys & sequence):
            raise ValueError("Processor returned inconsistent sequence shapes or keys")
    out = {}
    for k in keys:
        pieces = []
        for x in examples:
            t = x[k]
            if k in sequence:
                t = torch.nn.functional.pad(t, (width - t.shape[-1], 0),
                                            value=pad_id if k == "input_ids" else 0)
            pieces.append(t)
        out[k] = torch.cat(pieces, dim=0)
    return out, width


class BatchedRuntime(serial.Runtime):
    def __init__(self, args):
        super().__init__(args)
        if args.merge_lora:
            # Only in-memory. Merging in BF16 changes rounding and can change greedy trajectories.
            self.model = self.model.merge_and_unload(safe_merge=True).eval()

    def prepare(self, q):
        from PIL import Image
        from dual_image_io import load_bmode

        bmode = load_bmode({"case_id": q.case_id, "image_path": q.cdfi, "volume_path": q.bmode})
        with Image.open(q.cdfi) as image:
            cdfi = image.convert("RGB")
        messages = serial.messages_for(q.clinical, bmode, cdfi)
        p = self.processor
        on, off = [p.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=enabled) for enabled in (True, False)]
        if on == off or not on.rstrip().endswith("<think>") or off.rstrip().endswith("<think>"):
            raise RuntimeError("Local chat template did not expose distinct native thinking on/off prompts")
        enabled = self.args.thinking == "native"
        x = p.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                  return_dict=True, return_tensors="pt", enable_thinking=enabled)
        n = x["input_ids"].shape[-1]
        if (tuple(x["input_ids"].shape) != (1, n) or not 1 <= n <= self.args.max_prompt_tokens
                or tuple(x["image_grid_thw"].shape) != (2, 3) or not bool(x["attention_mask"].all())):
            raise ValueError("Expected one unpadded prompt with two images within the token budget")
        return x, n, enabled

    def batch(self, queries, *, progress_context=None):
        torch = self.torch
        start = perf_counter()
        prepared = [self.prepare(q) for q in queries]
        x, width = collate(torch, [v[0] for v in prepared], self.pad)
        x = {k: v.to(self.device) for k, v in x.items()}
        # Native generate maintains multimodal RoPE, recurrent state and KV cache.
        # The shared prompt width is excluded from each returned token sequence.
        gen_kwargs = {}
        monitor = None
        if self.args.progress_file is not None:
            from transformers import StoppingCriteriaList

            monitor = Progress(torch, width, self.eos, self.args.progress_file, progress_context or {})
            monitor.publish([[] for _ in queries])
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([monitor])
        with torch.inference_mode():
            out = self.model.generate(**x, do_sample=False, num_beams=1, use_cache=True,
                                      eos_token_id=self.eos, pad_token_id=self.pad,
                                      max_new_tokens=self.args.max_new_tokens, return_dict_in_generate=False,
                                      **gen_kwargs)
            ids_batch = out[:, width:].tolist()
        elapsed = perf_counter() - start
        if monitor is not None:
            monitor.publish(ids_batch, done=True)
        if len(ids_batch) != len(queries):
            raise RuntimeError("Generation returned unexpected number of sequences")
        rows = []
        for (_, n, prefilled), ids in zip(prepared, ids_batch, strict=True):
            ids = clip_at_eos(ids, self.eos)
            if not ids:
                raise RuntimeError("Model generated zero tokens")
            decode = lambda a: self.processor.tokenizer.decode(
                a, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            raw = decode(ids)
            answer = decode(ids[:-1] if ids[-1] in self.eos else ids)
            rows.append(dict(prompt_tokens=n, eos_token_ids=self.eos, pad_token_id=self.pad,
                             **serial.generation_record(raw, ids, self.eos, self.args.max_new_tokens,
                                                        prefilled_open=prefilled, answer_text=answer)))
        return rows, elapsed


def run(args, cohorts, identity, runtime_factory=BatchedRuntime):
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".cot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = root / "cot_run_config.json"
        if meta.exists():
            if not args.resume or json.loads(meta.read_text(encoding="utf-8")) != identity:
                raise ValueError("Resume refused: pass --resume with identical inputs/backend/settings or use a fresh directory")
        else:
            if any(p.name != ".cot.lock" and not p.name.startswith(".partial-") for p in root.iterdir()):
                raise ValueError("Output directory is not empty and has no manifest")
            serial.atomic_json(meta, identity)
        runtime = None
        summaries = {}
        for split, group in cohorts.items():
            out = root / split
            cache = out / "cases"
            cache.mkdir(parents=True, exist_ok=True)
            rows = []
            for start in range(0, len(group), args.batch_size):
                batch = group[start:start + args.batch_size]
                paths = [cache / f"{i + 1:04d}.json" for i in range(start, start + len(batch))]
                saved = [json.loads(p.read_text(encoding="utf-8")) if p.exists() else None for p in paths]
                for (cid, _), row in zip(batch, saved, strict=True):
                    if row is not None and ((row["case_id"], row["split"]) != (cid, split)
                                            or "generated_token_ids" not in row or row["batch_start"] != start + 1):
                        raise ValueError(f"Malformed cached row: {split}/{start + 1}")
                if any(row is None for row in saved):
                    progress_context = dict(split=split, batch_start=start + 1,
                                            batch_end=start + len(batch), split_total=len(group))
                    if args.progress_file is not None:
                        serial.atomic_json(args.progress_file, {**progress_context, "state": "preparing"})
                    if runtime is None:
                        runtime = runtime_factory(args)
                    try:
                        if args.progress_file is None:
                            generated, elapsed = runtime.batch([q for _, q in batch])
                        else:
                            generated, elapsed = runtime.batch([q for _, q in batch],
                                                               progress_context=progress_context)
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower():
                            raise RuntimeError("Batch did not fit. Keep this directory; try a smaller --batch-size in a fresh directory.") from exc
                        raise
                    if len(generated) != len(batch):
                        raise ValueError("Runtime returned the wrong batch size")
                    for i, ((cid, _), gen, path) in enumerate(zip(batch, generated, paths, strict=True)):
                        row = dict(case_id=cid, split=split, batch_start=start + 1,
                                   batch_elapsed_seconds=elapsed, **gen)
                        if saved[i] is None:
                            serial.atomic_json(path, row)
                            saved[i] = row
                        elif saved[i]["generated_token_ids"] != row["generated_token_ids"]:
                            raise ValueError("Partial batch regeneration differed from saved row; keep this run separate")
                    print(f"{split}: {start + len(batch)}/{len(group)}; {elapsed:.1f}s; "
                          f"{sum(r['generated_tokens'] for r in generated)/elapsed:.2f} output tokens/s", flush=True)
                rows.extend(saved)
            serial.atomic_json(out / "cot_predictions.jsonl", rows, lines=True)
            seconds = sum(r["batch_elapsed_seconds"] for i, r in enumerate(rows) if i % args.batch_size == 0)
            tokens = sum(r["generated_tokens"] for r in rows)
            summaries[split] = dict(rows=len(rows), generated_tokens=tokens, batch_seconds=seconds,
                output_tokens_per_second=tokens / seconds,
                finish_counts=dict(Counter(r["finish_reason"] for r in rows)),
                parse_counts=dict(Counter(r["parse_status"] for r in rows)),
                native_think_counts=dict(Counter(r["native_think_status"] for r in rows)),
                complete_eos=sum(r["parse_status"] == "complete" and r["finish_reason"] == "eos" for r in rows))
        serial.atomic_json(root / "cot_run_summary.json", dict(smoke=bool(args.smoke_count), splits=summaries))


def compare(args, identity):
    if not args.serial_reference:
        return
    ref_cfg = json.loads((args.serial_reference / "cot_run_config.json").read_text(encoding="utf-8"))
    comparable = ("protocol", "fold", "checkpoint_label", "model_files", "adapter_files", "model_dir",
                  "adapter_path", "manifest_sha256", "split_sha256", "run_config_sha256", "prompt_sha256",
                  "max_new_tokens", "max_prompt_tokens", "mode", "do_sample")
    if any(ref_cfg.get(k) != identity[k] for k in comparable) or ref_cfg.get("backend"):
        raise ValueError("Serial comparison requires the same fixed input/checkpoint/prompt/cap; no optimized reference")
    stats = {}
    for split in identity["cases"]:
        fast_files = sorted((args.output_dir / split / "cases").glob("*.json"))
        per_case = []
        prev = None
        base_interval = 0.0
        base_tokens = 0
        for path in fast_files:
            baseline = args.serial_reference / split / "cases" / path.name
            if not baseline.exists():
                prev = None
                continue
            before = json.loads(baseline.read_text(encoding="utf-8"))
            after = json.loads(path.read_text(encoding="utf-8"))
            if before["case_id"] != after["case_id"] or before["split"] != split:
                raise ValueError("Serial reference order or case identity differs")
            mtime = baseline.stat().st_mtime
            if prev is not None and mtime > prev:
                base_interval += mtime - prev
                base_tokens += before["generated_tokens"]
            prev = mtime
            per_case.append(dict(index=path.stem, serial_tokens=before["generated_tokens"],
                                 batched_tokens=after["generated_tokens"],
                                 same_tokens=before["generated_token_ids"] == after["generated_token_ids"],
                                 same_valid_subtype=before["tumor_subtype"] is not None
                                                    and before["tumor_subtype"] == after["tumor_subtype"],
                                 both_valid=before["parse_status"] == after["parse_status"] == "complete",
                                 same_finish=(before["finish_reason"], before["parse_status"]) ==
                                             (after["finish_reason"], after["parse_status"])))
        stats[split] = dict(overlap=len(per_case), serial_estimated_tokens_per_second=(
            base_tokens / base_interval if base_interval else None), cases=per_case)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    serial.atomic_json(args.output_dir / "serial_comparison.json", stats)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "splits", "model-dir", "adapter-path", "run-config", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--checkpoint-label", required=True)
    p.add_argument("--eval-split", choices=("validation", "test", "both"), default="both")
    p.add_argument("--thinking", choices=("native", "explicit-only"), default="native")
    p.add_argument("--max-new-tokens", type=serial.positive_int, default=6144)
    p.add_argument("--max-prompt-tokens", type=serial.positive_int, default=4096)
    p.add_argument("--smoke-count", type=serial.positive_int)
    p.add_argument("--batch-size", type=serial.positive_int, default=4)
    p.add_argument("--merge-lora", action="store_true")
    p.add_argument("--serial-reference", type=Path)
    p.add_argument("--progress-file", type=Path, help="Optional separate JSON status file; refreshed every 32 decode steps")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if args.smoke_count and args.smoke_count >= min(serial.COUNTS.values()):
        p.error("smoke must be smaller than the holdout splits")
    if args.serial_reference and args.serial_reference.resolve() == args.output_dir.resolve():
        p.error("the serial reference and batched output must be distinct")
    if args.progress_file:
        args.progress_file = args.progress_file.resolve()
        if args.progress_file.suffix != ".json" or not args.progress_file.parent.is_dir():
            p.error("--progress-file must be a .json file in an existing directory")
        if args.progress_file.is_relative_to(args.output_dir.resolve()):
            p.error("--progress-file must be outside the output directory")
    cohorts = serial.read_inputs(args)
    identity = serial.run_identity(args, cohorts)
    identity.update(backend="hf_bf16_leftpad_batched", batch_size=args.batch_size,
                    merge_lora=args.merge_lora, batch_runner_sha256=serial.sha(Path(__file__)))
    run(args, cohorts, identity)
    compare(args, identity)


if __name__ == "__main__":
    main()
