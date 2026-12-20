#!/usr/bin/env python3
"""Frozen Qwen3.5 answer-state probes and paired modality perturbations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROTOCOLS = {"dual-v1": "dual_bmode_cdfi_clinical_v1",
             "dual-v2": "dual_bmode_cdfi_clinical_v2", "single": None}
LABELS = ("BCA", "PA")
CONDS = ("baseline", "swap_bmode", "swap_cdfi")


@dataclass(frozen=True)
class Case:
    case_id: str
    patient_id: str
    gland: str
    subtype: str
    clinical: str
    cdfi: str
    bmode: str

    @property
    def target(self):
        return self.gland == "PG" and self.subtype in LABELS


@dataclass
class Result:
    states: np.ndarray  # decoder block outputs at the last prompt token: layer × width
    scores: tuple[float, float]
    candidate_ids: tuple[tuple[int, ...], tuple[int, ...]]
    layout: object
    resized: bool = False

    @property
    def margin(self):
        return self.scores[0] - self.scores[1]


def read_fold(manifest, splits, fold, dual, *, include_validation=False):
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        keys = {"case_id", "patient_id", "gland_code", "subtype", "outpatient_text", "image_path"}
        if dual:
            keys.add("volume_path")
        if not keys <= set(reader.fieldnames or []):
            raise ValueError(f"Missing manifest columns: {sorted(keys - set(reader.fieldnames or []))}")
        cases = {}
        for row in reader:
            cid, pid = row["case_id"].strip(), row["patient_id"].strip()
            if not cid or not pid or cid in cases:
                raise ValueError("Blank or duplicate case ID, or blank patient ID")
            cases[cid] = Case(cid, pid, row["gland_code"].strip(), row["subtype"].strip(),
                              row["outpatient_text"], row["image_path"], row.get("volume_path", ""))
    spec = json.loads(splits.read_text(encoding="utf-8"))["folds"][str(fold)]
    groups = []
    seen_cases, seen_patients = set(), set()
    for key in ("train_case_ids", "validation_case_ids", "test_case_ids"):
        ids = [str(x) for x in spec[key]]
        if len(set(ids)) != len(ids) or seen_cases.intersection(ids) or not set(ids) <= cases.keys():
            raise ValueError("Invalid, overlapping or duplicated split case IDs")
        group = [cases[x] for x in ids]
        patients = {c.patient_id for c in group}
        if patients & seen_patients:
            raise ValueError("Patient overlap across splits")
        seen_cases.update(ids)
        seen_patients.update(patients)
        groups.append(group)
    if set(cases) != seen_cases:
        raise ValueError("Fold does not completely cover manifest")
    return tuple(groups) if include_validation else (groups[0], groups[2])


def choose_donor(case, pool, modality, seed):
    # Selection depends on IDs, gland, modality, and seed only, not donor subtype.
    attr = {"bmode": "bmode", "cdfi": "cdfi"}[modality]
    candidates = [p for p in pool if p.gland == case.gland and p.patient_id != case.patient_id
                  and getattr(p, attr) and getattr(p, attr) != getattr(case, attr)]
    if not candidates:
        raise ValueError(f"No eligible {modality} donor for case {case.case_id}")

    def rank(p):
        key = json.dumps([seed, modality, case.case_id, p.case_id], ensure_ascii=False)
        return hashlib.sha256(key.encode()).hexdigest(), p.case_id

    return min(candidates, key=rank)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# Native classification prompts from 4d9df65 (dual v1) and c7c817f (single).
OLDER_SYSTEM = {
    "dual-v1": "你是唾液腺超声辅助分析模型。根据用户提供的门诊初诊信息、二维灰阶超声（B-mode）和彩色多普勒血流成像（CDFI），预测病理亚型。",
    "single": "你是唾液腺超声辅助分析模型。根据用户提供的门诊初诊信息、腺体部位和CDFI超声图像，预测病理亚型。",
}
OLDER_TAIL = "\n只允许从以下五个标签中选择一个，并且只输出标签代码，不输出解释或其他文字：\nACC、BCA、MEC、PA、Warthin。\n不得将病理标签或病理结果作为输入；不得臆造图像中不可见的特征。"


def prompt_messages(case, protocol, bmode, cdfi):
    from data_pipeline import SYSTEM_CLASSIFY, gland_name
    def text(value):
        return {"type": "text", "text": value}
    def image(value):
        return {"type": "image", "image": value}
    if protocol == "dual-v2":
        system = SYSTEM_CLASSIFY
        content = [text("输入1：图像1为二维灰阶超声（B-mode），用于观察病灶灰阶形态与回声特征。"),
                   image(bmode), text("输入2：图像2为彩色多普勒血流成像（CDFI），用于观察病灶血流特征。"),
                   image(cdfi), text(f"输入3：门诊初诊信息（临床文本，非超声报告）：\n{case.clinical.strip()}\n"
                                     "任务：综合图像1、图像2和门诊初诊信息，判断肿瘤病理亚型，只输出一个类别代码。")]
    else:
        system = OLDER_SYSTEM[protocol] + OLDER_TAIL
        clinical = f"门诊初诊信息：{case.clinical.strip()}\n任务：判断肿瘤病理亚型，只输出一个类别代码。"
        if protocol == "dual-v1":
            content = [text("图像1：二维灰阶超声（B-mode）。"), image(bmode),
                       text("图像2：彩色多普勒血流成像（CDFI）。"), image(cdfi), text(clinical)]
        else:
            content = [image(cdfi), text(f"腺体部位：{gland_name(case.gland)}（{case.gland}）。\n{clinical}")]
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def candidate_tokens(tokenizer, text):
    prefix = tokenizer.encode(text, add_special_tokens=False)
    out = []
    for label in LABELS:
        full = tokenizer.encode(text + label, add_special_tokens=False)
        ids = tuple(full[len(prefix):])
        if full[:len(prefix)] != prefix or not ids or tokenizer.decode(list(ids)) != label:
            raise ValueError(f"Candidate boundary is not stable for {label}")
        out.append(ids)
    if out[0] == out[1]:
        raise ValueError("Candidate token sequences are identical")
    return tuple(out)


class QwenDiagnostic:
    def __init__(self, args):
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor
        from model_utils import load_qwen_model

        self.torch, self.protocol = torch, args.protocol
        self.max_prompt_tokens = args.max_prompt_tokens
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Real evaluation needs a CUDA GPU with BF16 support")
        self.processor = AutoProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
        base = load_qwen_model(args.model_dir, "bf16_lora", training=False, force_gpu=True)
        self.layers = base.model.language_model.layers
        embedding = base.get_input_embeddings().weight
        self.device = embedding.device
        if embedding.dtype != torch.bfloat16 or not len(self.layers):
            raise RuntimeError("Unexpected model dtype or decoder layout")
        self.model = (PeftModel.from_pretrained(base, str(args.adapter_path), is_trainable=False,
                                                local_files_only=True)
                      if args.adapter_path else base)
        self.model.requires_grad_(False).eval()

    def __call__(self, case, modality=None, donor=None):
        from PIL import Image
        from data_pipeline import apply_chat_template
        from dual_image_io import load_bmode

        def get_image(c, kind):
            if kind == "bmode":
                return load_bmode({"case_id": c.case_id, "image_path": c.cdfi, "volume_path": c.bmode})
            with Image.open(c.cdfi) as raw:
                return raw.convert("RGB")

        cdfi = get_image(case, "cdfi")
        bmode = None if self.protocol == "single" else get_image(case, "bmode")
        resized = False
        if donor is not None:
            replacement = get_image(donor, modality)
            original = bmode if modality == "bmode" else cdfi
            resized = replacement.size != original.size
            if resized:
                replacement = replacement.resize(original.size, Image.Resampling.BILINEAR)
            if modality == "bmode":
                bmode = replacement
            else:
                cdfi = replacement
        messages = prompt_messages(case, self.protocol, bmode, cdfi)
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        try:
            rendered = self.processor.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            rendered = self.processor.apply_chat_template(messages, **kwargs)
        ids = candidate_tokens(self.processor.tokenizer, rendered)
        prompt = apply_chat_template(self.processor, messages, add_generation_prompt=True)
        return self._forward(prompt, ids, resized)

    def _forward(self, prompt, ids, resized):
        torch = self.torch
        tokens, grid = prompt["input_ids"], prompt["image_grid_thw"]
        expected_images = 1 if self.protocol == "single" else 2
        length = tokens.shape[-1]
        if tuple(tokens.shape) != (1, length) or not 1 <= length <= self.max_prompt_tokens:
            raise ValueError(f"Unexpected or oversize prompt: {tuple(tokens.shape)}")
        if tuple(grid.shape) != (expected_images, 3) or not bool(prompt["attention_mask"].all()):
            raise ValueError("Expected one unpadded prompt and the native number of image grids")
        layout = (length, tuple(map(tuple, grid.tolist())), hashlib.sha256(tokens.numpy().tobytes()).hexdigest())
        # Exact label-prefix likelihood. Multiple candidate continuations share one forward
        # invocation (batched), without putting the true answer into the common prefix.
        keep = max(map(len, ids))
        rows = len(ids) if keep > 1 else 1
        seq_len = length + keep - 1
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is None:
            raise ValueError("Tokenizer must define pad_token_id")
        extended = tokens.new_full((rows, seq_len), pad_id)
        extended[:, :length] = tokens
        mask = prompt["attention_mask"].new_zeros((rows, seq_len))
        for row, suffix in enumerate(ids[:rows]):
            added = len(suffix) - 1
            if added:
                extended[row, length:length + added] = tokens.new_tensor(suffix[:-1])
            mask[row, :length + added] = 1
        batch = {"input_ids": extended, "attention_mask": mask}
        for key, value in prompt.items():
            if key in batch:
                continue
            if key in {"mm_token_type_ids", "token_type_ids"}:
                extended_types = value.new_zeros((rows, seq_len))
                extended_types[:, :length] = value
                batch[key] = extended_types
            elif key in {"pixel_values", "image_grid_thw"}:
                batch[key] = torch.cat([value] * rows, dim=0) if rows > 1 else value
            else:
                raise ValueError(f"Unexpected processor tensor: {key}")
        batch = {k: value.to(self.device) for k, value in batch.items()}
        captured = [None] * len(self.layers)

        def make_hook(index):
            def capture(_layer, _inputs, output):
                value = output[0] if isinstance(output, (list, tuple)) else output
                captured[index] = value[0, length - 1].detach().clone()
            return capture

        hooks = []
        try:
            for i, layer in enumerate(self.layers):
                hooks.append(layer.register_forward_hook(make_hook(i)))
            with torch.inference_mode():
                output = self.model(**batch, return_dict=True, use_cache=False, logits_to_keep=keep)
                logits = output.logits[:, -keep:]
                if logits.shape[:2] != (rows, keep) or any(x is None for x in captured):
                    raise RuntimeError("Unexpected decision logits or incomplete decoder hook capture")
                scores = []
                for i, suffix in enumerate(ids):
                    row = i if rows > 1 else 0
                    steps = logits[row, :len(suffix)].float().log_softmax(dim=-1)
                    steps = steps.gather(1, steps.new_tensor(suffix, dtype=torch.long).view(-1, 1))
                    scores.append(float(steps.sum().item()))
                states = torch.stack(captured).float().cpu().numpy()
        finally:
            for hook in hooks:
                hook.remove()
        return Result(states, tuple(scores), ids, layout, resized)


def synthetic_fold():
    def make(tag, n):
        return [Case(f"{tag}{k}", f"{tag}_patient{k}", "PG", LABELS[k % 2], "synthetic",
                     f"cdfi_{tag}{k}", f"bmode_{tag}{k}") for k in range(n)]
    return make("train", 16), make("holdout", 8)


def synthetic_forward(case, modality=None, donor=None, *, single=False):
    def sign(c):
        return 1 if c.subtype == "BCA" else -1
    b = 0 if single else sign(donor) if modality == "bmode" else sign(case)
    c = sign(donor) if modality == "cdfi" else sign(case)
    states = np.array([[b, c], [b + c / 2, c], [b + c / 4, 0]], dtype=np.float32)
    margin = b + 0.25 * c
    return Result(states, (-2 + margin / 2, -2 - margin / 2), ((11,), (12,)), (5, ()))


def evaluate(train, test, forward, protocol, seed):
    train_targets = [c for c in train if c.target]
    targets = [c for c in test if c.target]
    for name, cohort in (("train", train_targets), ("test", targets)):
        if {c.subtype for c in cohort} != set(LABELS):
            raise ValueError(f"Both BCA and PA must be present in {name} PG cohort")
    conditions = CONDS if protocol != "single" else ("native_single",)
    donors = {(c.case_id, cond): choose_donor(c, test, cond.removeprefix("swap_"), seed)
              for c in targets for cond in conditions[1:]}
    train_results = [forward(c) for c in train_targets]
    states = {cond: [] for cond in conditions}
    margins = []
    expected_ids = train_results[0].candidate_ids

    def checked(r):
        if (r.candidate_ids != expected_ids or r.states.shape != train_results[0].states.shape
                or not np.isfinite(r.states).all() or not np.isfinite(r.scores).all()):
            raise ValueError("Unstable label sequence, state shape or non-finite forward output")
        return r

    for r in train_results:
        checked(r)
    for case in targets:
        control = checked(forward(case))
        for condition in conditions:
            donor = donors.get((case.case_id, condition))
            res = checked(forward(case, condition.removeprefix("swap_"), donor)) if donor else control
            if res.layout != control.layout:
                raise ValueError(f"Input shape or text token positions changed with {condition}")
            states[condition].append(res.states)
            margins.append(dict(case_id=case.case_id, patient_id=case.patient_id, truth=case.subtype,
                                condition=condition, donor_case_id=donor.case_id if donor else "",
                                donor_resized=res.resized, bca_logprob=res.scores[0], pa_logprob=res.scores[1],
                                margin=res.margin, baseline_minus_condition=control.margin-res.margin,
                                pair_prediction="BCA" if res.margin > 0 else "PA" if res.margin < 0 else "TIE",
                                prompt_tokens=res.layout[0]))
    train_stack = np.stack([r.states for r in train_results])
    test_stacks = {condition: np.stack(rows) for condition, rows in states.items()}
    y_train = [int(c.subtype == "BCA") for c in train_targets]
    y = np.array([int(c.subtype == "BCA") for c in targets])
    signed_y = 2 * y - 1
    layers = []
    for layer in range(train_stack.shape[1]):
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced",
                                                                    solver="liblinear", random_state=seed))
        probe.fit(train_stack[:, layer, :], y_train)
        baseline = probe.decision_function(test_stacks[conditions[0]][:, layer, :])
        for condition in conditions:
            decision = probe.decision_function(test_stacks[condition][:, layer, :])
            change = baseline - decision
            layers.append(dict(layer=layer + 1, condition=condition,
                               auroc=roc_auc_score(y, decision),
                               mean_abs_probe_shift=float(np.mean(np.abs(change))),
                               mean_truth_aligned_probe_shift=float(np.mean(signed_y * change)),
                               train_cases=len(y_train), test_cases=len(y), test_bca=int(y.sum())))
    summary = {"candidate_ids": dict(zip(LABELS, expected_ids)),
               "train_patients": len({c.patient_id for c in train_targets}),
               "test_patients": len({c.patient_id for c in targets}),
               "forward_calls": len(train_targets) + len(targets) * len(conditions),
               "conditions": {}}
    for condition in conditions:
        subset = [row for row in margins if row["condition"] == condition]
        delta = np.array([row["baseline_minus_condition"] for row in subset])
        summary["conditions"][condition] = {
            "endpoint_auroc": roc_auc_score(y, [row["margin"] for row in subset]),
            "mean_abs_margin_shift": float(np.mean(np.abs(delta))),
            "mean_truth_aligned_margin_shift": float(np.mean(signed_y * delta)),
            "pair_correct": sum(row["pair_prediction"] == row["truth"] for row in subset),
            "mean_delta_bca": float(delta[y == 1].mean()),
            "mean_delta_pa": float(delta[y == 0].mean()),
            "resized_donors": sum(int(row["donor_resized"]) for row in subset),
        }
    return layers, margins, summary


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_curve(path, rows):
    colors = {"baseline": "#1d4ed8", "swap_bmode": "#a21caf", "swap_cdfi": "#b45309", "native_single": "#1d4ed8"}
    n = max(row["layer"] for row in rows)
    chart = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 390" role="img" aria-label="Layer-wise BCA versus PA AUROC">',
             '<rect width="760" height="390" fill="white"/>',
             '<g font-family="sans-serif" font-size="13" fill="#172554">',
             '<text x="54" y="23" font-weight="bold">Qwen decoder: BCA versus PA AUROC</text>']
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = 320 - 280 * value
        dash = ' stroke-dasharray="4 4"' if value == 0.5 else ''
        chart += [f'<line x1="54" x2="574" y1="{yy:g}" y2="{yy:g}" stroke="#cbd5e1"{dash}/>',
                  f'<text x="16" y="{yy+4:g}">{value:g}</text>']
    for index in sorted({1, n, *range(5, n, 5)}):
        xx = 54 + 520 * (index-1)/max(1, n-1)
        chart.append(f'<text x="{xx:g}" y="341" text-anchor="middle">{index}</text>')
    for j, condition in enumerate(dict.fromkeys(row["condition"] for row in rows)):
        points = [(54 + 520*(row["layer"]-1)/max(1, n-1), 320 - 280*row["auroc"])
                  for row in rows if row["condition"] == condition]
        joined = ' '.join(f'{xx:.2f},{yy:.2f}' for xx, yy in points)
        color = colors[condition]
        chart += [f'<polyline points="{joined}" fill="none" stroke="{color}" stroke-width="2.2"/>',
                  f'<text x="596" y="{58+24*j}" fill="{color}">{html.escape(condition)}</text>']
        chart += [f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="2" fill="{color}"/>' for xx, yy in points]
    chart.append('<text x="320" y="372" text-anchor="middle">Decoder block (1-based, pre-final norm)</text></g></svg>')
    path.write_text("\n".join(chart), encoding="utf-8")


def validate_checkpoint(args):
    cfg = args.run_config
    if cfg is None and args.adapter_path:
        cfg = next((p / "metadata" / "run_config.json" for p in
                    (args.adapter_path, *list(args.adapter_path.parents)[:3])
                    if (p / "metadata" / "run_config.json").is_file()), None)
    metadata = {"protocol_source": "CLI declaration only", "checkpoint_kind": "merged_or_full_model"}
    if cfg:
        content = json.loads(cfg.read_text(encoding="utf-8"))
        saved = content.get("input_protocol")
        wanted = PROTOCOLS[args.protocol]
        if saved and ((wanted and saved != wanted) or (not wanted and str(saved).startswith("dual_"))):
            raise ValueError(f"Checkpoint protocol mismatch: {saved!r} vs {args.protocol!r}")
        if str(content.get("fold", args.fold)) != str(args.fold):
            raise ValueError("Checkpoint fold differs from requested evaluation fold")
        mode = content.get("finetune_mode", content.get("data", {}).get("finetune_mode"))
        if mode not in (None, "bf16_lora") or content.get("precision", "bfloat16") not in ("bfloat16", "bf16"):
            raise ValueError("Run metadata does not identify a BF16 checkpoint")
        metadata.update(protocol_source="run_config" if saved else "CLI declaration; no input_protocol in run_config",
                        run_config_sha256=digest(cfg), run_id=content.get("run_id"))
    if args.adapter_path:
        weights = args.adapter_path / "adapter_model.safetensors"
        config = args.adapter_path / "adapter_config.json"
        metadata.update(checkpoint_kind="peft_adapter", adapter_sha256=digest(weights),
                        adapter_config_sha256=digest(config))
    metadata["model_config_sha256"] = digest(args.model_dir / "config.json")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--run-config", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-prompt-tokens", type=int, default=8192)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("--output-dir must be empty or not exist")
    if args.synthetic:
        if any((args.manifest, args.splits, args.model_dir, args.adapter_path, args.run_config)):
            parser.error("--synthetic does not accept real input paths")
        train, test = synthetic_fold()
        forward = partial(synthetic_forward, single=args.protocol == "single")
        provenance = {}
    else:
        if not all((args.manifest, args.splits, args.model_dir)):
            parser.error("Real evaluation requires --manifest, --splits and --model-dir")
        provenance = validate_checkpoint(args)
        provenance.update(manifest_sha256=digest(args.manifest), splits_sha256=digest(args.splits))
        train, test = read_fold(args.manifest, args.splits, args.fold, args.protocol != "single")
        forward = QwenDiagnostic(args)
    layers, margins, summary = evaluate(train, test, forward, args.protocol, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.output_dir / "margins.csv", margins)
    write_table(args.output_dir / "layers.csv", layers)
    write_curve(args.output_dir / "layer_curve.svg", layers)
    config = dict(synthetic=args.synthetic, protocol=args.protocol, fold=args.fold, seed=args.seed,
                  score="BCA minus PA exact label-prefix sequence log probability; excludes stop",
                  prompt="standalone native classify; not joint generation", target="PG BCA versus PA",
                  max_prompt_tokens=args.max_prompt_tokens, provenance=provenance, **summary)
    (args.output_dir / "run.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(layers)} layer rows and {len(margins)} margin rows to {args.output_dir}")


if __name__ == "__main__":
    main()
