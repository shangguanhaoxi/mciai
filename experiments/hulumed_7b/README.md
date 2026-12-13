# Hulu-Med-7B: MCIAI BF16 LoRA comparison experiment

This directory is an independent MCIAI implementation for Hulu-Med-7B. It follows
\`docs/vlm_comparison_training_protocol.md\` and uses the already completed
EchoVLM V2 7B run as the hyperparameter reference. It does not modify the EchoVLM
or Qwen3.5 experiment directories.

## 1. Upstream model and implementation

- Model: \`ZJU-AI4H/Hulu-Med-7B\`
- Official repository: https://github.com/ZJUI-AI4H/Hulu-Med
- Model weights: https://huggingface.co/ZJU-AI4H/Hulu-Med-7B
- Official Transformers class: \`HulumedQwen2ForCausalLM\`
- Official processor: \`HulumedProcessor\`
- Model type: \`hulumed_qwen2\`
- The official model repository provides model/processor custom code and inference examples,
  but no MCIAI-manifest-specific LoRA SFT trainer. The training/evaluation adapter in this
  directory is implemented for this project.

The official model uses a Qwen2 decoder with a separate Hulu-Med vision encoder and
multimodal projector. The Qwen2 decoder is exposed at \`model.get_model().layers\`.
LoRA is injected only into Linear modules inside those decoder blocks. The vision encoder,
multimodal projector and \`lm_head\` remain frozen/excluded.

## 2. Comparison protocol

The following values match the completed EchoVLM V2 7B experiment:

| Setting | Hulu-Med value |
|---|---:|
| Precision | BF16 |
| FP16 | false |
| Quantization | none |
| Epochs | 3 |
| Per-device batch size | 1 |
| Gradient accumulation | 8 |
| Single-GPU effective batch size | 8 |
| Learning rate | 1e-4 |
| Weight decay | 0.01 |
| Optimizer | adamw_torch |
| Scheduler | cosine |
| Warmup argument | \`warmup_steps=0.05\` |
| Max sequence length | 2048 |
| Gradient checkpointing | true |
| Gradient checkpointing use_reentrant | false |
| Max grad norm | 1.0 |
| Logging steps | 10 |
| Save/evaluation interval | 25 steps |
| Save total limit | 2 |
| LoRA rank / alpha / dropout | 64 / 128 / 0.1 |
| LoRA bias | none |
| Best checkpoint | minimum validation eval_loss |
| Seed / data seed | 42 / 42 |

### Warmup note

The EchoVLM configuration passes \`warmup_steps=0.05\`, not \`warmup_ratio=0.05\`.
This Hulu-Med implementation preserves that exact argument and records the Transformers
version in run metadata. It must not be described as a 5% warmup ratio. If the comparison
protocol is later changed to a true warmup ratio, all models intended for direct comparison
must be rerun under the new protocol.

### Transformers version note

The official Hulu-Med custom model configuration declares Transformers 4.51.2.
Therefore this experiment pins \`transformers==4.51.2\` instead of inheriting the newer
Transformers dependency used by EchoVLM. Training hyperparameters and data protocol remain
aligned, but the library version is architecture-driven and is recorded per run. This is
a software-stack difference, not a change to the declared optimizer or training budget.

## 3. Data and image protocol

Use the same private Manifest and frozen five-fold patient-level split files as EchoVLM.
The default expected dataset size is 392 cases. The loader verifies:

- case IDs are unique and every fold covers the Manifest exactly;
- Train, Validation and Test case IDs do not overlap;
- patient IDs do not overlap across Train, Validation and Test;
- subtype and label ID mapping is consistent.

Each case creates two SFT samples:

1. Classification: output exactly one of ACC, BCA, MEC, PA or Warthin.
2. Joint generation: output a JSON object with \`ultrasound_report\`, \`tumor_subtype\` and
   \`evidence_summary\`.

Image order is fixed:

1. B-mode: the case's original uint8 2D NRRD volume, read without mask, slice selection,
   contrast adjustment or intensity normalization.
2. CDFI: the paired PNG image converted to RGB.

The B-mode NRRD and CDFI PNG must be in the same case directory and share the case ID.
The implementation uses the official Hulu-Med image processor defaults (patch size 14,
min_tokens 16, max_tokens 16384, image_merge_size 1). EchoVLM's min_pixels/max_pixels
settings are not copied because they belong to its Qwen2.5-VL processor.

The official Hulu-Med processor is called with:
\`processor(conversation=..., images=[bmode, cdfi], return_labels=True)\`.
Its assistant-only labels are used directly. The pipeline checks that exactly two image
grids are returned and rejects any sample longer than 2048 tokens. It never silently
truncates a prompt, image tokens or Assistant target. If samples exceed 2048, inspect the
processor's actual visual grid sizes and the task target before changing the shared
comparison protocol.

Class-balanced sampling uses inverse square-root class frequency, consistent with the
EchoVLM experiment.

## 4. Colab setup

Mount Google Drive:

~~~python
from google.colab import drive
drive.mount("/content/drive")
~~~

Clone the dedicated experiment branch:

~~~bash
cd /content
git clone --branch feature/hulumed-7b-bf16-lora --single-branch \
  https://github.com/shangguanhaoxi/mciai.git
cd /content/mciai
~~~

Install Hulu-Med dependencies. The requirements file deliberately does not reinstall
Colab's CUDA-enabled PyTorch:

~~~bash
python -m pip install -r experiments/hulumed_7b/requirements-colab.txt
~~~

The model weights must already be present at:

~~~text
/content/drive/MyDrive/data/Hulu-Med-7B/
~~~

Download the complete official model repository, not just the Safetensors shards. It must
include the model configuration, tokenizer, processor configuration, and custom Python
files referenced by \`auto_map\`.

## 5. Preflight and tests

### 5.1 Check model files, Manifest, splits and paired images

~~~bash
python experiments/hulumed_7b/preflight.py \
  --model-dir /content/drive/MyDrive/data/Hulu-Med-7B \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --fold 0 \
  --audit-all-images
~~~

This stage does not load the 7B model. It checks all image pairs only when
\`--audit-all-images\` is supplied; training always performs an initial sample audit and
checks the remaining pairs lazily as they are read.

### 5.2 Run CPU/unit tests

~~~bash
python -m pytest -q experiments/hulumed_7b/tests
~~~

Tests cover:

- protocol/config values;
- decoder-only LoRA target discovery and frozen visual modules;
- Manifest parsing and patient-level leakage rejection;
- strict B-mode/CDFI file pairing;
- Hulu-Med conversation construction and the official processor call contract;
- assistant-label handling, sequence-length rejection and visual collator shapes;
- classification, JSON, report and evidence metrics.

### 5.3 Run one real-model integration smoke test

~~~bash
python experiments/hulumed_7b/smoke_test.py \
  --model-dir /content/drive/MyDrive/data/Hulu-Med-7B \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --fold 0 \
  --case-index 0
~~~

This requires a BF16-capable CUDA GPU and the downloaded model. It loads the real model and
processor, injects LoRA, executes one dual-image forward/backward pass, checks finite LoRA
gradients, and performs a short classification generation. Run this before a long training
job and after changing the model or Processor dependencies.

## 6. Train and evaluate one fold

### Train Fold 0

~~~bash
python -u experiments/hulumed_7b/train.py \
  --model-dir /content/drive/MyDrive/data/Hulu-Med-7B \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --run-id hulumed_7b_bf16_lora_r64_dual_image_v1_seed42_fold0 \
  --fold 0 \
  --seed 42
~~~

The training script:

- requires a BF16-capable CUDA GPU; it never falls back to FP16 or quantization;
- loads the base model directly from Drive;
- uses the same frozen Manifest and fold split as EchoVLM;
- freezes the full base model before applying decoder-only LoRA;
- checks that only LoRA A/B parameters are trainable;
- uses Validation loss for best-checkpoint selection;
- synchronizes complete checkpoints to Drive and verifies file sizes;
- checks the immutable run fingerprint before resuming a checkpoint.

### Evaluate Fold 0 Test split

~~~bash
python -u experiments/hulumed_7b/evaluate.py \
  --model-dir /content/drive/MyDrive/data/Hulu-Med-7B \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --run-id hulumed_7b_bf16_lora_r64_dual_image_v1_seed42_fold0 \
  --fold 0 \
  --seed 42 \
  --split test \
  --tag test_v1
~~~

Evaluation performs both classification-only generation and joint JSON generation.
For direct comparability with the completed EchoVLM evaluator, the primary classification
metrics are calculated from the joint JSON field `tumor_subtype`. The classification-only
prompt result is saved separately as a diagnostic and must not replace the primary metric.
The evaluator reports Accuracy, Macro-F1, Weighted-F1, Balanced Accuracy, confusion matrices,
joint JSON parse rate, character ROUGE-L, and structured evidence field metrics. Reference fields marked \`未提及\` or null are excluded from field-level
evidence denominators, matching the VLM comparison protocol.

Test is used only for final evaluation; it is not used to select checkpoints or tune
hyperparameters. Use \`--split validation\` only for validation diagnostics.

## 7. Run all five folds and aggregate OOF results

Run the full five-fold experiment sequentially:

~~~bash
python experiments/hulumed_7b/run_cv.py \
  --model-dir /content/drive/MyDrive/data/Hulu-Med-7B \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --folds 0 1 2 3 4
~~~

For each fold, the runner trains (or skips an already completed training run), evaluates
the corresponding Test split, and then calls \`summarize_cv.py\`.

The OOF summarizer rejects duplicate case IDs across test folds and, by default, requires
392 unique cases. It saves:

~~~text
/content/drive/MyDrive/data/experiments/hulumed_7b/
├── hulumed_7b_bf16_lora_r64_dual_image_v1_seed42_fold0/
│   ├── checkpoints/
│   ├── final_adapter/
│   ├── metadata/
│   ├── evaluation_test_test_v1/
│   └── _RUN_STATUS.json
├── ... fold1 to fold4 ...
└── hulumed_7b_bf16_lora_r64_dual_image_v1_seed42_oof/
    ├── oof_predictions.jsonl
    └── oof_summary.json
~~~

Each fold's Adapter, resumable Checkpoints, metadata and evaluation results remain
independent. The OOF summary is a derived aggregation; it does not replace per-fold results.

## 8. Run IDs and overwrite protection

Use a new Run ID whenever the model revision, Manifest, split file, training hyperparameters,
LoRA targets or protocol changes. The training script stores an immutable configuration
fingerprint and refuses to resume a mismatched checkpoint.

Evaluation refuses to overwrite a non-empty result directory. Use a new \`--tag\` for a new
evaluation attempt. Do not delete historical outputs to make a rerun fit the same path.

## 9. Current implementation status and known limits

- Unit tests are authored in \`tests/\`; they should be run in the Colab environment after
  dependency installation.
- \`smoke_test.py\` is the required real-checkpoint integration test before long training.
- No GPU training or real-weight smoke test is claimed to have been executed by the repository
  authoring step. Validate the actual downloaded checkpoint and Colab environment first.
- Hulu-Med uses its own official Transformers custom code and therefore a model-specific
  Transformers version pin. Record this version in every run's metadata.
- If any 2048-token sample is rejected, do not silently reduce image resolution or truncate
  the target. Inspect the processor grids and discuss a protocol-level change before training.

## 10. Reference files

- Unified protocol: [docs/vlm_comparison_training_protocol.md](../../docs/vlm_comparison_training_protocol.md)
- EchoVLM reference: [experiments/echovlm_v2_7b/](../echovlm_v2_7b/)
- Official Hulu-Med repository: https://github.com/ZJUI-AI4H/Hulu-Med
- Official Hulu-Med-7B weights and custom Transformers files: https://huggingface.co/ZJU-AI4H/Hulu-Med-7B
