# MedGemma 1.5 4B: MCIAI dual-image BF16 LoRA experiment

This is an independent MedGemma adapter under `experiments/medgemma_1_5_4b/`. It does not modify the EchoVLM, Hulu-Med or Qwen3.5 experiment directories.

## 1. Base model and official interface

- Hugging Face model: `google/medgemma-1.5-4b-it`
- Model family: Gemma 3 multimodal, 4B instruction-tuned.
- Transformers loader: `AutoModelForImageTextToText`
- Processor: `AutoProcessor` and its native `apply_chat_template` API.
- The model requires acceptance of Google's Health AI Developer Foundations terms on the Hugging Face model page before downloading.
- No MCIAI-specific dual-image trainer is assumed to exist upstream; the adapter in this directory implements the MCIAI training and evaluation path.

Official model card: https://huggingface.co/google/medgemma-1.5-4b-it

## 2. Download the model to Google Drive

Mount Drive first:

~~~python
from google.colab import drive
drive.mount("/content/drive")
~~~

Accept the model conditions while logged in to Hugging Face. If you are not already authenticated, use the existing Colab CLI login:

~~~bash
hf auth login
~~~

The authentication token is stored in the user's Hugging Face cache and can also be read by the MedGemma virtual environment.

Download the complete official snapshot (not only the weight files):

~~~bash
hf download google/medgemma-1.5-4b-it \
  --local-dir /content/drive/MyDrive/data/MedGemma-1.5-4B
~~~

The resulting directory must contain `config.json`, processor/tokenizer assets and all Safetensors weight files. Do not put the base weights inside the experiment output directory.

## 3. Exact comparison configuration

All model-independent training values below are copied from the completed EchoVLM V2 Fold 0 run metadata:

| Setting | Value |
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
| Optimizer | `adamw_torch` |
| Scheduler | cosine |
| Warmup argument | `warmup_steps=0.05` |
| Max sequence length | 2048 |
| Gradient checkpointing | true |
| Gradient checkpointing `use_reentrant` | false |
| Max gradient norm | 1.0 |
| Logging steps | 10 |
| Save / evaluation interval | 25 steps |
| Save total limit | 2 |
| LoRA rank / alpha / dropout | 64 / 128 / 0.1 |
| LoRA bias | none |
| Best checkpoint | minimum validation `eval_loss` |
| Seed / data seed | 42 / 42 |
| Class-balanced sampling | inverse square-root class frequency |

### Important warmup detail

The reference run passes `warmup_steps=0.05`, not `warmup_ratio=0.05`. This implementation deliberately preserves the exact argument. It must not be described as a 5% warmup ratio.

### Model-specific settings that must not be copied from EchoVLM

EchoVLM uses a Qwen2.5-VL processor with `min_pixels/max_pixels`. Those arguments do not belong to MedGemma's processor and are not passed here. MedGemma 1.5's model card specifies 896×896 image inputs encoded to 256 visual tokens per image. The native MedGemma processor performs its own image preparation; the code supplies the two RGB PIL images without an extra manual resize or intensity transform.

This is an architecture-specific processor adaptation, not a change to the dataset, number of images, SFT task mix or optimizer/training budget.

## 4. Data protocol

The experiment reuses the frozen MCIAI `manifest.csv` and `splits.json`:

- 392 cases in the complete Manifest.
- Patient-level split; the loader rejects patient leakage.
- Fold 0 reference counts: 233 train, 79 validation, 80 test.
- Each case produces two supervised fine-tuning samples: `classify` and `joint`.
- Input order is always B-mode NRRD first, CDFI PNG second, followed by outpatient text.
- The B-mode source is a scalar 2D uint8 NRRD (or X,Y,1 singleton); segmentation NRRDs, 3D volumes and non-uint8 arrays are rejected.
- NRRD is read in X,Y index order and transposed to raster Y,X. Original uint8 intensities are preserved; no mask, min-max normalization, contrast adjustment or slice selection is applied.
- CDFI PNG is decoded and converted to RGB.
- The same five labels and joint JSON fields are used as the other comparison models.

The model's visual encoder and multimodal projector are frozen. LoRA is injected into every `torch.nn.Linear` module under `language_model`; vision modules and `lm_head` are excluded. The code dynamically discovers and records the actual target module names, then fails if PEFT makes any non-LoRA parameter trainable.

## 5. Colab setup

Clone this dedicated branch:

~~~bash
cd /content
git clone --branch feature/medgemma-1.5-4b-bf16-lora --single-branch \
  https://github.com/shangguanhaoxi/mciai.git
cd /content/mciai
~~~

If the repository already exists, fetch and switch branches rather than cloning over it:

~~~bash
cd /content/mciai
git fetch origin
git checkout feature/medgemma-1.5-4b-bf16-lora
git pull --ff-only origin feature/medgemma-1.5-4b-bf16-lora
~~~

Create a dedicated virtual environment using `--system-site-packages` so it can reuse Colab's preinstalled CUDA PyTorch without reinstalling a large CUDA wheel. The experiment's direct dependencies are explicitly installed inside the venv with `--ignore-installed --no-deps`; this prevents Qwen's global Transformers/PEFT versions from being silently reused. Their transitive dependencies fall back to Colab's base packages. The global Qwen3.5 environment is not modified:

~~~bash
bash experiments/medgemma_1_5_4b/setup_colab_env.sh
~~~

Use the venv interpreter's absolute path for every MedGemma command. Colab shell cells do not retain `source venv/bin/activate` between cells:

~~~bash
/content/venvs/medgemma_15_4b/bin//content/venvs/medgemma_15_4b/bin/python -m pytest -q experiments/medgemma_1_5_4b/tests
~~~

## 6. Preflight, unit tests and real-model smoke test

### 6.1 Preflight all files and paired images

~~~bash
/content/venvs/medgemma_15_4b/bin/python experiments/medgemma_1_5_4b/preflight.py \
  --model-dir /content/drive/MyDrive/data/MedGemma-1.5-4B \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --fold 0 \
  --audit-all-images
~~~

Without `--audit-all-images`, preflight checks one case from each split. Training also performs an initial image audit and lazily validates the remaining image pairs as samples are accessed.

### 6.2 CPU/unit tests

~~~bash
/content/venvs/medgemma_15_4b/bin/python -m pytest -q experiments/medgemma_1_5_4b/tests
~~~

Tests cover the frozen EchoVLM hyperparameters, native MedGemma processor configuration, 2D NRRD handling, image pairing, two-image conversation order, prompt-only label masking, no-silent-truncation behavior, LoRA target scope and evaluation metrics.

### 6.3 Real model integration smoke test

Run this before the full training job:

~~~bash
/content/venvs/medgemma_15_4b/bin/python experiments/medgemma_1_5_4b/smoke_test.py \
  --model-dir /content/drive/MyDrive/data/MedGemma-1.5-4B \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --fold 0 \
  --case-index 0
~~~

This requires a BF16-capable CUDA GPU and the downloaded model. It loads the real processor/model, injects LoRA, performs classification and joint-generation forward/backward passes, verifies finite non-zero LoRA gradients, and performs a short generation check. Do not start the long run until this test passes.

## 7. Train and test Fold 0

### Train

~~~bash
/content/venvs/medgemma_15_4b/bin/python -u experiments/medgemma_1_5_4b/train.py \
  --model-dir /content/drive/MyDrive/data/MedGemma-1.5-4B \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --run-id medgemma_1_5_4b_bf16_lora_r64_dual_image_v1_seed42_fold0 \
  --fold 0 \
  --seed 42
~~~

The trainer saves resumable checkpoints to Drive every 25 steps, selects the best checkpoint by validation loss, and persists the final adapter, processor, run configuration and metrics. It rejects a changed Manifest, split, model config, model weight file list or training configuration when resuming an existing Run ID.

### Test

Only evaluate after the training status marker is `training_completed`:

~~~bash
/content/venvs/medgemma_15_4b/bin/python -u experiments/medgemma_1_5_4b/evaluate.py \
  --model-dir /content/drive/MyDrive/data/MedGemma-1.5-4B \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --run-id medgemma_1_5_4b_bf16_lora_r64_dual_image_v1_seed42_fold0 \
  --fold 0 \
  --seed 42 \
  --split test \
  --tag test_v1
~~~

Evaluation performs one joint JSON generation per case and extracts `tumor_subtype` as the primary five-class prediction, matching the EchoVLM joint-only evaluation protocol. It reports Accuracy, Macro-F1, Weighted-F1, Balanced Accuracy, confusion matrix, JSON parse rate, character ROUGE-L and structured evidence metrics. Reference evidence fields equal to `未提及` or null are excluded from field-level denominators.

Validation can be inspected with `--split validation`; it must not be reported as final test performance.

## 8. Drive output structure

Base model:

~~~text
/content/drive/MyDrive/data/MedGemma-1.5-4B/
~~~

Experiment outputs:

~~~text
/content/drive/MyDrive/data/experiments/medgemma_1_5_4b/
└── medgemma_1_5_4b_bf16_lora_r64_dual_image_v1_seed42_fold0/
    ├── checkpoints/
    ├── final_adapter/
    ├── metadata/
    ├── logs/
    ├── evaluation_test_test_v1/
    └── _RUN_STATUS.json
~~~

Each fold and evaluation tag has a separate output directory. Do not overwrite completed runs; use a new Run ID for changed configurations and a new evaluation tag for repeated evaluations.

## 9. Implementation status and limitations

- Training, evaluation, preflight and unit-test code are committed to this dedicated branch.
- Unit tests and the real-weight smoke test still need to be executed in the target Colab runtime.
- No GPU training result is claimed at the code-authoring stage.
- The model requires a Hugging Face account that has accepted Google's Health AI Developer Foundations terms.
- The MedGemma processor/model call must be validated against the actual downloaded checkpoint by running the smoke test.
- This research implementation is not a clinically validated diagnostic system.

## 10. References

- MedGemma 1.5 model card: https://huggingface.co/google/medgemma-1.5-4b-it
- Google MedGemma fine-tuning notebooks: https://github.com/google-health/medgemma/tree/main/notebooks
- EchoVLM reference experiment: `experiments/echovlm_v2_7b/`
- Hulu-Med dual-image implementation: `experiments/hulumed_7b/`
