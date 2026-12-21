# EchoVLM V2 7B: MCIAI dual-image BF16 LoRA experiment

This is an independent model adapter for the MCIAI repository. It does not copy or depend on the EchoVLM authors' training framework. It reuses the current Qwen3.5 baseline's dual-image dataset, prompt construction, collator, NRRD/CDFI pairing rules and Drive checkpoint persistence.

## Base model

- Hugging Face: chaoyinshe/EchoVLM_V2_lingshu_base_7b_instruct_preview
- Local Drive directory: /content/drive/MyDrive/data/echovlm_v2_7b
- Model loading: Transformers AutoModelForMultimodalLM and AutoProcessor
- Precision: non-quantized BF16; FP16 and 4-bit quantization are not used.
- LoRA is applied to all Linear layers under language_model; vision modules and lm_head are excluded.

## Fair-comparison protocol

The training CLI defaults match the current running Qwen3.5 command:

| Setting | Value |
|---|---:|
| BF16 / FP16 | true / false |
| Epochs | 3 |
| Learning rate | 1e-4 |
| Batch size | 1 |
| Gradient accumulation | 8 |
| Save/evaluation interval | 25 steps |
| Max sequence length | 2048 |
| LoRA rank / alpha / dropout | 64 / 128 / 0.1 |
| Seed / fold | 42 / 0 |

The same baseline modules are imported for MultimodalSFTDataset, MultimodalCollator, prompt templates and dual_image_io.py. Thus B-mode NRRD + CDFI PNG + outpatient text + gland location use the same case records and input order. The Qwen2.5-VL processor is bounded to 64–256 units of 28×28 pixels so 224×224 images are not expanded to an unnecessarily large visual token grid.

EchoVLM uses its own `transformers_compat.py` chat-template wrapper. It deliberately omits `enable_thinking=False`, which is a Qwen3/Qwen3.5 template flag and is not part of the EchoVLM Qwen2.5-VL model card's documented processor call. This also avoids the Transformers 5 warning about processor kwargs being passed through `**kwargs`. The shared Qwen3.5 `data_pipeline.py` remains unchanged.

The current Qwen3.5 train.py selects the best checkpoint by validation eval_loss; this implementation deliberately uses the same criterion for comparability. The written VLM specification mentions validation Macro-F1 selection instead. If the project decides to switch to Macro-F1 checkpoint selection, change both model trainers together; do not compare runs that selected checkpoints by different metrics. The current baseline also passes warmup_steps=0.05 (not warmup_ratio=0.05); EchoVLM mirrors that exact argument. It should not be described as a 5% warmup ratio.

The current baseline evidence evaluator does not mask 未提及 slots. EchoVLM's evaluator follows the VLM specification and masks them. Therefore compare classification and report metrics directly; for field-level evidence metrics, update/re-run the Qwen3.5 evaluator with the same masking rule before making a cross-model claim.

## Colab

Mount Drive in a Python cell:

~~~python
from google.colab import drive
drive.mount("/content/drive")
~~~

Get the comparison branch and install the baseline environment:

~~~bash
cd /content
git clone --branch feature/echovlm-v2-dual-image --single-branch https://github.com/shangguanhaoxi/mciai.git
cd /content/mciai
python -m pip install -r experiments/echovlm_v2_7b/requirements-colab.txt
~~~

If the repository already exists, fetch and check out the branch rather than cloning over it.

### Train Fold 0

~~~bash
python -u experiments/echovlm_v2_7b/train.py \
  --model-dir /content/drive/MyDrive/data/echovlm_v2_7b \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --run-id echovlm_v2_7b_bf16_lora_r64_dual_image_v1_seed42_fold0 \
  --finetune-mode bf16_lora \
  --fold 0 \
  --seed 42 \
  --epochs 3 \
  --learning-rate 1e-4 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --save-steps 25 \
  --max-length 2048 \
  --lora-r 64 \
  --lora-alpha 128 \
  --lora-dropout 0.1
~~~

Training reads the base model directly from Drive. Checkpoints, the final adapter, processor, logs and metadata are persisted under:

/content/drive/MyDrive/data/experiments/echovlm_v2_7b/<run-id>/

### Test Fold 0

~~~bash
python -u experiments/echovlm_v2_7b/evaluate.py \
  --model-dir /content/drive/MyDrive/data/echovlm_v2_7b \
  --manifest /content/mciai_dataset/manifest.csv \
  --splits /content/mciai_dataset/splits.json \
  --run-id echovlm_v2_7b_bf16_lora_r64_dual_image_v1_seed42_fold0 \
  --fold 0 \
  --seed 42 \
  --split test \
  --tag evaluation_joint_v1 \
  --batch-size 1
~~~

The evaluation defaults to the test split and unloads Drive after successful completion. Add --keep-drive-mounted if more work will follow in the same Runtime. For validation-only evaluation, use --split validation; validation must not be reported as test performance.

## Frozen diagnostic comparison

See [EchoVLM × Qwen experiments and Colab cells](VISUAL_DIAGNOSTICS.md). This path reuses the trained adapter and does not retrain the model.

## Outputs

- final_adapter/: best LoRA adapter and saved processor
- checkpoints/: resumable Trainer checkpoints
- metadata/run_config.json: exact run protocol and hyperparameters
- metadata/validation_metrics.json: final validation loss metrics
- evaluation_joint_v1/: test predictions, classification metrics, report/evidence metrics and raw generation cache
- evaluation_joint_v1/predictions.jsonl and summary.json: portable evaluation outputs

No patient data, Manifest, split file or model weights are committed to GitHub.
