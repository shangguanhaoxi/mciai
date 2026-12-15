# C: Vision LoRA, Fold 0

C uses the A-prime common head (168,327 trainable parameters), identical data,
patient-class weighted CE, sample order, epochs, scheduler and patient metrics.
No Mask/report supervision. Starts from original Qwen3.5 vision only. The shared
A-prime Python files are not modified, preserving its existing run fingerprint.

Only blocks 15–26 attn.qkv and attn.proj (24 Linear modules) receive rank-8,
alpha-16, dropout-0.05 LoRA. Base weights and vision activations are BF16;
custom LoRA factors, residual computation, heads and loss use FP32. Residual
is cast back to BF16. The original base remains frozen. All images are encoded
one at a time using the same native vision forward path as A-prime. Only
preprocessed pixel patches are cached in CPU RAM, never learned vision tokens.
Non-reentrant gradient checkpointing recomputes the forward during backward.

Run colab_run.ipynb or, from repo root after dataset staging/path links:
```bash
python -u experiments/mciai_dual_vision_v1/C/train.py --mode smoke --data-root /content/mciai_dataset
python -u experiments/mciai_dual_vision_v1/C/train.py --mode train --data-root /content/mciai_dataset
python -u experiments/mciai_dual_vision_v1/C/train.py --mode evaluate --data-root /content/mciai_dataset
```
Resume with --mode train --resume. Smoke runs 32 train exams, two optimizer
updates, verifies nonzero LoRA gradients after initialization and reload.
The optional A-prime token cache is read only for an initialization diagnostic.
Test inference occurs only in evaluate mode, after all 30 epochs complete.
Last checkpoint includes best delta for robust epoch-boundary recovery;
no full base checkpoint is saved. Evaluation selects best validation patient
macro-F1, then lowest NLL, then earlier epoch.

Output: data/experiments/mciai_dual_vision_v1/v1/C/fold_0/seed_42.
Model shards use size/mtime identity, not full SHA-256; other source inputs
are hashed. Environment/code changes require separate run version.
GPU compatibility and checkpoint memory/time require Colab smoke verification.
