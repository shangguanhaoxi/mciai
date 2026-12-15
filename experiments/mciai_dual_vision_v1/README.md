# MCIAI A-prime — Fold 0

Frozen Qwen3.5 vision only; no language model, Mask, or report input.
Default seed 42, 30 epochs. Cache full pre-merger 256 x 1152 spatial tokens
per image in private Drive, BF16. Train common FP32 head. No oversampling.
The cache requires approximately 462 MB. Original data are read-only.

Run from the repository root, after mounting Drive:
```bash
python -m pip install -r experiments/mciai_dual_vision_v1/requirements-colab.txt
python -u experiments/mciai_dual_vision_v1/run.py --mode smoke
python -u experiments/mciai_dual_vision_v1/run.py --mode train
python -u experiments/mciai_dual_vision_v1/run.py --mode evaluate
```
Resume interrupted training with --mode train --resume.
Output: data/experiments/mciai_dual_vision_v1/v1/A_prime/fold_0/seed_42.
Only Fold 0 is allowed. Test is evaluated using best validation checkpoint.
Full Mask and report audits belong to later auxiliary-supervision experiments.
Model shard identities use size and mtime, not full shard SHA-256; manifest,
processor config and images use SHA-256. Source and runtime changes require a
new run output root. Never upload private caches or predictions to GitHub.
GPU compatibility requires actual Colab smoke verification.
