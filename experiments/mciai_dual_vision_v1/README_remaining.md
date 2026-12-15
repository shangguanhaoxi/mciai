# Remaining groups: C, D1, D2, D3

Use remaining_colab.ipynb or the commands below on a fresh L4 runtime after
mounting Drive and cloning this branch. Only Fold 0, seed 42. A-prime results
are preserved; the separate VLM diagnostic is not part of this batch.

```bash
python -m pip install -r experiments/mciai_dual_vision_v1/requirements-colab.txt
bash experiments/mciai_dual_vision_v1/prepare_remaining.sh
python -u experiments/mciai_dual_vision_v1/run_remaining.py --data-root /content/mciai_dataset --groups C D1 D2 D3
python -u experiments/mciai_dual_vision_v1/summarize_fold0.py
```

Run with --smoke-only to validate without formal training. Rerun the same
command after a runtime interruption, with the same configuration and
environment; completed evaluations are skipped and incomplete training resumes
from last.pt. Code or environment changes can invalidate the fingerprint.

All four groups share C/train.py, C/online_model.py, and C/auxiliary.py,
with group-specific YAML files. Only the LoRA base/residual, projection,
attention pooling and classifier are common. Auxiliary heads are enabled by
group and are not classifier inputs. The report vocabulary was checked against
the existing V3 JSON and Manifest slots match all 392 records. Mask geometry
and exact post-grayscale report counts require runtime audit. Ambiguous or
invalid segmentation stops the affected group for review; no cases are silently
excluded. The full GPU pipeline has not yet been executed.

Output is persisted to Drive under experiments/mciai_dual_vision_v1/v1.
fold0_summary.csv and fold0_contrasts.csv summarize the five completed groups.
Bootstrap intervals concern fixed Fold-0 patient predictions only, not
cross-validation or seed variability. If A-prime needs reevaluation, use its
original code revision (4ee33910) because its fingerprint includes all Python
files in the experiment root.
