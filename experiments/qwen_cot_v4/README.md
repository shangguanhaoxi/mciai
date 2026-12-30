# MCIAI V4 — visible diagnostic reasoning

V4 has one training view per exam and uses the original Qwen3.5-9B plus a newly initialized language-layer LoRA. The same Chinese prompt and official chat-template prefix (native Thinking disabled) are used in training and free inference. The inputs are the two ultrasound views and the initial note. Source separation in this joint prompt is an instruction, not an architectural attention mask.

During training, the current optimizer-step weights generate a diagnostic reasoning continuation from the reference evidence with no pathology or answer in the generation input. Generation is separate from the gradient pass. The reasoning body is preserved verbatim as attended context, but its tokens have no direct loss. No gradient goes through the discrete sampling. Reference evidence is weakly supervised and does not prove that each feature is visible on the stored images. Free inference only sees the original inputs; it generates all sections in one call, without a supplied evidence prefix.

- `train --mode generated`: main experiment; valid nonempty reasoning bodies are contextual; the surrounding tags are supervised. One structural retry; unresolved failures fall back to a fully masked empty block while retaining true-label and EOS supervision.
- `train --mode empty`: attachment-matching A control, with the entire empty reasoning block masked. The B–A comparison includes the tag-supervision difference.
- `train --mode empty-matched-tags`: optional tag-matched control. It only matches the masks of successful B examples; B fallback records still use the prescribed fully masked block.
- `infer --split train`: balanced 10-exam pipeline check. Validation and test process the complete splits. `freeze` locks one completed validation run (selected externally before opening the test set); test requires the corresponding lock and the same configuration.
- No classification-only training view, class reweighting, RL, or DPO. Reports, truth and manual metadata cannot enter free generation prompts; reference evidence is screened for diagnostic text before training continuation.

Run `python experiments/qwen_cot_v4/run_v4.py {train,infer,freeze} --help` for arguments. Standard defaults: 3 epochs, rank 32, alpha 64, dropout 0.05, AdamW LR 1e-4, seed 42, microbatch 4, accumulation 4, total train limit 4096, free inference limit 4096 new tokens. Lower the microbatch and increase accumulation if memory is limiting. The measured speed and feasibility on the deployment GPU are not part of CPU test results.

Training logs include the selected cohort, optimizer-step generation provenance, immutable per-microbatch attempts, exact context-copy and gradient audits, and per-class epoch coverage. Outputs can contain source-sensitive model text and should remain on the authorized local/private storage. Only aggregate progress is printed. Test loss or predictions do not enter training.

CPU acceptance: `QWEN_V4_PROCESSOR=/path/to/local/official/processor OMP_NUM_THREADS=2 python experiments/qwen_cot_v4/test_v4.py`. The tiny model is randomly initialized; deterministic test logits exercise the structural paths and do not measure clinical performance.
