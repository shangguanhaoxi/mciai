# MCIAI Qwen CoT V3-R1 (formal supervision repair)

Independent Fold 0 experiment. V1, V2 and V3-Pilot code and weights are untouched.
Start from the **original, locally available Qwen3.5-9B snapshot**; V3 creates a
new language-only BF16 LoRA and never loads the old checkpoint-02. The current
R1 training identity is qwen_cot_v3_r1_native_masked_bridge, separate from older R1 weights. This is a
research implementation, not a diagnostic tool.

## Protocol and training

- Formal inference uses **one call to generate** per batch. Native Thinking
  receives the same original dual images and initial note; within the one
  Thinking stream it first writes <evidence>, then <differential_reasoning>.
  It closes Thinking and emits exactly one valid <answer>. No second
  generation, teacher evidence, report, or pathology enters the prompt.
  The instruction enforces **soft** visual/clinical source separation, not
  an architectural information barrier.
- Only Fold 0's 233 train examinations / 230 patients are eligible for SFT.
  Any screened input is quarantined by recorded reason rather than silently
  rewritten. Validation (79/76) is used for selection, and test (80/77)
  requires a frozen validation-run configuration. No labels, reports,
  patient/encounter IDs, gland metadata or paths enter the inference message.
- Exactly one joint training view per included exam. Training and formal
  inference use the identical approved native prompt and token prefix with
  Thinking enabled. The continuation contains evidence, a completely masked
  empty differential block and closing Thinking boundary, the true subtype,
  and supervised native EOS. Every token that overlaps the masked block
  including adjacent newlines receives no direct loss. No fabricated
  reasoning, reviewed rationale, distillation, or independent short
  classification task is used. Optional reviewed visual fields do not gate
  category/EOS training.
- Unknown field contents are masked. V1 semantic-group mean cross-entropy
  uses weights visual .35, clinical .10, reasoning .15, class .40,
  renormalized only over supervised semantic groups in each exam; reasoning
  has zero supervised tokens here. Structure mean CE is added separately at
  .05. Defaults: LoRA r=32, alpha=64; 4,096 training token limit.
- SFT teaches evidence and the decision format, not the reasoning body or
  its boundary. Teacher forcing still conditions answer loss on the masked
  empty bridge instead of actual generated reasoning, so matching prompt and
  prefix does not eliminate distribution shift or possible indirect effects.
  Real generation, evidence quality, and accuracy still need validation.
- Per-exam statuses distinguish EOS, protocol validity, independent answer
  validity, loop, truncation and quarantine. Earlier complete evidence
  survives a later failure. Stored token lengths by segment are estimates;
  raw generated token IDs are retained. Classification failures count as
  mistakes, not a sixth class; strict accuracy additionally requires
  protocol_ok. Macro-F1 fixes the five classes and includes failed true-class
  rows as false negatives; accuracy and Macro-F1 intervals resample patients
  (2,000 replicates).
- Before real execution, independently inspect stored image overlays for
  identifiers or leaked labels and record exceptions in the same
  --excluded-cases JSON (case_id → generic reason) for all commands. The
  automated preflight checks paired files and screens text but is not OCR
  or an independent human review. Output may contain clinical details and
  study identifiers. Keep all real inputs, adapters, run outputs and audit
  exports in access-controlled directories **outside this checkout**.

## Commands

The example variables are placeholder paths to an existing manifest, splits,
original model directory and private output directory. Supply a compatible
PyTorch/TorchVision pair for the target environment, then install
requirements.txt. Tested CPU dependencies: PyTorch 2.16.0, Transformers 5.27.0,
PEFT 0.22.0; use a compatible PyTorch build supporting BF16 on the GPU.

    V=experiments/qwen_cot_v3/run_v3.py
    python "$V" preflight --manifest "$MANIFEST" --splits "$SPLITS" --out "$OUT/preflight.json"

First audit the tokenizer without loading model weights; example variables
refer to private paths. The audit covers the screened train split only:

    python "$V" audit-supervision --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --out "$OUT/supervision-audit"

Human-reviewed visual fields may optionally be supplied via --reviewed-train.
Reasoning text is never required or used. Older adapters require the explicit legacy diagnostic flag and are restricted
to train/validation; they cannot enter formal selection or test.

GPU training smoke checks two exams per class; no test inference occurs.
The smoke adapter is accepted only by the train inference smoke.

    python "$V" train --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --out "$OUT/train-smoke" --smoke --epochs 1 --microbatch 1
    python "$V" infer --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --adapter "$OUT/train-smoke/checkpoint-01" --split train --out "$OUT/infer-smoke" --batch-size 1 --require-smoke-pass

Start a separate full SFT from the original model (choose microbatch and
gradient accumulation after checking GPU peak memory). The files named
checkpoint-01, checkpoint-02, etc. in **this new V3 run** are new adapters,
unrelated to old V1. Training restarts require a new directory; interrupted
inference resumes at the same batch boundary only if configuration matches.
Change of seed, prompt, decoding, batch size, model or input files requires
a new inference run. Default evaluation total generation cap is 4,096 new
tokens, shared by evidence, reasoning and final answer.

    python "$V" train --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --out "$OUT/train-v3-r1" --epochs 3 --microbatch 1 --grad-accum 8
    ADAPTER="$OUT/train-v3-r1/checkpoint-01" # replace with the epoch to validate
    python "$V" infer --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --adapter "$ADAPTER" --split validation --out "$OUT/validation-v3" --batch-size 1
    python "$V" freeze --validation-run "$OUT/validation-v3" --out "$OUT/v3-test-lock.json"
    python "$V" infer --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --adapter "$ADAPTER" --split test --frozen "$OUT/v3-test-lock.json" --out "$OUT/test-v3" --batch-size 1

The smoke gate requires at least 8/10 legal final codes, complete protocols,
and complete evidence, with at most 2/10 loop stops; this is a pre-run
engineering gate, not a performance claim. Zero legal answers/protocols
prohibit candidate selection, including explicit/manual freeze.
Outputs include supervision_audit.json, boundary_audit.csv,
per-view training_log.json, generation_failures.csv and smoke_gate.json.
Full 9B efficacy must still be established on held-out validation data.

Optional diagnostics, separate from formal end-to-end scores:


- infer --prefill-evidence is an opt-in train/validation diagnostic. It appends
  only the literal <evidence> opener after the native prefix, with no evidence
  contents, and still calls generate once. Use a new output directory and the
  same sampling and max-new-tokens for comparison. The supplied opener and its
  IDs are separate from the raw generation and never count toward the
  generated-token budget. The parser uses it as context; it is not attributed
  to the model. This run cannot pass the formal smoke gate, freeze, enter
  selection or run on test.
- source-diagnostic --split train is for development and --split validation
  evaluates the selected full adapter. It runs greedy S0 original, S1
  palpation phrase deletion, S2 matched unrelated text deletion when available,
  and S3 empty original note; it stops after evidence. Eligible phrases are
  detected conservatively; review differences against images. S4 lesion and
  matched non-lesion masks, and independent human blind review, are not
  automated here. Missing S2 and invalid outputs are not treated as no change.
- infer --arm direct keeps the same input, model, decoding, class definitions
  and answer contract but drops mandatory evidence fields in the native stream; use a separate run
  directory and the same generated-token cap. audit_v3.py paired compares
  two locked, matched runs. This is a no-required-evidence prompt control,
  not a guarantee that the model did not independently organize evidence.
- audit_v3.py pilot rechecks pre-existing locked Pilot candidates using the
  original report masks, tracks clear cross-anatomy flags and the proposed
  shape interval sensitivity, and preserves raw values. This does not
  establish A/C preference directions or make B preference pairs.
- utility_v3.py uses one frozen original model to score five class codes
  under U0 note, U1 note+visual evidence, U2 note+dual images, U3 all, using
  formal validation outputs. It uses a common paired denominator and reports
  class-concentration issues; no automated DPO or causal claim.

Run each diagnostic's --help for inputs. Generation files
generations.jsonl, parsed.jsonl and generation_lock.json are written before
truth is joined. metrics.json and audit.jsonl are offline results; stage,
token-level details and complete-vs-failed cases are preserved. Formal records\nkeep evidence-pass and reasoning-pass raw streams independently. The parser\ncombines only the frozen evidence block and the second pass for scoring.\nprogress.json is updated at each durable batch boundary.

## Tests

    python experiments/qwen_cot_v3/test_v3.py -v
    QWEN_V3_PROCESSOR=/path/to/official-processor-snapshot python experiments/qwen_cot_v3/test_v3.py -v

Official processor tests use paired synthetic NRRD/PNG data and a tiny
randomly initialized Qwen; they do not claim 9B GPU performance or medical
accuracy. Full 9B SFT, real-case evaluation, DPO, RL and human review are
not run by the CPU tests.

## Formal evaluation offline commands

See [the Chinese A–F checklist](EVALUATION_ZH.md) for all measures, denominators
and human-review requirements. These commands operate on locked run outputs
without loading a model. External files and review exports remain private.

    R=experiments/qwen_cot_v3/report_v3.py
    # Register adapters before validation (--preselected 1 if already decided).
    python "$R" plan --candidate "$ADAPTER1" --candidate "$ADAPTER2" --out "$OUT/plan.json"
    python "$R" select --manifest "$MANIFEST" --splits "$SPLITS" --plan "$OUT/plan.json" --validation-run "$OUT/val-1" --validation-run "$OUT/val-2" --out "$OUT/selection.json"
    # Run test using the selected adapter, with run_v3.py infer --frozen "$OUT/selection.json".
    python "$R" report --manifest "$MANIFEST" --splits "$SPLITS" --validation-run "$VAL" --test-run "$TEST" --frozen "$OUT/selection.json" --blind-review-queue --out "$OUT/formal-report"
    # Optional D2: independently cache primary validation, seeds +1/+2, and direct control.
    python "$R" compare --manifest "$MANIFEST" --splits "$SPLITS" --primary "$VAL" --repeat "$VAL_NEXT" --repeat "$VAL_NEXT2" --direct "$VAL_DIRECT" --out "$OUT/paired-report"

Selection uses full-sample Macro-F1, strict success, accuracy and then an
earlier recorded optimization step, without consulting test. Report generation
requires a separate output directory and distinguishes a locked full result
from a provisional incomplete report. For missing results use --allow-partial;
missing is a provisional FAIL, not an inferred answer.

The report writes separate validation and test metrics, per-class counts,
confusion matrix, failures, independent evidence-without-answer records,
field reference denominators, and a source-audit queue. R is partitioned into
match, clear discordance, omitted/abstained, and review; internal flow does
not imply negative peripheral flow. Empty image-review fields stay unavailable.
The private blind key and rationale review files are not suitable for sharing.

For U0–U3, run utility_v3.py with --split train on a locked ten-exam smoke
cache, then use --scorer-calibration pointing to its result for the default
validation comparison. A class-concentrated or insufficient training check
does not establish a valid evaluator. Calibration is a diagnostic screen,
not proof of validity. Independent human image/claim review, matched lesion
and control S4 masks require separate inputs. The report_v3.py history command
accepts a caller-normalized same-split legacy JSONL (case_id, split, truth,
prediction; prediction is one of five codes or FAIL) and verifies common-case
labels before a paired comparison. Legacy normalization is not inferred.

Run the synthetic offline A–F tests (no model required):

    python experiments/qwen_cot_v3/test_report_v3.py -v
