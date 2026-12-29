# MCIAI Qwen CoT V3 (formal)

Independent Fold 0 experiment. V1, V2 and V3-Pilot code and weights are untouched.
Start from the **original, locally available Qwen3.5-9B snapshot**; V3 creates a
new language-only BF16 LoRA and never loads the old checkpoint-02. This is a
research implementation, not a diagnostic tool.

## Protocol and training

- One inference call per batch, one generated sequence per examination: two
  native images + initial outpatient note → native Thinking containing
  <evidence> (12 visual + 9 clinical fields) → <differential_reasoning> →
  close Thinking → <answer> with one of ACC/BCA/MEC/PA/WT. The same prefix
  is available throughout: the prompt enforces **soft** source separation,
  not an architectural information barrier.
- Only Fold 0's 233 train examinations / 230 patients are eligible for SFT.
  Any screened input is quarantined by recorded reason rather than silently
  rewritten. Validation (79/76) is used for selection, and test (80/77)
  requires a frozen validation-run configuration. No labels, reports,
  patient/encounter IDs, gland metadata or paths enter the inference message.
- The SFT loader creates two views per eligible examination. The first uses
  the exact formal two-image native Thinking prefix and teaches the evidence
  structure, verifiable outpatient spans and explicitly available weak report
  observations. Report-derived labels are not independently verified frame
  truth; missing or uncertain values and unverified free-text details have
  no label loss. The sequence ends at the opening of the differential block,
  **without** a closing Think tag, synthetic differential, class answer or
  EOS. The second is an auxiliary label-only forward with a separate short
  classification prompt (Thinking off, actual pathology code only, no EOS).
  It trains the same LoRA; formal inference still generates once. The
  auxiliary objective does not directly supervise a class code _after_
  reasoning; the full protocol and its accuracy must be evaluated.
- Optional train-only reviewed targets can be supplied with --reviewed-train.
  One JSON object per line: case_id, reviewed:true, and optional visual
  (bmode/cdfi maps of verified strings). Include differential_reasoning only
  if genuinely human-reviewed; it requires all visual fields independently
  supplied. Only such complete reviewed records supervise the continuation
  and EOS inside the full formal training view. The trainer does not generate
  reviewed reasoning or promote Pilot candidates into training.
- The exact expanded tokenized image+text prefix is kept; the tokenizer
  encodes the continuation separately and masks tokens straddling target
  groups. Config records counts and loss per group. Model logs only the
  supervised causal logits positions. Vision and base weights are frozen.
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

GPU training smoke checks two exams per class; no test inference occurs.
The smoke adapter is accepted only by the train inference smoke.

    python "$V" train --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --out "$OUT/train-smoke" --smoke --epochs 1 --microbatch 1
    python "$V" infer --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --adapter "$OUT/train-smoke/checkpoint-01" --split train --out "$OUT/infer-smoke" --batch-size 1

Start a separate full SFT from the original model (choose microbatch and
gradient accumulation after checking GPU peak memory). The files named
checkpoint-01, checkpoint-02, etc. in **this new V3 run** are new adapters,
unrelated to old V1. Training restarts require a new directory; interrupted
inference resumes at the same batch boundary only if configuration matches.
Change of seed, prompt, decoding, batch size, model or input files requires
a new inference run. Default evaluation total generation cap is 4,192 new
tokens, shared by evidence, reasoning and final answer.

    python "$V" train --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --out "$OUT/train-v3" --epochs 3 --microbatch 1 --grad-accum 8
    ADAPTER="$OUT/train-v3/checkpoint-01" # replace with the epoch to validate
    python "$V" infer --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --adapter "$ADAPTER" --split validation --out "$OUT/validation-v3" --batch-size 1
    python "$V" freeze --validation-run "$OUT/validation-v3" --out "$OUT/v3-test-lock.json"
    python "$V" infer --manifest "$MANIFEST" --splits "$SPLITS" --model-dir "$BASE" --adapter "$ADAPTER" --split test --frozen "$OUT/v3-test-lock.json" --out "$OUT/test-v3" --batch-size 1

Optional diagnostics, separate from formal end-to-end scores:

- source-diagnostic --split train is for development and --split validation
  evaluates the selected full adapter. It runs greedy S0 original, S1
  palpation phrase deletion, S2 matched unrelated text deletion when available,
  and S3 empty original note; it stops after evidence. Eligible phrases are
  detected conservatively; review differences against images. S4 lesion and
  matched non-lesion masks, and independent human blind review, are not
  automated here. Missing S2 and invalid outputs are not treated as no change.
- infer --arm direct keeps the same input, model, decoding, class definitions
  and answer contract but drops forced evidence fields; use a separate run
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
token-level details and complete-vs-failed cases are preserved. progress.json
is updated each batch; one valid inference batch invokes model.generate once.

## Tests

    python experiments/qwen_cot_v3/test_v3.py -v
    QWEN_V3_PROCESSOR=/path/to/official-processor-snapshot python experiments/qwen_cot_v3/test_v3.py -v

Official processor tests use paired synthetic NRRD/PNG data and a tiny
randomly initialized Qwen; they do not claim 9B GPU performance or medical
accuracy. Full 9B SFT, real-case evaluation, DPO, RL and human review are
not run by the CPU tests.
