# Unified offline evaluation (Fold 0)

CPU only; Python standard library. No model loading or regeneration. Run from the repository root after mounting Drive in Colab:

```bash
python experiments/unified_evaluation/recompute_metrics.py --tag fold0_v1
```

Default: Qwen3.5 dual-image BF16, EchoVLM, Hulu-Med warmupfix, MedGemma test_v2. All four must have exactly the frozen 80 test cases; the source labels and patient IDs must match the 392-case Drive manifest. No silent skipping, no fallback to standalone classification, no overwriting existing outputs. If MedGemma is not ready, run with `--models qwen35_dual_bf16 echovlm hulumed --tag fold0_partial_v1`. For a different completed MedGemma evaluation, specify `--medgemma-tag test_v3`. Optional single-image ablations: add `qwen35_single_bf16 qwen35_single_qlora` to the explicit model list. They are marked separately.

Rules: parse the first object beginning at the first opening brace, allow trailing commentary for extraction, reject malformed JSON, duplicate keys and nonstandard constants; do not search later nested objects or repair output. Strict JSON means no leading/trailing text. Schema checks exact required keys, report type/nonempty, and canonical label. Classification comes only from the joint object's subtype (case-insensitive exact code); INVALID remains in the denominator. Character ROUGE-L removes whitespace. Evidence compares literal JSON values on reference fields other than null and 未提及; no synonym matching. Binary sensitivity/specificity use all respective true-class cases, counting INVALID as failure. These definitions may differ from historical metrics. Offline re-evaluation does not equalize original generation settings, training protocols or inputs.

Outputs: MyDrive/data/experiments/unified_evaluation/<tag>/comparison.csv, protocol.json (source hashes), status.json, and per-model summary, classification report, confusion matrix, evidence field denominators and predictions.jsonl. Original predictions remain unchanged. No patient records are committed to GitHub.

