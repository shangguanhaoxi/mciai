# EchoVLM × Qwen 视觉诊断

使用既有 BF16 权重，不训练大模型或 LoRA。实验一和四拟合冻结视觉探针；实验二和三共用 Full 的分层推理缓存，只在 Fold 0 训练患者拟合轻量分类头。报告、病理、Mask 和病例编号不是分类输入。所有逐例输出和缓存均留在私有 Drive，不提交 GitHub。

## Colab

新建 GPU Runtime，按顺序执行。已有本地数据无需再次复制；权重直接从 Drive 读取。

**1. 挂载 Drive（Python）**

```python
from google.colab import drive
drive.mount("/content/drive")
```

**2. 准备代码及本地数据**

```bash
%%bash
set -euo pipefail
git clone --single-branch -b feature/echovlm-v2-dual-image https://github.com/shangguanhaoxi/mciai.git /content/mciai_echo
cd /content/mciai_echo
python -m pip install -q -r experiments/echovlm_v2_7b/requirements-colab.txt transformers==5.27.0 peft==0.22.0
if [[ ! -f /content/mciai_dataset/manifest.csv || ! -f /content/mciai_dataset/splits.json ]]; then
  python -u experiments/qwen35_baseline/stage_dataset.py --output-dir /content/mciai_dataset --workers 4
fi
cat >/content/mciai_echo_paths.sh <<'SH'
D=/content/drive/MyDrive/data
E="$D/experiments/echovlm_v2_7b/echovlm_v2_7b_bf16_lora_r64_dual_image_v1_seed42_fold0"
Q="$D/experiments/qwen35_baseline/qwen35_bf16_lora_r64_dual_image_v1_seed42_fold0"
OUT="$D/experiments/echovlm_v2_7b/visual_diagnostics/fold0_v1"
M=/content/mciai_dataset/manifest.csv
S=/content/mciai_dataset/splits.json
X=/content/mciai_echo/experiments/echovlm_v2_7b
SH
```

已有相同目录时，不重复 clone；进入目录并运行 `git pull --ff-only`。改变输入、模型、分折或代码版本时使用新的输出目录，不混用不同配置的缓存。

**3. 实验一：视觉提取和五折对照**

```bash
%%bash
set -euo pipefail
source /content/mciai_echo_paths.sh
python -u "$X/run_visual_diagnostics.py" extract --manifest "$M" \
  --model-dir "$D/echovlm_v2_7b" --features-dir "$OUT/smoke_visual" --limit 2
python -u "$X/run_visual_diagnostics.py" extract --manifest "$M" \
  --model-dir "$D/echovlm_v2_7b" --features-dir "$OUT/echo_features"
python -u "$X/run_visual_diagnostics.py" probe --manifest "$M" --splits "$S" \
  --features-dir "$OUT/echo_features" \
  --qwen-features-dir "$Q/visual_probe_dual_image_v1/features" \
  --qwen-adapter-path "$Q/checkpoints/checkpoint-50" \
  --output-dir "$OUT/visual" --bootstrap 5000
```

主比较预先固定为双图末层（Merger 前）。以患者级合并折外 Macro-F1 为主，查看配对 Bootstrap 区间和各折差值。中层、Merger 后、单图及专项二分类是辅助。冻结 Qwen 缓存必须通过来源和视觉参数未被 LoRA 改写的检查；若不匹配，不以旧缓存充当合格对照。

**4. 实验二和三：共享 Full 缓存**

```bash
%%bash
set -euo pipefail
source /content/mciai_echo_paths.sh
args=(--manifest "$M" --splits "$S" --model-dir "$D/echovlm_v2_7b"
  --adapter-path "$E/final_adapter" --run-config "$E/metadata/run_config.json"
  --checkpoint-label echo-step150)
python -u "$X/run_llm_diagnostics.py" "${args[@]}" --output-dir "$OUT/smoke_llm" --smoke-count 2
python -u "$X/run_llm_diagnostics.py" "${args[@]}" --output-dir "$OUT/llm" \
  --joint-predictions "$E/evaluation_joint_v1/predictions.jsonl" --bootstrap 5000
```

烟雾测试只检查载入、图像顺序及分数，不用于汇报。真实推理分阶段写入 Drive；统计阶段可以在同一路径加 `--offline` 复用完整缓存。验证与测试分报。原生标签候选分数不含停止 token；多 token 标签的后续位置在对应候选前缀下计分，外部层探针只读取答题前的位置。历史联合生成独立列示。

**5. 实验四（可选）：冻结视觉征象探针**

```bash
%%bash
set -euo pipefail
source /content/mciai_echo_paths.sh
python -u "$X/run_visual_diagnostics.py" signs --manifest "$M" --splits "$S" \
  --features-dir "$OUT/echo_features" --output-dir "$OUT/signs"
```

只用已有特征缓存；报告是弱参考，不是同一静态帧的金标准。未提及、冲突和含糊条目不作阴性。

## 解读边界

- 各模型保留原生模板和处理器，统一病例、图源、标签语义、候选序列计分和评价。模型间差异不能单独归因于超声预训练。
- Full 与 Clinical Only 使用同一 Full 训练探针，分别比较探针和原生端的加图增益。模态移除会改变输入分布，不等同于因果证明。
- 五折患者级视觉结果不能与单折检查级原生结果直接相减。对照只能在同一 Fold 0 样本和同一统计单位下解释。

## 可选：离线复核同一 Fold 0 上的跨模型差值

用现有 Qwen Step 150 的五候选缓存和实验一的折外预测，不重新跑 Qwen。固定使用同一批测试检查，按患者整组 Bootstrap。两系统的模板和处理器不同，结果只作探索性对照。

```bash
%%bash
set -euo pipefail
source /content/mciai_echo_paths.sh
QTEST="$D/experiments/qwen35_baseline/vision_mechanisms/five_class_20261220_150709/dual-v1-step150/test"
python "$X/compare_diagnostic_endpoints.py" --manifest "$M" --splits "$S" \
  --visual-oof "$OUT/visual/visual_oof.csv" \
  --echo-cases "$OUT/llm/native_endpoint_cases.csv" \
  --qwen-cases "$QTEST/logit_lens_cases.csv" \
  --output "$OUT/matched_fold0.json"
```
