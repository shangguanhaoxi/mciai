# Qwen3.5-9B 双图：Fold0 显式诊断过程导出

冻结现有 BF16 基座与 LoRA，使用原始 Fold0 验证集 79 例、测试集 80 例，不训练、不重分组。每次只给当前病例的灰阶 B-mode、CDFI 和初诊文本。病理真值和真实超声报告不进入提示、不进入生成结果。初诊文本按原 manifest 读取，未经内容清洗；正式运行前应确认字段确实来自初诊。

默认打开 Qwen 原生 thinking，并提示最终输出「按来源记录所见 → 比较亚型并说明支持/反对证据 → 最终标签」的 JSON。脚本把模板预填的 `<think>` 与模型实际续写分开记录。`--thinking explicit-only` 可单独运行关闭原生 thinking、仅提示显式解释的版本；应使用另一输出目录。两种模式都只记录模型实际生成的文本，并不证明文本等同于内部机制或诊断证据正确。

## Colab

**1.** 选择 BF16 CUDA GPU（如 L4/A100），挂载 Drive：

```python
from google.colab import drive
drive.mount('/content/drive')
```

**2.** 克隆此实验分支、安装依赖，只暂存数据集；模型与 LoRA 不复制到本地：

```bash
%%bash
set -euo pipefail
git clone --branch feature/qwen-cot-capture --single-branch https://github.com/shangguanhaoxi/mciai.git /content/mciai-cot
cd /content/mciai-cot
python -m pip install -r experiments/qwen35_baseline/requirements-colab.txt 'transformers==5.27.0' 'peft==0.22.0'
python experiments/qwen35_baseline/stage_dataset.py --output-dir /content/mciai_dataset --workers 4
```

**3.** 用与 Astra 对比口径相同的 Qwen 双图 v1 step 150 权重。先跑 2+2 小样；确认 `cot_run_summary.json` 有记录、实际原始输出与截断情况合理后，再把 `STAGE=smoke` 改为 `STAGE=full` 重跑此格。改提示、权重、模式或 token 上限时另开目录，不续跑旧结果。退出后重新挂载、暂存相同数据并用同一组参数可续跑。不要开两个会话写同一个目录。

```bash
%%bash
set -euo pipefail
cd /content/mciai-cot
D=/content/drive/MyDrive/data
DATA=/content/mciai_dataset
X=experiments/qwen35_baseline
ROOT="$D/experiments/qwen35_baseline"
RUN="$ROOT/qwen35_bf16_lora_r64_dual_image_v1_seed42_fold0"
MODE=native
STAGE=smoke
CAP=3072
EXTRA=()
case "$STAGE" in
  smoke) EXTRA+=(--smoke-count 2) ;;
  full) ;;
  *) echo 'STAGE 必须为 smoke 或 full' >&2; exit 2 ;;
esac
python -u "$X/run_cot_capture.py" \
  --manifest "$DATA/manifest.csv" --splits "$DATA/splits.json" \
  --model-dir "$D/Qwen3.5-9B" --adapter-path "$RUN/checkpoints/checkpoint-150" \
  --run-config "$RUN/metadata/run_config.json" --checkpoint-label dual-v1-step150 \
  --eval-split both --thinking "$MODE" --max-new-tokens "$CAP" \
  --output-dir "$ROOT/cot_capture/fold0_dual-v1_step150_${MODE}_${CAP}_${STAGE}" \
  --resume "${EXTRA[@]}"
```

## 文件

- `validation/cot_predictions.jsonl`、`test/cot_predictions.jsonl`：同一病例一行。保留原始解码和续写 token ID，独立保存 `native_think`、`evidence_observation`、`differential_reasoning` 和 `tumor_subtype`，以及结束、格式与截断状态。
- `*/cases/`：一例一个原子保存文件，断点续跑跳过已保存病例，包括已截断和格式异常的记录。运行出错未保存的病例在续跑时继续生成。
- `cot_run_config.json`：保存生成模式、实际依赖版本、checkpoint 路径、输入/划分指纹与 token 上限。不同配置不可混写。
- `cot_run_summary.json`：所有所选病例已保存后写入，分别统计 EOS、触顶、解析失败、缺少字段、think 边界等。`complete_eos` 只表示格式完整且正常停止，不代表推理正确。触顶和解析失败的病例仍保留完整的已生成文本，不补写。

病例级结果留在私有 Drive。这个新提示的自由生成结果与原五候选分数不是同一指标，不应覆盖原始结果。

## CPU 测试

```bash
python -m unittest discover -s experiments/qwen35_baseline -p 'test_cot_capture.py'
```

测试用合成病例和模拟生成器覆盖入口、病例分组、数据隔离、think 边界、截断和续跑；真实模型与实际病例需在 Colab 先做小样验证。
