# MCIAI：Qwen 视觉信号遗忘、错解与诊断读出

这个入口沿用原有患者级划分，在冻结的 Qwen3.5-9B 上比较外部线性可读性、模型自身词表读出和定点干预。它不替代五分类联合生成评估，也不更新 Qwen 或 LoRA。推荐先跑 Fold 0 的 2A、3，接着跑 4A、2B，4B 等人工审核标注齐备后单独跑。

## 五亚型与验证集扩展

原来的腮腺 BCA/PA 模式仍是默认，并保留与历史结果的对照。要同时评估 ACC、BCA、MEC、PA、Warthin，在下方命令中加：

```bash
--task five-class --eval-split both
```

例如把双图 step 50/150 的调用改成 `--experiments 2a 3 --protocol dual-v1 --fold 0 --task five-class --eval-split both`，其余权重、manifest 和 split 路径不变；输出目录必须选新的。第二阶段可用同样选项运行 `--experiments 4a 2b`。4B 仍按人工核实的可见征象选样，不按病理亚型比例抽样；如果用 `both`，把人工 CSV 的每行标成其真实的 `test` 或 `validation`。

- `test/` 是主报告；`validation/` 分开看；`pooled_exploratory/` 是两者合并后的探索性统计，不是额外的独立测试集，也不用它选择阈值、层、剂量或 checkpoint。
- 每个 split 保留真实病例比例，不补采样。输出每类样本数、one-vs-rest AUROC、召回率和最常见误分类，另有各可估类别等权的宏平均；某类缺少正例或负例时 AUROC 留空，不填 0 或 0.5。保留腺体字段用于检查腺体构成。
- 五类仍使用同一个提示和与类别字符串相对应的完整候选序列分数。各类别的 margin 是该类 log 分数减去其余四类分数的 log-sum-exp。它不是自由生成五分类，也不是校准过的病理概率。
- 原验证集没有参与梯度更新，但曾用于挑选 checkpoint。外部探针只用原训练划分拟合；验证集、测试集、合并结果不参与拟合。真实权重仍从 Drive 直接读。

| 编号 | 操作 | 看什么 |
|---|---|---|
| 2A | 相同病例、同一诊断提示下比较每一层独立线性探针和模型原装 RMSNorm + lm_head 的 Logit Lens | 保存 L1–L32；图上标 L4/8/12/16/20/24/28/32。看两条读出曲线何时分离，不依赖事后挑出的 L12 峰值。 |
| 3 | 在 L16/20/24/28/32 分别对 B-mode 和 CDFI 施加注意力剂量；可另做五层联合 | 读出端 AUROC、BCA/PA 平均 margin 和实际视觉注意力质量。γ>0 用加性 log(γ)，γ=0 屏蔽目标图像键，γ=1 为同实现对照。 |
| 4A | 训练患者上拟合标准化后的 L12 探针，把同一方向应用到后续层 | 看外部读出幅值、AUROC 和独立方向余弦；共同方向失效不等于所有诊断信息消失。 |
| 2B | 同病例 L12 残差按指定 λ 注入 L24/28/32 决策位置 | 与 λ=0 比较读出端排序和逐病例 margin。补丁只改共同答案起点，不改候选各自的后续 token。跨层注入也会改变表征尺度，只作为局部干预证据。 |
| 4B | 仅给超声图像，按人工已核实可见的征象做二选一 | 按征象统计 AUROC、准确率和可评估数量；排除未知或该帧不可见的标签，不使用报告、病理、门诊文本或腺体标签构造提示。 |

BCA vs PA 分差为同一决策提示下两条候选续写的完整 log 概率之差，不包含结束 token。多 token 候选不以首 token 替代。用 FP32 计算选定位置的词表投影和 log-softmax，不需要把整模型变成 FP32。前向模型参数保持原有精度；BF16 输出转 FP32 不会恢复已经舍入的信息。2A 的末层应和同一评分实现的无干预终点对齐。拟合外部探针使用原训练患者，并且不使用留出患者挑选阈值、层、剂量或正则配置。

## Colab

先挂载 Google Drive。按照 [Colab 环境说明](README.md) 安装依赖，建议使用历史实际训练版本 `transformers==5.27.0`、`peft==0.22.0`。从仓库根目录执行；只把数据集移到本地，权重从 Drive 直接读。

```bash
python experiments/qwen35_baseline/stage_dataset.py --output-dir /content/mciai_dataset --workers 4
```

示例为历史双图 v1 的 step 50 和 step 150；保留相同样本、原划分和提示词，每组输出到独立目录。把以下整块置于 Colab 的 `%%bash` 单元格或在 shell 执行：

```bash
set -euo pipefail
DATA=/content/mciai_dataset
DRIVE=/content/drive/MyDrive/data
ROOT="$DRIVE/experiments/qwen35_baseline"
RUN="$ROOT/qwen35_bf16_lora_r64_dual_image_v1_seed42_fold0"
OUT="$ROOT/vision_mechanisms/$(date +%Y%m%d_%H%M%S)"

for step in 50 150; do
  python -u experiments/qwen35_baseline/run_vision_mechanisms.py \
    --experiments 2a 3 --protocol dual-v1 --fold 0 \
    --manifest "$DATA/manifest.csv" --splits "$DATA/splits.json" \
    --model-dir "$DRIVE/Qwen3.5-9B" --adapter-path "$RUN/checkpoints/checkpoint-$step" \
    --run-config "$RUN/metadata/run_config.json" --checkpoint-label "dual-v1-step$step" \
    --output-dir "$OUT/dual-v1-step$step"
done
```

其他对照：

- 官方未后训练 `Qwen/Qwen3.5-9B-Base`：准备完整 snapshot；传其 Drive 路径给 `--model-dir`，用 `--no-lora --checkpoint-label pretrained-base`，保留 `--protocol dual-v1`。若需复用同一个兼容 tokenizer/processor，显式传 `--processor-dir`。不要假定现有 `Qwen3.5-9B` 目录就是官方 Base。
- 当前后训练基座卸掉医学 LoRA：`--model-dir "$DRIVE/Qwen3.5-9B" --no-lora --checkpoint-label posttrained-no-lora`；用于区分通用后训练与医学微调效应。
- 单图历史参照：`--protocol single`，使用 `qwen35_bf16_lora_r64_v1_seed42_fold0/final_adapter` 和同 run 的元数据。用 `--experiments 2a 4a` 作单图参照；当前实验 3 仅支持双图。
- 第二阶段可将 `--experiments 2a 3` 改为 `--experiments 4a 2b`。做 4B 时单独指定 `--experiments 4b --objective-annotations PATH`，选用独立输出目录。

实验 3 直接干预视觉 token，不是换图，不需要每次重新抽供体。若额外跑配对换图，固定 5 个种子并保留每种子的分差与汇总，不把它们当作五折。所有结果只写私有 Drive。Fold 0 的病例少，多个剂量、多个层和同一批病例不是独立复现；不要把单一曲线定性为遗忘或错解。

## 4B 人工审核表

`--objective-annotations` 接受私有 CSV，表头为：

```csv
case_id,split,sign,human_verified,visibility,label
```

- `split` 必须是与当前折一致的 `test` 或 `validation`；只接受允许的留出病例 ID，`human_verified` 填 `true`。
- `visibility` 填 `assessable` 或 `not_assessable`。前者填二元 `label`（`0` 否，`1` 是），后者留空。人工需要检查送给模型的同一张静态帧。
- `sign` 只接受 `microcyst_or_cleft`、`margin_clear`、`echo_homogeneous`、`color_flow_present`。前三项用灰阶，最后一项用 CDFI。脚本对调选项 A/B 并合并评分；单图没有灰阶时记为不支持。

## 验证与产出

```bash
python experiments/qwen35_baseline/run_vision_mechanisms.py --synthetic --protocol dual-v1   --experiments 2a 4a --output-dir /tmp/mciai-mechanism-smoke
python -m unittest discover -s experiments/qwen35_baseline -p 'test_*.py'
```

- 2A：`logit_lens_layers.csv`、`logit_lens_cases.csv` 和逐层图。
- 3：`attn_dose_response.csv`、逐病例分差、实际注意力质量、SDPA/eager 等价性检查和剂量图。可先用 `--attention-layers 16` 检查单个锚点；正式扫描省略该参数。`--attention-joint` 是可选的五层联合干预。
- 4A：`cross_layer_transfer.csv`、逐病例方向分数及逐层图。
- 2B：`activation_patching.csv`、`activation_patching_cases.csv`。
- 4B：`objective_signs_eval.csv`、逐例征象分数及不可评估状态。
- `mechanism_run.json` 最后写入。不要将只出现部分 CSV 的运行当作完成。
