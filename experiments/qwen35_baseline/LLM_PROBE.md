# Qwen3.5：LLM 分层探针与逐模态分类分差

这个独立诊断不改变 SFT、现有评估器或 checkpoint。首轮只研究腮腺 BCA / PA，使用已有患者级划分。输出是探索性诊断，不是新的五分类分数，也不是对任一层的因果定位。

## 先跑合成数据

在仓库根目录：

```bash
python experiments/qwen35_baseline/run_llm_probe.py \
  --synthetic --protocol dual-v1 --output-dir /tmp/mciai-probe-smoke
```

这一步验证流程和导出，不读取真实资料，也不验证 BF16 模型加载或真实输出。

## 用已有 checkpoint 运行

在已有 Qwen 推理依赖、权重和本地超声文件齐备的环境执行。每个 checkpoint、协议和 fold 使用独立输出目录。

```bash
python experiments/qwen35_baseline/run_llm_probe.py \
  --manifest /path/to/manifest.csv --splits /path/to/splits.json --fold 0 \
  --protocol dual-v1 --model-dir /path/to/Qwen3.5-9B \
  --adapter-path /path/to/dual-v1/final_adapter \
  --output-dir /path/to/private-results/dual-v1-fold0
```

- `--protocol dual-v1` 只搭配 v1 checkpoint，`dual-v2` 只搭配 v2。`single` 使用已有单图 checkpoint 的 CDFI 输入，不等同于把双图模型的一路拿掉。传入合并后的权重目录时不填 `--adapter-path`。建议附加 `--run-config /path/to/metadata/run_config.json` 校验权重协议和 fold；没有可用元数据时需要手动确认。
- 病理标签仅用于筛选、拟合和评估探针，不作为模型输入。真实报告、病例清单、图像和结果应留在获准的私有环境，不能提交 GitHub。
- 固定亚型答案位置做受限评分，不自由生成报告。类别分差是两种候选续写的对数概率之差；如果候选拆成多个 token，它不是单个位置的原始 logit 差。不要将它与历史联合生成的准确率直接比较。如果标签拆分成多个 token，同一次模型调用内会并行评分两条候选序列，不等同于只处理一个序列。

## 怎么读结果

- `margins.csv`：每条输入条件的 BCA 与 PA 分差。比较原图与仅替换灰阶 / CDFI 的配对结果；正的「原图减换图」表示原图较替换图更倾向 BCA，不意味着对 PA 病例也是改善。
- `layers.csv`、`layer_curve.svg`：各层线性探针的留出 AUROC 曲线。探针只拟合训练患者，在未参与拟合的患者上测原图和换图。LLM 不训练。高 AUROC 说明该读出能区分类别，不代表模型最终用到了这些信息。
- `run.json`：运行设置和诊断记录。Fold 0 用于找候选瓶颈，不作为确认性检验。
- 换图使用同腺体、同划分的不同患者，不按病理标签挑供体。它能检验分数是否依赖这一路图像，不能证明模型识别了具体征象；错配的超声视图本身也可能产生分布偏移。
