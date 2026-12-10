# MCIAI

面向唾液腺肿瘤超声分析的多模态 AI 研究代码库，融合门诊初诊信息与 CDFI 超声图像，目标是生成标准化超声描述、预测肿瘤亚型并输出结构化影像证据摘要。

## 当前数据与任务

- 392 条病例记录，383 个匿名患者。
- 数据源：病理资料、门诊初诊 JSON、超声报告 JSON 和按病例编号整理的 CDFI 图像文件夹。
- 初诊、超声报告和病理表的病例编号已核对一致。
- 9 个匿名患者各有两条病例记录；训练/验证/测试必须按 匿名患者编号 分组。
- 当前病理表腺体字段为 PG 315 例、SMG 77 例；尚未在该表中观察到第三种腺体代码。

### 五分类病理标签

| ID | 标签 | 中文名称 | 病例数 |
|---:|---|---|---:|
| 0 | ACC | 腺样囊性癌 | 17 |
| 1 | BCA | 基底细胞腺瘤 | 34 |
| 2 | MEC | 黏液表皮样癌 | 18 |
| 3 | PA | 多形性腺瘤 | 259 |
| 4 | Warthin | Warthin瘤（沃辛瘤） | 64 |

这些类别来自当前 病理资料.xlsx 的实际观察值；当前表中没有 Other malignant 或 Other benign 类别。

## 第一阶段 Baseline

工程目录：[experiments/qwen35_baseline](experiments/qwen35_baseline/README.md)

- 模型：Qwen/Qwen3.5-9B Post-trained/Instruct。
- 硬件：Google Colab A100 40GB。
- BF16、非量化、LoRA 微调。
- 输入：门诊初诊文本、显式腺体部位、CDFI 图像。
- 输出任务：五分类、超声描述、由现有 slots 构造的结构化影像证据摘要。
- 分类和报告/证据联合生成均使用全部 392 例，每例构建一个分类任务和一个联合生成任务。
- 源数据中的 needs_manual_check 标记不参与样本筛选。
- 五折划分使用 StratifiedGroupKFold，按匿名患者分组。

**Mask 说明：** 当前 Manifest 记录 Mask 和 NRRD 文件路径，但本版 SFT 尚未实现 Mask 辅助监督，不会将 Mask 输入模型。医生标注的病理因果解释也尚未提供，因此当前 evidence_summary 是弱监督影像观察摘要，不是临床专家推理。

## 已提交的实验代码

- build_manifest.py：数据关联、图像完整性检查、标签映射和患者级五折划分。
- data_pipeline.py：图文 SFT 数据集、prompt、Assistant-only Loss mask 和多模态 Collator。
- train.py：Qwen3.5 LoRA SFT、验证、类别采样和 Drive Checkpoint 同步/恢复。
- evaluate.py：分类、报告生成和证据摘要评估。
- run_experiment.py：Colab 一键执行入口。
- drive_sync.py：训练权重、Checkpoint、日志和测试结果回传 Google Drive。

当前代码已经提交并配有轻量单元测试；真实 9B 模型训练仍需在 Colab A100 Runtime 上进行端到端验证。

## 数据安全

患者级 Manifest、临床文本、图像、Mask、病理资料、Adapter、Checkpoint 和测试预测只保存在受控 Google Drive 中，不应提交到 GitHub。GitHub 只保存代码、配置和不含患者记录的聚合统计。

## 开始实验

Colab 使用说明、依赖安装、一折实验、完整五折实验和结果目录见：

[Qwen3.5-9B Baseline 使用说明](experiments/qwen35_baseline/README.md)
