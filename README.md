# MCIAI

面向唾液腺肿瘤超声分析的多模态 AI 研究代码库。项目融合门诊初诊信息与超声图像，目标是生成标准化超声报告、预测肿瘤亚型，并提供基于临床与影像证据的判断依据。

## 当前任务定义

### 输入

1. 门诊初诊信息：以自然语言文本形式输入，保留查体描述和临床语义。
2. 超声图像：使用病例目录中的 CDFI_*.png，作为模型实际使用的超声图像输入。
3. 肿瘤分割 Mask：仅在训练阶段使用，不作为推理阶段的模型输入。

### 输出

1. 结构化、标准化的超声报告。
2. 五分类肿瘤亚型预测。
3. 与临床信息和超声影像证据相对应的判断依据。

当前五个类别的名称和编码应以最新病理标签清单为准。旧版配置中的六分类映射已经废弃，不应直接用于训练。

## 数据与模型存储

患者级原始数据和模型权重存储在受控 Google Drive 中，不提交到 GitHub。

当前 Drive 的 data 目录包含：

- Qwen3.5-9B：Post-trained / Instruct 基座模型。
- 重新标注_按编号整理：按病例编号整理的图像及分割标注。
- 门诊信息-gemini：门诊初诊文本的 Excel 和 JSON 导出。
- 超声报告文字版本-Gemini：超声报告文本的 Excel 和 JSON 导出。
- 病理资料.xlsx：病理资料工作簿。
- experiments：训练、验证、测试的持久化结果。

根据 2026 年 12 月 10 日的项目交接说明，当前共有 392 例病例，392 例均有 CDFI_*.png。病例数不等于独立患者数；所有数据划分必须遵循患者级分组，避免同一患者的数据跨训练集和测试集。

## 当前 Baseline

第一阶段基线设定：

- 模型：Qwen/Qwen3.5-9B（Post-trained / Instruct）
- 硬件：Google Colab A100 40GB
- 精度：BF16，非量化
- 微调：LoRA，r=16、alpha=32、dropout=0.1
- 视觉编码器：冻结
- Mask：训练阶段辅助监督，推理阶段不输入

工程目录：[experiments/qwen35_baseline](experiments/qwen35_baseline/README.md)

当前已经实现：
- 模型权重和 GPU 环境预检。
- LoRA 注入及单图前向/反向传播冒烟测试。
- Checkpoint、最终 Adapter、Processor、训练日志和评估产物的 Google Drive 同步工具。
- 最近完整 Checkpoint 的恢复功能。
- Drive 同步模块的自动化单元测试。

正式多模态训练脚本、数据集构建和评估脚本仍待完成；不能将当前预检脚本视为正式训练入口。

## 仓库结构

~~~text
.
├── configs/                         # 实验配置
├── docs/                            # 数据审计与方法文档
├── experiments/
│   └── qwen35_baseline/              # Qwen3.5-9B 基线工程
├── scripts/                         # 命令行脚本
├── src/mciai/                       # Python 项目代码
└── tests/                            # 测试
~~~

## 数据安全与可复现性

- 不要将患者图像、Mask、门诊记录、病理资料、患者级清单、模型权重、Adapter、Checkpoint 或预测结果提交到 GitHub。
- GitHub 仅保存代码、配置和去标识化文档。
- 实验输出写入 Google Drive 的 data/experiments/qwen35_baseline。
- 数据划分必须按患者分组。
- 缺失/未记录与明确阴性必须区分。
- 每次实验使用独立 run_id，保存配置、随机种子、环境信息、训练日志和评估结果。

## 环境与使用

Qwen3.5 基线的 Colab 环境、预检、Drive 同步和恢复步骤，请参阅：

[Qwen3.5-9B Baseline 使用说明](experiments/qwen35_baseline/README.md)

