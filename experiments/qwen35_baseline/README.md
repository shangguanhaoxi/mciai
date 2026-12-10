# Qwen3.5-9B 多模态 LoRA Baseline

本目录提供一套可在 Google Colab A100 40GB 上运行的首版多模态 SFT 实验流程，包括病例 Manifest、五分类标签映射、患者级五折划分、LoRA 训练、分类/报告评估和 Google Drive 自动持久化。

## 1. 数据核查结论

数据来源均在 Google Drive 的 data/ 目录中：

- 病理资料.xlsx，Sheet：匹配结果（392条）
- 门诊信息-gemini/outpatient_gemini_392.json
- 超声报告文字版本-Gemini/ultrasound_cot_clean_392_v3.json
- 重新标注_按编号整理/病例号/CDFI_*.png

已核对的源表关系：

- 病理表、初诊 JSON、超声报告 JSON 各有 392 条记录。
- 三份数据的 392 个病例编号完全一致，且当前顺序一致。
- 图像根目录有 392 个病例文件夹，文件夹名称与病理表的 392 个病例编号完全匹配。
- 392 条病例记录对应 383 个匿名患者；9 个患者有两条病例记录。
- 数据划分使用 匿名患者编号 分组，不能按病例编号随机拆分。

## 2. 五分类映射

映射来自病理表实际出现的 病理亚型 字段，按固定顺序编码：

| ID | 病理标签 | 中文名称 | 病例数 | 匿名患者数 |
|---:|---|---|---:|---:|
| 0 | ACC | 腺样囊性癌 | 17 | 17 |
| 1 | BCA | 基底细胞腺瘤 | 34 | 33 |
| 2 | MEC | 黏液表皮样癌 | 18 | 16 |
| 3 | PA | 多形性腺瘤 | 259 | 254 |
| 4 | Warthin | Warthin瘤（沃辛瘤） | 64 | 63 |
| | **合计** | | **392** | **383** |

当前病理表没有出现 Other malignant 或 Other benign。代码遇到未知病理标签会直接报错，不会自动并入“其他”。

机器可读映射见 label_mapping.json。运行 build_manifest.py 后，也会在 Drive 的 Manifest 目录重新生成来源映射及计数。

## 3. 训练任务与监督边界

模型输入：

1. 门诊初诊自然语言文本。
2. 腺体部位（PG/SMG，显式输入）。
3. 对应病例的 CDFI 超声图像。

模型训练包含两个任务：

- **分类任务：** 392 例全部参与，目标为 ACC/BCA/MEC/PA/Warthin 五分类。
- **联合生成任务：** 全部 392 例均参与，生成 cot_ultrasound_text 对应的超声描述、病理亚型和结构化影像证据摘要。

源 JSON 中的 needs_manual_check 字段不再参与筛选；所有病例均视为已完成检查，不再因该字段排除训练或测试样本。

evidence_summary 由现有 slots 字段构造，是结构化影像观察要点的弱监督目标，不是临床专家标注的病理因果推理。当前数据没有独立的医生判断依据标注，因此本版不能把模型生成的 evidence summary 评价为经过验证的临床解释。

**Mask 的边界：** Manifest 会记录 .seg.nrrd 和 .nrrd 的路径及文件是否存在，但本版 SFT 不将 Mask 输入模型，也没有实现 Mask 与视觉 token 的空间对齐辅助损失。Mask 相关方法应在独立方法版本中实现和验证，不能把“记录 Mask 路径”误认为“已使用 Mask 监督”。

## 4. 五折患者级划分

build_manifest.py 使用 StratifiedGroupKFold(n_splits=5)：

- 外层：每折约 20% 患者作为测试集。
- 内层：在外层训练患者中再做患者级四折划分，取其中一折作为验证集。
- 每个病例在五折中恰好作为测试病例一次。
- 同一个 匿名患者编号 不会跨训练、验证和测试集合。

默认 seed=42。splits.json 会保存每折的病例 ID 清单和样本数，便于复现实验。

## 5. 文件说明

| 文件 | 作用 |
|---|---|
| build_manifest.py | 读取病理/初诊/超声 JSON，核对病例关联，扫描全部图像目录，生成 Manifest、标签映射、审计摘要和五折划分 |
| data_pipeline.py | Qwen3.5 图文对话、分类/联合任务目标、Assistant-only Loss mask、多模态 Collator |
| train.py | BF16、语言模型 LoRA、类别逆平方根频率采样、验证、自动 Checkpoint 同步和断点恢复 |
| evaluate.py | 分类、报告生成、影像证据摘要评估；保存预测和指标并同步 Drive |
| run_experiment.py | Colab 一键入口：挂载 Drive、生成 Manifest、复制模型、预检、训练、测试、五折汇总、刷新并卸载 Drive |
| drive_sync.py | Checkpoint、Adapter、Processor、日志和评估结果持久化 |
| preflight.py | 模型快照、GPU、LoRA 注入和图文反向传播冒烟测试 |
| test_data_pipeline.py | 五分类、证据字段和患者级分组划分单元测试 |
| test_drive_sync.py | Drive 同步及恢复单元测试 |

患者级 manifest.csv/jsonl、splits.json 和测试预测只写入 Google Drive，不提交 GitHub。

## 6. Colab 一键运行

### 6.1 准备 Runtime

在 Colab 选择 A100 40GB Runtime。新建 Notebook 单元格执行：

~~~bash
!git clone https://github.com/shangguanhaoxi/mciai.git
%cd mciai
!pip install -r experiments/qwen35_baseline/requirements-colab.txt
~~~

run_experiment.py 会自动挂载 Google Drive。首次运行会将 Drive 中约 19.3 GB 的 Qwen3.5-9B 模型复制到 /content/models/Qwen3.5-9B；后续同一 Runtime 会复用本地副本。

### 6.2 先运行一个 Fold

建议第一次先跑 Fold 0：

~~~bash
!python experiments/qwen35_baseline/run_experiment.py --fold 0
~~~

一键流程会自动：

1. 挂载 Drive 并检查数据路径。
2. 运行 build_manifest.py（Manifest 不存在时自动生成）。
3. 扫描全部 392 个病例目录，要求每例恰好有一个可读取的 CDFI_*.png。
4. 检查 .seg.nrrd、.nrrd 是否存在并记录缺失情况。
5. 复制模型到 Colab 本地磁盘。
6. 运行 preflight.py。
7. 训练 Fold 0。
8. 评估 Fold 0。
9. 同步 Adapter、Checkpoint、训练日志和测试结果。
10. 刷新并卸载 Drive。

等待命令正常结束后，再在 Colab 界面断开 Runtime。

如果数据源发生更新，需要重新扫描图像并重建 Manifest，可加 --rebuild-manifest。默认复用已验证的 Manifest，避免每次启动都重复扫描。

### 6.3 运行完整五折

单折流程确认正常后：

~~~bash
!python experiments/qwen35_baseline/run_experiment.py --all-folds
~~~

五折按顺序执行，不并行占用 A100。全部完成后会在 Drive 生成 pooled 五折分类预测、混淆矩阵和汇总指标。

### 6.4 小规模冒烟测试

如果只想先确认数据加载和训练/生成链路，可以运行：

~~~bash
!python experiments/qwen35_baseline/run_experiment.py \
  --fold 0 \
  --max-train-examples 16 \
  --eval-limit 4 \
  --rebuild-manifest \
  --run-tag smoke
~~~

这只用于检查程序能否运行，不能作为正式实验结果，也不会生成完整五折汇总。冒烟测试使用独立的 smoke Run ID，不会与正式 v2 Checkpoint 混用。

## 7. 默认训练配置

- Base model：Qwen/Qwen3.5-9B Post-trained/Instruct。
- Precision：BF16，不量化。
- Vision encoder：冻结。
- LoRA：r=16，alpha=32，dropout=0.1。
- LoRA target：language_model 下的 nn.Linear，排除视觉模块和 lm_head。
- Per-device batch size：1。
- Gradient accumulation：8。
- Epoch：3。
- Learning rate：1e-4。
- Optimizer：AdamW。
- Scheduler：Cosine，warmup ratio=0.05。
- Gradient checkpointing：开启。
- Checkpoint：每 25 个 optimizer steps 保存并同步。
- 本地保留最近 2 个 Checkpoint；Drive 保留最近 2 个及 best checkpoint。
- 保存 Optimizer、Scheduler 和 RNG 状态，支持断点续训。

以上是首轮可运行配置，不代表已经在 Colab A100 上完成实测。显存、吞吐和训练 loss 需要首轮 Runtime 运行后确认。

## 8. 断点恢复与结果保存

默认 run_id：

qwen35_lora_v2_seed42_fold0

train.py 会先在 Drive 中查找最近一个完整同步的 Checkpoint，复制回 Colab 本地后传给 trainer.train(resume_from_checkpoint=...)。完整性标记和文件清单检查不通过的 Checkpoint 不会用于恢复。

每折 Drive 输出：

~~~text
data/experiments/qwen35_baseline/
├── data_manifest/
│   ├── manifest.csv
│   ├── manifest.jsonl
│   ├── label_mapping.json
│   ├── splits.json
│   └── audit_summary.json
├── qwen35_lora_v2_seed42_fold0/
│   ├── checkpoints/
│   ├── latest_checkpoint.json
│   ├── final_adapter/
│   ├── logs/
│   ├── metadata/
│   ├── evaluation/
│   └── _RUN_STATUS.json
└── cross_validation_v2_seed42/
~~~

测试结果包括：

- classification_predictions.csv
- classification_metrics.json
- classification_report.csv
- confusion_matrix.csv
- joint_predictions.csv
- report_metrics.json
- evidence_metrics.json
- evaluation_summary.json

## 9. 评估指标

分类：
- Accuracy
- Macro-F1
- Weighted-F1
- Balanced Accuracy
- Per-class Precision / Recall / F1
- Confusion Matrix

报告生成：
- 字符级 ROUGE-L
- JSON 解析成功率

证据摘要：
- 字段级 exact accuracy
- 整体 exact match rate

报告指标和证据摘要指标均在全部测试病例上计算。证据摘要指标只反映模型对现有 slots 弱监督目标的复现能力，不等同于临床解释正确性。

## 10. 独立运行命令

如果不使用一键脚本，可按顺序执行：

~~~bash
python experiments/qwen35_baseline/build_manifest.py
python experiments/qwen35_baseline/train.py --fold 0
python experiments/qwen35_baseline/evaluate.py --fold 0
~~~

evaluate.py 默认在评估结束后刷新并卸载 Drive。不要在训练/测试或文件同步尚未完成时断开 Colab Runtime。

## 11. 当前明确未实现的内容

1. Mask 到视觉 token 的空间映射和辅助损失。
2. 医生标注的病理判断依据/因果解释监督。
3. 医学知识 RAG。
4. ROSE、OT 和图模块。
5. 多图像、多帧或多 ROI 的病例级聚合。

本工程是第一阶段可运行的 Qwen3.5 多模态 SFT baseline，不应将其描述为已经实现完整 MCIAI 方法。
