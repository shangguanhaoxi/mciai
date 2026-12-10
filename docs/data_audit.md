# 数据审计与训练前检查

## 1. 数据源

Google Drive data/ 下当前数据：

- 病理资料.xlsx
- 门诊信息-gemini/outpatient_gemini_392.json
- 超声报告文字版本-Gemini/ultrasound_cot_clean_392_v3.json
- 重新标注_按编号整理/病例号/

病理表 Sheet：匹配结果（392条）。

## 2. 已核对的病例关联

- 病理表 392 条，病例编号唯一。
- 初诊 JSON 392 条，病例编号唯一。
- 超声报告 JSON 392 条，病例编号唯一。
- 三份数据的病例编号集合完全相同，顺序也一致。
- 图像根目录有 392 个病例文件夹，文件夹名与病理表的 392 个编号完全匹配。
- 9 个匿名患者有两条病例记录；总计 392 条病例记录、383 个唯一匿名患者。
- 后缀 -1、-2 必须保留在 case_id 中；患者分组使用 匿名患者编号，不能通过删除后缀后覆盖病例记录。

抽查的病例文件夹包含：
- <case_id>.nrrd
- <case_id>.seg.nrrd
- CDFI_224.png

build_manifest.py 会在 Colab 运行时扫描全部 392 个病例文件夹，要求每例恰好有一个可读取的 CDFI_*.png；若缺失、多图或图像损坏会终止 Manifest 构建。Mask/NRRD 是否存在会逐例记录，但不阻断当前 baseline。

## 3. 实际五分类标签分布

病理表 病理亚型 实际只出现以下五类：

| 标签 | 病例数 | 匿名患者数 | 良恶性 |
|---|---:|---:|---|
| ACC | 17 | 17 | 恶性 |
| BCA | 34 | 33 | 良性 |
| MEC | 18 | 16 | 恶性 |
| PA | 259 | 254 | 良性 |
| Warthin | 64 | 63 | 良性 |
| **合计** | **392** | **383** | |

旧版的 Other malignant、Other benign 不在当前病理表的实际标签值中，不能沿用。MEC 的分化程度保留在 病理类型 字段，不作为额外分类类别。

## 4. 初诊与超声报告

- 初诊目标字段：门诊初诊文本。
- 超声描述目标字段：cot_ultrasound_text。
- 结构化影像观察字段：slots。
- 超声数据有 72 条 needs_manual_check=True，原因包括多发病灶、双侧病灶、原始描述语义存疑等。

当前训练策略：
- 五分类任务使用全部 392 条病理标签。
- 报告/证据联合生成任务只使用 needs_manual_check=False 的 320 条记录。
- evidence_summary 从 slots 构造，是影像观察要点的弱监督摘要，不是医生标注的病理因果解释。
- 评估报告生成时也排除 72 条人工复核样本。

## 5. 五折患者级划分

build_manifest.py 生成五折 StratifiedGroupKFold 划分：

- 外层 5 折测试。
- 每个外层训练部分再进行患者级 4 折划分，取其中一折作为验证集。
- group key 为 匿名患者编号。
- 脚本会显式验证 train/validation/test 的患者集合无交集，并验证五个测试折合并后覆盖全部 392 个病例且无重复。

## 6. Mask 使用边界

当前 baseline 只把 CDFI 图像和初诊信息送入 Qwen3.5。Manifest 会记录 .seg.nrrd 与 .nrrd 路径和存在状态，但训练代码尚未实现 Mask 与视觉 token 的空间对齐、Mask 辅助损失或推理时 Mask 输入。

因此，本版实验不能声称已经利用 Mask 进行辅助监督。该部分应在完成图像/NRRD/Mask 空间映射验证后单独实现。

## 7. 训练前自动检查

运行 build_manifest.py 时会检查：

- 病理、初诊和超声 JSON 的病例编号是否完全一致。
- 病例编号、匿名患者编号、病理亚型、腺体部位是否缺失。
- 病理标签是否属于固定五分类，良恶性编码是否与病理亚型冲突。
- 同一匿名患者的重复记录是否具有一致的病理亚型和腺体部位。
- 每个病例文件夹是否存在且恰好包含一个可读取的 CDFI_*.png。
- .seg.nrrd 和 .nrrd 是否存在，并写入审计摘要。
- 患者级五折 train/validation/test 是否存在 group leakage。

## 8. 数据安全

manifest.csv/jsonl 包含患者级临床文本和匿名患者键，只保存在受控 Google Drive。不要将 Manifest、患者图像、Mask、病理资料、Adapter、Checkpoint 或预测结果提交 GitHub。
