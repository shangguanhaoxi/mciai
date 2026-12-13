# VLM 对比实验统一训练配置

> 本文档定义 MCIAI 项目后续 VLM 对比实验的默认训练协议。配置以已经完成的
> `experiments/echovlm_v2_7b/` 实际代码为基准，而不是以旧版 Qwen3.5 Baseline
> 或其他文档中的建议值为准。
>
> 适用范围：EchoVLM V2 7B 之后的 VLM 对比实验，包括 Hulu-Med-7B。
> 如需偏离本协议，必须在对应模型目录的 `README.md` 和 `config.json` 中记录原因、
> 实际值及其对可比性的影响。

## 1. 配置依据

本协议从以下已提交文件提取：

- `experiments/echovlm_v2_7b/config.json`
- `experiments/echovlm_v2_7b/train.py`
- `experiments/echovlm_v2_7b/model_utils.py`
- `experiments/echovlm_v2_7b/README.md`

EchoVLM 已完成实验的实际参数优先于历史说明中的旧参数。后续模型默认复用本文件的
训练超参数、数据协议和 checkpoint 选择规则；模型加载器、Processor、视觉 token
处理以及 LoRA 模块路径等架构相关部分则由各模型单独实现。

## 2. 统一训练超参数

| 项目 | 统一值 |
|---|---:|
| Fine-tuning | LoRA |
| Precision | BF16 |
| FP16 | `false` |
| Quantization | 不使用；非量化全精度权重加载（BF16） |
| Epochs | 3 |
| Per-device train batch size | 1 |
| Per-device eval batch size | 1 |
| Gradient accumulation steps | 8 |
| 单 GPU 有效训练 batch size | 8 |
| Learning rate | `1e-4` |
| Weight decay | `0.01` |
| Optimizer | `adamw_torch` |
| LR scheduler | `cosine` |
| Warmup argument | `warmup_steps=0.05`，见下方重要说明 |
| Max sequence length | 2048 |
| Gradient checkpointing | 开启 |
| Gradient checkpointing use_reentrant | `false` |
| Max gradient norm | `1.0` |
| Logging interval | 10 steps |
| Save strategy | `steps` |
| Save interval | 25 steps |
| Evaluation strategy | `steps` |
| Evaluation interval | 25 steps |
| Save total limit | 2 |
| Load best model at end | 开启 |
| Best checkpoint metric | `eval_loss` |
| Greater is better | `false` |
| Random seed | 42 |
| Data seed | 42 |
| Dataloader workers | 0 |
| Dataloader pin memory | 开启 |
| Remove unused columns | 关闭 |
| Report to | `none` |

说明：

- 上表的有效 batch size = `per_device_train_batch_size × gradient_accumulation_steps`；
  当前单 GPU 设置下为 8。若使用多 GPU，需同时记录 GPU 数量及实际全局 batch size。
- 训练与验证均采用相同的 25-step 间隔。最佳模型通过验证集 `eval_loss` 选择，
  不得使用 Test 指标挑选 checkpoint。
- BF16 训练要求当前 GPU 支持 BF16。不得为了让某个模型在不兼容硬件上运行而静默切换
  为 FP16 或 4-bit QLoRA；如硬件不支持，应更换硬件或将该次实验明确标记为协议偏离。

### 2.1 Warmup 参数注意事项

EchoVLM 的实际训练代码传入的是：

```python
warmup_steps=0.05
```

它是 `warmup_steps` 参数，不是 `warmup_ratio`。因此，**不得将其描述为 5% warmup**，
也不得在复现时未经记录就将其替换成 `warmup_ratio=0.05`。

后续实验为了严格复现 EchoVLM，默认保留这一实际参数，并在每次运行的
`metadata/run_config.json` 中记录 Transformers 版本和实际 TrainingArguments。
如果项目决定改为真正的 5% warmup，应将其作为新的统一协议版本，并重新运行所有需要
直接比较的模型；不能只修改某一个模型。

## 3. LoRA 配置与注入范围

| 项目 | 统一值 |
|---|---:|
| Rank (`r`) | 64 |
| Alpha | 128 |
| Dropout | 0.1 |
| Bias | `none` |
| Vision encoder | 冻结 |
| 视觉模块 LoRA | 不注入 |
| `lm_head` | 排除 |
| 其他基础模型参数 | 冻结 |

EchoVLM 的实际策略是：对 `language_model` 范围内的全部 `torch.nn.Linear` 模块注入
LoRA，排除视觉模块及 `lm_head`。后续模型应遵循相同原则，即只对语言解码器中的
Linear 层注入 LoRA。

不同模型的内部模块命名不一定相同。实现时必须先检查模型模块树，再显式确认 LoRA
目标层确实属于语言解码器；不能仅依赖 `q_proj`、`k_proj` 等名称后缀进行全模型匹配，
以免意外训练视觉编码器或 projector。每个模型的训练日志/元数据应记录目标模块数量、
模块名称样例，并断言视觉模块没有可训练参数。

## 4. 数据与任务协议

除非实验设计明确属于消融实验，所有模型使用相同的病例清单和患者级数据划分。

| 项目 | 统一要求 |
|---|---|
| 病例数据 | 使用项目冻结版本的 Manifest |
| Cross-validation | 5-fold |
| Split unit | 患者级分组，禁止同一患者跨 Train/Validation/Test |
| Seed | 42 |
| 分类标签 | ACC、BCA、MEC、PA、Warthin |
| 临床文本 | 相同的门诊初诊信息 |
| 腺体部位 | 相同的显式部位信息 |
| B-mode | 同一病例配对的二维灰阶超声 NRRD |
| CDFI | 同一病例配对的彩色多普勒 PNG |
| 图像输入顺序 | B-mode 在前，CDFI 在后 |
| 训练任务 | 分类任务 + 联合生成任务 |

每个病例默认构建两个 SFT 样本：

1. **Classification**：输入临床信息、腺体部位、B-mode 和 CDFI，输出一个五分类标签。
2. **Joint generation**：相同输入，输出超声描述、病理亚型预测和结构化影像证据摘要。

沿用 EchoVLM 数据管线的类别平衡采样策略时，采样权重按类别频数平方根的倒数计算，
即每个样本权重与 `1 / sqrt(class_count)` 成正比。不得只对某个模型额外改变采样策略；
如确需改变，必须作为协议偏离记录。

Assistant-only loss：用户提示和输入内容不参与监督损失，只对 Assistant 目标输出计算 loss。
多模态 Processor 必须保证 prompt-only 与完整对话的 token 前缀一致，并检查图像相关
token/grid 信息没有错位。

## 5. 模型专属配置与允许的差异

统一训练协议不意味着不同架构必须使用相同的模型加载代码或完全相同的视觉预处理参数。
以下内容属于模型专属配置，必须在各自的 `config.json` 和 `README.md` 中记录：

- Hugging Face 模型 ID、模型架构及自定义模型代码版本；
- Processor 类型、图像 resize/crop 策略、min/max pixels 或视觉 token 限制；
- B-mode/CDFI 图像输入接口及多图顺序；
- 语言解码器的实际模块路径和 LoRA target modules；
- 最大序列长度是否足以容纳双图视觉 token、临床提示和完整 Assistant 目标；
- 模型加载、Attention 实现、显存优化及依赖版本。

EchoVLM 的 Processor 配置为：

| 参数 | EchoVLM 实际值 |
|---|---:|
| `min_pixels` | 50,176（64 × 28 × 28） |
| `max_pixels` | 200,704（256 × 28 × 28） |
| 输入图像 | B-mode + CDFI 两张图像 |

该像素范围是 EchoVLM 的模型专属设置，不应不加验证地复制给其他架构。
其他模型应使用其官方 Processor 所支持的输入方式，同时维持相同病例、图像来源和输入语义。
如果模型因架构限制无法实现同等输入，必须明确记录，不能把它描述成完全相同的输入条件。

## 6. Checkpoint、运行目录与恢复规则

每个模型必须使用独立的代码目录和 Google Drive 实验输出根目录。每次不同配置、不同 fold
或不同训练协议均使用唯一 Run ID，不得覆盖已完成实验。

推荐目录：

```text
experiments/
├── echovlm_v2_7b/
├── hulumed_7b/
└── <other_model>/

Google Drive:
MyDrive/data/experiments/
├── echovlm_v2_7b/<run-id>/
├── hulumed_7b/<run-id>/
└── <other_model>/<run-id>/
```

每个 Run 至少保存：

- `metadata/run_config.json`：模型 ID、训练参数、数据与 split 标识、随机种子、
  依赖版本、GPU 型号、LoRA target modules；
- `metadata/validation_metrics.json`；
- `checkpoints/`：可恢复的 Trainer checkpoints；
- `final_adapter/`：最佳 LoRA Adapter 及对应 Processor 文件；
- 评估目录：预测结果、指标、混淆矩阵和原始生成缓存；
- `_RUN_STATUS.json`：运行状态。

恢复 checkpoint 前，必须确认模型 ID、训练配置、数据 Manifest、split 文件和协议版本一致。
配置不一致时创建新的 Run ID，不得直接从旧 checkpoint 恢复。

## 7. 评价与模型选择

- Validation 用于 checkpoint 选择，遵循 EchoVLM 实际规则，以 `eval_loss` 最小为准。
- Test 仅用于最终性能评价，不能参与模型选择、阈值调整或超参数选择。
- 分类任务至少报告 Accuracy、Macro-F1、Weighted-F1、Balanced Accuracy、混淆矩阵；
  如适用，另报告恶性类别敏感度和特异度。
- 联合生成任务报告报告文本指标、JSON 解析成功率、联合分类指标及结构化证据指标。
- 所有模型必须使用同一版本的评价代码、标签映射、字段缺失处理和文本归一化规则。
- Evidence Summary 的 `未提及` 字段处理必须统一。EchoVLM 当前评估器将参考值为
  `未提及` 的字段排除在字段级分母之外；其他模型不得采用不同规则后直接比较字段准确率。
- 五折结果应按同一规则汇总，并保留每折预测。病例级 OOF 汇总中，每个病例只能使用其
  所属测试折的预测。

## 8. 每个新模型实验开始前的检查清单

- [ ] 已创建独立的 `experiments/<model_name>/` 目录。
- [ ] 已确认基础模型权重、配置和自定义代码完整。
- [ ] 已实现模型专属 Processor 和模型加载器。
- [ ] 已确认双图输入顺序与病例配对正确。
- [ ] 已检查语言侧 LoRA target modules，视觉编码器和 projector 保持冻结。
- [ ] BF16 可用，未启用 FP16 或量化。
- [ ] 训练超参数与本协议一致，所有偏离均已记录。
- [ ] 使用相同 Manifest、患者级 splits 和 seed。
- [ ] prompt/target token 对齐正确，目标文本没有被静默截断。
- [ ] Run ID 唯一，输出目录不会覆盖其他模型或历史运行。
- [ ] Validation 与 Test 严格分离。
- [ ] 评价代码及缺失字段处理规则与其他模型一致。

## 9. EchoVLM 实际配置来源

- [EchoVLM config.json](../experiments/echovlm_v2_7b/config.json)
- [EchoVLM train.py](../experiments/echovlm_v2_7b/train.py)
- [EchoVLM model_utils.py](../experiments/echovlm_v2_7b/model_utils.py)
- [EchoVLM README.md](../experiments/echovlm_v2_7b/README.md)

本协议是后续 VLM 对比实验的默认基线。若更新统一参数，应创建新的协议版本并记录变更，
不要悄悄修改已经完成实验所对应的历史配置。
