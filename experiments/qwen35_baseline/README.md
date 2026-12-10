# Qwen3.5-9B Baseline（Colab A100 40GB）

本目录是 MCIAI 项目的第一阶段基线工程入口。当前只完成环境、模型快照、LoRA 注入和单图反向传播检查；尚未开始正式训练。

## 固定实验设定

- 模型：`Qwen/Qwen3.5-9B`（Post-trained / Instruct）
- GPU：Google Colab A100 40GB
- 精度：BF16，非量化
- 微调：LoRA
- LoRA：r=16、alpha=32、dropout=0.1
- 视觉编码器：冻结
- Mask：不作为模型输入；后续仅在训练阶段作为辅助监督使用
- 分类：五分类
- 本阶段不引入 ROSE、OT、图模块等新增结构

## 目录内容

- `preflight.py`：检查本地权重文件、加载模型、检查 LoRA 注入，并可使用一张 CDFI 图像执行前向/反向传播冒烟测试。
- `requirements-colab.txt`：Colab 环境依赖。
- `config.json`：当前阶段的模型和 LoRA 配置记录。

## Google Drive 权重目录

已在项目 Drive 根目录创建：

`pretrained_weights/Qwen3.5-9B/`

文件夹链接：

https://drive.google.com/drive/folders/1F8MOnTLrDvcPczOpxXjvLY67ozI5HEE-

请将 Hugging Face 仓库 `Qwen/Qwen3.5-9B` 的**完整文件快照**放入该目录，不要只下载权重分片。

## 模型加载代码使用方式

先在 Colab 中挂载 Google Drive，并安装本目录的依赖：

```bash
pip install -r requirements-colab.txt
```

然后运行（请将路径替换为 Colab 中实际挂载路径）：

```bash
python preflight.py \
  --model-dir "/content/drive/MyDrive/MCIAI/pretrained_weights/Qwen3.5-9B" \
  --sample-image "/content/drive/MyDrive/MCIAI/重新标注_按编号整理/病例编号/CDFI_224.png"
```

如果模型目录实际位于其他路径，请相应修改参数。若暂时不传 `--sample-image`，脚本仍会检查权重、加载模型并注入 LoRA，但不会执行图像前向/反向测试。

## 重要说明

1. 本脚本的占位 assistant 文本只用于验证反向传播，**不是**真实训练标签。
2. 正式训练时，Loss 必须只计算 assistant 目标输出部分；不能把用户输入提示词作为预测目标。
3. 脚本动态枚举 `language_model` 内的 Linear 模块作为 LoRA 目标，避免 `all-linear` 意外覆盖视觉编码器。
4. 当前使用 `Qwen3_5ForConditionalGeneration` 和官方 Processor 接口。Qwen3.5 的模型类和多模态输入接口以 Transformers 官方文档为准。
5. FLA / causal-conv1d 是 Gated DeltaNet 的可选加速内核。本阶段先验证基础环境，不将其设为加载模型的硬性依赖；若 PyTorch fallback 过慢，再单独安装并验证兼容版本。
6. 请勿将数据、患者标识、模型权重或训练产物提交到 GitHub。
