# Qwen3.5-9B Baseline（Colab A100 40GB）

本目录用于 MCIAI 第一阶段 Qwen3.5-9B 多模态 LoRA Baseline。当前包含模型预检和 Drive 持久化模块；正式训练与评估脚本仍需根据最终数据清单和五分类标签映射实现。

## 当前实验设定

- 模型：Qwen/Qwen3.5-9B（Post-trained / Instruct）
- GPU：Google Colab A100 40GB
- 精度：BF16，非量化
- 微调：LoRA，r=16、alpha=32、dropout=0.1
- 视觉编码器：冻结
- 分类：五分类；具体五个类别名称和标签编码必须由最终病例清单确认
- Mask：不作为推理输入；仅在训练阶段作为辅助监督
- 第一版不加入 ROSE、OT 或图模块

## GitHub 文件

- preflight.py：检查 GPU、模型快照、模型加载、LoRA 注入和单图反向传播。
- drive_sync.py：训练 Checkpoint、最终 Adapter、Processor、日志和测试结果同步到 Google Drive；支持从 Drive 恢复最近的完整 Checkpoint。
- test_drive_sync.py：本地文件同步单元测试，不需要 GPU 或 Google Drive。

运行单元测试（在仓库根目录）：

~~~bash
python -m unittest discover -s experiments/qwen35_baseline -p "test_*.py" -v
~~~
- requirements-colab.txt：Colab 环境依赖。
- config.json：当前模型、路径和持久化设置。

## Google Drive 目录约定

~~~text
/content/drive/MyDrive/data/
├── Qwen3.5-9B/                       # 基座模型
├── 重新标注_按编号整理/               # 图像及标注
├── 门诊信息-gemini/
├── 超声报告文字版本-Gemini/
├── 病理资料.xlsx
└── experiments/
    └── qwen35_baseline/
        └── <run_id>/
            ├── checkpoints/
            │   ├── checkpoint-50/
            │   └── checkpoint-100/
            ├── latest_checkpoint.json
            ├── final_adapter/
            ├── logs/
            │   └── trainer_metrics.jsonl
            ├── metadata/
            │   ├── trainer_state.json
            │   └── train_metrics.json
            ├── evaluation/
            │   ├── metrics.json
            │   ├── predictions.csv
            │   ├── classification_report.json
            │   └── confusion_matrix.csv
            └── _RUN_STATUS.json
~~~

Drive 中已建立 data/experiments/qwen35_baseline 文件夹。每个同步完成的 Checkpoint 都有 _SYNC_COMPLETE.json；恢复程序会检查标记和文件大小清单，不会将未完整复制的目录用于断点续训。

## Colab 初始化

在 Colab 选择 A100 Runtime 后执行：

~~~python
from google.colab import drive
drive.mount("/content/drive")
~~~

克隆仓库并安装依赖：

~~~bash
git clone https://github.com/shangguanhaoxi/mciai.git
cd mciai
pip install -r experiments/qwen35_baseline/requirements-colab.txt
~~~

将模型从 Drive 复制到 Colab 本地磁盘，提高加载速度：

~~~bash
mkdir -p /content/models
rsync -ah --info=progress2 \
  "/content/drive/MyDrive/data/Qwen3.5-9B/" \
  "/content/models/Qwen3.5-9B/"
~~~

推荐模型加载路径为 /content/models/Qwen3.5-9B；Drive 中的基座模型副本保持不变。

## 预检

选择一张真实 CDFI 图像执行冒烟测试。预检报告直接写入 Drive：

~~~bash
python experiments/qwen35_baseline/preflight.py \
  --model-dir "/content/models/Qwen3.5-9B" \
  --sample-image "/content/drive/MyDrive/data/重新标注_按编号整理/实际病例目录/CDFI_224.png" \
  --report "/content/drive/MyDrive/data/experiments/qwen35_baseline/preflight_report.json"
~~~

请将图像路径替换为真实存在的病例图像路径。

## 训练时接入自动 Checkpoint 同步

训练输出写到 Colab 本地磁盘，Drive 只保存持久化副本。以下是 Hugging Face Trainer 的接入方式，需在正式训练脚本中使用：

~~~python
from pathlib import Path
from transformers import TrainingArguments, Trainer
from experiments.qwen35_baseline.drive_sync import (
    DriveSyncCallback,
    restore_latest_checkpoint,
    save_final_artifacts,
    sync_evaluation_results,
    finalize_run,
    require_drive_mount,
    flush_and_unmount_drive,
)

run_id = "qwen35_lora_seed42_fold0"  # 每次实验使用唯一名称
local_run = Path("/content/mciai_runs/qwen35_baseline") / run_id
drive_run = Path("/content/drive/MyDrive/data/experiments/qwen35_baseline") / run_id

local_run.mkdir(parents=True, exist_ok=True)
require_drive_mount(drive_run)

# 若存在上次中断的完整 Checkpoint，先复制回本地磁盘。
resume_checkpoint = restore_latest_checkpoint(drive_run, local_run)

training_args = TrainingArguments(
    output_dir=str(local_run),
    bf16=True,
    gradient_checkpointing=True,
    save_strategy="steps",
    save_steps=50,              # 应根据每折总 step 数调整
    save_total_limit=2,          # 仅限制 Colab 本地临时 Checkpoint 数量
    save_only_model=False,       # 保留 Optimizer / Scheduler / RNG，支持断点续训
    logging_strategy="steps",
    logging_steps=10,
    report_to="none",
    # 其余 batch、epoch、学习率和评估参数在正式训练脚本中配置
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    callbacks=[
        DriveSyncCallback(
            drive_run_dir=drive_run,
            local_run_dir=local_run,
            keep_last_n=None,  # 默认保留全部远端 Checkpoint，优先保证可恢复性
            strict=True,        # 同步失败则报错停止，不静默丢失最新进度
        )
    ],
)

train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)

# 保存最终 LoRA Adapter、Processor、Trainer 状态和训练指标。
save_final_artifacts(
    trainer=trainer,
    processor=processor,
    local_run_dir=local_run,
    drive_run_dir=drive_run,
    train_metrics=train_result.metrics,
)

# 测试脚本把预测、指标和分类报告写入 local_run/evaluation 后执行：
sync_evaluation_results(local_run / "evaluation", drive_run)

# 全部训练和测试结束后同步剩余产物、写入完成标记并刷新 Drive：
finalize_run(local_run, drive_run, status="completed")
flush_and_unmount_drive()
~~~

注意：以上是持久化模块的接入示例，不是已经完成的数据训练脚本。正式训练脚本必须实现正确的多模态数据集、仅对 Assistant 目标计算 Loss、病例级划分和任务输出解析后，才能运行完整实验。

## 中断恢复

重新连接 Colab、重新挂载 Drive、克隆仓库后：

~~~python
from pathlib import Path
from experiments.qwen35_baseline.drive_sync import (
    require_drive_mount,
    restore_latest_checkpoint,
)

drive_run = Path("/content/drive/MyDrive/data/experiments/qwen35_baseline/qwen35_lora_seed42_fold0")
local_run = Path("/content/mciai_runs/qwen35_baseline/qwen35_lora_seed42_fold0")

require_drive_mount(drive_run)
resume_checkpoint = restore_latest_checkpoint(drive_run, local_run)
print("恢复点：", resume_checkpoint)
~~~

将返回值传给 trainer.train(resume_from_checkpoint=resume_checkpoint)。如果 Drive 中没有完整 Checkpoint，则返回 None。

## 训练/测试结束后的安全退出

不要在同步尚未完成时断开 Runtime。所有最终 Adapter、测试输出和状态文件写入 Drive 后，执行：

~~~python
from google.colab import drive
drive.flush_and_unmount()
~~~

等待该单元格成功结束，再通过 Colab 菜单断开 Runtime。Colab 不提供稳定的 Python API 来替用户点击断开按钮；flush_and_unmount() 可在退出前刷新并卸载 Drive。

## 重要限制和待完成事项

1. preflight.py 只用于模型环境检查，不是正式训练。
2. drive_sync.py 已实现通用持久化机制，但还需要由正式 train.py 和 evaluate.py 调用。
3. 训练中每次保存 Checkpoint 后立即同步；同步失败时 strict=True 会让训练报错停止，避免继续训练却误以为 Drive 已经保存。
4. 断点恢复只使用带 _SYNC_COMPLETE.json 且文件清单、大小核验通过的 Checkpoint。
5. 最终测试结果应包含真实标签、预测标签、概率（如可用）、去标识化病例键、分类指标、混淆矩阵和错误案例索引。患者身份信息不应写入日志或 GitHub。
6. save_steps 必须根据每折训练步数和可接受的最大进度损失设置；50 步只是示例。
7. Colab Drive 挂载是文件同步路径，不等同于本地磁盘。训练和测试结束后必须等待同步成功，并执行 drive.flush_and_unmount()。
8. GitHub 只保存代码和配置；模型权重、患者数据、Adapter、Checkpoint 和预测结果全部保存在 Google Drive。
