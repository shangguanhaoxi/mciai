#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Model-agnostic Drive synchronization for the Hulu-Med experiment.

Keep temporary training files on Colab local storage and sync complete Trainer
checkpoints, adapters, logs and evaluation artifacts to the mounted Google Drive.
Only checkpoints containing _SYNC_COMPLETE.json are considered resumable.
This helper is vendored into this model directory to avoid importing Baseline code.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from transformers import TrainerCallback
except ImportError:
    class TrainerCallback:  # type: ignore[no-redef]
        pass

SYNC_MARKER = "_SYNC_COMPLETE.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """在本地或 Drive 挂载目录中原子写入 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def require_drive_mount(drive_root: Path) -> Path:
    """确认 Drive 已挂载，并确保目标位于 MyDrive 内；不存在的目标目录会被创建。"""
    drive_root = Path(drive_root).expanduser()
    my_drive = Path("/content/drive/MyDrive")
    if not my_drive.is_dir():
        raise RuntimeError(
            "没有检测到已挂载的 Google Drive。请先在 Colab 执行 "
            "from google.colab import drive; drive.mount('/content/drive')。"
        )
    resolved = drive_root.resolve()
    if not resolved.is_relative_to(my_drive.resolve()):
        raise RuntimeError(f"目标目录必须位于 Google Drive MyDrive 内：{resolved}")
    drive_root.mkdir(parents=True, exist_ok=True)
    return drive_root.resolve()


def _file_manifest(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != SYNC_MARKER:
            records.append({
                "path": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
            })
    return records


def _verify_tree(source: Path, destination: Path) -> None:
    source_files = _file_manifest(source)
    destination_files = _file_manifest(destination)
    if source_files != destination_files:
        source_map = {item["path"]: item["size"] for item in source_files}
        destination_map = {item["path"]: item["size"] for item in destination_files}
        missing = sorted(set(source_map) - set(destination_map))
        extra = sorted(set(destination_map) - set(source_map))
        mismatched = sorted(
            name for name in set(source_map) & set(destination_map)
            if source_map[name] != destination_map[name]
        )
        raise IOError(
            "Drive 文件副本校验失败："
            f"missing={missing[:10]}, extra={extra[:10]}, size_mismatch={mismatched[:10]}"
        )


def sync_file_to_drive(source_file: Path, drive_file: Path) -> Path:
    """通过临时文件复制单个文件，校验大小后再替换目标文件。"""
    source_file = Path(source_file)
    drive_file = Path(drive_file)
    if not source_file.is_file():
        raise FileNotFoundError(f"待同步文件不存在：{source_file}")
    drive_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = drive_file.with_name(drive_file.name + f".uploading-{os.getpid()}")
    shutil.copy2(source_file, temporary)
    if temporary.stat().st_size != source_file.stat().st_size:
        temporary.unlink(missing_ok=True)
        raise IOError(f"文件大小校验失败：{source_file}")
    os.replace(temporary, drive_file)
    return drive_file


def sync_directory_to_drive(source_dir: Path, drive_dir: Path) -> Path:
    """复制到 staging 目录，验证文件清单，再发布完整目录。"""
    source_dir = Path(source_dir)
    drive_dir = Path(drive_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"待同步目录不存在：{source_dir}")

    drive_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = drive_dir.with_name(drive_dir.name + f".uploading-{os.getpid()}")
    backup = drive_dir.with_name(drive_dir.name + ".previous")

    # 如果上一次进程在替换目录时中断，优先恢复旧的完整目录，不能直接删除备份。
    if backup.exists():
        if not drive_dir.exists():
            backup.rename(drive_dir)
        else:
            shutil.rmtree(backup, ignore_errors=True)
    for stale in drive_dir.parent.glob(drive_dir.name + ".uploading-*"):
        shutil.rmtree(stale, ignore_errors=True)
    shutil.copytree(source_dir, staging, ignore=shutil.ignore_patterns(SYNC_MARKER, "*.tmp-*"))

    _verify_tree(source_dir, staging)
    files = _file_manifest(staging)
    manifest = {
        "completed_at_utc": _now(),
        "source": str(source_dir),
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(item["size"] for item in files),
    }
    (staging / SYNC_MARKER).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    moved_old = False
    try:
        if drive_dir.exists():
            drive_dir.rename(backup)
            moved_old = True
        staging.rename(drive_dir)
    except Exception:
        if moved_old and backup.exists() and not drive_dir.exists():
            backup.rename(drive_dir)
        raise
    else:
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)

    _verify_tree(source_dir, drive_dir)
    return drive_dir


def is_complete_sync(path: Path) -> bool:
    """检查同步标记，并重新核对标记记录的每个文件路径和大小。"""
    path = Path(path)
    marker = path / SYNC_MARKER
    if not marker.is_file():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        expected = payload.get("files")
        return isinstance(expected, list) and expected == _file_manifest(path)
    except (OSError, json.JSONDecodeError):
        return False


def restore_latest_checkpoint(drive_run_dir: Path, local_output_dir: Path) -> Path | None:
    """将 Drive 中最近一个完整 Checkpoint 复制回本地磁盘用于断点续训。"""
    drive_run_dir = Path(drive_run_dir)
    local_output_dir = Path(local_output_dir)
    checkpoints_dir = drive_run_dir / "checkpoints"
    pointer = drive_run_dir / "latest_checkpoint.json"
    preferred_name: str | None = None
    if pointer.is_file():
        try:
            preferred_name = json.loads(pointer.read_text(encoding="utf-8")).get("checkpoint")
        except (OSError, json.JSONDecodeError):
            preferred_name = None

    candidates: list[Path] = []
    if preferred_name:
        candidates.append(checkpoints_dir / preferred_name)
    if checkpoints_dir.is_dir():
        candidates.extend(sorted(
            (p for p in checkpoints_dir.glob("checkpoint-*") if p.is_dir()),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
            reverse=True,
        ))

    checkpoint = next((p for p in candidates if p.is_dir() and is_complete_sync(p)), None)
    if checkpoint is None:
        return None

    # 从 Drive 恢复训练日志，避免重连后新的日志文件覆盖之前的历史记录。
    remote_metrics = drive_run_dir / "logs" / "trainer_metrics.jsonl"
    if remote_metrics.is_file():
        local_metrics = local_output_dir / "logs" / "trainer_metrics.jsonl"
        local_metrics.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(remote_metrics, local_metrics)

    local_output_dir.mkdir(parents=True, exist_ok=True)
    local_checkpoint = local_output_dir / checkpoint.name
    if local_checkpoint.exists():
        shutil.rmtree(local_checkpoint)
    staging = local_output_dir / (checkpoint.name + ".restoring")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(checkpoint, staging)
    if not is_complete_sync(staging):
        shutil.rmtree(staging, ignore_errors=True)
        raise IOError(f"恢复的 Checkpoint 缺少完整性标记：{checkpoint}")
    staging.rename(local_checkpoint)
    return local_checkpoint


def _prune_remote_checkpoints(
    checkpoints_dir: Path,
    keep_last_n: int,
    best_checkpoint_name: str | None,
) -> None:
    if not checkpoints_dir.is_dir():
        return
    checkpoints = [
        p for p in checkpoints_dir.glob("checkpoint-*")
        if p.is_dir() and is_complete_sync(p)
    ]
    checkpoints.sort(
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1
    )
    keep = {p.name for p in checkpoints[-max(1, keep_last_n):]}
    if best_checkpoint_name:
        keep.add(Path(best_checkpoint_name).name)
    for checkpoint in checkpoints:
        if checkpoint.name not in keep:
            shutil.rmtree(checkpoint, ignore_errors=True)


class DriveSyncCallback(TrainerCallback):
    """Trainer 回调：每次保存后同步完整 Checkpoint 和训练日志到 Drive。"""

    def __init__(
        self,
        drive_run_dir: Path,
        local_run_dir: Path,
        keep_last_n: int | None = None,
        strict: bool = True,
    ) -> None:
        self.drive_run_dir = require_drive_mount(Path(drive_run_dir))
        self.local_run_dir = Path(local_run_dir)
        # 默认保留所有已同步 Checkpoint，避免新上传尚未完成云端刷新时删除旧恢复点。
        self.keep_last_n = None if keep_last_n is None else max(1, int(keep_last_n))
        self.strict = strict
        self.metrics_file = self.local_run_dir / "logs" / "trainer_metrics.jsonl"

    def _run_sync(self, operation: Any) -> None:
        try:
            operation()
        except Exception as exc:
            message = f"Google Drive 同步失败：{exc}"
            if self.strict:
                raise RuntimeError(message) from exc
            print(f"[警告] {message}")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not getattr(state, "is_world_process_zero", True) or not logs:
            return control
        record = {
            "time_utc": _now(),
            "step": int(state.global_step),
            "epoch": state.epoch,
            "logs": logs,
        }
        self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._run_sync(lambda: sync_file_to_drive(
            self.metrics_file,
            self.drive_run_dir / "logs" / "trainer_metrics.jsonl",
        ))
        return control

    def on_save(self, args, state, control, **kwargs):
        if not getattr(state, "is_world_process_zero", True):
            return control
        checkpoint_name = f"checkpoint-{int(state.global_step)}"
        local_checkpoint = Path(args.output_dir) / checkpoint_name
        remote_checkpoint = self.drive_run_dir / "checkpoints" / checkpoint_name

        def _sync_checkpoint() -> None:
            if not local_checkpoint.is_dir():
                raise FileNotFoundError(
                    f"Trainer 已触发 on_save，但本地 Checkpoint 不存在：{local_checkpoint}"
                )
            sync_directory_to_drive(local_checkpoint, remote_checkpoint)
            write_json(
                self.drive_run_dir / "latest_checkpoint.json",
                {
                    "checkpoint": checkpoint_name,
                    "global_step": int(state.global_step),
                    "saved_at_utc": _now(),
                    "best_model_checkpoint": state.best_model_checkpoint,
                },
            )
            best_name = (
                Path(state.best_model_checkpoint).name
                if state.best_model_checkpoint else None
            )
            if self.keep_last_n is not None:
                _prune_remote_checkpoints(
                    self.drive_run_dir / "checkpoints",
                    self.keep_last_n,
                    best_name,
                )
            print(f"[Drive] 已同步并校验 {checkpoint_name}")

        self._run_sync(_sync_checkpoint)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if not getattr(state, "is_world_process_zero", True):
            return control
        state_file = Path(args.output_dir) / "trainer_state.json"
        if state_file.is_file():
            self._run_sync(lambda: sync_file_to_drive(
                state_file,
                self.drive_run_dir / "metadata" / "trainer_state.json",
            ))
        return control


def save_final_artifacts(
    trainer: Any,
    processor: Any,
    local_run_dir: Path,
    drive_run_dir: Path,
    train_metrics: dict[str, Any] | None = None,
) -> Path:
    """保存最终 LoRA Adapter、Processor、Trainer 状态和训练指标。"""
    local_run_dir = Path(local_run_dir)
    drive_run_dir = require_drive_mount(Path(drive_run_dir))
    final_dir = local_run_dir / "final_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    if processor is not None:
        processor.save_pretrained(str(final_dir))
    if train_metrics is not None:
        write_json(local_run_dir / "metadata" / "train_metrics.json", train_metrics)

    state_file = local_run_dir / "trainer_state.json"
    if hasattr(trainer, "state") and hasattr(trainer.state, "save_to_json"):
        trainer.state.save_to_json(str(state_file))

    sync_directory_to_drive(final_dir, drive_run_dir / "final_adapter")
    for relative in ("logs", "metadata"):
        source = local_run_dir / relative
        if source.is_dir():
            sync_directory_to_drive(source, drive_run_dir / relative)
    if state_file.is_file():
        sync_file_to_drive(state_file, drive_run_dir / "metadata" / "trainer_state.json")
    return drive_run_dir / "final_adapter"


def sync_evaluation_results(local_evaluation_dir: Path, drive_run_dir: Path) -> Path:
    """将测试输出目录整体同步到 Drive。"""
    drive_run_dir = require_drive_mount(Path(drive_run_dir))
    return sync_directory_to_drive(
        Path(local_evaluation_dir),
        drive_run_dir / "evaluation",
    )


def finalize_run(
    local_run_dir: Path,
    drive_run_dir: Path,
    status: str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """同步最终非 Checkpoint 产物，并写入运行状态标记。"""
    local_run_dir = Path(local_run_dir)
    drive_run_dir = require_drive_mount(Path(drive_run_dir))
    for item in sorted(local_run_dir.iterdir()):
        if item.name == "checkpoints":
            continue  # Checkpoint 已由 DriveSyncCallback 在每次 on_save 时同步
        destination = drive_run_dir / item.name
        if item.is_dir():
            sync_directory_to_drive(item, destination)
        elif item.is_file():
            sync_file_to_drive(item, destination)

    write_json(
        drive_run_dir / "_RUN_STATUS.json",
        {
            "status": status,
            "updated_at_utc": _now(),
            "local_run_dir": str(local_run_dir),
            "metadata": metadata or {},
        },
    )
    return drive_run_dir


def complete_and_flush_run(
    local_run_dir: Path,
    drive_run_dir: Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """标记训练和测试全部完成，刷新并卸载 Drive。"""
    result = finalize_run(
        local_run_dir=local_run_dir,
        drive_run_dir=drive_run_dir,
        status="completed",
        metadata=metadata,
    )
    flush_and_unmount_drive()
    return result


def flush_and_unmount_drive() -> None:
    """所有训练、测试和同步操作完成后刷新并卸载 Colab Drive。"""
    try:
        from google.colab import drive
    except ImportError as exc:
        raise RuntimeError("此函数只能在 Google Colab 环境中调用。") from exc
    drive.flush_and_unmount()


def main() -> None:
    parser = argparse.ArgumentParser(description="查看同步状态或恢复最近的完整 Checkpoint。")
    parser.add_argument("--drive-run-dir", type=Path, required=True)
    parser.add_argument("--local-output-dir", type=Path, default=None)
    parser.add_argument("--restore-latest", action="store_true")
    args = parser.parse_args()
    if args.restore_latest:
        if args.local_output_dir is None:
            parser.error("--restore-latest 需要同时指定 --local-output-dir")
        restored = restore_latest_checkpoint(args.drive_run_dir, args.local_output_dir)
        print(f"[恢复] {restored}" if restored else "[恢复] Drive 中没有可用的完整 Checkpoint。")
    else:
        pointer = args.drive_run_dir / "latest_checkpoint.json"
        print(pointer.read_text(encoding="utf-8") if pointer.is_file() else "尚无已同步的 Checkpoint。")


if __name__ == "__main__":
    main()
