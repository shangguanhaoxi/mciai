# -*- coding: utf-8 -*-
"""drive_sync.py 的本地文件系统单元测试，不需要 Google Drive 或 GPU。"""
import json
import tempfile
import unittest
from pathlib import Path

try:
    from .drive_sync import (
        SYNC_MARKER,
        is_complete_sync,
        restore_latest_checkpoint,
        sync_directory_to_drive,
        sync_file_to_drive,
    )
except ImportError:
    from drive_sync import (
        SYNC_MARKER,
        is_complete_sync,
        restore_latest_checkpoint,
        sync_directory_to_drive,
        sync_file_to_drive,
    )


class DriveSyncTests(unittest.TestCase):
    def test_sync_directory_writes_manifest_and_verifies_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            (source / "adapter.safetensors").write_bytes(b"adapter-weights")
            (source / "trainer_state.json").write_text('{"step": 10}', encoding="utf-8")
            destination = root / "drive" / "checkpoint-10"
            sync_directory_to_drive(source, destination)
            self.assertTrue(is_complete_sync(destination))
            self.assertEqual((destination / "adapter.safetensors").read_bytes(), b"adapter-weights")
            manifest = json.loads((destination / SYNC_MARKER).read_text(encoding="utf-8"))
            self.assertEqual(manifest["file_count"], 2)

    def test_restore_latest_checkpoint_uses_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            (source / "adapter.safetensors").write_bytes(b"adapter")
            drive_run = root / "drive_run"
            remote = drive_run / "checkpoints" / "checkpoint-25"
            sync_directory_to_drive(source, remote)
            drive_run.mkdir(parents=True, exist_ok=True)
            (drive_run / "latest_checkpoint.json").write_text(
                json.dumps({"checkpoint": "checkpoint-25"}), encoding="utf-8"
            )
            restored = restore_latest_checkpoint(drive_run, root / "local_output")
            self.assertIsNotNone(restored)
            self.assertEqual(restored.name, "checkpoint-25")
            self.assertTrue(is_complete_sync(restored))

    def test_manifest_detects_truncated_or_modified_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            (source / "weights.bin").write_bytes(b"complete-weights")
            destination = root / "drive" / "checkpoint-5"
            sync_directory_to_drive(source, destination)
            self.assertTrue(is_complete_sync(destination))
            (destination / "weights.bin").write_bytes(b"truncated")
            self.assertFalse(is_complete_sync(destination))

    def test_sync_file_replaces_previous_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.json"
            source.write_text('{"version": 2}', encoding="utf-8")
            destination = root / "drive" / "metrics.json"
            destination.parent.mkdir(parents=True)
            destination.write_text('{"version": 1}', encoding="utf-8")
            sync_file_to_drive(source, destination)
            self.assertEqual(destination.read_text(encoding="utf-8"), '{"version": 2}')


if __name__ == "__main__":
    unittest.main()
