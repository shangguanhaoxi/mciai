#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Strict 2D B-mode NRRD + paired CDFI PNG reader for MedGemma."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import time

import numpy as np
from PIL import Image

INPUT_PROTOCOL = "dual_bmode_cdfi_clinical_v1"


@lru_cache(maxsize=512)
def _read_bmode_cached(path_string: str) -> Image.Image:
    import nrrd

    path = Path(path_string)
    if path.name.endswith(".seg.nrrd") or not path.is_file():
        raise ValueError(f"Invalid B-mode source: {path}")
    array, header = nrrd.read(str(path), index_order="F")
    if any(str(key).startswith("Segment") for key in header):
        raise ValueError(f"Segmentation NRRD is not a valid B-mode input: {path}")
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim != 2 or min(array.shape) < 2 or array.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 scalar 2D or X,Y,1 NRRD; got {array.shape}, {array.dtype}: {path}"
        )
    # pynrrd index_order='F' returns X,Y; PIL expects row(Y), column(X).
    # Preserve stored raster orientation without anatomical reorientation or intensity changes.
    return Image.fromarray(np.ascontiguousarray(array.T)).convert("RGB")


def load_bmode(record: dict) -> Image.Image:
    path = Path(str(record["volume_path"]))
    case_id = str(record["case_id"])
    image_path = Path(str(record["image_path"]))
    if path.name != f"{case_id}.nrrd":
        raise ValueError(f"Unexpected B-mode filename for case {case_id}: {path}")
    if path.parent.resolve() != image_path.parent.resolve():
        raise ValueError(f"B-mode/CDFI directory pairing mismatch for case {case_id}")
    return _read_bmode_cached(str(path.resolve())).copy()


def load_cdfi(record: dict) -> Image.Image:
    path = Path(str(record["image_path"]))
    if not path.is_file():
        raise FileNotFoundError(f"CDFI image does not exist: {path}")
    with Image.open(path) as source:
        source.load()
        return source.convert("RGB")


def load_case_images(record: dict) -> tuple[Image.Image, Image.Image]:
    """Return (B-mode, CDFI) in the fixed MCIAI input order."""
    return load_bmode(record), load_cdfi(record)


def audit_images(records: list[dict]) -> dict:
    sizes: dict[str, int] = {}
    for index, record in enumerate(records, start=1):
        started = time.monotonic()
        bmode, cdfi = load_case_images(record)
        key = f"B-mode={bmode.size};CDFI={cdfi.size}"
        sizes[key] = sizes.get(key, 0) + 1
        print(
            f"[dual-image audit {index}/{len(records)}] case={record['case_id']} "
            f"OK {time.monotonic() - started:.2f}s",
            flush=True,
        )
    return {"case_count": len(records), "image_size_pairs": sizes}
