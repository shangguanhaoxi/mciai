"""Strict 2D B-mode NRRD reader. No mask, slice selection, or intensity normalization."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image

INPUT_PROTOCOL = "dual_bmode_cdfi_clinical_v2"
DEFAULT_RUN_TAG = "dual_image_prompt_v2"

@lru_cache(maxsize=512)
def _read_bmode(path):
    import nrrd
    path=Path(path)
    if path.name.endswith(".seg.nrrd") or not path.is_file():
        raise ValueError(f"Invalid B-mode source: {path}")
    arr, header=nrrd.read(str(path),index_order="F")
    if any(str(k).startswith("Segment") for k in header):
        raise ValueError(f"Segmentation NRRD is not an input: {path}")
    if arr.ndim==3 and arr.shape[2]==1:
        arr=arr[:,:,0]
    if arr.ndim!=2 or min(arr.shape)<2 or arr.dtype!=np.uint8:
        raise ValueError(f"Expected uint8 scalar 2D or X,Y,1 NRRD: {path}, {arr.shape}, {arr.dtype}")
    # NRRD F-order is X,Y; PIL is row(Y),column(X).
    # Preserve stored raster orientation, no anatomical reorientation or contrast changes.
    return Image.fromarray(np.ascontiguousarray(arr.T)).convert("RGB")

def load_bmode(record):
    path=Path(str(record["volume_path"]))
    if path.name != str(record["case_id"])+".nrrd":
        raise ValueError(f"Unexpected B-mode filename for case {record['case_id']}: {path}")
    if path.parent.resolve()!=Path(str(record["image_path"])).parent.resolve():
        raise ValueError(f"Image pairing mismatch: {record['case_id']}")
    return _read_bmode(str(path.resolve())).copy()

def audit_images(records):
    from collections import Counter
    sizes=Counter()
    import time
    total=len(records)
    for index,record in enumerate(records,1):
        start=time.monotonic()
        print(f"[dual-image audit {index}/{total}] case={record['case_id']} reading B-mode: {record['volume_path']}",flush=True)
        bmode=load_bmode(record)
        print(f"[dual-image audit {index}/{total}] reading CDFI: {record['image_path']}",flush=True)
        with Image.open(record["image_path"]) as source:
            source.load()
            sizes[(bmode.size,source.size)]+=1
        print(f"[dual-image audit {index}/{total}] OK {time.monotonic()-start:.2f}s",flush=True)
    print(f"[dual-image audit] {len(records)} paired cases; sizes={dict(sizes)}",flush=True)

def check_grid(batch):
    grid=batch.get("image_grid_thw")
    if grid is None or tuple(grid.shape)!=(2,3):
        raise RuntimeError(f"Expected exactly two visual grids, got {getattr(grid,'shape',None)}")
