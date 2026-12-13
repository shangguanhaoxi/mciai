import numpy as np
import nrrd
import pytest
from PIL import Image

from dual_image_io import load_bmode, load_case_images


def _make_case(tmp_path, case_id="case1"):
    array = np.arange(64, dtype=np.uint8).reshape(8, 8)
    volume_path = tmp_path / f"{case_id}.nrrd"
    nrrd.write(str(volume_path), array)
    image_path = tmp_path / f"{case_id}.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_path)
    return {
        "case_id": case_id,
        "volume_path": str(volume_path),
        "image_path": str(image_path),
    }, array


def test_load_case_images_returns_bmode_then_cdfi(tmp_path):
    record, array = _make_case(tmp_path)
    bmode, cdfi = load_case_images(record)
    assert bmode.mode == "RGB"
    assert cdfi.mode == "RGB"
    assert bmode.size == (8, 8)
    assert cdfi.size == (8, 8)
    assert np.array(bmode.convert("L"))[0, 1] == array[1, 0]


def test_wrong_bmode_filename_is_rejected(tmp_path):
    record, _ = _make_case(tmp_path)
    record["volume_path"] = str(tmp_path / "wrong.nrrd")
    with pytest.raises(ValueError, match="Unexpected B-mode filename"):
        load_bmode(record)


def test_bmode_and_cdfi_must_share_case_directory(tmp_path):
    record, _ = _make_case(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    record["image_path"] = str(other / "case1.png")
    with pytest.raises(ValueError, match="directory pairing mismatch"):
        load_bmode(record)
