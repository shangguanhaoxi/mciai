import numpy as np
import nrrd
import pytest
from PIL import Image

from dual_image_io import load_bmode, load_case_images, load_cdfi


def make_record(tmp_path, case_id="case001", array=None):
    if array is None:
        array = np.arange(12, dtype=np.uint8).reshape(3, 4)
    volume_path = tmp_path / f"{case_id}.nrrd"
    nrrd.write(str(volume_path), array)
    image_path = tmp_path / f"{case_id}_CDFI.png"
    Image.fromarray(np.zeros((5, 6, 3), dtype=np.uint8)).save(image_path)
    return {
        "case_id": case_id,
        "volume_path": str(volume_path),
        "image_path": str(image_path),
    }


def test_reads_2d_uint8_nrrd_as_rgb_without_intensity_normalization(tmp_path):
    array = np.array([[0, 1, 2], [10, 20, 30]], dtype=np.uint8)
    record = make_record(tmp_path, array=array)
    image = load_bmode(record)
    pixels = np.asarray(image)

    assert image.mode == "RGB"
    assert image.size == (2, 3)
    assert np.array_equal(pixels[:, :, 0], array.T)
    assert np.array_equal(pixels[:, :, 1], array.T)
    assert np.array_equal(pixels[:, :, 2], array.T)


def test_load_case_images_preserves_bmode_then_cdfi_order(tmp_path):
    record = make_record(tmp_path)
    bmode, cdfi = load_case_images(record)
    assert bmode.mode == "RGB"
    assert cdfi.mode == "RGB"
    assert bmode.size == (3, 4)
    assert cdfi.size == (6, 5)


def test_rejects_3d_nrrd(tmp_path):
    record = make_record(tmp_path, array=np.zeros((3, 4, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="Expected uint8 scalar 2D"):
        load_bmode(record)


def test_rejects_non_uint8_nrrd(tmp_path):
    record = make_record(tmp_path, array=np.zeros((3, 4), dtype=np.uint16))
    with pytest.raises(ValueError, match="Expected uint8 scalar 2D"):
        load_bmode(record)


def test_rejects_pairing_from_different_directories(tmp_path):
    record = make_record(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    moved = other / "case001_CDFI.png"
    Image.fromarray(np.zeros((5, 6, 3), dtype=np.uint8)).save(moved)
    record["image_path"] = str(moved)
    with pytest.raises(ValueError, match="directory pairing mismatch"):
        load_bmode(record)


def test_load_cdfi_converts_grayscale_to_rgb(tmp_path):
    image_path = tmp_path / "cdfi.png"
    Image.fromarray(np.zeros((4, 5), dtype=np.uint8)).save(image_path)
    image = load_cdfi({"image_path": str(image_path)})
    assert image.mode == "RGB"
    assert image.size == (5, 4)
