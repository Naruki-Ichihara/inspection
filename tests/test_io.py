"""Readers (round trips through files written here) and the .vti writer."""

import re
import warnings

import numpy as np
import pytest
import tifffile
from PIL import Image

from inspection.io import read_image, read_sequence, read_volume, sequence_files, write_vti

RNG = np.random.default_rng(0)


def _img(dtype, shape=(6, 7)):
    if np.issubdtype(dtype, np.integer):
        return RNG.integers(0, np.iinfo(dtype).max, shape, endpoint=True).astype(dtype)
    return RNG.random(shape).astype(dtype)


# --- single images ----------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.int16])
def test_tiff_native_dtype(tmp_path, dtype):
    a = _img(dtype)
    tifffile.imwrite(tmp_path / "a.tif", a)
    got = read_image(tmp_path / "a.tif")
    assert got.dtype == dtype
    np.testing.assert_array_equal(got, a)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_png_native_dtype(tmp_path, dtype):
    a = _img(dtype)
    Image.fromarray(a).save(tmp_path / "a.png")
    got = read_image(tmp_path / "a.png")
    assert got.dtype == dtype
    np.testing.assert_array_equal(got, a)


def test_dicom_stored_values():
    pydicom = pytest.importorskip("pydicom")
    examples = pytest.importorskip("pydicom.examples")
    path = examples.get_path("ct")
    got = read_image(path)
    ref = pydicom.dcmread(path).pixel_array
    assert got.dtype == ref.dtype
    np.testing.assert_array_equal(got, ref)


def test_crop(tmp_path):
    a = _img(np.uint16, (20, 30))
    tifffile.imwrite(tmp_path / "a.tif", a)
    crop = (slice(3, 15), slice(5, 25))
    np.testing.assert_array_equal(read_image(tmp_path / "a.tif", crop=crop), a[crop])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_colour_converted_with_warning(tmp_path, dtype):
    rgb = _img(dtype, (5, 4, 3))
    tifffile.imwrite(tmp_path / "c.tif", rgb, photometric="rgb")
    with pytest.warns(UserWarning, match="colour"):
        got = read_image(tmp_path / "c.tif")
    expected = np.rint(rgb.astype(np.float64) @ [0.299, 0.587, 0.114]).astype(dtype)
    assert got.dtype == dtype
    np.testing.assert_array_equal(got, expected)


def test_rgba_png_drops_alpha(tmp_path):
    rgba = _img(np.uint8, (5, 4, 4))
    Image.fromarray(rgba, mode="RGBA").save(tmp_path / "c.png")
    with pytest.warns(UserWarning, match="colour"):
        got = read_image(tmp_path / "c.png")
    expected = np.rint(rgba[..., :3].astype(np.float64) @ [0.299, 0.587, 0.114]).astype(np.uint8)
    np.testing.assert_array_equal(got, expected)


def test_grayscale_does_not_warn(tmp_path):
    Image.fromarray(_img(np.uint8)).save(tmp_path / "g.png")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read_image(tmp_path / "g.png")


# --- sequences --------------------------------------------------------------------------


def test_sequence_natural_order_and_crop(tmp_path):
    slices = {i: np.full((8, 9), i, dtype=np.uint16) for i in (1, 2, 9, 10, 11)}
    for i, a in slices.items():
        tifffile.imwrite(tmp_path / f"scan_{i}.tif", a)
    vol = read_sequence(tmp_path / "scan_*.tif", crop=(slice(1, 5), slice(2, 8)))
    assert vol.shape == (5, 4, 6) and vol.dtype == np.uint16
    assert vol[:, 0, 0].tolist() == [1, 2, 9, 10, 11]


def test_sequence_list_order_is_kept(tmp_path):
    paths = []
    for i in (3, 1, 2):
        p = tmp_path / f"s{i}.png"
        Image.fromarray(np.full((4, 4), i, dtype=np.uint8)).save(p)
        paths.append(p)
    assert read_sequence(paths)[:, 0, 0].tolist() == [3, 1, 2]


def test_sequence_colour_warns_once(tmp_path):
    for i in range(4):
        tifffile.imwrite(tmp_path / f"c{i}.tif", _img(np.uint8, (4, 4, 3)), photometric="rgb")
    with pytest.warns(UserWarning) as record:
        read_sequence(tmp_path / "c*.tif")
    assert len(record) == 1 and "4 colour" in str(record[0].message)


def test_sequence_errors(tmp_path):
    with pytest.raises(ValueError, match="no files"):
        read_sequence(tmp_path / "none_*.tif")
    tifffile.imwrite(tmp_path / "m0.tif", np.zeros((4, 4), np.uint8))
    tifffile.imwrite(tmp_path / "m1.tif", np.zeros((4, 5), np.uint8))
    with pytest.raises(ValueError, match="differs"):
        read_sequence(tmp_path / "m*.tif")


def test_sequence_files_natural_order(tmp_path):
    for i in (10, 9, 1):
        tifffile.imwrite(tmp_path / f"s{i}.tif", np.zeros((2, 2), np.uint8))
    assert [p.name for p in sequence_files(tmp_path / "s*.tif")] == ["s1.tif", "s9.tif", "s10.tif"]
    assert sequence_files(tmp_path / "none*.tif") == []


class _Stop(Exception):
    pass


def test_progress_reports_and_cancels(tmp_path):
    vol = _img(np.uint8, (5, 6, 7))  # 3 or 4 pages would be written as one planar colour page
    for i, im in enumerate(vol):
        tifffile.imwrite(tmp_path / f"p{i}.tif", im)
    tifffile.imwrite(tmp_path / "stack.tif", vol)

    calls = []
    read_sequence(tmp_path / "p*.tif", progress=lambda d, n: calls.append((d, n)))
    assert calls == [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]
    calls.clear()
    read_volume(tmp_path / "stack.tif", slices=(1, 4), progress=lambda d, n: calls.append((d, n)))
    assert calls == [(1, 3), (2, 3), (3, 3)]

    def stop_after_two(done, total):
        if done == 2:
            raise _Stop

    with pytest.raises(_Stop):
        read_sequence(tmp_path / "p*.tif", progress=stop_after_two)
    with pytest.raises(_Stop):
        read_volume(tmp_path / "stack.tif", progress=stop_after_two)


# --- multi-page TIFF --------------------------------------------------------------------


def test_read_volume(tmp_path):
    vol = _img(np.uint16, (7, 10, 12))
    tifffile.imwrite(tmp_path / "stack.tif", vol)
    np.testing.assert_array_equal(read_volume(tmp_path / "stack.tif"), vol)
    crop = (slice(2, 8), slice(0, 5))
    np.testing.assert_array_equal(
        read_volume(tmp_path / "stack.tif", slices=(2, 5), crop=crop),
        vol[2:5][(slice(None), *crop)],
    )
    with pytest.raises(ValueError, match="read_volume"):
        read_image(tmp_path / "stack.tif")
    with pytest.raises(ValueError, match="outside"):
        read_volume(tmp_path / "stack.tif", slices=(3, 99))


# --- .vti -------------------------------------------------------------------------------


def _read_vti(path):
    """Minimal reader for the appended-raw files write_vti produces."""
    raw = path.read_bytes()
    head, _, body = raw.partition(b"\n    _")
    head = head.decode("ascii")
    ext = list(map(int, re.search(r'WholeExtent="([^"]+)"', head).group(1).split()))
    n0, n1, na = ext[1], ext[3], ext[5]
    meta = {
        k: tuple(map(float, re.search(rf'{k}="([^"]+)"', head).group(1).split()))
        for k in ("Origin", "Spacing")
    }
    types = {"Float32": "<f4", "Float64": "<f8", "UInt8": "u1", "UInt16": "<u2", "Int16": "<i2"}
    out = {}
    for t, name, off in re.findall(
        r'type="(\w+)" Name="(\w+)" format="appended" offset="(\d+)"', head
    ):
        off = int(off)
        nbytes = int(np.frombuffer(body[off : off + 8], "<u8")[0])
        out[name] = np.frombuffer(body[off + 8 : off + 8 + nbytes], types[t]).reshape(na, n1, n0)
    return out, meta


def test_write_vti_round_trip(tmp_path):
    theta = _img(np.float32, (3, 4, 5))
    mask = RNG.random((3, 4, 5)) > 0.5
    path = write_vti(
        tmp_path / "o.vti",
        {"theta": theta, "mask": mask},
        spacing=(2.0, 3.0, 4.0),
        origin=(1.0, 0.5, 0.25),
    )
    arrays, meta = _read_vti(path)
    np.testing.assert_array_equal(arrays["theta"], theta)
    np.testing.assert_array_equal(arrays["mask"], mask.astype(np.uint8))
    assert meta["Spacing"] == (4.0, 3.0, 2.0)  # VTK x, y, z = array x, y, z
    assert meta["Origin"] == (0.25, 0.5, 1.0)
    assert path.read_bytes().endswith(b"</VTKFile>\n")


def test_write_vti_errors(tmp_path):
    with pytest.raises(ValueError, match="no arrays"):
        write_vti(tmp_path / "x.vti", {})
    with pytest.raises(ValueError, match="differs"):
        write_vti(tmp_path / "x.vti", {"a": np.zeros((2, 2, 2)), "b": np.zeros((2, 2, 3))})
