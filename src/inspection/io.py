"""Reading CT slices and volumes; writing results for ParaView.

Readers return the data in its **native dtype** (``uint8``, ``uint16``, ``float32``...):
nothing is rescaled, neither per slice nor per volume, so intensities stay comparable
across slices. Volumes are indexed ``volume[z, y, x]``: slice, row (``y`` downwards),
column (``x`` rightwards).

Formats: TIFF (single images and multi-page stacks), PNG/JPEG/BMP and other formats
Pillow reads, and DICOM (``.dcm``; the stored pixel values, without rescale slope or
intercept). A colour image is converted to grayscale by luminance
``0.299 R + 0.587 G + 0.114 B`` (alpha dropped) with a warning, because a colour image is
usually a rendering rather than the measurement.

Examples
--------
>>> from inspection.io import read_sequence                       # doctest: +SKIP
>>> vol = read_sequence("scan_*.tif", crop=(slice(100, 900), slice(50, 950)))  # doctest: +SKIP
"""

from __future__ import annotations

import glob
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from inspection.volume import AxisTransform

__all__ = ["read_image", "read_sequence", "read_volume", "sequence_files", "write_vti"]

Crop = tuple[slice, slice]
Progress = Callable[[int, int], object]
_LUMA = np.array([0.299, 0.587, 0.114])
_TIFF = {".tif", ".tiff"}
_DICOM = {".dcm", ".dicom"}


def _to_gray(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Grayscale of an image; ``True`` if it was converted from colour."""
    if arr.ndim == 2:
        return arr, False
    if arr.ndim == 3 and arr.shape[-1] in (2, 3, 4):
        if arr.shape[-1] == 2:  # gray + alpha
            return arr[..., 0], False
        y = arr[..., :3].astype(np.float64) @ _LUMA
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            y = np.clip(np.rint(y), info.min, info.max)
        return y.astype(arr.dtype), True
    raise ValueError(f"not an image: array of shape {arr.shape}")


def _read_2d(path: Path) -> tuple[np.ndarray, bool]:
    ext = path.suffix.lower()
    if ext in _TIFF:
        import tifffile

        with tifffile.TiffFile(path) as tf:
            if len(tf.pages) > 1:
                raise ValueError(f"{path} has {len(tf.pages)} pages: use read_volume()")
            arr = tf.pages[0].asarray()
    elif ext in _DICOM:
        import pydicom

        arr = pydicom.dcmread(path).pixel_array
    else:
        from PIL import Image

        with Image.open(path) as im:
            if im.mode == "P":
                im = im.convert("RGBA" if "transparency" in im.info else "RGB")
            arr = np.asarray(im)
    return _to_gray(arr)


def _warn_colour(n: int, where: str) -> None:
    warnings.warn(
        f"{where}: {n} colour image(s) converted to grayscale by luminance "
        "(0.299 R + 0.587 G + 0.114 B); a colour image is usually a rendering, not the "
        "measured intensity",
        UserWarning,
        stacklevel=3,
    )


def read_image(path: str | Path, crop: Crop | None = None) -> np.ndarray:
    """Read one slice.

    Parameters
    ----------
    path
        Image file; the format follows the extension (``.dcm`` is DICOM).
    crop
        ``(y, x)`` ranges (rows, columns) as two slices, e.g.
        ``(slice(100, 900), slice(50, 950))``.

    Returns
    -------
    numpy.ndarray
        2D, native dtype.
    """
    path = Path(path)
    arr, colour = _read_2d(path)
    if colour:
        _warn_colour(1, path.name)
    return arr[crop] if crop is not None else arr


def _natural_key(path: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path)]


def sequence_files(pattern: str | Path) -> list[Path]:
    """Files matching a glob pattern, ordered by their numbers.

    The order :func:`read_sequence` uses for a pattern: ``scan_9`` before ``scan_10``.

    Parameters
    ----------
    pattern
        Glob pattern, e.g. ``"scans/*.tif"``.

    Returns
    -------
    list of pathlib.Path
        The matches, possibly empty.
    """
    return [Path(p) for p in sorted(glob.glob(str(pattern)), key=_natural_key)]


def read_sequence(
    files: str | Path | Sequence[str | Path],
    crop: Crop | None = None,
    progress: Progress | None = None,
    transform: AxisTransform | None = None,
) -> np.ndarray:
    """Read a sequence of slices, one file per slice, into a volume.

    The volume is allocated once and filled slice by slice, so the memory used is the
    volume itself.

    Parameters
    ----------
    files
        A glob pattern (``"scan_*.tif"``), whose matches are ordered by their numbers
        (``scan_9`` before ``scan_10``, see :func:`sequence_files`); or a list of paths,
        read in the order given.
    crop
        ``(y, x)`` ranges applied to each slice as it is read.
    progress
        Called as ``progress(done, total)`` after each slice. An exception raised in it
        stops the reading and propagates, which is how a caller cancels.
    transform
        Axis swaps and flips (:class:`inspection.volume.AxisTransform`) applied while
        reading: each slice is written straight into its place, so the result equals
        ``transform.apply(volume)`` without a second copy in memory.

    Returns
    -------
    numpy.ndarray
        ``(z, y, x)``, native dtype.

    Raises
    ------
    ValueError
        If nothing matches, or the slices differ in shape or dtype.
    """
    if isinstance(files, (str, Path)):
        paths = [str(p) for p in sequence_files(files)]
        if not paths:
            raise ValueError(f"no files match {str(files)!r}")
    else:
        paths = [str(p) for p in files]
        if not paths:
            raise ValueError("no files given")

    first, colour = _read_2d(Path(paths[0]))
    first = first[crop] if crop is not None else first
    transform = transform or AxisTransform()
    vol = np.empty(transform.shape((len(paths), *first.shape)), dtype=first.dtype)
    transform.place(vol, 0, first)
    n_colour = int(colour)
    total = len(paths)
    if progress is not None:
        progress(1, total)
    for i, p in enumerate(paths[1:], start=1):
        arr, colour = _read_2d(Path(p))
        arr = arr[crop] if crop is not None else arr
        if arr.shape != first.shape or arr.dtype != first.dtype:
            raise ValueError(
                f"{p}: {arr.dtype} {arr.shape} differs from the first slice "
                f"({first.dtype} {first.shape})"
            )
        transform.place(vol, i, arr)
        n_colour += colour
        if progress is not None:
            progress(i + 1, total)
    if n_colour:
        _warn_colour(n_colour, Path(paths[0]).name + " ...")
    return vol


def read_volume(
    path: str | Path,
    slices: tuple[int, int] | None = None,
    crop: Crop | None = None,
    progress: Progress | None = None,
    transform: AxisTransform | None = None,
) -> np.ndarray:
    """Read a multi-page TIFF stack (one page per slice).

    Pages are read one at a time, so ``slices`` and ``crop`` bound the memory used.

    Parameters
    ----------
    path
        TIFF file.
    slices
        ``(start, stop)`` page range, as in ``range``; default all pages.
    crop
        ``(y, x)`` ranges applied to each page as it is read.
    progress
        Called as ``progress(done, total)`` after each page; an exception raised in it
        stops the reading and propagates.
    transform
        Axis swaps and flips applied while reading, as in :func:`read_sequence`.

    Returns
    -------
    numpy.ndarray
        ``(z, y, x)``, native dtype.
    """
    import tifffile

    path = Path(path)
    with tifffile.TiffFile(path) as tf:
        pages = tf.pages
        start, stop = (0, len(pages)) if slices is None else slices
        if not 0 <= start < stop <= len(pages):
            raise ValueError(f"slices {slices} outside 0..{len(pages)}")
        transform = transform or AxisTransform()
        out, first, n_colour = None, None, 0
        for k, i in enumerate(range(start, stop)):
            arr, colour = _to_gray(pages[i].asarray())
            arr = arr[crop] if crop is not None else arr
            if out is None:
                first = arr.shape
                out = np.empty(transform.shape((stop - start, *first)), dtype=arr.dtype)
            elif arr.shape != first:
                raise ValueError(f"{path}: page {i} has shape {arr.shape}, not {first}")
            transform.place(out, k, arr)
            n_colour += colour
            if progress is not None:
                progress(k + 1, stop - start)
    if n_colour:
        _warn_colour(n_colour, path.name)
    return out


_VTK_TYPES = {
    np.dtype(np.float32): "Float32",
    np.dtype(np.float64): "Float64",
    np.dtype(np.int8): "Int8",
    np.dtype(np.uint8): "UInt8",
    np.dtype(np.int16): "Int16",
    np.dtype(np.uint16): "UInt16",
    np.dtype(np.int32): "Int32",
    np.dtype(np.uint32): "UInt32",
    np.dtype(np.int64): "Int64",
    np.dtype(np.uint64): "UInt64",
}


def write_vti(
    path: str | Path,
    arrays: Mapping[str, np.ndarray],
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Path:
    """Write volumes as VTK image data (``.vti``) for ParaView, one value per voxel.

    Axes map one to one: VTK X = ``x`` (column), Y = ``y`` (row), Z = ``z`` (slice). VTK
    draws Y upwards, so the slices appear flipped vertically against an image viewer;
    rotate 180 degrees about X in ParaView to match.

    Parameters
    ----------
    path
        Output file.
    arrays
        Named volumes ``(z, y, x)``, all the same shape; stored as cell data.
        ``bool`` is stored as ``UInt8``.
    spacing, origin
        Voxel size and position of the first voxel corner, in array-axis order
        ``(z, y, x)``.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    if not arrays:
        raise ValueError("no arrays to write")
    shape = None
    blocks = []
    for name, a in arrays.items():
        a = np.asarray(a)
        if a.dtype == bool:
            a = a.astype(np.uint8)
        if a.ndim != 3:
            raise ValueError(f"{name}: expected (z, y, x), got shape {a.shape}")
        if shape is None:
            shape = a.shape
        elif a.shape != shape:
            raise ValueError(f"{name}: shape {a.shape} differs from {shape}")
        if a.dtype not in _VTK_TYPES:
            raise ValueError(f"{name}: dtype {a.dtype} is not supported")
        # (z, y, x) in C order is VTK's x-fastest cell order
        blocks.append((name, a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes(order="C")))

    nz, ny, nx = shape
    sz, sy, sx = spacing
    oz, oy, ox = origin
    extent = f"0 {nx} 0 {ny} 0 {nz}"
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
        f'  <ImageData WholeExtent="{extent}" Origin="{ox!r} {oy!r} {oz!r}" '
        f'Spacing="{sx!r} {sy!r} {sz!r}" Direction="1 0 0 0 1 0 0 0 1">',
        f'    <Piece Extent="{extent}">',
        f'      <CellData Scalars="{next(iter(arrays))}">',
    ]
    offset = 0
    for (name, data), a in zip(blocks, arrays.values(), strict=True):
        dtype = np.dtype(np.uint8) if np.asarray(a).dtype == bool else np.asarray(a).dtype
        lines.append(
            f'        <DataArray type="{_VTK_TYPES[dtype]}" Name="{name}" '
            f'format="appended" offset="{offset}"/>'
        )
        offset += 8 + len(data)
    lines += [
        "      </CellData>",
        "    </Piece>",
        "  </ImageData>",
        '  <AppendedData encoding="raw">',
    ]
    path = Path(path)
    with open(path, "wb") as f:
        f.write(("\n".join(lines) + "\n    _").encode("ascii"))
        for _, data in blocks:
            f.write(np.uint64(len(data)).astype("<u8").tobytes())
            f.write(data)
        f.write(b"\n  </AppendedData>\n</VTKFile>\n")
    return path
