"""orientation.analyze: region maps equal the whole-volume computation, however it is cut."""

import numpy as np
import pytest

from inspection.orientation import (
    analyze,
    angle_to,
    anisotropy,
    fiber_direction,
    mean_direction,
    polar_azimuth,
    projected_tilts,
)
from inspection.roi import Box, Cylinder
from inspection.structure_tensor import structure_tensor

VOL = np.random.default_rng(0).random((40, 50, 60)).astype(np.float32)
D = fiber_direction(structure_tensor(VOL, 2.0))
ROI = Cylinder("c", axis=0, range=(5, 35), center=(25, 30), radius=15)


def _same(full, result, name):
    b, m = result.bounds, np.asarray(result.mask)
    np.testing.assert_allclose(
        result.maps[name], np.where(m, full[b], np.nan), atol=1e-3, equal_nan=True
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 7},  # slabs along z
        {"memory_budget": 2e6},  # small cubic blocks
        {"memory_budget": 2e6, "workers": 4},  # in parallel
    ],
)
def test_maps_equal_whole_volume(kwargs):
    r = analyze(VOL, 2.0, roi=ROI, outputs=("theta", "phi", "tilt_x", "anisotropy"), **kwargs)
    theta, phi = polar_azimuth(D.vector)
    tx, _ = projected_tilts(D.vector)
    _same(theta, r, "theta")
    _same(phi, r, "phi")
    _same(tx, r, "tilt_x")
    _same(anisotropy(D.eigenvalues), r, "anisotropy")


def test_mean_direction_and_angle_to_mean():
    r = analyze(VOL, 2.0, roi=ROI, outputs=("angle",), chunk_size=9)
    m = mean_direction(D.vector[(slice(None), *r.bounds)], mask=np.asarray(r.mask))
    np.testing.assert_allclose(r.mean_direction, m, atol=1e-5)
    _same(angle_to(D.vector, m), r, "angle")
    assert list(r.maps) == ["angle"]  # theta and phi kept internally are dropped


def test_angle_to_a_given_reference():
    r = analyze(VOL, 2.0, outputs=("angle",), reference=(0, 1, 1))
    np.testing.assert_allclose(r.reference, np.array([0, 1, 1]) / np.sqrt(2))
    np.testing.assert_allclose(r.maps["angle"], angle_to(D.vector, (0, 1, 1)), atol=1e-3)


def test_threads_give_identical_maps():
    a = analyze(VOL, 2.0, roi=ROI, memory_budget=2e6, workers=1)
    b = analyze(VOL, 2.0, roi=ROI, memory_budget=2e6, workers=6)
    for name in a.maps:
        np.testing.assert_array_equal(a.maps[name], b.maps[name])


def test_statistics():
    r = analyze(VOL, 2.0, roi=Box("b", z=(0, 40), y=(0, 50), x=(0, 60)), outputs=("theta",))
    st = r.statistics()["theta"]
    t = polar_azimuth(D.vector)[0].astype(np.float64)
    assert st["count"] == t.size
    assert st["mean"] == pytest.approx(t.mean(), rel=1e-4)
    assert st["p50"] == pytest.approx(np.median(t), rel=1e-4)


class _Stop(Exception):
    pass


@pytest.mark.parametrize("workers", [1, 3])
def test_progress_and_cancel(workers):
    seen = []
    analyze(VOL, 2.0, chunk_size=10, workers=workers, progress=lambda d, n: seen.append((d, n)))
    assert seen[-1] == (4, 4) and len(seen) == 4

    def stop(done, total):
        raise _Stop

    with pytest.raises(_Stop):
        analyze(VOL, 2.0, chunk_size=10, workers=workers, progress=stop)


def test_invalid_arguments():
    with pytest.raises(ValueError, match="unknown outputs"):
        analyze(VOL, 2.0, outputs=("nope",))
    with pytest.raises(ValueError, match="reference"):
        analyze(VOL, 2.0, outputs=("angle",), reference="median")
    with pytest.raises(ValueError, match="no voxel"):
        analyze(VOL, 2.0, roi=Box("b", z=(0, 0), y=(0, 1), x=(0, 1)))
