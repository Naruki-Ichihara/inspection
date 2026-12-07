import numpy as np
from scipy.spatial import cKDTree

from inspection.plugin.ud_fiber_track.synthetic import synthetic_ud


def test_synthetic_volume_matches_its_truth():
    s = synthetic_ud(shape=(30, 60, 60), diameter=10.0, vf=0.55, seed=3)
    assert s.volume.shape == (30, 60, 60) and s.volume.dtype == np.uint8
    c = s.centres.reshape(s.count, 30, 3)
    np.testing.assert_allclose(c[:, :, 0], np.arange(30) + 0.5 + 0 * c[:, :, 0])
    # no two fibres overlap in any slice
    for k in range(30):
        dist = cKDTree(c[:, k, 1:]).query(c[:, k, 1:], 2)[0][:, 1]
        assert dist.min() >= 10.0
    # the fibres are bright, the matrix dark, and the fraction near the one asked for
    assert s.volume[s.labels > 0].mean() > s.volume[s.labels == 0].mean() + 80
    assert 0.45 < (s.labels > 0).mean() < 0.62
    # the same seed, the same volume
    np.testing.assert_array_equal(s.volume, synthetic_ud(shape=(30, 60, 60), seed=3).volume)


def test_synthetic_sides_flow_opposite_ways():
    n = 100
    s = synthetic_ud(shape=(n, 120, 120), cluster_tilt=0.0, waviness=0.0, edge_flow=4.0)
    c = s.centres.reshape(s.count, n, 3)
    u = c[:, -1, 1:] - c[:, 0, 1:]
    col = c[:, n // 2, 2]
    left, right = col < 5, col > 115
    assert u[left, 0].mean() > 1.0 and u[right, 0].mean() < -1.0
