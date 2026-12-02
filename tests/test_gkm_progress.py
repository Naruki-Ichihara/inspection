"""gkm.bend reports its curvature steps and stops when the callback raises."""

import pytest

from inspection.plugin.composites import gkm, material

FAST = gkm.Settings(n_nodes=201, n_w=6, n_kappa=60)


class _Stop(Exception):
    pass


def test_progress_is_reported_and_does_not_change_the_result():
    m = material.load("IM7/8552")
    seen = []
    a = gkm.bend(m, 1.5, thickness=2.0, settings=FAST, progress=lambda d, n: seen.append((d, n)))
    b = gkm.bend(m, 1.5, thickness=2.0, settings=FAST)
    assert seen and all(n == FAST.n_kappa for _, n in seen)
    assert [d for d, _ in seen] == list(range(1, len(seen) + 1))
    assert a.strain_s == b.strain_s


def test_raising_in_progress_stops_the_march():
    m = material.load("IM7/8552")

    def stop(done, total):
        if done == 3:
            raise _Stop

    with pytest.raises(_Stop):
        gkm.bend(m, 1.5, thickness=2.0, settings=FAST, progress=stop)
