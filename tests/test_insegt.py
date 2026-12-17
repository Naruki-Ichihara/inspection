"""InSegt plugin: features, k-means tree, propagation and the segmenter (synthetic images)."""

import numpy as np
import pytest

from inspection.plugin.insegt.features import derivative_orders, gaussian_features, n_features
from inspection.plugin.insegt.kmtree import build_tree
from inspection.plugin.insegt.propagation import Dictionary
from inspection.plugin.insegt.segmenter import Segmenter, Settings, from_roi
from inspection.roi import Box, Cylinder


def disks(shape=(64, 64), n=12, r=4.0, seed=0, noise=0.15):
    """Bright disks on a dark background with noise; returns (image, truth 1 bg / 2 disk)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]] + 0.5
    truth = np.ones(shape, np.uint8)
    for cy, cx in rng.uniform(r, np.array(shape) - r, (n, 2)):
        truth[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 2
    image = (truth == 2).astype(float) + rng.normal(0.0, noise, shape)
    return image, truth


# --- features --------------------------------------------------------------------------


def test_feature_orders():
    orders = derivative_orders()
    assert len(orders) == 15 and len(set(orders)) == 15
    assert all(sum(o) <= 4 for o in orders) and orders[0] == (0, 0)
    assert n_features((1.0, 2.0, 4.0)) == 45


def test_features_of_a_ramp():
    # image = 3 x: smoothed image = image, d/dx = 3 (to the sampled kernel), d/dy = 0,
    # higher orders 0 (inside)
    image = np.tile(3.0 * np.arange(40.0), (30, 1))
    f = gaussian_features(image, (2.0,))
    c = f[15, 20]
    orders = derivative_orders()
    assert c[orders.index((0, 0))] == pytest.approx(60.0, rel=1e-5)
    assert c[orders.index((0, 1))] == pytest.approx(3.0, rel=1e-3)
    assert abs(c[orders.index((1, 0))]) < 1e-4
    assert np.abs(c[3:]).max() < 0.05  # sampled even-order kernels do not sum to exactly 0


def test_features_errors():
    with pytest.raises(ValueError):
        gaussian_features(np.zeros((3, 3, 3)), (1.0,))
    with pytest.raises(ValueError):
        gaussian_features(np.zeros((3, 3)), (0.0,))


# --- k-means tree -----------------------------------------------------------------------


def test_tree_separates_clusters():
    rng = np.random.default_rng(1)
    means = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], float)
    x = np.concatenate([m + rng.normal(0, 0.3, (100, 2)) for m in means])
    tree = build_tree(x, branching=4, layers=1)
    a = tree.assign(x).reshape(4, 100)
    assert all(len(set(row)) == 1 for row in a)
    assert len(set(a[:, 0])) == 4
    assert tree.n_nodes == 5 and tree.split[0] and not tree.split[1:].any()


def test_tree_leaves_and_shape():
    x = np.random.default_rng(2).normal(size=(500, 3))
    tree = build_tree(x, branching=3, layers=3)
    a = tree.assign(x.reshape(25, 20, 3))
    assert a.shape == (25, 20) and a.dtype == np.int32
    assert not tree.split[np.unique(a)].any()  # every assignment is a leaf
    assert tree.n_nodes == 1 + 3 + 9 + 27


def test_tree_too_few_vectors_is_a_leaf():
    tree = build_tree(np.zeros((5, 2)), branching=3, layers=2)
    assert not tree.split.any()
    assert (tree.assign(np.ones((4, 2))) == 0).all()


def test_tree_is_reproducible():
    x = np.random.default_rng(3).normal(size=(300, 4))
    a = build_tree(x, 3, 2, seed=7).assign(x)
    b = build_tree(x, 3, 2, seed=7).assign(x)
    np.testing.assert_array_equal(a, b)


# --- propagation ------------------------------------------------------------------------


def test_propagation_patch_of_one():
    # p = 1: D[k, c] = fraction of leaf k's pixels labelled c; P(y) = D[a(y)] normalised
    assign = np.array([[0, 0, 1, 1], [0, 0, 1, -1]])
    labels = np.array([[1, 0, 2, 2], [1, 2, 0, 1]])
    d = Dictionary(2, 1, 2)
    d.add(assign, labels)
    np.testing.assert_allclose(d.table[:, 0, 0], [[0.5, 0.25], [0.0, 2 / 3]])
    p = d.probabilities(assign)
    np.testing.assert_allclose(p[0, 0], [2 / 3, 1 / 3])
    np.testing.assert_allclose(p[0, 2], [0.0, 1.0])
    np.testing.assert_array_equal(p[1, 3], [0.0, 0.0])  # outside the mask


def test_propagation_offsets():
    # one leaf everywhere, label 1 only at the centre of a 5x5 image, patch 3:
    # entry (0, d) = 1/#links(d); pixels within one step of the centre get evidence
    assign = np.zeros((5, 5), int)
    labels = np.zeros((5, 5), int)
    labels[2, 2] = 1
    d = Dictionary(1, 3, 1)
    d.add(assign, labels)
    assert d.table[0, 1, 1, 0] == pytest.approx(1 / 25)
    assert d.table[0, 0, 0, 0] == pytest.approx(1 / 16)
    p = d.probabilities(assign)[..., 0]
    assert (p > 0).all()  # every pixel shares the leaf, so every pixel gets class 1


def test_dictionary_errors():
    with pytest.raises(ValueError):
        Dictionary(3, 4, 2)
    d = Dictionary(3, 3, 2)
    with pytest.raises(ValueError):
        d.add(np.zeros((2, 2), int), np.full((2, 2), 3))


# --- segmenter --------------------------------------------------------------------------

FAST = Settings(sigmas=(1.0, 2.0), branching=4, layers=3, training_samples=5000)


@pytest.fixture(scope="module")
def stack():
    pairs = [disks(seed=s) for s in range(3)]
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])


def strokes(truth):
    """A sparse annotation: every 6th row of the truth."""
    lab = np.zeros_like(truth)
    lab[::6] = truth[::6]
    return lab


def test_segments_other_slices(stack):
    images, truth = stack
    seg = Segmenter(images, 2, settings=FAST)
    seg.annotate(0, strokes(truth[0]))
    for i in (1, 2):
        assert np.mean(seg.segment(i) == truth[i]) > 0.95
    p = seg.probabilities(1)
    assert p.shape == (64, 64, 2) and p.dtype == np.float32
    np.testing.assert_allclose(p.sum(-1)[seg.segment(1) > 0], 1.0, rtol=1e-6)


def test_segment_all_matches_segment(stack):
    images, truth = stack
    seg = Segmenter(images, 2, settings=FAST)
    seg.annotate(1, strokes(truth[1]))
    calls = []
    out = seg.segment_all(progress=lambda d, t: calls.append((d, t)))
    assert out.shape == images.shape and out.dtype == np.uint8
    for i in range(3):
        np.testing.assert_array_equal(out[i], seg.segment(i))
    assert calls == [(1, 3), (2, 3), (3, 3)]


def test_annotations_accumulate_and_clear(stack):
    images, truth = stack
    seg = Segmenter(images, 2, settings=FAST)
    assert seg.annotated == [] and not seg.segment(0).any()  # no evidence yet
    seg.annotate(0, strokes(truth[0]))
    seg.annotate(2, strokes(truth[2]))
    assert seg.annotated == [0, 2]
    np.testing.assert_array_equal(seg.annotation(2), strokes(truth[2]))
    seg.annotate(0, np.zeros((64, 64), np.uint8))
    assert seg.annotated == [2]
    only2 = Segmenter(images, 2, settings=FAST)
    only2.annotate(2, strokes(truth[2]))
    np.testing.assert_array_equal(seg.segment(1), only2.segment(1))


def test_mask(stack):
    images, truth = stack
    mask = np.zeros((64, 64), bool)
    mask[8:56, 8:56] = True
    seg = Segmenter(images, 2, mask=mask, settings=FAST)
    lab = strokes(truth[0])
    seg.annotate(0, lab)
    np.testing.assert_array_equal(seg.annotation(0), np.where(mask, lab, 0))
    out = seg.segment(1)
    assert not out[~mask].any()
    assert np.mean(out[mask] == truth[1][mask]) > 0.95


def test_from_roi_slices_along_the_axis(stack):
    images, _ = stack
    vol = np.ascontiguousarray(np.moveaxis(images, 0, 1))  # slices along y: (64, 3, 64)
    roi = Cylinder("c", axis=1, range=(0, 3), center=(32, 32), radius=20)
    seg = from_roi(vol, roi, 3, FAST)
    assert seg.n_slices == 3 and seg.stack.shape == (3, 40, 40)
    np.testing.assert_array_equal(seg.masks[0], roi.section(vol.shape))
    np.testing.assert_array_equal(seg.stack[1], vol[12:52, 1, 12:52])


def test_segmenter_errors(stack):
    images, _ = stack
    with pytest.raises(ValueError):
        Segmenter(images[0], 2)
    with pytest.raises(ValueError):
        Segmenter(images, 0)
    with pytest.raises(ValueError):
        Segmenter(images, 2, mask=np.zeros((64, 64), bool))
    seg = Segmenter(images, 2, settings=FAST)
    with pytest.raises(IndexError):
        seg.segment(3)
    with pytest.raises(ValueError):
        seg.annotate(0, np.full((64, 64), 3, np.uint8))


def test_features_workers_give_the_same_result():
    image = np.random.default_rng(4).normal(size=(50, 60))
    np.testing.assert_array_equal(
        gaussian_features(image, (1.0, 3.0)), gaussian_features(image, (1.0, 3.0), workers=4)
    )


def test_set_annotations_replaces_and_changes_classes(stack):
    images, truth = stack
    seg = Segmenter(images, 2, settings=FAST)
    seg.annotate(0, strokes(truth[0]))
    # replace with slice 2 only, as 3 classes (the third unused): same as a fresh run
    seg.set_annotations({2: strokes(truth[2])}, n_classes=3)
    assert seg.annotated == [2] and seg.n_classes == 3
    fresh = Segmenter(images, 3, settings=FAST)
    fresh.annotate(2, strokes(truth[2]))
    np.testing.assert_array_equal(seg.segment(1), fresh.segment(1))
    assert seg.probabilities(1).shape[-1] == 3
    # a label above the new count is refused and nothing changes
    with pytest.raises(ValueError):
        seg.set_annotations({0: strokes(truth[0]) * 2}, n_classes=2)
    assert seg.n_classes == 3 and seg.annotated == [2]


def test_per_slice_masks(stack):
    images, truth = stack
    masks = np.zeros(images.shape, bool)
    masks[0, :, :40] = True
    masks[1, :, 20:] = True  # slice 2: empty, takes no part
    seg = Segmenter(images, 2, mask=masks, settings=FAST)
    seg.annotate(0, strokes(truth[0]))
    assert seg.annotation(0)[:, 40:].sum() == 0  # strokes outside the slice's mask dropped
    out = seg.segment(1)
    assert not out[:, :20].any() and np.mean(out[:, 20:] == truth[1][:, 20:]) > 0.95
    assert not seg.segment(2).any()
    np.testing.assert_array_equal(seg.segment_all()[1], out)
    with pytest.raises(ValueError):
        Segmenter(images, 2, mask=np.zeros(images.shape, bool))


def test_from_roi_across_its_axis(stack):
    images, _ = stack
    vol = np.ascontiguousarray(np.moveaxis(images, 0, 1))  # (64, 3, 64)
    roi = Box("b", z=(0, 64), y=(0, 3), x=(8, 56))
    seg = from_roi(vol, roi, 2, FAST, axis=1)  # slices normal to y: the 3 images
    assert seg.stack.shape == (3, 64, 48)
    np.testing.assert_array_equal(seg.stack[1], vol[:, 1, 8:56])


def test_segment_all_with_a_class_probability(stack):
    images, truth = stack
    seg = Segmenter(images, 2, settings=FAST)
    seg.annotate(0, strokes(truth[0]))
    labels, prob = seg.segment_all(probability_of=2)
    np.testing.assert_array_equal(labels, seg.segment_all())
    assert prob.dtype == np.uint8 and prob.shape == images.shape
    np.testing.assert_allclose(prob[1] / 255.0, seg.probabilities(1)[..., 1], atol=0.5 / 255 + 1e-6)
    with pytest.raises(ValueError):
        seg.segment_all(probability_of=3)
    # several classes: their sum (here all: one everywhere)
    _, both = seg.segment_all(probability_of=(1, 2))
    np.testing.assert_allclose(
        both[1] / 255.0, seg.probabilities(1).sum(axis=-1).clip(0, 1), atol=0.5 / 255 + 1e-6
    )
    with pytest.raises(ValueError):
        seg.segment_all(probability_of=(1, 3))


def test_examples_from_another_stack_teach_the_segmenter():
    from inspection.plugin.insegt.segmenter import Segmenter, Settings

    rng = np.random.default_rng(0)

    def halves(n, h, w, split):
        s = rng.normal(0.0, 0.05, (n, h, w))
        s[:, :, split:] += 1.0
        return s

    a, b = halves(3, 40, 40, 20), halves(3, 30, 50, 10)  # another size and split
    lab = np.zeros((40, 40), np.uint8)
    lab[18:22, 5], lab[18:22, 35] = 1, 2
    seg = Segmenter(b, 2, settings=Settings(sigmas=(1.0,), layers=2))
    assert not seg.segment(1).any()  # nothing annotated
    seg.set_examples([(a[0], np.ones((40, 40), bool), lab)])
    out = seg.segment(1)
    assert seg.n_examples == 1 and (out[:, :8] == 1).mean() > 0.9 and (out[:, 12:] == 2).mean() > 0.9
    # with its own annotations as well; a new number of classes drops the examples
    own = np.zeros((30, 50), np.uint8)
    own[5, 2] = 1
    seg.annotate(0, own)
    assert seg.n_examples == 1 and (seg.segment(1)[:, 12:] == 2).mean() > 0.9
    seg.set_annotations({0: own}, n_classes=3)
    assert seg.n_examples == 0
    with pytest.raises(ValueError):
        seg.set_examples([(a[0], np.ones((40, 40), bool), lab + 3)])
