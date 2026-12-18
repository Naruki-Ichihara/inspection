"""Wall time of each step from a CT region to the fibre paths, for regions of several sizes.

::

    python bench_walltime.py specimen.inscene [--region "Box 1"] [--sizes 80 320 1280]
                                              [--repeats 5] [--workers N]

The scene (``.inscene``, File -> Save scene in the viewer) must hold, for the region named,
the results of the viewer's Orientation, InSegt and UD fibres tools. Their parameters, and
the InSegt annotations (labelled slices and marked fibre centres), are read from it, so
every step runs as it did in the viewer. The region is widened along y to each size
(``x`` kept, centred on the region; the annotations stay where they were drawn), and the
steps are timed:

1. orientation: structure tensor and orientation maps (:func:`inspection.orientation.analyze`)
2. InSegt training: features of the training slices and the k-means tree
3. InSegt annotations: the dictionary from the annotated slices
4. InSegt probability: the fibre probability of every slice
5. cross-sections: split at the peaks of the probability, averaged along z
6. tracking and mending (:func:`inspection.plugin.ud_fiber_track.pipeline.run`), split
   into its parts

The first run of the smallest size compiles the numba kernels and is reported apart; the
medians of ``--repeats`` runs follow. For the region's own size, the orientation maps and
the paths tracked from the scene's cross-sections are checked against the scene's. The
table is written to ``bench_walltime.csv`` beside this script, and the paths of each size
(stack voxels ``(z, y, x)``) to ``bench_walltime_paths.npz``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from inspection.orientation import analyze
from inspection.plugin.insegt.segmenter import Segmenter
from inspection.plugin.insegt.segmenter import Settings as InsegtSettings
from inspection.plugin.ud_fiber_track import pipeline
from inspection.plugin.ud_fiber_track.tracking import drift_from_angles
from inspection.roi import Box
from inspection.segmentation import split_at_peaks

OUT = Path(__file__).with_name("bench_walltime.csv")
PATHS = Path(__file__).with_name("bench_walltime_paths.npz")  # the paths of each size
# the parts of pipeline.run timed, by the names it calls them with
PARTS = {
    "track": "tracking",
    "dedupe": "bridging",
    "bridge": "bridging",
    "extend": "extending",
    "fill": "filling",
    "mismatch_angles": "realigning",
    "realign": "realigning",
    "fit_bezier": "Bezier fitting",
    "remove_short": "removing and closing",
    "close_ends": "removing and closing",
    "ends_inside": "removing and closing",
    "on_side": "removing and closing",
}


class Scene:
    """The volume and the results of a scene file."""

    def __init__(self, path: Path):
        self.zip = zipfile.ZipFile(path)
        self.meta = json.loads(self.zip.read("scene.json"))
        self._volume = None

    def volume(self) -> np.ndarray:
        if self._volume is None:
            self._volume = np.load(io.BytesIO(self.zip.read("volume.npy")))
        return self._volume

    def result(self, prefix: str, region: str):
        for r in self.meta["results"]:
            data = np.load(io.BytesIO(self.zip.read(r["file"])), allow_pickle=False)
            meta = json.loads(str(data["meta"]))
            if meta["name"].startswith(prefix) and meta.get("region") == region:
                return data, meta
        raise KeyError(f"no result '{prefix}' of {region}")


class Timer:
    """Wall times summed by name."""

    def __init__(self):
        self.times: dict[str, float] = defaultdict(float)

    def wrap(self, name: str, fn):
        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.times[name] += time.perf_counter() - t

        return timed


def training_labels(annotation, points, n_fibre_classes, radius):
    """An annotation with a disk of the hidden centre class at each marked fibre, inside the
    fibre (as the InSegt window learns it)."""
    labels = annotation.copy()
    centre = n_fibre_classes + 1
    fibre = labels == 1
    h, w = labels.shape
    for r, c in points:
        r0, r1 = max(0, int(r - radius)), min(h, int(r + radius) + 1)
        c0, c1 = max(0, int(c - radius)), min(w, int(c + radius) + 1)
        rr = np.arange(r0, r1)[:, None] + 0.5 - r
        cc = np.arange(c0, c1)[None, :] + 0.5 - c
        disk = (rr * rr + cc * cc <= radius * radius) & fibre[r0:r1, c0:c1]
        labels[r0:r1, c0:c1][disk] = centre
    return labels


def run_once(scene: Scene, region: str, size: int, workers: int):
    """Wall times of every step for the region widened to ``size`` along y, and the
    cross-sections and paths."""
    roi = next(r for r in scene.meta["rois"] if r["name"] == region)
    (z0, z1), (y0, y1), (x0, x1) = roi["z"], roi["y"], roi["x"]
    top = (y0 + y1) // 2 - size // 2
    box = Box(name=f"{region} {size}", z=(z0, z1), y=(top, top + size), x=(x0, x1))
    shift = y0 - top  # rows of the region's annotations in the widened one
    volume = scene.volume()
    times: dict[str, float] = {}

    # 1. orientation
    _, om = scene.result("Orientation", region)
    p = om["params"]
    t = time.perf_counter()
    maps = analyze(volume, p["sigma"], roi=box, outputs=p["outputs"], reference=p["reference"],
                   mode=p["mode"], workers=workers)  # fmt: skip
    times["orientation"] = time.perf_counter() - t

    # 2.-4. InSegt
    ins, im = scene.result("InSegt ·", region)
    p = im["params"]
    n_fibre = sum(p["fibre"])
    stack = volume[z0:z1, top : top + size, x0:x1]
    settings = InsegtSettings(sigmas=tuple(p["sigmas"]), branching=p["branching"],
                              layers=p["layers"], patch_size=p["patch_size"],
                              training_samples=p["training_samples"], workers=workers)  # fmt: skip
    t = time.perf_counter()
    seg = Segmenter(stack, len(p["classes"]) + 1, settings=settings)  # + the centre class
    times["InSegt training"] = time.perf_counter() - t
    diameter = p["diameter"] if p["diameter"] > 0 else 2.0 * p["min_distance"]
    centres = ins["input_centres"]
    annotations = {}
    for k, ann in zip(ins["input_slices"], ins["input_annotations"], strict=True):
        full = np.zeros(stack.shape[1:], np.uint8)
        full[shift : shift + ann.shape[0], :] = ann
        pts = [(r + shift, c) for kk, r, c in centres if int(kk) == int(k)]
        annotations[int(k)] = training_labels(full, pts, n_fibre, max(1.0, 0.2 * diameter))
    t = time.perf_counter()
    seg.set_annotations(annotations)
    times["InSegt annotations"] = time.perf_counter() - t
    which = [i + 1 for i, f in enumerate(p["fibre"]) if f] + [len(p["classes"]) + 1]
    t = time.perf_counter()
    _, prob = seg.segment_all(probability_of=which)
    times["InSegt probability"] = time.perf_counter() - t

    # 5. cross-sections
    t = time.perf_counter()
    n, za = prob.shape[0], p["z_average"]
    objects = np.zeros(prob.shape, np.int32)
    offset = 0
    for k in range(n):
        q = prob[max(0, k - za) : min(n, k + za + 1)].mean(axis=0, dtype=np.float32) / 255.0
        lab = split_at_peaks(q, p["min_distance"], p["peak_threshold"], p["body_threshold"])
        objects[k] = np.where(lab > 0, lab + offset, 0)
        offset += int(lab.max())
    times["cross-sections"] = time.perf_counter() - t

    # 6. tracking and mending, by part
    _, fm = scene.result("Fibres", region)
    p = fm["params"]
    s = pipeline.Settings(diameter=p["diameter"], n_control=p["n_control"],
                          max_shift=p["max_shift"], max_gap=p["max_gap"], min_area=p["min_area"],
                          min_track=p["min_track"], bridge_gap=p["bridge_gap"],
                          bridge_distance=p["bridge_distance"], max_overlap=p["max_overlap"],
                          seed_every=p["seed_every"], mismatch=p["mismatch"], sigma=p["sigma"],
                          min_length=p["min_length"], enforce=p["enforce"])  # fmt: skip
    drift = drift_from_angles(maps.maps["theta"], maps.maps["phi"], 0, (0, 0, 0))
    timer = Timer()
    saved = {name: getattr(pipeline, name) for name in PARTS}
    for name, part in PARTS.items():
        setattr(pipeline, name, timer.wrap(part, saved[name]))
    try:
        t = time.perf_counter()
        fibres = pipeline.run(objects, s, drift)
        total = time.perf_counter() - t
    finally:
        for name, fn in saved.items():
            setattr(pipeline, name, fn)
    for part in dict.fromkeys(PARTS.values()):
        times[f"paths: {part}"] = timer.times[part]
    times["paths: other"] = total - sum(timer.times.values())
    times["paths (total)"] = total
    times["total"] = sum(v for k, v in times.items() if not k.startswith("paths: "))
    times["fibres (count)"] = len(fibres.offsets) - 1
    return times, objects, fibres, maps, s


def check(scene: Scene, region: str, maps, settings) -> str:
    """The orientation maps against the scene's, and the paths tracked from the scene's own
    cross-sections against its paths (the InSegt probability depends on the version that
    made the scene)."""
    om, _ = scene.result("Orientation", region)
    cs, _ = scene.result("InSegt cross-sections", region)
    fb, _ = scene.result("Fibres", region)
    roi = next(r for r in scene.meta["rois"] if r["name"] == region)
    start = np.array([roi["z"][0], roi["y"][0], roi["x"][0]], float)
    same_maps = all(
        np.array_equal(maps.maps[k], om[f"map_{k}"], equal_nan=True) for k in ("theta", "phi")
    )
    drift = drift_from_angles(om["map_theta"], om["map_phi"], 0, (0, 0, 0))
    fibres = pipeline.run(cs["labels"], settings, drift)
    same_paths = fibres.centres.shape == fb["line_points"].shape and np.allclose(
        fibres.centres + start, fb["line_points"], atol=1e-6
    )
    return (
        f"orientation {'equal' if same_maps else 'DIFFERS'}; paths from the scene's "
        f"cross-sections {'equal' if same_paths else 'DIFFER'}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", type=Path)
    ap.add_argument("--region", default="Box 1")
    ap.add_argument("--sizes", type=int, nargs="+", default=[80, 320, 1280])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()

    import numba

    print(f"{platform.processor()}, {os.cpu_count()} logical CPUs, {a.workers} workers; "
          f"{platform.platform()}; Python {platform.python_version()}, numpy "
          f"{np.__version__}, numba {numba.__version__}")  # fmt: skip
    scene = Scene(a.scene)
    t = time.perf_counter()
    scene.volume()
    print(f"volume {scene.volume().shape} read in {time.perf_counter() - t:.1f} s")

    rows = []
    paths = {}
    first, *_ = run_once(scene, a.region, min(a.sizes), a.workers)
    rows.append(("first run (JIT)", min(a.sizes), first))
    for size in a.sizes:
        runs = []
        for i in range(a.repeats):
            times, objects, fibres, maps, settings = run_once(scene, a.region, size, a.workers)
            runs.append(times)
            print(f"size {size}, run {i + 1}: total {times['total']:.1f} s, "
                  f"{len(fibres.offsets) - 1} paths", flush=True)  # fmt: skip
        if size == scene_size(scene, a.region):
            print("  check:", check(scene, a.region, maps, settings))
        median = {k: float(np.median([r[k] for r in runs])) for k in runs[0]}
        paths[f"centres_{size}"], paths[f"offsets_{size}"] = fibres.centres, fibres.offsets
        rows.append(("median", size, median))

    keys = list(rows[0][2])
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step"] + [f"{kind} y={size}" for kind, size, _ in rows])
        for k in keys:
            w.writerow([k] + [f"{r[k]:.3f}" for *_, r in rows])
    np.savez_compressed(PATHS, **paths)
    print(f"-> {OUT}, {PATHS}")
    for k in keys:
        print(f"{k:28s}" + "".join(f"{r[k]:10.2f}" for *_, r in rows))


def scene_size(scene: Scene, region: str) -> int:
    roi = next(r for r in scene.meta["rois"] if r["name"] == region)
    return roi["y"][1] - roi["y"][0]


if __name__ == "__main__":
    sys.exit(main())
