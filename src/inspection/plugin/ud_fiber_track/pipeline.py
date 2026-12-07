"""UD fibre tracking in one run: from cross-sections to continuous, fitted centre lines.

The fibres of a unidirectional composite run along z through the whole region; the run
loses as few of them as it can:

1. **track** the cross-sections from slice to slice (:func:`.tracking.track`), keeping the
   pieces of at least ``min_track`` slices;
2. **dedupe** where two lines follow one fibre (closer than 0.6 diameter), the
   shorter giving way (:func:`.modify.dedupe`), then **bridge** the pieces of one fibre:
   across gaps, and where they overlap for a few slices (:func:`.modify.bridge`);
3. **extend** every line ending inside the stack along the orientation, on the fibre
   pixels, until it meets another line or leaves the stack, and join the lines that meet
   (:func:`.modify.extend`);
4. **fill** in a fibre from every cross-section no line passes (:func:`.modify.fill`);
5. **realign** the runs whose direction mismatches the orientation (:func:`.modify.realign`;
   only with an orientation);
6. **fit** each line with a Bézier curve of a few control points along the slices
   (:func:`.modify.fit_bezier`);
7. **remove** the short lines that do not touch the boundary of the stack
   (:func:`.modify.remove_short`);
8. optionally (``enforce``), **close** every end left inside: joined to a later start
   however far, or carried on to the boundary (:func:`.modify.close_ends`); the points
   added are marked as inferred;
9. **delete** the broken fibres: every line still ending inside the stack (the fibres
   run through it, so such a line is not a whole fibre); and the **side pieces**: short
   lines stuck to a side (:func:`on_side`), the visible sliver of a fibre running just
   outside the region.

Every distance is derived from the fibre diameter ``d`` (:class:`Settings`), so one number
sets the run; the others can be overridden.

Examples
--------
>>> import numpy as np
>>> from inspection.plugin.ud_fiber_track.pipeline import Settings, run
>>> objects = np.zeros((30, 24, 24), np.int32)
>>> yy, xx = np.mgrid[:24, :24]
>>> for k in range(30):
...     if k not in (12, 13, 14):  # the cross-section is missing in three slices
...         objects[k][(yy - 8) ** 2 + (xx - 8) ** 2 <= 9] = 1
...     objects[k][(yy - 16) ** 2 + (xx - 16) ** 2 <= 9] = 2
>>> r = run(objects, Settings(diameter=6.0, min_length=5))
>>> r.count, r.through
(2, 2)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields

import numpy as np

from .modify import (
    bridge,
    close_ends,
    dedupe,
    extend,
    fill,
    fit_bezier,
    mismatch_angles,
    realign,
    remove_short,
)
from .tracking import Drift, track

__all__ = ["Result", "Settings", "ends_inside", "on_side", "run"]


@dataclass
class Settings:
    """Settings of :func:`run`; those left None follow from ``diameter``."""

    diameter: float
    """Nominal fibre diameter [pixels]."""
    n_control: int = 10
    """Control points of each fibre's Bézier curve along the slices (2: straight)."""
    max_shift: float | None = None
    """Tracking: largest distance from a fibre's predicted centre [px]; ``0.3 d``."""
    max_gap: int = 3
    """Tracking: slices a fibre may miss and still continue."""
    min_area: int = 0
    """Tracking: cross-sections of fewer pixels are ignored."""
    min_track: int | None = None
    """Tracking: pieces spanning fewer slices are dropped before mending; ``5 d``. They
    are mostly fragments that would block the others; extending and filling recover what
    they held."""
    bridge_gap: int = 20
    """Bridging: most slices between the end of a line and the start of the next."""
    bridge_distance: float | None = None
    """Bridging: largest distance between the two pieces [px]; ``0.5 d``."""
    max_overlap: int = 15
    """Bridging: most slices two pieces of one fibre may run side by side."""
    seed_every: int = 20
    """Filling: slices between the slices that new fibres are seeded in."""
    mismatch: float = 10.0
    """Realigning: angle to the orientation above which a run is redrawn [deg]."""
    sigma: float = 2.0
    """Realigning: smoothing of the lines for their direction [slices]."""
    min_length: int = 20
    """Removing: shortest line kept [slices], unless it touches the boundary."""
    enforce: bool = False
    """Enforce connection: close every end left inside (:func:`.modify.close_ends`),
    joining it to a later start however far, or carrying it on to the boundary. The points
    added have no cross-section behind them and are marked in :attr:`Result.inferred`."""

    def resolved(self) -> Settings:
        """A copy with every derived value filled in."""
        d = float(self.diameter)
        if d <= 0:
            raise ValueError(f"diameter must be > 0, got {d}")
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        if values["max_shift"] is None:
            values["max_shift"] = 0.3 * d
        if values["min_track"] is None:
            values["min_track"] = max(1, round(5 * d))
        if values["bridge_distance"] is None:
            values["bridge_distance"] = 0.5 * d
        return Settings(**values)


@dataclass
class Result:
    """The fibres of :func:`run`: centre lines in the stack's ``(slice, row, column)``."""

    centres: np.ndarray
    offsets: np.ndarray
    shape: tuple[int, int, int]
    settings: Settings
    log: list[str] = field(default_factory=list)
    """One line per step: what it did."""
    inferred: np.ndarray | None = None
    """Per point: added by enforcing the connection, without a cross-section behind it."""
    broken: int = 0
    """Lines deleted at the end because they still ended inside the stack."""
    side_pieces: int = 0
    """Lines deleted at the end as pieces stuck to a side (:func:`on_side`)."""

    def __post_init__(self):
        if self.inferred is None:
            self.inferred = np.zeros(len(self.centres), bool)

    @property
    def count(self) -> int:
        return len(self.offsets) - 1

    @property
    def through(self) -> int:
        """Lines through every slice of the stack."""
        first = self.centres[self.offsets[:-1], 0]
        last = self.centres[self.offsets[1:] - 1, 0]
        return int(((first < 1.0) & (last > self.shape[0] - 1.0)).sum())

    @property
    def inside(self) -> int:
        """Lines with an end inside the stack (not at a slice or side boundary)."""
        return int(ends_inside(self.centres, self.offsets, self.shape, self.settings).sum())


def ends_inside(
    centres: np.ndarray, offsets: np.ndarray, shape: tuple[int, int, int], settings: Settings
) -> np.ndarray:
    """Per line: whether an end of it lies inside the stack, more than one slice from its
    first and last slices and more than half a diameter from its sides."""
    n, h, w = shape
    margin = settings.diameter / 2.0
    out = np.zeros(len(offsets) - 1, bool)
    for i in range(len(out)):
        for p in (centres[offsets[i]], centres[offsets[i + 1] - 1]):
            k, r, c = p
            at_side = min(r, c, h - r, w - c) <= margin
            if 1.0 <= k <= n - 1.0 and not at_side:
                out[i] = True
    return out


def on_side(
    centres: np.ndarray, offsets: np.ndarray, shape: tuple[int, int, int], settings: Settings
) -> np.ndarray:
    """Per line: whether it is a piece stuck to a side of the stack: it does not run
    through every slice, and all its points lie within a quarter diameter of one side.

    Such a line follows the sliver of a fibre whose centre is on or beyond the side: only
    the edge of its cross-section shows, its centroid (where the line runs) is pulled
    inside, and it is lost wherever the sliver is too thin, so the fibre comes out as a
    few pieces at one place.
    """
    n, h, w = shape
    near = settings.diameter / 4.0
    out = np.zeros(len(offsets) - 1, bool)
    for i in range(len(out)):
        p = centres[offsets[i] : offsets[i + 1]]
        through = p[0, 0] < 1.0 and p[-1, 0] > n - 1.0
        if through:
            continue
        r, c = p[:, 1], p[:, 2]
        out[i] = any(np.all(dist <= near) for dist in (r, h - r, c, w - c))
    return out


def run(
    objects: np.ndarray,
    settings: Settings,
    drift: Drift | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Result:
    """Track and mend the fibres of a stack of cross-sections.

    Parameters
    ----------
    objects
        ``(n, H, W)`` int labels, the fibre cross-sections of each z slice (0: none), e.g.
        from :func:`inspection.segmentation.split_stack`. Their pixels are also what
        extending and filling follow.
    settings
        :class:`Settings`; the fibre diameter is required.
    drift
        Shift per slice from an orientation result
        (:func:`~.tracking.drift_from_angles`): the prediction of tracking, the direction
        of extending and filling, and the reference of realigning. None: the fibres' own
        motion, and no realigning.
    progress
        ``progress(done, total)`` while tracking (the longest step).
    """
    s = settings.resolved()
    d = s.diameter
    objects = np.asarray(objects)
    shape = tuple(int(v) for v in objects.shape)
    binary = objects > 0
    log: list[str] = []

    f = track(objects, s.max_shift, s.max_gap, drift, progress, s.min_area)
    kept = f.filtered(min(s.min_track, shape[0]))  # a short stack: every piece through
    c, o = kept.centres, kept.offsets
    log.append(
        f"Tracked {f.count:,} lines (max shift {s.max_shift:.1f} px, gap {s.max_gap}); kept "
        f"{kept.count:,} of {s.min_track} slices or more."
    )

    def join(c, o, gap):
        c, o, _ = dedupe(c, o, 0.6 * d)
        return bridge(c, o, gap, s.bridge_distance, drift, s.max_overlap)

    c, o, joins = join(c, o, s.bridge_gap)
    log.append(
        f"Bridged {joins:,} (gaps up to {s.bridge_gap} slices, overlaps up to "
        f"{s.max_overlap}, within {s.bridge_distance:.1f} px)."
    )
    c, o, grown = extend(binary, c, o, d, drift)
    c, o, joins = join(c, o, 3)
    log.append(f"Extended the lines by {grown:,} points; joined {joins:,} that met.")
    c, o, added = fill(binary, c, o, d, drift, deficit=None, min_distance=0.6 * d,
                       seed_every=s.seed_every)  # fmt: skip
    c, o, joins = join(c, o, 3)
    log.append(f"Filled in {added:,} fibres from cross-sections without a line; joined {joins:,}.")
    if drift is not None:
        angles = mismatch_angles(c, o, drift, s.sigma)
        c, runs = realign(c, o, angles, s.mismatch, drift)
        log.append(f"Realigned {runs:,} runs mismatching the orientation by over {s.mismatch:g}°.")
    c, o, _ = fit_bezier(c, o, s.n_control)
    log.append(f"Fitted Bézier curves of {s.n_control} control points.")
    c, o, removed = remove_short(c, o, s.min_length, shape, d / 2.0)
    log.append(f"Removed {removed:,} lines shorter than {s.min_length} slices inside the stack.")
    inferred = None
    if s.enforce:
        c, o, inferred, joins, carried = close_ends(c, o, shape, d, drift, s.bridge_distance)
        log.append(
            f"Enforced the connection: joined {joins:,} ends to later starts, carried "
            f"{carried:,} on to the boundary ({int(inferred.sum()):,} points inferred)."
        )
    if inferred is None:
        inferred = np.zeros(len(c), bool)
    bad = ends_inside(c, o, shape, s)
    side = on_side(c, o, shape, s) & ~bad
    drop = bad | side
    keep = np.repeat(~drop, np.diff(o))
    c, inferred = c[keep], inferred[keep]
    o = np.concatenate([[0], np.cumsum(np.diff(o)[~drop])]).astype(np.int64)
    log.append(f"Deleted {int(bad.sum()):,} broken fibres (an end inside the stack).")
    log.append(f"Deleted {int(side.sum()):,} pieces stuck to a side (a fibre just outside).")
    return Result(c, o, shape, s, log, inferred, int(bad.sum()), int(side.sum()))
