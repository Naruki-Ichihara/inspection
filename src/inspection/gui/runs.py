"""Runs of the analyses: which tool made a result, and making it again.

Every result keeps, in its parameters, the tool that made it (``"tool"``), the run it
belongs to (``"run"``, shared by the results of one run, e.g. InSegt's classes and
cross-sections) and its place in that run (``"part"`` of ``"parts"``). Results → Edit
opens the tool with the run's settings; running it again replaces the run's results in
place (:func:`place`), keeping their display.

Each result also gets an id of its own when it is placed (``"made"``). A result made from
others records theirs (``"source_made"``, ``"orientation_made"``), so :func:`outdated`
tells when one of them has been made again since: the result is then out of date (and so
is what was made from it), shown in red with "!" in the Results panel. It is not made
again by itself.
"""

from __future__ import annotations

import uuid

from inspection.gui.results import MeshLayer, ObjectLayer, ResultLayer

__all__ = ["TOOLS", "carry_display", "new_run", "outdated", "place", "same_run", "tool_of"]

TOOLS = {
    "orientation": "Orientation",
    "otsu": "Otsu segmentation",
    "insegt": "InSegt",
    "ud_fibres": "UD fibre tracking",
    "reconstruct": "Reconstruction",
    "mesh": "FE mesh",
}
"""The tools that make results, and their names."""


def tool_of(layer) -> str | None:
    """The tool that made a result (guessed from its parameters for older results)."""
    p = layer.params
    if p.get("tool") in TOOLS:
        return p["tool"]
    if isinstance(layer, ResultLayer):
        return "orientation"
    if isinstance(layer, MeshLayer):
        return "mesh"
    if "annotated" in p:
        return "insegt"
    if p.get("reconstructed"):
        return "reconstruct"
    if p.get("tracked") and "source" in p:
        return "ud_fibres"
    if "threshold" in p and "dark" in p:
        return "otsu"
    return None


def new_run() -> str:
    """A fresh run id."""
    return uuid.uuid4().hex


def same_run(a, b) -> bool:
    """The same result, or results of the same run and part (a run made again)."""
    if a is None or b is None:
        return False
    if a is b:
        return True
    ra, rb = a.params.get("run"), b.params.get("run")
    return ra is not None and ra == rb and a.params.get("part", 0) == b.params.get("part", 0)


def carry_display(old, new) -> None:
    """Give ``new`` (a run made again) the display of ``old``."""
    new.shown, new.opacity, new.color = old.shown, old.opacity, old.color
    if isinstance(old, ResultLayer) and isinstance(new, ResultLayer):
        for name in new.maps.maps:
            if name in old.colormaps:
                new.colormaps[name] = old.colormaps[name]
                new.ranges[name] = old.ranges[name]
        if old.output in new.maps.maps:
            new.output = old.output
    elif isinstance(old, MeshLayer) and isinstance(new, MeshLayer):
        new.draw = old.draw
    elif isinstance(old, ObjectLayer) and isinstance(new, ObjectLayer):
        if old.draw == "voxels" or new.lines is not None:
            new.draw = old.draw


def place(results: list, layer) -> int:
    """Put ``layer`` into ``results``: in place of the same part of its run if there is
    one (with its display), else after the run's other parts, else at the end. The last
    part of a run removes the parts the run no longer makes. Returns its row."""
    p = layer.params
    p.setdefault("made", new_run())
    run, part, parts = p.get("run"), p.get("part", 0), p.get("parts", 1)
    same = [i for i, r in enumerate(results) if run is not None and r.params.get("run") == run]
    old = next((i for i in same if results[i].params.get("part", 0) == part), None)
    if old is not None:
        carry_display(results[old], layer)
        results[old] = layer
    else:
        results.insert(max(same) + 1 if same else len(results), layer)
    if run is not None and part == parts - 1:
        results[:] = [
            r for r in results if r.params.get("run") != run or r.params.get("part", 0) < parts
        ]
    return next(i for i, r in enumerate(results) if r is layer)


_LINKS = (  # the results a result is made from: run, part, made keys
    ("source_run", "source_part", "source_made"),
    ("orientation_run", None, "orientation_made"),
)


def outdated(results: list) -> dict[int, str]:
    """The results out of date: row to why. A result is out of date if a result it was
    made from has been made again since, or is itself out of date."""
    by_run = {
        (r.params.get("run"), r.params.get("part", 0)): r
        for r in results
        if r.params.get("run") is not None
    }
    memo: dict[int, str] = {}

    def why(layer, seen: frozenset) -> str:
        key = id(layer)
        if key in memo:
            return memo[key]
        if key in seen:  # a loop (should not happen): not out of date
            return ""
        p, reason = layer.params, ""
        for run_key, part_key, made_key in _LINKS:
            run, made = p.get(run_key), p.get(made_key)
            if run is None or made is None:
                continue  # an older result, or no such input
            source = by_run.get((run, p.get(part_key, 0) if part_key else 0))
            if source is None:
                continue  # gone: nothing to make it again from
            if source.params.get("made") != made:
                reason = f"{source.name} has been made again since."
            elif why(source, seen | {key}):
                reason = f"{source.name} is out of date."
            if reason:
                break
        memo[key] = reason
        return reason

    return {i: text for i, r in enumerate(results) if (text := why(r, frozenset()))}
