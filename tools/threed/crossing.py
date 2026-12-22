"""Crossings of two ways on the hex grid: the pairs of axes the engine
keys their art by, the frames of the two ways, and the bake.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .bespoke import bake_atlas
from .building_kit import rewrite_images
from .solids import Frame
from .way import edge_midpoint

# The engine's axes in `way_image_keys::axis_index` order, each by
# its `.dat` key and the two edges it joins.
AXES = (("se_nw", ("SE", "NW")), ("s_n", ("S", "N")), ("sw_ne", ("SW", "NE")))
# Ordered pairs of axes, that of the way drawn first in front, in
# the order of the atlas columns.
PAIRS = [(a0, a1) for a0 in range(3) for a1 in range(3) if a0 != a1]
# The `.dat` list of each layer, open to the first way or closed to it.
LISTS = {("back", False): "openimage", ("front", False): "front_openimage",
         ("back", True): "closedimage", ("front", True): "front_closedimage"}


def axis_frame(axis: int) -> Frame:
    """Frame through the tile centre, `s` along `axis` from its first
    edge to its second, `p` across it."""
    a, b = (edge_midpoint(e) for e in AXES[axis][1])
    return Frame((b[0] - a[0], b[1] - a[1]))


def corner(one: Frame, two: Frame, p_one: float, p_two: float):
    """Plan point `p_one` across the axis of `one` and `p_two` across
    that of `two`."""
    (ax, ay), (bx, by) = one.v, two.v
    det = ax * by - ay * bx
    return ((p_one * by - p_two * ay) / det,
            (ax * p_two - bx * p_one) / det)


def bake(dat: Path, name: str, cells) -> None:
    """The images of crossing `name` in `dat`: the atlas `<dat>_hex.png`
    of a row per list and a column per pair of axes, and the image block
    keyed on it.  `cells(a0, a1)` gives the image of each of `LISTS`.
    A list with nothing drawn is left out; a list equal to an earlier
    one takes its row."""
    stem = f"{dat.stem}_hex"
    per_pair = [cells(a0, a1) for a0, a1 in PAIRS]
    rows, row_of = [], {}
    for key in LISTS:
        if not any(c[key][..., 3].any() for c in per_pair):
            continue
        same = [k for k in rows
                if all(np.array_equal(c[key], c[k]) for c in per_pair)]
        if not same:
            rows.append(key)
        row_of[key] = rows.index(same[0] if same else key)
    bake_atlas(out_png=dat.with_name(f"{stem}.png"),
               entries=[(f"{LISTS[k]}[{AXES[a0][0]}][{AXES[a1][0]}]",
                         lambda c=c[k]: c)
                        for k in rows for (a0, a1), c in zip(PAIRS, per_pair)],
               cols_per_row=len(PAIRS))
    rewrite_images(dat, {name: [
        f"{LISTS[k]}[{AXES[a0][0]}][{AXES[a1][0]}][0]={stem}.{r}.{col}"
        for k, r in row_of.items() for col, (a0, a1) in enumerate(PAIRS)]})
