"""Crossings of two ways on the hex grid: the pairs of axes the engine
keys their art by, the frames of the two ways, and the bake.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np

from .bespoke import bake_atlas
from .building_kit import rewrite_images
from .render import HexCamera, render
from .solids import Frame
from .special_colours import OWNER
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


def bake(dat: Path, name: str, build, camera: HexCamera) -> None:
    """The images of crossing `name` in `dat`: the atlas `<dat>_hex.png`
    of a row per list and a column per pair of axes, and the image block
    keyed on it.  `build(first, second, closed)` gives the model over the
    frames of the two ways.  A list with nothing drawn is left out; a list
    equal to an earlier one takes its row."""
    models = {(pair, closed): build(*map(axis_frame, pair), closed)
              for pair in PAIRS for closed in (False, True)}
    rows = {(layer, closed): np.stack([
        render(models[pair, closed], camera, layer, exact=OWNER)
        for pair in PAIRS])
        for layer, closed in LISTS}
    first = {key: next(k for k in rows if np.array_equal(row, rows[k]))
             for key, row in rows.items() if row[..., 3].any()}
    kept = list(dict.fromkeys(first.values()))
    refs = dict(zip(product(kept, PAIRS), bake_atlas(
        dat.with_name(f"{dat.stem}_hex.png"),
        [im for key in kept for im in rows[key]], len(PAIRS))))
    rewrite_images(dat, {name: [
        f"{LISTS[key]}[{AXES[a0][0]}][{AXES[a1][0]}][0]={refs[k, (a0, a1)]}"
        for key, k in first.items() for a0, a1 in PAIRS]})
