"""Crossings of two ways on the hex grid: the pairs of axes the engine
keys their art by, the frames of the two ways, and the bake.
"""
from __future__ import annotations

from pathlib import Path

from .bespoke import bake_distinct
from .building_kit import rewrite_images
from .render import HexCamera, render
from .solids import Frame
from .way import edge_midpoint

# The engine's axes in `way_image_keys::axis_index` order, each by
# its `.dat` key and the two edges it joins.
AXES = (("se_nw", ("SE", "NW")), ("s_n", ("S", "N")), ("sw_ne", ("SW", "NE")))
# Ordered pairs of axes, that of the way drawn first in front.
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
    """The images of crossing `name` in `dat`: the atlas `<dat>_hex.png`,
    each distinct image once, and the image block keyed on it.
    `build(first, second, closed)` gives the model over the frames of the
    two ways.  A list with nothing drawn is left out."""
    models = {(pair, closed): build(*map(axis_frame, pair), closed)
              for pair in PAIRS for closed in (False, True)}
    rows = {key: [render(models[pair, closed], camera, layer)
                  for pair in PAIRS]
            for (layer, closed), key in LISTS.items()}
    cells = {f"{key}[{AXES[a0][0]}][{AXES[a1][0]}][0]": im
             for key, row in rows.items()
             if any(im[..., 3].any() for im in row)
             for (a0, a1), im in zip(PAIRS, row)}
    refs = bake_distinct(dat.with_name(f"{dat.stem}_hex.png"),
                         cells.values(), len(PAIRS))
    rewrite_images(dat, {name: [f"{key}={ref}"
                                for key, ref in zip(cells, refs)]})
