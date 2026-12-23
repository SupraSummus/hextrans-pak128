"""Bake the crane span so that a way may run under it.

A tile with an image of its own belongs to the building, one without
stays free.  So the tiles between the quays get none, and what the crane
has above them hangs on the tiles of the quays, as further heights with
an offset: the engine draws the heights of a tile until the first that
is missing, and an offset may point anywhere.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.threed.bespoke import bake_atlas
from tools.threed.building import layout_tile, render_tiles
from tools.threed.building_kit import (
    AMBIENT, LAYOUTS, rewrite_images, set_layouts)
from tools.threed.sites import LEVELS, Site

CELL = 128


def place(tile):
    """Where the engine draws the cell of an axial tile, in px."""
    x, y = tile
    return 3 * CELL // 4 * x, CELL // 4 * x + CELL // 2 * y


def order(tile):
    """The engine draws the tiles from back to front, row by row."""
    return place(tile)[::-1]


def cut(cell, at, others):
    """`cell` at `at` px without what the `(cell, at)` of `others` hide."""
    out = cell.copy()
    for other, (x, y) in others:
        dx, dy = x - at[0], y - at[1]
        if abs(dx) >= CELL or abs(dy) >= CELL:
            continue
        here = (slice(max(0, dy), CELL + min(0, dy)),
                slice(max(0, dx), CELL + min(0, dx)))
        there = (slice(max(0, -dy), CELL + min(0, -dy)),
                 slice(max(0, -dx), CELL + min(0, -dx)))
        out[here][other[there][..., 3] > 127] = 0
    return out


def between(lo: int, tile) -> bool:
    """Whether a tile lies between the quays, the two outer rows of four."""
    return tile[1 - lo % 2] in (1, 2)


def layout_images(model, site: Site, lo: int):
    """`(tile, height, cell, offset)` of the images of a layout."""
    kw = dict(levels=LEVELS, ambient=AMBIENT, layout=lo)
    tiles = render_tiles(model, site.dims, **kw)
    at = {t: layout_tile(lo, site.dims, *t) for t in tiles}
    own = {t: cells for t, cells in tiles.items() if not between(lo, t)}
    # No shadow on the free tiles: the engine draws a way there.
    over = {t: cells for t, cells in render_tiles(
        model, site.dims, ground=False, **kw).items() if between(lo, t)}
    drawn = [(order(at[t]), cell, np.subtract(place(at[t]), (0, CELL * h)))
             for t, cells in {**own, **over}.items()
             for h, cell in enumerate(cells)]
    images = [(t, h, cell, (0, 0)) for t, cells in own.items()
              for h, cell in enumerate(cells)]
    top = {t: len(cells) for t, cells in own.items()}
    for t in sorted(over, key=lambda t: order(at[t])):
        x, y = place(at[t])
        # Beside it or below, not further: the engine takes a tile for off
        # the screen by its own place.  Drawn after it if there is one.
        host = min(own, key=lambda q: (abs(place(at[q])[0] - x),
                                       order(at[q]) < order(at[t]),
                                       abs(place(at[q])[1] - y)))
        for h, cell in enumerate(over[t]):
            spot = (x, y - CELL * h)
            cell = cut(cell, spot, [d[1:] for d in drawn
                                    if d[0] > order(at[t])])
            if not cell[..., 3].any():
                continue
            hx, hy = place(at[host])
            images.append((host, top[host], cell, (
                spot[0] - hx, spot[1] - hy + CELL * top[host])))
            top[host] += 1
    return images


def bake_span(name: str, site: Site, root: Path) -> None:
    dat = root / f"{site.stem}.dat"
    out = dat.with_name(f"{dat.stem}_hex.png")
    model, cols = site.build(), 12
    entries, lines = [], []
    for lo in range(LAYOUTS):
        for (x, y), h, cell, (dx, dy) in layout_images(model, site, lo):
            row, col = divmod(len(entries), cols)
            key = f"BackImage[{lo}][{y}][{x}][{h}][0][0]"
            entries.append((key, lambda cell=cell: cell))
            lines.append(f"{key}={out.stem}.{row}.{col}"
                         + (f",{dx},{dy}" if dx or dy else ""))
    bake_atlas(out_png=out, entries=entries, cols_per_row=cols)
    rewrite_images(dat, {name: lines})
    set_layouts(dat, {name: LAYOUTS})
