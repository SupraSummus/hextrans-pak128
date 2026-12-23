"""Ground that joins: a platform, a quay or a forecourt carried on to the
edges of its hexes, where the next one meets it."""
from __future__ import annotations

from tools.threed.building import NEIGHBOURS, tile_centre
from tools.threed.hex_synth import HEX_CORNER_XY
from tools.threed.solids import add_block, add_face

TILE = 1.24         # a side of pak128's tile, as in the other buildings


def slab(model, fr, tiles, h, colour, paint, *, plot=None):
    """A slab `h` high over the `(x, y)` of `tiles`, its sides of `colour`
    and its top painted by the shader `paint`.  With `plot`, `(half_s,
    half_p)` of the frame, it is the rectangle of the original."""
    top = max(h, 0.003)         # flat ground lies just over the engine's
    if plot:
        s, p = plot
        add_block(model, fr, -s, s, -p, p, 0.0, top, colour, top_shader=paint)
        return
    for x, y in tiles:
        cx, cy = tile_centre(x, y)
        ring = [(cx + a, cy + b) for a, b in HEX_CORNER_XY]
        for i in (0, 2):
            add_face(model, [(*ring[k % 6], top) for k in
                             (0, i + 1, i + 2, i + 3)], colour,
                     outward=(cx, cy, -9.0), shader=paint)
        for dx, dy in NEIGHBOURS if h else ():
            if (x + dx, y + dy) in tiles:
                continue
            nx, ny = tile_centre(dx, dy)
            # The two corners nearest to the neighbour; a hair inside, so
            # that the cut along the edge of the tile leaves the side.
            a, b = sorted(HEX_CORNER_XY,
                          key=lambda c: -(c[0] * nx + c[1] * ny))[:2]
            (ax, ay), (bx, by) = [(cx + 0.996 * u, cy + 0.996 * v)
                                  for u, v in (a, b)]
            add_face(model, [(ax, ay, 0.0), (bx, by, 0.0), (bx, by, h),
                             (ax, ay, h)], colour, outward=(cx, cy, 0.0))
