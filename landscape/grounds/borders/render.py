"""Canonical renderer for the hex pakset's grid-border cells.

Per-slope cell carrying the **3 north-side edges** of the hex
outline at the slope's lifted vertices — open polyline E → NE →
NW → W — drawn over the tile when `grund_t::show_grid` is on.

Hex equivalent of square pak128's `borders.png` convention: each
tile only draws its top/back edges; the south neighbour's back
edges cover this tile's south side, so the union over all tiles
paints every grid edge exactly once.

Style also follows the legacy: thin black lines on a
transparent background.
"""

from __future__ import annotations


import numpy as np

from tools.threed import hex_synth


# The grid lines of pak128 are black.
OUTLINE_COLOR_RGB = (0, 0, 0)


def render_border(slope: int, geom: hex_synth.HexGeom) -> np.ndarray:
    """Render one slope's grid-border cell.

    Output is HxWx4 RGBA: outline pixels along the back path are
    opaque black; everything else stays alpha=0 so makeobj's PNG →
    RLE encoder skips them at compile time.
    """

    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    buf[hex_synth.outline_mask(slope, hex_synth.HEX_BACK_PATH, geom)] = (
        *OUTLINE_COLOR_RGB, 255)
    return buf
