"""Canonical renderer for the hex pakset's marker cells.

Per-slope cell carrying **one half** of the hex outline at the
slope's lifted vertices, drawn as an open polyline:

  * front half: E → SE → SW → W (3 south-side edges)
  * back  half: E → NE → NW → W (3 north-side edges)

The two halves bracket tile content at draw time — back drawn
before vehicles/buildings, front drawn after — so the cursor
silhouette wraps around objects on the tile.

Style follows the legacy pak128 cursor: bright orange lines
(255, 128, 0) on a transparent background, matching the only
non-background colour in the upstream `marker.png` this fork
overwrites.
"""

from __future__ import annotations


import numpy as np

from tools.threed import hex_synth


# Marker colour — bright orange, matching the legacy pak128 cursor.
OUTLINE_COLOR_RGB = (255, 128, 0)


def render_marker(slope: int, background: bool,
                  geom: hex_synth.HexGeom) -> np.ndarray:
    """Render one slope's marker half.

    `background=False` draws the front half (3 south-side edges);
    `background=True` draws the back half (3 north-side edges).
    Output is HxWx4 RGBA: outline pixels are opaque yellow,
    everything else stays alpha=0 so makeobj's PNG → RLE encoder
    skips them at compile time.
    """

    path = hex_synth.HEX_BACK_PATH if background else hex_synth.HEX_FRONT_PATH
    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    buf[hex_synth.outline_mask(slope, path, geom)] = (*OUTLINE_COLOR_RGB, 255)
    return buf
