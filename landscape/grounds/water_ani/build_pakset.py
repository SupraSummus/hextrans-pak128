#!/usr/bin/env python3
"""Bake the hex pakset's animated open water from `render.py`.

Run:
    python3 build_pakset.py [--w 128] [--cols 16] [--out-dir <dir>]
"""

from __future__ import annotations

from pathlib import Path

from tools.threed import hex_synth
from . import render


HEADER_DOC = """\
Animated open-water tile for the hex pakset.  Image[depth][stage]
indexed by depth tier (0..5) and animation frame
(0..31).  All 6 × 32 = 192 cells declared — wasser_t::display
queries `sea->get_image(depth, stage)` on every depth tier, so missing
cells flicker the sprite out.  Engine clamps the depth axis at
`water_depth_levels = count - 2`.  Only the flat tile is needed:
`ground_desc_t::init_ground_textures` cuts the water of a sloped shore
from depth 0.  See landscape/grounds/water_ani/render.py.
"""


def entries(_geom):
    for depth in range(render.N_DEPTHS):
        for stage in range(render.N_STAGES):
            yield depth, stage, (stage, depth), f"depth {depth}, frame {stage}"


if __name__ == "__main__":
    hex_synth.bake_pakset(
        script_path=Path(__file__).resolve(),
        asset_name="water_ani",
        obj_name="Water",
        header_doc=HEADER_DOC,
        render_cell=render.render_water,
        iter_entries=entries,
        default_cols=16,
        copyright="Fabio Gonella & hextrans",
    )
