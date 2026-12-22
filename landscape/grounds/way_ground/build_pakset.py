#!/usr/bin/env python3
"""Bake the hex pakset's way-ground deliverable: per-`(axis, slope)`
ground lightmap for tiles carrying a way along that axis.

The ground under a way is that of its slope, cut along the way
(`hex_synth.way_partition`): a strip one edge wide, so any way fits
whatever its painted width, and a triangle on either side of it.  The
atlas replaces the `texture_lightmap` cell for tiles with a way on top.

`HEADER_DOC` says what the cells hold and how the engine looks them up.
"""
from __future__ import annotations

from pathlib import Path

from landscape.grounds.texture_lightmap.render import render_lightmap
from tools.threed import hex_synth


AXIS_NAME = {hex_synth.NS: "NS",
             hex_synth.NE_SW: "NE-SW",
             hex_synth.NW_SE: "NW-SE"}


def _iter_entries():
    def gen(geom):
        for axis in (hex_synth.NS, hex_synth.NE_SW, hex_synth.NW_SE):
            for slope in hex_synth.iter_valid_slopes():
                if not hex_synth.way_edges_level(slope, axis):
                    continue
                ch = hex_synth.decode_corner_heights(slope)
                comment = (f"axis={AXIS_NAME[axis]} slope={slope} "
                           f"corners=(E={ch[hex_synth.E]} "
                           f"SE={ch[hex_synth.SE]} SW={ch[hex_synth.SW]} "
                           f"W={ch[hex_synth.W_C]} NW={ch[hex_synth.NW]} "
                           f"NE={ch[hex_synth.NE]})")
                yield axis, slope, (axis, slope), comment
    return gen


HEADER_DOC = """\
Per-`(axis, slope)` ground lightmap for tiles carrying a way along
that axis, in place of the slope's `LightTexture` cell and coloured
like it with each climate's texture (`tools/threed/lightmap.py`).

  * `axis` in 0..2: 0=NS, 1=NE-SW, 2=NW-SE.
  * `slope` is the raw normalised `slope_t` value (base-4 per corner).

Slopes on which an edge the way crosses is not level have no cell:
the engine draws them as natural ground.

Sparsity: {n_entries} populated entries.
"""


if __name__ == "__main__":
    hex_synth.bake_pakset(
        script_path=Path(__file__).resolve(),
        asset_name="way_ground",
        obj_name="WayGround",
        header_doc=HEADER_DOC,
        render_cell=lambda axis, slope, geom: render_lightmap(
            slope, geom, hex_synth.way_partition(axis)),
        iter_entries=_iter_entries(),
        default_cols=12,
    )
