#!/usr/bin/env python3
"""Bake the hex pakset's fence deliverable from `render.py`.

Emits `fences.{png,dat}` -- `Obj=ground / Name=Fence`, 6 cells: one per
back edge for natural ground, then the same 3 for artificial ground.
Replaces the square-era Fabio Gonella deliverable of the same name
(3 natural + 3 building cells for the two square back walls) and keeps
its filename; engine consumption is in `display_boden`,
`ground_desc_t::fences->get_image(typ)`.

Re-running this script should produce a byte-identical diff against
the committed PNG/.dat (`tools/bake_all.py`, checked by `lint.yml`).
"""

from __future__ import annotations

from pathlib import Path

from tools.threed import hex_synth
from . import render
from .render import EDGE_NAMES, WALL_COUNT


def _encoding_table() -> str:
    rows = [f"  {'edge':<5} {'natural':<8} artificial"]
    for wall in range(WALL_COUNT):
        rows.append(f"  {EDGE_NAMES[wall]:<5} {wall:<8} {wall + WALL_COUNT}")
    return "\n".join(rows)


HEADER_DOC = """\
Fence sprites for the tile's three north-side edges (the engine's
back-wall slots).  The engine puts a fence on an edge when the
neighbour behind a level edge lies lower and the tile shows no cliff
face, and draws one cell per fenced edge, as it draws cliff faces:
`Image[edge]` for natural ground, or `Image[edge + {count}]` for
artificial ground (a building foundation or an artificial slope):

{table}

The cell is the flat tile; the engine lifts it by its edge's height.
The three edges of a tile can be level at different heights.
A fence stands on its edge line and is
drawn before the tile's ground, so the cell keeps everything on or
below the edge line empty and starts one pixel above it.

Natural ground gets a one-pixel dark-olive line along the edge,
artificial ground a low brown wooden fence (posts at {posts} equal
steps along each edge, two rails).  Colours, height and rail layout
follow the legacy Fabio Gonella fences this descriptor replaces.
""".format(table=_encoding_table(), count=WALL_COUNT,
           posts=render.ARTIFICIAL.posts)


def _fence_entries(geom):
    """`iter_entries` for fence: yield `(index, 0, (wall, artificial), ...)`.

    Natural cells first, then artificial, so the atlas row is the
    flavor and the column is the edge.
    """
    for artificial in (False, True):
        for wall in range(WALL_COUNT):
            index = wall + (WALL_COUNT if artificial else 0)
            flavor = "artificial" if artificial else "natural"
            yield index, 0, (wall, artificial), \
                  f"{flavor} {EDGE_NAMES[wall]}"


if __name__ == "__main__":
    hex_synth.bake_pakset(
        script_path=Path(__file__).resolve(),
        asset_name="fences",
        obj_name="Fence",
        copyright="Fabio Gonella & hextrans",
        header_doc=HEADER_DOC,
        render_cell=render.render_fence,
        iter_entries=_fence_entries,
        default_cols=WALL_COUNT,  # one row per flavor
    )
