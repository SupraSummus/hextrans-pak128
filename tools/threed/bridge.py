"""Bridges: a `viaduct.Viaduct` for each tile the engine draws.

A bridge (`Bridge`) says what stands on a span, on the start of one, on a
ramp and at a pillar, each a deck with its parts, so it is built of what the
elevated ways are; `arches` makes the bridge that belongs to an elevated way
on arches.  This module lays them on the tiles and bakes every image of
`descriptor/writer/bridge_writer.cc`: spans and pillars on the 3 hex way
axes, ramps and starts, one and two steps high, on the 6 hex edges.

Model z=0 is the plane the engine draws the image on, the ground of a way at
the bridge's height.  The deck of every tier lies on it mid-span, so a
bridge upgraded to another tier doesn't tilt, and the way on the deck stands
as high as the same way on the ground, so a ramp meets the way beside it.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from . import viaduct as vd
from .bespoke import bake_atlas
from .building_kit import AMBIENT, rewrite_images
from .hex_synth import HexGeom
from .livery import render_owned
from .old_sheets import REPO
from .render import HexCamera, Model
from .snow import snowed
from .solids import steady
from .square_diff import View
from .stonework import BLOCKS
from .way import HEX_OPPOSITE_EDGE
from .way_bake import WINTER
from .way_topology import StraightPath

# --- Tiles --------------------------------------------------------------------

# The deck and the ground at the landward and the bridge end of every tile
# the engine draws.  A span is drawn at the bridge's height, at least a step
# over the ground; a ramp on the flat tile it climbs from, one step (ramp2:
# two); a start at the high side of the slope it stands on, one step high
# (start2: two) at the bridge edge; and under a span the engine stacks one
# pillar image per step of height, the top one a step below the span
# (`builder/brueckenbauer.cc`).
TILES = {
    "span":   ((0, 0), (-1, -1)),
    "span2":  ((0, 0), (-2, -2)),
    "ramp":   ((0, 1), (0, 0)),
    "ramp2":  ((0, 2), (0, 0)),
    "start":  ((0, 0), (0, -1)),
    "start2": ((0, 0), (0, -2)),
    "pillar": ((1, 1), (0, 0)),
}

MIDDLE = ("span", "span2", "pillar")    # between the ends of the bridge


@dataclass(frozen=True)
class Bridge:
    """What a bridge tier has on each tile, and what stands under a span on
    the ground, `pillar`.  `high` is a span two steps and more over the
    ground, if it has images of its own.  Only a bridge with images of ramps
    two steps high (`ramp2`) climbs that far from flat ground.  `name` is the
    asset stem; the hex atlas is `<name>_hex.png`."""
    name: str
    span: vd.Viaduct
    start: vd.Viaduct
    ramp: vd.Viaduct
    pillar: tuple[vd.Part, ...] = ()
    high: vd.Viaduct | None = None
    ramp2: bool = False

    def on(self, kind: str) -> vd.Viaduct:
        """What stands on a tile of `TILES`."""
        if kind == "pillar":
            return vd.Viaduct(None, self.span.half_w, self.pillar)
        return self.high if kind == "span2" else \
            getattr(self, kind.rstrip("2"))


def lie(kind: str, *piers: float) -> vd.Lie:
    """How the tile lies, with the `piers` of a span, or the one under an end
    of the bridge."""
    lie = vd.Lie(*TILES[kind], piers if kind in MIDDLE else (1.0,))
    return lie._replace(head=0.0) if kind == "pillar" else lie


def arches(name: str, elevated: vd.Viaduct, ramp2: bool = False) -> Bridge:
    """The bridge of the way `elevated` on arches, an `Arcade` its first
    part: the end tiles are solid."""
    arcade, *edge = elevated.parts
    w, h, stone = elevated.half_w - 0.004, arcade.pier, arcade.stone
    deck = replace(elevated, parts=tuple(edge))
    span, end = deck.plus(arcade), deck.plus(vd.Abutment(w, stone))
    # A wall between two pillars, a little proud of it.
    pillar = (vd.Pier((0.8 * h, 0.75 * w), stone),
              vd.Pier((h, w / 4), BLOCKS, (-0.75 * w, 0.75 * w))) \
        if stone.h else (vd.Pier((h, w), stone),)
    return Bridge(name, span=span, high=span, start=end, ramp=end,
                  pillar=pillar, ramp2=ramp2)


# --- On the hexes -------------------------------------------------------------

# The edges of a tile from the land to the bridge, by the `.dat` key of an
# axis and of the bridge edge of an end tile.
AXES = {"s_n": ("S", "N"), "sw_ne": ("SW", "NE"), "se_nw": ("SE", "NW")}
ENDS = {edge.lower(): (HEX_OPPOSITE_EDGE[edge], edge)
        for edge in ("N", "S", "NE", "SE", "SW", "NW")}


def _tile(bridge: Bridge, edges, kind: str, winter: bool) -> Model:
    """The tile, under snow in `winter`, and the spans it goes on to from
    its edges.  They are cut off with the rest of what leaves the
    tile, but the light and the edges at the seam are those of one
    bridge."""
    def tile(kind):
        m, plan = Model(), vd.Plan(edges, lie(kind, 0.5))
        bridge.on(kind).paint_on(m, plan)
        return (snowed(m) if winter else m), plan

    m, plan = tile(kind)
    ends = {"span": (-1, 1), "span2": (-1, 1), "pillar": ()}.get(kind, (1,))
    height = plan.step * plan.lie.deck[1]
    for end in ends:
        beyond = end * plan.reach
        vd.put(m, tile("span")[0].turned(0.0, (0.0, 0.0), plan.axis.world(
            2 * beyond, 0.0, 0.0)[:2]), lambda x, y: height,
            lambda p: end * (plan.axis.local(*p[:2])[0] - beyond))
    return steady(m)


def render_tile(bridge: Bridge, edges, kind: str, layer: str,
                winter: bool = False) -> tuple[np.ndarray, int]:
    """A layer of the `TILES` tile `kind` between two `edges`: its cell, and
    how many pixels lower the engine is to draw it (`_cell`)."""
    return _cell(render_owned(_tile(bridge, edges, kind, winter), _CAMERA,
                              layer))


# Two cells high, with `_ROOM` rows more under the tile than its cell has,
# for what stands on lower ground.
_ROOM = 32
_CAMERA = HexCamera(ambient=AMBIENT, anchor_y=HexGeom().mid_y - _ROOM, levels=2)


def _cell(image: np.ndarray) -> tuple[np.ndarray, int]:
    """The cell of `image`, a render through `_CAMERA`, moved down as far
    as what it shows reaches under the tile, or up as far as it is too
    high for the cell, and by how much."""
    h = HexGeom().h
    rows = np.flatnonzero(image[..., 3].any(axis=1))
    if not len(rows):
        return image[-h:], 0
    top = len(image) - _ROOM - h
    drop = max(0, rows[-1] + 1 - h - top) or min(0, rows[0] - top)
    cell = image[top + drop:][:h]
    assert cell[..., 3].any(axis=1).sum() == len(rows), \
        "higher than a cell"
    return cell, drop


COLUMNS = 9     # of the atlas


def hex_entries(bridge: Bridge) -> list[tuple[str, str, tuple, str]]:
    """`(dat key less its season, kind, edges, layer)` of every hex sheet
    entry, in atlas order: what only some tiers have comes last."""
    def back_front(kind, name, edges):
        return [(f"{layer}{name}[{key}]", kind, way, layer.lower())
                for key, way in edges.items() for layer in ("Back", "Front")]

    return [*back_front("span", "Image", AXES),
            *((f"backPillar[{key}]", "pillar", way, "back")
              for key, way in AXES.items()),
            *back_front("ramp", "Ramp", ENDS),
            *back_front("start", "Start", ENDS),
            *back_front("start2", "Start2", ENDS),
            *(back_front("ramp2", "Ramp2", ENDS) if bridge.ramp2 else ()),
            *(back_front("span2", "Image2", AXES) if bridge.high else ())]


def _bake(bridge: Bridge, out_dir: Path, winter: bool) -> list[str]:
    lines = []
    for season, suffix in enumerate(("", WINTER)[:1 + winter]):
        entries, stem = [], f"{bridge.name}_hex{suffix}"
        for i, (key, kind, edges, layer) in enumerate(hex_entries(bridge)):
            cell, drop = render_tile(bridge, edges, kind, layer, season == 1)
            key += f"[{season}]"
            entries.append((key, lambda cell=cell: cell))
            lines.append(f"{key}={stem}.{i // COLUMNS}.{i % COLUMNS}"
                         + (f",0,{drop}" if drop else ""))
        bake_atlas(out_png=out_dir / f"{stem}.png", entries=entries,
                   cols_per_row=COLUMNS)
    return lines


def bake(bridges, out_dir: Path, dat: str | None = None,
         winter: bool = True) -> None:
    """Write `<name>_hex.png` of each of `bridges`, and with `winter` the
    same under snow, `<name>_hex_winter.png`, and key them in `<name>.dat`,
    or in `dat`, whose object has that name in any case."""
    with ProcessPoolExecutor() as pool:
        for b, job in [(b, pool.submit(_bake, b, out_dir, winter))
                       for b in bridges]:
            rewrite_images(out_dir / (dat or f"{b.name}.dat"),
                           {b.name: job.result()})


# --- On pak128's grid ---------------------------------------------------------

# (`.dat` key less Back or Front, `TILES` kind, the way to the bridge): the
# straights and what pak128 drew of the ends along one of them.
SQUARE_TILES = (
    ("image[ns]", "span", (0, 1)), ("image[ew]", "span", (1, 0)),
    ("image2[ns]", "span2", (0, 1)), ("image2[ew]", "span2", (1, 0)),
    ("ramp[n]", "ramp", (0, 1)), ("ramp[s]", "ramp", (0, -1)),
    ("start[n]", "start", (0, 1)), ("start[s]", "start", (0, -1)),
    ("start2[n]", "start2", (0, 1)), ("pillar[s]", "pillar", (0, 1)))


def _square_tile(bridge: Bridge, kind: str, along) -> Model:
    x, y = along
    cap = (y, -x)
    m = Model()
    # Its piers stand on the tile's edge.
    bridge.on(kind).paint_on(m, vd.Straight(StraightPath(
        (-x / 2, -y / 2), (x / 2, y / 2), cap, cap),
        lie(kind, 0.0) if kind == "pillar" else lie(kind, 0.0, 1.0)))
    return m


def square_views(bridges, root: Path, dat: str | None = None) -> list[View]:
    """What `square_diff` compares of `bridges`, each in its own `.dat` or
    all in `dat`."""
    return [View(f"{root.relative_to(REPO)}/{dat or b.name + '.dat'}/{b.name}",
                 partial(_square_tile, b, kind, along), 0, 1, key=key)
            for b in bridges for key, kind, along in SQUARE_TILES
            if (b.pillar or kind != "pillar") and (b.high or kind != "span2")]
