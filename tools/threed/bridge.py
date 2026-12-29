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

from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path

from . import jobs
from .bespoke import bake_atlas
from .building_kit import AMBIENT, rewrite_images
from .deck import Lie, Plan, Straight
from .hex_synth import HexGeom
from .old_sheets import REPO
from .piers import Abutment, Pier
from .render import HexCamera, Model, render
from .snow import snowed
from .square_diff import View
from .stonework import BLOCKS, Stone
from .viaduct import Part, Viaduct, put
from .way import HEX_OPPOSITE_EDGE
from .way_bake import WINTER, fitted, lower, shared
from .way_topology import StraightPath, slope_face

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
    ground, if it has images of its own.  `name` is the asset stem; the hex
    atlas is `<name>_hex.png`."""
    name: str
    span: Viaduct
    start: Viaduct
    ramp: Viaduct
    pillar: tuple[Part, ...] = ()
    high: Viaduct | None = None

    def on(self, kind: str) -> Viaduct:
        """What stands on a tile of `TILES`."""
        if kind == "pillar":
            return Viaduct(None, self.span.half_w, self.pillar)
        if kind == "span2":
            return self.high
        tile, (low, high) = getattr(self, kind.rstrip("2")), TILES[kind][0]
        return tile.climbing() if high > low else tile


def lie(kind: str, *piers: float) -> Lie:
    """How the tile lies, with the `piers` of a span, or the one under an end
    of the bridge."""
    lie = Lie(*TILES[kind], piers if kind in MIDDLE else (1.0,))
    return lie._replace(head=0.0) if kind == "pillar" else lie


def dressed(stone):
    """What the piers are of that carry a wall of `stone`."""
    return BLOCKS if stone.coursed else stone


def wall(along, across, post, stone, panels=None) -> tuple[Pier, Pier]:
    """What stands under a span, `along` and `across` either way: a wall,
    with `panels` if they are filled, between two pillars a little proud of
    it, `post` either way across and of dressed stone if it is of masonry."""
    at = across - post
    return (Pier((0.8 * along, at), stone,
                 panels=panels if panels and panels.of else None),
            Pier((along, post), dressed(stone), (-at, at)))


def arches(name: str, elevated: Viaduct,
           feet: Stone | None = None) -> Bridge:
    """The bridge of the way `elevated` on arches, an `Arcade` its first
    part: the end tiles are solid, and a high span stands on `feet`, of
    dressed stone unless told.  The pillars under it are three quarters as
    wide as the feet."""
    arcade, *edge = elevated.parts
    w, h, stone = elevated.half_w - 0.004, arcade.pier, arcade.stone
    deck = replace(elevated, parts=tuple(edge))
    span = deck.plus(arcade)
    end = deck.plus(Abutment(stone, arcade.panels))
    high = deck.plus(replace(arcade, feet=feet or dressed(stone)))
    return Bridge(name, span=span, high=high, start=end, ramp=end,
                  pillar=wall(h, w, 0.375 * arcade.leg, stone,
                              arcade.panels))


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
        m, plan = Model(), Plan(edges, lie(kind, 0.5))
        bridge.on(kind).paint_on(m, plan)
        return (snowed(m) if winter else m), plan

    m, plan = tile(kind)
    ends = {"span": (-1, 1), "span2": (-1, 1), "pillar": ()}.get(kind, (1,))
    height = plan.step * plan.lie.deck[1]
    for end in ends:
        beyond = end * plan.reach
        put(m, tile("span")[0].turned(0.0, (0.0, 0.0), plan.axis.world(
            2 * beyond, 0.0, 0.0)[:2]), lambda x, y: height,
            lambda p: end * (plan.axis.local(*p[:2])[0] - beyond))
    return m


# Two cells high, with `_ROOM` rows more under the tile than its cell has,
# for what stands on lower ground.
_ROOM = 32
_CAMERA = HexCamera(ambient=AMBIENT, anchor_y=HexGeom().mid_y - _ROOM, levels=2)
_TOP = HexGeom().w - _ROOM      # the first row of the cell


def _camera(edges, kind: str) -> HexCamera:
    low, high = TILES[kind][0]
    return replace(_CAMERA, slope=slope_face(edges[0], high - low)
                   if high > low else None)


COLUMNS = 9     # of the atlas
LAYERS = ("back", "front")


def hex_entries(bridge: Bridge) -> list[tuple[str, str, tuple, str]]:
    """`(dat key less its season, kind, edges, layer)` of every hex sheet
    entry, in atlas order: what only some tiers have comes last."""
    def back_front(kind, name, edges):
        return [(f"{layer.title()}{name}[{key}]", kind, way, layer)
                for key, way in edges.items() for layer in LAYERS]

    return [*back_front("span", "Image", AXES),
            *((f"backPillar[{key}]", "pillar", way, "back")
              for key, way in AXES.items()),
            *back_front("ramp", "Ramp", ENDS),
            *back_front("start", "Start", ENDS),
            *back_front("start2", "Start2", ENDS),
            *back_front("ramp2", "Ramp2", ENDS),
            *(back_front("span2", "Image2", AXES) if bridge.high else ())]


def _bake(dat: Path, bridge: Bridge, winter: bool) -> None:
    lines = []
    for season, suffix in enumerate(("", WINTER)[:1 + winter]):
        @cache
        def layers(edges, kind):
            tile, camera = _tile(bridge, edges, kind, season == 1), \
                _camera(edges, kind)
            return dict(zip(LAYERS, shared(_TOP + HexGeom().h, *(
                render(tile, camera, layer) for layer in LAYERS))))

        entries = hex_entries(bridge)
        cells, drops = zip(*(fitted(layers(edges, kind)[layer], _TOP)
                             for _, kind, edges, layer in entries))
        refs = bake_atlas(dat.with_name(f"{bridge.name}_hex{suffix}.png"),
                          cells, COLUMNS)
        lines += [f"{key}[{season}]={ref}{lower(drop)}"
                  for (key, *_), ref, drop in zip(entries, refs, drops)]
    rewrite_images(dat, {bridge.name: lines})


def bake(bridges, out_dir: Path, dat: str | None = None,
         winter: bool = True) -> None:
    """Write `<name>_hex.png` of each of `bridges`, and with `winter` the
    same under snow, `<name>_hex_winter.png`, and key them in `<name>.dat`,
    or in `dat`, whose object has that name in any case."""
    jobs.each(_bake, [(out_dir / (dat or f"{b.name}.dat"), b, winter)
                      for b in bridges])


# --- On pak128's grid ---------------------------------------------------------

# (`.dat` key less Back or Front, `TILES` kind, the way to the bridge): the
# straights and what pak128 drew of the ends along one of them.  Its pillars
# score low however alike: they run on behind the one above and the span,
# ours end there, and it stood them by the edge of the tile, some tiers' on
# it and some within, ours stand in the middle of a hex.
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
    bridge.on(kind).paint_on(m, Straight(StraightPath(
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
