"""The fifteen rail bridges: the track of the tier each is named for
(`rail_params.py`) on a bridge (`tools/threed/bridge.py`), of the parts of the
elevated tracks (`hex_rail_elevated/scene.py`) wherever pak128 drew them so.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

from infrastructure.rail_elevated.hex_rail_elevated.scene import (
    GIRDER, PARAPET, STEEL, TIERS as ELEVATED, TILE_TRUSS, TRUSS, open_deck)
from infrastructure.rail_tracks import rail_params as rp
from tools.threed import bridge as br
from tools.threed.girders import Logs, Slab
from tools.threed.parapets import TIMBER, timber_fence
from tools.threed.piers import Knees, Pier, Stilts, Towers, Trestle
from tools.threed.stonework import BRICK, CONCRETE, DARK_CONCRETE, RUBBLE
from tools.threed.viaduct import Viaduct

ROOT = Path(__file__).resolve().parents[1]


def timber(params, half_w=0.165):
    """The bare rails on a floor of logs between low rails, on bents of
    bare posts."""
    depth, bents = 0.08, Trestle(n_posts=4)
    deck = Viaduct(rp.RailCrossSection(replace(
        params, ballast_bands=(), n_ties=0)), half_w, (
            Logs(depth, TIMBER, pitch=1 / 16,
                 track_half=params.rail_gauge_half + 0.03),
            timber_fence(depth)))
    end = deck.plus(bents)
    return br.Bridge(params.name.replace("tracks", "bridge"), span=deck,
                     start=end, ramp=end, pillar=(bents,))


def steel(name, params, girder, piers, start=None, ramp=(), high=None):
    """An open deck with a `girder` on the spans and, as `start` if that is
    another, on the first tile, or `high` on a high one; a ramp stands on
    stilts."""
    deck = open_deck(params)
    return br.Bridge(
        name, span=deck.plus(girder),
        start=deck.plus(start or girder, *piers),
        ramp=deck.plus(Stilts(STEEL), *ramp, *piers), pillar=piers,
        high=high and deck.plus(high))


def pier(stone, across=0.1875):
    return Pier((0.0625, across), stone),


def concrete(speed):
    """The trough or the tube of the elevated track, on wall piers."""
    tier = ELEVATED[f"rail_{speed}_elevated"]
    trough, *tube, _ = tier.parts
    pier = Pier((0.11, 0.30), CONCRETE, cut=0.04)
    deck = replace(tier, parts=(Slab(0.05, CONCRETE.colour),))
    end = deck.plus(replace(trough, stands=True), *tube, pier)
    return br.Bridge(f"rail_{speed}_bridge", span=deck.plus(trough, *tube),
                     start=end, ramp=end, pillar=(pier,))


def frames(speed, *more, hangs=True):
    """The deck of the elevated track between lattice girders, on legs of
    lattice at its ends and, unless it `hangs` between them, on every tile."""
    tier = ELEVATED[f"rail_{speed}_elevated"]
    legs = Towers(0.355, 0.13, STEEL, pitch=0.3, member=0.014)
    deck = replace(tier, parts=(Slab(0.03, STEEL), *more))
    end = deck.plus(legs)
    return br.Bridge(f"rail_{speed}_bridge", span=deck if hangs else end,
                     start=end, ramp=end, pillar=(legs,))


DEEP_GIRDER = replace(GIRDER, bottom=-0.35, pitch=0.25, web="x", full=(1, -1))
SIDE_GIRDER = replace(GIRDER, bottom=-0.04, top=0.13, tied=False)

BRIDGES = (
    timber(rp.RAIL_060),
    steel("rail_060b_bridge", rp.RAIL_060, GIRDER,
          (Towers(0.125, 0.06, STEEL, apart=0.5),)),
    steel("rail_080_bridge", rp.RAIL_080, GIRDER, pier(RUBBLE),
          high=DEEP_GIRDER),
    steel("rail_080b_bridge", rp.RAIL_080B, SIDE_GIRDER, pier(DARK_CONCRETE)),
    steel("rail_100_bridge", rp.RAIL_100, TILE_TRUSS,
          br.wall(0.0625, 0.1875, BRICK)),
    # One truss from end to end, the bar that leans up to it on the ramp.
    steel("rail_120b_bridge", rp.RAIL_120B, TRUSS, pier(DARK_CONCRETE, 0.09375),
          start=replace(TRUSS, full=(1, None)),
          ramp=(replace(TRUSS, full=(-1, None), braced=False,
                        tied=True),)),
    *(br.arches(f"rail_{v}_bridge", ELEVATED[f"rail_{v}_elevated"])
      for v in (120, 140, 160, 180)),
    frames(200, replace(PARAPET, top=0.13), Knees(0.3, 0.4, STEEL),
           hangs=False),
    frames(240, *ELEVATED["rail_240_elevated"].parts[-2:]),
    *map(concrete, (280, 320, 400)),
)

square_views = partial(br.square_views, BRIDGES, ROOT)


if __name__ == "__main__":
    br.bake(BRIDGES, ROOT)
