"""Rail bridge tiers as `BridgeParams` instances.

Each tier's `scene.py` reduces to `make_tier(<TIER>)`; the parts and
the bake live in `tools/threed/bridge.py`.  The deck track of each
tier comes from the `RailParams` of the matching rail track tier, so
the bridge's track lines up with the standalone track that joins it.
`tools/threed/square_diff.py` lays the tiers over their pak128 cells.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

from tools.threed import bridge as br
from tools.threed import road_bridge as rb
from tools.threed import viaduct as vd
from tools.threed.stonework import BRICK, CONCRETE, RUBBLE
from infrastructure.rail_elevated.hex_rail_elevated.scene import (
    FRAME_TOP, PARAPET, STEEL, TIERS as ELEVATED)
from infrastructure.rail_tracks.rail_params import (
    RAIL_060, RAIL_080, RAIL_080B, RAIL_100, RAIL_120B)

RAIL_BRIDGES_DIR = Path(__file__).resolve().parent


# rail_060 — timber trestle: a floor of sleepers from edge to edge on
# bents of bare posts, between low rails.
_TIMBER = (100, 78, 34)
RAIL_060_BRIDGE = br.BridgeParams(
    name="rail_060_bridge",
    deck=br.Deck(half_w=0.18, bottom_z=-0.05, color=(80, 62, 26)),
    support=br.Trestle(n_posts=4),
    sides=(br.Railing(top_z=0.10, color=_TIMBER,
                      bars=((0.085, 0.10), (0.05, 0.062))),),
    track=br.DeckTrack(replace(RAIL_060, tie_half_w=0.18,
                               tie_colors=((140, 110, 64), (84, 66, 36)))),
    pillar=br.Trestle(n_posts=4),
)


# rail_280 .. rail_400: the trough and the tubes of the elevated tracks,
# on wall piers.
def _concrete(speed):
    tier = ELEVATED[f"rail_{speed}_elevated"]
    pier = br.BoxPillar(0.30, 0.08, CONCRETE)
    return br.BridgeParams(
        name=f"rail_{speed}_bridge",
        ends=(pier,), pillar=pier,
        track=rb.RoadDeck(
            vd.Viaduct(tier.way, tier.half_w,
                       (vd.Slab(0.05, CONCRETE.colour),), floor=tier.floor),
            shell=tier.parts[0]))


RAIL_280_BRIDGE, RAIL_320_BRIDGE, RAIL_400_BRIDGE = map(
    _concrete, (280, 320, 400))


# rail_120 .. rail_180 stand on the arches of the elevated track of the
# same speed.
RAIL_120_BRIDGE, RAIL_140_BRIDGE, RAIL_160_BRIDGE, RAIL_180_BRIDGE = (
    rb.arches(f"rail_{v}_bridge", ELEVATED[f"rail_{v}_elevated"])
    for v in (120, 140, 160, 180))


# The steel tiers, narrow ones first: an open deck, the lattice girders
# under it (rail_060b, rail_080) or beside it (rail_080b), or trusses
# over it (rail_100, rail_120b).
_HALF_W = 0.2
_GIRDER = br.Truss(half_w=_HALF_W - 0.012, bottom_z=-0.035, top_z=0.13,
                   color=STEEL, pitch=0.1, web_half=0.01, on_ramp=False)
_TRUSS = br.Truss(half_w=_HALF_W - 0.012, bottom_z=-0.04, top_z=0.35,
                  color=STEEL, web="x", member=0.015, web_half=0.009,
                  bracing="x", on_ramp=False)


def _open_deck(name, rail, pillar, **parts):
    return br.BridgeParams(
        name=name, track=br.OpenDeck(_HALF_W, STEEL, rail), pillar=pillar,
        ends=(pillar,), **parts)


def _wall_pier(stone, half_across=0.188, half_along=0.063):
    return br.BoxPillar(half_across, half_along, stone)


# rail_060b / rail_080 — deck girder: the lattice under the deck edges.
_DECK_GIRDER = replace(_GIRDER, bottom_z=-0.01, top_z=-0.165,
                       bracing="ends", force_layer="back")
RAIL_060B_BRIDGE = _open_deck(
    "rail_060b_bridge", RAIL_060, support=_DECK_GIRDER,
    pillar=br.TwinPillar(half_w=0.17, leg_half=0.05, color=STEEL))
RAIL_080_BRIDGE = _open_deck(
    "rail_080_bridge", RAIL_080, support=_DECK_GIRDER, high=True,
    high_support=replace(_DECK_GIRDER, top_z=-0.235, pitch=0.25, web="x",
                         leaning="tile"),
    pillar=_wall_pier(RUBBLE))

# rail_080b — through girder: a low lattice beside the deck.
RAIL_080B_BRIDGE = _open_deck(
    "rail_080b_bridge", RAIL_080B, sides=(_GIRDER,),
    pillar=_wall_pier(CONCRETE))

# rail_100 — through truss, one per tile.
RAIL_100_BRIDGE = _open_deck(
    "rail_100_bridge", RAIL_100, sides=(replace(_TRUSS, leaning="tile"),),
    pillar=_wall_pier(BRICK))

# rail_120b — through truss running on over the whole bridge.
RAIL_120B_BRIDGE = _open_deck(
    "rail_120b_bridge", RAIL_120B, sides=(replace(_TRUSS, leaning="bridge"),),
    pillar=_wall_pier(CONCRETE, half_across=0.094))

# rail_200 and rail_240: the decks of the elevated tracks between lattice
# girders, with struts to legs of lattice, and over the 240 a frame of
# built-up members.
_LATTICE_LEGS = br.TwinPillar(half_w=0.355, leg_half=0.13, color=STEEL,
                              pitch=0.2, member=0.014)


def _girders(name, tier, top_z, *, span=(), **parts):
    return br.BridgeParams(
        name=name, ends=(_LATTICE_LEGS,), pillar=_LATTICE_LEGS,
        track=rb.RoadDeck(
            vd.Viaduct(tier.way, tier.half_w,
                       (vd.Slab(0.03, STEEL), replace(PARAPET, top=top_z)),
                       floor=tier.floor),
            span=span), **parts)


RAIL_200_BRIDGE = _girders(
    "rail_200_bridge", ELEVATED["rail_200_elevated"], 0.13,
    span=(vd.Knees(0.3, 0.26, STEEL),))
RAIL_240_BRIDGE = _girders(
    "rail_240_bridge", ELEVATED["rail_240_elevated"], 0.18,
    sides=(br.Portals(half_w=0.485, foot_z=0.18, top_z=FRAME_TOP, depth=0.15,
                      color=STEEL),))


TIERS = (
    RAIL_060_BRIDGE, RAIL_060B_BRIDGE, RAIL_080_BRIDGE, RAIL_080B_BRIDGE,
    RAIL_100_BRIDGE, RAIL_120_BRIDGE, RAIL_120B_BRIDGE, RAIL_140_BRIDGE,
    RAIL_160_BRIDGE, RAIL_180_BRIDGE, RAIL_200_BRIDGE, RAIL_240_BRIDGE,
    RAIL_280_BRIDGE, RAIL_320_BRIDGE, RAIL_400_BRIDGE,
)


def make_tier(params: br.BridgeParams):
    """`bake_pakset()` for one tier, which writes `<name>_hex.png` next to
    the tier's `.dat`, and its `square_views()`.  A tier's `scene.py` is::

        from infrastructure.rail_bridges.rail_bridge_params import (
            RAIL_080_BRIDGE, make_tier)
        bake_pakset, square_views = make_tier(RAIL_080_BRIDGE)
        if __name__ == "__main__":
            bake_pakset()
    """
    def bake_pakset() -> None:
        br.bake_pakset(params, RAIL_BRIDGES_DIR)

    return bake_pakset, partial(br.square_views, (params,), RAIL_BRIDGES_DIR)
