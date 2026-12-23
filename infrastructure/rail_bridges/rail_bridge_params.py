"""Rail bridge tiers as `BridgeParams` instances.

Each tier's `scene.py` reduces to `make_tier(<TIER>)`; the parts and
the bake live in `tools/threed/bridge.py`.  The deck track of each
tier comes from the `RailParams` of the matching rail track tier, so
the bridge's track lines up with the standalone track that joins it.
`bridge_diff.py` lays the tiers over their pak128 cells.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tools.threed import bridge as br
from infrastructure.rail_tracks.rail_params import (
    RAIL_060, RAIL_080, RAIL_080B, RAIL_100, RAIL_120, RAIL_120B, RAIL_140,
    RAIL_160, RAIL_180, RAIL_200, RAIL_240, RAIL_280, RAIL_320, RAIL_400,
)

RAIL_BRIDGES_DIR = Path(__file__).resolve().parent


# rail_060 — timber trestle: a floor of sleepers from edge to edge on
# bents of bare posts, between low rails.
_TIMBER = (100, 78, 34)
_TRESTLE = br.Trestle(post_half=0.018, color=(148, 120, 68), pitch=0.5)
RAIL_060_BRIDGE = br.BridgeParams(
    name="rail_060_bridge",
    deck=br.Deck(half_w=0.18, bottom_z=-0.05, color=(80, 62, 26)),
    support=_TRESTLE,
    sides=(br.Railing(top_z=0.10, color=_TIMBER,
                      bars=((0.085, 0.10), (0.05, 0.062))),),
    track=br.DeckTrack(replace(RAIL_060, tie_half_w=0.18,
                               tie_colors=((140, 110, 64), (84, 66, 36)))),
    pillar=_TRESTLE,
)


# rail_280 — concrete trough: a slab between two solid walls at the
# deck edges, which draw in under the deck; the ballasted track inside,
# a wall pier across the deck.
_CONCRETE = (228, 228, 230)
_KEEL = ((0.42, -0.20), (0.45, -0.12), (0.48, -0.06), (0.5, 0.0))
_CONCRETE_DECK = br.Deck(half_w=0.46, bottom_z=-0.05, color=_CONCRETE)
RAIL_280_BRIDGE = br.BridgeParams(
    name="rail_280_bridge",
    deck=_CONCRETE_DECK,
    sides=(br.Shell(profile=_KEEL + ((0.5, 0.145),), thickness=0.06,
                    color=_CONCRETE),),
    track=br.DeckTrack(RAIL_280, bed_half_w=0.44),
    pillar=br.BoxPillar(half_side=0.30, along_aspect=0.26,
                        color=_CONCRETE),
)


# rail_320 — the trough's walls rise into a barrel section that leans in
# at the top, pierced by tall windows.
_BARREL = _KEEL + ((0.5, 0.38), (0.48, 0.44), (0.45, 0.49), (0.42, 0.54),
                   (0.38, 0.59), (0.33, 0.63), (0.28, 0.655))
_WINDOWS = (0.15, 0.52, 0.5)
RAIL_320_BRIDGE = br.BridgeParams(
    name="rail_320_bridge",
    deck=_CONCRETE_DECK,
    sides=(br.Shell(profile=_BARREL, thickness=0.06, color=_CONCRETE,
                    openings=(_WINDOWS,)),),
    track=br.DeckTrack(RAIL_320, bed_half_w=0.44),
    pillar=RAIL_280_BRIDGE.pillar,
)

# rail_400 — the barrel closed over the track, open between ribs at the
# crown.
RAIL_400_BRIDGE = br.BridgeParams(
    name="rail_400_bridge",
    deck=_CONCRETE_DECK,
    sides=(br.Shell(profile=_BARREL + ((0.17, 0.705), (0.09, 0.73),
                                       (0.0, 0.745)),
                    thickness=0.06, color=_CONCRETE,
                    openings=(_WINDOWS, (0.665, 0.745, 0.5))),),
    track=br.DeckTrack(RAIL_400, bed_half_w=0.44),
    pillar=RAIL_280_BRIDGE.pillar,
)


# rail_120 .. rail_180 — arch viaducts: a ballasted deck on masonry or
# concrete arches, a parapet along the deck edges.  The hex piers stand
# at the tile centres and the crowns at the tile edges, so two tiles'
# half arches make one span; the ground a step under the deck cuts
# them, the pier pillar standing on below (`bridge.TILES`).
_ARCH_DECK_BOTTOM = -0.04
_BLUE_STEEL = (48, 100, 137)
# Blocks of the masonry (`bridge.Emit.stone`), whose joints darken it.
_RUBBLE, _BRICK = (0.065, 0.05), (0.085, 0.045)


def _viaduct(name, rail, *, stone, ring, pier_half, parapet, block=None):
    # The deck is ballasted edge to edge; the track's bed thins out
    # over a deck in its shoulder colour.
    deck = br.Deck(half_w=0.5, bottom_z=_ARCH_DECK_BOTTOM,
                   color=stone, floor=rail.ballast_bands[1].color,
                   grain=rail.grain)
    return br.BridgeParams(
        name=name,
        deck=deck,
        support=br.Arch(spring_z=-0.33, crown_z=-0.08, pier_half=pier_half,
                        color=stone, ring_color=ring, block=block),
        sides=(parapet,),
        track=br.DeckTrack(rail, bed_half_w=0.44),
        pillar=br.BoxPillar(half_side=0.44, along_aspect=pier_half / 0.44,
                            color=stone, block=block),
    )


def _stone_parapet(post):
    return br.Parapet(top_z=0.10, post_top_z=0.12, post_color=post,
                      panel_color=_BLUE_STEEL)


RAIL_120_BRIDGE = _viaduct(
    "rail_120_bridge", RAIL_120, stone=(184, 170, 152), ring=(195, 193, 187),
    pier_half=0.125, parapet=_stone_parapet((195, 193, 187)),
    block=_RUBBLE)
RAIL_140_BRIDGE = _viaduct(
    "rail_140_bridge", RAIL_140, stone=(208, 176, 138), ring=(201, 195, 185),
    pier_half=0.125, parapet=_stone_parapet((201, 195, 185)),
    block=_BRICK)
RAIL_160_BRIDGE = _viaduct(
    "rail_160_bridge", RAIL_160, stone=(181, 181, 180), ring=(200, 200, 199),
    pier_half=0.125, parapet=_stone_parapet((200, 200, 199)))
# rail_180 — slim concrete: thin piers, a steel railing.
RAIL_180_BRIDGE = _viaduct(
    "rail_180_bridge", RAIL_180, stone=(211, 211, 200), ring=(211, 211, 200),
    pier_half=0.063,
    parapet=br.Railing(top_z=0.11, color=_BLUE_STEEL, bars=((0.095, 0.11),)))


# The steel tiers, narrow ones first: an open deck, the lattice girders
# under it (rail_060b, rail_080) or beside it (rail_080b), or trusses
# over it (rail_100, rail_120b).
_STEEL = (125, 182, 232)
_HALF_W = 0.2
_GIRDER = br.Truss(half_w=_HALF_W - 0.012, bottom_z=-0.035, top_z=0.13,
                   color=_STEEL, pitch=0.1, web_half=0.01, on_ramp=False)
_TRUSS = br.Truss(half_w=_HALF_W - 0.012, bottom_z=-0.04, top_z=0.35,
                  color=_STEEL, web="x", member=0.015, web_half=0.009, top_bracing=True,
                  on_ramp=False)


def _open_deck(name, rail, pillar, **parts):
    return br.BridgeParams(
        name=name, track=br.OpenDeck(_HALF_W, _STEEL, rail), pillar=pillar,
        **parts)


def _wall_pier(color, half_across=0.188, half_along=0.063, block=None):
    return br.BoxPillar(half_side=half_across,
                        along_aspect=half_along / half_across, color=color,
                        block=block)


# rail_060b / rail_080 — deck girder: the lattice under the deck edges.
_DECK_GIRDER = replace(_GIRDER, bottom_z=-0.165, top_z=-0.01,
                       force_layer="back")
RAIL_060B_BRIDGE = _open_deck(
    "rail_060b_bridge", RAIL_060, support=_DECK_GIRDER,
    pillar=br.TwinPillar(half_w=0.17, leg_half=0.05, color=_STEEL))
RAIL_080_BRIDGE = _open_deck(
    "rail_080_bridge", RAIL_080, support=_DECK_GIRDER,
    pillar=_wall_pier((168, 158, 140), block=_RUBBLE))

# rail_080b — through girder: a low lattice beside the deck.
RAIL_080B_BRIDGE = _open_deck(
    "rail_080b_bridge", RAIL_080B, sides=(_GIRDER,),
    pillar=_wall_pier((180, 181, 185)))

# rail_100 — through truss, one per tile.
RAIL_100_BRIDGE = _open_deck(
    "rail_100_bridge", RAIL_100, sides=(replace(_TRUSS, leaning="tile"),),
    pillar=_wall_pier((198, 171, 147), block=_RUBBLE))

# rail_120b — through truss running on over the whole bridge.
RAIL_120B_BRIDGE = _open_deck(
    "rail_120b_bridge", RAIL_120B, sides=(replace(_TRUSS, leaning="bridge"),),
    pillar=_wall_pier((179, 181, 185), half_across=0.094))

# rail_200 — a ballasted deck edge to edge between low lattice girders,
# on lattice legs.
RAIL_200_BRIDGE = br.BridgeParams(
    name="rail_200_bridge",
    deck=br.Deck(half_w=0.47, bottom_z=-0.05, color=_STEEL,
                 floor=RAIL_200.ballast_bands[1].color,
                 grain=RAIL_200.grain),
    sides=(replace(_GIRDER, half_w=0.485, on_ramp=True),),
    track=br.DeckTrack(RAIL_200, bed_half_w=0.44),
    pillar=br.TwinPillar(half_w=0.36, leg_half=0.14, color=_STEEL,
                         pitch=0.2, member=0.015),
)


# rail_240 — rail_200's deck and legs, higher girders and over them a
# frame of built-up lattice members.
RAIL_240_BRIDGE = replace(
    RAIL_200_BRIDGE,
    name="rail_240_bridge",
    sides=(replace(RAIL_200_BRIDGE.sides[0], top_z=0.18),
           br.Portals(half_w=0.485, foot_z=0.18, top_z=0.69, depth=0.15,
                      color=_STEEL)),
    track=br.DeckTrack(RAIL_240, bed_half_w=0.44),
)


TIERS = (
    RAIL_060_BRIDGE, RAIL_060B_BRIDGE, RAIL_080_BRIDGE, RAIL_080B_BRIDGE,
    RAIL_100_BRIDGE, RAIL_120_BRIDGE, RAIL_120B_BRIDGE, RAIL_140_BRIDGE,
    RAIL_160_BRIDGE, RAIL_180_BRIDGE, RAIL_200_BRIDGE, RAIL_240_BRIDGE,
    RAIL_280_BRIDGE, RAIL_320_BRIDGE, RAIL_400_BRIDGE,
)


def make_tier(params: br.BridgeParams):
    """`bake_pakset()` for one tier: writes `<name>_hex.png` next to
    the tier's `.dat`.  A tier's `scene.py` is::

        from infrastructure.rail_bridges.rail_bridge_params import (
            RAIL_080_BRIDGE, make_tier)
        bake_pakset = make_tier(RAIL_080_BRIDGE)
        if __name__ == "__main__":
            bake_pakset()
    """
    def bake_pakset() -> None:
        br.bake_pakset(params, RAIL_BRIDGES_DIR)

    return bake_pakset
