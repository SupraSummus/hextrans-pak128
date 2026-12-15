"""Rail bridge tiers as `BridgeParams` instances.

Each tier's `scene.py` reduces to `make_tier(<TIER>)`; the parts and
the bake live in `tools/threed/bridge.py`.  The deck track of each
tier comes from the `RailParams` of the matching rail track tier, so
the bridge's track lines up with the standalone track that joins it.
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


# rail_060 — timber trestle: open-tie deck on timber posts, post-and-
# rail fence; the pillar is the same bents.  First-pass values set against pak128
# cells by eye before `measure_bridge` existed (TODO.md, "rail_060_bridge
# remaining sheet calibration").
_TIMBER_DARK = (90, 65, 40)
_TIMBER_MID = (130, 95, 60)
_TIMBER_LIGHT = (170, 135, 90)
_TRESTLE = br.Trestle(post_half=0.016, color=_TIMBER_DARK,
                      brace_color=_TIMBER_MID)
RAIL_060_BRIDGE = br.BridgeParams(
    name="rail_060_bridge",
    # Wide enough to host the track's cross-ties.
    deck=br.Deck(half_w=max(0.20, RAIL_060.tie_half_w + 0.04),
                 bottom_z=-0.03, color=_TIMBER_MID),
    support=_TRESTLE,
    sides=(br.Railing(n_posts=10, top_z=0.11, color=_TIMBER_LIGHT),),
    track=br.DeckTrack(RAIL_060),
    pillar=_TRESTLE,
)


# rail_280 — concrete trough: a slab between two solid walls at the
# deck edges, the ballasted track inside, a wall pier across the deck.
# Walls and pier from `measure_bridge` (pier box) and the cell corners
# of the NS segment (wall top 0.14, foot -0.04); the colour renders the
# walls' shaded side and top to the pak128 pixels.
_CONCRETE = (228, 228, 230)
_TROUGH_WALL = 0.05
RAIL_280_BRIDGE = br.BridgeParams(
    name="rail_280_bridge",
    deck=br.Deck(half_w=0.5, bottom_z=-0.04, color=_CONCRETE),
    sides=(br.Wall(half_w=0.5, thickness=_TROUGH_WALL, bottom_z=-0.04,
                   top_z=0.14, color=_CONCRETE),),
    track=br.DeckTrack(RAIL_280, bed_half_w=0.5 - _TROUGH_WALL),
    pillar=br.BoxPillar(half_side=0.30, along_aspect=0.26,
                        color=_CONCRETE),
)


# rail_320 — the trough's walls rise into a barrel section, bellied out
# over the deck edge and leaning in at the top, pierced by tall windows.
_BARREL_SIDE = ((0.42, -0.07), (0.49, 0.0), (0.50, 0.13), (0.48, 0.27),
                (0.43, 0.38), (0.35, 0.45))
RAIL_320_BRIDGE = br.BridgeParams(
    name="rail_320_bridge",
    deck=br.Deck(half_w=0.46, bottom_z=-0.04, color=_CONCRETE),
    sides=(br.Shell(profile=_BARREL_SIDE, thickness=_TROUGH_WALL,
                    color=_CONCRETE, openings=((0.32, 0.86, 0.5),)),),
    track=br.DeckTrack(RAIL_320, bed_half_w=0.5 - _TROUGH_WALL),
    pillar=RAIL_280_BRIDGE.pillar,
)

# rail_400 — the barrel closed over the track: the sides run on into
# ribs that meet over the axis, open between the ribs at the crown.
_BARREL_VAULT = _BARREL_SIDE + ((0.25, 0.48), (0.13, 0.50), (0.0, 0.505))
RAIL_400_BRIDGE = br.BridgeParams(
    name="rail_400_bridge",
    deck=RAIL_320_BRIDGE.deck,
    sides=(br.Shell(profile=_BARREL_VAULT, thickness=_TROUGH_WALL,
                    color=_CONCRETE,
                    openings=((0.22, 0.60, 0.5), (0.68, 1.0, 0.75))),),
    track=br.DeckTrack(RAIL_400, bed_half_w=0.5 - _TROUGH_WALL),
    pillar=RAIL_280_BRIDGE.pillar,
)


# rail_120 .. rail_180 — arch viaducts: a ballasted deck on masonry or
# concrete arches, a parapet along the deck edges.  The hex piers stand
# at the tile centres and the crowns at the tile edges, so two tiles'
# half arches make one span; the ground a step under the deck cuts
# them, the pier pillar standing on below (`bridge.TILES`).
# Parapet heights from the FrontImage cells (panel 0.10, posts 0.12),
# piers from `measure_bridge`, colours its south-face model colours.
_ARCH_DECK_BOTTOM = -0.04
_BLUE_STEEL = (48, 100, 137)


def _viaduct(name, rail, *, stone, ring, pier_half, parapet):
    # The deck is ballasted edge to edge; the track's bed thins out
    # over a deck in its shoulder colour.
    deck = br.Deck(half_w=0.5, bottom_z=_ARCH_DECK_BOTTOM,
                   color=rail.ballast_bands[1].color)
    return br.BridgeParams(
        name=name,
        deck=deck,
        support=br.Arch(spring_z=-0.33, crown_z=-0.08, pier_half=pier_half,
                        color=stone, ring_color=ring),
        sides=(parapet,),
        track=br.DeckTrack(rail, bed_half_w=0.44),
        pillar=br.BoxPillar(half_side=0.44, along_aspect=pier_half / 0.44, color=stone),
    )


def _stone_parapet(post):
    return br.Parapet(top_z=0.10, post_top_z=0.12, post_color=post,
                      panel_color=_BLUE_STEEL)


RAIL_120_BRIDGE = _viaduct(
    "rail_120_bridge", RAIL_120, stone=(159, 147, 135), ring=(195, 193, 187),
    pier_half=0.125, parapet=_stone_parapet((195, 193, 187)))
RAIL_140_BRIDGE = _viaduct(
    "rail_140_bridge", RAIL_140, stone=(179, 159, 139), ring=(201, 195, 185),
    pier_half=0.125, parapet=_stone_parapet((201, 195, 185)))
RAIL_160_BRIDGE = _viaduct(
    "rail_160_bridge", RAIL_160, stone=(181, 181, 180), ring=(200, 200, 199),
    pier_half=0.125, parapet=_stone_parapet((200, 200, 199)))
# rail_180 — slim concrete: thin piers, a steel railing.
RAIL_180_BRIDGE = _viaduct(
    "rail_180_bridge", RAIL_180, stone=(211, 211, 200), ring=(211, 211, 200),
    pier_half=0.063,
    parapet=br.Railing(n_posts=8, top_z=0.10, color=(101, 151, 193)))


# The steel tiers: an open-tie deck on a steel plate between lattice
# girders, under the deck (rail_060b, rail_080) or beside it (rail_080b
# and up), or trusses over it (rail_100, rail_120b).  Heights from the
# cells' top and bottom rows on the girder planes, colours and piers
# from `measure_bridge`.
_STEEL = (101, 151, 193)
_STEEL_DARK = (76, 125, 165)
_STEEL_DECK = br.Deck(half_w=0.22, bottom_z=-0.03, color=_STEEL_DARK)


def _wall_pier(color, half_across=0.188, half_along=0.063):
    return br.BoxPillar(half_side=half_across,
                        along_aspect=half_along / half_across, color=color)


# rail_060b / rail_080 — deck girder: the lattice under the deck edges.
_DECK_GIRDER = br.Truss(half_w=0.20, bottom_z=-0.17, top_z=-0.03,
                        color=_STEEL, pitch=0.14, force_layer="back")
RAIL_060B_BRIDGE = br.BridgeParams(
    name="rail_060b_bridge", deck=_STEEL_DECK, support=_DECK_GIRDER,
    sides=(), track=br.DeckTrack(RAIL_060),
    pillar=br.TwinPillar(half_w=0.17, leg_half=0.05,
                         color=(128, 176, 223)),
)
RAIL_080_BRIDGE = br.BridgeParams(
    name="rail_080_bridge", deck=_STEEL_DECK, support=_DECK_GIRDER,
    sides=(), track=br.DeckTrack(RAIL_080),
    pillar=_wall_pier((145, 137, 121)),
)

# rail_080b — through girder: a low lattice beside the deck.
RAIL_080B_BRIDGE = br.BridgeParams(
    name="rail_080b_bridge",
    deck=replace(_STEEL_DECK, half_w=0.24),
    sides=(br.Truss(half_w=0.23, bottom_z=-0.01, top_z=0.11,
                    color=_STEEL_DARK, pitch=0.125, verticals=False),),
    track=br.DeckTrack(RAIL_080B),
    pillar=_wall_pier((180, 181, 185)),
)

# rail_100 — through truss, one per tile, its end posts leaning in.
RAIL_100_BRIDGE = br.BridgeParams(
    name="rail_100_bridge",
    deck=replace(_STEEL_DECK, half_w=0.24),
    sides=(br.Truss(half_w=0.23, bottom_z=-0.01, top_z=0.27, color=_STEEL,
                    pitch=0.2, web="x", end_inset=0.15, top_bracing=True,
                    on_ramp=False),),
    track=br.DeckTrack(RAIL_100),
    pillar=_wall_pier((171, 148, 127)),
)

# rail_120b — through truss with parallel chords, running on.
RAIL_120B_BRIDGE = br.BridgeParams(
    name="rail_120b_bridge",
    deck=replace(_STEEL_DECK, half_w=0.24),
    sides=(br.Truss(half_w=0.23, bottom_z=-0.01, top_z=0.33, color=_STEEL,
                    pitch=0.2, web="x", top_bracing=True, on_ramp=False),),
    track=br.DeckTrack(RAIL_120B),
    pillar=_wall_pier((179, 181, 185), half_across=0.094),
)

# rail_200 — a ballasted deck edge to edge between low lattice girders,
# on lattice legs.
RAIL_200_BRIDGE = br.BridgeParams(
    name="rail_200_bridge",
    deck=br.Deck(half_w=0.5, bottom_z=-0.04,
                 color=RAIL_200.ballast_bands[1].color),
    sides=(br.Truss(half_w=0.48, bottom_z=-0.03, top_z=0.12,
                    color=_STEEL_DARK, pitch=0.125),),
    track=br.DeckTrack(RAIL_200, bed_half_w=0.44),
    pillar=br.TwinPillar(half_w=0.40, leg_half=0.07,
                         color=_STEEL),
)


# rail_240 — rail_200's deck and girders under a large Warren truss of
# built-up lattice members: its bottom nodes on the tile edges, its top
# nodes over the tile centres, braced across the deck there.
_TRUSS_TOP = 0.49
RAIL_240_BRIDGE = replace(
    RAIL_200_BRIDGE,
    name="rail_240_bridge",
    sides=RAIL_200_BRIDGE.sides + (br.LatticeFrame(
        half_w=0.46, depth=0.08, color=_STEEL,
        paths=(((-1.0, 0.12), (0.0, _TRUSS_TOP), (1.0, 0.12)),
               ((-1.0, _TRUSS_TOP), (1.0, _TRUSS_TOP))),
        cross=((0.0, _TRUSS_TOP),)),),
    track=br.DeckTrack(RAIL_240, bed_half_w=0.44),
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
