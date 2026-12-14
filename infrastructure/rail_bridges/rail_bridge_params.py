"""Rail bridge tiers as `BridgeParams` instances.

Each tier's `scene.py` reduces to `make_tier(<TIER>)`; the parts and
the bake live in `tools/threed/bridge.py`.  The deck track of each
tier comes from the `RailParams` of the matching rail track tier, so
the bridge's track lines up with the standalone track that joins it.
"""
from __future__ import annotations

from pathlib import Path

from tools.threed import bridge as br
from infrastructure.rail_tracks.rail_params import (
    RAIL_060, RAIL_120, RAIL_140, RAIL_160, RAIL_180, RAIL_280, RAIL_320,
    RAIL_400,
)

RAIL_BRIDGES_DIR = Path(__file__).resolve().parent


# rail_060 — timber trestle: open-tie deck on timber posts, post-and-
# rail fence, a stone pillar.  First-pass values set against pak128
# cells by eye before `measure_bridge` existed (TODO.md, "rail_060_bridge
# remaining sheet calibration").
_TIMBER_DARK = (90, 65, 40)
_TIMBER_MID = (130, 95, 60)
_TIMBER_LIGHT = (170, 135, 90)
RAIL_060_BRIDGE = br.BridgeParams(
    name="rail_060_bridge",
    # Wide enough to host the track's cross-ties.
    deck=br.Deck(half_w=max(0.20, RAIL_060.tie_half_w + 0.04),
                 bottom_z=0.10, color=_TIMBER_MID),
    support=br.Trestle(n_panels=8, post_half=0.018, color=_TIMBER_DARK),
    sides=(br.Railing(n_posts=10, top_z=0.24, color=_TIMBER_LIGHT),),
    track=br.DeckTrack(RAIL_060),
    pillar=br.BoxPillar(half_side=0.085, along_aspect=0.55, bottom_z=-0.55,
                        color=(140, 130, 115)),
)


# rail_280 — concrete trough: a slab between two solid walls at the
# deck edges, the ballasted track inside, a wall pier across the deck.
# Walls and pier from `measure_bridge` (pier box) and the cell corners
# of the NS segment (wall top 0.27, foot 0.09); the colour renders the
# walls' shaded side and top to the pak128 pixels.
_CONCRETE = (228, 228, 230)
_TROUGH_WALL = 0.05
RAIL_280_BRIDGE = br.BridgeParams(
    name="rail_280_bridge",
    deck=br.Deck(half_w=0.5, bottom_z=0.09, color=_CONCRETE),
    sides=(br.Wall(half_w=0.5, thickness=_TROUGH_WALL, bottom_z=0.09,
                   top_z=0.27, color=_CONCRETE),),
    track=br.DeckTrack(RAIL_280, bed_half_w=0.5 - _TROUGH_WALL),
    pillar=br.BoxPillar(half_side=0.30, along_aspect=0.26, bottom_z=-0.55,
                        color=_CONCRETE),
)


# rail_320 — the trough's walls rise into a barrel section, bellied out
# over the deck edge and leaning in at the top, pierced by tall windows.
_BARREL_SIDE = ((0.42, 0.06), (0.49, 0.13), (0.50, 0.26), (0.48, 0.40),
                (0.43, 0.51), (0.35, 0.58))
RAIL_320_BRIDGE = br.BridgeParams(
    name="rail_320_bridge",
    deck=br.Deck(half_w=0.46, bottom_z=0.09, color=_CONCRETE),
    sides=(br.Shell(profile=_BARREL_SIDE, thickness=_TROUGH_WALL,
                    color=_CONCRETE, openings=((0.32, 0.86, 0.5),)),),
    track=br.DeckTrack(RAIL_320, bed_half_w=0.5 - _TROUGH_WALL),
    pillar=RAIL_280_BRIDGE.pillar,
)

# rail_400 — the barrel closed over the track: the sides run on into
# ribs that meet over the axis, open between the ribs at the crown.
_BARREL_VAULT = _BARREL_SIDE + ((0.25, 0.61), (0.13, 0.63), (0.0, 0.635))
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
# half arches make one span; the springing is as deep as the hex cell
# shows (TODO.md, "Bridge deep supports clip at the image bottom").
# Parapet heights from the FrontImage cells (panel 0.23, posts 0.25),
# piers from `measure_bridge`, colours its south-face model colours.
_ARCH_DECK_BOTTOM = 0.09
_BLUE_STEEL = (48, 100, 137)


def _viaduct(name, rail, *, stone, ring, pier_half, parapet):
    # The deck is ballasted edge to edge; the track's bed thins out
    # over a deck in its shoulder colour.
    deck = br.Deck(half_w=0.5, bottom_z=_ARCH_DECK_BOTTOM,
                   color=rail.ballast_bands[1].color)
    return br.BridgeParams(
        name=name,
        deck=deck,
        support=br.Arch(spring_z=-0.20, crown_z=0.05, pier_half=pier_half,
                        color=stone, ring_color=ring),
        sides=(parapet,),
        track=br.DeckTrack(rail, bed_half_w=0.44),
        pillar=br.BoxPillar(half_side=0.44, along_aspect=pier_half / 0.44,
                            bottom_z=-0.55, color=stone),
    )


def _stone_parapet(post):
    return br.Parapet(top_z=0.23, post_top_z=0.25, post_color=post,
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
    parapet=br.Railing(n_posts=8, top_z=0.23, color=(101, 151, 193)))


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
