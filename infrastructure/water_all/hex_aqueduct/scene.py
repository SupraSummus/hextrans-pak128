"""The canal bridge: a trough of `canal_030`'s water on stone arches,
between copings with striped mooring posts, as pak128 draws it.

pak128 builds a lock into each climb.  Here a climbing tile has the
lock's gates, open against the walls.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from infrastructure.water_all.hex_canals.scene import CANAL_030, CanalSurface
from tools.threed import bridge as br
from tools.threed import road_bridge as rb
from tools.threed import viaduct as vd

ROOT = Path(__file__).resolve().parents[1]

STONE, COPING = (206, 188, 166), (222, 210, 188)
BLOCK = (0.1, 0.055)
OAK, IRON = (118, 80, 46), (70, 72, 78)
WHITE, BLACK = (236, 236, 232), (36, 36, 40)
HALF_W = 0.42


@dataclass(frozen=True)
class MooringPosts:
    """A coping along the water with a striped post at every `pitch`."""
    pitch: float = 0.45

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w - 0.035):
            vd.strip(model, side, 0.0, 0.05, COPING, thick=0.035, layer=None)
            for t in side.nodes(self.pitch):
                p, layer = side.point(t), side.layer(t)
                for k in range(4):
                    z = 0.05 + 0.03 * k
                    vd.beam(model, (*p, z), (*p, z + 0.03), 0.014,
                            BLACK if k % 2 else WHITE, layer)


@dataclass(frozen=True)
class LockGates:
    """On a climb, two pairs of oak gates folded back against the
    copings, each with its balance beam."""

    def build(self, add, span, deck):
        if span.kind == "span":
            return
        w = deck.half_w - 0.08
        for at in (-0.45, 0.45):
            z = span.deck_at(at)
            for sign in (-1, 1):
                add(at - 0.13, at + 0.13, sign * w - 0.014, sign * w + 0.014,
                    z, z + 0.13, OAK)
                add(at - 0.15, at + 0.16, sign * w - 0.02, sign * w + 0.02,
                    z + 0.13, z + 0.16, WHITE)
                add(at + 0.12, at + 0.15, sign * w - 0.03, sign * w + 0.03,
                    z, z + 0.2, IRON)


WATER_BRIDGE = br.BridgeParams(
    name="water_bridge",
    deck=br.Deck(half_w=HALF_W, bottom_z=-0.05, color=STONE),
    support=br.Arch(spring_z=-0.33, crown_z=-0.1, pier_half=0.17,
                    color=STONE, ring_color=COPING, block=BLOCK),
    sides=(LockGates(),),
    pillar=br.BoxPillar(half_side=HALF_W - 0.04, color=STONE, block=BLOCK,
                        along_aspect=0.17 / (HALF_W - 0.04)),
    track=rb.RoadDeck(vd.Viaduct(CanalSurface(CANAL_030), HALF_W,
                                 (MooringPosts(),))))


if __name__ == "__main__":
    br.bake_pakset(WATER_BRIDGE, ROOT, dat="Canals.dat")
