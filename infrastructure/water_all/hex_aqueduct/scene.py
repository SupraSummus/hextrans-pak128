"""The canal bridge: a trough of `canal_030`'s water on stone arches,
between copings, with striped mooring posts where it starts, as pak128
draws it.

pak128 builds a lock into each ramp.  Here a ramp has the lock's gates,
open against the walls.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from infrastructure.water_all.hex_canals.scene import CANAL_030, CanalSurface
from tools.threed import bridge as br
from tools.threed import road_bridge as rb
from tools.threed import viaduct as vd
from tools.threed.stonework import BLOCKS

ROOT = Path(__file__).resolve().parents[1]

STONE = replace(BLOCKS, colour=(222, 194, 170), w=0.12, h=0.05)
COPING = (222, 210, 188)
OAK, IRON = (118, 80, 46), (70, 72, 78)
WHITE, BLACK = (236, 236, 232), (36, 36, 40)
HALF_W = 0.42


@dataclass(frozen=True)
class Coping:
    """The stones along the water."""

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w - 0.035):
            vd.strip(model, side, 0.0, 0.015, COPING, thick=0.035, layer=None)


@dataclass(frozen=True)
class MooringPosts:
    """Three striped posts along each side of a start."""

    def build(self, add, span, deck):
        if not span.kind.startswith("start"):
            return
        w, r = HALF_W - 0.03, 0.014
        for along in (-0.8, 0.0, 0.8):
            along *= span.length_half
            for sign in (-1, 1):
                for k in range(4):
                    z = span.deck_at(along) + 0.015 + 0.03 * k
                    add(along - r, along + r, sign * w - r, sign * w + r,
                        z, z + 0.03, BLACK if k % 2 else WHITE)


@dataclass(frozen=True)
class LockGates:
    """On a ramp, two pairs of oak gates folded back against the
    copings, each with its balance beam."""

    def build(self, add, span, deck):
        if not span.climbs:
            return
        w = HALF_W - 0.08
        for at in (-0.45, 0.45):
            z = span.deck_at(at)
            for sign in (-1, 1):
                add(at - 0.13, at + 0.13, sign * w - 0.014, sign * w + 0.014,
                    z, z + 0.13, OAK)
                add(at - 0.15, at + 0.16, sign * w - 0.02, sign * w + 0.02,
                    z + 0.13, z + 0.16, WHITE)
                add(at + 0.12, at + 0.15, sign * w - 0.03, sign * w + 0.03,
                    z, z + 0.2, IRON)


WATER_BRIDGE = replace(
    rb.arches("water_bridge", vd.Viaduct(
        CanalSurface(CANAL_030), HALF_W,
        (vd.Arcade(STONE, pier=0.17), Coping())), ramp2=True),
    sides=(MooringPosts(), LockGates()), high=False)

square_views = partial(br.square_views, (WATER_BRIDGE,), ROOT, "Canals.dat")


if __name__ == "__main__":
    br.bake_pakset(WATER_BRIDGE, ROOT, dat="Canals.dat",
                   winter=False)
