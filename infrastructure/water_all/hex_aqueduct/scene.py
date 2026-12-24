"""The canal bridge: a trough of `canal_030`'s water on stone arches,
between copings, with striped mooring posts where it starts, as pak128
draws it.

Each ramp is a lock (`Lock`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from infrastructure.water_all.hex_canals.scene import CANAL_030, CanalSurface
from tools.threed import bridge as br
from tools.threed import road_bridge as rb
from tools.threed import viaduct as vd
from tools.threed import way_surface as ws
from tools.threed.frame import Frame
from tools.threed.render import LIT
from tools.threed.solids import add_block, add_roof, add_solid
from tools.threed.stonework import BLOCKS

ROOT = Path(__file__).resolve().parents[1]

STONE = replace(BLOCKS, colour=(222, 194, 170), w=0.12, h=0.05)
COPING = (222, 210, 188)
GRAVEL, DARK = (148, 156, 134), (52, 44, 40)
RAIL, BAR = (110, 162, 214), (205, 246, 255)
SLATE, DOOR, PANE = (150, 148, 150), (62, 118, 164), (92, 108, 116)
FRAME, STEP = (74, 42, 40), (176, 174, 172)
BUSH, POLE, GLOW = (104, 80, 66), (190, 190, 190), (255, 255, 83)
WATER = ws.WATER
WHITE, BLACK = (236, 236, 232), (36, 36, 40)
HALF_W = 0.45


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


def _water(wx, wy, sx, sy):
    return ws.ripples(sx, sy) / ws.FLAT_SHADE, np.ones(len(sx), bool)


def _gravel(wx, wy, sx, sy):
    tone = 0.62 + 0.76 * ws.pixel_noise(sx, sy, 3)
    return np.array(GRAVEL) * tone[:, None], np.ones(len(sx), bool)


@dataclass(frozen=True)
class Lock:
    """What fills a ramp: the low water runs in under the yard of the lock
    keeper, which is as high as the bridge, and behind the yard lies a basin
    of the bridge's water.  The yard is a front image, so a ship goes in
    under it and comes out in the basin.  The keeper's house stands on the
    side away from the camera and the stair to the yard comes up on the
    other.  `half_w` is half the width of the lock, `yard` the
    share of the tile the yard takes."""
    half_w: float = 0.5
    yard: float = 0.47

    def build(self, add, span, deck):
        h, top, w = span.length_half, span.level, self.half_w
        end = -h + 2 * h * self.yard          # of the yard
        near = 1 if add.seen(1.0, 0.0) or not add.seen(-1.0, 0.0) else -1
        coat, inner = add.coat(STONE), 0.36
        stone = STONE.colour

        def box(a0, a1, s0, s1, z0, z1, colour, layer="front", **more):
            """`s` counts from the axis towards the near side."""
            add(a0, a1, *sorted((near * s0, near * s1)), z0, z1, colour,
                force_layer=layer, **more)

        def wall(a0, a1, s0, s1, z0, z1, layer="front"):
            box(a0, a1, s0, s1, z0, z1, stone, layer, shader=coat)
            box(a0, a1, s0, s1, z1, z1 + 0.012, COPING, layer)

        # The water at both heights, and the ground beside the basin.
        box(-h, end, -inner, inner, 0.0, 0.004, WATER, "back", shader=_water)
        box(end - 0.02, h, -0.4, 0.4, 0.0, top - 0.012, stone, "back",
            shader=coat)
        box(end - 0.02, h, -0.37, 0.37, top - 0.012, top, WATER, "back",
            shader=_water)
        box(-h, h, 0.38, w, 0.0, 0.006, GRAVEL, "back", shader=_gravel)
        wall(end, h, 0.37, 0.4, 0.0, top)
        wall(end, h, -0.4, -0.37, 0.0, top, "back")
        box(end, h, -w, -0.4, 0.0, top - 0.005, stone, "back", shader=coat)
        box(end, h, -w, -0.4, top - 0.005, top, GRAVEL, "back",
            shader=_gravel)
        fence = partial(self._fence, box, top)
        fence(end, h, -w, -w, "back")

        # The yard on its two walls, open below for the ships.
        front, roof = -h + 0.05, top - 0.075
        wall(-h, end, inner, w, 0.0, top)
        wall(-h, end, -w, -inner, 0.0, top, "back")
        box(front, end, -w, w, top - 0.01, top, stone)
        box(front, front + 0.03, -inner, inner, roof, top, stone, shader=coat)
        for a0, a1 in ((front, front + 0.03), (end - 0.03, end)):
            box(a0, a1, -w, w, top, top + 0.012, COPING)
        box(front + 0.03, end - 0.03, 0.03 - w, w - 0.03, top, top + 0.014,
            GRAVEL, shader=_gravel)
        box(end - 0.05, end - 0.04, -inner, inner, 0.004, roof, DARK, "back")
        fence(front, front, -w, w)
        fence(front, end, -w, -w)
        fence(front, end, w, w)
        fence(end, end, -w, w)
        mid = (front + end) / 2
        self._stair(box, mid, span.grid.step, w)
        fence(mid - 0.1, mid + 0.1, 0.22, 0.22)
        fence(mid + 0.1, mid + 0.1, 0.22, w)
        for a, s in ((end - 0.07, -0.02), (end - 0.08, 0.34),
                     (front + 0.12, 0.08)):
            box(a - 0.03, a + 0.03, s - 0.025, s + 0.025, top, top + 0.05,
                BUSH)
        self._house(add, near, mid - 0.05, -0.33, top)

        # Lamps: on the piers of the gate and over the end of the basin.
        for s in (-1, 1):
            layer = "front" if s > 0 else "back"
            for a, at, foot, pole in ((-h + 0.03, 0.43, top, 0.0),
                                      (h - 0.07, 0.385, top, 0.2)):
                at *= s
                here = "front" if pole == 0.0 else layer
                box(a - 0.009, a + 0.009, at - 0.009, at + 0.009, foot,
                    foot + pole, POLE, here)
                box(a - 0.028, a + 0.028, at - 0.028, at + 0.028,
                    foot + pole, foot + pole + 0.055, BLACK, here)
                box(a - 0.03, a + 0.03, at - 0.012, at + 0.012,
                    foot + pole + 0.015, foot + pole + 0.04, GLOW, here,
                    material=LIT)
            for k in range(4):
                box(-h - 0.001, -h + 0.02, s * (inner - 0.012),
                    s * (inner + 0.016), 0.02 + 0.03 * k, 0.05 + 0.03 * k,
                    BLACK if k % 2 else WHITE)

    @staticmethod
    def _fence(box, z, a0, a1, s0, s1, layer="front"):
        """Bars under a rail along one line of the yard."""
        length, half = max(a1 - a0, s1 - s0), 0.006
        for k in range(n := round(length / 0.047)):
            t = (k + 0.5) / n
            a, s = a0 + t * (a1 - a0), s0 + t * (s1 - s0)
            box(a - half, a + half, s - half, s + half, z, z + 0.075, BAR,
                layer)
        box(a0 - half, a1 + half, s0 - half, s1 + half, z + 0.075, z + 0.092,
            RAIL, layer)

    @staticmethod
    def _stair(box, mid, top, w):
        """The doorway in the near wall, with the foot of the stair."""
        box(mid - 0.095, mid + 0.095, w, w + 0.001, 0.0, top - 0.03, FRAME)
        box(mid - 0.08, mid + 0.08, w, w + 0.002, 0.0, top - 0.045, DARK)
        for k in range(4):
            box(mid - 0.08, mid + 0.02 + 0.015 * k, w, w + 0.003,
                0.012 + 0.03 * k, 0.026 + 0.03 * k, STEP)

    @staticmethod
    def _house(add, near, along, side, z):
        """The keeper's cabin under a tiled roof, its ridge along the way."""
        out = add._rot((near, 0.0, 0.0))
        at = add._rot((near * side, along, 0.0))
        fr = Frame((out[1], -out[0]), origin=at[:2])    # +p to the near side
        block = partial(add_block, add.model, fr, layer="front")
        l, d, eaves, ridge = 0.13, 0.075, z + 0.115, z + 0.17
        block(-l, l, -d, d, z, eaves, STONE.colour, side_shader=STONE.coat(fr))
        for s in (-l, l):
            add_solid(add.model, [fr.world(s, p, eaves) for p in (-d, d)],
                      [fr.world(s, 0.0, ridge)] * 2, STONE.colour, "front")
            block(s - 0.002, s + 0.002, -0.035, 0.035, z + 0.05, z + 0.09,
                  PANE)
        for e in (-d, d):
            add_roof(add.model, fr, -l - 0.02, l + 0.02, 1.25 * e, 0.0,
                     1.25 * eaves - 0.25 * ridge, ridge, 0.012, SLATE, "front")
        block(-0.1, -0.05, d, d + 0.003, z, z + 0.1, DOOR)
        block(0.01, 0.07, d, d + 0.003, z + 0.05, z + 0.09, PANE)


@dataclass(frozen=True)
class CanalBridge(br.BridgeParams):
    """Its ramps are locks."""

    def parts(self, kind):
        return (Lock(),) if kind.startswith("ramp") else super().parts(kind)


_ARCHES = rb.arches("water_bridge", vd.Viaduct(
    CanalSurface(replace(CANAL_030, outer_w=HALF_W, coping=COPING)),
    HALF_W, (vd.Arcade(STONE, pier=0.17),)), ramp2=True)
WATER_BRIDGE = CanalBridge(**{
    **vars(_ARCHES), "sides": (MooringPosts(),), "high": False})

square_views = partial(br.square_views, (WATER_BRIDGE,), ROOT, "Canals.dat")


if __name__ == "__main__":
    br.bake_pakset(WATER_BRIDGE, ROOT, dat="Canals.dat",
                   winter=False)
