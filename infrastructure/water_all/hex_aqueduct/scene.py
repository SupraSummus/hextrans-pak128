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
from tools.threed import way_surface as ws
from tools.threed.deck import STEP
from tools.threed.frame import Frame
from tools.threed.laid import ashlar
from tools.threed.piers import Arcade
from tools.threed.render import LIT, dot
from tools.threed.shaders import everywhere
from tools.threed.solids import add_block, add_face, add_post, add_roof
from tools.threed.special_colours import LAMP_YELLOW, OWNER
from tools.threed.stonework import Stone
from tools.threed.viaduct import Viaduct

ROOT = Path(__file__).resolve().parents[1]

STONE = Stone((206, 184, 156), partial(ashlar, wide=9, high=4))
COPING = (190, 170, 144)
GRAVEL, DARK = (148, 156, 134), (52, 44, 40)
RAIL, BAR = OWNER[5], OWNER[7]
SLATE, DOOR, PANE = (150, 148, 150), OWNER[2], (92, 108, 116)
FRAME, TREAD = (74, 42, 40), (176, 174, 172)
BUSH, POLE, GLOW = (104, 80, 66), (190, 190, 190), LAMP_YELLOW
WATER = ws.WATER
WHITE, BLACK = (236, 236, 232), (36, 36, 40)
HALF_W = 0.45


@dataclass(frozen=True)
class MooringPosts:
    """Three striped posts along each side."""

    def build(self, model, plan, half_w):
        r = 0.009
        for side in plan.sides(half_w - 0.03):
            for t in (0.1, 0.5, 0.9):
                fr = Frame(plan.axis.u, tuple(side.point(t)))
                for k in range(5):
                    add_post(model, fr, 0.0, 0.0, r, 0.015 + 0.03 * k,
                             0.045 + 0.03 * k, BLACK if k % 2 else WHITE,
                             side.layer(t))


def _water(wx, wy, sx, sy, wz):
    return everywhere(ws.ripples(sx, sy) / ws.FLAT_SHADE)


def _gravel(wx, wy, sx, sy, wz):
    tone = 0.62 + 0.76 * ws.pixel_noise(sx, sy, 3)
    return everywhere(np.array(GRAVEL) * tone[:, None])


@dataclass(frozen=True)
class Lock:
    """What fills a ramp: the low water runs in under the yard of the lock
    keeper, which is as high as the bridge, and behind the yard lies a basin
    of the bridge's water.  The yard is a front image, so a ship goes in
    under it and comes out in the basin.  The keeper's house stands on the
    side away from the camera and the stair to the yard comes up on the
    other.  `half_w` is half the width of the lock, `yard` the
    share of the tile the yard takes.  It is `level` with the bridge."""
    level = True
    half_w: float = 0.5
    yard: float = 0.47

    def build(self, model, plan, half_w):
        h, low, w = plan.reach, plan.ground, self.half_w
        end = -h + 2 * h * self.yard          # of the yard
        fr = plan.axis
        near = 1 if dot(fr.v, plan.to_camera) > 1e-6 else -1
        coat, inner = STONE.coat(fr), 0.36
        stone = STONE.colour

        def box(a0, a1, p0, p1, z0, z1, colour, layer="front", shader=None,
                **more):
            """`p` counts from the axis towards the near side."""
            add_block(model, fr, a0, a1, *sorted((near * p0, near * p1)), z0,
                      z1, colour, layer, side_shader=shader,
                      top_shader=shader, **more)

        def wall(a0, a1, s0, s1, z0, z1, layer="front"):
            box(a0, a1, s0, s1, z0, z1, stone, layer, shader=coat)
            box(a0, a1, s0, s1, z1, z1 + 0.012, COPING, layer)

        # The water at both heights, and the ground beside the basin.
        box(-h, end, -inner, inner, low, low + 0.004, WATER, "back",
            shader=_water)
        box(end - 0.02, h, -0.4, 0.4, low, -0.012, stone, "back",
            shader=coat)
        box(end - 0.02, h, -0.37, 0.37, -0.012, 0.0, WATER, "back",
            shader=_water)
        box(-h, h, 0.38, w, low, low + 0.006, GRAVEL, "back", shader=_gravel)
        wall(end, h, 0.37, 0.4, low, 0.0)
        wall(end, h, -0.4, -0.37, low, 0.0, "back")
        box(end, h, -w, -0.4, low, -0.005, stone, "back", shader=coat)
        box(end, h, -w, -0.4, -0.005, 0.0, GRAVEL, "back",
            shader=_gravel)
        fence = partial(self._fence, box)
        fence(end, h, -w, -w, "back")

        # The yard on its two walls, open below for the ships.
        front, roof = -h + 0.05, -0.075
        wall(-h, end, inner, w, low, 0.0)
        wall(-h, end, -w, -inner, low, 0.0, "back")
        box(front, end, -w, w, -0.01, 0.0, stone)
        box(front, front + 0.03, -inner, inner, roof, 0.0, stone, shader=coat)
        for a0, a1 in ((front, front + 0.03), (end - 0.03, end)):
            box(a0, a1, -w, w, 0.0, 0.012, COPING)
        box(front + 0.03, end - 0.03, 0.03 - w, w - 0.03, 0.0, 0.014,
            GRAVEL, shader=_gravel)
        box(end - 0.05, end - 0.04, -inner, inner, low + 0.004, roof, DARK,
            "back")
        fence(front, front, -w, w)
        fence(front, end, -w, -w)
        fence(front, end, w, w)
        fence(end, end, -w, w)
        mid = (front + end) / 2
        self._stair(box, mid, low, w)
        fence(mid - 0.1, mid + 0.1, 0.22, 0.22)
        fence(mid + 0.1, mid + 0.1, 0.22, w)
        for a, s in ((end - 0.07, -0.02), (end - 0.08, 0.34),
                     (front + 0.12, 0.08)):
            box(a - 0.03, a + 0.03, s - 0.025, s + 0.025, 0.0, 0.05,
                BUSH)
        self._house(model, fr, near, mid - 0.05, -0.33)

        # Lamps: on the piers of the gate and over the end of the basin.
        for s in (-1, 1):
            layer = "front" if s > 0 else "back"
            for a, at, pole in ((-h + 0.03, 0.43, 0.0),
                                (h - 0.07, 0.385, 0.2)):
                at *= s
                here = "front" if pole == 0.0 else layer
                if pole:
                    box(a - 0.009, a + 0.009, at - 0.009, at + 0.009, 0.0,
                        pole, POLE, here)
                box(a - 0.028, a + 0.028, at - 0.028, at + 0.028,
                    pole, pole + 0.055, BLACK, here)
                box(a - 0.03, a + 0.03, at - 0.012, at + 0.012,
                    pole + 0.015, pole + 0.04, GLOW, here,
                    material=LIT)
            for k in range(4):
                box(-h - 0.001, -h + 0.02, s * (inner - 0.012),
                    s * (inner + 0.016), low + 0.02 + 0.03 * k,
                    low + 0.05 + 0.03 * k,
                    BLACK if k % 2 else WHITE)

    @staticmethod
    def _fence(box, a0, a1, s0, s1, layer="front"):
        """Bars under a rail along one line of the yard."""
        length, half = max(a1 - a0, s1 - s0), 0.006
        for k in range(n := round(length / 0.047)):
            t = (k + 0.5) / n
            a, s = a0 + t * (a1 - a0), s0 + t * (s1 - s0)
            box(a - half, a + half, s - half, s + half, 0.0, 0.075, BAR,
                layer)
        box(a0 - half, a1 + half, s0 - half, s1 + half, 0.075, 0.092,
            RAIL, layer)

    @staticmethod
    def _stair(box, mid, low, w):
        """The doorway in the near wall, with the foot of the stair."""
        box(mid - 0.095, mid + 0.095, w, w + 0.001, low,
            STEP + low - 0.03, FRAME)
        box(mid - 0.08, mid + 0.08, w, w + 0.002, low,
            STEP + low - 0.045, DARK)
        for k in range(4):
            box(mid - 0.08, mid + 0.02 + 0.015 * k, w, w + 0.003,
                low + 0.012 + 0.03 * k, low + 0.026 + 0.03 * k, TREAD)

    @staticmethod
    def _house(model, axis, near, along, side):
        """The keeper's cabin under a tiled roof, its ridge along the way."""
        # `+p` to the near side
        fr = Frame([near * c for c in axis.u],
                   origin=axis.world(along, near * side, 0.0)[:2])
        block = partial(add_block, model, fr, layer="front")
        l, d, eaves, ridge = 0.13, 0.075, 0.115, 0.17
        block(-l, l, -d, d, 0.0, eaves, STONE.colour,
              side_shader=STONE.coat(fr))
        for s in (-l, l):
            add_face(model, [fr.world(s, -d, eaves), fr.world(s, d, eaves),
                             fr.world(s, 0.0, ridge)], STONE.colour, "front",
                     outward=fr.world(0.0, 0.0, eaves))
            block(s - 0.002, s + 0.002, -0.035, 0.035, 0.05, 0.09,
                  PANE)
        for e in (-d, d):
            add_roof(model, fr, -l - 0.02, l + 0.02, 1.25 * e, 0.0,
                     1.25 * eaves - 0.25 * ridge, ridge, 0.012, SLATE, "front")
        block(-0.1, -0.05, d, d + 0.003, 0.0, 0.1, DOOR)
        block(0.01, 0.07, d, d + 0.003, 0.05, 0.09, PANE)


_ARCADE = Arcade(STONE, pier=0.17)
_ARCHES = br.arches("water_bridge", Viaduct(
    CanalSurface(replace(CANAL_030, wall=STONE, outer_w=HALF_W, coping=COPING)),
    HALF_W, (_ARCADE,)))
WATER_BRIDGE = replace(
    _ARCHES, start=_ARCHES.start.plus(MooringPosts()), high=None,
    # A high one is arches on arches.
    pillar=(_ARCADE,), ramp=Viaduct(None, HALF_W, (Lock(),)))

square_views = partial(br.square_views, (WATER_BRIDGE,), ROOT, "Canals.dat")


if __name__ == "__main__":
    br.bake((WATER_BRIDGE,), ROOT, dat="Canals.dat", winter=False)
