"""Snow on a model, by one rule for buildings, ways and bridges: it lies
on whatever faces up, but for what wheels keep clear."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .hex_synth import value_noise
from .render import Material, Model, quad_normal

# The snow on ways and bridges, near that of the ground they lie on; roofs
# have the whiter `textures.SNOW`.
ON_WAYS = np.array((224, 222, 236), float)
DEEP = 0.88         # how white the snow turns what lies level


@dataclass(frozen=True)
class Swept(Material):
    """A surface on which only a share `snow` of the snow stays: none on
    a rail, half on the sleepers between the wheels."""
    snow: float = 0.0


def on_bar(p0, p1) -> Swept | None:
    """The material of a thin bar from `p0` to `p1`, which snow slides
    off if it climbs more steeply than a way does."""
    run = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    return Swept() if abs(p1[2] - p0[2]) > 0.5 * run else None


def whitened(rgb, depth: float = DEEP, light: float = 1.0, snow=ON_WAYS):
    """The colours `(n, 3)` under `snow`; `light` is what a level face
    gets in the camera they are painted for."""
    k = light * (rgb @ np.array((0.3, 0.59, 0.11))) / 255
    return rgb * (1 - depth) \
        + snow / light * (0.82 + 0.3 * k)[:, None] * depth


def drift(x, y):
    """How far the edge of the snow wanders at `(x, y)`, from -1 to 1: long
    waves of no even length, as pak128 draws it along a road and on a
    wall."""
    return 1.7 * value_noise(x / 0.36, y / 0.36, 7) \
        + 0.3 * value_noise(x / 0.12, y / 0.12, 8) - 1.0


def _snowy(shader, colour, depth, light, snow):
    base = np.array(colour, float)

    def at(wx, wy, sx, sy, wz=None):
        if shader is None:
            rgb = np.repeat(base[None], len(wx), 0)
            keep = np.ones(len(wx), bool)
        elif getattr(shader, "wants_z", False):
            rgb, keep = shader(wx, wy, sx, sy, wz)
        else:
            rgb, keep = shader(wx, wy, sx, sy)
        rgb = np.minimum(rgb, 255 / light)      # a wall's white, on its top
        return whitened(rgb, depth, light, snow), keep
    at.wants_z = getattr(shader, "wants_z", False)
    return at


def snowed(model: Model, light: float = 1.0, snow=ON_WAYS) -> Model:
    """The model under snow: every face that lies flatter than a steep
    roof turns white, the flatter the whiter.  A shader with a `winter`
    says itself what it turns into, `None` for nothing (`trees.py`), and
    a `Swept` material how little of the snow stays."""
    out = Model()
    out.verts = list(model.verts)
    for q in model.quads:
        if hasattr(q[7], "winter"):
            if q[7].winter:
                out.quads.append(q[:7] + (q[7].winter,) + q[8:])
            continue
        swept = isinstance(q[8], Swept)
        up = quad_normal([model.verts[i] for i in q[:4]])[2]
        if up > 0.45 and not (swept and not q[8].snow):
            depth = min(DEEP, 0.35 + 0.75 * (up - 0.45) / 0.55)
            q = q[:7] + (_snowy(q[7], q[4], depth * q[8].snow if swept
                                else depth, light, snow), None, q[9])
        out.quads.append(q)
    return out
