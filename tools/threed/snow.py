"""Snow on a model, as pak128 drew it: `snowed` whitens ways and bridges,
whose surface shows through, and `under_snow` covers buildings but for
their edges and what is sheltered.

It lies on whatever faces up.  A thing that has none, such as a car, is
built `kept_clear` or of a `Swept` material, and a shader that changes in
another way, as leaves and trodden ground do (`textures.thawed`), has the
other one as its `winter`.
"""
from __future__ import annotations

import functools
import math
from dataclasses import asdict, dataclass

import numpy as np

from . import raster
from .hex_synth import hash_noise01, value_noise
from .render import Material, Model, cross, quad_normal
from .solids import add_spheroid

# On a level face of a building it comes out as (207, 207, 220): pak128
# covered its buildings with the texture of the snowy climate.  Its pitched
# roofs are whiter, (228, 226, 237) in the median, 190 off the sun.
SNOW = np.array((220, 220, 234), float)
ON_PITCH = np.array((236, 235, 246), float)
# The snow on ways and bridges.
ON_WAYS = np.array((224, 222, 236), float)
HOAR = np.array((236, 236, 238), float)     # on the twigs of a bare tree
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


def kept_clear(build):
    """`build(model, ...)` of a thing that no snow lies on: a car, a man."""
    @functools.wraps(build)
    def clear(model, *args, **kw):
        n = len(model.quads)
        out = build(model, *args, **kw)
        sweep(model, n)
        return out
    return clear


def _in_winter(turn):
    """`build -> build` of a thing whose faces turn, each into the shader
    `turn(shader, colour)`."""
    def decorate(build):
        @functools.wraps(build)
        def built(model, *args, **kw):
            n = len(model.quads)
            out = build(model, *args, **kw)
            for i, q in enumerate(model.quads[n:], n):
                model.quads[i] = q[:7] + (
                    _turning(q[7], q[4], turn(q[7], q[4])),) + q[8:]
            return out
        return built
    return decorate


def _turning(shader, colour, winter):
    """What a face shows, and its `winter`."""
    def at(wx, wy, sx, sy, wz=None):
        return _painted(shader, colour, wx, wy, sx, sy, wz)
    at.wants_z = getattr(shader, "wants_z", False)
    at.winter = winter
    return at


def _rimed(shader, colour):
    """What is left of the face in winter, white."""
    bare = getattr(shader, "winter", shader)
    if shader and not bare:
        return None

    def at(wx, wy, sx, sy, wz=None):
        rgb, keep = _painted(bare, colour, wx, wy, sx, sy, wz)
        return np.broadcast_to(HOAR, rgb.shape).copy(), keep
    at.wants_z = getattr(bare, "wants_z", False)
    return at


def _patchy(shader, colour):
    """Snow in patches on what the face shows."""
    def at(wx, wy, sx, sy, wz):
        rgb, keep = _painted(shader, colour, wx, wy, sx, sy, wz)
        held = value_noise((wx + wy) / 0.06, wz / 0.14, 5) > 0.5
        return np.where(held[:, None], ON_PITCH, rgb), keep
    at.wants_z = True
    return at


# Of `build(model, ...)`: of a thing that winter takes away, flowers, and of
# a tree clipped so close that no snow stays on it, and of one that hoarfrost
# covers, and of a roof so steep that it holds the snow here and there.
summer_only = _in_winter(lambda shader, colour: None)
snowless = _in_winter(lambda shader, colour: _turning(shader, colour, None))
frosted = _in_winter(_rimed)
patched = _in_winter(_patchy)


def bank(model: Model, fr, a, b, r) -> None:
    """The snow cleared off a yard, in heaps about `r` high from `a` to
    `b`, plan points of `fr`."""
    n = max(1, round(math.dist(a, b) / (1.3 * r)))
    k = np.arange(n + 1, dtype=np.uint32)
    sizes = r * (0.7 + 0.6 * hash_noise01(k, k + n))
    for k, q in enumerate(sizes):
        s, p = (u + (v - u) * k / n for u, v in zip(a, b))
        add_spheroid(model, fr, s, p, 0.0, float(q), SNOW, rise=0.7)


def sweep(model: Model, start: int) -> None:
    """Keep the snow off the faces from `start` on."""
    model.quads[start:] = [
        q[:8] + (Swept(**asdict(q[8] or Material())), q[9])
        for q in model.quads[start:]]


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


def _painted(shader, colour, wx, wy, sx, sy, wz):
    """What a face shows without snow."""
    if shader is None:
        return np.tile(np.array(colour, float), (len(wx), 1)), \
            np.ones(len(wx), bool)
    if getattr(shader, "wants_z", False):
        return shader(wx, wy, sx, sy, wz)
    return shader(wx, wy, sx, sy)


def _snowy(shader, colour, depth, light):
    def at(wx, wy, sx, sy, wz=None):
        rgb, keep = _painted(shader, colour, wx, wy, sx, sy, wz)
        rgb = np.minimum(rgb, 255 / light)      # a wall's white, on its top
        return whitened(rgb, depth, light), keep
    at.wants_z = getattr(shader, "wants_z", False)
    return at


def snowed(model: Model, light: float = 1.0) -> Model:
    """A way or a bridge under snow: every face that lies flatter than a steep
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
                                else depth, light), None, q[9])
        out.quads.append(q)
    return out


# --- Buildings ----------------------------------------------------------------

HOLDS = 0.2         # no snow stays on a face that points up less,
ON_BALLS = 0.6      # nor on one of a dome
SHELTER = 0.06, 0.8     # how far above a face something keeps it off
BLOWN = 0.1         # and how far in the snow drifts under that
RIDGE = 0.03        # how far down from its ridge a roof is bare
BURIED = 0.035      # what ends lower than this over the ground is lost in it
CELL = 0.01
THIN = 0.02         # to either side: what is narrower keeps none off
NARROW = 0.07       # and a ledge that is has no bare edge
FAR = -9.0          # where there is nothing


class _Tops:
    """How high the model without its trees reaches over each point of the
    plan, and how high what is wide enough to `shelter` it, no pole, wire
    or rail, `BLOWN` from its edge."""

    def __init__(self, model: Model):
        verts = model.points()
        self.origin = verts[:, :2].min(0) - 0.05
        w, h = np.ceil((verts[:, :2].max(0) + 0.05 - self.origin)
                       / CELL).astype(int)
        plan = np.c_[(verts[:, :2] - self.origin) / CELL, verts[:, 2]]
        self.high = raster.highest(raster.triangles(plan, raster.corners(
            q for q in model.quads if not hasattr(q[7], "winter"))),
            int(h), int(w), FAR)
        self.shelter = self.high
        for pick, reach in ((np.minimum, THIN), (np.maximum, THIN),
                            (np.minimum, BLOWN)):
            n = round(reach / CELL)
            for axis in (0, 1):
                self.shelter = functools.reduce(pick, (
                    np.roll(self.shelter, k, axis) for k in range(-n, n + 1)))


def _width(p) -> float:
    """How wide a flat face of four corners is, whichever way it runs."""
    longest = max(math.dist(a, b) for a, b in zip(p, [*p[1:], p[0]]))
    return math.hypot(*cross(np.subtract(p[2], p[0]),
                             np.subtract(p[3], p[1]))) / 2 \
        / max(longest, 1e-9)


def _buried(p) -> bool:
    """Whether a side stands on the ground and is lower than the snow is
    deep: a kerb, or the rim of a plot."""
    z = [q[2] for q in p]
    return min(z) > -BURIED and max(z) < BURIED


def _top(high, origin, x, y):
    h, w = high.shape
    i = np.floor((x - origin[0]) / CELL).astype(int)
    j = np.floor((y - origin[1]) / CELL).astype(int)
    on = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    return np.where(on, high[np.clip(j, 0, h - 1), np.clip(i, 0, w - 1)], FAR)


ROUND = [(1, 0), (0.7, 0.7), (0, 1), (-0.7, 0.7), (-1, 0), (-0.7, -0.7),
         (0, -1), (0.7, -0.7)]


def _domed(q) -> bool:
    """Whether a quad is a piece of a ball: a cone leans alike all over."""
    return q[9] is not None and abs(q[9][0][2] - q[9][2][2]) > 1e-3


def _covered(shader, colour, normal, narrow, high, shelter, origin):
    """Snow over what `shader` paints on a face, but where something keeps
    it off, and unless it is `narrow` along its edge and its ridge."""
    least, most = SHELTER
    nx, ny, nz = (float(c) for c in normal)
    gx, gy = -nx / nz, -ny / nz             # how it climbs
    slope = math.sqrt(gx * gx + gy * gy)
    snow = SNOW + (ON_PITCH - SNOW) * min(slope / 0.35, 1)

    def at(wx, wy, sx, sy, wz):
        rgb, keep = _painted(shader, colour, wx, wy, sx, sy, wz)
        wave = drift(2.5 * wx, 2.5 * wy)

        def edge(r):
            """Within `r` of a drop."""
            near = np.zeros(len(wx), bool)
            for a, b in ROUND:
                dx, dy = a * r, b * r
                near |= wz + gx * dx + gy * dy \
                    - _top(high, origin, wx + dx, wy + dy) > least
            return near & (wz > least)
        r = 0.004 + 0.012 * wave
        over = _top(shelter, origin, wx + 0.03 * wave, wy + 0.03 * wave) - wz
        bare = (over > least) & (over < most)
        if not narrow:
            bare |= edge(r)
        if slope > 0.2 and not narrow:
            up = RIDGE * (1 + wave)
            # Not nearer than the map can tell.
            bare |= (up > 1.5 * CELL) & (_top(
                high, origin, wx + up * gx / slope, wy + up * gy / slope) < wz)
        k = 0.97 + 0.06 * value_noise(wx / 0.09, wy / 0.09, 3)
        k = np.where(edge(r + 0.016), 1.1 * k, k)
        if getattr(shader, "pane", False):
            keep = keep | ~bare
        return np.where(bare[:, None], rgb, snow * k[:, None]), keep
    at.wants_z = True
    return at


def under_snow(model: Model) -> Model:
    """A building under snow, which covers every face that is not steep
    and has nothing above it, and buries a kerb.  A shader with a `winter`
    says itself what it turns into, and nothing lies on a `Swept`
    material."""
    tops = _Tops(model)
    out = Model()
    out.verts = list(model.verts)
    for q in model.quads:
        if hasattr(q[7], "winter"):
            if q[7].winter:
                out.quads.append(q[:7] + (q[7].winter,) + q[8:])
            continue
        at = [model.verts[i] for i in q[:4]]
        n, swept = quad_normal(at), isinstance(q[8], Swept)
        if n[2] <= HOLDS and not swept and _buried(at):
            continue
        if n[2] > (ON_BALLS if _domed(q) else HOLDS) and not swept:
            q = q[:7] + (_covered(q[7], q[4], n, _width(at) < NARROW,
                                  tops.high, tops.shelter, tops.origin),
                         None, q[9])
        out.quads.append(q)
    return out
