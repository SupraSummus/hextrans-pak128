"""Trees grown from their measurements (`measure.py`).

pak128 has one picture of a tree, so the place of every part is known as
the eye sees it, `x` to the right and `v` up; how far it stands towards
the eye follows from the crown being as deep as it is wide (`at`).

A tree is strokes, rows of leaves or bark that share a tone: the boughs of
a conifer, the light and dark parts of a crown, a trunk or a twig, all
alike.  They take the colours pak128 used in the shares it used them.
What varies is drawn from a hash of the tree's name, so that one tree
keeps its shape as it ages.
"""
from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from tools.threed.hex_synth import HEX_ELEV
from tools.threed.render import (
    ELEV, HEX_SUN_DIR, PIXELS_PER_UNIT, SpriteCamera)
from tools.threed.sprite_kit import Body

TURN = math.pi / 12     # between two ways that a stroke may point
LEAF = 0.017, 0.007     # half a leaf, along its stroke and across it
LAP = 1.05          # of a leaf over the next, to leave no pixel between
ABOVE = 0.0003      # of one stroke over the one before
UP = PIXELS_PER_UNIT * math.cos(ELEV)       # px a unit of height
SHADE = 78          # alpha of a shadow on the ground

# The frame of a model seen by the eye, `draw("se")`: right, towards it
# on the ground, up the picture and out of it.
RIGHT = (math.cos(math.pi / 6), 0.5, 0.0)
TOWARDS = (0.5, -math.cos(math.pi / 6), 0.0)
UPWARDS = tuple(-math.sin(ELEV) * t + math.cos(ELEV) * z
                for t, z in zip(TOWARDS, (0, 0, 1)))
OUTWARDS = tuple(math.cos(ELEV) * t + math.sin(ELEV) * z
                 for t, z in zip(TOWARDS, (0, 0, 1)))
RISE = math.tan(ELEV)


class Chance:
    """Numbers in [0, 1) that are the same on any machine."""

    def __init__(self, name: str):
        self.state = 5381
        for c in name:
            self.state = (self.state * 33 + ord(c)) % 2 ** 31

    def __call__(self, lo=0.0, hi=1.0) -> float:
        self.state = (self.state * 1103515245 + 12345) % 2 ** 31
        return lo + (hi - lo) * ((self.state >> 8) % 65536) / 65536


def at(x: float, v: float, d: float = 0.0) -> tuple[float, float, float]:
    """The point seen at `x`, `v`, `d` nearer to the eye than the stem."""
    return (x * RIGHT[0] + d * TOWARDS[0], x * RIGHT[1] + d * TOWARDS[1],
            v + d * RISE)


def moved(p, *steps) -> tuple[float, float, float]:
    """`p` and each `(length, direction)` of `steps`."""
    return tuple(p[i] + sum(n * way[i] for n, way in steps)
                 for i in range(3))


def scaled(v, n: float):
    return tuple(n * c for c in v)


class Stroke:
    """A bar in the picture, risen by `turn` steps of `TURN`; `a` and `b`
    are half its length and width."""

    def __init__(self, x, z, long, wide, turn, tone):
        self.x, self.v = (x + 0.5) / PIXELS_PER_UNIT, (z - 0.5) / UP
        self.a, self.b = (n / 2 / PIXELS_PER_UNIT for n in (long, wide))
        self.along = c, s = math.cos(turn * TURN), math.sin(turn * TURN)
        self.tone = 0.01 * tone
        self.wide = self.a * abs(c) + self.b * abs(s)
        self.high = (self.a * abs(s) + self.b * abs(c)) / math.cos(ELEV)

    def spot(self, a: float, b: float) -> tuple[float, float]:
        """`x`, `v` of the place `a` along it and `b` across."""
        c, s = self.along
        return (self.x + a * c - b * s,
                self.v + (a * s + b * c) / math.cos(ELEV))


def depth(strokes: list[Stroke], x: float, v: float) -> float:
    """How far before the stem a crown as deep as wide reaches at `x`, `v`."""
    near = [c for c in strokes if abs(c.v - v) <= c.high] \
        or [min(strokes, key=lambda c: abs(c.v - v))]
    a, b = min(c.x - c.wide for c in near), max(c.x + c.wide for c in near)
    return 0.8 * math.sqrt(max((b - x) * (x - a), 0.0))


def leaves(stroke: Stroke, d) -> Iterator[list]:
    """The corners of the leaves of `stroke`, `d(x, v)` before the stem."""
    many, rows = (max(round(half / leaf + 0.01), 1) for half, leaf in
                  zip((stroke.a, stroke.b), LEAF))
    # half a leaf, along the stroke and across it
    a, b = stroke.a / many, stroke.b / rows
    c, s = stroke.along
    along = moved((0, 0, 0), (a * c, RIGHT), (a * s, UPWARDS))
    across = moved((0, 0, 0), (-b * s, RIGHT), (b * c, UPWARDS))
    for i in range(1 - many, many, 2):
        for j in range(1 - rows, rows, 2):
            x, v = stroke.spot(i * a, j * b)
            yield [moved(at(x, v, d(x, v)), (p, along), (q, across))
                   for p, q in ((-LAP, -LAP), (LAP, -LAP),
                                (LAP, LAP), (-LAP, LAP))]


def grow(name: str, spec) -> Body:
    """The tree that `spec`, an image of `trees.json`, shows."""
    m, chance = Body(), Chance(name)
    layers = [[Stroke(*c) for c in zip(*[iter(layer["strokes"])] * 6)]
              for layer in spec["layers"]]
    every = sum(layers, [])
    over = 0.0
    for strokes, layer in zip(layers, spec["layers"]):
        toned = []
        for stroke in strokes:
            over += ABOVE
            toned += [(stroke.tone + layer["grain"] * chance(-1.2, 1.2),
                       corners) for corners in leaves(
                stroke, lambda x, v: depth(every, x, v) + over)]
        toned.sort(key=lambda leaf: leaf[0])
        for k, (_, corners) in enumerate(toned):
            hues = layer["colours"][k * len(layer["colours"]) // len(toned)]
            # seen from behind too, where the sun looks
            m.face(corners, hues[int(len(hues) * chance())],
                   moved(corners[0], (-1.0, OUTWARDS)))
    return m


def shadow(rgba: np.ndarray, m: Body, camera: SpriteCamera) -> np.ndarray:
    """`rgba` with the shadow `m` throws on level ground under it: every
    corner of a face slid down the sunlight, in pixels."""
    size, cx, cy = camera.size, camera.cx, camera.cy
    sx, sy, sz = HEX_SUN_DIR
    squash = math.sin(HEX_ELEV)
    dark = np.zeros((size, size), bool)
    a = math.radians(-30)       # `draw("se")`
    alike: dict[tuple[int, int], list] = {}
    for pts, _, _ in m.faces:
        ends = [[float(v) for v in p] for p in pts]
        # often enough to leave no gap between the pixels
        grid = tuple(int(round(80 * max(math.dist(ends[e], ends[f]),
                                        math.dist(ends[g], ends[h])), 6)) + 2
                     for e, f, g, h in ((0, 1, 3, 2), (0, 3, 1, 2)))
        alike.setdefault(grid, []).append(ends)
    for (along, across_), faces in alike.items():
        corners = np.array(faces)
        for i in range(along + 1):
            for j in range(across_ + 1):
                u, v = i / along, j / across_
                s, p, z = ((corners[:, 0] * ((1 - u) * (1 - v))
                            + corners[:, 1] * (u * (1 - v))
                            + corners[:, 2] * (u * v)
                            + corners[:, 3] * ((1 - u) * v)).T)
                x = s * math.cos(a) - p * math.sin(a) - z * (sx / sz)
                y = s * math.sin(a) + p * math.cos(a) - z * (sy / sz)
                # whatever the last bit of a sine is (`solids.steady`)
                col = np.floor(np.round(cx + 64 * x, 6)).astype(int)
                row = np.floor(np.round(cy - 64 * squash * y, 6)).astype(int)
                seen = (0 <= row) & (row < size) & (0 <= col) & (col < size)
                dark[row[seen], col[seen]] = True
    out = rgba.copy()
    empty = dark & (rgba[..., 3] == 0)
    out[empty] = (0, 0, 0, SHADE)
    return out


def draw(m: Body, camera: SpriteCamera = SpriteCamera()) -> np.ndarray:
    return shadow(m.draw("se", camera), m, camera)
