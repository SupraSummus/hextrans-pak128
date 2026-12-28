"""The forest plantation: rows of young firs along the front, two grey
sheds, stacked logs on a red earth track, a felled tree among the stumps
and a few old firs left standing.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right.  The original draws no ground but its track, so the
engine's grass lies under the rest.
"""
from __future__ import annotations

import random

import numpy as np

from tools.threed.building_kit import ground
from tools.threed.factory_kit import log
from tools.threed.outline import distance
from tools.threed.plot import on_wall, sashes
from tools.threed.props import (
    along, fir, shade, tin_shed, tractor, turned_frame)
from tools.threed.render import Model
from tools.threed.snow import SNOW
from tools.threed.solids import add_frustum
from tools.threed.textures import cloud

from .ground import grain, lay

DIMS = (3, 3)
WOOD = turned_frame(DIMS, 120)
PLOT = WOOD, 1.86, 1.86

EARTH, DARK = (156, 104, 86), (104, 64, 52)
TRACKS = (((0.37, -1.04), (-0.11, -0.97), (-0.38, -0.75), (-0.38, -0.41),
           (-0.14, 0.02), (-0.02, 0.43), (-0.07, 0.82), (-0.13, 1.18),
           (-0.43, 1.23), (-0.73, 1.1), (-0.98, 0.87)),
          ((-0.38, -0.8), (-0.65, -0.97)),
          ((-0.38, -0.41), (-0.74, -0.34), (-0.96, -0.32)),
          ((-0.78, -0.26), (-0.62, 0.21), (-0.78, 0.36), (-0.96, 0.46)),
          ((-0.36, 0.06), (-0.52, -0.2)),
          ((-0.13, 1.18), (0.05, 1.4), (0.19, 1.58)))

BARK, FRESH, CUT = (178, 142, 62), (212, 182, 92), (236, 206, 100)
# Every place on the planting grid where a tree was cut.
STUMPS = ((-1.1, -1.71), (-1.41, -1.4), (-0.8, -1.72), (-1.72, -1.09),
          (-1.71, -0.78), (-1.41, -0.79), (-0.81, -0.5), (-1.1, 0.45),
          (-1.42, 0.45), (-1.11, 0.75), (-1.12, 1.05), (-0.8, 1.07),
          (-0.45, 1.06), (-0.5, 1.37), (-0.8, 1.37), (-0.49, 1.68),
          (-1.12, 1.68), (-1.74, 1.38), (-1.42, 1.69), (-1.73, 1.68),
          (0.13, 1.06), (0.44, 1.38), (0.13, 1.37), (0.45, 1.69), (0.13, 1.69),
          (-0.18, 1.68), (-0.48, 0.14))
GREEN, DEEP, RUSSET = (40, 80, 22), (28, 62, 12), (112, 108, 6)


def track(wx, wy, sx, sy, wz):
    """The rutted earth of the track; grass elsewhere."""
    s, p = WOOD.local(wx, wy)
    n = grain(sx, sy)
    off = np.min([distance(t, s, p) for t in TRACKS], axis=0) \
        + 0.05 * (cloud(s, p, 0.12) - 0.5)
    rgb = lay(np.repeat(np.array(EARTH, float)[None], len(s), 0), DARK,
              1.8 * cloud(s, p, 0.16, 1) - 0.6)
    return rgb * (0.86 + 0.28 * n)[:, None], off < 0.085


def stack(model, s0, s1, p0, p1, rows, *, across=False, r=0.031):
    """Logs in level rows, along `s` or `across` it."""
    f = along(WOOD, 0, 0, 90) if across else WOOD
    if across:
        s0, s1, p0, p1 = p0, p1, -s1, -s0
    rng = random.Random(f"{s0} {p0}")
    n = int((p1 - p0) / (2 * r))
    for row in range(rows):
        for k in range(n - row):
            at = ((s0 + s1) / 2 + rng.uniform(-0.012, 0.012),
                  p0 + r * (2 * k + 1 + row), r * (1 + 1.75 * row))
            bark = shade(BARK, 1.25 if k % 2 else 0.8)
            log(model, f, *at, s1 - s0, r, 6, bark=bark, end=shade(BARK, 0.75))
            log(model, f, *at, s1 - s0 + 0.006, 0.72 * r, 6, end=CUT)


def felled(model, s, p, a, length, r, colour):
    """A fir on its side, its foot at `(s, p)`, its top `a` degrees from
    `s`."""
    f, tree = along(WOOD, s, p, a), Model()
    fir(tree, WOOD, 0, 0, length, r=r, colour=colour)
    first = len(model.verts)
    for x, y, z in tree.verts:
        up, across = WOOD.local(x, y)
        model.verts.append(f.world(z, across, max(0.0, 0.1 + 0.62 * up)))
    model.quads += [(*(first + i for i in q[:4]), *q[4:]) for q in tree.quads]


def sheds(model):
    s0, s1, p0, p1 = 0.1, 0.48, -1.62, -1.12
    tin_shed(model, WOOD, s0, s1, p0, p1, 0.22, 0.3)
    for face, wall in (("s", s1), ("back s", s0)):
        sashes(model, WOOD, face, wall, (-1.49, -1.25), 0.15, 0.09, 0.08,
               cols=4, glass=(222, 216, 250), frame=(140, 128, 140))
    for face, wall in (("back p", p1), ("p", p0)):
        on_wall(model, WOOD, face, wall, [0.3], 0.11, 0.0, 0.17, (48, 40, 38))
    tin_shed(model, WOOD, -0.52, -0.14, -1.66, -1.12, 0.24, 0.31, open_end=True)
    tractor(model, WOOD, -0.34, -1.1, (206, 22, 26), (176, 178, 184), a=90)


def keep_colour(model, start):
    """The quads from `start` on look the same in winter."""
    for q in model.quads[start:]:
        if q[7]:
            q[7].winter = q[7]


def forest_plantation(snow=False):
    model = Model()
    ground(model, PLOT, track)
    sheds(model)
    stack(model, -1.12, -0.74, -1.36, -0.73, 4)
    stack(model, -1.66, -1.04, -0.5, -0.04, 4, across=True)
    stack(model, -1.54, -0.9, 0.0, 0.42, 4, across=True)
    stack(model, -0.1, 0.12, -0.68, -0.09, 2)
    for s, p, a, l in ((-0.26, 0.92, 90, 0.42), (-0.37, 0.8, 90, 0.26),
                       (0.03, 0.65, 0, 0.42), (0.02, 0.87, 0, 0.22),
                       (0.29, 1.3, 45, 0.72), (0.25, 1.42, 45, 0.72)):
        log(model, along(WOOD, s, p, a), 0, 0, 0.028, l, 0.028, bark=FRESH,
            end=CUT)
    kept = len(model.quads)
    # Snowed under it is white, though it faces the ground.
    felled(model, -0.83, 0.95, -43, 0.98, 0.34,
           tuple(1.7 * SNOW) if snow else DEEP)
    keep_colour(model, kept)
    for s, p in STUMPS:
        add_frustum(model, WOOD, s, p, 0.034, 0.028, 0.0, 0.045, (96, 66, 20),
                    n=7)
        add_frustum(model, WOOD, s, p, 0.028, 0.028, 0.045, 0.049, CUT, n=7)
        if snow:        # it hides them
            add_frustum(model, WOOD, s, p, 0.05, 0.042, 0.0, 0.085, SNOW, n=9)
    standing = len(model.quads)
    # The young rows, closer behind one another towards `+p`.
    rng = random.Random(9)
    for i, s in enumerate((1.71, 1.41, 1.11, 0.81)):
        for k in range(11):
            p = -1.69 + 0.33 * k
            if p < (-9, -0.7, -0.1, 0.5)[i]:
                continue
            fir(model, WOOD, s + rng.uniform(-0.03, 0.03), p,
                rng.uniform(0.86, 1.0), r=0.22,
                colour=RUSSET if (i, k) in ((1, 9), (2, 6)) else
                shade(GREEN, rng.uniform(0.85, 1.15)), seed=10 * i + k)
    for s, p, h, c in ((-1.36, -1.66, 1.26, DEEP), (-1.38, -1.05, 1.0, GREEN),
                       (-1.38, 0.79, 1.25, DEEP), (-1.4, 1.4, 1.0, GREEN),
                       (-0.76, 1.55, 1.27, DEEP)):
        fir(model, WOOD, s, p, h, r=0.25, colour=c)
    # As pak128 has it, no snow stays on the standing firs.
    keep_colour(model, standing)
    return model
