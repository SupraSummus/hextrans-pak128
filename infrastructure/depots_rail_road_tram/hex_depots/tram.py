"""The tram depot: a low crooked shed of white stone under one lump of a
tiled roof."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.plot import limb, on_wall
from tools.threed.props import along
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.textures import masonry, roofing

from .shell import INSIDE, panel, shade_floor, wall

STONE, TILES = (250, 244, 226), (176, 104, 66)
DOOR = (100, 24, 34)
# The plan and the height of its eaves, from the left of the exit round.
RING = ((-0.27, -0.42, 0.2), (0.22, -0.42, 0.2), (0.38, 0.0, 0.26),
        (0.5, 0.4, 0.2), (0.2, 0.48, 0.24), (-0.08, 0.52, 0.2),
        (-0.17, 0.62, 0.19), (-0.56, 0.56, 0.19), (-0.42, 0.1, 0.27))
MIDDLE = (0.02, 0.14, 0.42)


def depot(model, fr: Frame):
    shade_floor(model, fr, -0.27, 0.22, -0.42, 0.45, -0.2)
    ring = [np.array(q) for q in RING]
    top = np.array(MIDDLE)
    for k, (a, b) in enumerate(zip(ring, ring[1:] + ring[:1])):
        run = b[:2] - a[:2]
        length = math.hypot(*run)
        f = along(fr, *a[:2], math.degrees(math.atan2(run[1], run[0])))
        coat = masonry(f, STONE, h=0.035, w=0.06, vary=0.13, joint=0.95)
        line = [(0.0, float(a[2])), (length, float(b[2]))]
        door = [(0.13, 0.18), (length - 0.02, 0.18)] if k == 0 else None
        wall(model, f, 0.0, length, 0.0, line, STONE, door=door,
             top_shader=coat, inside=INSIDE)
        if door:
            for s, w in ((0.035, 0.05), (0.09, 0.05)):   # folded leaves
                on_wall(model, f, "p", -0.012, (s,), w, 0.0, 0.18, DOOR)
                on_wall(model, f, "p", -0.012, (s,), w * 0.6, 0.11, 0.16,
                        (150, 138, 140), 0.01)
            add_block(model, f, 0.12, 0.145, -0.02, 0.03, 0.0, 0.2,
                      (196, 188, 178))

    # The roof, steep at the eaves and flat on top.
    out = [np.array([*(q[:2] + (q[:2] - top[:2]) * 0.07), q[2] + 0.004])
           for q in ring]
    mid = [np.array([*(top[:2] + (q[:2] - top[:2]) * 0.52),
                     q[2] + (top[2] - q[2]) * 0.62]) for q in ring]
    inside = fr.world(*top[:2], 0.1)
    for i in range(len(ring)):
        j = (i + 1) % len(ring)
        run = ring[j][:2] - ring[i][:2]
        f = along(fr, *top[:2], math.degrees(math.atan2(run[1], run[0])))
        tiles = roofing(f, TILES, course=0.045, tab=0.03, vary=0.5)
        for face in ((out[i], out[j], mid[j]), (out[i], mid[j], mid[i]),
                     (mid[i], mid[j], top)):
            add_face(model, [fr.world(*q) for q in face], TILES,
                     outward=inside, shader=tiles)
    for s in (0.27, -0.03, -0.33):
        limb(model, fr, [(s, 0.28, 0.26), (s, 0.28, 0.36)], 0.018,
             (52, 58, 68))
    for s in (0.21, 0.0, -0.21):
        light(model, fr, s, -0.17, out, mid, top)


def light(model, fr: Frame, s, p, out, mid, top):
    """A pane of roof glass, as high as the roof under it."""
    faces = [face for i in range(len(out)) for j in ((i + 1) % len(out),)
             for face in ((out[i], out[j], mid[j]), (out[i], mid[j], mid[i]),
                          (mid[i], mid[j], top))]
    pts = [(s - 0.05, p - 0.03), (s + 0.03, p - 0.03), (s + 0.05, p + 0.015),
           (s - 0.03, p + 0.015)]
    add_face(model, [fr.world(*q, 0.012 + height(faces, *q)) for q in pts],
             (80, 92, 104), outward=fr.world(s, p, 0.0))


def height(faces, s, p):
    """Of the triangles `faces` over the plan point `(s, p)`."""
    for (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) in faces:
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        u = ((s - x0) * (y2 - y0) - (x2 - x0) * (p - y0)) / area
        v = ((x1 - x0) * (p - y0) - (s - x0) * (y1 - y0)) / area
        if min(u, v, 1 - u - v) > -1e-9:
            return z0 + u * (z1 - z0) + v * (z2 - z0)
    raise ValueError("not under the roof")
