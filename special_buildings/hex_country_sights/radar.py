"""MILITARY_RADAR: a white dish on a round tower, two panels of solar
cells and two huts under camouflage nets on a small dirt yard."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import wall_quad
from tools.threed.plot import limb
from tools.threed.props import (
    person, plot_ground, plot_of, shade, shrub)
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_solid, ngon)
from tools.threed.textures import sheeting, weathered, yard
from tools.threed.trees import tree

DIMS = (1, 1)
PLOT = plot_of(DIMS, (120, 0.62, 0.62))
NET, NET_DARK = (156, 142, 70), (104, 94, 52)
DARK = (52, 46, 32)
DISH = (-0.08, -0.24)


def hut(model, fr, s0, s1, p0, p1, h):
    """A shed of dark boards under a sagging net."""
    net = weathered(NET, NET_DARK, size=0.05, share=0.5)
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, DARK,
              side_shader=sheeting(fr, (66, 56, 34), pitch=0.05, depth=0.5))
    ring = [(s0, p0), (s1, p0), (s1, p1), (s0, p1)]
    add_solid(model, [fr.world(s, p, h - 0.02) for s, p in
                      ((s0 - 0.015, p0 - 0.015), (s1 + 0.015, p0 - 0.015),
                       (s1 + 0.015, p1 + 0.015), (s0 - 0.015, p1 + 0.015))],
              [fr.world(s, p, h + 0.012) for s, p in ring], NET,
              top_shader=net, side_shader=net)


def dish(model, fr, s, p, z, r, depth):
    """A shallow bowl that looks straight up, its rim at height `z`."""
    n, white = 28, (240, 243, 248)
    rings = [[fr.world(a, b, z - depth * (1 - k * k))
              for a, b in ngon(s, p, r * k + 1e-4, n)]
             for k in (0.0, 0.25, 0.5, 0.75, 1.0)]
    high, low = fr.world(s, p, 9), fr.world(s, p, -9)
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            face = [a[i], a[j], b[j], b[i]]
            add_face(model, face, white, outward=low)
            under = [(x, y, v - 0.012) for x, y, v in face]
            add_face(model, under, (112, 116, 112), outward=high)
    # The receiver on its three legs.
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.4
        limb(model, fr, [(s + 0.6 * r * math.cos(a), p + 0.6 * r * math.sin(a),
                          z - depth * 0.64), (s, p, z + 0.02)], 0.008,
             (128, 104, 90))
    add_frustum(model, fr, s, p, 0.03, 0.035, z, z + 0.02, (30, 90, 30), n=8)
    add_frustum(model, fr, s, p, 0.035, 0.004, z + 0.02, z + 0.05,
                (20, 84, 20), n=8)


def solar_panel(model, fr, s, p):
    """A tilted panel whose low edge starts at `(s, p)` and runs along
    `s`, on two props."""
    w, back, low, high = 0.31, 0.2, 0.03, 0.22
    cells = (30, 116, 168)

    def paint(wx, wy, sx, sy):
        a, b = fr.local(wx, wy)
        rgb = np.repeat(np.array(cells, float)[None], len(a), 0)
        seam = (((a - s) / 0.052) % 1.0 < 0.16) \
            | (((b - p) / 0.034) % 1.0 < 0.18)
        rgb[seam] *= 0.86
        return rgb, np.ones(len(a), bool)
    face = [fr.world(s, p, low), fr.world(s + w, p, low),
            fr.world(s + w, p + back, high), fr.world(s, p + back, high)]
    mid = (s + w / 2, p + back / 2)
    add_face(model, face, cells, outward=fr.world(*mid, -9), shader=paint)
    add_face(model, [(x, y, z - 0.008) for x, y, z in face], (96, 94, 90),
             outward=fr.world(*mid, 9))
    for a in (s + 0.03, s + w - 0.03):
        limb(model, fr, [(a, p + back - 0.02, 0.0),
                         (a, p + back - 0.02, high - 0.02)], 0.014,
             (70, 62, 50))


def radar():
    model = Model()
    fr = PLOT[0]
    s, p = DISH
    plot_ground(model, PLOT, DIMS, yard(
        fr, (96, 84, 62), blotch=0.4, grain=0.4, zones=(
            (-0.62, 0.62, -0.62, -0.5, (96, 100, 58)),
            (0.54, 0.62, -0.62, 0.62, (156, 154, 128))),
        discs=((0.06, -0.42, 0.2, (190, 126, 78)),
               (-0.28, -0.5, 0.1, (92, 140, 40)),
               (0.3, -0.54, 0.09, (104, 138, 44)),
               (0.42, -0.02, 0.17, (52, 54, 34)))))
    hut(model, fr, -0.56, -0.14, 0.17, 0.52, 0.22)
    hut(model, fr, 0.16, 0.52, 0.18, 0.59, 0.22)
    # Generator, stores and the mast between them.
    add_block(model, fr, -0.1, 0.04, 0.27, 0.48, 0.0, 0.21, (20, 48, 20),
              top_shader=speckle_shader((6, 92, 10)))
    add_block(model, fr, -0.14, 0.05, -0.05, 0.12, 0.0, 0.12, (44, 56, 46))
    add_block(model, fr, 0.1, 0.15, 0.0, 0.1, 0.0, 0.07, (104, 96, 50))
    limb(model, fr, [(0.0, 0.46, 0.0), (0.0, 0.46, 0.8)], 0.014, (44, 28, 26))
    limb(model, fr, [(0.36, 0.56, 0.22), (0.3, 0.64, 0.26)], 0.02,
         (20, 76, 84))
    # The tower: camouflaged drums on a dark ring.
    for r0, r1, z0, z1, colour in (
            (0.15, 0.15, 0.0, 0.05, (58, 48, 38)),
            (0.12, 0.125, 0.05, 0.25, (92, 86, 64)),
            (0.135, 0.15, 0.25, 0.345, (58, 54, 40))):
        add_frustum(model, fr, s, p, r0, r1, z0, z1, colour, n=18,
                    side_shader=weathered(colour, shade(colour, 0.5),
                                          size=0.05))
    dish(model, fr, s, p, 0.47, 0.262, 0.12)
    solar_panel(model, fr, -0.6, -0.42)
    solar_panel(model, fr, 0.24, -0.43)
    for a, b in ((-0.35, -0.3), (0.02, -0.12), (0.0, -0.58)):
        add_frustum(model, fr, a, b, 0.024, 0.024, 0.0, 0.06, (62, 20, 16),
                    n=8)
    for a, b, k in ((0.1, 0.18, 3), (0.2, 0.08, 1)):
        person(model, fr, a, b, k=k)
    tree(model, fr, -0.52, 0.18, 0.58, 0.15, (92, 98, 44), foot=0.15)
    shrub(model, fr, -0.52, -0.55, 0.06, colour=(44, 60, 32))
    wall_quad(model, fr, (0.52, 0.33), (0.52, 0.43), 0.0, 0.15, 0.006,
              (36, 26, 22), (-1, 0))
    return model
