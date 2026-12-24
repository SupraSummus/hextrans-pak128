"""CASTLE_0: two half-timbered houses, a low wing between them and a
chapel round a court, a bartizan on every corner, among birches."""
from __future__ import annotations

import math

from tools.threed.building_kit import wall_quad
from tools.threed.drawn import fine_tiles
from tools.threed.plot import on_wall, plate
from tools.threed.props import along, pitched, plot_ground, turned_frame
from tools.threed.render import Model
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_prism, add_spheroid)
from tools.threed.textures import render_coat, timbered, yard
from tools.threed.trees import tree

DIMS = (3, 3)
# The original's square; `Site.shrink` brings it inside the hexes.
PLOT = (turned_frame(DIMS, 60), 1.86, 1.86)
CREAM, PINK = (308, 266, 210), (252, 222, 222)
TILES, PINK_TILES = (246, 104, 108), (252, 122, 154)
PLASTER, BEAM = (244, 226, 208), (126, 74, 58)
STONE = (232, 228, 226)
BIRCH = (240, 238, 232)
# The crown of a birch, lowest and widest at its rim.
HANGING = ((0.0, 0.92), (0.28, 1.0), (0.6, 0.9), (0.84, 0.55), (1.0, 0.04))
GLASS, LEAD = (92, 118, 160), (92, 88, 92)
JETTY, EAVE = 0.76, 0.94


def lights(model, fr, side, wall, at, w, z, h):
    """Leaded windows in stone frames."""
    on_wall(model, fr, side, wall, at, w + 0.03, z - 0.015, z + h + 0.015,
            LEAD, 0.005)
    d = w / 4 + 0.004
    on_wall(model, fr, side, wall, [t + q for t in at for q in (-d, d)],
            w / 2 - 0.012, z, z + h, GLASS, 0.008)


def house(model, fr, s0, s1, p0, p1, ridge, wall=CREAM):
    """Plastered walls under a jettied storey of timber and a hipped
    roof, its ridge along `s`."""
    add_block(model, fr, s0, s1, p0, p1, 0.0, JETTY, wall,
              side_shader=render_coat(fr, wall, stain=0.16))
    o = 0.03
    pitched(model, fr, s0 - o, s1 + o, p0 - o, p1 + o, EAVE, ridge,
            timbered(fr, PLASTER, BEAM, t=0.075, z=0.09, z0=JETTY, w=0.24),
            TILES, z0=JETTY, wall_colour=PLASTER, over=0.04, hip=0.24,
            tiles=fine_tiles)
    for side, a, b, at in (("p", s0, s1, p0), ("back p", s0, s1, p1),
                           ("s", p0, p1, s1), ("back s", p0, p1, s0)):
        n = max(2, round((b - a) / 0.27))
        spots = [a + (b - a) * (k + 0.5) / n for k in range(n)]
        lights(model, fr, side, at, spots[1:] if side == "p" else spots, 0.1,
               0.52, 0.17)
        lights(model, fr, side, at, spots[1::2], 0.09, 0.27, 0.14)
        lights(model, fr, side, at, spots[1::3], 0.08, 0.07, 0.1)


def bartizan(model, fr, s, p, *, z=0.94):
    """A little round turret on a corner, under a stone cap."""
    grey = (156, 150, 140)
    add_frustum(model, fr, s, p, 0.03, 0.07, z - 0.12, z, PLASTER, n=8)
    add_frustum(model, fr, s, p, 0.07, 0.07, z, z + 0.24, PLASTER, n=8,
                side_shader=timbered(fr, PLASTER, BEAM, t=0.06, z=0.12, z0=z,
                                     w=0.22))
    for k in range(4):
        f = along(fr, s, p, 90 * k + 22.5)
        wall_quad(model, f, (0.066, -0.018), (0.066, 0.018), z + 0.1, z + 0.2,
                  0.004, (70, 72, 90), (-1, 0))
    add_frustum(model, fr, s, p, 0.1, 0.065, z + 0.23, z + 0.31, grey, n=8)
    add_frustum(model, fr, s, p, 0.065, 0.016, z + 0.31, z + 0.48,
                (142, 138, 128), n=8)
    add_spheroid(model, fr, s, p, z + 0.49, 0.02, (236, 196, 60), rings=3,
                 n=6)


def chapel(model, fr):
    """A tall nave with a polygonal end, under one steep roof."""
    s0, s1, p0, p1 = 0.36, 1.46, 0.2, 0.9
    end, mid, half = 1.78, 0.56, 0.17
    top, ridge = 0.98, 1.46
    plan = [(s0, p0), (s1, p0), (end, mid - half), (end, mid + half),
            (s1, p1), (s0, p1)]
    add_prism(model, fr, plan, 0.0, top, PINK,
              side_shader=render_coat(fr, PINK, stain=0.14))
    # Quoins up the corners, a stone string below the arched windows.
    for s, p in plan[1:5]:
        for k in range(16):
            r = 0.03 if k % 2 else 0.02
            add_block(model, fr, s - r, s + r * 0.4, p - r, p + r, k * 0.06,
                      k * 0.06 + 0.05, STONE if k % 2 else (170, 160, 164))
    for a, b in zip(plan, plan[1:]):
        n = math.dist(a, b)
        f = along(fr, *a, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
        wall_quad(model, f, (0, 0), (n, 0), 0.46, 0.5, 0.012, STONE, (0, 1))
        bays = max(1, round(n / 0.3))
        for k in range(bays):
            t = n * (k + 0.5) / bays
            arched(model, f, t, 0.13, 0.56, 0.86, STONE, 0.005)
            arched(model, f, t, 0.08, 0.58, 0.835, GLASS, 0.008)
            wall_quad(model, f, (t - 0.05, 0), (t + 0.05, 0), 0.24, 0.36, 0.008,
                      (96, 70, 84), (0, 1))
    # The roof hips down to every side of the end.
    c0, c1 = (s0, mid), (1.24, mid)
    eaves = [(s0, p0 - 0.05), (s1 + 0.02, p0 - 0.05),
             (end + 0.05, mid - half - 0.02), (end + 0.05, mid + half + 0.02),
             (s1 + 0.02, p1 + 0.05), (s0, p1 + 0.05)]
    low = fr.world(1.0, mid, 0.0)
    planes = [(eaves[0], eaves[1], c1, c0), (eaves[1], eaves[2], c1),
              (eaves[2], eaves[3], c1), (eaves[3], eaves[4], c1),
              (eaves[4], eaves[5], c0, c1)]
    for pts in planes:
        def high(q):
            return ridge if q in (c0, c1) else top - 0.03
        g = along(fr, *pts[0], math.degrees(math.atan2(
            pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])))
        add_face(model, [fr.world(*q, high(q)) for q in pts], PINK_TILES,
                 outward=low, shader=fine_tiles(g, PINK_TILES))
    add_face(model, [fr.world(s0, p0, top), fr.world(s0, p1, top),
                     fr.world(s0, mid, ridge)], PINK, outward=low)
    g = along(fr, s0, p1, -90)
    for t, z0, z1 in ((0.17, 0.56, 0.86), (0.51, 0.56, 0.86),
                      (0.34, 1.04, 1.26)):
        arched(model, g, t, 0.13, z0, z1, STONE, 0.005)
        arched(model, g, t, 0.08, z0 + 0.02, z1 - 0.025, GLASS, 0.008)
    bartizan(model, fr, 1.2, mid - 0.03, z=1.38)


def arched(model, f, t, w, z0, z1, colour, off):
    """A round-headed plate at `t` along the wall `p = 0` of a frame."""
    r = w / 2
    plate(model, f, "p", 0.0, [(t - r, z0), (t + r, z0)] + [
        (t + r * math.cos(math.pi * k / 8), z1 - r + r * math.sin(
            math.pi * k / 8)) for k in range(9)], colour, off=off)


def castle():
    model = Model()
    fr = PLOT[0]
    plot_ground(model, PLOT, DIMS, yard(
        fr, (116, 138, 48), blotch=0.36, grain=0.3, zones=(
            (-0.6, 0.4, 0.0, 0.85, (150, 132, 98)),)))
    # The rear wing first: lower, its ridge across those of the houses.
    side = along(fr, 0.0, 0.0, 90)
    add_block(model, fr, -1.16, -0.56, -0.1, 0.9, 0.0, 0.84, CREAM,
              side_shader=render_coat(fr, CREAM))
    pitched(model, side, -0.1, 0.95, 0.56, 1.16, 0.84, 1.24,
            render_coat(fr, CREAM), (214, 62, 66), z0=0.6, wall_colour=CREAM,
            tiles=fine_tiles)
    lights(model, fr, "back p", 0.95, (-0.97,), 0.1, 0.5, 0.17)
    lights(model, fr, "back p", 0.9, (-0.97,), 0.09, 0.2, 0.14)
    lights(model, fr, "s", -0.56, (0.2, 0.42, 0.64), 0.1, 0.5, 0.2)
    lights(model, fr, "back s", -1.16, (0.15, 0.4, 0.65), 0.1, 0.5, 0.17)
    lights(model, fr, "back s", -1.16, (0.15, 0.4, 0.65), 0.09, 0.2, 0.14)
    add_block(model, fr, -1.2, -0.52, 0.42, 0.47, 0.8, 0.9, PLASTER)
    for s0, s1, z0, z1 in ((-1.2, -0.86, 0.86, 1.3), (-0.52, -0.86, 0.86, 1.3)):
        gable = [fr.world(s, p, z) for p in (0.42, 0.47) for s, z in
                 ((s0, z0), (s1, z1))]
        add_face(model, [gable[0], gable[1], gable[3], gable[2]],
                 (250, 206, 170), outward=fr.world(-0.86, 0.45, 0.0))
        for p in (0.42, 0.47):
            add_face(model, [fr.world(s0, p, z0), fr.world(s1, p, z1),
                             fr.world(s1, p, 0.8), fr.world(s0, p, 0.8)],
                     (250, 206, 170), outward=fr.world(s0, 0.445, 0.9))
    house(model, fr, -1.18, 0.33, -0.84, -0.04, 1.62)
    house(model, fr, -0.78, 0.42, 0.84, 1.66, 1.64, wall=(236, 190, 108))
    # The gallery that closes the court.
    add_block(model, fr, -0.06, 0.2, -0.04, 0.86, 0.0, 0.6, PINK,
              side_shader=render_coat(fr, PINK))
    pitched(model, side, -0.04, 0.86, -0.2, 0.06, 0.6, 0.76,
            render_coat(fr, PINK), (196, 66, 84), z0=0.55, wall_colour=PINK,
            over=0.02, tiles=fine_tiles)
    on_wall(model, fr, "s", 0.2, (0.06, 0.24), 0.07, 0.44, 0.56, (72, 60, 76))
    lights(model, fr, "s", 0.2, (0.06, 0.24), 0.08, 0.14, 0.14)
    chapel(model, fr)
    for s, p in ((0.3, -0.8), (-1.14, -0.8), (-1.14, -0.1), (0.3, -0.08),
                 (0.38, 0.9), (0.38, 1.62), (-0.74, 1.62), (-1.12, 0.86)):
        bartizan(model, fr, s, p)
    light, mid, deep = (100, 138, 74), (82, 126, 56), (58, 122, 42)
    for s, p, h, r, colour in (
            (-1.37, -1.58, 1.4, 0.36, (98, 130, 76)),
            (-0.82, -1.62, 1.32, 0.29, deep), (-0.58, -1.36, 0.85, 0.17, mid),
            (0.68, -1.62, 0.8, 0.29, (66, 104, 48)),
            (1.42, -1.55, 1.02, 0.36, (54, 124, 46)),
            (1.3, -0.95, 1.36, 0.33, light), (1.64, -0.86, 1.12, 0.26, mid),
            (1.72, -0.5, 1.06, 0.29, light), (1.62, 0.98, 1.3, 0.32, deep),
            (1.0, 1.5, 1.36, 0.4, mid), (-1.6, -0.5, 1.3, 0.36, light),
            (-1.55, 0.3, 1.2, 0.34, mid)):
        tree(model, fr, s, p, h, 1.2 * r, colour, HANGING, foot=0.38,
             bark=BIRCH, hang=4.0, airy=True)
    return model
