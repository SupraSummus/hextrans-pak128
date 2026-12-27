"""RUIN_0: a small castle, whole in spite of its name: battlements and
eight towers round a hall and a keep, on a wooded square."""
from __future__ import annotations

import math

from tools.threed.building_kit import ground, wall_quad
from tools.threed.laid import fieldstone
from tools.threed.plot import gabled, lathe, limb, on_wall
from tools.threed.props import along, plot_of, shade
from tools.threed.render import Model
from tools.threed.sights import arch_door, crenels, ring_crenels
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_prism, add_roof, add_spheroid, ngon)
from tools.threed.special_colours import LAMP_WHITE
from tools.threed.textures import render_coat, stripes, yard
from tools.threed.trees import BROAD, MOUND, SKIRTS, tree

DIMS = (2, 2)
PLOT = plot_of(DIMS, (120, 1.24, 1.24))
STONE, PALE, DARK = (112, 120, 116), (164, 174, 164), (34, 38, 42)
ROOF, CONE = (178, 86, 66), (212, 112, 74)
WALK = 0.44
# The ring of the curtain wall, a tower standing on most of its corners.
RING = [(-0.95, -0.85), (0.5, -0.85), (0.9, -0.5), (0.78, 0.2), (0.78, 1.05),
        (-0.95, 1.05)]


def stone(fr, colour=STONE):
    return fieldstone(fr, colour)


def smooth(fr):
    """The dressed stone of battlements and tower heads."""
    return render_coat(fr, PALE, stain=0.25)


def curtain(model, fr, a, b):
    """A length of battlements on a string course."""
    length = math.dist(a, b)
    f = along(fr, *a, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
    add_block(model, f, 0.0, length, 0.0, 0.1, 0.0, WALK, STONE,
              side_shader=stone(f), top_shader=stone(f, shade(STONE, 0.8)))
    for z in (0.26, 0.36):
        add_block(model, f, 0.0, length, -0.014, 0.0, z, z + 0.016, PALE,
                  side_color=PALE)
    crenels(model, f, 0.0, length, -0.01, 0.1, WALK, PALE, h=0.06, t=0.03,
            pitch=0.13, shader=smooth(f))


def square_tower(model, fr, s, p, w, h):
    """A shaft under a wider battlemented head."""
    add_block(model, fr, s - w, s + w, p - w, p + w, 0.0, h - 0.2, STONE,
              side_shader=stone(fr))
    o, t = w + 0.025, 0.035
    z0, z1 = h - 0.2, h - 0.06
    add_block(model, fr, s - o, s + o, p - o, p + o, z0, h - 0.13, PALE,
              side_shader=smooth(fr), top_shader=stone(fr, STONE))
    for a, b, c, d in ((-o, o, -o, t - o), (-o, o, o - t, o),
                       (-o, t - o, -o, o),
                       (o - t, o, -o, o)):
        add_block(model, fr, s + a, s + b, p + c, p + d, h - 0.13, z1, PALE,
                  side_shader=smooth(fr))
    crenels(model, fr, s - o, s + o, p - o, p + o, z1, PALE, h=0.06, t=t,
            pitch=0.12, shader=smooth(fr))
    for side, at, ts in (("p", p - w, s), ("back p", p + w, s),
                         ("s", s + w, p), ("back s", s - w, p)):
        on_wall(model, fr, side, at, (ts - 0.06, ts + 0.05), 0.03, z0 - 0.06,
                z0 - 0.02, DARK)
        on_wall(model, fr, side, at, (ts,), 0.03, 0.2, 0.28, DARK)


def turret(model, fr, s, p, r, foot, eave, apex, n=14):
    """A banded turret under a cone."""
    rings, z = [(foot, r, STONE)], foot + 0.03
    while z < eave - 0.06:
        rings += [(z, 1.08 * r, PALE), (z + 0.03, 0.96 * r, STONE)]
        z += 0.065
    rings += [(eave - 0.05, r, DARK), (eave, 1.62 * r, CONE), (apex, 0.0, None)]
    lathe(model, fr, s, p, rings, n=n)


def great_tower(model, fr):
    """The round one at the corner, a drum on its gallery."""
    s, p = 1.05, -0.44
    wall = stone(fr)
    add_frustum(model, fr, s, p, 0.135, 0.135, 0.0, 0.66, STONE, n=20,
                side_shader=wall)
    lathe(model, fr, s, p, [
        (0.66, 0.135, STONE), (0.71, 0.175, PALE), (0.77, 0.175, None)], n=20)
    ring_crenels(model, fr, s, p, 0.175, 0.77, PALE, n=10, h=0.05)
    turret(model, fr, s, p, 0.09, 0.74, 1.1, 1.4, n=20)
    # The terrace between it and the square tower, planted.
    add_prism(model, fr, ngon(0.72, -0.62, 0.27, 16), 0.0, 0.4, STONE,
              side_shader=wall)
    add_frustum(model, fr, 0.72, -0.62, 0.285, 0.285, 0.33, 0.345, PALE, n=16)
    ring_crenels(model, fr, 0.72, -0.62, 0.28, 0.4, PALE, n=14, h=0.05)
    tree(model, fr, 0.72, -0.62, 0.3, 0.17, (40, 190, 36), MOUND, z=0.4,
         foot=0.0)


def hall(model, fr):
    s0, s1, p0, p1 = -0.33, 0.25, -0.23, 0.58
    gabled(model, fr, s0, s1, p0, p1, 0.63, 1.12, STONE, ROOF, ridge_on="p",
           coat=stone(fr), over=0.03, tiles=slats)
    for side, at in (("p", p0), ("back p", p1)):
        on_wall(model, fr, side, at, [s0 + 0.09 + 0.1 * k for k in range(5)],
                0.045, 0.3, 0.58, DARK)
        on_wall(model, fr, side, at, [(s0 + s1) / 2], s1 - s0, 0.605, 0.625,
                PALE, 0.012)
    for side, at in (("s", s1), ("back s", s0)):
        on_wall(model, fr, side, at, [p0 + 0.12 + 0.14 * k for k in range(5)],
                0.05, 0.32, 0.5, DARK)
    for s in (s0, s1):
        for p in (p0, p1):
            turret(model, fr, s, p, 0.052, 0.36, 0.77, 0.97)
    # A lean-to against the side.
    add_roof(model, along(fr, 0, 0, 90), 0.0, 0.3, -0.45, -0.25, 0.3, 0.52,
             0.02, CONE, shader=stripes(fr, CONE, shade(CONE, 0.8), pitch=0.05))


def slats(fr, colour):
    """Boards along the ridge, every other one darker."""
    return stripes(fr, colour, shade(colour, 0.8), pitch=0.018, along="p")


def tall_house(model, fr):
    """The keep, jettied under its steep roof, and the tower behind."""
    s0, s1, p0, p1 = -0.52, -0.3, 0.45, 0.69
    add_block(model, fr, s0, s1, p0, p1, 0.0, 1.14, STONE,
              side_shader=stone(fr))
    o = 0.03
    add_block(model, fr, s0 - 0.012, s1 + 0.012, p0 - 0.012, p1 + 0.012, 1.02,
              1.04, (204, 184, 190))
    gabled(model, fr, s0 - o, s1 + o, p0 - o, p1 + o, 1.3, 1.62, PALE,
           ROOF, ridge_on="p", z0=1.12, coat=stone(fr, PALE), over=0.025,
           tiles=slats)
    mid = (s0 + s1) / 2
    for p in (p0 - o, p1 + o):
        limb(model, fr, [(mid, p, 1.62), (mid, p, 1.75)], 0.014, (52, 24, 36))
    for side, at, a, b in (("p", p0, s0, s1), ("back p", p1, s0, s1),
                           ("s", s1, p0, p1), ("back s", s0, p0, p1)):
        spots = (a + 0.06, b - 0.06)
        on_wall(model, fr, side, at, spots, 0.03, 1.18, 1.24, DARK, o + 0.006)
        on_wall(model, fr, side, at, spots, 0.035, 0.78, 0.88, DARK)
        on_wall(model, fr, side, at, [(a + b) / 2], 0.035, 0.5, 0.6, DARK)
    s0, s1, p0, p1 = -0.32, -0.07, 0.6, 0.86
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.86, STONE,
              side_shader=stone(fr))
    add_block(model, fr, s0 - o, s1 + o, p0 - o, p1 + o, 0.84, 1.0, PALE,
              side_shader=stone(fr, PALE))
    for side, at, a, b in (("back p", p1, s0, s1), ("s", s1, p0, p1),
                           ("p", p0, s0, s1)):
        on_wall(model, fr, side, at, (a + 0.07, b - 0.07), 0.035, 0.88, 0.95,
                (66, 74, 140), o + 0.006)
        on_wall(model, fr, side, at, [(a + b) / 2], 0.035, 0.5, 0.62, DARK)
    ring = [(s0 - 0.05, p0 - 0.05), (s1 + 0.05, p0 - 0.05),
            (s1 + 0.05, p1 + 0.05), (s0 - 0.05, p1 + 0.05)]
    top = fr.world((s0 + s1) / 2, (p0 + p1) / 2, 1.42)
    for k, (a, b) in enumerate(zip(ring, ring[1:] + ring[:1])):
        f = along(fr, *a, 90 * k)
        add_face(model, [fr.world(*a, 0.98), fr.world(*b, 0.98), top], ROOF,
                 outward=fr.world(s0, p0, 0.0), shader=slats(f, ROOF))


def gateway(model, fr):
    """The gate, its ramp of tiles and the two lamps before it."""
    s, wall = -0.6, -0.85
    arch_door(model, fr, (s - 0.085, wall), (s + 0.085, wall), (0, 1), 0.26,
              (52, 58, 62), (206, 214, 202), off=0.02)
    arch_door(model, fr, (s - 0.085, wall + 0.1), (s + 0.085, wall + 0.1),
              (0, -1), 0.26, (52, 58, 62), (206, 214, 202))
    tiles = stripes(fr, (250, 158, 128), (226, 124, 98), pitch=0.05)
    add_block(model, fr, s - 0.14, s + 0.12, -1.23, wall - 0.015, 0.0, 0.03,
              (250, 158, 128), top_shader=tiles, side_color=(226, 220, 200))
    for q in (-0.77, -0.31):
        limb(model, fr, [(q, -1.2, 0.0), (q, -1.2, 0.26)], 0.022, (40, 38, 52))
        add_block(model, fr, q - 0.025, q + 0.025, -1.225, -1.175, 0.0, 0.03,
                  (22, 32, 64))
        for d, z in ((-0.035, 0.22), (0.035, 0.22), (0.0, 0.32), (-0.035, 0.28),
                     (0.035, 0.28)):
            add_spheroid(model, fr, q + d, d - 1.2, z, 0.024, LAMP_WHITE,
                         rings=4, n=8)


def castle():
    model = Model()
    fr = PLOT[0]
    ground(model, PLOT, yard(
        fr, (124, 134, 50), blotch=0.3, grain=0.4, zones=(
            (-0.9, 0.75, -0.8, 1.0, (138, 160, 58)),
            (-0.3, 0.7, -0.75, -0.25, (110, 110, 92)))))
    for a, b in zip(RING, RING[1:] + RING[:1]):
        curtain(model, fr, a, b)
    for s, p, w, h in ((0.5, -0.82, 0.115, 0.75), (-0.9, 0.29, 0.1, 0.98),
                       (0.26, 1.04, 0.11, 0.78), (0.7, 0.5, 0.105, 0.76)):
        square_tower(model, fr, s, p, w, h)
    for s, p, r, eave, apex in ((-0.88, -0.8, 0.077, 0.68, 0.95),
                                (-0.31, -0.8, 0.077, 0.68, 0.95),
                                (-0.93, -0.17, 0.053, 0.64, 0.82),
                                (-0.9, 1.0, 0.077, 0.68, 0.95)):
        turret(model, fr, s, p, r, 0.0, eave, apex)
    for p in (-0.4, 0.45):
        wall_quad(model, fr, (0.79, p - 0.02), (0.79, p + 0.02), 0.16, 0.24,
                  0.02, DARK, (-1, 0))
    hall(model, fr)
    tall_house(model, fr)
    great_tower(model, fr)
    gateway(model, fr)
    pine, leaf = (74, 132, 20), (34, 196, 30)
    for s, p, h in (
            (-0.85, -1.12, 0.57), (0.02, -1.1, 0.6), (0.13, -1.05, 0.52),
            (0.22, -1.14, 0.62), (0.84, -1.08, 0.56), (0.97, -1.1, 0.5),
            (1.05, -0.92, 0.7), (1.12, -0.78, 0.56), (1.14, -0.11, 0.62),
            (1.05, 0.95, 0.6), (1.14, 1.02, 0.58), (1.12, 1.13, 0.52)):
        tree(model, fr, s, p, h, 0.25 * h, pine, SKIRTS, foot=0.05,
             evergreen=True)
    for s, p, h, r, shape in (
            (-0.76, -1.0, 0.28, 0.13, BROAD), (-0.4, -1.0, 0.3, 0.13, BROAD),
            (1.05, 0.35, 0.26, 0.11, BROAD), (1.02, 0.72, 0.28, 0.13, BROAD),
            (-0.58, -0.42, 0.46, 0.18, BROAD), (0.5, 0.28, 0.5, 0.15, BROAD),
            (0.5, 0.75, 0.6, 0.15, BROAD), (0.05, 0.85, 0.86, 0.19, BROAD),
            (-0.7, 0.75, 0.5, 0.15, BROAD)):
        tree(model, fr, s, p, h, r, leaf, shape, foot=0.2)
    return model
