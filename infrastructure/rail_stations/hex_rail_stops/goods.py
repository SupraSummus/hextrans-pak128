"""The rail stops for goods: a forklift between painted lines, the coal
loader and the containers."""
from __future__ import annotations

import numpy as np

from tools.threed.plot import Look, box, limb, on_wall, plate
from tools.threed.props import (
    container, forklift, lean_to, lifted, rect, ribbed, ring_solid)
from tools.threed.solids import Frame, add_block, add_frustum, ngon
from tools.threed.textures import _all, _cells, sheeting, weathered
from tools.threed.through_stop import Reach

from .parts import (
    BLACK, STONE, Z, boards, lamp, platforms, seat,
    signpost, turned)

# --- FreightTrainStop ---------------------------------------------------------


def freight(under, house, over, fr: Frame, reach: Reach, look: Look):
    dashes = [(sign * 0.4 + 0.034 * k - 0.15, sign * 0.4 + 0.034 * (k + 1)
               - 0.15, p - 0.013, p + 0.013,
               (30, 30, 22) if k % 2 else (236, 226, 28))
              for sign in (-1, 1) for p in (-0.27, 0.2) for k in range(9)]
    worn = [(*sorted((sign * 0.36, sign * 0.56)), -0.24, 0.17, (156, 154, 144))
            for sign in (-1, 1)]
    platforms(under, over, fr, reach, look, (182, 180, 168),
              line=(150, 140, 74), zones=worn + dashes)
    lifted(under, Z, lambda m: forklift(
        m, fr, -0.42, reach.at(0.45), reach.at(-20), (246, 236, 20)))
    crate(under, fr, -0.4, reach.at(-0.48))
    for s, p, arm, m in ((-0.59, 0.59, -0.06, under), (-0.59, -0.59, 0.06,
                                                       under),
                         (0.59, -0.59, -0.05, over), (0.59, 0.59, -0.05,
                                                      over)):
        lamp(m, fr, s, p, arm=arm)
    seat(over, fr, 0.52, reach.at(0.44))
    signpost(over, fr, 0.52, reach.at(0.25))


def crate(model, fr: Frame, s, p, w=0.095, h=0.205):
    wood = (178, 82, 18)
    add_block(model, fr, s - w, s + w, p - w, p + w, Z, Z + h, wood,
              side_shader=weathered(wood, (110, 40, 14), size=0.05, share=0.3))
    for k in (-0.05, 0.0, 0.05):
        add_block(model, fr, s - w + 0.01, s + w - 0.01, p + k - 0.016,
                  p + k + 0.016, Z + h, Z + h + 0.004, (72, 58, 46))


# --- CoalTrainStop ------------------------------------------------------------

IRON, SHEET, PLANK = (96, 96, 94), (134, 132, 126), (112, 88, 56)


def coal(under, house, over, fr: Frame, reach: Reach, look: Look):
    platforms(under, over, fr, reach, look, STONE)
    tower(under, fr, -0.38, -0.47)
    gallery(under, over, fr)
    bunker(over, fr)
    hopper(over, fr)


def tower(model, fr: Frame, s, p, w=0.105):
    """The water tower."""
    for a in (-1, 1):
        for b in (-1, 1):
            limb(model, fr, [(s + a * w * 0.9, p + b * w * 0.9, Z),
                             (s + a * w * 0.9, p + b * w * 0.9, 0.36)], 0.022,
                 (150, 150, 150))
        for z0, z1 in ((0.12, 0.3), (0.3, 0.12)):
            limb(model, fr, [(s - w * 0.9, p + a * w * 0.9, z0),
                             (s + w * 0.9, p + a * w * 0.9, z1)], 0.012,
                 (150, 150, 150))
    add_block(model, fr, s - w, s + w, p - w, p + w, 0.34, 0.54, IRON,
              side_shader=sheeting(fr, IRON, pitch=0.05))
    ring_solid(model, fr, rect(s - w - 0.01, s + w + 0.01, p - w - 0.01,
                               p + w + 0.01), 0.54,
               rect(s - 0.01, s + 0.01, p - 0.01, p + 0.01), 0.57, SHEET)
    on_wall(model, fr, "p", p - w, (s,), 0.045, 0.4, 0.49, BLACK)


def gallery(under, over, fr: Frame):
    """The shed over the track: a high ridge, a row of panes on the side
    of the bunker and a lower roof on that side."""
    p0, p1 = -0.6, 0.6
    tin = ribbed(fr, SHEET, pitch=0.1, dark=0.9)
    top, low = (-0.03, 0.515), (0.05, 0.475)
    for a, b in ((top, low), (top, (-0.215, 0.36)),
                 ((0.05, 0.395), (0.225, 0.325))):
        lean_to(over, fr, a, b, p0, p1, SHEET, top_shader=tin)
    add_block(over, fr, 0.03, 0.05, p0, p1, 0.385, 0.465, PLANK)
    on_wall(over, fr, "s", 0.05, [p0 + 0.03 + 0.058 * k for k in range(20)],
            0.03, 0.42, 0.455, (70, 62, 52))
    plate(over, fr, "p", p0, [(-0.2, 0.375), (0.05, 0.375), (0.05, 0.46),
                                 (-0.03, 0.5)], (66, 60, 52))
    for k in range(6):
        p = p0 + 0.02 + (p1 - p0 - 0.04) * k / 5
        for s, z, model in ((-0.2, 0.355, under), (0.2, 0.325, over)):
            limb(model, fr, [(s, p, Z), (s, p, z)], 0.03, (74, 58, 38))
        limb(over, fr, [(0.2, p, 0.24), (0.14, p, 0.33)], 0.018, (74, 58, 38))


def bunker(model, fr: Frame):
    """The coal behind planks, and the engine house at its end."""
    s0, s1, p0, p1, h = 0.27, 0.575, -0.55, 0.4, 0.17

    def heap(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        k = 14 + 60 * (_cells(s / 0.017, p / 0.017) > 0.86)
        return _all(np.repeat(k[:, None], 3, 1).astype(float))
    add_block(model, fr, s0, s1, p0, p1, Z, h, PLANK, top_shader=heap,
              side_shader=boards(Frame(fr.v), PLANK, pitch=0.3))
    for k in range(6):
        p = p0 + (p1 - p0) * k / 5
        limb(model, fr, [(s1 + 0.004, p, Z), (s1 + 0.004, p, h)], 0.02, IRON)
    for (a, b), r, z in (((0.42, -0.1), 0.15, 0.05), ((0.42, 0.14), 0.13,
                                                      0.04)):
        add_frustum(model, fr, a, b, r, 0.03, h, h + z, (24, 24, 26), n=10,
                    side_shader=heap)
    a, b, c, d, top = 0.37, 0.57, 0.4, 0.58, 0.25
    add_block(model, fr, a, b, c, d, Z, top, IRON,
              side_shader=sheeting(fr, IRON, pitch=0.06))
    for k in range(5):              # battens round its roof
        t = k / 4
        for q in ((a + (b - a) * t, c), (a + (b - a) * t, d),
                  (a, c + (d - c) * t), (b, c + (d - c) * t)):
            limb(model, fr, [(*q, top), (*q, top + 0.03)], 0.02, (40, 40, 42))


def hopper(model, fr: Frame):
    """The hoist on its legs over the end of the bunker, its wheel on
    top, and the chute into the gallery."""
    s0, s1, p0, p1, z0, z1 = 0.36, 0.59, -0.6, -0.37, 0.33, 0.49
    for s in (s0 + 0.012, s1 - 0.012):
        for p in (p0 + 0.012, p1 - 0.012):
            limb(model, fr, [(s, p, Z), (s, p, z0)], 0.03, (84, 84, 84))
    add_block(model, fr, s0, s1, p0, p1, z0, z1, IRON,
              side_shader=sheeting(fr, IRON, pitch=0.08))
    add_block(model, fr, s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015,
              z1 - 0.012, z1 + 0.008, SHEET)
    plate(model, fr, "p", p0, box(0.44, 0.49, 0.38, 0.45), BLACK)
    f = turned(fr, 0.45, -0.45)
    for r, half, colour in ((0.085, 0.03, (70, 70, 74)),
                            (0.06, 0.045, (170, 172, 176))):
        wheel = ngon(0.0, 0.0, r, 10)
        for a, b in zip(wheel, wheel[1:] + wheel[:1]):
            limb(model, f, [(a[0], -half, z1 + 0.075 + a[1]),
                            (b[0], -half, z1 + 0.075 + b[1])], 0.03, colour)
    add_block(model, fr, 0.4, 0.5, -0.5, -0.4, z1, z1 + 0.09, (60, 60, 62))
    # The chute, a wooden box from the hoist down over the track.
    lean_to(model, fr, (0.4, 0.5), (-0.04, 0.57), -0.56, -0.38,
            (138, 118, 92), t=0.07, side_color=(100, 84, 62))


# --- Containers ---------------------------------------------------------------

RED, WHITE, BEIGE, NAVY = ((214, 52, 48), (240, 240, 240), (204, 176, 134),
                           (40, 60, 112))
DARK, GREEN, ORANGE, TEAL = ((52, 52, 52), (34, 122, 36), (240, 156, 8),
                             (64, 128, 158))
# `(s, p, storey, colour)` of the middle of each.
FEW = [(-0.545, 0.32, 0, RED), (-0.245, -0.31, 0, WHITE),
       (0.245, 0.32, 0, BEIGE), (0.55, 0.32, 0, NAVY)]
MANY = [(-0.55, -0.31, 0, WHITE), (-0.55, -0.31, 1, NAVY),
        (-0.4, -0.31, 0, WHITE), (-0.4, -0.31, 1, DARK),
        (-0.245, -0.31, 0, GREEN), (-0.55, 0.31, 0, WHITE),
        (-0.245, 0.31, 0, RED), (0.36, -0.31, 0, RED),
        (0.245, 0.31, 0, ORANGE), (0.55, -0.31, 0, TEAL),
        (0.55, -0.31, 1, GREEN)]


def containers(under, house, over, fr: Frame, reach: Reach, look: Look, *,
               load):
    platforms(under, over, fr, reach, look, (158, 156, 152), seam=True)
    w, h = 0.066, 0.136
    for s, p, storey, colour in load:
        model = over if s > 0 else under
        z = Z + storey * h
        f = turned(fr, s, p)
        container(model, f, 0.0, 0.0, colour, z=z, length=0.53, w=w, h=h)
        # The doors.
        for q in (-0.03, 0.03):
            plate(model, fr, "p", p - 0.267, box(s + q - 0.02, s + q + 0.02,
                                                z + 0.02, z + h - 0.03),
                  tuple(int(c * 0.72) for c in colour), off=0.002)
