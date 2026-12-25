"""The waste yard: broken timber tipped as high as a house behind a
concrete wall, a garage, and a shed with sorted scrap across the back."""
from __future__ import annotations

import math
import random

import numpy as np

from tools.threed.building_kit import ground
from tools.threed.plot import gabled, lathe, limb, on_wall, plate
from tools.threed.props import (
    along, lying_tank, rect, shade, terrain, turned_frame)
from tools.threed.render import Model
from tools.threed.solids import add_block, add_solid, add_spheroid
from tools.threed.textures import cloud, render_coat, sheeting, weathered, yard

DIMS = (1, 2)
FR = turned_frame(DIMS, 90)
PLOT = (FR, 1.24, 0.62)

CONCRETE = (214, 212, 222)
TIMBER = (192, 158, 106)


def splintered(s, p):
    """Splintered boards tipped from `(s, p)`, lying down the slope."""
    light = np.array((212, 178, 122), float)
    dark = np.array((60, 44, 30), float)

    def shader(wx, wy, sx, sy):
        a, b = FR.local(wx, wy)
        turn = np.arctan2(b - p, a - s) + 0.5 * cloud(a, b, 0.16)
        r = np.hypot(a - s, b - p)
        k = 0.55 * cloud(turn * 30, r * 8, 1.0) + 0.45 * cloud(
            turn * 60, r * 14, 1.0, 2)
        k = np.clip((k - 0.25) * 1.9, 0, 1)[:, None]
        return dark + (light - dark) * k, np.ones(len(wx), bool)
    return shader


def heap(model):
    """Broken timber that fills the front half, a shoulder beside its
    peak."""
    s0, s1, half = -0.02, 1.2, 0.58
    peak = (0.57, 0.0)

    def height(s, p):
        a = (s - peak[0]) / (s1 - peak[0] if s > peak[0] else peak[0] - s0)
        b = (p - peak[1]) / half
        d = 0.6 * max(abs(a), abs(b)) + 0.4 * min(1.0, math.hypot(a, b))
        rough = 0.16 * float(cloud(np.array([s]), np.array([p]), 0.16)[0])
        side = 0.13 * max(0.0, 1 - math.dist((s, p), (0.8, -0.12)) / 0.22)
        return max(0.0, (0.55 + rough + side) * (1 - d))
    terrain(model, FR, height, s0, s1, -half, half, 34, 30, splintered(*peak))
    rng = random.Random(7)
    for _ in range(420):
        s, p = rng.uniform(s0 + 0.05, s1 - 0.04), rng.uniform(-0.53, 0.53)
        # A board lies down the slope, more or less.
        b = math.atan2(p - peak[1], s - peak[0]) + rng.uniform(-0.6, 0.6)
        l = rng.uniform(0.03, 0.08)
        ends = [(s + k * l * math.cos(b), p + k * l * math.sin(b))
                for k in (-1, 1)]
        limb(model, FR, [(*q, height(*q) + 0.01) for q in ends],
             rng.uniform(0.012, 0.022), shade(TIMBER, rng.uniform(0.35, 1.2)))


def bale(model, s, p, z, r, colour, seed):
    """A crumpled bale of film or wire."""
    def crumpled(wx, wy, sx, sy, wz):
        n = cloud(wx * 1.0 + wz, wy + wz * 0.7, 0.014, seed)
        k = np.clip((n - 0.3) * 2.2, 0, 1)[:, None]
        return np.array(colour, float) * (1 - k) + 250 * k, \
            np.ones(len(wx), bool)
    crumpled.wants_z = True
    add_spheroid(model, FR, s, p, z, r, colour, rings=6, n=12, shader=crumpled)


def barrier(model, p, s0, s1):
    """A gate of two red posts and a striped pole."""
    for s in (s0, s1):
        add_block(model, FR, s - 0.018, s + 0.018, p - 0.018, p + 0.018, 0.0,
                  0.11, (240, 10, 10))
    n = 7
    for k in range(n):
        a, b = (s0 + (s1 - s0) * (k + j) / n for j in (0, 1))
        limb(model, FR, [(a, p, 0.1), (b, p, 0.1)], 0.018,
             ((250, 250, 250), (240, 20, 20))[k % 2])


def walls(model):
    """The wall, a post every few steps, a gate on either side."""
    face = render_coat(FR, CONCRETE, stain=0.24)
    e, half, t, h = 1.225, 0.605, 0.015, 0.145
    for (a, b), (c, d) in (((-e, -half), (-e, half)), ((e, -half), (e, half)),
                           ((-e, -half), (-0.52, -half)),
                           ((-0.12, -half), (e, -half)),
                           ((-e, half), (-0.93, half)),
                           ((-0.35, half), (e, half)),
                           ((-0.05, -half), (-0.05, -0.09))):
        add_block(model, FR, a - t, c + t, b - t, d + t, 0.0, h, CONCRETE,
                  side_shader=face)
        n = round(math.dist((a, b), (c, d)) / 0.2)
        for k in range(n + 1):
            q = (a + (c - a) * k / n, b + (d - b) * k / n)
            limb(model, FR, [(*q, 0.0), (*q, h + 0.075)], 0.02,
                 (176, 176, 182))
    barrier(model, half, -0.82, -0.41)
    barrier(model, -half, -0.47, -0.17)
    limb(model, FR, [(-0.35, half, 0.0), (-0.35, half, 0.28)], 0.022,
         (170, 172, 178))
    add_block(model, FR, -0.38, -0.32, half - 0.03, half + 0.03, 0.28, 0.31,
              (206, 210, 206))


def garage(model):
    """A garage of planks, askew."""
    f = along(FR, -0.38, -0.33, 45)
    planks, tin = (112, 78, 56), (128, 152, 142)
    s0, s1, w = -0.17, 0.15, 0.225
    gabled(model, f, s0, s1, -w, w, 0.22, 0.3, planks, tin, over=0.035,
           coat=sheeting(f, planks, pitch=0.03),
           tiles=lambda _, c: weathered(c, (100, 124, 116), size=0.07))
    for side, wall in (("s", s1), ("back s", s0)):
        plate(model, f, side, wall, [(-w, 0.215), (w, 0.215), (0.0, 0.29)],
              (166, 150, 140))
        on_wall(model, f, side, wall, (0.01 - w, -0.06, w - 0.01), 0.022, 0.0,
                0.215, (128, 118, 108), 0.01)
    on_wall(model, f, "s", s1, (0.0, 0.06, 0.12), 0.042, 0.13, 0.16,
            (150, 160, 164), 0.012)
    for side, wall, at in (("s", s1, -0.14), ("p", -w, 0.0),
                           ("back p", w, 0.0)):
        on_wall(model, f, side, wall, (at,), 0.04, 0.11, 0.16,
                (150, 160, 164), 0.012)


def streaked_roof(fr):
    """Pale sheet, dirty in streaks across its fall."""
    base = weathered((214, 206, 208), (164, 158, 164), size=0.2, share=0.5)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        return base(p * 0.7, s * 3, sx, sy, wz)
    shader.wants_z = True
    return shader


def shed(model):
    """The open shed across the back: sorted scrap in dark bays."""
    s0, s1, z = -1.205, -0.93, 0.34
    add_solid(model, *[[FR.world(s, p, z + dz) for s, p in
                        rect(s0 - 0.01, s1 + 0.02, -0.55, 0.62)]
                       for dz in (0.0, 0.016)], (150, 84, 84),
              top_shader=streaked_roof(FR))
    for p in (-0.52, -0.12, 0.35, 0.59):
        for s in (s0 + 0.03, s1):
            limb(model, FR, [(s, p, 0.0), (s, p, z)], 0.026, (140, 144, 146))
        add_block(model, FR, s0 + 0.03, s0 + 0.16, p - 0.01, p + 0.01, 0.0, 0.2,
                  (84, 66, 54))
    add_block(model, FR, s0, s0 + 0.015, -0.55, 0.59, 0.0, 0.25,
              (112, 112, 120), side_shader=sheeting(FR, (112, 112, 120)))
    for p in (-0.32, 0.12, 0.47):
        on_wall(model, FR, "s", s0 + 0.015, (p,), 0.22, 0.0, 0.18,
                (82, 62, 50))


def waste_disposal():
    model = Model()
    ground(model, PLOT, yard(
        FR, (92, 98, 120), blotch=0.34, grain=0.4,
        discs=((-0.55, 0.05, 0.3, (112, 116, 138)),)))
    heap(model)
    walls(model)
    garage(model)
    shed(model)
    bale(model, -0.84, -0.23, 0.12, 0.124, (212, 84, 90), 3)
    for s, p, r in ((-0.68, 0.39, 0.1), (-0.85, 0.43, 0.11), (-1.02, 0.45, 0.1),
                    (-0.56, 0.42, 0.07)):
        bale(model, s, p, r * 0.7, r, (214, 168, 204), 5)
    lying_tank(model, FR, -0.79, 0.0, 0.065, 0.24, 0.062, (136, 150, 164))
    for s, p in ((-0.9, 0.12), (-0.97, 0.21), (-1.07, 0.16), (-0.97, 0.03)):
        lathe(model, FR, s, p, [
            (0.0, 0.046, (122, 28, 34)), (0.07, 0.046, (76, 14, 20)),
            (0.08, 0.046, (122, 28, 34)), (0.13, 0.046, (122, 28, 34))], n=12)
    return model
