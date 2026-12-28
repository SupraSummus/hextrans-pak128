"""ROCK_0: a flat-topped tower of columned rock on its scree, among firs."""
from __future__ import annotations

import math
import random

import numpy as np

from tools.threed.building_kit import ground
from tools.threed.props import fir, plot_of
from tools.threed.render import Model
from tools.threed.shaders import everywhere, pixel_noise
from tools.threed.solids import add_face
from tools.threed.textures import cloud, flowers, weathered, yard

DIMS = (2, 2)
PLOT = plot_of(DIMS, (120, 1.24, 1.24))
# Half the width at each height, and how far the columns stand apart there.
PROFILE = ((0.0, 0.76, 0.3), (0.1, 0.7, 0.5), (0.24, 0.59, 0.8),
           (0.4, 0.49, 1.0), (0.62, 0.43, 1.0), (0.9, 0.385, 1.0),
           (1.2, 0.335, 1.0), (1.36, 0.325, 0.8), (1.385, 0.28, 0.1))
CENTRE = (-0.17, -0.08)
ROCK, LIT, CLEFT = (208, 128, 70), (248, 180, 112), (112, 58, 42)
SCREE = (176, 122, 88)
GREY, BRIGHT, OLIVE, DEEP = ((92, 112, 84), (74, 122, 32), (62, 80, 34),
                             (32, 72, 42))
# `(s, p, height, colour)`, those on the sides that pak128 did not draw last.
FIRS = (
    (-1.18, 0.19, 0.18, DEEP), (-1.01, -0.21, 0.18, DEEP),
    (-0.41, -0.63, 0.18, DEEP), (-0.2, -0.56, 0.18, DEEP),
    (0.01, -0.48, 0.18, DEEP), (-0.16, -0.7, 0.18, DEEP),
    (0.08, -0.68, 0.18, DEEP), (0.22, -0.52, 0.18, DEEP),
    (0.39, -0.28, 0.18, DEEP), (0.31, -0.67, 0.18, DEEP),
    (-1.02, -1.07, 0.78, GREY), (-0.79, -1.18, 0.2, DEEP),
    (-0.47, -1.12, 0.78, BRIGHT), (0.01, -1.18, 0.76, OLIVE),
    (0.25, -1.06, 0.5, DEEP), (0.66, -1.18, 0.66, GREY),
    (0.8, -0.94, 0.6, BRIGHT), (1.09, -0.9, 0.76, OLIVE),
    (0.96, -0.49, 0.64, BRIGHT), (1.11, -0.15, 0.38, GREY),
    (1.12, 0.47, 0.5, GREY), (0.8, 0.75, 0.44, DEEP),
    (0.88, 0.91, 0.5, DEEP), (1.17, 1.0, 0.77, GREY),
    (-0.48, 1.11, 0.2, DEEP), (-0.26, 1.14, 0.65, OLIVE),
    (-1.13, -0.67, 0.2, DEEP), (0.55, -0.52, 0.2, DEEP),
    (0.99, -1.14, 0.2, DEEP), (-1.1, -0.35, 0.62, OLIVE),
    (-1.12, 0.2, 0.7, BRIGHT), (-1.05, 0.62, 0.5, GREY),
    (-1.1, 1.05, 0.72, OLIVE), (-0.6, 1.1, 0.6, DEEP),
    (-0.2, 1.12, 0.74, GREY), (0.72, 1.12, 0.6, BRIGHT),
    (-0.85, 0.1, 0.18, DEEP), (-0.75, -0.3, 0.18, DEEP),
    (-0.7, 0.35, 0.18, DEEP), (-0.3, 0.62, 0.18, DEEP),
    (0.1, 0.66, 0.18, DEEP), (-0.12, 0.5, 0.18, DEEP),
)


def reach(a):
    """The tower's plan, a square with round corners, at the angle `a`."""
    return (abs(math.cos(a)) ** 5 + abs(math.sin(a)) ** 5) ** -0.2


def height(s, p):
    """Of the rock over a plan point."""
    s, p = s - CENTRE[0], p - CENTRE[1]
    w = math.hypot(s, p) / reach(math.atan2(p, s))
    zs, ws, _ = zip(*PROFILE)
    return float(np.interp(-w, [-x for x in ws], zs))


def columns(fr):
    """Upright streaks, paler ribs and dark clefts, rubble at the foot."""
    rock, lit, cleft, scree = (np.array(c, float)
                               for c in (ROCK, LIT, CLEFT, SCREE))

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = np.arctan2(p - CENTRE[1], s - CENTRE[0])
        streak = cloud(t, wz * 0.35, 0.07, 1)
        fleck = pixel_noise(sx, sy // 2)
        n = 0.68 * streak + 0.32 * fleck
        rgb = rock + np.clip((n - 0.52) * 3.4, 0, 1)[:, None] * (lit - rock) \
            + np.clip((0.44 - n) * 3.6, 0, 1)[:, None] * (cleft - rock)
        low = np.clip((0.42 - wz) * 5 + cloud(s, p, 0.1, 3) - 0.6, 0, 1)
        rubble = scree * (0.55 + 0.4 * cloud(t, wz, 0.12, 4)
                          + 0.45 * fleck)[:, None]
        rgb = rgb * (1 - low[:, None]) + rubble * low[:, None]
        return everywhere(rgb)
    return shader


def tower(model, fr):
    n, chance = 72, random.Random(17)
    # Each column keeps its own depth all the way up.
    depth = [chance.uniform(-0.03, 0.03) for _ in range(n)]
    coat = columns(fr)

    def at(k, z, w, share):
        a = 2 * math.pi * k / n
        q = w * reach(a) + depth[k % n] * share
        return fr.world(CENTRE[0] + q * math.cos(a),
                        CENTRE[1] + q * math.sin(a), z)
    for low, high in zip(PROFILE, PROFILE[1:]):
        for k in range(n):
            add_face(model, [at(k, *low), at(k + 1, *low), at(k + 1, *high),
                             at(k, *high)], ROCK,
                     outward=fr.world(*CENTRE, low[0] - 0.2), shader=coat)
    peak = fr.world(*CENTRE, 1.39)
    for k in range(n):
        add_face(model, [at(k, *PROFILE[-1]), at(k + 1, *PROFILE[-1]), peak],
                 ROCK, outward=fr.world(*CENTRE, 0.0),
                 shader=weathered((226, 146, 78), CLEFT, size=0.05))


# The shoulder beside the tower, dark with brush: `(s, p, z)` round it.
SHOULDER = ((0.0, 0.62, 0.42), (0.45, 0.76, 0.4), (0.84, 0.74, 0.28),
            (1.12, 0.32, 0.04), (0.84, -0.06, 0.03), (0.3, -0.1, 0.26))


def shoulder(model, fr):
    blaze = flowers((92, 60, 30), (176, 104, 40), (140, 70, 24), share=0.3)
    brush = yard(fr, (84, 64, 48), blotch=0.9, grain=0.8, discs=[
        (0.3, 0.25, 0.2, (56, 44, 30)), (0.45, 0.6, 0.1, blaze),
        (0.75, 0.3, 0.12, blaze), (0.95, 0.35, 0.08, blaze),
        (0.6, 0.05, 0.16, (110, 78, 56))])
    turf = yard(fr, (92, 104, 38), blotch=0.3, grain=0.4)
    s, p = 0.56, 0.36
    for a, b in zip(SHOULDER, SHOULDER[1:] + SHOULDER[:1]):
        add_face(model, [fr.world(*a), fr.world(*b), fr.world(s, p, 0.24)],
                 SCREE, outward=fr.world(s, p, -9), shader=brush)
        # Behind it falls away in grass.
        add_face(model, [fr.world(*a[:2], 0), fr.world(*b[:2], 0), fr.world(*b),
                         fr.world(*a)], SCREE, outward=fr.world(s, p, 0),
                 shader=turf)


def rock():
    model = Model()
    fr = PLOT[0]
    earth, orange = (176, 126, 66), (190, 132, 60)
    ground(model, PLOT, yard(
        fr, (118, 136, 58), blotch=0.4, grain=0.35, discs=(
            (-0.1, 0.0, 0.98, (128, 130, 56)), (0.62, -0.5, 0.2, earth),
            (0.9, 0.2, 0.18, orange), (0.98, 0.72, 0.14, earth),
            (0.2, -1.0, 0.18, earth), (-0.4, -1.02, 0.14, orange),
            (0.55, 0.8, 0.2, earth), (-1.0, -0.4, 0.16, earth),
            (-1.0, 0.6, 0.18, orange), (-0.3, 0.95, 0.2, earth))))
    tower(model, fr)
    shoulder(model, fr)
    for s, p, h, colour in FIRS:
        fir(model, fr, s, p, h, r=0.27 * h, colour=colour,
            z=max(0.0, height(s, p) - 0.02), foot=0.08)
    return model
