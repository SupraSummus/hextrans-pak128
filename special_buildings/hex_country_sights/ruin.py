"""RUIN_1: a roofless hall, a gate and a gutted keep behind a bastion, a
wall along the rocks to a round tower that still has its roof."""
from __future__ import annotations

import math
import random

import numpy as np

from tools.threed.building_kit import ground
from tools.threed.props import along, rect, shade, turned_frame
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_prism, add_solid)
from tools.threed.textures import cloud, masonry, sheeting, streaked, yard
from tools.threed.trees import SKIRTS, SPINDLE, tree

DIMS = (4, 4)
# The original's square; `Site.shrink` brings it inside the hexes.
PLOT = (turned_frame(DIMS, 120), 2.48, 2.48)
STONE, BLUESTONE = (164, 158, 156), (166, 172, 188)
PLASTER = (286, 270, 268)
OCHRE, FLOOR = (196, 160, 108), (164, 88, 70)
BRICK = (190, 72, 84)
SURROUND = (128, 120, 120)


def blocks(fr, colour):
    return masonry(fr, colour, h=0.05, w=0.1, vary=0.5, joint=0.7)


def plastered(f, length, coat=PLASTER, stone=STONE, *, foot=0.1, top=9.0):
    """Plaster on a wall along `f` from 0 to `length`, gone from its
    ends, its foot and above `top`, where the stone shows."""
    coat, rough = np.array(coat, float), blocks(f, stone)

    def shader(wx, wy, sx, sy, wz):
        t, _ = f.local(wx, wy)
        fray = 0.16 * cloud(t, wz, 0.16, 5)
        quoin = 0.05 + 0.05 * (np.floor(wz / 0.1) % 2)
        bare = (np.minimum(t, length - t) < quoin) | (wz < fray + foot - 0.08) \
            | (wz > top - fray)
        rgb = np.repeat(coat[None], len(t), 0) \
            * (0.88 + 0.16 * cloud(t, wz, 0.3))[:, None]
        rgb[bare] = rough(wx, wy, sx, sy, wz)[0][bare]
        return rgb, np.ones(len(t), bool)
    shader.wants_z = True
    return shader


def pierced(f, coat, holes):
    """`coat` with round-headed `holes` to look through, each `(t, z, w, h)`:
    its middle along `f`, its sill, its width and height."""
    rim = np.array(SURROUND, float)

    def shader(wx, wy, sx, sy, wz):
        t, _ = f.local(wx, wy)
        rgb, keep = coat(wx, wy, sx, sy, wz)

        def within(c, z, w, h):
            bow = np.sqrt(np.clip(1 - (2 * (t - c) / w) ** 2, 0, 1))
            return (abs(t - c) < w / 2) & (wz > z) \
                & (wz < z + h - w / 2 * (1 - bow))
        for c, z, w, h in holes:
            rgb[within(c, z - 0.02, w + 0.045, h + 0.045)] = rim
        for hole in holes:
            keep = keep & ~within(*hole)
        return rgb, keep
    shader.wants_z = True
    return shader


def wall(model, fr, a, b, tops, *, t=0.1, colour=STONE, plaster=None,
         inner=OCHRE, holes=(), z0=0.0):
    """A broken wall from plan point `a` to `b`, its top a line through
    the heights `tops`.  The face to the right of the way from `a` to `b`
    is stone, or as `plaster` says (`plastered`), the other `inner`."""
    length = math.dist(a, b)
    f = along(fr, *a, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
    rough = blocks(f, colour)
    outside = pierced(f, rough if plaster is None else
                      plastered(f, length, **plaster), holes)
    inside = pierced(f, plastered(f, length, inner, foot=0.0), holes)
    crown = speckle_shader(shade(STONE, 1.12))
    n = len(tops) - 1
    for k, (h0, h1) in enumerate(zip(tops, tops[1:])):
        x0, x1 = length * k / n, length * (k + 1) / n
        mid = f.world((x0 + x1) / 2, 0.0, z0)
        ring = [(x0, -t / 2, h0), (x1, -t / 2, h1), (x1, t / 2, h1),
                (x0, t / 2, h0)]
        top = [f.world(*q) for q in ring]
        low = [f.world(s, p, z0) for s, p, _ in ring]
        add_face(model, top, colour, outward=mid, shader=crown)
        for i, shader in ((0, outside), (1, rough), (2, inside), (3, rough)):
            j = (i + 1) % 4
            if i in (1, 3) and k != (n - 1 if i == 1 else 0):
                continue
            add_face(model, [low[i], low[j], top[j], top[i]], colour,
                     outward=f.world((x0 + x1) / 2, 0.0, (h0 + z0) / 2),
                     shader=shader)


def storey(model, fr, s0, s1, p0, p1, z, colour=FLOOR):
    """What is left of a floor, on its beams."""
    add_block(model, fr, s0, s1, p0, p1, z - 0.04, z, (96, 66, 50),
              top_shader=sheeting(fr, colour, pitch=0.05, depth=0.2))


def hall(model, g):
    """The roofless house on the left, two piers and a chimney breast
    standing above its walls."""
    pale = dict(foot=0.16)
    wall(model, g, (-1.92, -0.42), (-1.12, -0.42),
         [0.72, 0.74, 0.84, 0.98, 1.0],
         plaster=pale, holes=((0.46, 0.62, 0.13, 0.16),))
    wall(model, g, (-1.12, -0.42), (-1.12, 0.9), [1.0, 0.86, 1.02, 1.14, 1.3],
         plaster=dict(coat=(170, 156, 146)),
         holes=((0.45, 0.42, 0.12, 0.2), (0.95, 0.75, 0.12, 0.18)))
    wall(model, g, (-1.12, 0.9), (-1.92, 0.9), [1.16, 1.12, 1.12, 1.16],
         holes=((0.25, 0.75, 0.12, 0.2), (0.55, 0.75, 0.12, 0.2),
                (0.4, 0.3, 0.12, 0.2)))
    wall(model, g, (-1.92, 0.9), (-1.92, -0.42), [1.2, 0.98, 0.94, 0.6, 0.72],
         holes=((0.4, 0.55, 0.12, 0.2), (0.85, 0.3, 0.12, 0.18)))
    wall(model, g, (-1.87, 0.3), (-1.17, 0.3), [0.96, 0.95, 0.97],
         holes=((0.5, 0.52, 0.13, 0.2),))
    storey(model, g, -1.87, -1.17, 0.35, 0.86, 0.82, (190, 160, 120))
    pier = blocks(g, (226, 214, 206))
    for s, p, h in ((-1.9, 0.86, 1.46), (-1.13, 0.86, 1.42)):
        add_solid(model, [g.world(*q, 0.0) for q in
                          rect(s - 0.07, s + 0.07, p - 0.08, p + 0.08)],
                  [g.world(*q, h) for q in
                   rect(s - 0.04, s + 0.05, p - 0.06, p + 0.08)],
                  STONE, side_shader=pier)
    flue = blocks(g, BRICK)
    add_solid(model,
              [g.world(*q, 0.82) for q in rect(-1.72, -1.46, 0.56, 0.84)],
              [g.world(*q, 1.18) for q in rect(-1.68, -1.54, 0.68, 0.84)],
              BRICK, side_shader=flue)
    add_block(model, g, -1.7, -1.52, 0.66, 0.85, 1.18, 1.23, (206, 200, 186))


def gate(model, g):
    """The wall with the pointed gate and the merlons left on it."""
    wall(model, g, (-0.95, -0.56), (-0.24, -0.62), [0.62, 0.78, 0.74, 0.7],
         plaster=dict(foot=0.1), t=0.14, holes=((0.37, 0.0, 0.26, 0.48),))
    for a in (-0.74, -0.48):
        add_block(model, g, a, a + 0.12, -0.66, -0.52, 0.72, 0.94, STONE,
                  side_shader=plastered(g, 9, foot=0.0))
    add_block(model, g, -0.61, -0.55, -0.675, -0.66, 0.5, 0.66, SURROUND)
    wall(model, g, (-1.1, -0.3), (-0.95, -0.56), [0.8, 0.62], inner=STONE)
    # The dark range that closes the court.
    wall(model, g, (-0.5, 0.92), (-1.1, 0.92), [1.06, 1.08, 1.06],
         holes=((0.18, 0.72, 0.12, 0.15), (0.42, 0.72, 0.12, 0.15)),
         inner=(150, 120, 80))
    storey(model, g, -1.08, -0.5, 0.72, 0.88, 0.62, (214, 104, 56))


def keep(model, g):
    """The gutted keep, open at the top, and the bastion before it."""
    wall(model, g, (-0.5, -0.02), (0.0, -0.02), [1.36, 1.38, 1.34],
         plaster=dict(coat=(232, 226, 200), foot=0.1),
         holes=((0.3, 1.06, 0.14, 0.17),))
    wall(model, g, (0.6, -0.1), (0.6, 1.14), [1.24, 1.22, 1.06, 1.24, 1.16],
         holes=((0.35, 0.5, 0.11, 0.2), (0.85, 0.5, 0.11, 0.2),
                (0.6, 0.9, 0.11, 0.16)))
    arches = [(t, 0.98, 0.14, 0.22) for t in (0.2, 0.41, 0.62)]
    wall(model, g, (0.6, 1.14), (-0.5, 1.14), [1.36, 1.34, 1.38], holes=(
        *arches, (0.3, 0.4, 0.12, 0.22), (0.75, 0.4, 0.12, 0.22)),
        inner=(236, 220, 190))
    wall(model, g, (-0.5, 1.14), (-0.5, -0.02), [1.38, 1.3, 1.36],
         holes=((0.3, 0.8, 0.12, 0.2), (0.8, 0.4, 0.12, 0.2)))
    storey(model, g, -0.45, 0.55, 0.02, 1.1, 0.98)
    add_block(model, g, -0.4, -0.12, 0.66, 1.08, 0.98, 1.22, (224, 206, 170),
              side_shader=plastered(g, 9, (224, 206, 170), foot=0.0),
              top_shader=speckle_shader((186, 116, 84)))
    stack = blocks(g, BRICK)
    add_solid(model, [g.world(*q, 1.02) for q in rect(0.46, 0.6, 1.0, 1.14)],
              [g.world(*q, 1.48) for q in rect(0.5, 0.58, 1.04, 1.12)],
              BRICK, side_shader=stack)
    add_block(model, g, 0.49, 0.59, 1.03, 1.13, 1.48, 1.6, (140, 132, 130))
    wall(model, g, (0.0, -0.02), (0.6, -0.1), [1.34, 1.14, 1.12, 1.26],
         holes=((0.42, 0.94, 0.1, 0.13),))
    # The bastion: its front cuts across the frame of the rest.
    front, back = [(-0.21, -0.92), (0.45, -1.21)], [(0.6, -0.1), (0.0, -0.02)]
    add_prism(model, g, [(-0.18, -0.88), (0.42, -1.16), *back], 0.8, 0.94,
              FLOOR, top_shader=sheeting(g, FLOOR, pitch=0.05, depth=0.2))
    wall(model, g, *front, [1.27, 1.25, 1.27], colour=BLUESTONE, t=0.12,
         holes=[(t, 0.8, 0.08, 0.12) for t in (0.17, 0.35, 0.53)])
    wall(model, g, front[1], back[0], [1.27, 1.2, 1.3, 1.26],
         colour=BLUESTONE, t=0.12, holes=((0.5, 0.7, 0.1, 0.16),
                                         (0.8, 0.3, 0.1, 0.16)))
    wall(model, g, back[1], front[0], [1.46, 1.42, 1.27], colour=BLUESTONE,
         t=0.12, holes=((0.45, 0.6, 0.1, 0.16),))


def round_tower(model, fr):
    """Whitewashed, but for the stone round its upper windows."""
    s, p, r = 0.32, 1.8, 0.34
    rough = blocks(fr, (170, 170, 168))
    white = np.array((250, 246, 236), float)

    def coat(wx, wy, sx, sy, wz):
        a, b = fr.local(wx, wy)
        turn = np.arctan2(b - p, a - s)
        # One patch looks along `+s`, one away from it.
        reach = np.abs(np.sin(turn + 0.25)) + 0.35 * cloud(turn, wz, 0.2, 3)
        bare = (wz > 0.72 + 0.4 * np.clip(reach - 0.3, 0, 1)) & (reach < 0.95)
        rgb = np.repeat(white[None], len(a), 0) \
            * (0.86 + 0.18 * cloud(turn * r, wz, 0.25))[:, None]
        rgb[bare] = rough(wx, wy, sx, sy, wz)[0][bare]
        return rgb, np.ones(len(a), bool)
    coat.wants_z = True
    add_frustum(model, fr, s, p, r + 0.02, r - 0.01, 0.0, 1.24, STONE, n=24,
                side_shader=coat)
    for turn in range(0, 360, 60):
        f = along(fr, s, p, turn - 14)
        for z in (1.02, 0.72) if turn % 120 == 0 else (1.02,):
            add_block(model, f, r - 0.04, r + 0.012, -0.045, 0.045, z - 0.02,
                      z + 0.14, SURROUND)
            add_block(model, f, r - 0.04, r + 0.016, -0.025, 0.025, z, z + 0.12,
                      (34, 32, 30))
    slates = np.array((168, 158, 148), float)

    def roof(wx, wy, sx, sy):
        a, b = fr.local(wx, wy)
        d = np.hypot(a - s, b - p)
        k = np.where((d / 0.042) % 1.0 < 0.3, 0.72, 1.0) \
            * (0.86 + 0.24 * cloud(a, b, 0.05))
        return slates * k[:, None], np.ones(len(a), bool)
    add_frustum(model, fr, s, p, 0.415, 0.02, 1.2, 1.6, (150, 142, 134), n=24,
                side_shader=roof)
    add_frustum(model, fr, s, p, 0.022, 0.015, 1.59, 1.64, (214, 190, 150))


def curtain(model, fr):
    """From the bastion along the rocks to the tower."""
    a, b = (0.45, 0.19), (1.11, 1.22)
    wall(model, fr, a, b, [0.46, 0.47, 0.5, 0.52, 0.72, 0.72], t=0.16,
         colour=BLUESTONE, inner=STONE)
    wall(model, fr, b, (0.62, 1.68), [0.72, 0.52, 0.5], t=0.12,
         colour=BLUESTONE, inner=STONE, holes=((0.3, 0.12, 0.1, 0.2),))
    f = along(fr, *a, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
    add_block(model, f, -0.12, 0.2, -0.16, 0.08, 0.42, 0.5, BRICK,
              side_shader=sheeting(f, BRICK, pitch=0.04, depth=0.35))
    # The roofed passage behind, from the keep to the tower.
    g = along(fr, 0.0, 0.0, 40)
    wall(model, g, (1.2, 1.12), (0.6, 1.12), [0.84, 0.86, 0.84],
         inner=(96, 80, 60), holes=((0.3, 0.42, 0.14, 0.22),))
    for k in range(4):
        z = 0.66 + 0.05 * math.sin(math.pi * k / 3)
        add_block(model, g, 0.66 + 0.13 * k, 0.8 + 0.13 * k, 0.86, 1.08,
                  z, z + 0.08, BRICK,
                  side_shader=sheeting(g, BRICK, pitch=0.04, depth=0.35))


def crag(model, fr, s, p, r, h, k):
    """A slab of slate, broken off to a ridge; `k` picks its turn."""
    f = along(fr, s, p, 25 + 47 * (k % 3))
    colour = shade((96, 92, 104), 0.86 + 0.1 * (k % 4))
    foot = [(1.0, -0.4), (0.8, 0.7), (-0.5, 1.0), (-1.1, 0.2), (-0.4, -0.9)]
    head = [(0.5, 0.0), (0.42, 0.2), (-0.1, 0.32), (-0.42, 0.2), (0.0, -0.05)]
    rise = (0.72, 0.8, 1.0, 0.86, 0.94)
    add_solid(model, [f.world(r * a, r * b, 0.0) for a, b in foot],
              [f.world(r * a, r * b, h * z) for (a, b), z in zip(head, rise)],
              colour, top_shader=speckle_shader(shade(colour, 1.15)),
              side_shader=streaked(f, blocks(f, colour), shade(colour, 0.6),
                                   length=0.1, h=0.12))


def cobbles(path, w):
    """Flat stones along `path`, `w` wide, as `discs` of a `yard`."""
    rng = random.Random(4)
    for (a, b), (c, d) in zip(path, path[1:]):
        length = math.dist((a, b), (c, d))
        n = round(length / 0.075)
        for k in range(4 * n):
            t, u = (k + rng.random()) / (4 * n), w * (k % 4 / 3 - 0.5)
            u = (u + rng.uniform(-0.03, 0.03)) / length
            yield (a + (c - a) * t - (d - b) * u, b + (d - b) * t + (c - a) * u,
                   rng.uniform(0.03, 0.05),
                   shade((172, 164, 154), rng.uniform(0.75, 1.1)))


def ruin():
    model = Model()
    fr = PLOT[0]
    path = [(0.0, -0.86), (0.55, -1.26), (1.21, -1.42), (2.17, -1.21)]
    ground(model, PLOT, yard(
        fr, (118, 142, 50), blotch=0.36, grain=0.3,
        zones=((-0.9, 0.3, -0.3, 0.9, (84, 82, 54)),),
        discs=((1.35, 0.9, 0.42, (92, 96, 66)), (0.7, 1.5, 0.5, (84, 92, 60)),
               *cobbles(path, 0.26))))
    g = along(fr, 0.0, 0.0, 40)
    hall(model, g)
    gate(model, g)
    keep(model, g)
    curtain(model, fr)
    round_tower(model, fr)
    for k, (s, p, r, h) in enumerate((
            (0.95, -0.5, 0.18, 0.4), (1.1, -0.28, 0.16, 0.34),
            (1.58, -0.36, 0.12, 0.16), (1.36, -0.12, 0.17, 0.32),
            (1.34, 0.12, 0.17, 0.36), (1.46, 0.36, 0.18, 0.38),
            (1.56, 0.6, 0.18, 0.4), (1.62, 0.84, 0.2, 0.4),
            (1.6, 1.1, 0.2, 0.36), (1.42, 1.32, 0.18, 0.3),
            (1.1, 1.5, 0.2, 0.24), (0.86, 1.78, 0.2, 0.22),
            (0.74, 0.0, 0.14, 0.3))):
        crag(model, fr, s, p, r, h, k)
    for s, p, h, r, colour in (
            (0.02, -1.49, 1.1, 0.15, (74, 190, 10)),
            (0.74, -1.73, 0.87, 0.12, (74, 190, 10)),
            (1.25, -1.74, 1.0, 0.12, (74, 190, 10)),
            (1.74, -1.72, 0.88, 0.12, (74, 190, 10)),
            (2.23, 0.93, 1.3, 0.2, (74, 176, 10)),
            (-2.28, 1.2, 1.18, 0.16, (60, 158, 64)),
            (-2.12, 1.96, 1.22, 0.17, (60, 158, 64)),
            (-0.94, 2.06, 1.1, 0.15, (60, 158, 64)),
            (0.58, 2.16, 1.0, 0.13, (46, 124, 48))):
        tree(model, fr, s, p, h, r, colour, SPINDLE, foot=0.12)
    for s, p, h in ((-2.23, -0.62, 0.8), (-2.23, 1.6, 0.86), (-1.3, 1.98, 0.9),
                    (1.28, 0.5, 0.7), (0.76, 2.02, 0.95), (1.71, 1.74, 0.78)):
        tree(model, fr, s, p, h, 0.24 * h, (70, 104, 34), SKIRTS, foot=0.08,
             evergreen=True)
    for s, p, h, r, colour in (
            (-1.81, -1.65, 1.2, 0.36, (108, 152, 118)),
            (2.02, 2.12, 1.2, 0.36, (108, 152, 118)),
            (-1.79, -2.02, 1.05, 0.22, (130, 184, 96)),
            (-0.92, -2.02, 0.84, 0.17, (120, 176, 104))):
        tree(model, fr, s, p, h, r, colour, foot=0.24)
    return model
