"""3D models of pak128's quarries, open coal mine, ore mine and forest
plantation for the hex grid.

A building's image cannot dig into the engine's ground, so a pit is the
ground itself inside a raised rim: `terraces` steps the rim's inner face
down to it, and `strata` paints the benches and the faces between them
by their height.

    python3 -m factories.hex_quarries.scene
    python3 -m factories.hex_quarries.scene --preview sheet.png
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np

from tools.threed.building_kit import add_beam, ground, plot_corners
from tools.threed.factory_kit import (
    conveyor, fence, fence_round, log_pile, plank_stack)
from tools.threed.props import (
    along, billboard, bump, digger, dock_door, fir, leafy, loader, motorcar,
    pitched, plot_of, roof_units, shrub, silo, terrain, truck, wood)
from tools.threed.render import Model, unit
from tools.threed.sites import Site, main
from tools.threed.solids import add_block, add_frustum
from tools.threed.textures import (
    cloud, masonry, render_coat, seams, sheeting, windows, yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent

GLASS = (62, 80, 108)
WHITE = (232, 230, 222)
GRASS = (98, 124, 58)
SHED = (176, 176, 172)
STEEL = (120, 124, 130)


# --- Terrain ------------------------------------------------------------------

def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def terraces(h, step):
    """`h` cut into benches `step` apart: level for half of each step,
    then a face up to the next."""
    k = math.floor(h / step)
    return step * (k + smooth(2 * (h / step - k) - 1))


def rough(s, p, size, seed=0):
    """`textures.cloud` at one point, -1 to 1."""
    return 2 * float(cloud(np.array([s]), np.array([p]), size, seed)[0]) - 1


def strata(fr, colours, step, *, face=0.72, vary=0.3):
    """Benches and faces of `terraces(h, step)`: each bench its colour of
    `colours`, from the bottom up, the faces darker and streaked."""
    table = np.array(colours, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = wz / step
        k = np.clip(np.floor(t + 0.1).astype(int), 0, len(table) - 1)
        up = t - np.floor(t)
        on_face = (up > 0.1) & (up < 0.9)
        light = 1 - vary / 2 + vary * cloud(s, p, 0.22)
        streak = 0.86 + 0.24 * cloud(s * 6 + p * 5, wz * 2, 0.35, 1)
        light = np.where(on_face, light * face * streak, light)
        fine = 0.92 + 0.16 * cloud(s, p, 0.035, 2)
        rgb = table[k] * (light * fine)[:, None]
        return np.clip(rgb, 0, 255), np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def pit_wall(s, p, a, b, hs, hp, height, inner, wobble=0.09, seed=0):
    """Height of a rim round an elliptic pit of half axes `a`, `b` at its
    foot, rising outwards over `inner` and back to the ground, along a
    rounded ragged foot, inside the rectangle `hs` by `hp`."""
    d = math.hypot(s / a, p / b)
    r = math.hypot(s, p) + 1e-9
    out = (r - r / max(d, 1e-9)) + wobble * rough(s, p, 0.6, seed)
    edge = 1 - ((s / hs) ** 4 + (p / hp) ** 4) ** 0.25
    edge = edge * min(hs, hp) - 0.05 + 0.06 * rough(s, p, 0.4, seed + 1)
    if min(hs - abs(s), hp - abs(p)) < 1e-6:
        return 0.0
    return height * min(1.0, max(0.0, out / inner)) * smooth(edge / 0.6)


def pile(model, fr, s, p, r, h, colour, seed=0):
    """A tipped heap, its skirt uneven."""
    def height(ds, dp):
        d = math.hypot(ds, dp) / r
        ragged = 1 + 0.14 * rough(s + ds, p + dp, 0.3 * r, seed)
        return h * max(0.0, 1 - (d * ragged) ** 1.15) ** 0.9 if d < 1 else 0.0
    f = along(fr, s, p)
    terrain(model, f, height, -r, r, -r, r, 10, 10,
            strata(f, (colour,), 9.0, vary=0.35))


def truss(model, a, b, w, colour, *, bays=8, up=(0, 0, 1), chord=0.022):
    """A lattice girder of square section, `w` wide, from world point `a`
    to `b`."""
    a, b = np.array(a, float), np.array(b, float)
    d = unit(b - a)
    side = unit(np.cross(d, up))
    lift = np.cross(side, d)
    corners = [(side * i + lift * j) * w / 2
               for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for c in corners:
        add_beam(model, a + c, b + c, chord, colour)
    for k in range(bays):
        p, q = a + (b - a) * k / bays, a + (b - a) * (k + 1) / bays
        for i in range(4):
            c0, c1 = corners[i], corners[(i + 1) % 4]
            add_beam(model, p + c0, q + c1, chord * 0.6, colour)


def boulders(model, fr, rng, n, region, colour, *, r=(0.03, 0.07),
             keep=lambda s, p: True):
    for _ in range(n):
        s, p = rng.uniform(*region[:2]), rng.uniform(*region[2:])
        if not keep(s, p):
            continue
        q = rng.uniform(*r)
        f = along(fr, s, p, rng.uniform(0, 90))
        k = rng.uniform(0.75, 1.15)
        c = tuple(min(255, int(x * k)) for x in colour)
        add_frustum(model, f, 0, 0, q, q * 0.55, 0.0, q * 1.1, c, n=5)


def hut(model, fr, s0, s1, p0, p1, h, wall, roof=(120, 122, 126)):
    paint = windows(fr, sheeting(fr, wall, pitch=0.045, depth=0.1), GLASS,
                    WHITE, t=0.2, z=0.3, w=0.42, h=0.34, sill=0.4, top=h)
    pitched(model, fr, s0, s1, p0, p1, h, h + (p1 - p0) * 0.28, paint, roof,
            wall_colour=wall, tiles=seams, over=0.025)


def rut(points, width, colour):
    """Lines of `yard` along a track."""
    return tuple((*a, *b, width, colour) for a, b in zip(points, points[1:]))


# --- Sand quarry --------------------------------------------------------------

SAND_DIMS = (4, 4)
SAND = plot_of(SAND_DIMS)
SAND_C = ((214, 190, 116), (222, 200, 128), (228, 208, 140), (232, 214, 150),
          (236, 220, 160), (238, 224, 168), (240, 226, 172))


def sand_quarry():
    model = Model()
    fr, hs, hp = SAND
    ground(model, yard(fr, GRASS, blotch=0.4, discs=(
        (-0.4, 0.1, 2.1, (206, 184, 112)), (1.0, 0.9, 1.3, (206, 184, 112)),
        (0.9, -1.0, 1.1, (206, 184, 112)), (0.55, -0.55, 0.42, (178, 152, 88)),
        (0.45, 0.3, 0.2, (138, 146, 142)), (0.75, 0.05, 0.12, (138, 146, 142)),
        (0.2, -1.1, 0.15, (138, 146, 142))),
        lines=rut(((2.7, 1.0), (1.7, 0.9), (1.0, 0.3), (0.3, -0.5)), 0.2,
                  (186, 160, 98))), SAND_DIMS, plot_corners(fr, hs, hp))
    fence_round(model, plot_corners(fr, hs, hp, 0.05), (168, 170, 172),
                h=0.12)

    def height(s, p):
        h = (bump(s, p, -1.5, 0.45, 1.6, 1.0, 1.25)
             + bump(s, p, -1.55, -1.1, 1.25, 0.5, 1.4)
             + bump(s, p, -0.5, -1.55, 0.75, 0.25, 1.6)
             + bump(s, p, -0.9, 1.5, 0.95, 0.35, 1.4))
        h += 0.05 * rough(s, p, 0.35) * min(1, h * 4)
        edge = min(hs - abs(s), hp - abs(p)) - 0.12
        h = h * smooth(edge / 0.6)
        # The face the loader works at.
        cut = smooth((math.hypot(s - 0.1, p + 0.25) - 0.62) / 0.35)
        return terraces(h * cut, 0.16) * 0.6 + h * cut * 0.4
    terrain(model, fr, height, -hs + 0.1, 0.8, -hp + 0.1, hp - 0.1, 26, 30,
            strata(fr, SAND_C, 0.16, face=0.86, vary=0.2))
    loader(model, fr, 0.25, -0.2, a=165)
    truck(model, fr, 0.75, -0.75, a=60, cab=(206, 160, 40), load="tipper",
          colour=(206, 160, 40))
    # Offices and the garage at the front.
    hut(model, along(fr, 0, 0, 90), -1.7, -0.75, -2.35, -2.0, 0.2, SHED)
    hut(model, along(fr, 0, 0, 90), -0.45, 0.05, -1.95, -1.65, 0.22, WHITE,
        (90, 92, 98))
    garage = along(fr, 0, 0, 90)
    pitched(model, garage, 1.05, 1.9, -1.55, -0.95, 0.34, 0.5,
            sheeting(fr, SHED), (104, 106, 110), wall_colour=SHED, tiles=seams)
    dock_door(model, fr, (1.55, 1.2), (1.55, 1.5), (-1, 0), h=0.26,
              colour=(150, 154, 160))
    dock_door(model, fr, (1.55, 1.55), (1.55, 1.85), (-1, 0), h=0.26,
              colour=(150, 154, 160))
    billboard(model, fr, "SAND", 2.35, 0.45, 0.14, dot=0.028,
              board=(236, 232, 216), ink=(176, 36, 32))
    # A screen on trestles over two washed heaps.
    conveyor(model, fr.world(0.45, 1.0, 0.03), fr.world(1.15, 0.45, 0.46),
             0.05)
    pile(model, fr, 1.2, 0.38, 0.27, 0.3, (232, 212, 146))
    motorcar(model, fr, 2.05, -0.35, (70, 110, 170), a=90)
    motorcar(model, fr, 2.2, 0.1, (230, 230, 226), a=90, kind="van")
    for s, p in ((2.45, -2.0), (1.6, -2.0), (-2.5, -1.95), (-2.5, 1.95),
                 (2.45, 1.9), (0.9, 1.98), (2.5, 1.3)):
        shrub(model, fr, s, p, 0.09, colour=(96, 120, 52))
    return model


# --- Stone quarry -------------------------------------------------------------

STONE_DIMS = (3, 3)
STONE = plot_of(STONE_DIMS)
STONE_C = ((158, 156, 152), (172, 170, 166), (186, 184, 180), (198, 196, 190),
           (206, 204, 196))
YELLOW = (226, 186, 40)


def stone_quarry():
    model = Model()
    fr, hs, hp = STONE
    ground(model, yard(fr, GRASS, blotch=0.4, discs=(
        (0.05, 0.05, 1.45, (146, 142, 136)), (0.3, 0.0, 0.8, (158, 154, 148)),
        (0.9, -0.9, 0.6, (146, 142, 136))),
        lines=rut(((2.0, -1.0), (1.2, -0.95), (0.4, -0.3)), 0.24,
                  (134, 126, 114))), STONE_DIMS, plot_corners(fr, hs, hp))

    def height(s, p):
        h = pit_wall(s, p, 1.12, 1.0, hs, hp, 0.52, 0.6, seed=2)
        # The way in at the front left corner; the front rim lies low.
        gate = smooth((math.hypot(s - 1.4, p + 1.05) - 0.45) / 0.3)
        return terraces(h * gate * (1 - 0.62 * smooth((s + 0.3) / 1.3)), 0.13)
    terrain(model, fr, height, -hs, hs, -hp, hp, 30, 27,
            strata(fr, STONE_C, 0.13, face=0.7))
    fence(model, [(fr.world(*a, 0)[:2], fr.world(*b, 0)[:2]) for a, b in (
        ((-1.93, -1.66), (-1.93, 1.66)), ((-1.93, 1.66), (1.93, 1.66)),
        ((1.93, 1.66), (1.93, -0.75)), ((1.93, -1.3), (1.93, -1.66)),
        ((1.93, -1.66), (-1.93, -1.66)))], (54, 48, 44), h=0.12)
    rng = random.Random(3)
    boulders(model, fr, rng, 34, (-1.0, 1.0, -0.9, 0.9), (166, 164, 158),
             keep=lambda s, p: math.hypot(s, p) > 0.55)
    digger(model, fr, -0.45, -0.3, a=150)
    truck(model, fr, -0.1, -0.62, a=30, cab=YELLOW, load="tipper",
          colour=YELLOW)
    digger(model, fr, 0.55, 0.45, a=60)
    loader(model, fr, 0.55, -0.25, a=200)
    pitched(model, fr, -0.2, 0.25, 0.45, 0.75, 0.24, 0.33,
            sheeting(fr, (132, 118, 100), pitch=0.04), (150, 152, 154),
            wall_colour=(132, 118, 100), tiles=seams)
    hut(model, along(fr, 0, 0, 90), -1.6, -1.25, -1.75, -1.35, 0.26,
        (214, 206, 190), (150, 70, 56))
    # Dressed blocks by the gate.
    for s, p in ((1.2, -0.45), (1.2, -0.28), (1.36, -0.38)):
        add_block(model, fr, s - 0.06, s + 0.06, p - 0.07, p + 0.07, 0,
                  0.09, (196, 194, 188),
                  side_shader=render_coat(fr, (186, 184, 178)))
    for s, p in ((1.72, 1.4), (1.7, 0.3), (-1.75, -1.45), (-1.72, 1.45)):
        shrub(model, fr, s, p, 0.1, colour=(88, 116, 50))
    return model


# --- Open coal mine -----------------------------------------------------------

COAL_DIMS = (4, 4)
COAL = plot_of(COAL_DIMS)
COAL_C = ((62, 60, 60), (74, 70, 68), (112, 92, 82), (138, 112, 94),
          (150, 126, 104), (156, 134, 108))
RED = (196, 38, 34)


def dragline(model, fr, s, p, a):
    """A walking dragline: machine house on shoes, a red lattice boom,
    the bucket hung from it on its hoist and drag ropes."""
    f = along(fr, s, p, a)
    add_frustum(model, f, 0, 0, 0.26, 0.26, 0.0, 0.06, (90, 88, 86), n=16)
    for q in (-0.3, 0.3):
        add_block(model, f, -0.24, 0.24, q - 0.05, q + 0.05, 0.0, 0.08,
                  (110, 40, 36))
    house = windows(f, sheeting(f, (222, 218, 206), pitch=0.06, depth=0.08),
                    GLASS, (120, 120, 120), t=0.16, z=0.2, z0=0.2, w=0.4,
                    h=0.36, sill=0.4, top=0.42)
    add_block(model, f, -0.42, 0.24, -0.24, 0.24, 0.08, 0.46, (222, 218, 206),
              side_shader=house, top_shader=None)
    add_block(model, f, -0.425, 0.245, -0.245, 0.245, 0.12, 0.17, RED)
    add_block(model, f, -0.43, 0.25, -0.25, 0.25, 0.46, 0.485, (150, 150, 148))
    roof_units(model, f, ((-0.28, 0.0), (-0.05, 0.1)), 0.485, size=0.06)
    add_block(model, f, 0.24, 0.34, 0.08, 0.22, 0.24, 0.42, (70, 86, 108))
    foot, tip = f.world(0.22, 0, 0.16), f.world(1.75, 0, 1.12)
    truss(model, foot, tip, 0.1, RED, bays=13)
    mast = f.world(-0.02, 0, 1.0)
    for q in (-0.14, 0.14):
        add_beam(model, f.world(0.18, q, 0.46), mast, 0.03, RED)
        add_beam(model, f.world(-0.36, q, 0.46), mast, 0.026, RED)
    rope = (44, 42, 42)
    mid = tuple((x + y) / 2 for x, y in zip(foot, tip))
    for end in (tip, mid):
        add_beam(model, mast, end, 0.01, rope)
    add_beam(model, f.world(-0.36, 0, 0.46), mast, 0.01, rope)
    add_beam(model, tip, f.world(1.62, 0, 0.42), 0.01, rope)
    add_beam(model, f.world(0.26, 0, 0.14), f.world(1.48, 0, 0.26), 0.01,
             rope)
    add_block(model, f, 1.48, 1.72, -0.09, 0.09, 0.2, 0.36, (128, 70, 46),
              side_color=(104, 58, 40))
    for q in (-0.08, 0.08):
        add_beam(model, f.world(1.5, q, 0.36), f.world(1.62, 0, 0.44), 0.014,
                 rope)


def open_coal_mine():
    model = Model()
    fr, hs, hp = COAL
    coal = (58, 56, 56)
    ground(model, yard(fr, (118, 122, 60), blotch=0.45, discs=(
        (0.05, 0.0, 2.0, (150, 128, 100)), (0.3, 0.0, 1.55, (84, 78, 74)),
        (0.3, -0.2, 1.0, coal), (0.7, 0.6, 0.6, coal)),
        lines=rut(((2.74, 1.3), (1.9, 1.35), (1.2, 0.9), (0.6, 0.6)), 0.22,
                  (140, 118, 92))), COAL_DIMS, plot_corners(fr, hs, hp))

    def height(s, p):
        h = pit_wall(s, p, 1.45, 1.25, hs, hp, 0.56, 0.62, wobble=0.14, seed=5)
        gate = smooth((math.hypot(s - 1.75, p - 1.25) - 0.4) / 0.3)
        low = 1 - 0.7 * smooth((s + 0.2) / 1.4)
        return terraces(h * low * gate, 0.12)
    terrain(model, fr, height, -hs, hs, -hp, hp, 42,
            36, strata(fr, COAL_C, 0.12, face=0.74))
    dragline(model, fr, -0.75, 0.55, -103)
    rng = random.Random(8)
    for s, p, r, h in ((1.15, -0.55, 0.3, 0.2), (1.3, -0.15, 0.26, 0.18),
                       (1.2, 0.28, 0.24, 0.16), (0.75, -0.95, 0.28, 0.2),
                       (0.25, -1.05, 0.24, 0.16), (0.1, 1.0, 0.24, 0.2)):
        pile(model, fr, s, p, r, h, (48, 46, 48))
    boulders(model, fr, rng, 40, (-0.6, 1.4, -1.1, 1.1), (54, 52, 52),
             r=(0.02, 0.05))
    digger(model, fr, 0.55, 0.42, a=100, colour=(206, 110, 50))
    truck(model, fr, 0.75, 0.8, a=20, cab=(40, 130, 60), load="tipper",
          colour=(40, 130, 60))
    truck(model, fr, 0.85, 0.05, a=-15, cab=(40, 92, 160), load="tipper",
          colour=(40, 92, 160))
    loader(model, fr, 0.45, -0.55, a=200)
    truck(model, fr, 2.3, 1.34, a=0, cab=(40, 130, 60), load="tipper",
          colour=(40, 130, 60))
    hut(model, along(fr, 0, 0, 90), 1.6, 2.0, -2.05, -1.8, 0.2, SHED)
    motorcar(model, fr, 2.1, 0.95, (224, 206, 140), kind="estate")
    billboard(model, fr, "COAL", 2.56, 0.72, 0.12, dot=0.024,
              board=(236, 232, 216), ink=(40, 36, 36))

    def rim(s, p):
        return max(abs(s) / hs, abs(p) / hp) > 0.86 and (
            s < 1.0 or p < 0.3) and abs(s) < hs - 0.12 and abs(p) < hp - 0.12
    wood(model, fr, rng, 26, (-hs, hs, -hp, hp), rim, kinds=(fir, fir, leafy),
         h=(0.42, 0.78), gap=0.3)
    return model


# --- Ore mine -----------------------------------------------------------------

ORE_DIMS = (5, 5)
ORE = plot_of(ORE_DIMS)
ORE_C = ((150, 104, 82), (196, 158, 132), (216, 184, 160), (206, 166, 132),
         (222, 192, 160), (214, 176, 132), (222, 180, 118), (222, 180, 110))


def headframe(model, fr, s, p, h=0.85, colour=(140, 50, 60)):
    top = fr.world(s, p, h)
    for ds, dp in ((-0.1, -0.1), (-0.1, 0.1), (0.1, 0.1), (0.1, -0.1)):
        add_beam(model, fr.world(s + ds, p + dp, 0),
                 fr.world(s + ds * 0.5, p + dp * 0.5, h), 0.03, colour)
        add_beam(model, fr.world(s + ds * 0.8, p + dp * 0.8, h * 0.4),
                 fr.world(s - ds * 0.8, p + dp * 0.8, h * 0.4), 0.02, colour)
    for q in (-0.07, 0.07):
        add_beam(model, fr.world(s + 0.42, p + q * 1.5, 0),
                 fr.world(s, p + q, h), 0.03, colour)
    add_block(model, fr, s - 0.09, s + 0.09, p - 0.09, p + 0.09, h, h + 0.03,
              (90, 88, 90))
    f = along(fr, s, p)
    ring = [(0.08 * math.cos(k * math.pi / 5), h + 0.09
             + 0.08 * math.sin(k * math.pi / 5)) for k in range(10)]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        add_beam(model, f.world(a[0], 0, a[1]), f.world(b[0], 0, b[1]), 0.02,
                 (50, 48, 50))
    return top


def ore_mine():
    model = Model()
    fr, hs, hp = ORE
    clay = (206, 160, 92)
    ground(model, yard(fr, (120, 124, 62), blotch=0.45, discs=(
        (0, 0, 2.2, clay), (0.1, 1.8, 1.3, clay), (0.1, -1.8, 1.3, clay),
        (0, 0.55, 1.2, (134, 94, 76)), (0, -0.55, 1.2, (134, 94, 76))),
        lines=rut(((2.59, -2.4), (2.0, -2.5), (1.5, -2.9), (0, -3.15),
                   (-1.4, -2.8)), 0.24, (226, 190, 128))),
        ORE_DIMS, plot_corners(fr, hs, hp))

    def height(s, p):
        h = pit_wall(s, p, 0.95, 1.5, 2.4, 2.75, 0.88, 0.95, wobble=0.12,
                     seed=4)
        low = 1 - 0.68 * smooth((s + 0.5) / 1.8)
        return terraces(h * low, 0.11)
    terrain(model, fr, height, -2.4, 2.4, -2.75, 2.75, 54, 60,
            strata(fr, ORE_C, 0.11, face=0.7, vary=0.22))
    rng = random.Random(5)
    boulders(model, fr, rng, 46, (-0.7, 0.7, -1.2, 1.2), (150, 108, 86),
             r=(0.02, 0.06))
    digger(model, fr, 0.15, 0.5, a=200)
    truck(model, fr, 0.05, 0.0, a=80, cab=(196, 44, 38), load="tipper",
          colour=(196, 44, 38))
    digger(model, fr, 0.35, -0.75, a=120)
    # Tips at the right end, the works at the left.
    for s, p, r, h in ((-1.5, 3.0, 0.42, 0.34), (-0.75, 3.1, 0.34, 0.26),
                       (1.35, 3.02, 0.4, 0.34), (1.95, 2.65, 0.34, 0.26),
                       (2.1, -1.0, 0.32, 0.22)):
        pile(model, fr, s, p, r, h, (170, 116, 86))
    for s, r, h in ((-0.95, 0.22, 0.75), (-0.5, 0.17, 0.62)):
        silo(model, fr, s, -3.15, r, h, (198, 180, 150), material=None,
             cone=0.4)
    add_block(model, fr, -0.35, 0.05, -3.35, -2.95, 0.0, 0.42, (170, 150, 122),
              side_shader=windows(fr, masonry(fr, (170, 150, 122)), GLASS,
                                  WHITE, t=0.2, z=0.22, top=0.42))
    conveyor(model, fr.world(0.75, -3.0, 0.04), fr.world(-0.1, -3.15, 0.5),
             0.05)
    pile(model, fr, 0.85, -2.95, 0.26, 0.2, (160, 104, 78))
    headframe(model, fr, -1.75, -2.95)
    hut(model, along(fr, 0, 0, 90), 0.2, 0.6, -2.5, -2.2, 0.2, (226, 220, 204))
    hut(model, along(fr, 0, 0, 90), 2.3, 2.75, -2.45, -2.15, 0.2,
        (226, 220, 204))
    for s, p, a in ((1.55, -2.75, 200), (2.25, -2.45, 170), (0.5, 3.1, 80)):
        truck(model, fr, s, p, a=a, cab=(196, 44, 38), load="tipper",
              colour=(206, 200, 188))
    motorcar(model, fr, 2.3, 0.85, (230, 230, 226), a=90, kind="van")
    motorcar(model, fr, 2.3, 1.5, (52, 92, 170), a=90)
    for s, p in ((2.4, -3.3), (2.4, 3.3), (-2.4, 3.3), (-2.4, -3.3),
                 (2.45, 1.95), (0.1, 3.35), (-2.45, 2.75), (-2.4, -2.2),
                 (1.2, -3.35)):
        shrub(model, fr, s, p, rng.uniform(0.07, 0.12), colour=(104, 122, 54))
    return model


# --- Forest plantation --------------------------------------------------------

FOREST_DIMS = (3, 3)
FOREST = plot_of(FOREST_DIMS)


def sheaf(model, fr, s, p, a, rows=4, wide=1.0, seed=0):
    log_pile(model, along(fr, s, p, a), 0, 0, 0.5 * wide, rows=rows, r=0.042,
             seed=seed)


def forest_plantation():
    model = Model()
    fr, hs, hp = FOREST
    earth = (140, 92, 62)
    ground(model, yard(fr, (88, 116, 52), blotch=0.36, lines=rut(
        ((2.0, 0.55), (1.2, 0.6), (0.6, 0.2), (0.0, 0.3), (-0.6, -0.2),
         (-1.0, -0.9)), 0.3, earth), discs=(
        (0.1, 0.35, 0.5, earth), (-0.75, -0.6, 0.4, earth),
        (-0.4, 0.95, 0.4, (150, 110, 74)))), FOREST_DIMS,
        plot_corners(fr, hs, hp))
    board = (164, 164, 160)
    for p in (-1.35, -0.85):
        pitched(model, fr, -1.35, -0.75, p - 0.17, p + 0.17, 0.22, 0.34,
                sheeting(fr, board, pitch=0.04), (178, 180, 180),
                wall_colour=board, tiles=seams)
        dock_door(model, fr, (-0.75, p - 0.12), (-0.75, p + 0.12), (-1, 0),
                  h=0.17, colour=(120, 92, 66))
    for k, (s, p, a) in enumerate(((-0.95, -0.2, 90), (-0.95, 0.35, 90),
                                   (-0.55, 0.95, 90), (-0.95, 0.95, 90),
                                   (0.45, 0.85, 20), (0.75, -0.1, 0))):
        sheaf(model, fr, s, p, a, rows=4 if k < 4 else 3, seed=k)
    plank_stack(model, fr, -0.3, -0.75, 0.4, 0.2, 0.15)
    plank_stack(model, fr, -0.3, -1.05, 0.4, 0.2, 0.1)
    truck(model, fr, -0.35, -0.35, a=30, cab=(186, 40, 34), load="flat")
    for k in range(3):
        add_beam(model, along(fr, -0.35, -0.35, 30).world(-0.18, -0.045
                                                         + 0.045 * k, 0.08),
                 along(fr, -0.35, -0.35, 30).world(0.05, -0.045 + 0.045 * k,
                                                   0.08), 0.04, (150, 108, 68))
    loader(model, fr, 0.15, 0.2, a=120, colour=(200, 120, 40))
    # A felled tree across the track side, stumps where others stood.
    f = along(fr, 1.0, 1.0, 100)
    add_beam(model, f.world(-0.3, 0, 0.05), f.world(0.45, 0, 0.03), 0.035,
             (112, 84, 56))
    for k in range(5):
        for side in (-1, 1):
            add_beam(model, f.world(0.0 + 0.09 * k, 0, 0.05),
                     f.world(-0.12 + 0.09 * k, side * (0.17 - 0.025 * k), 0.06),
                     0.03, (52, 92, 50))
    rng = random.Random(9)
    for _ in range(15):
        s, p = rng.uniform(0.2, 1.4), rng.uniform(1.15, 1.6)
        add_frustum(model, fr, s, p, 0.03, 0.026, 0, 0.035, (112, 80, 52),
                    n=7, top_shader=None)
        add_frustum(model, fr, s, p, 0.022, 0.022, 0.035, 0.037,
                    (222, 188, 122), n=7)
    # Rows of planted fir down the left side and the front, old ones
    # behind.
    for i in range(9):
        for j in range(3):
            fir(model, fr, 1.85 - 0.26 * i + 0.05 * (j % 2), -1.62 + 0.24 * j,
                0.55 + 0.08 * rng.random(), seed=i * 3 + j)
    for i in range(6):
        for j in range(2):
            fir(model, fr, 1.82 - 0.27 * j, -0.75 + 0.22 * i,
                0.5 + 0.1 * rng.random(), seed=40 + i * 2 + j)
    for s, p, h in ((-1.7, 0.0, 1.05), (-1.75, 0.55, 0.9), (-1.65, 1.3, 1.1),
                    (-1.2, 1.5, 0.95), (1.7, 1.4, 1.0), (1.35, 1.58, 0.8),
                    (-1.78, -0.45, 0.8), (-0.1, 1.55, 0.95)):
        fir(model, fr, s, p, h)
    return model


SITES = {
    "sand_quarry_dd": Site("sand_quarry_dd", SAND_DIMS, sand_quarry, SAND),
    "Stonequarry": Site("stonequarry", STONE_DIMS, stone_quarry, STONE),
    "open_coal_mine": Site("open_coal_mine", COAL_DIMS, open_coal_mine, COAL),
    "Erzbergwerk": Site("erzbergwerk", ORE_DIMS, ore_mine, ORE),
    "ForestPlantation": Site("forestplantation", FOREST_DIMS,
                             forest_plantation, FOREST, winter=True),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
