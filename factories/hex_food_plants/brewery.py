"""The Acme brewery: the malting tower in the back corner of a walled
yard, a tiled hall on either side of it, two silos, six tanks, and the
old rubble store by the gate."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import ground, plot_corners
from tools.threed.hex_synth import hash_noise01
from tools.threed.plot import (
    arches, box, gabled, gateway, lathe, limb, on_wall, plate, sashes)
from tools.threed.props import (
    along, pipe, rect, ring_solid, truck, turned_frame, wall_sign)
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import (
    add_block, add_frustum, add_solid, add_spheroid)
from tools.threed.textures import (
    cloud, masonry, render_coat, roofing, seams, sheeting, weathered, yard)

DIMS = (4, 4)
# The original's square; `Site.shrink` brings it inside the hexes.
PLOT = (turned_frame(DIMS, 120), 2.48, 2.48)
FR = PLOT[0]

LIME = (255, 246, 236)
TILES = (150, 82, 70)
SLATE = (150, 158, 152)
RUBBLE = (238, 208, 184)
CORNICE = (164, 162, 150)
WALL = (255, 250, 232)
YARD = (174, 166, 170)
GLASS = (52, 58, 106)
IRON = (26, 26, 28)
CAB = (156, 188, 244)
STEEL = (166, 168, 196)
E = 2.48                    # half the original's plot
EAVE, RIDGE = 0.5, 0.76


def yard_paint():
    """Setts in clouds of wear, coal about the silos."""
    base = yard(FR, YARD, blotch=0.42, grain=0.08, setts=0.09, zones=(
        (1.3, E, -E, -0.55, (34, 40, 48)),))
    coal = yard(FR, (40, 48, 58), blotch=0.3, grain=1.4)

    def shader(wx, wy, sx, sy):
        rgb, keep = base(wx, wy, sx, sy)
        s, p = FR.local(wx, wy)
        on = (s > 1.3) & (p < -0.5 - 0.3 * cloud(s, p, 0.2))
        rgb[on] = coal(wx, wy, sx, sy)[0][on]
        return rgb, keep
    return shader


def tall_windows(model, side, wall, at, z0=0.15, h=0.32, w=0.1):
    sashes(model, FR, side, wall, at, w, z0, h, cols=2, rows=5, glass=GLASS,
           frame=(84, 88, 122))
    on_wall(model, FR, side, wall, at, w + 0.05, z0 - 0.03, z0 - 0.012,
            (110, 106, 98), 0.02)


def tiled(model, s0, s1, p0, p1, ridge_on):
    """A limewashed hall under a pitched roof of clay tiles."""
    gabled(model, FR, s0, s1, p0, p1, EAVE, RIDGE, LIME, TILES,
           ridge_on=ridge_on, coat=render_coat(FR, LIME, stain=0.03),
           over=0.012, tiles=lambda fr, c: roofing(fr, c, course=0.03,
                                                   tab=0.04, vary=0.28))


def tower(model):
    a, b, top, rim = -E, -1.24, 1.134, 0.155
    coat = render_coat(FR, LIME, stain=0.03)
    add_block(model, FR, a, b, a, b, 0.0, 1.0, LIME, side_shader=coat,
              top_shader=speckle_shader((178, 172, 160)))
    for r in ((a, b, a, a + rim), (a, b, b - rim, b), (a, a + rim, a, b),
              (b - rim, b, a, b)):
        add_block(model, FR, *r, 1.0, top, LIME, side_shader=coat,
                  top_shader=weathered(CORNICE, (146, 146, 134), size=0.3))
    for side, wall in (("s", b), ("back s", a), ("p", a), ("back p", b)):
        # A cornice in two bands, a dark line between them.
        for z0, z1, colour in ((1.105, top, CORNICE),
                               (1.09, 1.105, (84, 78, 66)),
                               (1.045, 1.09, (186, 180, 168)),
                               (1.03, 1.045, (120, 112, 98))):
            plate(model, FR, side, wall, box(a, b, z0, z1), colour, off=0.004)
        at = {"s": (-2.325, -1.86, -1.395), "back p": (-1.53, -2.31)}.get(
            side, (-2.2, -1.52))
        sashes(model, FR, side, wall, at, 0.13, 0.8, 0.165, cols=2, rows=2,
               glass=(36, 62, 76), frame=(164, 188, 180))
        on_wall(model, FR, side, wall, at, 0.26, 0.755, 0.77, (150, 142, 124),
                0.02)
        if side.startswith("back s") or side == "p":
            tall_windows(model, side, wall, at, z0=0.25)
    gateway(model, FR, "p", a, -1.86, 0.26, 0.34, leaf=(140, 26, 44), leaves=2)
    # Bent pipes, a planted trough and two ventilators on the roof.
    for s, p in ((-1.55, -2.17), (-1.55, -2.01), (-1.55, -1.7),
                 (-1.55, -1.55)):
        limb(model, FR, [(s, p, 1.0), (s, p, 1.13), (s - 0.04, p + 0.04, 1.17)],
             0.034, (214, 214, 216))
    add_block(model, FR, -1.96, -1.84, -2.12, -1.6, 1.0, 1.06, (62, 60, 92),
              top_shader=speckle_shader((78, 104, 82)))
    for p in (-2.02, -1.72):
        lathe(model, FR, -2.22, p, [(1.0, 0.022, STEEL), (1.06, 0.05, STEEL),
                                    (1.11, 0.02, STEEL)], n=10)


def pots(model, p):
    """Two squat stacks on a brick base astride the ridge of the right
    hall."""
    brick = masonry(FR, (150, 112, 104), h=0.03, w=0.05)
    add_block(model, FR, -2.015, -1.705, p, p + 0.155, 0.6, 0.92,
              (150, 112, 104), side_shader=brick)
    brass = (208, 186, 146)
    for s in (-1.785, -1.935):
        lathe(model, FR, s, p + 0.078, [
            (0.92, 0.055, brass), (1.09, 0.055, (92, 78, 56)),
            (1.12, 0.06, (62, 52, 40)), (1.15, 0.05, IRON)], n=12)


def left_hall(model):
    wall = -1.24
    tiled(model, -1.24, 1.24, -E, wall, "s")
    # The shop under its awning, on a loading platform.
    add_block(model, FR, 0.0, 1.24, wall, -0.98, 0.0, 0.07, (132, 132, 116),
              side_color=(92, 86, 96))
    tin = (190, 184, 206)
    low = [FR.world(s, p, z) for s, p, z in (
        (-0.16, wall, 0.43), (1.24, wall, 0.43), (1.24, wall + 0.17, 0.33),
        (-0.16, wall + 0.17, 0.33))]
    add_solid(model, low, [(x, y, z + 0.012) for x, y, z in low], tin,
              top_shader=seams(FR, tin, pitch=0.06))
    for a, b in ((0.62, 1.12), (0.02, 0.5)):
        plate(model, FR, "back p", wall, box(a, b, 0.09, 0.3), (106, 132, 200))
        for k in range(4):
            on_wall(model, FR, "back p", wall, (a + (b - a) * k / 3,), 0.018,
                    0.09, 0.3, (78, 92, 150), 0.012)
    for s in (0.6, 1.17):
        add_block(model, FR, s - 0.03, s + 0.03, -1.09, -1.03, 0.07, 0.17,
                  (176, 14, 18))
        limb(model, FR, [(s, -1.06, 0.17), (s, -1.06, 0.23),
                         (s - 0.05, -1.06, 0.23)], 0.022, IRON)
    tall_windows(model, "back p", wall, (-0.52, -1.12), h=0.27)
    arches(model, FR, "back p", wall, (-0.84,), 0.33, 0.42, (146, 24, 48),
           (150, 142, 136))
    for z in (0.12, 0.27):
        on_wall(model, FR, "back p", wall, (-0.84,), 0.27, z, z + 0.014,
                (70, 12, 26), 0.02)
    tall_windows(model, "p", -E, [-0.95 + 0.38 * k for k in range(6)], h=0.27)
    sashes(model, FR, "s", 1.24, (-2.12, -1.6), 0.13, 0.17, 0.2,
           glass=GLASS, frame=(164, 188, 180))
    # The firm's name on a board on the roof, stayed behind.
    p, a, b, z0, z1 = -1.34, -0.57, 0.6, 0.555, 0.95
    add_block(model, FR, a, b, p - 0.012, p + 0.012, z0, z1, (255, 246, 214))
    for r in ((a, b, z0 - 0.012, z0 + 0.008), (a, b, z1 - 0.008, z1 + 0.012),
              (a - 0.008, a + 0.012, z0, z1), (b - 0.012, b + 0.008, z0, z1)):
        add_block(model, FR, r[0], r[1], p - 0.018, p + 0.018, r[2], r[3], IRON)
    for text, z in (("ACME", 0.765), ("BREWERY", 0.58)):
        wall_sign(model, FR, text, (0.015, p + 0.012), "s", 1, z, dot=0.0225,
                  ink=(14, 14, 14), board=None, off=0.004)
    for s in (a + 0.02, (a + b) / 2, b - 0.02):
        back = (s, p - 0.2, 0.75)
        for z in (z0, (z0 + z1) / 2, z1):
            limb(model, FR, [(s, p, z), back], 0.016, IRON)


def right_hall(model):
    wall, end = -1.24, 0.93
    tiled(model, -E, wall, -1.24, end, "p")
    tall_windows(model, "s", wall, (-1.03, -0.72, -0.41, 0.06, 0.37, 0.68))
    tall_windows(model, "back s", -E, (-0.95, -0.55, -0.15, 0.25, 0.65))
    tall_windows(model, "back p", end, (-2.2, -1.86, -1.52), h=0.27)
    pots(model, -0.93)
    pots(model, 0.31)


def silo(model, s, p):
    """An eight-sided silo of concrete, a ladder up the side to the
    yard."""
    f = along(FR, s, p, 45 + 22.5)
    r, h = 0.23, 1.13
    side = weathered((250, 236, 220), (226, 208, 192), size=0.3, share=0.4)
    lead = (112, 124, 128)
    add_frustum(model, f, 0, 0, r, r, 0.0, h, (250, 236, 220), n=8,
                side_shader=side)
    for z0, r0, z1, r1 in ((h, r * 1.03, h + 0.12, 0.15),
                           (h + 0.12, 0.15, h + 0.19, 0.0)):
        add_frustum(model, f, 0, 0, r0, r1, z0, z1, lead, n=8)
    flat = r * math.cos(math.pi / 8)
    g = along(FR, s, p, 45)
    plate(model, g, "s", flat, box(-0.05, 0.05, h - 0.13, h - 0.02),
          (142, 158, 172))
    plate(model, g, "s", flat, box(-0.03, 0.03, h - 0.11, h - 0.04),
          (52, 66, 82), off=0.01)
    for t in (-0.032, 0.032):
        plate(model, g, "s", flat, box(t - 0.008, t + 0.008, 0.0, h - 0.13),
              (104, 108, 116))
    for k in range(24):
        z = 0.02 + (h - 0.15) * k / 24
        plate(model, g, "s", flat, box(-0.03, 0.03, z, z + 0.018),
              (104, 108, 116))
    limb(model, g, [(0.0, flat + 0.03, 0.0), (0.0, flat + 0.03, h - 0.02),
                    (0.0, flat - 0.02, h)], 0.03, (208, 206, 226))


def lager_tank(model, s, p):
    """A steel tank on four legs, the brewery's yellow band round it."""
    white, green = (240, 240, 232), (130, 166, 154)
    for a in (-0.09, 0.09):
        for b in (-0.09, 0.09):
            limb(model, FR, [(s + a, p + b, 0.0), (s + a, p + b, 0.3)], 0.016,
                 (200, 206, 196))
    lathe(model, FR, s, p, [
        (0.03, 0.04, (92, 112, 106)), (0.14, 0.05, (62, 78, 80)),
        (0.25, 0.145, white), (0.33, 0.149, (246, 190, 40)),
        (0.42, 0.149, white), (0.6, 0.149, green), (0.6, 0.158, green),
        (0.66, 0.12, green), (0.71, 0.035, white), (0.76, 0.035, white),
        (0.765, 0.0, white)], n=18)
    add_spheroid(model, FR, s + 0.05, p + 0.05, 0.1, 0.016, (250, 180, 20),
                 rings=3, n=6)


def rubble(fr, base, *, size=0.1, joint=0.3):
    """Stones of every shape: a wall in cells round scattered points,
    `size` apart, the joints between them dark."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        x, y = (s + p) / size, wz / (0.72 * size)
        i, j = np.floor(x), np.floor(y)
        near, second = np.full(len(x), 9.0), np.full(len(x), 9.0)
        tone = np.zeros(len(x))
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a = ((i + di) % 4096).astype(np.uint32)
                b = ((j + dj) % 4096).astype(np.uint32)
                u = i + di + 0.15 + 0.7 * hash_noise01(a, b)
                v = j + dj + 0.15 + 0.7 * hash_noise01(a + 71, b + 13)
                d = np.hypot(x - u, y - v)
                first = d < near
                second = np.where(first, near, np.minimum(second, d))
                tone = np.where(first, hash_noise01(a + 5, b + 9), tone)
                near = np.where(first, d, near)
        k = np.where(second - near < 0.13, joint, 0.82 + 0.3 * tone)
        return np.clip(base * k[:, None], 0, 255), np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def lancets(model, side, wall, at):
    """Round-headed windows in pale frames."""
    for t in at:
        for r, z0, colour, off in ((0.056, 0.13, (200, 214, 196), 0.006),
                                   (0.042, 0.15, (112, 150, 138), 0.01)):
            head = [(t + r * math.cos(a), 0.32 + r * math.sin(a))
                    for a in (math.pi * k / 6 for k in range(7))]
            plate(model, FR, side, wall, [(t - r, z0), (t + r, z0), *head],
                  colour, off=off)


def store(model):
    """The rubble store, corrugated over a steep roof."""
    s0, s1, p0, p1 = 1.24, E, 0.0, E
    stone = rubble(FR, RUBBLE)
    gabled(model, FR, s0, s1, p0, p1, 0.48, 0.98, RUBBLE, SLATE, ridge_on="p",
           coat=stone, over=0.0,
           tiles=lambda fr, c: seams(fr, c, pitch=0.05, across=True))
    at = [p + d for p in (0.41, 1.17, 1.93) for d in (-0.155, 0.0, 0.155)]
    for side, wall in (("s", s1), ("back s", s0)):
        lancets(model, side, wall, at)
    for side, wall in (("back p", p1), ("p", p0)):
        sashes(model, FR, side, wall, (1.47, 2.08), 0.13, 0.14, 0.26, cols=2,
               rows=3, glass=(40, 48, 44), frame=(186, 204, 200))
        for s in (1.78, 1.95):
            ring = [(s + 0.042 * math.cos(a), 0.66 + 0.042 * math.sin(a))
                    for a in (math.pi * k / 5 for k in range(10))]
            plate(model, FR, side, wall, ring, (40, 28, 18))
    gateway(model, FR, "p", p0, 1.775, 0.24, 0.33, leaf=(104, 74, 52), leaves=2)


def hut(model):
    """The porter's, of boards on a footing."""
    s0, s1, p0, p1 = 0.0, 0.31, 2.02, E - 0.01
    wood = (212, 140, 82)
    add_block(model, FR, s0, s1, p0, p1, 0.0, 0.13, (196, 184, 166),
              side_shader=masonry(FR, (196, 184, 166), h=0.035, w=0.06))
    gabled(model, FR, s0, s1, p0, p1, 0.37, 0.45, wood, STEEL, z0=0.13,
           ridge_on="p", coat=sheeting(FR, wood, pitch=0.055, depth=0.24),
           over=0.02, tiles=lambda fr, c: seams(fr, c, pitch=0.06))
    for side, wall in (("s", s1), ("back s", s0)):
        sashes(model, FR, side, wall, ((p0 + p1) / 2,), 0.17, 0.2, 0.13,
               glass=(74, 78, 74), frame=(36, 36, 36))
        for p in (p0 + 0.07, p1 - 0.06):
            on_wall(model, FR, side, wall, (p,), 0.035, 0.26, 0.31,
                    (250, 250, 250), 0.02)
    gateway(model, FR, "p", p0, 0.15, 0.14, 0.33, leaf=(110, 66, 38))


def gate_post(model, s0, s1):
    p0 = E - 0.155
    paint = render_coat(FR, WALL, stain=0.03)
    add_block(model, FR, s0, s1, p0, E, 0.0, 0.42, WALL, side_shader=paint)
    s, p = (s0 + s1) / 2, E - 0.08
    limb(model, FR, [(s, p, 0.42), (s, p, 0.78)], 0.03, (50, 50, 54))
    for a, b in ((0.05, 0.0), (-0.05, 0.0), (0.0, 0.05), (0.0, -0.05)):
        limb(model, FR, [(s, p, 0.78), (s + a, p + b, 0.77)], 0.02, IRON)
        add_spheroid(model, FR, s + a, p + b, 0.735, 0.026, (252, 252, 248),
                     rings=5, n=8)


def brewery():
    model = Model()
    ground(model, yard_paint(), DIMS, plot_corners(*PLOT))
    tower(model)
    left_hall(model)
    right_hall(model)
    store(model)
    hut(model)
    # The wall round the rest of the yard.
    t = 0.155
    paint = render_coat(FR, WALL, stain=0.05)
    for r in ((E - t, E, -E, 0.0), (1.24, E, -E, t - E),
              (-E, -0.62, E - t, E), (-E, t - E, 0.93, E)):
        add_block(model, FR, *r, 0.0, 0.25, WALL, side_shader=paint)
    gate_post(model, 0.98, 1.24)
    gate_post(model, -0.75, -0.62)

    silo(model, 1.78, -1.94)
    silo(model, 1.78, -1.32)
    for s in (-1.78, -2.09):
        for k in range(3):
            lager_tank(model, s, 1.17 + 0.31 * k)
    pipe(model, FR, ((-1.66, 1.17, 0.02), (-1.5, 1.17, 0.02),
                     (-1.5, 1.8, 0.02), (-1.66, 1.8, 0.02)), 0.026, STEEL,
         material=None)
    pipe(model, FR, ((-1.5, 1.17, 0.02), (-1.42, 1.02, 0.02),
                     (-1.42, 1.02, 0.4), (-1.34, 0.95, 0.44),
                     (-1.3, 0.93, 0.36)), 0.03, STEEL, material=None)
    # An old tank wagon's body between the silos and the store.
    ring_solid(model, FR, rect(1.27, 1.98, -0.84, -0.68), 0.06,
               rect(1.27, 2.0, -0.88, -0.65), 0.32, (206, 210, 206),
               side_color=(236, 234, 214))
    for s in (1.4, 1.85):
        add_block(model, FR, s - 0.03, s + 0.03, -0.86, -0.67, 0.0, 0.07,
                  (96, 58, 36))
    for s, p in ((-0.2, -1.12), (-0.51, -1.12)):
        add_block(model, FR, s - 0.1, s + 0.1, p - 0.1, p + 0.08, 0.0, 0.17,
                  (190, 204, 186), side_shader=sheeting(
                      FR, (184, 200, 182), pitch=0.045))
    truck(model, FR, 0.17, -0.8, a=90, cab=CAB, colour=(146, 16, 18),
          length=0.6)
    truck(model, FR, -1.08, 0.1, a=-90, cab=CAB, colour=(14, 110, 12),
          length=0.6)
    truck(model, FR, -1.3, 1.08, a=0, cab=CAB, colour=(134, 14, 16),
          load="tipper", length=0.6)
    add_block(model, FR, -1.58, -1.15, 1.02, 1.14, 0.11, 0.137, (186, 176, 90),
              top_shader=speckle_shader((186, 176, 90)))
    return model
