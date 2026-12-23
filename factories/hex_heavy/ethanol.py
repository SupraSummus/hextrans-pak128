"""The ethanol plant: ten tanks and three columns within a brick wall, and
two houses of green sheet at the street with a pipe on lattice towers
between them, a corn cob on the one roof and "SP" on the other."""
from __future__ import annotations

import math

from factories.hex_heavy.parts import mast_lamp, plated, stack, windows
from tools.threed.building_kit import ground, plot_corners
from tools.threed.factory_kit import lattice_tower
from tools.threed.plot import box, ladder, lathe, limb, palings, plate
from tools.threed.props import along, rect, shade, turned_frame, wall_sign
from tools.threed.render import Model
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_solid, add_spheroid)
from tools.threed.textures import sheeting, weathered, yard

DIMS = (3, 3)
FR = turned_frame(DIMS, 120)
PLOT = (FR, 1.86, 1.86)

COBBLE = (146, 152, 132)
FLOOR = (112, 108, 106)
KERB = (206, 206, 200)
SHEET = (246, 250, 174)
ROOF = (168, 158, 86)
TRIM = (196, 184, 132)
BRICK = (172, 122, 98)
PALE = (232, 226, 226)
PIPE = (176, 176, 174)
INK = (224, 200, 160)
LAMP_POST = (24, 24, 26)

W = 1.67                    # the walls and houses at the street
EAVE = 0.79


def panel_wall(fr):
    return sheeting(fr, SHEET, pitch=0.078, depth=0.07)


def boards(fr):
    base = weathered(ROOF, (150, 118, 48), size=0.13, share=0.42)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = base(wx, wy, sx, sy, wz)
        s = fr.local(wx, wy)[0]
        rgb[(s / 0.115) % 1.0 < 0.16] *= 0.88
        return rgb, keep
    shader.wants_z = True
    return shader


def slope(model, fr, s0, s1, a, b, colour=ROOF):
    """A slab of roof from `(p, z)` `a` up to `b`, its ends trimmed."""
    (p0, z0), (p1, z1) = a, b
    pts = [(s0, p0, z0), (s1, p0, z0), (s1, p1, z1), (s0, p1, z1)]
    add_solid(model, [fr.world(s, p, z) for s, p, z in pts],
              [fr.world(s, p, z + 0.035) for s, p, z in pts], TRIM,
              top_shader=boards(fr))
    # Boards along the verges and the edges.
    for i in range(4):
        limb(model, fr, [(s, p, z + 0.03) for s, p, z in
                         (pts[i], pts[(i + 1) % 4])], 0.032, TRIM)


def corn_house(model):
    """The left one, its roof falling one way."""
    s0, s1, p0, p1, top = 0.47, W, -1.72, -1.1, 1.09
    ring = rect(s0, s1, p0, p1)
    zs = (top, top, EAVE, EAVE)
    inside = FR.world((s0 + s1) / 2, (p0 + p1) / 2, 0.3)
    coat = panel_wall(FR)
    for i in range(4):
        a, b, za, zb = ring[i], ring[(i + 1) % 4], zs[i], zs[(i + 1) % 4]
        add_face(model, [FR.world(*a, 0), FR.world(*b, 0), FR.world(*b, zb),
                         FR.world(*a, za)], SHEET, outward=inside, shader=coat)
    fall = (top - EAVE) / (p1 - p0)
    slope(model, FR, s0 - 0.04, s1 + 0.04, (p1 + 0.05, EAVE - 0.05 * fall),
          (p0 - 0.04, top + 0.04 * fall))
    low, high = (0.13, 0.31), (0.47, 0.65)
    for z0, z1 in (low, high):
        windows(model, FR, "s", s1, (-1.62, -1.46, -1.22), z0, z1)
        windows(model, FR, "back p", p1, (1.55, 1.4, 1.15, 0.79, 0.62), z0, z1)
        windows(model, FR, "back s", s0, (-1.57, -1.41, -1.25), z0, z1)
        windows(model, FR, "p", p0, (0.62, 0.78, 1.0, 1.16, 1.38, 1.54), z0,
                z1)
    house_letter(model, "A", -1.2)

    def on_roof(s, p, up=0.04):
        return FR.world(s, p, EAVE + (p1 - p) * fall + up)
    # The cob in its wreath, lying across the slope.
    c = (1.07, -1.41)
    centre = on_roof(*c, -1.0)

    def spot(ds, dp, rs, rp, colour, up, n=14):
        pts = [on_roof(s, p, up) for s, p in (
            (c[0] + ds + rs * math.cos(2 * math.pi * k / n),
             c[1] + dp + rp * math.sin(2 * math.pi * k / n))
            for k in range(n))]
        for i in range(1, n - 1, 2):
            add_face(model, [pts[0], pts[i], pts[i + 1], pts[min(i + 2, n - 1)]],
                     colour, outward=centre)
    spot(0, 0, 0.27, 0.225, (130, 158, 56), 0.040)
    spot(0, 0, 0.245, 0.2, (206, 196, 130), 0.043)
    spot(0.02, 0.0, 0.075, 0.19, (92, 140, 34), 0.047)
    spot(-0.02, -0.02, 0.05, 0.16, (226, 184, 66), 0.050)
    for ds in (-0.16, 0.16):
        spot(ds, 0.05, 0.05, 0.05, (120, 160, 84), 0.047, n=8)
    for s, p in ((1.55, -1.42), (0.72, -1.5)):
        vent(model, s, p, EAVE + (p1 - p) * fall)


def sp_house(model):
    """The right one, a ridge along the street."""
    mid, s1, p0, p1 = 1.08, W, 0.49, W
    s0, low = 0.5, 0.29
    side = along(FR, 0, 0, 90)          # its `s` is `p`, its `p` is `-s`
    ridge, back = 1.07, 0.84
    coat = panel_wall(FR)
    inside = FR.world(1.0, 1.0, 0.3)
    for p in (p0, p1):
        for quad in (((s0, 0), (mid, 0), (mid, ridge), (s0, back)),
                     ((mid, 0), (s1, 0), (s1, EAVE), (mid, ridge))):
            add_face(model, [FR.world(s, p, z) for s, z in quad], SHEET,
                     outward=inside, shader=coat)
    add_block(model, FR, s1 - 0.02, s1, p0, p1, 0, EAVE, SHEET,
              side_shader=coat)
    add_block(model, FR, s0, s0 + 0.02, p0, p1, 0, back, SHEET,
              side_shader=coat)
    add_block(model, FR, low, s0, p0 + 0.02, p1, 0, 0.62, SHEET,
              side_shader=coat)
    # The frame's `p` runs along `-s`: the slopes fall to both sides.
    drop = (ridge - EAVE) / (s1 - mid)
    fall = (ridge - back) / (mid - s0)
    slope(model, side, p0 - 0.04, p1 + 0.04, (-s1 - 0.05, EAVE - 0.05 * drop),
          (-mid, ridge))
    slope(model, side, p0 - 0.04, p1 + 0.04, (-s0 + 0.04, back - 0.04 * fall),
          (-mid, ridge))
    slope(model, side, p0, p1 + 0.04, (-low + 0.04, 0.6), (-s0, 0.67))
    for z0, z1 in ((0.13, 0.31), (0.47, 0.65)):
        windows(model, FR, "s", s1, (0.61, 0.76, 1.0, 1.15, 1.39, 1.55), z0, z1)
        windows(model, FR, "back p", p1, (1.56, 1.41, 1.17, 1.02, 0.78, 0.63),
                z0, z1)
        windows(model, FR, "p", p0, (1.56, 1.41, 0.78, 0.63), z0, z1)
        windows(model, FR, "back s", low, (0.65, 0.8, 1.05, 1.35, 1.5), z0,
                min(z1, 0.55))
    windows(model, FR, "back p", p1, (0.38,), 0.2, 0.38)
    plate(model, FR, "back p", p1, box(1.0, 1.17, 0.72, 0.9), (190, 190, 182),
          shader=sheeting(FR, (190, 190, 182), pitch=0.03, depth=0.2))
    house_letter(model, "B", 0.57)

    # The letters stand upright to one who looks up the street's slope.
    def on_roof(s, p):
        return (s, p, EAVE + (s1 - s) * drop + 0.045)
    strokes = {
        "S": [(1, 0.85), (0.75, 1), (0.25, 1), (0, 0.8), (0.25, 0.55),
              (0.75, 0.45), (1, 0.2), (0.75, 0), (0.25, 0), (0, 0.15)],
        "P": [(0, 0), (0, 1), (0.7, 1), (1, 0.85), (1, 0.6), (0.7, 0.45),
              (0, 0.45)]}
    for c, at in (("S", 0.8), ("P", 1.12)):
        limb(model, FR, [on_roof(1.5 - 0.26 * y, at + 0.17 * x)
                         for x, y in strokes[c]], 0.03, INK)
    for p, s in ((0.86, 0.9), (1.42, 0.8)):
        vent(model, s, p, back + (s - s0) * fall)


def house_letter(model, c, p):
    plate(model, FR, "s", W, box(p - 0.07, p + 0.07, 0.36, 0.48), (66, 66, 66),
          off=0.012)
    wall_sign(model, FR, c, (p, W), "p", 1, 0.37, dot=0.015,
              ink=(240, 240, 240), board=(66, 66, 66), off=0.016)


def vent(model, s, p, z):
    lathe(model, FR, s, p, [(z, 0.026, (240, 240, 240)),
                            (z + 0.1, 0.026, (30, 30, 30)),
                            (z + 0.12, 0.036, (30, 30, 30)),
                            (z + 0.17, 0.02, (30, 30, 30))], n=8)


def tank(model, s, p, hatch=1):
    r, h = 0.274, 0.72
    add_frustum(model, FR, s, p, r, r, 0, h, PALE, n=24,
                side_shader=plated(FR, s, p, PALE, stain=(170, 140, 140),
                                   h=0.075, n=26))
    add_frustum(model, FR, s, p, r * 1.02, 0.03, h, h + 0.13, PALE, n=24,
                side_shader=plated(FR, s, p, PALE, stain=(196, 164, 164),
                                   h=9.0, n=20, seam=0.88))
    lathe(model, FR, s, p, [(h + 0.12, 0.035, PIPE), (h + 0.24, 0.035, PIPE)],
          n=8)
    # The hatch lies on the cone, the ladder leads to the camera's side.
    hs, hp = s - 0.02 - 0.09 * hatch, p + 0.02 + 0.09 * hatch
    if hatch < 0:
        hs, hp = s + 0.1, p - 0.1
    for q, c in ((0.055, (92, 72, 72)), (0.035, (190, 176, 176)),
                 (0.018, (66, 52, 52))):
        add_frustum(model, FR, hs, hp, q, q, h, h + 0.1 - 0.12 * q, c, n=10)
    d = 0.202
    ladder(model, FR, (s + d + 0.02, p + d - 0.01), (s + d - 0.02, p + d + 0.03),
           0.0, h)


def tanks(model):
    rows = (-1.35, -0.76, -0.17)
    for p in (-0.98, -0.36, 0.28, 0.9):
        n = 3 if p in (-0.98, 0.9) else 2
        for s in rows[:n]:
            tank(model, s, p, hatch=-1 if (p, s) == (0.9, -0.17) else 1)
        z = 0.92
        limb(model, FR, [(rows[0], p, z), (rows[n - 1], p, z)], 0.036, PIPE)
    for s, p, h in ((0.05, 0.1, 0.52), (-0.05, 0.43, 0.46)):
        add_frustum(model, FR, s, p, 0.16, 0.16, 0, h, PALE, n=18,
                    side_shader=plated(FR, s, p, PALE, n=16, h=0.1))
        add_spheroid(model, FR, s, p, h, 0.16, PALE, rise=0.7, dome=True,
                     rings=4, n=18)
        limb(model, FR, [(s, p, h + 0.1), (s, p, h + 0.22),
                         (0.2, 0.25, 0.95)], 0.03, PIPE)


def column(model, s, p, r, h, *, side=1, over=0.12):
    """A column and the pipe that leaves its top and comes down beside."""
    add_frustum(model, FR, s, p, r, r, 0, h, PALE, n=18,
                side_shader=plated(FR, s, p, PALE, stain=(190, 150, 146), n=9,
                                   h=0.12))
    add_spheroid(model, FR, s, p, h, r, PALE, rise=0.6, dome=True, rings=4,
                 n=18)
    add_frustum(model, FR, s, p, r * 1.5, r * 1.5, 0, 0.05, (120, 120, 120),
                n=14)
    d = (r + 0.05) * 0.72 * side
    s1, p1, z = s - d, p + d, h + r * 0.5 + over
    w = max(0.04, r * 0.32)
    limb(model, FR, [(s, p, h), (s, p, z), (s1, p1, z), (s1, p1, 0.1)], w, PIPE)
    n = round(h / 0.32)
    for k in range(1, n):
        limb(model, FR, [(s, p, h * k / n), (s1, p1, h * k / n)], w * 1.4,
             (150, 150, 150))


def columns(model):
    column(model, 0.69, -0.69, 0.055, 1.04, over=0.08)
    column(model, 0.5, -0.31, 0.137, 2.36, side=-1)
    column(model, 0.23, -0.04, 0.078, 1.84)
    ladder(model, FR, (0.62, -0.22), (0.58, -0.18), 0.0, 2.3)
    # A stair winds up the big one.
    green, n = (92, 122, 104), 14
    for k in range(int(4.2 * n)):
        a = 0.6 + 2 * math.pi * k / n
        b = a + 2 * math.pi / n
        z = 1.0 + 1.25 * k / (4.2 * n)
        rise = 1.25 / (4.2 * n)
        ring = [(0.5 + r * math.cos(t), -0.31 + r * math.sin(t))
                for t, r in ((a, 0.14), (a, 0.215), (b, 0.215), (b, 0.14))]
        add_solid(model, [FR.world(*q, z) for q in ring],
                  [FR.world(*q, z + 0.018) for q in ring], (150, 156, 150))
        for up in (0.045, 0.08):
            limb(model, FR, [(*ring[1], z + up), (*ring[2], z + rise + up)],
                 0.014, green)


def walls(model):
    coat = weathered(BRICK, (134, 84, 66), size=0.12, share=0.5)
    h = 0.28

    def wall(s0, s1, p0, p1):
        add_block(model, FR, s0, s1, p0, p1, 0, h, BRICK, side_shader=coat)
        t = 0.012
        add_block(model, FR, s0 - t, s1 + t, p0 - t, p1 + t, h, h + 0.02,
                  shade(BRICK, 0.72))
    t = 0.05
    wall(-W, -1.03, W - t, W)
    wall(-0.39, 0.29, W - t, W)
    wall(-W, -W + t, -W, W)
    wall(-W, 0.47, -W, -W + t)
    wood = (176, 110, 34)
    add_block(model, FR, -1.03, -0.39, W - t, W - 0.01, 0, h - 0.02, wood,
              side_shader=sheeting(FR, wood, pitch=0.05, depth=0.16))
    for s0, s1 in ((-1.02, -0.72), (-0.7, -0.4)):
        limb(model, FR, [(s0, W, 0.02), (s1, W, 0.24)], 0.024, (140, 82, 20))
        limb(model, FR, [(s0, W, 0.24), (s1, W, 0.24)], 0.02, (140, 82, 20))
    white = (246, 246, 246)
    palings(model, FR, [(W, -1.1), (W, -0.42)], 0.0, 0.28, white,
            rails=(0.15, 1.0))
    palings(model, FR, [(W, -0.42), (W - 0.16, -0.28)], 0.0, 0.28, white,
            rails=(0.15, 1.0))
    palings(model, FR, [(W, -0.17), (W, 0.49)], 0.0, 0.28, white,
            rails=(0.15, 1.0))
    for side, wall_, t in (("s", W, -0.6), ("s", W, -0.0),
                           ("back p", W, -0.28), ("back p", W, -1.16)):
        plate(model, FR, side, wall_, box(t - 0.06, t + 0.06, 0.12, 0.23),
              (250, 246, 240), off=0.02)
        plate(model, FR, side, wall_, box(t - 0.035, t + 0.035, 0.155, 0.195),
              (232, 120, 110), off=0.024)
    # The porter's blue box.
    add_block(model, FR, 1.3, 1.44, -0.52, -0.34, 0, 0.24, (150, 196, 226))


def yard_pipes(model):
    for q in (1.42, 1.5):
        limb(model, FR, [(0.24, q, 0.1), (-1.3, q, 0.1), (-1.3, q, 0.02)],
             0.034, (190, 190, 188))
    # The brown pipe between the houses, on two towers.
    brown = (178, 120, 40)
    a, b = (1.08, -1.1, 0.56), (1.03, 0.5, 0.93)
    limb(model, FR, [a, b], 0.07, brown)
    for s, p, h in ((1.1, -0.9, 0.58), (1.08, -0.27, 0.72)):
        add_frustum(model, FR, s, p, 0.11, 0.11, 0, 0.03, (150, 156, 140), n=14)
        lattice_tower(model, FR, s, p, 0.055, 0.055, h, (240, 240, 240),
                      levels=round(h / 0.15), w=0.013)
    for s, p, h in ((-0.32, 1.6, 0.5), (-1.05, 1.6, 0.5), (-1.62, 1.6, 0.5),
                    (0.3, 1.6, 0.5), (-1.6, 0.9, 0.5), (-1.6, -1.5, 0.72),
                    (0.42, -1.62, 0.72)):
        for a in (45, 225):
            mast_lamp(model, FR, s, p, h, a=a, colour=LAMP_POST)


def ethanol_plant():
    model = Model()
    ground(model, yard(FR, COBBLE, blotch=0.12, grain=0.55, setts=0.045, zones=(
        (-W - 0.05, W + 0.05, -W - 0.05, W + 0.05, KERB),)), DIMS,
        plot_corners(*PLOT))
    add_face(model, [FR.world(s, p, 0.004) for s, p in rect(-W, W, -W, W)],
             FLOOR, outward=FR.world(0, 0, -1), shader=yard(
                 FR, FLOOR, blotch=0.3, grain=0.08, discs=(
                     (-0.5, 0.1, 1.1, (76, 74, 74)),
                     (0.35, 0.3, 0.45, (76, 74, 74)))))
    tanks(model)
    columns(model)
    corn_house(model)
    sp_house(model)
    walls(model)
    yard_pipes(model)
    mouth = stack(model, FR, 0.32, -1.23, 0.08, 2.54)
    for q in ((0.4, -1.32), (0.44, -1.28)):
        limb(model, FR, [(*q, 0), (*q, 2.4)], 0.014, (20, 18, 18))
    for k in range(8):
        limb(model, FR, [(0.42, -1.3, 0.2 + 0.31 * k),
                         (0.34, -1.24, 0.2 + 0.31 * k)], 0.02, (20, 18, 18))
    return model, mouth
