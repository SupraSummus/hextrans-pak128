"""The landmarks of `special_buildings/city`: churches, a mosque, old
houses, an arch, the Atomium."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import wall_quad
from tools.threed.factory_kit import fence, palm
from tools.threed.plot import (
    COBBLE, CORNERS, DARK_STONE, GLASS, GOLD, LEAF, PLOT, RED, SLATE, TRUNK,
    WHITE, arches, bed_square, broadleaf, cypress, dome, gabled, lathe, limb,
    loft, on_wall, paved, railing, slab, spire, viewer)
from tools.threed.props import (
    along, fir, hedge, lantern, pitched, shade, shrub)
from tools.threed.shaders import speckle_shader
from tools.threed.sights import arch_door, crenels, cross
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_roof, add_solid, add_spheroid,
    ngon)
from tools.threed.textures import (
    flowers, foliage, masonry, render_coat, sheeting, windows, yard)

STONE = (196, 190, 176)


def onion(model, fr: Frame, s, p, z, r, colour, finial=GOLD, *, rise=1.0,
          **kw):
    """An onion dome; `rise` scales its height."""
    lathe(model, fr, s, p, [
        (z + r * rise * q, max(r * k, 0.004), colour) for q, k in
        ((0.0, 1.0), (0.35, 1.15), (0.7, 1.0), (1.05, 0.6), (1.35, 0.15),
         (1.5, 0.0))], n=12, **kw)
    top = z + r * rise * 1.5
    add_frustum(model, fr, s, p, 0.008, 0.0, top, top + 0.07, finial, n=4)


def swirl(fr: Frame, s, p, a, b, *, turns=6, twist=9.0):
    """Stripes of `a` and `b` winding up round the axis at `(s, p)`."""
    a, b = np.array(a, float), np.array(b, float)

    def shader(wx, wy, sx, sy, wz):
        ds, dp = fr.local(wx, wy)
        t = turns * np.arctan2(dp - p, ds - s) / (2 * math.pi) + twist * wz
        return np.where((t % 1.0 < 0.5)[:, None], a, b), np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def church_02(model, fr, look):
    """Sandstone under teal roofs: a cross of two gabled halls, a chapel
    towards the left and a square tower in the corner before them."""
    wall, teal = (178, 146, 100), look.roof((66, 140, 140))
    paved(model, fr, look, (100, 126, 60), zones=[
        (0.55, PLOT, -PLOT, PLOT, COBBLE), (0.41, 0.55, -PLOT, PLOT,
                                            (128, 66, 56))])
    gabled(model, fr, -0.38, 0.38, -0.02, 0.4, 0.5, 0.77, wall, teal)
    gabled(model, fr, -0.3, 0.1, -0.26, 0.42, 0.5, 0.77, wall, teal,
           ridge_on="p")
    gabled(model, fr, -0.32, 0.02, -0.58, -0.2, 0.34, 0.6, wall, teal,
           ridge_on="p")
    gabled(model, fr, 0.05, 0.32, -0.4, 0.0, 0.26, 0.42, wall, teal,
           ridge_on="p")
    arches(model, fr, "p", -0.58, (-0.15,), 0.12, 0.36, (150, 190, 60), STONE)
    arches(model, fr, "s", 0.38, (0.12, 0.28), 0.07, 0.42, GLASS, STONE)
    on_wall(model, fr, "s", 0.32, (-0.3, -0.2, -0.1), 0.04, 0.08, 0.2, GLASS)
    w, s, p = 0.105, 0.26, -0.45
    add_block(model, fr, s - w, s + w, p - w, p + w, 0.0, 0.92, wall,
              side_shader=masonry(fr, wall))
    for side, at, c in (("s", p, s + w), ("p", s, p - w)):
        on_wall(model, fr, side, c, (at - 0.04, at + 0.04), 0.035, 0.56, 0.82,
                (84, 62, 40))
        arches(model, fr, side, c, (at,), 0.08, 0.2, (120, 66, 34), STONE)
    crenels(model, fr, s - w, s + w, p - w, p + w, 0.92, wall, h=0.04)
    cross(model, fr, s, p, 0.92, 0.18, SLATE, w=0.018)
    for q in (0.42, 0.0):
        cross(model, fr, 0.4 if q else -0.1, 0.19 if q else -0.26, 0.77, 0.09,
              DARK_STONE)
    fir(model, fr, 0.42, 0.52, 0.72, r=0.17, colour=(84, 122, 62),
        snow=look.snow)
    fir(model, fr, -0.42, -0.36, 0.42, r=0.1, colour=(84, 122, 62),
        snow=look.snow)
    for s, p in ((0.42, -0.12), (0.42, 0.0), (0.16, -0.6)):
        shrub(model, fr, s, p, 0.08, colour=(88, 136, 44), snow=look.snow)
    for edge in ((-0.61, -0.57, -0.6, 0.6), (-0.57, -0.34, -0.61, -0.57)):
        add_block(model, fr, *edge, 0.0, 0.13, wall)


def church_03(model, fr, look):
    """The dark church: a hall towards the left with two gabled porches
    on its right side, the tower behind it."""
    wall, roof = (98, 80, 62), look.roof((104, 92, 90))
    path = (122, 62, 54)
    paved(model, fr, look, (92, 112, 56), zones=[
        (0.47, 0.58, -PLOT, PLOT, path), (0.3, 0.47, -PLOT, -0.52, path)])
    stone = {"coat": masonry(fr, wall)}
    gabled(model, fr, -0.24, 0.2, -0.5, 0.5, 0.45, 0.82, wall, roof,
           ridge_on="p", **stone)
    gabled(model, fr, 0.0, 0.4, -0.28, 0.02, 0.36, 0.62, wall, roof, **stone)
    gabled(model, fr, 0.0, 0.4, 0.16, 0.46, 0.36, 0.62, wall, roof, **stone)
    add_block(model, fr, 0.2, 0.32, -0.3, 0.46, 0.0, 0.3, wall,
              side_shader=masonry(fr, wall))
    arches(model, fr, "p", -0.5, (-0.02,), 0.12, 0.36, (190, 170, 60), STONE)
    arches(model, fr, "s", 0.4, (-0.13, 0.31), 0.08, 0.32, (70, 72, 92),
           shade(wall, 1.2))
    on_wall(model, fr, "p", -0.28, (0.3,), 0.05, 0.12, 0.3, GLASS)
    w, s, p = 0.105, -0.26, 0.37
    add_block(model, fr, s - w, s + w, p - w, p + w, 0.0, 0.98, wall,
              side_shader=masonry(fr, wall))
    for side, at, c in (("s", p, s + w), ("p", s, p - w)):
        on_wall(model, fr, side, c, (at - 0.04, at + 0.04), 0.035, 0.68, 0.9,
                (44, 36, 30))
    crenels(model, fr, s - w, s + w, p - w, p + w, 0.98, wall, h=0.04)
    cross(model, fr, s, p, 0.98, 0.16, SLATE, w=0.018)
    broadleaf(model, fr, -0.48, -0.42, 0.48, 0.17, look, (70, 126, 44))
    broadleaf(model, fr, 0.45, -0.45, 0.32, 0.12, look, (60, 116, 40))
    hedge(model, fr, 0.41, 0.46, 0.0, 0.42, 0.11, look.lawn((88, 128, 44)))
    lantern(model, fr, 0.5, 0.52, 0.26)
    add_block(model, fr, -0.45, -0.24, -0.61, -0.57, 0.0, 0.13, wall)


def church_04(model, fr, look):
    """A mosque: a stone cube under a wide dome, two gates in its left
    wall, a round minaret behind it and a garden along the right one."""
    wall, leaf = (156, 134, 115), look.lawn((84, 146, 52))
    stone, copper = look.roof((153, 139, 122)), look.roof((119, 150, 140))
    paved(model, fr, look, (147, 135, 117))

    s0, s1, p0, p1, h = -0.59, 0.31, -0.52, 0.31, 0.84
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, stone,
              side_shader=render_coat(fr, wall))
    s, p = (s0 + s1) / 2, (p0 + p1) / 2
    add_frustum(model, fr, s, p, 0.41, 0.41, h, h + 0.02, stone, n=24)
    dome(model, fr, s, p, h + 0.02, 0.39, copper, n=24)
    for gate, post in ((s0 + 0.23, s0 + 0.03), (s1 - 0.23, s1 - 0.03)):
        arch_door(model, fr, (gate - 0.13, p0), (gate + 0.13, p0), (0, 1),
                  0.55, (186, 130, 58), (62, 46, 36))
        lantern(model, fr, post, p0 - 0.06, 0.24)

    s, p = 0.3, 0.44
    for r, z0, z1 in ((0.145, 0.0, 0.95), (0.175, 0.95, 1.07),
                      (0.11, 1.07, 1.24)):
        add_frustum(model, fr, s, p, r, r, z0, z1, stone, n=16,
                    side_shader=render_coat(fr, wall))
    dome(model, fr, s, p, 1.24, 0.1, copper)

    for edge in ((0.39, 0.61, -0.5, -0.47), (0.58, 0.61, -0.5, 0.6),
                 (0.39, 0.61, 0.57, 0.6)):
        add_block(model, fr, *edge, 0.0, 0.05, (57, 58, 30))
    for p in np.linspace(-0.4, 0.45, 5):
        shrub(model, fr, 0.5, p, 0.085, colour=leaf)
        palm(model, fr, 0.44, p + 0.06, 0.34, lean=(0.02, 0.0), frond=leaf)


def church_06(model, fr, look):
    """A white church under dark roofs, its tower before the gable on the
    left; a tree at the corner, a churchyard fence along the right."""
    white, dark = (236, 230, 222), look.roof((58, 48, 40))
    paved(model, fr, look, (150, 146, 134))
    f = along(fr, -0.11, 0.0, -90)      # `s` towards the tower
    coat = render_coat(f, white)
    pitched(model, f, -0.49, 0.3, -0.48, 0.48, 0.53, 0.84, coat, dark,
            wall_colour=white)
    for s in (-0.36, -0.12, 0.12):
        arch_door(model, f, (s - 0.05, 0.48), (s + 0.05, 0.48), (0, -1), 0.42,
                  GLASS, STONE)
    for p in (-0.33, 0.33):
        arch_door(model, f, (0.3, p - 0.06), (0.3, p + 0.06), (-1, 0), 0.3,
                  (92, 62, 48), STONE)

    s = 0.36
    for w, z0, z1, lights in ((0.145, 0.0, 1.29, (0.57, 0.99)),
                              (0.12, 1.29, 1.68, (1.38,))):
        add_block(model, f, s - w, s + w, -w, w, z0, z1, white,
                  side_shader=coat)
        spire(model, f, s, 0.0, z1, w + 0.03, 0.12, dark)
        for z in lights:
            for d in (-0.05, 0.05):
                wall_quad(model, f, (s + w, d - 0.025), (s + w, d + 0.025), z,
                          z + 0.2, 0.008, GLASS, (-1, 0))
                wall_quad(model, f, (s + d - 0.025, w), (s + d + 0.025, w), z,
                          z + 0.2, 0.008, GLASS, (0, -1))
    arch_door(model, f, (s + 0.145, -0.06), (s + 0.145, 0.06), (-1, 0), 0.3,
              (92, 62, 48), STONE)
    lathe(model, f, s, 0.0, [(1.72, 0.1, white), (1.88, 0.1, dark),
                             (1.88, 0.13, dark), (2.5, 0.0, dark)], n=8)

    broadleaf(model, fr, 0.55, -0.42, 0.5, 0.17, look, (104, 134, 58))
    for p in np.linspace(-0.1, 0.5, 4):
        shrub(model, fr, 0.5, p, 0.07, colour=LEAF, snow=look.snow)
    fence(model, [(fr.world(0.6, -0.2, 0)[:2], fr.world(0.6, 0.58, 0)[:2])],
          DARK_STONE, h=0.14, post_every=0.1)


def st_peter(model, fr, look):
    """A white basilica, its ribs and arches picked out in brown: a nave
    between aisles, a transept across the back under an octagonal
    lantern with a tall spire, a small one over the front."""
    white, brown = (250, 248, 244), (156, 92, 56)
    slate, dark = look.roof((56, 86, 108)), (44, 34, 30)
    paved(model, fr, look, COBBLE, setts=0.045)

    def coat(z, h=0.6):
        return windows(fr, white, dark, brown, t=0.14, z=z, w=0.34, h=h)
    add_block(model, fr, -0.5, 0.56, -0.56, 0.56, 0.0, 0.31, white,
              side_shader=coat(0.31, 0.4))
    for side in (-1, 1):
        add_roof(model, fr, -0.5, 0.59, side * 0.59, side * 0.24, 0.3, 0.5,
                 0.02, slate)
        add_face(model, [fr.world(0.56, side * p, z) for p, z in
                         ((0.56, 0.31), (0.25, 0.31), (0.25, 0.49))], white,
                 outward=fr.world(0, 0, 0.3))
    gabled(model, fr, -0.4, 0.56, -0.25, 0.25, 0.64, 0.78, white, slate)
    gabled(model, fr, -0.57, -0.2, -0.57, 0.57, 0.62, 0.79, white, slate,
           ridge_on="p", coat=coat(0.22))
    arches(model, fr, "p", -0.25, (-0.05, 0.14, 0.33), 0.1, 0.62, dark, brown)
    on_wall(model, fr, "p", -0.25, (-0.05, 0.14, 0.33), 0.14, 0.49, 0.5, brown)
    arches(model, fr, "s", 0.56, (0.0,), 0.13, 0.28, (110, 62, 42), brown)
    for q in (-0.12, 0.0, 0.12):
        on_wall(model, fr, "s", 0.56, (q,), 0.075, 0.42, 0.6, brown)
        on_wall(model, fr, "s", 0.56, (q,), 0.055, 0.43, 0.59, dark, 0.012)
    for s, p, z in ((0.56, -0.56, 0.31), (0.56, 0.56, 0.31),
                    (0.56, -0.25, 0.64),
                    (0.56, 0.25, 0.64), (-0.2, -0.57, 0.63),
                    (-0.57, -0.57, 0.63)):
        add_block(model, fr, s - 0.012, s + 0.012, p - 0.012, p + 0.012, 0.0,
                  z, brown)
    for z, p in ((0.3, 0.56), (0.64, 0.25)):
        add_block(model, fr, 0.0, 0.572, -p - 0.012, p + 0.012, z - 0.02, z,
                  brown)

    s, r = -0.4, 0.205
    add_frustum(model, fr, s, 0.0, r, r, 0.7, 1.05, white, n=8)
    for k in range(8):
        f = along(fr, s, 0.0, 22.5 + 45 * k)
        c = r * math.cos(math.pi / 8)
        on_wall(model, f, "s", c, (0.0,), 0.1, 0.8, 1.03, brown)
        on_wall(model, f, "s", c, (0.0,), 0.07, 0.83, 1.0, dark, 0.012)
        add_face(model, [f.world(c + 0.01, -0.08, 1.03),
                         f.world(c + 0.01, 0.08, 1.03),
                         f.world(c - 0.03, 0.0, 1.13)], white,
                 outward=f.world(0, 0, 1))
    add_frustum(model, fr, s, 0.0, r + 0.02, 0.0, 1.05, 1.78, slate, n=8)
    cross(model, fr, s, 0.0, 1.76, 0.18, SLATE, w=0.018)
    add_block(model, fr, 0.38, 0.46, -0.04, 0.04, 0.7, 0.92, SLATE)
    spire(model, fr, 0.42, 0.0, 0.92, 0.05, 0.22, slate)


def st_benedict(model, fr, look):
    """Sandstone under green copper: a cross of gabled halls, its front
    between two slim towers, and over the crossing a great drum and dome
    with an angel on top."""
    wall, green = (204, 162, 98), look.roof((44, 98, 70))
    pale, glass = (226, 196, 140), (126, 122, 160)
    paved(model, fr, look, COBBLE, setts=0.045)
    fill = windows(fr, wall, glass, pale, t=0.13, z=0.36, w=0.4, h=0.66)
    gabled(model, fr, -0.42, 0.08, -0.58, 0.5, 0.82, 1.08, wall, green,
           ridge_on="p", coat=fill)
    gabled(model, fr, -0.5, 0.52, -0.24, 0.32, 0.78, 1.06, wall, green,
           coat=fill)
    add_block(model, fr, 0.0, 0.46, -0.46, 0.0, 0.0, 0.6, wall,
              side_shader=fill)
    add_roof(model, fr, 0.0, 0.49, -0.49, -0.2, 0.6, 0.86, 0.02, green)
    for side, c, at in (("p", -0.58, -0.17), ("s", 0.52, 0.04)):
        f = Frame(fr.v if side == "s" else fr.u, origin=fr.world(
            *((c + 0.012, at) if side == "s" else (at, c - 0.012)), 0)[:2])
        for r, colour, d in ((0.1, pale, 0.0), (0.08, glass, 0.004)):
            n = -d if side == "p" else d
            pts = [f.world(q, -n if side == "s" else n, 0.72 + z)
                   for q, z in ngon(0, 0, r, 12)]
            for i in range(1, 11, 2):
                add_face(model, [pts[0], pts[i], pts[i + 1],
                                 pts[min(i + 2, 11)]], colour,
                         outward=fr.world(0, 0, 0.6))
    arches(model, fr, "s", 0.52, (-0.12, 0.04, 0.2), 0.1, 0.36, (166, 24, 26),
           pale)
    for p, h in ((-0.32, 1.2), (0.4, 1.32)):
        add_block(model, fr, 0.4, 0.56, p - 0.08, p + 0.08, 0.0, 0.86, wall,
                  side_shader=fill)
        lathe(model, fr, 0.48, p, [
            (0.86, 0.1, pale), (0.9, 0.065, wall), (h, 0.065, pale),
            (h, 0.09, pale), (h + 0.04, 0.09, pale)], n=8)
        for k in range(8):
            a = math.pi * k / 4
            limb(model, fr,
                 [(0.48 + 0.07 * math.cos(a), p + 0.07 * math.sin(a), z)
                             for z in (0.9, h)], 0.022, pale)
        onion(model, fr, 0.48, p, h + 0.04, 0.09, green, rise=1.3)
        cross(model, fr, 0.48, p, h + 0.22, 0.2, pale, w=0.018)
    s, p = -0.13, -0.04
    lathe(model, fr, s, p, [
        (0.8, 0.235, pale), (1.0, 0.235, pale), (1.02, 0.21, (150, 112, 62)),
        (1.3, 0.21, pale), (1.3, 0.245, pale), (1.38, 0.245, pale)], n=20)
    for k in range(16):
        a = math.pi * k / 8
        limb(model, fr, [(s + 0.215 * math.cos(a), p + 0.215 * math.sin(a), z)
                         for z in (1.02, 1.3)], 0.034, pale)
    dome(model, fr, s, p, 1.38, 0.25, green, n=20)
    lathe(model, fr, s, p, [(1.6, 0.05, pale), (1.7, 0.05, green),
                            (1.7, 0.06, green), (1.76, 0.0, green)], n=8)
    f, stone = viewer(fr, s, p), (150, 170, 196)
    loft(model, f, [(1.72, 0, 0, 0.04, 0.045), (1.85, 0, 0, 0.03, 0.035),
                    (1.95, 0, 0, 0.03, 0.045), (1.98, 0, 0, 0.01,
                                                0.01)], stone)
    add_spheroid(model, f, 0, 0, 2.0, 0.028, stone, rings=4, n=6)
    for side in (-1, 1):
        limb(model, f, [(0, side * 0.03, 1.93), (-0.02, side * 0.08, 2.08)],
             0.035, stone)
    for s, p, z in ((-0.42, -0.58, 0.82), (0.08, -0.58, 0.82)):
        lathe(model, fr, s, p, [(0.0, 0.035, pale), (z + 0.08, 0.035, green),
                                (z + 0.14, 0.0, green)], n=6)
    cross(model, fr, -0.17, -0.59, 1.06, 0.14, pale, w=0.018)
    cross(model, fr, 0.53, 0.04, 1.04, 0.14, pale, w=0.018)
    for s, p in ((-0.25, -0.58), (0.53, -0.52)):
        cypress(model, fr, s, p, 0.05, 0.26, look, (46, 96, 74))


def mosque(model, fr, look):
    """Golden domes over pale walls under battlements, two minarets
    behind them."""
    wall, pale, gold = (206, 172, 130), (224, 196,
                                         152), look.roof((222, 188, 44))
    paved(model, fr, look, COBBLE, setts=0.045, zones=[
        (0.32, PLOT, -PLOT, -0.24, (96, 110, 48))])
    coat = render_coat(fr, wall)
    for s0, s1, p0, p1 in ((-0.34, 0.28, -0.53, -0.2),
                           (-0.34, 0.5, -0.24, 0.54)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, 0.72, wall, side_shader=coat)
        add_block(model, fr, s0 - 0.02, s1 + 0.02, p0 - 0.02, p1 + 0.02, 0.68,
                  0.8, pale, top_shader=speckle_shader(wall),
                  side_shader=windows(fr, pale, (150, 116, 80), pale, t=0.05,
                                      z=0.12, z0=0.68, w=0.4, h=0.6))
    rose = (168, 92, 66)
    for side, c, at in (("p", -0.53, (-0.27, 0.2)), ("s", 0.28, (-0.38,)),
                        ("s", 0.5, (-0.1, 0.36))):
        for z in (0.12, 0.32, 0.5):
            on_wall(model, fr, side, c, at, 0.06, z, z + 0.12, rose)
            on_wall(model, fr, side, c, at, 0.036, z + 0.02, z + 0.1,
                    (232, 212, 178), 0.012)
    arches(model, fr, "p", -0.53, (-0.03,), 0.17, 0.5, (150, 98, 58), pale)
    arches(model, fr, "s", 0.5, (0.13,), 0.17, 0.5, (124, 82, 58), pale)
    for f in (along(fr, -0.03, -0.58, -90), along(fr, 0.55, 0.13)):
        add_block(model, f, -0.04, 0.04, -0.07, 0.07, 0.0, 0.012,
                  (160, 30, 30))

    def domed(s, p, r, z0, z1):
        lathe(model, fr, s, p, [
            (z0, r, wall), (z1 - 0.06, r, pale), (z1 - 0.06, r * 1.08, pale),
            (z1, r * 1.08, pale)], n=16)
        lathe(model, fr, s, p, [
            (z1 + r * q, r * k, gold) for q, k in
            ((0.0, 0.98), (0.4, 1.12), (0.8, 1.08),
             (1.2, 0.78), (1.45, 0.3), (1.6, 0.0))], n=16)
        limb(model, fr, [(s, p, z1 + 1.54 * r), (s, p, z1 + 1.54 * r + 0.14)],
             0.02, (96, 58, 40))
    domed(0.04, -0.03, 0.2, 0.8, 1.18)
    for s, p in ((-0.18, -0.38), (0.15, -0.36), (0.36, 0.06), (-0.14, 0.32)):
        domed(s, p, 0.125, 0.8, 0.88)
    for s, p, top in ((-0.32, 0.17, 1.76), (0.46, 0.5, 1.62)):
        add_block(model, fr, s - 0.075, s + 0.075, p - 0.075, p + 0.075, 0.0,
                  0.92, wall, side_shader=coat)
        lathe(model, fr, s, p, [
            (0.92, 0.07, wall), (1.12, 0.07, pale), (1.12, 0.1, pale),
            (1.17, 0.1, wall), (1.17, 0.065, wall), (top - 0.24, 0.065, pale),
            (top - 0.24, 0.1, pale), (top - 0.17, 0.1, pale),
            (top - 0.17, 0.05, wall), (top - 0.09, 0.055, pale),
            (top - 0.05, 0.05, pale), (top, 0.0, pale)], n=12)
        limb(model, fr, [(s, p, top - 0.02), (s, p, top + 0.14)], 0.02,
             (96, 58, 40))
    limb(model, fr, [(0.5, -0.5, 0.0), (0.5, -0.5, 0.2)], 0.016, TRUNK)
    for z, r in ((0.13, 0.06), (0.24, 0.045)):
        add_spheroid(model, fr, 0.5, -0.5, z, r, LEAF, rings=5, n=8,
                     shader=foliage(look.lawn((40, 120, 36))))


def russian_cathedral(model, fr, look):
    """St Basil's: a tent tower among eight domes, the larger four on the
    corners and the smaller on the sides."""
    brick, green = (190, 98, 66), look.roof((26, 104, 36))
    red, blue = (190, 60, 66), (62, 84, 190)
    cream, bottle = (232, 224, 200), (96, 124, 92)
    paved(model, fr, look, COBBLE, setts=0.045, grain=0.3)
    teal = look.lawn((92, 132, 132))
    add_frustum(model, fr, 0.0, 0.0, 0.6, 0.6, 0.0, 0.012, teal, n=24,
                top_shader=yard(fr, teal, setts=0.045, grain=0.3))
    add_block(model, fr, -0.33, 0.33, -0.33, 0.33, 0.0, 0.4, brick,
              side_shader=windows(fr, brick, GLASS, WHITE, t=0.165, z=0.2,
                                  w=0.6, h=0.7))
    add_block(model, fr, -0.36, 0.36, -0.36, 0.36, 0.4, 0.45, green)

    def domed(s, p, r, foot, h, c0, c1):
        """A round tower `r` across the middle, up to `h`, on `foot`."""
        lathe(model, fr, s, p, [
            *foot, (h * 0.75, r, WHITE), (h * 0.79, r, brick),
            (h - 0.06, r * 1.1, GOLD), (h + 0.01, r * 1.1, GOLD)], n=14)
        onion(model, fr, s, p, h, r * 1.1, c0, rise=1.7,
              side_shader=swirl(fr, s, p, c0, c1))
        cross(model, fr, s, p, h + r * 2.8, 0.22, WHITE, w=0.024)

    corner = [(0.0, 0.2, (122, 122, 124)), (0.03, 0.18, (122, 122, 124)),
              (0.05, 0.165, brick), (0.3, 0.155, WHITE), (0.33, 0.125, brick)]
    for s, p, c0, c1 in ((0.32, -0.32, blue, cream),
                         (-0.32, -0.32, cream, bottle),
                         (0.32, 0.32, red, bottle),
                         (-0.32, 0.32, GOLD, bottle)):
        domed(s, p, 0.125, corner, 0.86, c0, c1)
    for s, p, c0, c1 in ((0.0, -0.27, blue, red), (0.27, 0.0, red, cream),
                         (-0.27, 0.0, red, cream), (0.0, 0.27, blue, cream)):
        domed(s, p, 0.09, [(0.45, 0.09, brick)], 0.76, c0, c1)
    lathe(model, fr, 0.0, 0.0, [
        (0.45, 0.19, brick), (0.9, 0.19, WHITE), (0.94, 0.17, brick),
        (1.08, 0.17, WHITE), (1.12, 0.16, brick), (1.2, 0.16, green),
        (1.24, 0.15, brick), (1.44, 0.095, WHITE), (1.47, 0.09, brick),
        (1.7, 0.04, WHITE), (1.74, 0.055, brick), (1.8, 0.07, GOLD),
        (1.82, 0.07, GOLD)], n=8)
    onion(model, fr, 0.0, 0.0, 1.82, 0.075, GOLD, rise=1.6)
    cross(model, fr, 0.0, 0.0, 2.0, 0.3, WHITE, w=0.024)


def justice(model, fr, look):
    """Two storeys of pilasters under a flat blue roof, and on it a belfry
    with a lantern and a spire."""
    cream, cornice = (206, 180, 134), (84, 48, 34)
    blue, navy = look.roof((72, 118, 146)), (36, 62, 92)
    paved(model, fr, look, (156, 160, 156), setts=0.09)
    w = 0.52
    add_block(model, fr, -w, w, -w, w, 0.0, 0.47, cream,
              side_shader=windows(fr, cream, (50, 46, 46), cream, t=0.08,
                                  z=0.235, w=0.55, h=0.76, sill=0.08))
    for z, c in ((0.225, cream), (0.45, cream), (0.485, cornice)):
        add_block(model, fr, -w - 0.03, w + 0.03, -w - 0.03, w + 0.03, z,
                  z + 0.035, c)
    add_block(model, fr, -w, w, -w, w, 0.5, 0.53, blue,
              top_shader=speckle_shader(blue))

    w = 0.215
    add_block(model, fr, -w, w, -w, w, 0.5, 1.16, cream,
              side_shader=render_coat(fr, cream))
    for s, p in ((w, -w), (-w, -w), (w, w)):
        add_block(model, fr, s - 0.03, s + 0.03, p - 0.03, p + 0.03, 0.72,
                  1.16, navy)
    arch_door(model, fr, (w, -0.09), (w, 0.09), (-1, 0), 1.05, GLASS, STONE)
    arch_door(model, fr, (-0.09, -w), (0.09, -w), (0, 1), 1.05, GLASS, STONE)
    add_block(model, fr, -w - 0.06, w + 0.06, -w - 0.06, w + 0.06, 1.16, 1.24,
              cream)
    spire(model, fr, 0.0, 0.0, 1.24, w, 0.2, blue)
    copper = (188, 118, 98)
    lathe(model, fr, 0.0, 0.0, [
        (1.28, 0.18, (74, 44, 46)), (1.5, 0.18, copper), (1.52, 0.2, copper),
        (2.0, 0.0, copper)], n=8)
    cross(model, fr, 0.0, 0.0, 1.95, 0.38, cornice, w=0.024)


def observatory(model, fr, look):
    """A white dome with its slit open on a round drum, in a garden."""
    wall, white = (132, 114, 84), look.roof((222, 222, 230))
    paved(model, fr, look, COBBLE, zones=[
        (-0.58, 0.58, -0.58, 0.58, (92, 112, 46)),
        (0.0, PLOT, 0.44, 0.56, (128, 62, 52))])
    r, z, c = 0.4, 0.4, -0.07
    add_frustum(model, fr, c, 0.0, r, r, 0.0, z - 0.03, wall, n=28,
                side_shader=render_coat(fr, wall))
    add_frustum(model, fr, c, 0.0, r + 0.02, r + 0.02, z - 0.03, z + 0.02,
                (196, 196, 206), n=28)
    dome(model, fr, c, 0.0, z + 0.02, r, white, n=28)
    f = along(fr, c, 0.0, 12)
    arc = [(math.cos(a), math.sin(a)) for a in
           (math.radians(5 + 10.5 * k) for k in range(10))]
    for (e0, z0), (e1, z1) in zip(arc, arc[1:]):    # the slit and its rims
        for d, w, up, colour in ((0.0, 0.05, 0.006, (92, 88, 92)),
                                 (0.06, 0.012, 0.02, (186, 96, 92)),
                                 (-0.06, 0.012, 0.02, (186, 96, 92)),
                                 (-0.12, 0.008, 0.01, (120, 120, 134))):
            k = math.sqrt(max(r * r - d * d, 0.0)) + up
            add_face(model, [f.world(k * e, d + q, z + 0.02 + k * h)
                             for e, h, q in ((e0, z0, -w), (e0, z0, w),
                                             (e1, z1, w), (e1, z1, -w))],
                     colour, outward=fr.world(c, 0, z))
    f = along(fr, c, 0.0, 78)
    add_block(model, f, 0.36, 0.44, -0.06, 0.06, 0.0, 0.24, (170, 140, 100))
    on_wall(model, f, "s", 0.44, (0.0,), 0.08, 0.0, 0.2, (104, 44, 30))
    for s, p, h, q in ((0.44, -0.42, 0.36, 0.15), (-0.32, -0.5, 0.42, 0.17),
                       (-0.5, -0.36, 0.42, 0.15)):
        broadleaf(model, fr, s, p, h, q, look, (88, 124, 48))
    green = look.lawn((78, 96, 44))
    hedge(model, fr, 0.5, 0.56, -0.3, 0.3, 0.07, green)
    hedge(model, fr, -0.2, 0.36, -0.56, -0.5, 0.07, green)
    shrub(model, fr, 0.42, 0.36, 0.09, colour=(104, 32, 100), snow=look.snow)
    for s, p in ((0.58, -0.54), (0.58, -0.05), (0.58, 0.34), (0.1, 0.6)):
        limb(model, fr, [(s, p, 0.0), (s, p, 0.15)], 0.014, (90, 90, 96))
        add_spheroid(model, fr, s, p, 0.17, 0.024, WHITE, rings=4, n=6)


def old_gate(model, fr, look):
    """A gate tower under a steep slate roof between corner turrets, a
    timber storey below it; a stub of town wall with a stair."""
    fr = along(fr, -0.03, -0.03)
    stone, wood = (218, 204, 182), (92, 66, 58)
    slate = look.roof((88, 112, 116))
    s0, s1, p0, p1 = -0.08, 0.36, 0.0, 0.52
    coat = render_coat(fr, stone)
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.72, stone, side_shader=coat)
    arches(model, fr, "s", s1, (0.27,), 0.27, 0.46, (92, 94, 98), STONE)
    arches(model, fr, "s", s1, (0.08, 0.19, 0.3, 0.41), 0.06, 0.72,
           (110, 92, 76), STONE)
    on_wall(model, fr, "s", s1, (0.08, 0.19, 0.3, 0.41), 0.09, 0.44, 0.56,
            stone, 0.014)
    arches(model, fr, "p", p0, (-0.02,), 0.07, 0.5, (90, 62, 50), STONE)
    on_wall(model, fr, "p", p0, (-0.02,), 0.1, 0.0, 0.32, stone, 0.014)
    add_block(model, fr, s0 - 0.03, s1 + 0.03, p0 - 0.03, p1 + 0.03, 0.72,
              0.86,
              wood, side_shader=sheeting(fr, wood, pitch=0.05, depth=0.5))
    corners = [(s0, p0), (s1, p0), (s1, p1), (s0, p1)]
    low = [(s0 - 0.05, p0 - 0.05), (s1 + 0.05, p0 - 0.05),
           (s1 + 0.05, p1 + 0.05), (s0 - 0.05, p1 + 0.05)]
    m = (s0 + s1) / 2
    for (ring, z), (top, z1) in (
            ((low, 0.86), ([(s0 + 0.03, p0 + 0.03), (s1 - 0.03, p0 + 0.03),
                            (s1 - 0.03, p1 - 0.03), (s0 + 0.03, p1 - 0.03)],
                           0.98)),
            (([(s0 + 0.03, p0 + 0.03), (s1 - 0.03, p0 + 0.03),
               (s1 - 0.03, p1 - 0.03), (s0 + 0.03, p1 - 0.03)], 0.98),
             ([(m - 0.02, 0.18), (m + 0.02, 0.18), (m + 0.02, 0.34),
               (m - 0.02, 0.34)], 1.34))):
        add_solid(model, [fr.world(s, p, z) for s, p in ring],
                  [fr.world(s, p, z1) for s, p in top], slate,
                  side_shader=speckle_shader(slate))
    for s, p in corners[:3]:
        lathe(model, fr, s, p, [
            (0.62, 0.03, stone), (0.72, 0.075, stone), (0.98, 0.075, slate),
            (0.98, 0.095, slate), (1.26, 0.0, slate)], n=8)
        limb(model, fr, [(s, p, 1.22), (s, p, 1.34)], 0.014, (222, 208, 170))
        on_wall(model, viewer(fr, s, p), "s", 0.075, (0.0,), 0.03, 0.8, 0.92,
                (60, 50, 48))
    for p in (0.18, 0.34):
        limb(model, fr, [(m, p, 1.32), (m, p, 1.42)], 0.014, (222, 208, 170))
    for k in range(7):          # the stair up the end of the town wall
        add_block(model, fr, -0.14, 0.06, -0.62 + 0.09 * k, -0.53 + 0.09 * k,
                  0.0, 0.06 + 0.06 * k, stone, side_shader=coat)
    add_block(model, fr, -0.16, -0.12, -0.3, 0.0, 0.3, 0.54, (150, 84, 68))
    broadleaf(model, fr, -0.42, -0.02, 0.74, 0.22, look, (30, 84, 34))
    slab(model, fr, look, (s1, 0.6, 0.1, 0.46), (118, 126, 138))
    for s in (0.14, 0.3):       # scaffolding
        limb(model, fr, [(s, -0.08, 0.0), (s, -0.08, 0.42)], 0.014, SLATE)
    limb(model, fr, [(0.06, -0.08, 0.3), (0.34, -0.08, 0.3)], 0.03,
         (130, 118, 100))


def old_house(model, fr, look):
    """Yellow town houses on an arcade, battlements round two steep red
    roofs, an oriel on the corner; a grey house joins the right."""
    yellow, orange = (246, 222, 84), (214, 158, 70)
    red, rose = look.roof((136, 56, 54)), (196, 84, 88)
    grey = (124, 116, 116)
    paved(model, fr, look, COBBLE, setts=0.045, grain=0.4)
    s0, s1, p0, p1, h = -0.36, 0.48, -0.47, 0.08, 0.92

    def rows(c, z0):
        return windows(fr, c, (110, 78, 60), (180, 120, 66), t=0.15, z=0.24,
                       z0=z0, w=0.5, h=0.56)
    add_block(model, fr, s0, s1, p1, 0.4, 0.0, h - 0.06, grey,
              side_shader=rows(grey, 0.26))
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, yellow,
              side_shader=rows(yellow, 0.26))
    for z in (0.26, 0.5, 0.74):
        add_block(model, fr, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1, z - 0.012, z,
                  (120, 88, 60))
    add_block(model, fr, s0 - 0.012, s1 + 0.012, p0 - 0.012, p1, 0.0, 0.22,
              orange, side_shader=masonry(fr, orange))
    arches(model, fr, "p", p0 - 0.012, (-0.24, -0.07, 0.1, 0.27), 0.12, 0.2,
           (72, 60, 56), yellow)
    arches(model, fr, "s", s1 + 0.012, (-0.24, -0.03), 0.16, 0.21,
           (60, 52, 50), yellow)
    arches(model, fr, "s", s1, (0.24,), 0.18, 0.24, (56, 50, 50), STONE)
    for q0, q1, z, c in ((p0, p1, h, yellow), (p1, 0.4, h - 0.06, grey)):
        crenels(model, fr, s0, s1, q0, q1, z, c, h=0.06, t=0.03, pitch=0.12)
    for a, b, ridge in ((s0 + 0.04, 0.04, 1.24), (0.08, s1 - 0.05, 1.24)):
        c = (a + b) / 2
        add_solid(model, [fr.world(s, p, h) for s, p in
                          ((a, p0 + 0.05), (b, p0 + 0.05), (b, p1 - 0.02),
                           (a, p1 - 0.02))],
                  [fr.world(s, p, ridge) for s, p in
                   ((c - 0.07, -0.2), (c + 0.07, -0.2), (c + 0.07, -0.19),
                    (c - 0.07, -0.19))], red, side_shader=speckle_shader(red))
    gabled(model, fr, s0 + 0.05, s1 - 0.05, p1 + 0.03, 0.36, h - 0.06, 0.98,
           grey, look.roof((170, 130, 96)), z0=0.8)
    for s, p, c in ((-0.26, -0.05, yellow), (-0.12, 0.06, yellow),
                    (0.06, -0.14, yellow), (0.2, 0.08, grey)):
        add_block(model, fr, s - 0.035, s + 0.035, p - 0.035, p + 0.035, 0.86,
                  1.18, c)
        add_block(model, fr, s - 0.045, s + 0.045, p - 0.045, p + 0.045, 1.18,
                  1.24, (150, 144, 138))
    lathe(model, fr, s1, p0, [
        (0.12, 0.02, orange), (0.22, 0.08, yellow), (0.54, 0.08, rose),
        (0.54, 0.1, rose), (0.7, 0.0, rose)], n=8)
    f = viewer(fr, s1, p0)
    for z in (0.28, 0.42):
        on_wall(model, f, "s", 0.075, (-0.03, 0.03), 0.035, z, z + 0.09,
                (110, 78, 60), 0.01)


def clock_tower(model, fr, look):
    """A white tower in three tiers with red railings, a golden clock
    storey and a red pointed roof."""
    white, red = (224, 222, 208), (150, 30, 50)
    paved(model, fr, look, (112, 130, 58), lines=[
        (0.0, 0.0, 0.6 * a, 0.6 * b, 0.1, look.lawn(COBBLE))
        for a, b in CORNERS], discs=[(0.0, 0.0, 0.44, COBBLE)])
    for r0, r1, z0, z1 in ((0.34, 0.3, 0.0, 0.21), (0.255, 0.24, 0.21, 0.56),
                           (0.24, 0.235, 0.56, 0.93)):
        add_frustum(model, fr, 0, 0, r0, r1, z0, z1, white, n=20)
        add_frustum(model, fr, 0, 0, r1 + 0.02, r1 + 0.02, z1 - 0.02, z1, red,
                    n=20)
        railing(model, fr, 0, 0, r1 + 0.015, z1, 0.045, red, n=20)
    f = viewer(fr)
    for r, zs, w, h in ((0.33, (0.05,), 0.075, 0.11),
                        (0.25, (0.27, 0.41), 0.045,
                                                      0.1),
                        (0.238, (0.62, 0.77), 0.045, 0.1)):
        for a in (-68, -36, -12, 12, 36, 68):
            for z in zs:
                on_wall(model, along(f, 0, 0, a), "s", r, (0.0,), w, z, z + h,
                        (74, 88, 108), 0.006)
    on_wall(model, f, "s", 0.34, (0.0,), 0.13, 0.0, 0.17, white, 0.012)
    on_wall(model, f, "s", 0.34, (0.0,), 0.08, 0.0, 0.14, (124, 36, 32), 0.02)
    for a in (-32, 32):
        add_spheroid(model, along(f, 0, 0, a), 0.27, 0.0, 0.3, 0.04, RED,
                     rings=4, n=8)
    add_frustum(model, fr, 0, 0, 0.215, 0.225, 0.93, 1.1, white, n=20)
    for k in range(20):
        a = math.tau * k / 20
        limb(model, fr, [(0.225 * math.cos(a), 0.225 * math.sin(a), z)
                         for z in (0.97, 1.09)], 0.02, shade(white, 0.8))
    clock, gold = (224, 186, 62), (206, 160, 40)
    add_block(model, fr, -0.14, 0.14, -0.14, 0.14, 1.08, 1.34, clock)
    add_block(model, fr, -0.155, 0.155, -0.155, 0.155, 1.08, 1.12, gold)
    add_block(model, fr, -0.155, 0.155, -0.155, 0.155, 1.31, 1.34, gold)
    for side in ("s", "p"):
        c = 0.14 if side == "s" else -0.14
        on_wall(model, fr, side, c, (0.0,), 0.12, 1.16, 1.28, WHITE)
        on_wall(model, fr, side, c, (0.0,), 0.085, 1.175, 1.265,
                (110, 140, 220), 0.012)
        on_wall(model, fr, side, c, (0.0,), 0.016, 1.21, 1.26, DARK_STONE,
                0.018)
    spire(model, fr, 0, 0, 1.34, 0.13, 0.4, look.roof((186, 22, 22)))
    add_spheroid(model, fr, 0, 0, 1.75, 0.03, GOLD, rings=4, n=8)
    for s, p in ((-0.5, -0.05), (0.05, 0.5), (-0.1, -0.56), (0.56, 0.1)):
        cypress(model, fr, s, p, 0.075, 0.38, look, (32, 104, 48))


def triumph(model, fr, look):
    """The triumphal arch: a wide passage through its long sides, narrow
    ones through its ends, an attic on a deep cornice."""
    stone, dark = (190, 158, 108), (112, 90, 58)
    bed_square(model, fr, look, (96, 128, 60))
    s, p = 0.28, 0.53
    add_block(model, fr, -s, s, -p, p, 0.0, 0.9, stone,
              side_shader=masonry(fr, stone, h=0.07, w=0.14, vary=0.12))
    for z, d, h in ((0.5, 0.02, 0.03), (0.86, 0.03, 0.03), (0.9, 0.07, 0.05),
                    (1.1, 0.02, 0.05)):
        add_block(model, fr, -s - d, s + d, -p - d, p + d, z, z + h,
                  shade(stone, 1.08), top_shader=speckle_shader(stone))
    add_block(model, fr, -s, s, -p, p, 0.95, 1.1, stone,
              side_shader=speckle_shader(stone))
    add_block(model, fr, -0.17, 0.17, -0.3, 0.3, 1.15, 1.18,
              shade(stone, 1.15))
    arches(model, fr, "s", s + 0.02, (0.0,), 0.4, 0.74, dark,
           shade(stone, 1.1))
    arches(model, fr, "p", -p - 0.02, (0.0,), 0.22, 0.42, dark,
           shade(stone, 1.1))
    for q in (-0.36, 0.36):
        on_wall(model, fr, "s", s, (q,), 0.2, 0.58, 0.82, shade(stone, 0.86))
    on_wall(model, fr, "p", -p, (0.0,), 0.4, 0.58, 0.82, shade(stone, 0.86))
    on_wall(model, fr, "s", s + 0.02, (0.0,), 0.3, 0.0, 0.16, (104, 104, 130),
            0.02)
    for a, b in ((0.43, -0.43), (0.42, 0.42), (-0.43, -0.44)):
        fir(model, fr, a, b, 0.62, r=0.14, colour=(62, 82, 54), snow=look.snow)


def atomium(model, fr, look):
    """The iron crystal on its corner: nine spheres joined by tubes, over
    a round pavilion, two of the lower ones on legs."""
    steel, tube = (176, 172, 176), (156, 152, 156)
    bed_square(model, fr, look)
    f = viewer(fr)
    lathe(model, f, 0, 0, [(0.0, 0.34, COBBLE), (0.01, 0.34, COBBLE)], n=20)
    brown = (156, 118, 98)
    lathe(model, f, 0, 0, [(0.0, 0.3, (92, 80, 72)), (0.13, 0.3, brown),
                           (0.13, 0.315, brown), (0.17, 0.3, brown),
                           (0.22, 0.12, brown)], n=20)
    for k in range(20):
        a = math.tau * k / 20
        limb(model, f, [(0.305 * math.cos(a), 0.305 * math.sin(a), z)
                        for z in (0.0, 0.13)], 0.014, (186, 116, 40))
    foot, top, mid = (0.0, 0.0, 0.3), (0.0, 0.0, 1.94), (0.0, 0.0, 1.06)
    high = ((-0.45, 0.0, 1.36), (0.2, 0.6, 1.36), (0.2, -0.6, 1.36))
    low = ((0.35, 0.0, 0.84), (-0.05, -0.68, 0.88), (-0.05, 0.68, 0.78))
    for k, a in enumerate(high):
        limb(model, f, [top, a], 0.055, tube)
        for j, b in enumerate(low):
            if j != k:
                limb(model, f, [a, b], 0.055, tube)
    for b in low:
        limb(model, f, [foot, b], 0.055, tube)
    for a in (*high, *low, foot, top):
        limb(model, f, [mid, a], 0.06, tube)
    for b in low[1:]:
        limb(model, f, [b, (b[0] + 0.05, b[1] * 1.16, 0.0)], 0.07, tube)
    for (s, p, z), r in ((foot, 0.17), (top, 0.17), (mid, 0.2),
                         *((a, 0.185) for a in high), *((b,
                                                         0.21) for b in low)):
        add_spheroid(model, f, s, p, z, r, steel, rings=9, n=16)
        for q in (-0.055, 0.055):
            c = math.sqrt(r * r - q * q)
            add_block(model, f, s + 0.9 * c, s + c + 0.004, p + q - 0.035,
                      p + q + 0.035, z - 0.015, z + 0.015, (84, 82, 86))


def french_park(model, fr, look):
    """Four clipped beds of red flowers round a crossing with a statue."""
    sand, box = (224, 214, 180), look.lawn((144, 146, 74))
    paved(model, fr, look, sand)
    inner = (0.15, PLOT)
    for a, b in CORNERS:
        s0, s1 = sorted((a * inner[0], a * inner[1]))
        p0, p1 = sorted((b * inner[0], b * inner[1]))
        w = 0.07
        for e in ((s0, s0 + w, p0, p1), (s1 - w, s1, p0, p1),
                  (s0 + w, s1 - w, p0, p0 + w), (s0 + w, s1 - w, p1 - w, p1)):
            hedge(model, fr, *e, 0.08, box)
        bloom = (190, 48, 30) if not look.snow else (226, 224, 222)
        add_face(model, [fr.world(s, p, 0.02) for s, p in
                         ((s0 + w, p0 + w), (s1 - w, p0 + w), (s1 - w, p1 - w),
                          (s0 + w, p1 - w))], bloom,
                 outward=fr.world(0, 0, -1),
                 shader=flowers(look.lawn((92, 100, 52)), bloom, share=0.5))
        for s, p in ((a * 0.15, b * 0.4), (a * 0.4, b * 0.15)):
            limb(model, fr, [(s, p, 0.0), (s, p, 0.29)], 0.016, (46, 46, 44))
            add_block(model, fr, s - 0.016, s + 0.016, p - 0.016, p + 0.016,
                      0.29, 0.33, (246, 230, 80))
    lathe(model, fr, 0, 0, [
        (0.0, 0.1, STONE), (0.02, 0.1, STONE), (0.02, 0.04, (60, 62, 60)),
        (0.08, 0.02, (60, 62, 60)), (0.12, 0.05, (60, 62, 60)),
        (0.17, 0.02, (60, 62, 60)), (0.24, 0.0, (60, 62, 60))], n=10)


LANDMARKS = {
    "CHURCH_02": church_02,
    "CHURCH_03": church_03,
    "CHURCH_04": church_04,
    "CHURCH_06": church_06,
    "CUR_01_128_JH": atomium,
    "french_park_1": french_park,
    "JUSTICE": justice,
    "OBSERVATORY": observatory,
    "Old_gate": old_gate,
    "OLD_HOUSE_0": old_house,
    "rmax_clock_tower": clock_tower,
    "rmax_mosque": mosque,
    "Russian_Cathedral": russian_cathedral,
    "st_benedict_church": st_benedict,
    "ST_PETER": st_peter,
    "TRIUMPH": triumph,
}
