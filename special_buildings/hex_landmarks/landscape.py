"""The landmarks of `special_buildings/landscape`: towers, lighthouses,
a mill, a pagoda, country houses."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import add_beam, plot_corners
from tools.threed.factory_kit import fence, fence_round
from tools.threed.plot import (
    COBBLE, CORNERS, GLASS, GOLD, PLOT, RED, SLATE, WHITE, arches, broadleaf,
    cypress, dome, gabled, lathe, limb, loft, on_wall, paved, railing, slab,
    spire, viewer)
from tools.threed.props import (
    along, fir, hedge, lantern, motorcar, shade, shrub)
from tools.threed.render import unit
from tools.threed.sights import cross, dormer, steps
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_roof, add_solid, add_spheroid)
from tools.threed.textures import foliage, masonry, sheeting, windows

FIR = (48, 66, 44)


def secession_chapel(model, fr, look):
    """A yellow chapel: a round-headed front between piers above its
    steps, a lantern with a dome on the ridge, a crucifix and firs."""
    wall, pale = (232, 206, 142), (250, 232, 180)
    teal, red = look.roof((98, 134, 146)), (142, 58, 52)
    s0, s1, p0, p1 = -0.1, 0.32, -0.44, 0.24
    gabled(model, fr, s0, s1, p0 + 0.05, p1, 0.78, 0.98, wall, teal,
           ridge_on="p")
    mid = (s0 + s1) / 2
    arch = [(s0 - 0.03, 0.0), (s1 + 0.03, 0.0), (s1 + 0.03, 0.84)] + [
        (mid + 0.2 * math.cos(a), 0.9 + 0.2 * math.sin(a))
        for a in (math.pi * k / 8 for k in range(9))] + [(s0 - 0.03, 0.84)]
    add_solid(model, [fr.world(s, p0 + 0.08, z) for s, z in arch],
              [fr.world(s, p0, z) for s, z in arch], pale)
    arches(model, fr, "p", p0, (mid,), 0.17, 0.56, (170, 140, 90), wall)
    on_wall(model, fr, "p", p0, (mid,), 0.09, 0.12, 0.42, (62, 44, 38), 0.02)
    on_wall(model, fr, "p", p0, (mid,), 0.08, 0.76, 0.92, (56, 50, 50), 0.01)
    add_block(model, fr, s0 - 0.04, s1 + 0.02, p0 - 0.01, p1 + 0.01, 0.1, 0.13,
              red)
    arches(model, fr, "s", s1, (-0.2, 0.0, 0.18), 0.12, 0.6, (72, 88, 122),
           pale)
    on_wall(model, fr, "s", s1, (-0.2, 0.0, 0.18), 0.13, 0.0, 0.17, wall, 0.02)
    on_wall(model, fr, "s", s1, (-0.2, 0.0, 0.18), 0.13, 0.17, 0.2, red, 0.022)
    f = along(fr, mid, p0, -90)
    steps(model, f, 0.0, 0.17, -0.1, 0.1, 0.12, pale)
    for q in (-0.12, 0.12):
        add_block(model, f, 0.0, 0.18, q - 0.02, q + 0.02, 0.0, 0.17, pale)
    cross(model, fr, mid, p0 + 0.04, 1.08, 0.24, GOLD, w=0.026)
    s, p = mid, -0.1
    lathe(model, fr, s, p, [(0.86, 0.14, wall), (1.24, 0.14, wall),
                            (1.24, 0.155, pale), (1.27, 0.155, pale)], n=8)
    for k in range(8):
        on_wall(model, along(fr, s, p, 22.5 + 45 * k), "s",
                0.14 * math.cos(math.pi / 8), (0.0,), 0.05, 1.02, 1.22,
                (70, 54, 44))
    dome(model, fr, s, p, 1.27, 0.14, teal, n=8, rise=1.4)
    add_beam(model, fr.world(s, p, 1.44), fr.world(s, p, 1.56), 0.022, GOLD)
    fir(model, fr, -0.38, 0.1, 1.28, r=0.16, colour=look.lawn(FIR))
    fir(model, fr, 0.2, 0.48, 1.14, r=0.15, colour=look.lawn(FIR))
    wood = (120, 86, 50)
    f = viewer(fr, -0.5, -0.32)
    limb(model, f, [(0, 0, 0), (0, 0, 0.5)], 0.032, wood)
    limb(model, f, [(0, -0.1, 0.42), (0, 0.1, 0.37)], 0.028, wood)
    limb(model, f, [(0.03, 0, 0.2), (0.03, 0, 0.4)], 0.03, (206, 164, 116))
    fence(model, [(fr.world(0.52, -0.48, 0)[:2], fr.world(0.52, 0.38, 0)[:2])],
          (42, 92, 96), h=0.17, post_every=0.05)
    for s, p in ((-0.28, -0.4), (0.24, -0.58)):
        shrub(model, fr, s, p, 0.05, colour=look.lawn((48, 74, 40)))
    slab(model, fr, look, (0.34, 0.54, 0.34, 0.5), COBBLE)
    slab(model, fr, look, (-0.02, 0.32, -0.7, -0.57), COBBLE)


def wooden_church(model, fr, look):
    """A log hall under shingles, an open porch and a belfry before it."""
    wood, roof = (176, 118, 62), look.roof((138, 108, 100))
    paved(model, fr, look, COBBLE, PLOT, zones=[
        (-0.57, 0.57, -0.57, 0.57, (92, 128, 50)),
        (-0.1, 0.16, -PLOT, -0.5, (190, 170, 130))])
    boards = sheeting(fr, wood, pitch=0.06, depth=0.3)
    gabled(model, fr, -0.24, 0.3, -0.3, 0.5, 0.33, 0.68, wood, roof,
           ridge_on="p", coat=boards)
    on_wall(model, fr, "s", 0.3, (-0.16, 0.02, 0.18, 0.34), 0.07, 0.1, 0.26,
            WHITE)
    on_wall(model, fr, "s", 0.3, (-0.16, 0.02, 0.18, 0.34), 0.05, 0.11, 0.25,
            GLASS, 0.012)
    add_block(model, fr, -0.22, 0.24, -0.56, -0.3, 0.0, 0.03, (216, 184, 140))
    add_block(model, fr, -0.2, 0.22, -0.32, -0.3, 0.0, 0.3, (222, 184, 132))
    on_wall(model, fr, "p", -0.32, (0.02,), 0.12, 0.03, 0.22, (110, 66, 36))
    for s in (-0.19, -0.06, 0.09, 0.21):
        limb(model, fr, [(s, -0.53, 0.0), (s, -0.53, 0.22)], 0.032, wood)
    limb(model, fr, [(-0.2, -0.53, 0.22), (0.22, -0.53, 0.22)], 0.032, wood)
    gabled(model, fr, -0.2, 0.22, -0.54, -0.28, 0.23, 0.4, wood, roof,
           ridge_on="p", z0=0.21)
    w, s, p = 0.085, -0.06, -0.3
    add_block(model, fr, s - w, s + w, p - w, p + w, 0.3, 0.74, wood,
              side_shader=boards)
    for side, at, c in (("s", p, s + w), ("p", s, p - w)):
        on_wall(model, fr, side, c, (at,), 0.08, 0.56, 0.69, (66, 44, 30))
    spire(model, fr, s, p, 0.74, 0.115, 0.1, roof)
    fir(model, along(fr, 0, 0, 45), -0.56, -0.05, 0.66, r=0.13,
        colour=look.lawn(FIR))
    fir(model, fr, 0.45, -0.46, 0.7, r=0.15, colour=look.lawn(FIR))
    for p, c in ((-0.1, (176, 170, 156)), (0.06, (186, 40, 36)),
                 (0.24, (184, 178, 164))):
        add_spheroid(model, fr, 0.45, p, 0.02, 0.075, look.roof(c), rings=4,
                     n=8, rise=0.6, dome=True)
    shrub(model, fr, 0.42, 0.44, 0.1, colour=look.lawn((84, 140, 44)))


def pagoda(model, fr, look):
    """Five storeys, each under a wide roof with lifted corners, on a
    stone base with curved stairs."""
    tiles, wood = look.roof((92, 64, 42)), (96, 40, 32)
    lattice, stone = (204, 190, 160), (178, 156, 116)
    paved(model, fr, look, (112, 126, 48), PLOT, blotch=0.4)
    add_block(model, fr, -0.29, 0.29, -0.29, 0.29, 0.0, 0.09, stone,
              side_shader=masonry(fr, stone))
    for a in (0, -90):
        f = along(fr, 0, 0, a)
        steps(model, f, 0.29, 0.46, -0.08, 0.08, 0.09, (214, 200, 150))
        for q in (-0.1, 0.1):
            loft(model, f,
                 [(0.0, 0.38, q, 0.1, 0.02), (0.1, 0.33, q, 0.05, 0.02),
                            (0.14, 0.3, q, 0.02, 0.02)], (206, 190, 140), n=6)
    z = 0.09
    # Half widths of the walls and the eaves, and the heights of these.
    storeys = ((0.24, 0.345, 0.27), (0.2, 0.285, 0.47), (0.17, 0.25, 0.64),
               (0.14, 0.215, 0.82), (0.1, 0.18, 1.0))
    for k, (w, e, eave) in enumerate(storeys):
        add_block(model, fr, -w, w, -w, w, z, eave + 0.05, lattice,
                  side_shader=windows(fr, wood, lattice, wood, t=0.07, z=0.09,
                                      z0=z, w=0.55, h=0.6))
        add_block(model, fr, -w - 0.02, w + 0.02, -w - 0.02, w + 0.02, z,
                  z + 0.025, (120, 44, 34))
        inner = storeys[k + 1][0] if k < 4 else 0.012
        rise = 0.11 if k < 4 else 0.3
        ring = []
        for (a, b), (c, d) in zip(CORNERS, CORNERS[1:] + CORNERS[:1]):
            # The middle of an eave hangs, its corners curl up and out.
            ring += [((a * e * 1.05, b * e * 1.05, eave + 0.035),
                      (a * inner, b * inner, eave + rise)),
                     (((a + c) / 2 * e, (b + d) / 2 * e, eave - 0.02),
                      ((a + c) / 2 * inner, (b + d) / 2 * inner, eave + rise))]
        for (a0, a1), (b0, b1) in zip(ring, ring[1:] + ring[:1]):
            half = [tuple(m * u + n * v for u, v, m, n in
                          zip(x, y, (0.42, 0.42, 0.5), (0.58, 0.58, 0.4)))
                    for x, y in ((a0, a1), (b0, b1))]
            for quad in ((a0, b0, half[1], half[0]),
                         (half[0], half[1], b1, a1)):
                add_face(model, [fr.world(*q) for q in quad], tiles,
                         outward=fr.world(0, 0, eave - 1.0),
                         shader=sheeting(fr, tiles, pitch=0.045, depth=0.35))
            add_face(model,
                     [fr.world(*q) for q in (a0, b0, (*b0[:2], b0[2] - 0.02),
                                                    (*a0[:2], a0[2] - 0.02))],
                     shade(tiles, 0.55), outward=fr.world(0, 0, eave))
        z = eave + rise - 0.01
    limb(model, fr, [(0, 0, 1.26), (0, 0, 1.5)], 0.014, (120, 24, 26))
    for k in range(6):
        add_frustum(model, fr, 0, 0, 0.025, 0.025, 1.3 + 0.03 * k,
                    1.315 + 0.03 * k, (150, 28, 30), n=6)
    for s, p, h in ((0.5, -0.5, 0.28), (0.42, 0.54, 0.34)):
        broadleaf(model, fr, s, p, h, 0.12, look, (62, 110, 62))
    add_spheroid(model, fr, -0.45, -0.1, 0.0, 0.1, (150, 150, 150), rings=3,
                 n=6, dome=True)


def manor(model, fr, look):
    """A tower house: a high gabled block with chimneys, a bartizan and
    oriels, a tall watch-tower beside it, a garden before them."""
    stone, red = (188, 156, 106), look.roof((168, 40, 42))
    trim, dark = (122, 62, 44), (92, 70, 52)
    coat = masonry(fr, stone, h=0.045, w=0.09, vary=0.14)
    paved(model, fr, look, (90, 98, 52), PLOT, zones=[
        (0.5, PLOT, -PLOT, PLOT, COBBLE), (-0.1, 0.5, -PLOT, -0.35,
                                           (110, 110, 134))])
    s, p, w = -0.34, -0.13, 0.137
    add_block(model, fr, s - w, s + w, p - w, p + w, 0.0, 1.36, stone,
              side_shader=coat)
    add_block(model, fr, s - w - 0.03, s + w + 0.03, p - w - 0.03,
              p + w + 0.03, 1.36, 1.6, (164, 98, 70),
              side_shader=windows(fr, (164, 98, 70), (222, 216, 214),
                                  (150, 90, 64), t=0.055, z=0.24, z0=1.36,
                                  w=0.45, h=0.4, sill=0.5))
    spire(model, fr, s, p, 1.6, w + 0.045, 0.2, red)
    add_block(model, fr, s - 0.075, s + 0.075, p - 0.075, p + 0.075, 1.6, 1.74,
              (196, 160, 130))
    spire(model, fr, s, p, 1.74, 0.09, 0.16, red)
    limb(model, fr, [(s, p, 1.86), (s, p, 2.18)], 0.018, (30, 26, 26))

    s0, s1, p0, p1 = -0.05, 0.5, -0.2, 0.54
    gabled(model, fr, s0, s1, p0, p1, 0.92, 1.36, stone, red, coat=coat,
           over=0.02)
    for a in (s0, s1):          # the gables stand over the roof
        for side in (-1, 1):
            limb(model, fr, [(a, 0.17 + side * 0.38, 0.93), (a, 0.17, 1.41)],
                 0.045, stone)
    for a, b, top in ((s1 - 0.04, 0.17, 1.62), (s0 + 0.04, 0.17, 1.62),
                      (s1 - 0.04, 0.34, 1.42)):
        add_block(model, fr, a - 0.045, a + 0.045, b - 0.07, b + 0.07, 1.0,
                  top, stone, side_shader=coat)
        add_block(model, fr, a - 0.055, a + 0.055, b - 0.08, b + 0.08, top,
                  top + 0.06, (132, 82, 60))
    for side, c, at, zs in (("p", p0, (0.05, 0.2), (0.4, 0.66)),
                            ("p", p0, (0.4,), (0.1, 0.28)),
                            ("s", s1, (0.42,), (0.36, 0.58)),
                            ("s", s1, (-0.15,), (0.12, 0.3, 0.5))):
        for z in zs:
            on_wall(model, fr, side, c, at, 0.07, z, z + 0.13, trim)
            on_wall(model, fr, side, c, at, 0.045, z + 0.02, z + 0.11,
                    (190, 186, 206), 0.012)
    on_wall(model, fr, "p", p0, (0.12,), 0.07, 0.0, 0.17, (170, 108, 40))
    f = along(fr, 0.0, 0.0, -90)
    for a, b, z in ((0.1, -0.12, 0.98), (0.3, -0.14, 0.96)):
        dormer(model, fr, a, b, z, -90, stone, red, h=0.12)
    for a, b, r, z0, z1, top, c in (
            (s1, p1, 0.08, 0.72, 0.98, 1.26, stone),
            (0.36, p0, 0.065, 0.72, 0.9, 1.04, (150, 34, 32)),
            (-0.02, 0.46, 0.08, 0.8, 1.3, 1.58, (120, 34, 34))):
        lathe(model, fr, a, b, [(z0 - 0.08, 0.02, dark), (z0, r, c),
                                (z1, r, red), (z1, r * 1.2, red),
                                (top, 0.0, red)], n=10)
    on_wall(model, fr, "s", s1 + 0.08, (p1,), 0.05, 0.82, 0.92, trim)
    hedge(model, fr, -0.6, -0.12, -0.61, -0.53, 0.1, look.lawn((160, 166, 40)))
    hedge(model, fr, 0.12, 0.55, -0.61, -0.53, 0.1, look.lawn((160, 166, 40)))
    fence(model, [(fr.world(-0.6, -0.48, 0)[:2], fr.world(-0.1, -0.48, 0)[:2]),
                  (fr.world(0.14, -0.48, 0)[:2],
                   fr.world(0.55, -0.48, 0)[:2])],
          SLATE, h=0.13, post_every=0.07)
    for s, p, r, c in ((-0.45, -0.38, 0.1, (40, 70, 40)),
                       (-0.2, -0.38, 0.1, (120, 40, 40)),
                       (0.42, -0.36, 0.09, (84, 30, 76))):
        shrub(model, fr, s, p, r, colour=look.lawn(c))
    for s in (-0.16, 0.1):
        lantern(model, fr, s, -0.5, 0.2)


def abbey(model, fr, look):
    """A brick house with a timbered upper floor round two sides of a
    court, dormers in its roofs, two pointed towers behind."""
    brick, plaster = (146, 84, 68), (206, 144, 104)
    tiles, beam = look.roof((160, 82, 58)), (82, 46, 38)
    paved(model, fr, look, (86, 116, 50), PLOT, zones=[
        (0.52, PLOT, -PLOT, PLOT, COBBLE), (-PLOT, PLOT, -PLOT, -0.59,
                                            COBBLE)])

    def wing(s0, s1, p0, p1, ridge, ridge_on):
        lower = windows(fr, masonry(fr, brick), (120, 72, 52), beam, t=0.12,
                        z=0.28, w=0.36, h=0.5)
        add_block(model, fr, s0, s1, p0, p1, 0.0, 0.28, brick,
                  side_shader=lower)
        upper = windows(fr, plaster, (232, 216, 130), beam, t=0.12, z=0.28,
                        z0=0.3, w=0.36, h=0.56)
        gabled(model, fr, s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015, 0.56,
               ridge, plaster, tiles, ridge_on=ridge_on, coat=upper, z0=0.3,
               hip=0.12)
        add_block(model, fr, s0 - 0.025, s1 + 0.025, p0 - 0.025, p1 + 0.025,
                  0.27, 0.31, beam)
    wing(-0.45, 0.45, -0.56, -0.16, 0.82, "s")
    wing(-0.04, 0.45, -0.3, 0.54, 0.92, "p")
    add_block(model, fr, 0.44, 0.5, -0.02, 0.1, 0.0, 0.56, shade(brick, 0.7))
    steps(model, fr, 0.48, 0.58, -0.02, 0.1, 0.08, (150, 120, 100))
    for s in (-0.28, -0.05, 0.2):
        dormer(model, fr, s, -0.5, 0.58, -90, plaster, tiles, w=0.06, h=0.08)
    for p in (-0.3, 0.2, 0.4):
        dormer(model, fr, 0.38, p, 0.6, 0, plaster, tiles, w=0.06, h=0.08)
    for s, p, h, top, tip in ((-0.4, -0.38, 0.78, 1.14, 1.36),
                              (-0.22, 0.33, 0.92, 1.3, 1.52)):
        lathe(model, fr, s, p, [
            (0.0, 0.15, brick), (h - 0.14, 0.15, beam), (h - 0.11, 0.155,
                                                         plaster),
            (h, 0.155, beam), (h, 0.175, beam), (h + 0.04, 0.175, tiles),
            (h + 0.2, 0.1, tiles), (top, 0.0, tiles)], n=8)
        limb(model, fr, [(s, p, top - 0.03), (s, p, tip)], 0.018, (40, 28, 26))
    for s, p, h in ((-0.52, -0.05, 0.36), (-0.45, 0.15, 0.46),
                    (0.52, 0.5, 0.36)):
        broadleaf(model, fr, s, p, h, 0.14, look, (88, 116, 62))


def ruins(model, fr, look):
    """A tall gabled house still whole, the grey one beside it with its
    roof fallen in, and the walls of its yard."""
    brick, grey = (176, 80, 34), (134, 120, 106)
    tiles, wall = look.roof((184, 88, 80)), (110, 62, 48)
    paved(model, fr, look, (86, 88, 54), PLOT, blotch=0.5, zones=[
        (0.5, PLOT, -PLOT, PLOT, COBBLE)])
    gabled(model, fr, -0.38, 0.48, 0.16, 0.48, 0.9, 1.14, brick, tiles,
           over=0.01, coat=masonry(fr, brick))
    yellow, teal = (214, 164, 62), (62, 120, 116)
    for side in (-1, 1):
        limb(model, fr, [(0.49, 0.32 + side * 0.16, 0.9),
                         (0.49, 0.32 + side * 0.07, 1.05),
                         (0.49, 0.32 + side * 0.05, 1.18), (0.49, 0.32, 1.22)],
             0.035, yellow)
    for z in (0.14, 0.34, 0.54, 0.74):
        on_wall(model, fr, "s", 0.48, (0.24, 0.32, 0.4), 0.045, z, z + 0.13,
                teal)
    on_wall(model, fr, "s", 0.48, (0.32,), 0.05, 0.92, 1.02, teal)
    steps(model, along(fr, 0.49, 0.4, 90), 0.0, 0.14, -0.08, 0.0, 0.12)
    # What stands of the grey house: a side, a front broken off slantwise
    # and the back half of the roof.
    add_block(model, fr, -0.3, 0.12, -0.12, 0.16, 0.0, 0.56, grey,
              side_shader=sheeting(fr, grey, pitch=0.05, depth=0.2))
    for poly in (((0.12, 0.56), (0.24, 0.4), (0.36, 0.28), (0.48, 0.44)),):
        for (a, za), (b, zb) in zip(poly, poly[1:]):
            add_solid(model, [fr.world(s, p, 0.0) for s, p in
                              ((a, -0.12), (b, -0.12), (b, -0.09),
                               (a, -0.09))],
                      [fr.world(s, p, z) for s, p, z in
                       ((a, -0.12, za), (b, -0.12, zb), (b, -0.09, zb),
                        (a, -0.09, za))], grey,
                      side_shader=sheeting(fr, grey, pitch=0.05, depth=0.2))
    add_solid(model, [fr.world(0.48, p, 0.0) for p in (-0.12, 0.16)]
              + [fr.world(0.45, p, 0.0) for p in (0.16, -0.12)],
              [fr.world(0.48, p, z) for p, z in ((-0.12, 0.44), (0.16, 0.76))]
              + [fr.world(0.45, p, z) for p,
                 z in ((0.16, 0.76), (-0.12, 0.44))],
              grey)
    for z in (0.12, 0.38):
        on_wall(model, fr, "s", 0.48, (-0.04, 0.08), 0.06, z, z + 0.15,
                (74, 60, 50))
    add_roof(model, fr, -0.32, 0.16, -0.14, 0.16, 0.56, 0.78, 0.02, tiles)
    add_roof(model, fr, 0.16, 0.5, 0.04, 0.16, 0.7, 0.8, 0.02, tiles)
    for k in range(5):          # rafters over the hole
        limb(model, fr, [(0.2 + 0.06 * k, 0.1, 0.72),
                         (0.17 + 0.07 * k, -0.06,
                          0.5 - 0.03 * (k % 2))], 0.024,
             (122, 62, 36))
    coat = masonry(fr, wall)
    for s0, s1, p0, p1, h in ((-0.46, 0.0, -0.56, -0.52, 0.22),
                              (0.0, 0.4, -0.56, -0.52, 0.3),
                              (0.36, 0.4, -0.56, -0.12, 0.3),
                              (-0.46, -0.42, -0.56, -0.12, 0.24)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, h, wall, side_shader=coat)
    on_wall(model, fr, "s", 0.4, (-0.24,), 0.1, 0.0, 0.2, (74, 40, 30))
    for s, p, h, r in ((-0.36, -0.2, 0.58, 0.2), (0.08, -0.24, 0.42, 0.13),
                       (0.24, -0.2, 0.42, 0.12), (-0.1, -0.44, 0.32, 0.12)):
        broadleaf(model, fr, s, p, h, r, look, (110, 132, 62))


def low_lighthouse(model, fr, look):
    """A stout white tower on a round blue house, a blue lantern in two
    stages on its gallery."""
    tan, navy, white = (222, 184, 124), (24, 52, 98), (226, 220, 210)
    lathe(model, fr, 0, 0, [
        (0.0, 0.46, tan), (0.03, 0.44, navy), (0.17, 0.44, tan),
        (0.17, 0.47, tan), (0.22, 0.47, tan), (0.25, 0.3, white),
        (0.88, 0.25, tan), (0.94, 0.31, tan), (0.97, 0.31, tan),
        (0.97, 0.165, navy), (1.2, 0.155, tan), (1.2, 0.18, tan),
        (1.23, 0.18, tan), (1.23, 0.11, navy), (1.32, 0.1, navy),
        (1.32, 0.085, (240, 224, 60)), (1.42, 0.085, RED), (1.42, 0.1, RED),
        (1.48, 0.05, look.roof(RED))], n=24)
    for r, z, h, c in ((0.47, 0.0, 0.17, (176, 128, 82)),
                       (0.31, 0.97, 0.14, navy), (0.175, 1.23, 0.1, navy)):
        railing(model, fr, 0, 0, r, z, h, c, n=16)
    f = viewer(fr)
    for a, z in ((-42, 0.3), (12, 0.5), (56, 0.36), (-75, 0.62)):
        g, r = along(f, 0, 0, a), 0.3 - 0.08 * (z - 0.25)
        on_wall(model, g, "s", r, (0.0,), 0.1, z, z + 0.17, navy, 0.0)
        on_wall(model, g, "s", r, (0.0,), 0.066, z + 0.025, z + 0.145,
                (150, 160, 196), 0.008)
    for a in (-40, 40):
        on_wall(model, along(f, 0, 0, a), "s", 0.44, (0.0,), 0.05, 0.03, 0.15,
                (150, 90, 60))


def tall_lighthouse(model, fr, look):
    """A tower in red and white bands with a lantern off the middle of its
    gallery and three round oriels under it."""
    white, red = (228, 220, 208), (206, 20, 20)
    lathe(model, fr, 0, 0, [
        (0.0, 0.275, white), (0.3, 0.225, red), (0.64, 0.19, white),
        (0.9, 0.175, red), (1.4, 0.17, (196, 122, 50)), (1.42, 0.23,
                                                         (196, 122, 50)),
        (1.46, 0.23, (196, 122, 50))], n=22)
    f = viewer(fr)
    on_wall(model, f, "s", 0.18, (-0.03,), 0.1, 1.16, 1.36, (150, 14, 14), 0.0)
    on_wall(model, f, "s", 0.18, (-0.03,), 0.07, 1.18, 1.32, (104, 112, 118),
            0.01)
    cap = look.roof((226, 16, 16))
    for s, p, r, z0, z1, top in ((0.02, -0.24, 0.065, 1.06, 1.44, None),
                                 (0.14, 0.14, 0.07, 1.06, 1.64, 0.085),
                                 (-0.2, 0.1, 0.065, 1.06, 1.44, None),
                                 (-0.02, 0.0, 0.095, 1.46, 1.76, 0.115)):
        lathe(model, f, s, p, [(z0 - 0.08, 0.01, white), (z0, r, white),
                               (z1, r, white)], n=12)
        if top:
            lathe(model, f, s, p, [
                (z1, top, cap), (z1 + 0.05, top, cap), (z1 + 0.1, top * 0.5,
                                                        cap),
                (z1 + 0.12, 0.015, cap), (z1 + 0.17, 0.015, cap)], n=12)
    on_wall(model, along(f, 0.14, 0.14, 0), "s", 0.07, (0.0,), 0.09, 1.52,
            1.62, (110, 130, 150), 0.0)
    railing(model, f, 0, 0, 0.225, 1.46, 0.12, (60, 54, 50), n=16)


def dish(model, c, n, r, depth, colour):
    """A bowl `r` wide about the world point `c`, open towards the unit
    vector `n`."""
    u = unit(np.cross((0.0, 0.0, 1.0), n))
    v = np.cross(n, u)

    def ring(k):
        return [tuple(c + r * k * (math.cos(a) * u + math.sin(a) * v)
                      + depth * (k * k - 1) * n)
                for a in (math.tau * i / 20 for i in range(20))]
    for k in range(5):
        a, b = ring(max(k / 5, 1e-3)), ring((k + 1) / 5)
        for i in range(20):
            j = (i + 1) % 20
            quad = [a[i], a[j], b[j], b[i]]
            add_face(model, quad, colour, outward=tuple(c - 9 * n))
            back = [tuple(np.array(q) - 0.02 * n) for q in quad]
            add_face(model, back, shade(colour, 0.6), outward=tuple(c + 9 * n))


def tv_tower_0(model, fr, look):
    """A concrete shaft under an eight-sided restaurant with dishes and a
    mast on its roof; at the foot its offices, trees and a jeep."""
    shaft, deck = (176, 176, 180), look.roof((138, 120, 126))
    fr = along(fr, 0.035, 0.035)
    dark, amber = (88, 88, 94), (170, 122, 34)
    lathe(model, fr, 0, 0, [(0.0, 0.13, shaft), (1.5, 0.12, dark),
                            (1.52, 0.2, dark), (1.6, 0.36, dark)], n=20)
    f = along(fr, 0, 0, 22.5)
    lathe(model, f, 0, 0, [
        (1.6, 0.4, (176, 178, 188)), (1.68, 0.41, dark), (1.7, 0.41, (150, 152,
                                                                      160)),
        (1.84, 0.42, dark), (1.87, 0.43, dark), (1.9, 0.4, deck),
        (1.92, 0.0, deck)], n=8)
    for k in range(8):
        on_wall(model, along(fr, 0, 0, 45 * k), "s", 0.39, (0.0,), 0.22, 1.71,
                1.82, amber if k % 2 else (84, 92, 108), 0.004)
    limb(model, fr, [(0, 0, 1.9), (0, 0, 2.12)], 0.03, WHITE)
    limb(model, fr, [(0, 0, 2.05), (0, 0, 2.38)], 0.044, (214, 16, 16))
    limb(model, fr, [(0, 0, 2.38), (0, 0, 2.86)], 0.036, WHITE)
    limb(model, fr, [(0, 0, 2.86), (0, 0, 2.92)], 0.04, RED)
    f = viewer(fr)
    for s, p, z, r, way in ((0.05, -0.14, 2.03, 0.1, (0.6, -0.5, 0.3)),
                            (0.05, 0.12, 2.03, 0.1, (0.6, 0.6, 0.3)),
                            (-0.15, -0.06, 2.06, 0.08, (-0.5, -0.5, 0.4)),
                            (0.03, 0.03, 2.46, 0.075, (0.8, 0.4, 0.2))):
        n = np.subtract(f.world(*way), f.world(0, 0, 0))
        dish(model, np.array(f.world(s, p, z)), unit(n), r, 0.04,
             (226, 226, 232))
    grey = (150, 146, 146)
    for s0, s1, p0, p1, h in ((0.2, 0.42, -0.4, -0.15, 0.21),
                              (0.16, 0.5, -0.15, 0.2, 0.27)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, h, grey,
                  side_shader=windows(fr, grey, (52, 72, 116), (110, 108, 112),
                                      t=0.13, z=0.24, w=0.5, h=0.6))
        add_block(model, fr, s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015, h,
                  h + 0.025, look.roof((164, 158, 150)))
    fir(model, fr, -0.42, -0.1, 0.96, r=0.21, colour=look.lawn((116, 124, 28)))
    broadleaf(model, fr, 0.42, 0.36, 0.6, 0.23, look, (44, 104, 48))
    motorcar(model, fr, -0.14, -0.52, (206, 206, 208), a=90, kind="van")


def tv_tower_1(model, fr, look):
    """A concrete shaft, a pod on a black cone, a stack of aerial decks and
    a mast."""
    concrete, steel = (255, 250, 232), (146, 146, 148)
    black, copper = (44, 44, 46), (146, 96, 48)
    lathe(model, fr, 0.0, 0.0, [
        (0.0, 0.235, concrete), (3.739, 0.125, steel), (3.739, 0.18, steel),
        (3.795, 0.18, concrete), (3.795, 0.125, concrete), (3.955, 0.125,
                                                            black),
        (4.545, 0.642, concrete), (4.614, 0.65, copper), (4.614, 0.58, copper),
        (4.693, 0.58, look.roof(concrete)), (4.898, 0.14, steel),
        (5.716, 0.1, steel), (5.716, 0.055, concrete), (6.977, 0.035, RED)],
        n=28)
    for z in np.linspace(4.955, 5.682, 6):
        add_frustum(model, fr, 0.0, 0.0, 0.17, 0.21, z, z + 0.05, steel,
                    n=20)
    lathe(model, fr, 0.0, 0.0, [
        (6.977 + 0.114 * k, 0.03, WHITE if k % 2 else RED) for k in range(6)],
        n=6)


def radio_tower(model, fr, look):
    """A guyed mast in red and white beside a brick bungalow, in a garden
    behind a white fence."""
    brick, black = (188, 140, 90), look.roof((54, 54, 58))
    paved(model, fr, look, (112, 130, 54), PLOT, zones=[
        (0.05, 0.3, -0.5, -0.1, (150, 150, 150))])
    gabled(model, fr, -0.46, 0.02, -0.5, 0.32, 0.22, 0.38, brick, black,
           ridge_on="p", coat=masonry(fr, brick))
    add_face(model, [fr.world(s, -0.505, z) for s, z in
                     ((-0.46, 0.22), (0.02, 0.22), (-0.22, 0.37))], WHITE,
             outward=fr.world(-0.22, 0, 0.2))
    on_wall(model, fr, "p", -0.5, (-0.34, -0.12), 0.1, 0.07, 0.17, SLATE)
    on_wall(model, fr, "s", 0.02, (-0.36, -0.08, 0.16), 0.1, 0.07, 0.17, SLATE)
    add_block(model, fr, -0.2, -0.14, 0.18, 0.24, 0.3, 0.44, WHITE)
    s, p, white, red = 0.2, -0.35, (232, 232, 234), (232, 84, 80)
    lathe(model, fr, s, p, [
        (0.0, 0.034, white), (0.78, 0.03, red), (1.28, 0.03, white),
        (1.72, 0.028, red), (2.2, 0.026, white), (2.66, 0.024, RED),
        (2.7, 0.0, RED)], n=8)
    for z in (1.72, 2.3):
        for k in range(5):
            f = along(fr, s, p, 72 * k + 20)
            limb(model, f, [(0.0, 0.0, z), (0.09, 0.0, z)], 0.02,
                 (150, 150, 150))
            add_frustum(model, f, 0.09, 0.0, 0.034, 0.034, z - 0.04, z + 0.04,
                        (186, 186, 188), n=6)
    blue = (90, 122, 178)
    cage = [fr.world(a, b, 0)[:2] for a, b in
            ((0.08, -0.45), (0.32, -0.45), (0.32, -0.22), (0.08, -0.22))]
    fence_round(model, cage, blue, h=0.16, post_every=0.06)
    broadleaf(model, fr, 0.36, 0.42, 0.6, 0.23, look, (52, 88, 46))
    cypress(model, fr, 0.48, -0.47, 0.06, 0.36, look)
    cypress(model, fr, 0.46, -0.24, 0.06, 0.36, look)
    fence_round(model, plot_corners(fr, PLOT, PLOT, 0.02), WHITE, h=0.09,
                post_every=0.045)


def radar(model, fr, look):
    """A great dish on a turning head over a round steel foot, in a garden
    behind a brick wall."""
    brick, steel = (184, 92, 66), (122, 136, 152)
    paved(model, fr, look, COBBLE, PLOT, setts=0.045, zones=[
        (-0.56, 0.56, -0.56, 0.56, (98, 110, 58)),
        (-0.2, 0.4, -0.3, 0.5, (104, 122, 50))])
    coat = masonry(fr, brick)
    for e in ((-0.2, 0.42, -0.34, -0.3), (0.38, 0.42, -0.3, 0.5),
              (-0.2, 0.42, 0.46, 0.5), (-0.2, -0.16, -0.3, 0.5)):
        add_block(model, fr, *e, 0.0, 0.17, brick, side_shader=coat)
    f = viewer(fr, -0.05, 0.0)
    lathe(model, f, 0, 0, [
        (0.0, 0.27, steel), (0.12, 0.24, shade(steel, 0.8)), (0.18, 0.24,
                                                              steel),
        (0.22, 0.19, steel), (0.4, 0.13, shade(steel, 0.7)),
        (0.46, 0.13, steel)], n=20)
    dark = (72, 80, 88)
    add_block(model, f, -0.2, 0.1, -0.16, 0.12, 0.46, 0.62, dark)
    add_block(model, f, -0.34, -0.1, -0.22, 0.04, 0.55, 0.92, shade(dark, 0.9))
    limb(model, f, [(-0.2, -0.05, 0.75), (0.05, 0.13, 0.98)], 0.2, dark)
    n = unit(np.subtract(f.world(0.72, 0.5, 0.42), f.world(0, 0, 0)))
    c = np.array(f.world(0.08, 0.2, 1.06))
    dish(model, c, n, 0.58, 0.18, (222, 222, 246))
    hub, rust = tuple(c + 0.26 * n), (66, 36, 34)
    u = unit(np.cross((0.0, 0.0, 1.0), n))
    v = np.cross(n, u)
    for a in (0.4, 1.9, 3.4, 5.0):
        rim = c + 0.48 * (math.cos(a) * u + math.sin(a) * v) - 0.04 * n
        add_beam(model, tuple(rim), hub, 0.022, rust)
    add_beam(model, tuple(c + 0.17 * n), tuple(c + 0.32 * n), 0.13, rust)
    for s, p, r, colour in ((-0.48, -0.36, 0.2, (84, 92, 62)),
                            (-0.3, -0.45, 0.15, (92, 98, 66)),
                            (-0.48, -0.1, 0.15, (76, 86, 56)),
                            (0.26, 0.38, 0.13, (34, 74, 48))):
        add_spheroid(model, fr, s, p, 0.1, r, colour, rings=5, n=9,
                     shader=foliage(look.lawn(colour)))
    for s, p in ((0.3, 0.02), (0.3, 0.14), (0.3, 0.26)):
        shrub(model, fr, s, p, 0.075, colour=look.lawn((180, 46, 32)))
    steps(model, along(fr, 0.3, -0.34, -90), 0.0, 0.14, -0.05, 0.05, 0.15,
          (160, 92, 70))


def futuristic(model, fr, look):
    """A shaft of three tapering fins under a round restaurant, a lift in
    the groove between two of them, a railing round the square."""
    concrete, teal = (252, 246, 234), (118, 198, 188)
    tan, glass = (214, 192, 174), (52, 66, 66)
    paved(model, fr, look, (166, 164, 166), PLOT)

    def star(k):
        return [(k * r * math.cos(math.radians(a)),
                 k * r * math.sin(math.radians(a)))
                for fin in (315, 75, 195) for a, r in (
                    (fin - 13, 0.4), (fin + 13, 0.4), (fin + 60, 0.12))]
    add_solid(model, [fr.world(s, p, 0.0) for s, p in star(0.88)],
              [fr.world(s, p, 2.85) for s, p in star(0.45)], concrete)
    lift = along(fr, 0.0, 0.0, 255)
    add_beam(model, lift.world(0.14, 0, 0), lift.world(0.07, 0, 2.8), 0.035,
             (120, 118, 122))
    for r, z in ((0.17, 0.12), (0.15, 0.62)):
        s, p = fr.local(*lift.world(r, 0, 0)[:2])
        add_block(model, fr, s - 0.05, s + 0.05, p - 0.05, p + 0.05, z,
                  z + 0.13, (222, 172, 40))
    lathe(model, fr, 0.0, 0.0, [
        (2.78, 0.2, tan), (2.88, 0.35, glass), (2.95, 0.37, tan),
        (3.0, 0.385, glass), (3.07, 0.4, tan), (3.24, 0.43, look.roof(teal)),
        (3.32, 0.12, teal), (3.48, 0.12, teal)], n=28)
    add_beam(model, fr.world(0, 0, 3.4), fr.world(0, 0, 3.9), 0.025, tan)
    add_beam(model, fr.world(0, 0, 3.86), fr.world(0, 0, 3.92), 0.035, RED)

    fence_round(model, plot_corners(fr, PLOT, PLOT, 0.02), teal, h=0.09,
                post_every=0.15)


def windmill(model, fr, look):
    """A white tower mill, its sails square to the camera."""
    white, wood = (226, 218, 198), (104, 52, 38)
    fr = along(fr, 0.02, 0.02)
    lathe(model, fr, 0, 0, [
        (0.0, 0.29, (58, 44, 38)), (0.09, 0.28, white), (0.4, 0.2, white),
        (0.72, 0.15, wood), (0.72, 0.165, wood), (0.82, 0.16, wood),
        (0.94, 0.07, wood)], n=16)
    f, hub = viewer(fr, -0.01, 0.02), 0.86
    limb(model, f, [(0.0, 0.0, hub), (0.3, 0.0, hub)], 0.07, wood)
    cloth = (232, 224, 196)

    def lattice(wx, wy, sx, sy):
        """Canvas behind laths, two pixels of one to one of the other."""
        lath = (sx % 3 == 0) | (sy % 4 == 0)
        return np.where(lath[:, None], np.array((150, 120, 88), float),
                        np.array(cloth, float)), np.ones(len(sx), bool)
    for k in range(4):
        # Along the arm and to its trailing side, on the plane s = 0.27.
        (a, b), (c, d) = ((1, 0), (0, 1), (-1, 0), (0, -1))[k], \
            ((0, 1), (-1, 0), (0, -1), (1, 0))[k]
        limb(model, f, [(0.27, 0.0, hub), (0.27, 0.79 * a, hub + 0.79 * b)],
             0.035, wood)
        add_face(model, [f.world(0.27, q * a + w * c, hub + q * b + w * d)
                         for q, w in ((0.16, 0.0), (0.79, 0.0), (0.79, 0.17),
                                      (0.16, 0.17))], cloth,
                 outward=f.world(0, 0, hub), shader=lattice)
    on_wall(model, along(f, 0, 0, -30), "s", 0.255, (0.0,), 0.05, 0.14, 0.24,
            (206, 170, 60), 0.0)


LANDMARKS = {
    "ABBYS_0": abbey,
    "CIVILIAN_RADAR": radar,
    "FUTURISTIC_TOWER_0": futuristic,
    "HOUSE_RUINS_0": ruins,
    "Lighthouse_0": low_lighthouse,
    "Lighthouse_1": tall_lighthouse,
    "Pagoda01": pagoda,
    "RADIO_TOWER_0": radio_tower,
    "Secession_Chapel": secession_chapel,
    "SMALL_MANOR": manor,
    "TV_TOWER_0": tv_tower_0,
    "TV_TOWER_1": tv_tower_1,
    "Windmill": windmill,
    "WOODEN_CHURCH": wooden_church,
}
