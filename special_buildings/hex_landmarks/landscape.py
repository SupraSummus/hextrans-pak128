"""The landmarks of `special_buildings/landscape`: towers, lighthouses,
a mill, a pagoda, country houses."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import add_beam, plot_corners
from tools.threed.factory_kit import fence, fence_round
from tools.threed.plot import (
    COBBLE, CORNERS, LAWN, PLOT, RED, SETTS, SLATE, WHITE, arches,
    bays, broadleaf, cypress, gabled, lathe, limb, loft, on_wall,
    palings, paved, pine, plate, pyramid, railing, sashes, slab,
    spire, viewer)
from tools.threed.props import (
    along, hedge, lantern, lean_to, motorcar, shade, shrub)
from tools.threed.render import unit
from tools.threed.sights import arch_door, cross, dormer, steps
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_roof, add_solid, add_spheroid,
    ngon)
from tools.threed.shaders import speckle_shader
from tools.threed.textures import (
    courses, flowers, masonry, sheeting, windows)

FIR = (48, 66, 44)


def secession_chapel(model, fr, look):
    """A yellow chapel under a rounded roof that slopes down over its far
    end: a round-headed front above its steps, a square belfry with a dome
    on the ridge, a crucifix and firs."""
    wall, pale = (236, 208, 144), (258, 236, 186)
    ochre, red = (206, 172, 112), (150, 54, 50)
    teal = look.roof((104, 136, 142))
    s0, s1, p0, p1, eave, top = -0.2, 0.3, -0.32, 0.3, 0.78, 1.05
    mid, half, end = (s0 + s1) / 2, (s1 - s0) / 2 + 0.02, 0.04
    add_block(model, fr, s0, s1, p0 + 0.04, p1, 0.0, eave, wall)
    arc = [(-math.cos(math.pi * k / 8), math.sin(math.pi * k / 8))
           for k in range(9)]

    def rib(p):
        rise = (top - eave) * min(1.0, (p1 + 0.02 - p) / (p1 + 0.02 - end))
        return [fr.world(mid + half * a, p, eave + rise * b) for a, b in arc]
    tiles = courses(fr, teal, course=0.045)
    under = fr.world(mid, 0.0, 0.0)
    for a, b in ((p0 + 0.05, end), (end, p1 + 0.02)):
        near, far = rib(a), rib(b)
        for k in range(8):
            for tri in ((near[k], near[k + 1], far[k + 1]),
                        (near[k], far[k + 1], far[k])):
                add_face(model, tri, teal, outward=under, shader=tiles)
    front = [(s0 - 0.02, 0.0), (s1 + 0.02, 0.0)] + [
        (mid - (half + 0.01) * a, eave - 0.02 + (top - 0.02 - eave) * b)
        for a, b in arc]
    add_solid(model, [fr.world(s, p0 + 0.08, z) for s, z in front],
              [fr.world(s, p0, z) for s, z in front], pale)
    arches(model, fr, "p", p0, (mid,), 0.27, 0.92, wall, ochre)
    arches(model, fr, "p", p0 - 0.008, (mid,), 0.17, 0.6, ochre, pale)
    on_wall(model, fr, "p", p0, (mid,), 0.12, 0.18, 0.52, (58, 46, 40), 0.03)
    dark = (56, 52, 50)
    plate(model, fr, "p", p0, [(mid + 0.05 * a, 0.8 + 0.075 * b) for a, b in
                               ngon(0, 0, 1.0, 8)], dark, off=0.024)
    for side, c, q0, q1 in (("s", s1, p0, 0.2), ("p", p0, s1 - 0.08, s1),
                            ("p", p0, s0, s0 + 0.04)):
        on_wall(model, fr, side, c, ((q0 + q1) / 2,), q1 - q0, 0.13, 0.16, red)
    for p in (-0.16, 0.07):
        for a, b, inward in bays("s", s1, (p,), 0.13):
            arch_door(model, fr, a, b, inward, 0.68, (118, 136, 158), ochre)
        on_wall(model, fr, "s", s1, (p,), 0.022, 0.27, 0.66, (92, 84, 78),
                0.016)
        on_wall(model, fr, "s", s1, (p,), 0.18, 0.0, 0.24, wall, 0.016)
        on_wall(model, fr, "s", s1, (p,), 0.18, 0.24, 0.275, red, 0.02)
    add_block(model, fr, s1, s1 + 0.04, 0.2, p1, 0.0, 0.7, wall)
    f = along(fr, mid, p0, -90)
    steps(model, f, 0.0, 0.19, -0.13, 0.13, 0.2, pale, n=6)
    for q in (-0.15, 0.15):
        lean_to(model, f, (0.0, 0.25), (0.2, 0.19), q - 0.022, q + 0.022,
                red, t=0.03)
        add_block(model, f, 0.0, 0.2, q - 0.022, q + 0.022, 0.0, 0.18, pale)
    add_spheroid(model, fr, mid, p0 + 0.04, 1.08, 0.035, pale, rings=4, n=8)
    cross(model, fr, mid, p0 + 0.04, 1.08, 0.2, (206, 170, 96), w=0.028)

    w, p = 0.1, 0.01
    add_block(model, fr, mid - w, mid + w, p - w, p + w, 0.86, 1.21, wall)
    for side, c, at in (("s", mid + w, p), ("p", p - w, mid)):
        arches(model, fr, side, c, (at - 0.045, at + 0.045), 0.045, 1.16,
               (86, 76, 74), pale)
    pyramid(model, fr, mid, p, ((1.2, 0.108), (1.27, 0.1), (1.33, 0.075),
                                (1.37, 0.045), (1.4, 0.0)), teal,
            side_shader=courses(fr, teal))
    limb(model, fr, [(mid, p, 1.37), (mid, p, 1.47)], 0.03, (178, 146, 84))
    pine(model, fr, -0.35, 0.1, 1.26, 0.15, look, FIR, foot=0.5)
    pine(model, fr, 0.3, 0.4, 1.17, 0.14, look, FIR, foot=0.47)
    wood, flesh = (84, 60, 42), (226, 176, 104)
    f = viewer(fr, -0.37, -0.37)
    limb(model, f, [(0, 0, 0), (0, 0, 0.6)], 0.028, wood)
    limb(model, f, [(0, -0.09, 0.52), (0, 0.09, 0.44)], 0.024, wood)
    limb(model, f, [(0.02, -0.02, 0.2), (0.02, -0.01, 0.36),
                    (0.02, 0.0, 0.48)], 0.032, flesh)
    palings(model, fr, [(0.4, -0.35), (0.46, 0.42), (0.22, 0.45)], 0.0, 0.16,
            (44, 88, 100), rails=())
    for s, p in ((-0.165, -0.515), (0.28, -0.47)):
        cypress(model, fr, s, p, 0.05, 0.15, look, (52, 74, 46))
    slab(model, fr, look, (0.38, 0.5, 0.36, 0.55), (118, 136, 140))
    slab(model, fr, look, (-0.1, 0.2, -0.68, -0.52), (118, 136, 140))


def wooden_church(model, fr, look):
    """A log hall under shingles, an open porch and a belfry before it."""
    wood, roof = (182, 118, 58), look.roof((150, 120, 116))
    paved(model, fr, look, COBBLE, **SETTS, zones=[
        (-0.57, 0.57, -0.57, 0.57, (84, 134, 40))])
    boards = sheeting(fr, wood, pitch=0.06, depth=0.16)
    lines = 0.3
    gabled(model, fr, -0.26, 0.38, -0.2, 0.41, 0.46, 0.69, wood, roof,
           ridge_on="p", coat=boards, over=0.055, lines=lines)
    sashes(model, fr, "s", 0.38, (-0.11, 0.05, 0.2), 0.065, 0.18, 0.17,
           cols=1, rows=2, frame=(96, 62, 40), glass=(120, 136, 150))
    # The porch: a lit floor and back wall behind its posts.
    glow = (252, 220, 164)
    add_block(model, fr, -0.32, 0.19, -0.49, -0.2, 0.0, 0.03, glow)
    on_wall(model, fr, "p", -0.2, (-0.06,), 0.5, 0.0, 0.4, glow, 0.01)
    on_wall(model, fr, "p", -0.2, (-0.06,), 0.12, 0.03, 0.24, (120, 72, 38),
            0.02)
    for p in (-0.48, -0.22):
        for s in (-0.31, -0.18, 0.05, 0.18)[:4 if p < -0.3 else 1]:
            limb(model, fr, [(s, p, 0.0), (s, p, 0.29)], 0.034, wood)
    limb(model, fr, [(0.18, -0.22, 0.0), (0.18, -0.22, 0.29)], 0.034, wood)
    gabled(model, fr, -0.32, 0.19, -0.49, -0.18, 0.3, 0.49, wood, roof,
           ridge_on="p", z0=0.27, lines=lines)
    for side in (-1, 1):
        limb(model, fr, [(-0.065 + side * 0.28, -0.53, 0.29),
                         (-0.065, -0.53, 0.51)], 0.03, (214, 158, 76))
    w, s, p = 0.075, -0.13, -0.26
    light = (236, 168, 82)
    add_block(model, fr, s - w, s + w, p - w, p + w, 0.3, 0.66, light,
              side_shader=sheeting(fr, light, pitch=0.075, depth=0.35))
    for side, at, c in (("s", p, s + w), ("p", s, p - w)):
        on_wall(model, fr, side, c, (at,), 0.045, 0.5, 0.62, (92, 84, 88))
    pyramid(model, fr, s, p, ((0.65, 0.115), (0.77, 0.0)), roof,
            side_shader=courses(fr, roof, depth=lines))
    dark = (34, 66, 38)
    pine(model, fr, -0.4, -0.43, 0.73, 0.15, look, dark, foot=0.03)
    pine(model, fr, 0.445, -0.425, 0.73, 0.14, look, dark, foot=0.03)
    for s, p, r in ((0.5, -0.09, 0.1), (0.5, 0.29, 0.1), (0.47, 0.36, 0.08)):
        add_spheroid(model, fr, s, p, 0.02, r, look.roof((248, 240, 216)),
                     rings=4, n=8, rise=0.6, dome=True)
    tree_bed = flowers(look.lawn((74, 110, 36)), (226, 20, 20), (240, 190, 40),
                       share=0.55)
    add_block(model, fr, 0.42, 0.55, 0.0, 0.2, 0.0, 0.07, LAWN,
              top_shader=tree_bed, side_shader=tree_bed)
    shrub(model, fr, 0.46, 0.46, 0.12, colour=(84, 140, 44), snow=look.snow)
    for s, p in ((-0.37, -0.46), (0.02, -0.55)):
        lantern(model, fr, s, p, 0.13)


def pagoda(model, fr, look):
    """Five storeys, each under a wide roof with lifted corners, on a
    stone base with curved stairs."""
    tiles, wood = look.roof((92, 64, 42)), (96, 40, 32)
    lattice, stone = (204, 190, 160), (178, 156, 116)
    paved(model, fr, look, (112, 126, 48), blotch=0.4)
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
    paved(model, fr, look, (90, 98, 52), zones=[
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
        shrub(model, fr, s, p, r, colour=c, snow=look.snow)
    for s in (-0.16, 0.1):
        lantern(model, fr, s, -0.5, 0.2)


def abbey(model, fr, look):
    """A brick house with a timbered upper floor round two sides of a
    court, dormers in its roofs, two pointed towers behind."""
    brick, plaster = (178, 98, 78), (244, 182, 130)
    tiles, beam = look.roof((160, 82, 58)), (82, 46, 38)
    paved(model, fr, look, (86, 116, 50), zones=[
        (0.52, PLOT, -PLOT, PLOT, COBBLE), (-PLOT, PLOT, -PLOT, -0.59,
                                            COBBLE)])

    def wing(s0, s1, p0, p1, ridge, ridge_on):
        lower = windows(fr, masonry(fr, brick), (112, 122, 134), beam, t=0.16,
                        z=0.28, w=0.36, h=0.5)
        add_block(model, fr, s0, s1, p0, p1, 0.0, 0.28, brick,
                  side_shader=lower)
        upper = windows(fr, plaster, (232, 216, 130), beam, t=0.16, z=0.28,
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
        dormer(model, fr, s, -0.53, 0.62, -90, plaster, tiles, w=0.06, h=0.08)
    for p in (-0.3, 0.2, 0.4):
        dormer(model, fr, 0.41, p, 0.64, 0, plaster, tiles, w=0.06, h=0.08)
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
    paved(model, fr, look, (86, 88, 54), blotch=0.5, zones=[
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
    white, red = (268, 259, 244), (270, 18, 18)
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
    lathe(model, fr, 0, 0, [(0.0, 0.13, shaft), (1.52, 0.12, dark),
                            (1.58, 0.2, dark), (1.68, 0.33, dark)], n=20)
    f = along(fr, 0, 0, 22.5)
    lathe(model, f, 0, 0, [
        (1.66, 0.36, (176, 178, 188)), (1.72, 0.38, dark),
        (1.74, 0.39, (150, 152, 160)), (1.85, 0.39, dark), (1.88, 0.4, dark),
        (1.9, 0.38, deck), (1.92, 0.0, deck)], n=8)
    for k in range(8):
        on_wall(model, along(fr, 0, 0, 45 * k), "s", 0.36, (0.0,), 0.24, 1.75,
                1.84, amber if k == 7 else (84, 92, 108), 0.004)
        on_wall(model, along(fr, 0, 0, 45 * k), "s", 0.355, (0.0,), 0.28, 1.7,
                1.72, (228, 228, 232), 0.004)
    f = viewer(fr)
    white, red = (300, 300, 300), (330, 10, 10)
    lathe(model, f, 0.12, 0.0, [
        (1.92, 0.012, white), (2.02, 0.012, red), (2.02, 0.03, red),
        (2.41, 0.028, white), (2.92, 0.024, red), (2.98, 0.016, red)], n=8)
    for s, p, z, r, way in ((0.13, -0.12, 2.06, 0.1, (0.6, -0.5, 0.3)),
                            (0.13, 0.11, 2.06, 0.1, (0.6, 0.6, 0.3)),
                            (-0.1, -0.09, 2.1, 0.085, (-0.5, -0.5, 0.4)),
                            (-0.1, 0.07, 2.1, 0.085, (-0.5, 0.5, 0.4)),
                            (0.15, 0.05, 2.5, 0.09, (0.8, 0.4, 0.2))):
        n = np.subtract(f.world(*way), f.world(0, 0, 0))
        dish(model, np.array(f.world(s, p, z)), unit(n), r, 0.04,
             (262, 262, 268))
    grey = (150, 146, 146)
    for s0, s1, p0, p1, h in ((0.2, 0.42, -0.4, -0.15, 0.21),
                              (0.16, 0.5, -0.15, 0.2, 0.27)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, h, grey,
                  side_shader=windows(fr, grey, (52, 72, 116), (110, 108, 112),
                                      t=0.13, z=0.24, w=0.5, h=0.6))
        add_block(model, fr, s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015, h,
                  h + 0.025, look.roof((164, 158, 150)))
    pine(model, fr, -0.41, -0.11, 0.98, 0.21, look, (104, 124, 20),
         foot=0.03)
    broadleaf(model, fr, 0.42, 0.36, 0.6, 0.23, look, (44, 104, 48))
    motorcar(model, fr, -0.14, -0.52, (214, 214, 214), a=90, kind="estate",
             hood=(176, 178, 182))


def tv_tower_1(model, fr, look):
    """A concrete shaft cast in rings, a pod on a black cone, small dishes
    on its rim and roof, a stack of aerial decks and a mast."""
    concrete, steel = (302, 297, 274), (146, 146, 148)
    pod, cap = (232, 230, 220), look.roof((200, 199, 189))
    black, copper = (44, 44, 46), (166, 102, 44)
    f = viewer(fr, 0.113, -0.113)       # it stands before the middle
    base = np.array(concrete, float)

    def cast(wx, wy, sx, sy, wz):
        """A lip of shadow under every ring of the shaft."""
        k = np.where(wz / 0.11 % 1.0 < 0.3, 0.91, 1.0)
        return base * k[:, None], np.ones(len(wx), bool)
    cast.wants_z = True
    lathe(model, f, 0.0, 0.0, [
        (0.0, 0.235, concrete), (3.739, 0.125, concrete)], n=28,
        side_shader=cast)
    lathe(model, f, 0.0, 0.0, [
        (3.739, 0.18, steel), (3.795, 0.18, concrete),
        (3.795, 0.125, concrete), (3.955, 0.125, black), (4.545, 0.642, pod),
        (4.614, 0.65, copper), (4.614, 0.58, copper), (4.693, 0.58, cap),
        (4.898, 0.14, steel), (5.716, 0.1, steel), (5.716, 0.055, concrete),
        (7.05, 0.035, RED)], n=28)
    for z in np.linspace(4.955, 5.682, 6):
        add_frustum(model, f, 0.0, 0.0, 0.17, 0.21, z, z + 0.05, steel, n=20)
    lathe(model, f, 0.0, 0.0, [
        (7.05 + 0.114 * k, 0.03, (300, 300, 300) if k % 2 else
         (330, 20, 20)) for k in range(6)], n=6)
    # `(degrees to the right, out, up, across)` of each dish.
    for a, r, z, size in ((-40, 0.6, 4.68, 0.05), (-20, 0.62, 4.68, 0.05),
                          (-6, 0.62, 4.68, 0.05), (16, 0.62, 4.68, 0.05),
                          (30, 0.5, 4.78, 0.07), (2, 0.42, 4.8, 0.065),
                          (-85, 0.46, 4.82, 0.06), (-115, 0.5, 4.78, 0.05),
                          (-70, 0.17, 5.13, 0.045),
                          (60, 0.17, 5.42, 0.045)):
        g = along(f, 0.0, 0.0, a)
        way = np.subtract(g.world(1.0, 0.0, 0.25), g.world(0.0, 0.0, 0.0))
        dish(model, np.array(g.world(r, 0.0, z)), unit(way), size, 0.02,
             (262, 262, 268))


def radio_tower(model, fr, look):
    """A mast in red and white with drums of aerials, in a blue cage beside
    a brick bungalow, in a garden behind a white fence."""
    brick, black = (208, 146, 92), look.roof((44, 44, 46))
    paving = (164, 162, 164)
    paved(model, fr, look, (112, 134, 48), blotch=0.3, grain=0.24, zones=[
        (0.0, 0.26, -0.58, -0.16, paving), (-PLOT, -0.3, 0.42, PLOT, paving),
        (-PLOT, -0.5, -0.56, -0.38, COBBLE)])
    s0, s1, p0, p1, eave, ridge = -0.5, 0.0, -0.48, 0.34, 0.21, 0.38
    mid = (s0 + s1) / 2
    add_block(model, fr, s0, s1, p0, p1, 0.0, eave, brick,
              side_shader=masonry(fr, brick))
    # A gable at the near end, a hip at the far one.
    tiles = courses(along(fr, mid, 0, 90), black, course=0.03)
    a, b, z = 0.05, p0 - 0.03, eave - 0.02
    top, end = (mid, b, ridge), (mid, p1 - 0.2, ridge)
    low = [(s1 + a, b, z), (s1 + a, p1 + a, z), (s0 - a, p1 + a, z),
           (s0 - a, b, z)]
    for face in ((low[0], low[1], end, top), (low[1], low[2], end),
                 (low[2], low[3], top, end)):
        add_face(model, [fr.world(*q) for q in face], black, shader=tiles,
                 outward=fr.world(mid, 0, 0))
    white = (340, 340, 340)
    plate(model, fr, "p", p0, [(s0, eave), (s1, eave), (mid + 0.07, ridge
                                                        - 0.04),
                               (mid - 0.07, ridge - 0.04)], white, off=0.02)
    frame, glass = (132, 104, 82), (100, 112, 120)
    sashes(model, fr, "p", p0, (-0.4, -0.15), 0.15, 0.04, 0.15, cols=2,
           rows=1, frame=frame, glass=glass)
    sashes(model, fr, "s", s1, (-0.2, 0.05, 0.27), 0.15, 0.04, 0.15, cols=2,
           rows=1, frame=frame, glass=glass)
    sashes(model, fr, "back s", s0, (-0.18, 0.0), 0.15, 0.04, 0.15, cols=2,
           rows=1, frame=frame, glass=glass)
    dark = (74, 66, 54)         # the entrance cuts the corner
    on_wall(model, fr, "p", p0, (s1 - 0.05,), 0.1, 0.0, 0.2, dark, 0.01)
    on_wall(model, fr, "s", s1, (p0 + 0.05,), 0.1, 0.0, 0.2, dark, 0.01)
    add_block(model, fr, -0.3, -0.24, 0.12, 0.18, 0.3, 0.42, (206, 206, 206))

    s, p, red, cap = 0.11, -0.25, (330, 92, 88), (330, 24, 24)
    lathe(model, fr, s, p, [
        (0.0, 0.034, white), (0.7, 0.034, red), (1.18, 0.032, white),
        (1.72, 0.032, red), (2.11, 0.03, white), (2.58, 0.028, cap),
        (2.6, 0.02, cap)], n=8)
    for z in (0.69, 1.17, 1.56, 1.71, 2.07, 2.56):
        add_frustum(model, fr, s, p, 0.042, 0.042, z, z + 0.012, cap, n=8)
    for z in (1.63, 2.21):
        for k in range(4):
            f = along(fr, s, p, 90 * k + 30)
            n = unit(np.subtract(f.world(1, 0, 0), f.world(0, 0, 0)))
            add_beam(model, f.world(0, 0, z), f.world(0.09, 0, z), 0.04,
                     (240, 240, 240))
            dish(model, np.array(f.world(0.1, 0, z)), n, 0.045, 0.025,
                 (290, 290, 290))
            add_beam(model, f.world(0.09, 0, z), f.world(0.11, 0, z), 0.018,
                     (70, 70, 72))
    cage = [(0.0, -0.33), (0.2, -0.33), (0.2, -0.1), (0.0, -0.1)]
    palings(model, fr, cage, 0.0, 0.14, (98, 140, 214), pitch=0.05,
            rails=(1.0, 0.5), closed=True)
    # The hoarding behind the house: sky, a wood and a red car.
    add_block(model, fr, -0.54, -0.52, 0.1, 0.32, 0.12, 0.32, (90, 190, 250))
    for at, w, z0, z1, colour in (
            (0.25, 0.12, 0.2, 0.3, (240, 250, 250)),
            (0.16, 0.12, 0.13, 0.22, (30, 110, 60)),
            (0.24, 0.12, 0.13, 0.2, (240, 50, 70))):
        on_wall(model, fr, "back s", -0.54, (at,), w, z0, z1, colour)
    for q in (0.1, 0.32):
        limb(model, fr, [(-0.53, q, 0.0), (-0.53, q, 0.34)], 0.022,
             (170, 170, 172))
    broadleaf(model, fr, 0.41, 0.4, 0.61, 0.24, look, (40, 84, 42))
    cypress(model, fr, 0.52, -0.5, 0.075, 0.5, look)
    cypress(model, fr, 0.52, -0.25, 0.075, 0.42, look)
    fence_round(model, plot_corners(fr, PLOT, PLOT, 0.02), white, h=0.09,
                post_every=0.045)


def radar(model, fr, look):
    """A great dish on a turning head over a round steel foot, in a garden
    behind a brick wall."""
    brick, steel = (196, 88, 54), (150, 170, 196)
    paved(model, fr, look, COBBLE, **SETTS, zones=[
        (-0.56, 0.56, -0.56, 0.56, (98, 110, 58)),
        (0.56, PLOT, 0.0, PLOT, (124, 124, 160)),
        (-0.2, 0.5, -0.32, 0.48, (112, 130, 54))])
    coat = masonry(fr, brick)
    for e in ((-0.2, 0.51, -0.34, -0.3), (0.47, 0.51, -0.3, 0.48),
              (-0.2, 0.51, 0.44, 0.48), (-0.2, -0.16, -0.3, 0.48)):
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
    limb(model, f, [(-0.2, -0.05, 0.75), (-0.08, 0.1, 0.95)], 0.2, dark)
    n = unit(np.subtract(f.world(0.55, 0.5, 0.67), f.world(0, 0, 0)))
    c = np.array(f.world(0.08, 0.26, 1.06))
    dish(model, c, n, 0.58, 0.18, (252, 252, 284))
    hub, rust = tuple(c + 0.36 * n), (58, 32, 30)
    u = unit(np.cross((0.0, 0.0, 1.0), n))
    v = np.cross(n, u)
    for a in (0.4, 1.9, 3.4, 5.0):
        rim = c + 0.48 * (math.cos(a) * u + math.sin(a) * v) - 0.04 * n
        add_beam(model, tuple(rim), hub, 0.022, rust)
    add_beam(model, tuple(c + 0.24 * n), tuple(c + 0.42 * n), 0.17, rust)
    for s, p, r, colour in ((-0.48, -0.36, 0.2, (84, 92, 62)),
                            (-0.3, -0.45, 0.15, (92, 98, 66)),
                            (-0.48, -0.1, 0.15, (76, 86, 56)),
                            (0.22, 0.38, 0.16, (24, 58, 40))):
        shrub(model, fr, s, p, r, colour=colour, snow=look.snow)
    bloom = flowers(look.lawn((70, 104, 26)), (230, 10, 10), share=0.6)
    for s0, s1, p0, p1 in ((0.38, 0.46, -0.26, 0.26), (0.24, 0.38, 0.02, 0.2)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, 0.07, LAWN,
                  top_shader=bloom, side_shader=bloom)
    steps(model, along(fr, 0.3, -0.34, -90), 0.0, 0.14, -0.05, 0.05, 0.15,
          (160, 92, 70))


def futuristic(model, fr, look):
    """A shaft of three tapering fins under a round restaurant with two
    decks of windows, lifts in the grooves between the fins, a railing
    round the square."""
    concrete, teal = (277, 272, 258), (118, 198, 188)
    tan, line = (250, 226, 204), (124, 110, 100)
    paved(model, fr, look, (166, 164, 166))

    def star(k):
        return [(k * r * math.cos(math.radians(a)),
                 k * r * math.sin(math.radians(a)))
                for fin, reach in ((323, 0.48), (83, 0.31), (203, 0.4))
                for a, r in ((fin - 13, reach), (fin + 13, reach),
                             (fin + 60, 0.11))]
    add_solid(model, [fr.world(s, p, 0.0) for s, p in star(1.0)],
              [fr.world(s, p, 2.85) for s, p in star(0.45)], concrete)
    f, steel, gold = viewer(fr), (128, 126, 126), (246, 190, 20)
    for p in (-0.095, -0.055):
        limb(model, f, [(0.19, p, 0.0), (0.1, p, 2.8)], 0.016, steel)
    for s, p, z in ((0.19, -0.075, 0.47), (0.1, 0.16, 0.0)):
        lathe(model, f, s, p, [(z, 0.04, gold), (z + 0.04, 0.04, (64, 74, 84)),
                               (z + 0.09, 0.04, gold), (z + 0.13, 0.03, gold)],
              n=10)

    glass, lit = (np.array(c, float) for c in ((40, 48, 46), (84, 98, 108)))

    def panes(wx, wy, sx, sy):
        s, p = f.local(wx, wy)
        m = np.arctan2(p, s) / (2 * math.pi) * 44 % 1.0 < 0.5
        return np.where(m[:, None], lit, glass), np.ones(len(wx), bool)
    rings = [(2.8, 0.21, tan), (2.9, 0.345, tan), (2.93, 0.355, None),
             (2.97, 0.36, tan), (3.01, 0.37, None), (3.055, 0.38, tan),
             (3.12, 0.395, line), (3.135, 0.4, tan), (3.19, 0.415, line),
             (3.205, 0.42, tan), (3.24, 0.43, look.roof(teal)),
             (3.27, 0.12, teal), (3.44, 0.12, teal)]
    for low, high in zip(rings, rings[1:]):
        lathe(model, f, 0.0, 0.0, [low if low[2] else (*low[:2], lit), high],
              n=28, **({} if low[2] else {"side_shader": panes}))
    add_frustum(model, f, 0.0, 0.0, 0.095, 0.095, 3.44, 3.445, (190, 152, 136),
                n=20)
    add_beam(model, fr.world(0, 0, 3.4), fr.world(0, 0, 3.8), 0.025, tan)
    add_beam(model, fr.world(0, 0, 3.8), fr.world(0, 0, 3.84), 0.025, RED)

    edge = PLOT - 0.02
    palings(model, fr, [(a * edge, b * edge) for a, b in CORNERS], 0.0, 0.08,
            (190, 280, 268), pitch=0.09, w=0.18, closed=True)


def windmill(model, fr, look):
    """A white tower mill, its sails square to the camera."""
    white, wood = (240, 230, 200), (78, 36, 26)
    fr = along(fr, 0.02, 0.02)
    lathe(model, fr, 0, 0, [
        (0.0, 0.27, (58, 44, 38)), (0.1, 0.285, white), (0.24, 0.255, white),
        (0.42, 0.205, white), (0.6, 0.18, wood)], n=18)
    cap = (176, 100, 80)
    lathe(model, fr, 0, 0, [
        (0.59, 0.19, cap), (0.72, 0.19, cap), (0.82, 0.17, cap),
        (0.9, 0.12, cap), (0.95, 0.04, cap), (0.96, 0.0, cap)], n=16)
    f, hub = viewer(fr, -0.01, -0.005), 0.83
    limb(model, f, [(0.1, 0.0, hub), (0.33, 0.0, hub)], 0.05, wood)
    cloth, lath = np.array((330, 318, 280), float), \
        np.array((236, 206, 172), float)

    def lattice(wx, wy, sx, sy):
        """Canvas behind laths, one pixel to two of the cloth."""
        thin = (sx % 3 == 0) | (sy % 3 == 0)
        rgb = np.where(thin[:, None], lath, cloth)
        rgb[(sx % 3 == 0) & (sy % 3 == 0)] *= 0.55
        return rgb, np.ones(len(sx), bool)
    for k in range(4):
        # Along the arm and to its trailing side, on the plane s = 0.31.
        (a, b), (c, d) = ((1, 0), (0, 1), (-1, 0), (0, -1))[k], \
            ((0, 1), (-1, 0), (0, -1), (1, 0))[k]

        def on_sail(q, w, s=0.31):
            return f.world(s, q * a + w * c, hub + q * b + w * d)
        for w0, w1, colour, s in ((-0.075, -0.005, (178, 98, 46), 0.31),
                                  (-0.035, 0.012, wood, 0.315)):
            add_face(model, [on_sail(q, w, s) for q, w in
                             ((0.0, w0), (0.8, w0), (0.8, w1), (0.0, w1))],
                     colour, outward=f.world(0, 0, hub),
                     shader=speckle_shader(colour))
            add_face(model, [on_sail(q, w, 0.29) for q, w in
                             ((0.0, w0), (0.8, w0), (0.8, w1), (0.0, w1))],
                     colour, outward=f.world(1, 0, hub))
        ring = ((0.15, 0.01), (0.8, 0.01), (0.8, 0.16), (0.15, 0.16))
        for away in (0, 1):
            add_face(model, [on_sail(*q) for q in ring], WHITE,
                     outward=f.world(away, 0, hub), shader=lattice)
    on_wall(model, along(f, 0, 0, -40), "s", 0.255, (0.0,), 0.05, 0.12, 0.22,
            (226, 190, 60), 0.0)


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
