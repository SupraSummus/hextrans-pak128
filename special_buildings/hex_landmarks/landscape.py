"""The landmarks of `special_buildings/landscape`: towers, lighthouses,
a mill, a pagoda, country houses."""
from __future__ import annotations

import math
from functools import partial

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.plot import (
    COBBLE, CORNERS, LAWN, PLOT, RED, SETTS, SLATE, SQUARE_RING, WHITE, arches,
    bays, fence, gabled, lathe, limb, on_wall, palings, paved, plate, pyramid,
    railing, sashes, shrunk, slab, spire, viewer)
from tools.threed.props import (
    along, cypress, fir, hedge, lantern, leafy, lean_to, motorcar, shade,
    shrub)
from tools.threed.hex_synth import hash_noise01
from tools.threed.panes import SomeLit
from tools.threed.render import unit
from tools.threed.sights import arch_door, cross, dormer, rock, steps
from tools.threed.snow import summer_only
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_roof, add_solid, add_spheroid,
    ngon)
from tools.threed.shaders import speckle_shader
from tools.threed.special_colours import (
    LAMP_RED, LAMP_WHITE, WINDOW, WINDOW_GREY)
from tools.threed.textures import (
    courses, flowers, masonry, render_coat, roofing, sheeting, weathered,
    windows, yard)
from tools.threed.trees import MOUND, SKIRTS, tree

from .parts import clipped, flame

FIR = (48, 66, 44)
YARD_CYPRESS = ((86, 172, 14), (6, 84, 6))


def secession_chapel(model, fr):
    """A yellow chapel under a rounded roof that slopes down over its far
    end: a round-headed front above its steps, a square belfry with a dome
    on the ridge, a crucifix and firs."""
    wall, pale = (236, 208, 144), (258, 236, 186)
    ochre, red = (206, 172, 112), (150, 54, 50)
    teal = (104, 136, 142)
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
    dark, glass = (56, 52, 50), SomeLit(0.12, (118, 136, 158))
    plate(model, fr, "p", p0, [(mid + 0.05 * a, 0.8 + 0.075 * b) for a, b in
                               ngon(0, 0, 1.0, 8)], dark, off=0.024)
    for side, c, q0, q1 in (("s", s1, p0, 0.2), ("p", p0, s1 - 0.08, s1),
                            ("p", p0, s0, s0 + 0.04)):
        on_wall(model, fr, side, c, ((q0 + q1) / 2,), q1 - q0, 0.13, 0.16, red)
    for p in (-0.16, 0.07):
        for a, b, inward in bays("s", s1, (p,), 0.13):
            arch_door(model, fr, a, b, inward, 0.68, (92, 84, 78), ochre)
        for k in range(7):      # a candle shines through a pane or two
            on_wall(model, fr, "s", s1, (p - 0.032, p + 0.032), 0.045,
                    0.28 + 0.05 * k, 0.318 + 0.05 * k, glass, 0.016)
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
    add_block(model, fr, mid - w, mid + w, p - w, p + w, 0.86, 1.26, wall)
    for side, c, at in (("s", mid + w, p), ("p", p - w, mid)):
        arches(model, fr, side, c, (at - 0.045, at + 0.045), 0.05, 1.22,
               (86, 76, 74), pale)
    pyramid(model, fr, mid, p, ((1.24, 0.112), (1.32, 0.1), (1.4, 0.075),
                                (1.45, 0.045), (1.48, 0.0)), teal,
            side_shader=courses(fr, teal))
    limb(model, fr, [(mid, p, 1.45), (mid, p, 1.53)], 0.03, (178, 146, 84))
    fir(model, fr, -0.35, 0.1, 1.26, r=0.195, colour=FIR, foot=0.5)
    fir(model, fr, 0.3, 0.4, 1.17, r=0.182, colour=FIR, foot=0.47)
    wood, flesh = (84, 60, 42), (226, 176, 104)
    f = viewer(fr, -0.37, -0.37)
    limb(model, f, [(0, 0, 0), (0, 0, 0.6)], 0.028, wood)
    limb(model, f, [(0, -0.09, 0.52), (0, 0.09, 0.44)], 0.024, wood)
    limb(model, f, [(0.02, -0.02, 0.2), (0.02, -0.01, 0.36),
                    (0.02, 0.0, 0.48)], 0.032, flesh)
    palings(model, fr, [(0.4, -0.35), (0.46, 0.42), (0.22, 0.45)], 0.0, 0.16,
            (44, 88, 100), rails=())
    for s, p in ((-0.165, -0.515), (0.28, -0.47)):
        cypress(model, fr, s, p, 0.15, r=0.05, colour=(52, 74, 46))
    slab(model, fr, (0.38, 0.5, 0.36, 0.55), (118, 136, 140))
    slab(model, fr, (-0.1, 0.2, -0.68, -0.52), (118, 136, 140))


def wooden_church(model, fr):
    """A log hall under shingles, an open porch and a belfry before it."""
    wood, roof = (176, 112, 58), (168, 136, 128)
    paved(model, fr, COBBLE, **SETTS, zones=[
        (-0.57, 0.57, -0.57, 0.57, (84, 134, 40))])
    logs = masonry(fr, (204, 138, 80), h=0.045, w=3.0, vary=0.1, joint=0.72)
    lines, shingles = 0.3, partial(roofing, course=0.04, tab=0.026, vary=0.3)
    gabled(model, fr, -0.26, 0.38, -0.2, 0.41, 0.46, 0.69, wood, roof,
           ridge_on="p", coat=logs, over=0.055, tiles=shingles)
    sashes(model, fr, "s", 0.38, (-0.11, 0.05, 0.2), 0.065, 0.18, 0.17,
           cols=1, rows=2, frame=(96, 62, 40), glass=(120, 136, 150))
    # The porch: a lit floor and back wall behind its posts.
    glow = (252, 220, 164)
    add_block(model, fr, -0.32, 0.19, -0.44, -0.2, 0.0, 0.03, glow)
    on_wall(model, fr, "p", -0.2, (-0.06,), 0.5, 0.0, 0.4, glow, 0.01)
    on_wall(model, fr, "p", -0.2, (-0.06,), 0.12, 0.03, 0.24, (120, 72, 38),
            0.02)
    for p in (-0.43, -0.22):
        for s in (-0.31, -0.18, 0.05, 0.18)[:4 if p < -0.3 else 1]:
            limb(model, fr, [(s, p, 0.0), (s, p, 0.29)], 0.034, wood)
    limb(model, fr, [(0.18, -0.22, 0.0), (0.18, -0.22, 0.29)], 0.034, wood)
    gabled(model, fr, -0.32, 0.19, -0.44, -0.18, 0.28, 0.45, wood, roof,
           ridge_on="p", z0=0.25, tiles=shingles)
    for side in (-1, 1):
        limb(model, fr, [(-0.065 + side * 0.28, -0.48, 0.27),
                         (-0.065, -0.48, 0.47)], 0.03, (214, 158, 76))
    w, s, p = 0.075, -0.13, -0.26
    light = (236, 168, 82)
    add_block(model, fr, s - w, s + w, p - w, p + w, 0.3, 0.66, light,
              side_shader=sheeting(fr, light, pitch=0.075, depth=0.35))
    for side, at, c in (("s", p, s + w), ("p", s, p - w)):
        on_wall(model, fr, side, c, (at,), 0.045, 0.5, 0.62, (92, 84, 88))
    pyramid(model, fr, s, p, ((0.65, 0.115), (0.77, 0.0)), roof,
            side_shader=courses(fr, roof, depth=lines))
    dark = (34, 52, 28)
    fir(model, fr, -0.4, -0.43, 0.73, r=0.195, colour=dark, foot=0.03)
    fir(model, fr, 0.445, -0.425, 0.73, r=0.182, colour=dark, foot=0.03)
    for s, p, r in ((0.5, -0.09, 0.1), (0.5, 0.29, 0.1), (0.47, 0.36, 0.08)):
        add_spheroid(model, fr, s, p, 0.02, r, (226, 214, 190),
                     rings=4, n=8, rise=0.4, dome=True)
    tree_bed = flowers((74, 110, 36), (226, 20, 20), (240, 190, 40),
                       share=0.55)
    add_block(model, fr, 0.42, 0.55, 0.0, 0.2, 0.0, 0.07, LAWN,
              top_shader=tree_bed, side_shader=tree_bed)
    shrub(model, fr, 0.46, 0.46, 0.12, colour=(56, 112, 24))
    for s, p in ((-0.37, -0.46), (0.02, -0.55)):
        lantern(model, fr, s, p, 0.13)


def checked(base):
    """Small tiles, every other one lighter."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        k = np.where((sx + sy // 2) % 3 < 1, 1.25, 0.92)
        return base * k[:, None], np.ones(len(wx), bool)
    return shader


def half_bridge(model, f, s0, s1, w, h, red):
    """The way down from a door at `s0`, `h` high, to the ground at `s1`:
    half an arch of pale setts, `2 w` wide, between `red` rails."""
    pale, side = (186, 184, 128), (190, 146, 106)
    arc = [(s0 + (s1 - s0) * math.sin(a), h * math.cos(a))
           for a in (math.pi / 16 * k for k in range(9))]
    setts = yard(f, pale, setts=0.03, grain=0.5)
    for (a, za), (b, zb) in zip(arc, arc[1:]):
        add_face(model, [f.world(a, -w, za), f.world(b, -w, zb),
                         f.world(b, w, zb), f.world(a, w, za)], pale,
                 outward=f.world(s0, 0, 0), shader=setts)
    for wall, q in (("p", -w), ("back p", w)):
        plate(model, f, wall, q, [(s0, 0.0), *reversed(arc)], side, off=0.0,
              shader=speckle_shader(side))
        limb(model, f, [(s, q, up + 0.055) for s, up in arc[::2]], 0.01, red)
        for s, up in arc[::2]:
            limb(model, f, [(s, q, up), (s, q, up + 0.055)], 0.012, red)


def pagoda(model, fr):
    """Five storeys, each under a wide roof with lifted corners, on a
    stone base with half a bridge to each door."""
    tiles, wood = (74, 53, 29), (110, 46, 36)
    lattice, stone = (204, 190, 160), (178, 156, 116)
    paved(model, fr, (92, 118, 46), blotch=0.6, grain=0.3)
    add_block(model, fr, -0.29, 0.29, -0.29, 0.29, 0.0, 0.09, stone,
              side_shader=masonry(fr, stone))
    for a in (0, 90, 180, 270):
        f = along(fr, 0, 0, a)
        half_bridge(model, f, 0.27, 0.48, 0.085, 0.14, (112, 36, 30))
        slab(model, f, (0.47, 0.6, -0.085, 0.085), (178, 162, 134))
    shingled = checked(tiles)
    z = 0.09
    # Half widths of the walls and the eaves, and the heights of these.
    storeys = ((0.23, 0.325, 0.27), (0.2, 0.285, 0.47), (0.17, 0.25, 0.64),
               (0.145, 0.225, 0.82), (0.11, 0.176, 1.02))
    for k, (w, e, eave) in enumerate(storeys):
        add_block(model, fr, -w, w, -w, w, z, eave + 0.02, lattice,
                  side_shader=windows(fr, wood, SomeLit(0.4, lattice), wood,
                                      t=0.07, z=0.09, z0=z, w=0.55, h=0.6))
        add_block(model, fr, -w - 0.02, w + 0.02, -w - 0.02, w + 0.02, z,
                  z + 0.025, (120, 44, 34))
        inner = storeys[k + 1][0] if k < 4 else 0.012
        rise = 0.065 if k < 4 else 0.24
        ring = []
        for (a, b), (c, d) in zip(CORNERS, CORNERS[1:] + CORNERS[:1]):
            # The middle of an eave hangs, its corners curl up and out.
            ring += [((a * e * 1.05, b * e * 1.05, eave + 0.035),
                      (a * inner, b * inner, eave + rise)),
                     (((a + c) / 2 * e, (b + d) / 2 * e, eave - 0.02),
                      ((a + c) / 2 * inner, (b + d) / 2 * inner, eave + rise))]
        for (a0, a1), (b0, b1) in zip(ring, ring[1:] + ring[:1]):
            # Hollow: halfway in, less than half of the rise.
            half = [(*(0.42 * u + 0.58 * v for u, v in zip(x[:2], y)),
                     eave + 0.35 * rise) for x, y in ((a0, a1), (b0, b1))]
            for quad in ((a0, b0, half[1], half[0]),
                         (half[0], half[1], b1, a1)):
                add_face(model, [fr.world(*q) for q in quad], tiles,
                         outward=fr.world(0, 0, eave - 1.0),
                         shader=shingled)
            add_face(model,
                     [fr.world(*q) for q in (a0, b0, (*b0[:2], b0[2] - 0.02),
                                                    (*a0[:2], a0[2] - 0.02))],
                     shade(tiles, 0.55), outward=fr.world(0, 0, eave))
        z = eave + rise - 0.01
    limb(model, fr, [(0, 0, 1.26), (0, 0, 1.5)], 0.014, (120, 24, 26))
    for k in range(6):
        add_frustum(model, fr, 0, 0, 0.025, 0.025, 1.3 + 0.03 * k,
                    1.315 + 0.03 * k, (150, 28, 30), n=6)
    bark = (170, 110, 80)
    for s, p, h in ((0.49, -0.455, 0.32), (0.47, 0.53, 0.32)):
        # The crooked pines.
        v = viewer(fr, s, p)
        limb(model, v, [(0.0, 0.03, 0.0), (0.0, -0.05, 0.07),
                        (0.0, -0.03, 0.15), (0.0, 0.03, 0.2)], 0.022, bark)
        tree(model, fr, s, p, h, 0.17, (54, 96, 50), MOUND, foot=0.45,
             evergreen=True, airy=True)
    rock(model, fr, -0.41, 0.49, 0.08, 0.09, (150, 150, 148))


def manor(model, fr):
    """A tower house: a high gabled block with chimneys, a bartizan and
    oriels, a tall watch-tower beside it, a garden before them."""
    stone, red = (188, 156, 106), (168, 40, 42)
    trim, dark = (122, 62, 44), (92, 70, 52)
    coat = masonry(fr, stone, h=0.045, w=0.09, vary=0.14)
    paved(model, fr, (90, 98, 52), zones=[
        (0.5, PLOT, -PLOT, PLOT, COBBLE), (-0.1, 0.5, -PLOT, -0.35,
                                           (110, 110, 134))])
    s, p, w = -0.34, -0.13, 0.137
    add_block(model, fr, s - w, s + w, p - w, p + w, 0.0, 1.36, stone,
              side_shader=coat)
    add_block(model, fr, s - w - 0.03, s + w + 0.03, p - w - 0.03,
              p + w + 0.03, 1.36, 1.6, (164, 98, 70),
              side_shader=windows(fr, (164, 98, 70), WINDOW,
                                  (150, 90, 64), t=0.055, z=0.24, z0=1.36,
                                  w=0.45, h=0.4, sill=0.5))
    spire(model, fr, s, p, 1.6, w + 0.045, 0.2, red)
    add_block(model, fr, s - 0.075, s + 0.075, p - 0.075, p + 0.075, 1.6, 1.74,
              (196, 160, 130))
    spire(model, fr, s, p, 1.74, 0.09, 0.16, red)
    limb(model, fr, [(s, p, 1.86), (s, p, 2.18)], 0.018, (30, 26, 26))

    s0, s1, p0, p1 = -0.05, 0.5, -0.2, 0.54
    gabled(model, fr, s0, s1, p0, p1, 0.98, 1.28, stone, red, coat=coat,
           over=0.02)
    for a in (s0, s1):          # the gables stand over the roof
        for side in (-1, 1):
            limb(model, fr, [(a, 0.17 + side * 0.38, 0.98), (a, 0.17, 1.32)],
                 0.045, stone)
    for a, b, top in ((s1 - 0.12, 0.2, 1.6), (s0 + 0.04, 0.08, 1.5),
                      (s1 - 0.04, 0.36, 1.36)):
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
                    WINDOW, 0.012)
    on_wall(model, fr, "p", p0, (0.12,), 0.07, 0.0, 0.17, (170, 108, 40))
    f = along(fr, 0.0, 0.0, -90)
    for a, b, z in ((0.1, -0.12, 0.98), (0.3, -0.14, 0.96)):
        dormer(model, fr, a, b, z, -90, stone, red, h=0.12)
    for a, b, r, z0, z1, top, c in (
            (s1 + 0.02, p1 + 0.02, 0.085, 0.8, 1.06, 1.34, stone),
            (0.36, p0, 0.065, 0.72, 0.9, 1.04, (150, 34, 32)),
            (-0.03, 0.3, 0.08, 0.8, 1.22, 1.46, (120, 34, 34))):
        lathe(model, fr, a, b, [(z0 - 0.08, 0.02, dark), (z0, r, c),
                                (z1, r, red), (z1, r * 1.2, red),
                                (top, 0.0, red)], n=10)
    on_wall(model, fr, "s", s1 + 0.105, (p1 + 0.02,), 0.05, 0.88, 0.98, trim)
    hedge(model, fr, -0.6, -0.12, -0.61, -0.53, 0.1, (132, 158, 34))
    hedge(model, fr, 0.12, 0.55, -0.61, -0.53, 0.1, (132, 158, 34))
    for a, b in ((-0.6, -0.1), (0.14, 0.55)):
        fence(model, fr, [(a, -0.48), (b, -0.48)], SLATE, h=0.13, step=0.07)
    for s, p, r, h, c in ((-0.45, -0.36, 0.13, 0.24, (34, 72, 34)),
                          (-0.17, -0.34, 0.14, 0.28, (40, 76, 30)),
                          (0.4, -0.32, 0.12, 0.16, (84, 26, 76))):
        tree(model, fr, s, p, h, r, c, MOUND, foot=0.0, evergreen=True)
    # One is in bloom.
    summer_only(tree)(model, fr, -0.17, -0.34, 0.28, 0.145, (220, 26, 26),
                      MOUND, foot=0.0, evergreen=True, airy=True)
    for s in (-0.16, 0.1):
        lantern(model, fr, s, -0.5, 0.2, light=LAMP_WHITE)


def abbey(model, fr):
    """A brick house with a timbered upper floor round two sides of a
    court, dormers in its roofs, two pointed towers behind."""
    brick, plaster = (178, 98, 78), (244, 182, 130)
    tiles, beam = (176, 92, 66), (82, 46, 38)
    stone, dull = (156, 122, 112), (126, 74, 60)
    paved(model, fr, (86, 116, 50), zones=[
        (0.52, PLOT, -PLOT, PLOT, COBBLE), (-PLOT, PLOT, -PLOT, -0.59,
                                            COBBLE)])

    tiled = partial(roofing, vary=0.3)

    def wing(s0, s1, p0, p1, ridge, ridge_on, hip=0.12):
        lower = windows(fr, masonry(fr, brick), (112, 122, 134), beam, t=0.16,
                        z=0.28, w=0.36, h=0.5)
        add_block(model, fr, s0, s1, p0, p1, 0.0, 0.28, brick,
                  side_shader=lower)
        upper = windows(fr, plaster, SomeLit(0.4, (232, 216, 130)), beam,
                        t=0.16, z=0.28, z0=0.3, w=0.36, h=0.56)
        gabled(model, fr, s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015, 0.56,
               ridge, plaster, tiles, ridge_on=ridge_on, coat=upper, z0=0.3,
               hip=hip, tiles=tiled)
        add_block(model, fr, s0 - 0.025, s1 + 0.025, p0 - 0.025, p1 + 0.025,
                  0.27, 0.31, beam)
    wing(-0.36, 0.45, -0.6, -0.2, 0.82, "s")
    wing(-0.02, 0.45, -0.4, 0.55, 0.96, "p", 0.36)
    add_block(model, fr, 0.44, 0.5, -0.02, 0.1, 0.0, 0.56, shade(brick, 0.7))
    steps(model, fr, 0.48, 0.58, -0.02, 0.1, 0.08, (150, 120, 100))
    for s in (-0.28, -0.05, 0.2):
        dormer(model, fr, s, -0.57, 0.62, -90, plaster, tiles, w=0.06, h=0.08)
    for p in (-0.3, 0.2, 0.4):
        dormer(model, fr, 0.41, p, 0.64, 0, plaster, tiles, w=0.06, h=0.08)
    for s, p, h, top, tip in ((-0.41, -0.37, 0.86, 1.2, 1.38),
                              (-0.22, 0.33, 1.0, 1.36, 1.56)):
        lathe(model, fr, s, p, [
            (0.0, 0.145, stone), (h - 0.2, 0.145, plaster),
            (h - 0.17, 0.145, stone), (h, 0.145, beam), (h, 0.16, beam),
            (h + 0.03, 0.16, dull), (h + 0.18, 0.105, dull),
            (top, 0.0, dull)], n=10)
        limb(model, fr, [(s, p, top - 0.03), (s, p, tip)], 0.018, (40, 28, 26))
    for s, p, h in ((-0.55, -0.42, 0.44), (-0.5, 0.1, 0.72),
                    (0.55, 0.45, 0.42)):
        tree(model, fr, s, p, h, 0.16, (74, 116, 30), airy=True)


def ruins(model, fr):
    """A tall gabled house still whole, the grey one beside it with its
    roof fallen in, and the walls of its yard."""
    brick, grey = (176, 80, 34), (134, 120, 106)
    tiles, wall = (184, 88, 80), (110, 62, 48)
    worn = (158, 104, 94)
    paved(model, fr, (86, 88, 54), blotch=0.5, zones=[
        (0.42, PLOT, -PLOT, PLOT, (176, 176, 168))])
    gabled(model, fr, -0.38, 0.48, 0.16, 0.48, 0.9, 1.14, brick, tiles,
           over=0.01, coat=masonry(fr, brick))
    yellow, teal = (214, 164, 62), (62, 120, 116)
    for side in (-1, 1):
        limb(model, fr, [(0.49, 0.32 + side * 0.16, 0.9),
                         (0.49, 0.32 + side * 0.07, 1.05),
                         (0.49, 0.32 + side * 0.05, 1.18), (0.49, 0.32, 1.22)],
             0.035, yellow)
    for z in (0.34, 0.54, 0.74):
        on_wall(model, fr, "s", 0.48, (0.24, 0.32, 0.4), 0.045, z, z + 0.13,
                teal)
    # Someone still lives behind the window by the steps.
    on_wall(model, fr, "s", 0.48, (0.25,), 0.09, 0.1, 0.2, WINDOW_GREY)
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
              [fr.world(0.48, p, z) for p, z in ((-0.12, 0.46), (0.16, 0.63))]
              + [fr.world(0.45, p, z) for p, z in ((0.16, 0.63),
                                                   (-0.12, 0.46))],
              grey)
    for z in (0.12, 0.38):
        on_wall(model, fr, "s", 0.48, (-0.04, 0.08), 0.06, z, z + 0.15,
                (74, 60, 50))
    add_roof(model, fr, -0.32, 0.16, -0.14, 0.16, 0.56, 0.66, 0.02, worn)
    add_roof(model, fr, 0.16, 0.5, 0.04, 0.16, 0.62, 0.66, 0.02, worn)
    for k in range(5):          # rafters over the hole
        limb(model, fr, [(0.2 + 0.06 * k, 0.1, 0.62),
                         (0.17 + 0.07 * k, -0.06,
                          0.5 - 0.03 * (k % 2))], 0.024,
             (122, 62, 36))
    coat = masonry(fr, wall)
    # The walls of the yard, no two stretches of a height.
    for a, b, heights in (
            ((-0.46, -0.54), (0.38, -0.54),
             (0.2, 0.1, 0.03, 0.03, 0.12, 0.17, 0.24, 0.2, 0.3)),
            ((0.38, -0.54), (0.38, -0.12), (0.3, 0.22, 0.24, 0.3, 0.27)),
            ((-0.44, -0.54), (-0.44, -0.12), (0.2, 0.12, 0.17, 0.24))):
        ds, dp = ((y - x) / len(heights) for x, y in zip(a, b))
        for k, h in enumerate(heights):
            s, p = a[0] + ds * k, a[1] + dp * k
            add_block(model, fr, s - 0.02 * (ds == 0),
                      s + ds + 0.02 * (ds == 0), p - 0.02 * (dp == 0),
                      p + dp + 0.02 * (dp == 0), 0.0, h, wall,
                      side_shader=coat)
    for s, p, q in ((-0.2, -0.47, 0.05), (-0.1, -0.52, 0.035),
                    (0.0, -0.44, 0.04), (0.2, -0.45, 0.045)):
        add_frustum(model, fr, s, p, q, q * 0.4, 0.0, q, (206, 200, 190), n=5)
    on_wall(model, fr, "s", 0.4, (-0.24,), 0.1, 0.0, 0.2, (74, 40, 30))
    for s, p, h, r in ((-0.36, -0.2, 0.58, 0.2), (0.08, -0.24, 0.42, 0.13),
                       (0.24, -0.2, 0.42, 0.12), (-0.1, -0.44, 0.32, 0.12)):
        leafy(model, fr, s, p, h, r=r, colour=(110, 132, 62))


def low_lighthouse(model, fr):
    """A stout white tower on a round blue house, a blue lantern in two
    stages on its gallery."""
    tan, navy, white = (230, 200, 126), (16, 48, 104), (226, 220, 210)
    lamp = (176, 16, 16)
    lathe(model, fr, 0, 0, [
        (0.0, 0.43, (190, 148, 104)), (0.04, 0.4, navy), (0.17, 0.4, tan),
        (0.17, 0.435, tan), (0.22, 0.435, tan),
        (0.25, 0.285, white),
        (0.9, 0.24, navy), (0.97, 0.305, tan), (1.0, 0.305, tan),
        (1.0, 0.16, navy), (1.2, 0.15, tan), (1.2, 0.165, tan),
        (1.23, 0.165, tan), (1.23, 0.1, navy), (1.31, 0.09, navy),
        (1.31, 0.08, (250, 240, 20)), (1.41, 0.08, lamp), (1.41, 0.088, lamp),
        (1.45, 0.08, lamp), (1.47, 0.0, lamp)], n=24)
    for r, z, h, c in ((0.435, 0.0, 0.17, (150, 108, 74)),
                       (0.305, 1.0, 0.14, navy), (0.17, 1.23, 0.12, navy)):
        railing(model, fr, 0, 0, r, z, h, c, n=16)
    f = viewer(fr)
    for a, z in ((-42, 0.3), (12, 0.5), (56, 0.36), (-75, 0.62)):
        g, r = along(f, 0, 0, a), 0.285 - 0.07 * (z - 0.25)
        on_wall(model, g, "s", r, (0.0,), 0.1, z, z + 0.17, navy, 0.0)
        on_wall(model, g, "s", r, (0.0,), 0.066, z + 0.025, z + 0.145,
                WINDOW, 0.008)
    for a in (-40, 40):
        on_wall(model, along(f, 0, 0, a), "s", 0.4, (0.0,), 0.05, 0.03, 0.15,
                (150, 90, 60))


def tall_lighthouse(model, fr):
    """A tower in red and white bands with a lantern off the middle of its
    gallery and three round oriels under it."""
    white, red = (268, 259, 244), (270, 18, 18)
    copper = (214, 134, 46)
    lathe(model, fr, 0, 0, [
        (0.0, 0.28, white), (0.33, 0.225, red), (0.68, 0.19, white),
        (0.94, 0.18, red), (1.24, 0.17, (190, 0, 0)), (1.26, 0.18, red),
        (1.52, 0.18, copper), (1.54, 0.24, copper), (1.58, 0.24, copper)],
        n=22)
    f = viewer(fr)
    on_wall(model, f, "s", 0.185, (-0.04,), 0.1, 1.3, 1.5, (150, 14, 14), 0.0)
    on_wall(model, f, "s", 0.185, (-0.04,), 0.07, 1.32, 1.46, WINDOW, 0.01)
    cap = (226, 16, 16)
    for s, p, r, z0, z1, top in ((0.02, -0.24, 0.065, 1.2, 1.56, None),
                                 (0.14, 0.15, 0.07, 1.2, 1.74, 0.085),
                                 (-0.2, 0.1, 0.065, 1.2, 1.56, None),
                                 (-0.02, -0.02, 0.095, 1.58, 1.82, 0.115)):
        lathe(model, f, s, p, [(z0 - 0.08, 0.01, white), (z0, r, white),
                               (z1, r, white)], n=12)
        if top:
            lathe(model, f, s, p, [
                (z1, 0.8 * top, cap), (z1 + 0.03, top, cap),
                (z1 + 0.08, top, cap), (z1 + 0.13, top * 0.6, cap),
                (z1 + 0.14, 0.015, cap), (z1 + 0.18, 0.015, cap)], n=14)
    on_wall(model, along(f, 0.14, 0.15, 0), "s", 0.07, (0.0,), 0.09, 1.6,
            1.7, LAMP_WHITE, 0.0)
    railing(model, f, 0, 0, 0.235, 1.58, 0.12, (60, 54, 50), n=16)


def dish(model, c, n, r, depth, colour, **kw):
    """A bowl `r` wide about the world point `c`, open towards the unit
    vector `n`, its inside painted by `kw` as by `add_face`."""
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
            add_face(model, quad, colour, outward=tuple(c - 9 * n), **kw)
            back = [tuple(np.array(q) - 0.02 * n) for q in quad]
            add_face(model, back, shade(colour, 0.6), outward=tuple(c + 9 * n))


def tv_tower_0(model, fr):
    """A concrete shaft under an eight-sided restaurant with dishes and a
    mast on its roof; at the foot its offices, trees and a jeep."""
    shaft, deck = (188, 190, 190), (134, 112, 118)
    fr = along(fr, 0.035, 0.035)
    dark, amber = (88, 88, 94), (170, 122, 34)
    lathe(model, fr, 0, 0, [(0.0, 0.13, shaft), (1.52, 0.12, dark),
                            (1.58, 0.2, dark), (1.68, 0.33, dark)], n=20,
          side_shader=render_coat(fr, shaft))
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
        (1.92, 0.01, white), (2.02, 0.01, red), (2.02, 0.022, red),
        (2.41, 0.022, white), (2.92, 0.018, red), (2.98, 0.016, red)], n=8)
    for s, p, z, r, way in ((0.13, -0.12, 2.06, 0.1, (0.6, -0.5, 0.3)),
                            (0.13, 0.11, 2.06, 0.1, (0.6, 0.6, 0.3)),
                            (-0.1, -0.09, 2.1, 0.085, (-0.5, -0.5, 0.4)),
                            (-0.1, 0.07, 2.1, 0.085, (-0.5, 0.5, 0.4)),
                            (0.15, 0.05, 2.5, 0.09, (0.8, 0.4, 0.2))):
        n = np.subtract(f.world(*way), f.world(0, 0, 0))
        dish(model, np.array(f.world(s, p, z)), unit(n), r, 0.04,
             (262, 262, 268))
    grey = (176, 170, 174)
    for s0, s1, p0, p1, h in ((0.2, 0.41, -0.4, -0.15, 0.18),
                              (0.16, 0.48, -0.15, 0.18, 0.24)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, h, grey,
                  side_shader=windows(fr, grey, SomeLit(0.5, (52, 72, 116)),
                                      (110, 108, 112), t=0.2, z=0.24, w=0.36,
                                      h=0.5))
        add_block(model, fr, s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015, h,
                  h + 0.025, (158, 156, 146),
                  top_shader=speckle_shader(
                      (158, 156, 146)))
    tree(model, fr, -0.4, -0.14, 1.02, 0.27, (84, 98, 12), SKIRTS, foot=0.07,
         evergreen=True, airy=True)
    fir(model, fr, -0.4, -0.14, 0.95, r=0.2, colour=(56, 68, 10))
    tree(model, fr, 0.4, 0.33, 0.6, 0.25, (32, 78, 28),
         airy=True)
    motorcar(model, fr, -0.2, -0.55, (214, 214, 214), a=90, kind="estate",
             hood=(176, 178, 182))


def tv_tower_1(model, fr):
    """A concrete shaft cast in rings, a pod on a black cone, small dishes
    on its rim and roof, a stack of aerial decks and a mast."""
    concrete, steel = (302, 297, 274), (146, 146, 148)
    pod, cap = (232, 230, 220), (200, 199, 189)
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


def radio_tower(model, fr):
    """A mast in red and white with drums of aerials, in a blue cage beside
    a brick bungalow, in a garden behind a white fence."""
    brick, black = (222, 150, 92), (38, 38, 40)
    paving = (164, 162, 164)
    paved(model, fr, (104, 140, 44), blotch=0.3, grain=0.24, zones=[
        (0.0, 0.26, -0.58, -0.16, paving), (-PLOT, -0.3, 0.42, PLOT, paving),
        (-PLOT, -0.5, -0.56, -0.38, COBBLE)])
    s0, s1, p0, p1, eave, ridge = -0.5, 0.0, -0.48, 0.34, 0.21, 0.41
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
                               (mid - 0.07, ridge - 0.04)], shade(white, 0.84),
          off=0.02)
    frame, glass = (150, 112, 84), WINDOW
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

    s, p, red, cap = 0.15, -0.27, (330, 92, 88), (330, 24, 24)
    lathe(model, fr, s, p, [
        (0.0, 0.022, white), (0.7, 0.022, red), (1.18, 0.022, white),
        (1.72, 0.022, red), (2.11, 0.022, white), (2.56, 0.022, cap),
        (2.58, 0.016, cap)], n=8)
    for z in (0.69, 1.17, 1.56, 1.71, 2.07, 2.56):
        add_frustum(model, fr, s, p, 0.028, 0.028, z, z + 0.012, LAMP_RED,
                    n=8)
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
    # The hoarding before its long side: sky, a wood and a red car.
    add_block(model, fr, -0.55, -0.53, 0.11, 0.33, 0.03, 0.22, (90, 190, 250))
    for at, w, z0, z1, colour in (
            (0.26, 0.12, 0.11, 0.19, (240, 250, 250)),
            (0.17, 0.12, 0.04, 0.13, (30, 110, 60)),
            (0.25, 0.12, 0.04, 0.1, (240, 50, 70))):
        on_wall(model, fr, "back s", -0.55, (at,), w, z0, z1, colour)
    for q in (0.11, 0.33):
        limb(model, fr, [(-0.54, q, 0.0), (-0.54, q, 0.24)], 0.018,
             (170, 170, 172))
    tree(model, fr, 0.41, 0.4, 0.61, 0.26, (34, 72, 26),
         airy=True)
    flame(model, fr, 0.52, -0.5, 0.068, 0.44, YARD_CYPRESS)
    flame(model, fr, 0.52, -0.25, 0.068, 0.44, YARD_CYPRESS)
    fence(model, fr, shrunk(SQUARE_RING, 0.02), (262, 262, 256), h=0.08,
          step=0.045, closed=True)


def radar(model, fr):
    """A great dish on a turning head over a round steel foot, in a garden
    behind a brick wall."""
    brick, steel = (196, 88, 54), (150, 170, 196)
    paved(model, fr, COBBLE, **SETTS, zones=[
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
    add_block(model, f, -0.2, 0.1, -0.2, 0.12, 0.46, 0.62, dark)
    add_block(model, f, -0.34, -0.08, -0.3, 0.0, 0.52, 0.9, dark,
              side_shader=weathered(dark, (44, 44, 50), size=0.08))
    for p in (-0.27, -0.03):    # its ribs
        limb(model, f, [(-0.07, p, 0.52), (-0.07, p, 0.9)], 0.03,
             shade(dark, 0.6))
    limb(model, f, [(-0.2, -0.05, 0.75), (-0.08, 0.1, 0.95)], 0.2, dark)
    n = unit(np.subtract(f.world(0.55, 0.5, 0.67), f.world(0, 0, 0)))
    c = np.array(f.world(0.08, 0.27, 1.06))
    pale = np.array((276, 276, 308), float)

    def bowl(wx, wy, sx, sy, wz):
        """Shade under the upper rim, the sky in the lower half."""
        up = np.clip((wz - c[2]) / 0.5, 0, 1)
        k = 0.88 - 0.62 * up
        return pale * k[:, None], np.ones(len(wx), bool)
    bowl.wants_z = True
    dish(model, c, n, 0.57, 0.18, (252, 252, 284), shader=bowl)
    hub, rust = tuple(c + 0.36 * n), (58, 32, 30)
    u = unit(np.cross((0.0, 0.0, 1.0), n))
    v = np.cross(n, u)
    for k in range(20):         # the dark edge
        a, b = (math.tau * q / 20 for q in (k, k + 1))
        add_beam(model, *(tuple(c + 0.575 * (math.cos(q) * u
                                             + math.sin(q) * v))
                          for q in (a, b)), 0.014, (70, 70, 84))
    for a, r in ((2.4, 0.5), (1.0, 0.4), (4.0, 0.5), (5.3, 0.42),
                 (5.8, 0.44)):
        rim = c + r * (math.cos(a) * u + math.sin(a) * v) - 0.06 * n
        add_beam(model, tuple(rim), hub, 0.022, rust)
    add_beam(model, tuple(c + 0.24 * n), tuple(c + 0.42 * n), 0.17, rust)
    for s, p, r, h in ((-0.4, -0.4, 0.27, 0.4), (-0.2, -0.46, 0.2, 0.3),
                       (-0.48, -0.14, 0.2, 0.34)):      # a thorny thicket
        for layer, leaf in enumerate(((60, 64, 38), (92, 92, 62))):
            tree(model, fr, s, p, h - 0.06 * (1 - layer),
                 r * (0.8 + 0.2 * layer), leaf, MOUND, foot=0.0, airy=True,
                 bark=(74, 66, 48))
    clipped(model, fr, 0.25, 0.41, 0.15, 0.32,
            ((14, 72, 44), (4, 30, 20)),
            ((0.0, 0.8), (0.2, 1.0), (0.5, 0.96), (0.8, 0.62), (1.0, 0.1)))
    bloom = flowers((70, 104, 26), (230, 10, 10),
                    share=0.6)
    for s0, s1, p0, p1 in ((0.36, 0.46, -0.27, 0.26),
                           (0.2, 0.36, -0.02, 0.22)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, 0.07, LAWN,
                  top_shader=bloom, side_shader=bloom)
    steps(model, along(fr, 0.3, -0.34, -90), 0.0, 0.14, -0.05, 0.05, 0.15,
          (160, 92, 70))


def futuristic(model, fr):
    """A shaft of three tapering fins under a round restaurant with two
    decks of windows, lifts in the grooves between the fins, a railing
    round the square."""
    concrete, teal = (277, 272, 258), (118, 198, 188)
    tan, line = (250, 226, 204), (124, 110, 100)
    paved(model, fr, (166, 164, 166))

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

    glass, lit = (np.array(c, float) for c in ((40, 48, 46), WINDOW))

    def panes(wx, wy, sx, sy):
        s, p = f.local(wx, wy)
        m = np.arctan2(p, s) / (2 * math.pi) * 44 % 1.0 < 0.5
        return np.where(m[:, None], lit, glass), np.ones(len(wx), bool)
    rings = [(2.8, 0.21, tan), (2.9, 0.345, tan), (2.93, 0.355, None),
             (2.97, 0.36, tan), (3.01, 0.37, None), (3.055, 0.38, tan),
             (3.12, 0.395, line), (3.135, 0.4, tan), (3.19, 0.415, line),
             (3.205, 0.42, tan), (3.24, 0.43, teal),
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


def windmill(model, fr):
    """A white tower mill, its sails square to the camera."""
    white, wood = (240, 230, 200), (78, 36, 26)
    fr = along(fr, 0.02, 0.02)
    lathe(model, fr, 0, 0, [
        (0.0, 0.27, (58, 44, 38)), (0.1, 0.285, white), (0.24, 0.255, white),
        (0.42, 0.205, white), (0.6, 0.18, wood)], n=18)
    cap = (156, 86, 70)
    lathe(model, fr, 0, 0, [
        (0.59, 0.19, cap), (0.72, 0.19, cap), (0.82, 0.17, cap),
        (0.9, 0.12, cap), (0.95, 0.04, cap), (0.96, 0.0, cap)], n=16)
    f, hub = viewer(fr, -0.01, -0.005), 0.84
    reach = 0.82                # of a sail
    limb(model, f, [(0.1, 0.0, hub), (0.33, 0.0, hub)], 0.05, wood)
    cloth, lath = np.array((330, 318, 280), float), \
        np.array((236, 206, 172), float)

    def lattice(wx, wy, sx, sy):
        """Worn canvas behind laths, dark holes where two of them cross."""
        rgb = np.where((sx % 3 == 0)[:, None], lath, cloth)
        holes = (sx % 2 == 0) & (sy % 2 == 0)
        rgb[holes & (hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
                     < 0.8)] *= 0.4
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
                             ((0.0, w0), (reach, w0), (reach, w1), (0.0, w1))],
                     colour, outward=f.world(0, 0, hub),
                     shader=speckle_shader(colour))
            add_face(model, [on_sail(q, w, 0.29) for q, w in
                             ((0.0, w0), (reach, w0), (reach, w1), (0.0, w1))],
                     colour, outward=f.world(1, 0, hub))
        ring = ((0.15, 0.01), (reach, 0.01), (reach, 0.16), (0.15, 0.16))
        for away in (0, 1):
            add_face(model, [on_sail(*q) for q in ring], WHITE,
                     outward=f.world(away, 0, hub), shader=lattice)
    on_wall(model, along(f, 0, 0, -40), "s", 0.255, (0.0,), 0.04, 0.14, 0.24,
            (250, 200, 40), 0.0)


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
