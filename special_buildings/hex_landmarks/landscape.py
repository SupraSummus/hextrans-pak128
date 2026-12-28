"""The landmarks of `special_buildings/landscape`: towers, lighthouses,
a mill, a pagoda, country houses."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.plot import (
    COBBLE, CORNERS, LAWN, PLOT, RED, WHITE, arches, bays, lathe, limb,
    on_wall, palings, paved, plate, pyramid, railing, slab, viewer)
from tools.threed.props import along, fir, lean_to, motorcar, shade
from tools.threed.laid import PX, UP, blocks, bricks, slates, smooth, stones
from tools.threed.panes import SomeLit
from tools.threed.render import unit
from tools.threed.sights import arch_door, cross, rock, steps
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_post, add_roof, add_solid,
    add_spheroid, ngon)
from tools.threed.shaders import everywhere, pixel_noise, speckle_shader
from tools.threed.special_colours import LAMP_RED, LAMP_WHITE, WINDOW
from tools.threed.textures import (
    flowers, render_coat, sheeting, weathered, windows, yard)
from tools.threed.trees import MOUND, cypress, thuja, tree
from tools.threed.words import built

FIR = (48, 66, 44)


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
    tiles = smooth(fr, teal)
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
    add_spheroid(model, fr, mid, p0 + 0.04, 1.08, 0.035, pale)
    cross(model, fr, mid, p0 + 0.04, 1.08, 0.2, (206, 170, 96), w=0.028)

    w, p = 0.1, 0.01
    add_post(model, fr, mid, p, w, 0.86, 1.26, wall)
    for side, c, at in (("s", mid + w, p), ("p", p - w, mid)):
        arches(model, fr, side, c, (at - 0.045, at + 0.045), 0.05, 1.22,
               (86, 76, 74), pale)
    pyramid(model, fr, mid, p, ((1.24, 0.112), (1.32, 0.1), (1.4, 0.075),
                                (1.45, 0.045), (1.48, 0.0)), teal,
            laid=slates)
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
    roof = dict(laid="tiles", paint="shingle")
    built(
        model, fr, facing="left", ground="cobbles", paints=dict(
            log=(170, 110, 62), gap=(120, 74, 40), shingle=(160, 132, 122),
            glow=(250, 222, 170), pine=(190, 130, 62), rock=(214, 206, 188),
            grass=(84, 134, 40), frame=(150, 146, 136), dark=(34, 52, 28)),
        lawn=dict(at=[0, 0], wide=58, deep=58),
        hall=dict(
            at=[3, -5.5], wide=33, deep=32, high=29, paint="log",
            courses=dict(apart=3, paint="gap"),
            windows=dict(right=3, wide=3, low=11, high=22, rim="frame",
                         panes=[1, 2], posts="gap"),
            door=dict(front=[13], wide=26, high=20, paint="glow"),
            roof=roof | dict(along="deep", high=17, eaves=3)),
        door=dict(kind="panel", at=[-3, 10.8], wide=7, deep=0.5, high=14,
                  paint="wood"),
        slabs=dict(at=[-3, 17], wide=26, deep=13, paint="glow"),
        porch=dict(
            at=[-3, 17], wide=27, deep=13, high=18, posts=4, paint="pine",
            gable=dict(paint="pine"),
            roof=roof | dict(along="deep", high=11, eaves=2.5)),
        belfry=dict(
            at=[-7, 13], wide=8, deep=8, foot=20, high=25, paint="pine",
            corners=dict(wide=1, paint="gap"),
            windows=dict(all=2, wide=2, low=16, high=22, paint="iron"),
            ledge=dict(low=14, high=1, paint="gap"),
            roof=roof | dict(kind="hip", high=6, eaves=2)),
        fir=dict(at=[[-21, 22], [23, 22]], high=46, wide=19,
                    paint="dark"),
        flowers=dict(at=[25, -5], wide=6, deep=10),
        lamps=dict(at=[[-19, 24], [1, 28]], high=9),
        boulder=dict(at=[[26, 4], [26, -14], [24, -18]], wide=9, deep=8,
                     high=4, paint="rock", top="rock"),
        bush=dict(at=[24, -24], high=13, wide=13, paint="lime"))


def checked(base):
    """Small tiles, every other one lighter."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        k = np.where((sx + sy // 2) % 3 < 1, 1.25, 0.92)
        return everywhere(base * k[:, None])
    return shader


def half_bridge(model, f, s0, s1, w, h, red):
    """The way down from a door at `s0`, `h` high, to the ground at `s1`:
    half an arch of pale setts, `2 w` wide, between `red` rails."""
    pale, side = (186, 184, 128), (190, 146, 106)
    arc = [(s0 + (s1 - s0) * math.sin(a), h * math.cos(a))
           for a in (math.pi / 16 * k for k in range(9))]
    paint = yard(f, pale, laid=stones)
    for (a, za), (b, zb) in zip(arc, arc[1:]):
        add_face(model, [f.world(a, -w, za), f.world(b, -w, zb),
                         f.world(b, w, zb), f.world(a, w, za)], pale,
                 outward=f.world(s0, 0, 0), shader=paint)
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
    add_post(model, fr, 0.0, 0.0, 0.29, 0.0, 0.09, stone,
             side_shader=blocks(fr, stone))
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
        add_post(model, fr, 0.0, 0.0, w, z, eave + 0.02, lattice,
                 side_shader=windows(fr, wood, SomeLit(0.4, lattice), wood,
                                     t=0.07, z=0.09, z0=z, w=0.55, h=0.6))
        add_post(model, fr, 0.0, 0.0, w + 0.02, z, z + 0.025, (120, 44, 34))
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
    """A tower house under a steep roof between its chimneys, a lower wing
    before it with an oriel and a dormer, a watch-tower and a garden beside."""
    keep = dict(paint="wall", brick=dict(paint="joint", share=0.35))
    roof = dict(laid="slates")
    gilt = dict(arch=True, hood="gilt", paint="lilac")
    turret = dict(round=True, paint="wall",
                  roof=dict(kind="hip", eaves=1, high=17, laid="slates"))
    built(
        model, fr, facing="left", ground="cobbles", paints=dict(
            wall=(186, 156, 106), joint=(156, 128, 84), roof=(168, 40, 42),
            brown=(164, 98, 70), cap=(132, 82, 60), pale=(205, 180, 150),
            gilt=(190, 120, 36), wine=(140, 28, 32), lawn=(84, 110, 48),
            slate=(110, 110, 134), box=(132, 158, 34), plum=(84, 26, 76),
            dark=(36, 72, 32), globe=(236, 232, 252)),
        lawn=dict(at=[-3, 12], wide=57, deep=26, paint="lawn"),
        yard=dict(at=[-3, 27], wide=57, deep=6, paint="slate"),
        path=dict(at=[2, 15], wide=9, deep=30, paint="slate"),
        house=keep | dict(
            at=[6.3, -15.9], wide=39, deep=26.4, high=54,
            windows=gilt | dict(front=[7], wide=3.5, low=36, high=43),
            windows_low=gilt | dict(front=[7], wide=3.5, low=19, high=26),
            windows_side=dict(right=[21], wide=4, low=35, high=44,
                              rim="wine"),
            windows_foot=dict(right=[21], wide=4, low=18, high=27,
                              rim="wine"),
            door=dict(front=[10.5], wide=3.5, high=9, paint="gilt"),
            roof=roof | dict(high=21, eaves=1, trim="pale", dormers=dict(
                front=[11], wide=5, high=7, paint="gilt", roof="gilt"))),
        wing=keep | dict(
            at=[19, 3.3], wide=13.4, deep=12.2, high=60,
            windows=gilt | dict(front=[4.4], wide=3.5, low=17, high=25),
            windows_slit=dict(front=[11.6], wide=1.5, low=8, high=13,
                              paint="lilac"),
            windows_mid=dict(front=[11.6], wide=1.5, low=22, high=27,
                             paint="lilac"),
            windows_top=dict(front=[11.6], wide=1.5, low=37, high=42,
                             paint="lilac"),
            stripe=dict(low=49, high=50, paint="gilt"),
            roof=roof | dict(along="deep", high=14, eaves=1, trim="pale",
                             dormers=dict(right=[6.5], wide=5, high=8,
                                          paint="wine"))),
        oriel=dict(
            round=True, at=[18, 9.5], wide=8, foot=49, high=13, paint="wine",
            windows=dict(front=1, right=1, left=1, wide=1.5, low=4, high=11,
                         rim="gilt"),
            ledge=dict(low=0, high=1, paint="gilt"),
            roof=roof | dict(kind="hip", high=8, eaves=1)),
        corbel=dict(kind="turned", at=[18, 9.5], foot=44, paint="iron",
                    profile=[[1, 0], [7, 5]]),
        chimney=dict(kind="block", laid="stones", at=[[-11, -16], [23.5, -17]],
                     wide=5, deep=9, foot=50, high=32, paint="wall"),
        chimney_high=dict(kind="block", laid="stones", at=[16, -16], wide=5,
                          deep=9, foot=50, high=44, paint="wall"),
        cap=dict(kind="block", at=[[-11, -16], [23.5, -17]], wide=6.5,
                 deep=10.5, foot=82, high=4, paint="cap"),
        cap_high=dict(kind="block", at=[16, -16], wide=6.5, deep=10.5,
                      foot=94, high=4, paint="cap"),
        turret=turret | dict(at=[26.5, -28.5], wide=9.5, foot=45, high=20,
                             windows=dict(right=1, wide=3, low=5, high=10,
                                          rim="wine")),
        turret_back=turret | dict(at=[-13, -28], wide=8.5, foot=45, high=20),
        corbel_side=dict(kind="turned", at=[[26.5, -28.5], [-13, -28]],
                         foot=39, paint="brown",
                         profile=[[1, 0], [8.5, 6]]),
        tower=keep | dict(at=[-17.5, 6.8], wide=14, high=86),
        guard=dict(
            at=[-17.5, 6.8], wide=16.5, on="tower", high=16, paint="brown",
            corners=dict(wide=1, paint="cap"),
            windows=dict(all=5, wide=1.5, low=8, high=12, paint="lilac"),
            roof=roof | dict(kind="hip", eaves=1.5, slope=[[6, 6]])),
        lantern=dict(
            at=[-17.5, 6.8], wide=9, on="guard", foot=5, high=5, paint="pale",
            roof=roof | dict(kind="hip", eaves=1, high=9)),
        post=dict(at=[-17.5, 6.8], wide=0.6, foot=119, high=22, paint="iron"),
        hedge=dict(kind="shrub", at=[[-18.5, 29.5], [17.5, 29.5]], wide=25,
                   deep=4, high=7, paint="box"),
        palings=dict(at=[-31, 24.5], ends=[[-6, 24.5]], high=9,
                     paint="slate"),
        palings_right=dict(at=[8, 24.5], ends=[[27, 24.5]], high=9,
                           paint="slate"),
        bush=dict(at=[[-23, 18], [-8, 16]], high=15, wide=13, paint="dark"),
        flowers=dict(at=[-7, 18], wide=9, deep=6, high=9,
                     blooms=["red_bloom"], paint="dark"),
        bush_plum=dict(at=[20, 16], high=9, wide=12, paint="plum"),
        lamp=dict(kind="post", at=[[-6, 23], [8, 23]], wide=0.6, high=11,
                  paint="iron"),
        globe=dict(kind="turned", at=[[-6, 23], [8, 23]], foot=11,
                   paint="globe",
                   profile=[[1, 0], [3, 1], [3, 2.5], [1, 3.5]]))


def abbey(model, fr):
    """A brick house with a timbered upper floor round two sides of a
    court, dormers in its roofs, two pointed towers behind."""
    lower = dict(high=18, paint="brick", brick=dict(paint="mortar", share=0.1),
                 corners=dict(wide=1, paint="beam"))
    upper = dict(high=16, paint="plaster",
                 courses=dict(apart=3, paint="board"),
                 corners=dict(wide=1, paint="beam"),
                 stripe=dict(low=0, high=1.5, paint="beam"))
    roof = dict(kind="hip", laid="tiles", dormers=dict(
        wide=5, high=6, paint="orange", roof="orange"))
    tower = dict(wide=15, round=True, paint="stone",
                 blotches=dict(paint="brick", share=0.3),
                 roof=dict(kind="hip", eaves=1, slope=[[4, 9], [8.5, 21]],
                           laid="tiles", paint="dull"),
                 ledge=dict(low=-1, high=1, floors="top", paint="black"))
    slit = dict(wide=3, paint="shutter", rim="beam")
    olive = dict(wide=3, low=4, high=12, paint="olive", rim="beam")
    built(
        model, fr, facing="left", ground="cobbles", paints=dict(
            brick=(160, 82, 68), mortar=(130, 95, 85), beam=(75, 60, 45),
            plaster=(205, 145, 110), board=(175, 118, 88),
            stone=(150, 125, 118), roof=(165, 85, 62), dull=(145, 82, 64),
            orange=(205, 85, 40), olive=(196, 186, 64), grass=(86, 128, 46),
            shutter=(150, 92, 50), pale=(205, 185, 215)),
        lawn=dict(at=[-1, -1], wide=56, deep=60),
        path=dict(at=[28, -4], wide=8, deep=12),
        front_lower=lower | dict(
            at=[2, 20], wide=42, deep=22, windows=dict(
                front=[4, 15, 34], wide=7, low=5, high=13, paint="shutter",
                panes=3, posts="beam")),
        front_upper=upper | dict(
            at=[2, 20], wide=42, deep=22, on="front_lower",
            windows=dict(front=5, wide=3, low=4, high=13, paint="pale"),
            windows_side=olive | dict(right=[6, 14, 21]),
            roof=roof | dict(high=17, dormers=roof["dormers"] | dict(
                front=[8, 20, 32], right=[8]))),
        side_lower=lower | dict(
            at=[11, 1], wide=24, deep=60, windows=dict(
                right=[6, 14, 21, 45, 53], wide=3, low=5, high=13,
                rim="beam"),
            door=dict(right=[33], wide=8, high=17, paint="beam")),
        side_upper=upper | dict(
            at=[11, -10], wide=24, deep=38, on="side_lower",
            windows=olive | dict(right=[18, 25, 32]),
            door=dict(right=[11], wide=8, high=15, paint="beam"),
            roof=roof | dict(high=25, dormers=roof["dormers"] | dict(
                right=[4, 22, 33]))),
        hatch=dict(kind="block", at=[[8, 27], [19, 11], [19, -17]], wide=4,
                   foot=36, high=11, paint="black"),
        steps=dict(at=[25, -4], wide=5, deep=7, high=5, side="left",
                   paint="stone"),
        west=tower | dict(
            at=[-21, 19], high=55, stripe=dict(paint="plaster", low=44,
                                               high=45.5),
            windows=slit | dict(front=1, right=1, low=33, high=42)),
        north=tower | dict(
            at=[-11, -17], high=64, stripe=dict(paint="plaster", low=53,
                                                high=54.5),
            windows=slit | dict(front=1, right=1, low=42, high=51)),
        post=dict(at=[-21, 19], wide=0.5, foot=73, high=12, paint="iron"),
        post_north=dict(at=[-11, -17], wide=0.5, foot=82, high=14,
                        paint="iron"),
        tree=dict(at=[[-28, 22], [-26, -5], [28, -23]], high=30))


def ruins(model, fr):
    """A tall house with a curved gable still whole, the grey one beside it
    with its roof fallen in, and a yard behind a fence of old boards."""
    brick, teal, gilt = (144, 66, 14), (34, 112, 108), (214, 164, 62)
    plank = dict(kind="block", laid="boards", paint="plank")
    # The fence is broken, no two stretches of a height.
    front = {f"boards_{a}": plank | dict(
        at=[a, 29.5], wide=6, deep=1, high=high) for a, high in (
            (-16, 8), (-10, 3), (-4, 9), (2, 14), (8, 11), (14, 19))}
    side = {f"planks_{b}": plank | dict(
        at=[17, b], wide=1, deep=5, high=high) for b, high in (
            (27, 19), (22, 14), (17, 18), (12, 14), (7, 17))}
    built(
        model, fr, facing="left", ground="cobbles", paints=dict(
            brick=brick, joint=(108, 48, 10), roof=(182, 92, 84), teal=teal,
            plank=(100, 68, 44), post=(120, 40, 36), moss=(86, 92, 54),
            leaf=(84, 104, 44)),
        bed=dict(at=[-2, 17], wide=40, deep=27, paint="moss"),
        house=dict(
            at=[-5, -23.7], wide=46, deep=13.6, high=52, paint="brick",
            brick=dict(paint="joint", share=0.25),
            windows=dict(right=3, wide=2, low=29, high=38, paint="teal"),
            windows_top=dict(right=3, wide=2, low=43, high=50,
                             paint="teal"),
            windows_low=dict(right=[4], wide=5, low=18, high=27,
                             paint="teal", panes=2, posts="joint"),
            windows_foot=dict(right=[4], wide=5, low=5, high=10,
                              paint="grey", panes=2, posts="joint"),
            door=dict(right=[10], wide=3, low=13, high=26, paint="teal"),
            roof=dict(high=13, eaves=1, laid="tiles")),
        steps=dict(at=[21.5, -26], wide=7, deep=5, high=13, side="left",
                   paint="plank"),
        boards_left=plank | dict(at=[-19, 17], wide=1, deep=25, high=13),
        gate=dict(kind="panel", at=[17.6, 14], wide=0.5, deep=4, high=10,
                  paint="post"),
        corner=dict(kind="post", at=[17, 29.5], wide=3, high=19,
                    paint="post"),
        rubble=dict(kind="boulder", at=[[-13, 25], [-4, 24], [3, 26]], wide=4,
                    deep=4, high=3, paint="stone", top="stone"),
        tree=dict(at=[-9, 14], high=38, wide=22, paint="leaf"),
        bush=dict(at=[[4, 10], [11, 9]], high=24, wide=11, paint="leaf"),
        bush_low=dict(at=[[-3, 24], [21, 27]], high=9, wide=9, paint="leaf"),
        **front, **side)
    # The gable to the street, half its width and its height.
    curve = [(w * PX, (52 + h) * UP) for w, h in (
        (7.4, 0), (7.4, 1.5), (5.6, 2.5), (4.4, 5), (4, 9), (3.2, 11.5),
        (1.8, 13), (0.1, 13.5))]
    out, mid = 19.4 * PX, 23.7 * PX
    rings = [[fr.world(s, mid + w, z) for s, w in (
        (out - PX, -w), (out, -w), (out, w), (out - PX, w))] for w, z in curve]
    for low, high in zip(rings, rings[1:]):
        add_solid(model, low, high, brick, side_shader=bricks(fr, brick))
    for q in (-1, 1):
        limb(model, fr, [(out, mid + q * w, z) for w, z in curve], 0.025,
             gilt)
    on_wall(model, fr, "s", out, (mid,), 2 * PX, 54 * UP, 59 * UP, teal)
    grey, worn = (134, 120, 106), (168, 96, 82)
    coat = sheeting(fr, grey, pitch=0.05, depth=0.2)
    # What stands of the grey house: a side, a front broken off slantwise
    # and the back half of the roof.
    s0, s1, p0, p1, mid = -0.38, 0.35, -0.08, 0.32, 0.03
    add_block(model, fr, s0, mid, p0, p1, 0.0, 0.52, grey, side_shader=coat)
    broken = ((mid, 0.52), (0.16, 0.38), (0.26, 0.26), (s1, 0.44))
    for (a, za), (b, zb) in zip(broken, broken[1:]):
        ring = (a, p0, za), (b, p0, zb), (b, p0 + 0.03, zb), (a, p0 + 0.03, za)
        add_solid(model, [fr.world(s, p, 0.0) for s, p, _ in ring],
                  [fr.world(*q) for q in ring], grey, side_shader=coat)
    ring = ((s1, p0, 0.44), (s1, p1, 0.56), (s1 - 0.03, p1, 0.56),
            (s1 - 0.03, p0, 0.44))
    add_solid(model, [fr.world(s, p, 0.0) for s, p, _ in ring],
              [fr.world(*q) for q in ring], grey, side_shader=coat)
    for z, high, colour in ((0.1, 0.07, (62, 120, 116)),
                            (0.29, 0.14, (74, 60, 50))):
        on_wall(model, fr, "s", s1, (0.02, 0.13, 0.24), 0.05, z, z + high,
                colour)
    add_roof(model, fr, s0 - 0.02, mid + 0.02, p0 - 0.02, p1, 0.52, 0.6, 0.02,
             worn)
    add_roof(model, fr, mid - 0.02, s1 + 0.02, 0.2, p1, 0.57, 0.6, 0.02, worn)
    for k in range(6):          # rafters over the hole
        limb(model, fr, [(0.05 + 0.055 * k, 0.24, 0.56),
                         (0.02 + 0.065 * k, -0.04, 0.46 - 0.03 * (k % 2))],
             0.024, (150, 76, 40))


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
    office = dict(paint="wall", courses=dict(apart=3, paint="joint"),
                  corners=dict(wide=1, paint="rim"),
                  roof=dict(kind="flat", eaves=1, high=1.5, paint="tar",
                            trim="rim"))
    pane = dict(wide=4, low=4, high=10, paint="glass", rim="rim", panes=2)
    built(model, fr, facing="left", paints=dict(
        wall=(152, 148, 152), joint=(128, 124, 130), rim=(86, 84, 88),
        tar=(132, 132, 120), blue=(40, 62, 120)),
        offices=office | dict(
            at=[16, 14], wide=11, deep=13, high=12,
            windows=pane | dict(front=1, right=2)),
        hall=office | dict(
            at=[16.5, -1], wide=16, deep=17, high=15,
            windows=pane | dict(front=[13], right=[4], back=2),
            door=dict(right=[11], wide=5, paint="blue", rim="rim")),
        steps=dict(at=[26.5, -3.5], wide=4, deep=6, high=2, side="left"))
    fir(model, fr, -0.4, -0.14, 1.02, r=0.25, colour=(84, 98, 12), foot=0.07)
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
        return everywhere(base * k[:, None])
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
    """A mast in red and white with drums of aerials, in a blue cage behind
    a brick bungalow, in a garden inside a white fence."""
    built(
        model, fr, facing="back", paints=dict(
            brick=(222, 150, 92), joint=(180, 118, 72), roof=(38, 38, 40),
            glass=(120, 138, 150), frame=(140, 112, 92), dark=(74, 66, 54),
            pale=(164, 162, 164), blue=(98, 140, 214), sky=(90, 190, 250),
            wood=(30, 110, 60), cypress=(58, 164, 24), red=(240, 50, 70),
            garden=(104, 140, 44),
            post=(170, 170, 172)),
        lawn=dict(wide=64, deep=64, paint="garden"),
        yard=dict(at=[14, -8], wide=20, deep=16, paint="pale"),
        yard_side=dict(at=[-27, 17], wide=10, deep=30, paint="pale"),
        path=dict(at=[23, 27], wide=7, deep=9),
        house=dict(
            at=[2.6, 9.3], wide=45, deep=26.5, high=13.5, paint="brick",
            brick=dict(paint="joint", share=0.2),
            windows=dict(front=[6.5, 18.4, 30.3], right=[7, 21], wide=5,
                         low=4, high=9.5, rim="frame", panes=[2, 2]),
            windows_back=dict(back=[11, 22, 37], left=[6, 19], wide=5,
                              low=4, high=9.5, rim="frame", panes=[2, 2]),
            door=dict(front=[42.5], right=[2], back=[2.5], wide=4.5,
                      paint="dark"),
            gable=dict(paint="white"),
            roof=dict(high=8, eaves=1.5)),
        vent=dict(kind="post", at=[-9, 7], wide=2, foot=18, high=5,
                  paint="pale"),
        legs=dict(kind="post", at=[[-17, 27], [-5, 27]], wide=1, high=15,
                  paint="post"),
        board=dict(kind="panel", at=[-11, 27], wide=11, deep=0.6, foot=4,
                   high=11, paint="sky"),
        trees=dict(kind="panel", at=[-7.6, 27.4], wide=4, deep=0.4, foot=5,
                   high=7, paint="wood"),
        auto=dict(kind="panel", at=[-12.5, 27.4], wide=6, deep=0.4, foot=5,
                  high=4, paint="red"),
        cage=dict(kind="fence", at=[14, -7.7], wide=12, deep=11, high=9,
                  paint="blue"),
        tree=dict(at=[-20, -22], high=39, paint="acacia"),
        cypress=dict(at=[[12, -27], [25, -27]], high=28, wide=7,
                     paint="cypress"),
        fence=dict(high=5))
    white, red, cap = (340, 340, 340), (330, 92, 88), (330, 24, 24)
    s, p = 0.15, -0.27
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


def radar(model, fr):
    """A great dish on a turning head over a round steel foot, in a garden
    behind a brick wall."""
    brick, steel = (196, 88, 54), (150, 170, 196)
    paved(model, fr, COBBLE, laid=stones, zones=[
        (-0.56, 0.56, -0.56, 0.56, (98, 110, 58)),
        (0.56, PLOT, 0.0, PLOT, (124, 124, 160)),
        (-0.2, 0.5, -0.32, 0.48, (112, 130, 54))])
    coat = bricks(fr, brick)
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
        return everywhere(pale * k[:, None])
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
    thuja(model, fr, 0.25, 0.41, 0.32, 0.15, (10, 52, 32))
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

    def panes(wx, wy, sx, sy, wz):
        s, p = f.local(wx, wy)
        m = np.arctan2(p, s) / (2 * math.pi) * 44 % 1.0 < 0.5
        return everywhere(np.where(m[:, None], lit, glass))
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

    def lattice(wx, wy, sx, sy, wz):
        """Worn canvas behind laths, dark holes where two of them cross."""
        rgb = np.where((sx % 3 == 0)[:, None], lath, cloth)
        holes = (sx % 2 == 0) & (sy % 2 == 0)
        rgb[holes & (pixel_noise(sx, sy)
                     < 0.8)] *= 0.4
        return everywhere(rgb)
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
