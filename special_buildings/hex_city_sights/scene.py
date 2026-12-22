"""3D models of pak128's multi-tile town sights for the hex grid: the
fire station, four schools, the library of Sainte-Genevieve, the Unite
d'habitation, two churches, the walled museum and the court house.

Each stands on its plot (`props.PLOTS`), `s` towards its front; the fire
station covers its two whole tiles.

    python3 -m special_buildings.hex_city_sights.scene [NAME...]
    python3 -m special_buildings.hex_city_sights.scene --preview out.png
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.building_kit import (
    add_beam, ground, wall_quad)
from tools.threed.factory_kit import fence, fence_round
from tools.threed.hex_synth import hash_noise01
from tools.threed.props import (
    along, bench, fir, flat_block, hedge, lantern, leafy, motorcar, parked,
    person, pitched, plot_ground, plot_of, poplar, rect, ring_solid,
    roof_units, shade, shrub, street_lamp, turned_frame, vaulted, wall_sign,
    wheels)
from tools.threed.render import GLASS, METAL, Model
from tools.threed.sights import (
    GOLD, arch_door, bed, colonnade, cross, dormer, fountain, round_tower,
    slide, stack, steps, swing)
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_spheroid)
from tools.threed.textures import (
    curtain, felt, masonry, render_coat, seams, sheeting, windows, yard)

SPECIAL_DIR = Path(__file__).resolve().parent.parent

GRASS = (94, 134, 58)
COBBLE = (158, 154, 144)
PAVING = (178, 174, 164)
ASPHALT = (90, 90, 94)
PANES = (58, 74, 104)
WHITE = (234, 232, 226)
LINE = (226, 224, 214)
SLATE = (82, 90, 96)

D22, D32, D33 = (2, 2), (3, 2), (3, 3)
P22, P32, P33 = plot_of(D22), plot_of(D32), plot_of(D33)


def bay_lines(p0, p1, s, n, *, half=0.15):
    """White lines between `n` parking bays side by side along `p`."""
    return [(s - half, p0 + (p1 - p0) * k / n, s + half,
             p0 + (p1 - p0) * k / n, 0.014, LINE) for k in range(n + 1)]


def low_wall(model, fr, s0, s1, p0, p1, h, colour, shader):
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, colour, side_shader=shader)
    add_block(model, fr, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01, h,
              h + 0.018, shade(colour, 1.12))


def cornice(model, fr, s0, s1, p0, p1, z, colour, *, out=0.02, h=0.03):
    add_block(model, fr, s0 - out, s1 + out, p0 - out, p1 + out, z, z + h,
              colour)


# --- Fire station -------------------------------------------------------------

D12 = (1, 2)
FIRE = turned_frame(D12, 90)


def fire_engine(model, fr, s, p, a=0.0):
    f = along(fr, s, p, a)
    red = (196, 30, 28)
    add_block(model, f, -0.17, 0.17, -0.058, 0.058, 0.03, 0.12, red,
              side_color=shade(red, 0.85))
    add_block(model, f, -0.171, 0.171, -0.0595, 0.0595, 0.065, 0.08, WHITE)
    add_block(model, f, 0.09, 0.165, -0.055, 0.055, 0.12, 0.155, PANES,
              material=GLASS)
    add_block(model, f, 0.085, 0.17, -0.058, 0.058, 0.155, 0.165, red)
    add_block(model, f, 0.11, 0.13, -0.03, 0.03, 0.165, 0.18, (70, 130, 230))
    for q in (-0.022, 0.022):
        add_beam(model, f.world(-0.17, q, 0.15), f.world(0.08, q, 0.17), 0.01,
                 (220, 222, 224))
    wheels(model, f, (-0.11, 0.1), 0.058, 0.03)


def firestation():
    model = Model()
    fr = FIRE
    drive = (120, 118, 114)
    ground(model, yard(fr, GRASS, zones=((0.3, 1.8, -0.62, 0.62, drive),
                                         (-1.0, 0.5, 0.2, 0.75, COBBLE)),
                       lines=[(1.12, q, 1.7, q, 0.025, (226, 190, 60))
                              for q in (-0.5, -0.2, 0.1, 0.4)]), D12)
    brick = (166, 78, 62)
    wall = masonry(fr, brick)
    lit = windows(fr, wall, PANES, WHITE, t=0.2, z=0.3, z0=0.02, w=0.42,
                  h=0.42, sill=0.34)
    blue = (58, 82, 132)
    side = along(fr, 0, 0, 90)
    # The engine hall in front, three doors, the middle one open.
    pitched(model, side, -0.66, 0.56, -1.1, -0.38, 0.36, 0.58, lit, blue,
            wall_colour=brick, hip=0.2)
    for q, open_ in ((-0.35, False), (-0.05, True), (0.25, False)):
        wall_quad(model, fr, (1.1, q - 0.13), (1.1, q + 0.13), 0.0, 0.29,
                  0.006, WHITE, (-1, 0))
        wall_quad(model, fr, (1.1, q - 0.11), (1.1, q + 0.11), 0.0, 0.27,
                  0.01, (40, 38, 42) if open_ else (190, 34, 30), (-1, 0))
        if not open_:
            for z in (0.08, 0.16):
                wall_quad(model, fr, (1.1, q - 0.11), (1.1, q + 0.11), z,
                          z + 0.008, 0.012, (140, 24, 22), (-1, 0))
            wall_quad(model, fr, (1.1, q - 0.09), (1.1, q + 0.09), 0.19, 0.25,
                      0.013, (120, 150, 180), (-1, 0))
    fire_engine(model, fr, 1.3, -0.05)
    fire_engine(model, fr, -0.55, 0.35, 90)
    wall_sign(model, fr, "FIRE STATION", (-0.05, 1.17), "p", 1, 0.34,
              dot=0.0095, board=(150, 28, 26), pad=1)
    add_frustum(model, fr, 0.72, 0.22, 0.04, 0.04, 0.5, 0.62, (70, 74, 80),
                n=8)
    for k in range(4):
        a = k * math.pi / 2 + 0.4
        add_beam(model, fr.world(0.72, 0.22, 0.62),
                 fr.world(0.72 + 0.1 * math.cos(a), 0.22 + 0.1 * math.sin(a),
                          0.635), 0.022, (52, 54, 60))
    # The crew's house and the hose tower behind it.
    pitched(model, side, -0.72, 0.1, 0.42, 1.12, 0.62, 0.84, lit, blue,
            wall_colour=brick, hip=0.2)
    green = (188, 184, 122)
    tw = windows(fr, render_coat(fr, green), PANES, (232, 226, 200), t=0.36,
                 z=0.3, z0=0.05, w=0.24, h=0.42, sill=0.34, top=1.3)
    add_block(model, fr, -1.3, -0.94, 0.12, 0.48, 0.0, 1.35, green,
              side_shader=tw)
    for z in (0.35, 0.65, 0.95, 1.25):
        cornice(model, fr, -1.3, -0.94, 0.12, 0.48, z, (166, 92, 74),
                out=0.008, h=0.03)
    pitched(model, side, 0.08, 0.52, 0.9, 1.34, 1.4, 1.58, tw, blue, z0=1.34,
            wall_colour=green, hip=0.18)
    for k in range(3):
        a = 2 * math.pi * k / 3
        add_beam(model, fr.world(-0.75 + 0.07 * math.cos(a),
                                 -0.35 + 0.07 * math.sin(a), 0.78),
                 fr.world(-0.75, -0.35, 1.12), 0.012, (90, 94, 100))
    for s, p, h in ((-1.4, -0.45, 0.5), (0.35, -0.72, 0.42), (-0.55, 0.78, 0.4)):
        leafy(model, fr, s, p, h, seed=2)
    hedge(model, fr, 1.3, 1.6, 0.56, 0.61)
    person(model, fr, 1.2, 0.3, k=0)
    person(model, fr, 1.45, -0.42, k=4)
    return model


# --- Library ------------------------------------------------------------------

def library():
    model = Model()
    fr, hs, hp = P22
    cream = (226, 204, 176)
    plot_ground(model, P22, D22, yard(fr, GRASS, zones=(
        (0.4, 1.25, -1.25, 1.25, PAVING), (-0.5, 0.5, -0.25, 0.05, PAVING)),
        blotch=0.24))
    side = along(fr, 0, 0, 90)
    s0, s1, w = 0.45, 1.08, 1.18
    plain = render_coat(fr, cream)
    wall = windows(fr, plain, PANES, (244, 236, 216), t=0.118, z=0.24, z0=0.03,
                   w=0.3, h=0.4, sill=0.3, top=0.25)
    pitched(model, side, -w, w, -s1, -s0, 0.68, 0.86, wall, SLATE,
            wall_colour=cream)
    # The arcade of reading room windows round the upper floor.
    cornice(model, fr, s0, s1, -w, w, 0.29, (242, 232, 210), out=0.012)
    cornice(model, fr, s0, s1, -w, w, 0.63, (242, 232, 210), out=0.022,
            h=0.04)
    n = 14
    for k in range(n):
        c = -w + 2 * w * (k + 0.5) / n
        arch_door_at = ((s1, c - 0.055), (s1, c + 0.055))
        raised_arch(model, fr, *arch_door_at, (-1, 0), 0.35, 0.6, PANES,
                    (244, 236, 216))
    for p, inward in ((w, (0, -1)), (-w, (0, 1))):
        for k in range(4):
            c = s0 + (s1 - s0) * (k + 0.5) / 4
            raised_arch(model, fr, (c - 0.05, p), (c + 0.05, p), inward, 0.35,
                        0.6, PANES, (244, 236, 216))
    arch_door(model, fr, (s1, -0.075), (s1, 0.075), (-1, 0), 0.25,
              (86, 52, 36), (244, 236, 216))
    steps(model, fr, s1, s1 + 0.09, -0.14, 0.14, 0.03, n=2)
    for p in (-0.14, 0.14):
        lantern(model, fr, s1 + 0.1, p, 0.22)
    for p in (-0.8, 0.8):
        stack(model, fr, (s0 + s1) / 2, p, 0.8, 0.98, colour=cream)
    # A lodge in the garden, the garden wall.
    pitched(model, fr, -0.75, -0.2, -0.6, -0.1, 0.3, 0.46,
            windows(fr, plain, PANES, WHITE, t=0.19, z=0.3, w=0.4, h=0.42,
                    sill=0.32), SLATE, wall_colour=cream)
    white = (228, 224, 210)
    for a in ((-1.24, -1.2, -1.24, 1.24), (-1.24, 0.45, 1.2, 1.24),
              (-1.24, 0.45, -1.24, -1.2)):
        low_wall(model, fr, *a, 0.12, white, render_coat(fr, white))
    for k, (s, p, h) in enumerate((
            (-0.95, -0.95, 0.66), (-1.0, -0.35, 0.6), (-0.95, 0.3, 0.7),
            (-0.35, 0.45, 0.8), (-0.9, 0.95, 0.66), (0.05, 0.95, 0.62),
            (-0.35, -0.98, 0.56), (0.18, 0.35, 0.45))):
        leafy(model, fr, s, p, h, seed=k, colour=((54, 98, 44), (70, 112, 50),
                                                  (92, 124, 54))[k % 3])
    poplar(model, fr, -0.6, 0.72, 0.55)
    poplar(model, fr, 0.15, -0.98, 0.5)
    lantern(model, fr, 0.3, -0.3)
    for k, (s, p) in enumerate(((1.17, 0.3), (1.15, -0.4), (0.1, -0.1))):
        person(model, fr, s, p, k=k)
    return model


def raised_arch(model, fr, a, b, inward, z0, z1, colour, surround):
    """A round-headed window in the wall from `a` to `b`."""
    length = math.dist(a, b)
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
    n = (-inward[0], -inward[1])
    for grow, c, off in ((0.016, surround, 0.006), (0.0, colour, 0.011)):
        r = length / 2 + grow
        z = z1 - length / 2
        pts = [(-r, z0 - grow), (r, z0 - grow)] + [
            (r * math.cos(math.pi * k / 6), z + r * math.sin(math.pi * k / 6))
            for k in range(7)]
        world = [fr.world(mid[0] + d[0] * t + n[0] * off,
                          mid[1] + d[1] * t + n[1] * off, zz) for t, zz in pts]
        inside = fr.world(mid[0] - n[0], mid[1] - n[1], z0)
        for k in range(1, len(world) - 1, 2):
            add_face(model, [world[0], world[k], world[k + 1],
                             world[min(k + 2, len(world) - 1)]], c,
                     outward=inside)


# --- Elementary schools -------------------------------------------------------

def elementary_1():
    model = Model()
    fr, hs, hp = P32
    plot_ground(model, P32, D32, yard(fr, GRASS, zones=(
        (-1.25, 1.25, -2.16, 0.95, ASPHALT),),
        lines=bay_lines(-0.75, 0.65, 0.05, 7)))
    pink = (190, 132, 112)
    wall = windows(fr, masonry(fr, pink), PANES, WHITE, t=0.25, z=0.36, z0=0.02,
                   w=0.4, h=0.44, sill=0.36)
    roof = (158, 188, 180)
    side = along(fr, 0, 0, 90)
    pitched(model, side, -2.05, 0.95, 0.42, 1.12, 0.38, 0.62, wall, roof,
            wall_colour=pink, tiles=seams)
    pitched(model, fr, -0.45, 1.0, -2.05, -1.35, 0.38, 0.62, wall, roof,
            wall_colour=pink, tiles=seams)
    # Porches at both gables and in the corner.
    for s, p, inward in ((1.0, -1.7, (-1, 0)), (-0.42, 0.45, (-1, 0))):
        wall_quad(model, fr, (s, p - 0.11), (s, p + 0.11), 0.0, 0.26, 0.01,
                  (70, 110, 120), inward)
        wall_quad(model, fr, (s, p - 0.006), (s, p + 0.006), 0.0, 0.26, 0.014,
                  WHITE, inward)
        add_block(model, fr, s, s + 0.14, p - 0.17, p + 0.17, 0.28, 0.3, roof)
        for q in (-0.15, 0.15):
            add_beam(model, fr.world(s + 0.125, p + q, 0),
                     fr.world(s + 0.125, p + q, 0.28), 0.014, WHITE)
    add_beam(model, fr.world(-0.77, -0.9, 0.6), fr.world(-0.77, -0.9, 0.98),
             0.012, (200, 202, 204))
    for p in (-1.2, 0.2):
        add_block(model, fr, -0.82, -0.72, p - 0.05, p + 0.05, 0.58, 0.68, WHITE)
    parked(model, fr, [(0.05, -0.65 + 0.2 * k) for k in (0, 1, 2, 4, 6)],
           seed=2)
    motorcar(model, fr, 0.75, -0.55, (226, 190, 40), a=90, kind="van")
    # The playground behind its fence.
    c = [fr.world(s, p, 0)[:2] for s, p in rect(-1.2, 1.2, 1.0, 2.11)]
    fence_round(model, c, (150, 122, 90), h=0.09, post_every=0.09)
    swing(model, fr, -0.55, 1.45, a=20)
    swing(model, fr, -0.1, 1.45, a=20)
    slide(model, fr, 0.4, 1.35, a=60)
    slide(model, fr, 0.75, 1.75, a=-120, colour=(70, 130, 200))
    add_block(model, fr, 0.75, 1.0, 1.15, 1.4, 0.0, 0.02, (222, 200, 140))
    leafy(model, fr, 0.1, 1.85, 0.72, seed=4, colour=(104, 130, 52))
    leafy(model, fr, -0.95, 1.8, 0.6, seed=5)
    for s, p in ((1.1, -1.95), (1.12, -1.42), (-0.25, 0.15), (-0.25, 0.72)):
        fir(model, fr, s, p, 0.3)
    for k, (s, p) in enumerate(((0.1, 1.2), (0.2, 1.3), (-0.3, 1.65),
                                (0.95, 1.5), (0.9, 0.3), (1.0, -0.1))):
        person(model, fr, s, p, k=k)
    street_lamp(model, fr, 1.15, 0.8, a=180)
    return model


def elementary_2():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, COBBLE, setts=0.07, zones=(
        (0.2, 1.12, -1.12, 1.12, (150, 92, 70)),
        (-1.12, 0.2, -1.12, 1.12, GRASS))))
    brick = (160, 82, 60)
    wall = windows(fr, masonry(fr, brick), PANES, (224, 206, 180), t=0.16,
                   z=0.3, z0=0.08, w=0.4, h=0.56, sill=0.24, top=0.98)
    tiles = (172, 90, 58)
    side = along(fr, 0, 0, 90)
    pitched(model, side, -0.95, 1.05, 0.12, 0.95, 1.0, 1.24, wall, tiles,
            wall_colour=brick, hip=0.36)
    pitched(model, fr, -0.6, 0.02, -0.28, 0.38, 1.0, 1.24, wall, tiles,
            wall_colour=brick)
    cornice(model, fr, -0.95, -0.12, -0.95, 1.05, 0.94, (222, 200, 170))
    for p in (-0.55, 0.65):
        stack(model, fr, -0.54, p, 1.1, 1.36, w=0.07, colour=(110, 62, 50))
    arch_door(model, fr, (0.02, -0.03), (0.02, 0.13), (-1, 0), 0.3,
              (84, 50, 38), (226, 208, 182))
    steps(model, fr, 0.02, 0.14, -0.08, 0.18, 0.04, n=3)
    # The covered playground, climbing frame, sand pit.
    f = along(fr, 0.62, -0.72)
    for s in (-0.26, 0.26):
        for p in (-0.26, 0.26):
            add_beam(model, f.world(s, p, 0), f.world(s, p, 0.17), 0.024,
                     (120, 80, 52))
    pitched(model, f, -0.28, 0.28, -0.28, 0.28, 0.17, 0.28,
            sheeting(f, (150, 50, 42)), (184, 46, 40), z0=0.165,
            wall_colour=(150, 50, 42), tiles=seams)
    add_block(model, f, -0.28, -0.24, -0.26, 0.26, 0.0, 0.17, (128, 84, 58),
              side_shader=sheeting(f, (128, 84, 58)))
    swing(model, fr, 0.62, 0.35, a=10, colour=(226, 180, 50))
    slide(model, fr, 0.42, 0.75, a=20, colour=(60, 120, 200))
    add_frustum(model, fr, 0.88, 0.85, 0.15, 0.15, 0.0, 0.03, (190, 60, 44),
                n=10)
    add_frustum(model, fr, 0.88, 0.85, 0.13, 0.13, 0.03, 0.033, (226, 206, 150),
                n=10)
    add_beam(model, fr.world(0.88, 0.85, 0), fr.world(0.88, 0.85, 0.17), 0.012,
             WHITE)
    add_frustum(model, fr, 0.88, 0.85, 0.15, 0.01, 0.17, 0.24, (240, 196, 60),
                n=10)
    c = [fr.world(s, p, 0)[:2] for s, p in rect(0.2, 1.14, -1.14, 1.14)]
    fence(model, [(c[0], c[1]), (c[1], c[2]), (c[2], c[3])], (110, 66, 46),
          h=0.09, post_every=0.08)
    hedge(model, fr, -1.12, 0.15, 1.14, 1.2)
    for s, p, h in ((-0.2, -1.1, 0.5), (0.05, 1.0, 0.4), (-1.1, -1.05, 0.55)):
        leafy(model, fr, s, p, h, seed=8, colour=(60, 100, 46))
    for k, (s, p) in enumerate(((0.75, 0.1), (0.9, -0.2), (0.35, -0.3),
                                (0.75, 0.7), (0.55, -0.05), (0.98, 0.45))):
        person(model, fr, s, p, k=k)
    lantern(model, fr, 1.2, 0.0)
    return model


# --- High schools -------------------------------------------------------------

def high_1():
    model = Model()
    fr, hs, hp = P33
    plot_ground(model, P33, D33, yard(fr, ASPHALT, zones=(
        (0.05, 0.75, -0.6, 0.6, GRASS), (-0.9, 1.0, -1.73, -1.3, COBBLE),
        (-2.0, -1.72, -1.73, 1.73, GRASS)),
        lines=bay_lines(-1.4, 0.8, 1.72, 11, half=0.16)))
    cream = (222, 206, 160)
    wall = windows(fr, masonry(fr, cream, vary=0.14), PANES, (150, 140, 120),
                   t=0.22, z=0.29, z0=0.02, w=0.44, h=0.42, sill=0.36, top=1.14)
    maroon = (92, 44, 40)
    top = 1.18
    # A long bar and three wings behind it.
    blocks = ((-0.75, 0.0, -1.2, 1.6),)
    blocks += tuple((-1.65, -0.75, p, p + 0.62) for p in (-1.2, -0.11, 0.98))
    for s0, s1, p0, p1 in blocks:
        flat_block(model, fr, s0, s1, p0, p1, top, wall, roof=maroon,
                   parapet=0.05, wall_colour=cream)
    roof_units(model, fr, ((-0.4, -0.9), (-0.4, 0.2), (-0.38, 1.2)), top,
               size=0.1)
    for s, p in ((-1.3, -0.95), (-1.3, 0.2), (-1.2, 1.3), (-0.2, 0.6)):
        add_frustum(model, fr, s, p, 0.03, 0.03, top, top + 0.07, WHITE, n=8)
    add_block(model, fr, 0.0, 0.24, -0.18, 0.18, 0.0, 0.32, cream,
              side_shader=curtain(fr, (90, 120, 150), WHITE, t=0.09, z=0.16),
              top_shader=felt(fr, maroon))
    wall_sign(model, fr, "SCHOOL", (0.0, 0.24), "p", 1, 0.33, dot=0.013,
              board=(60, 80, 130))
    steps(model, fr, 0.24, 0.36, -0.14, 0.14, 0.03, n=2)
    for k in range(3):
        wall_quad(model, fr, (-1.5 + 0.4 * k, -1.2), (-1.38 + 0.4 * k, -1.2),
                  0.0, 0.2, 0.012, (90, 96, 110), (0, 1))
    for p in (-0.45, 0.45):
        poplar(model, fr, 0.42, p, 0.85, colour=(76, 128, 48))
        hedge(model, fr, 0.62, 0.68, p - 0.13, p + 0.13)
    # Flower tubs and saplings along the side, bicycle shelter in front.
    for k in range(5):
        s = -0.8 + 0.42 * k
        bed(model, fr, s - 0.07, s + 0.07, -1.62, -1.48, (170, 60, 170),
            (200, 90, 190), rim=False, h=0.06)
        poplar(model, fr, s + 0.2, -1.5, 0.28)
    f = along(fr, 1.2, -1.3)
    vaulted(model, f, -0.24, 0.24, -0.2, 0.2, 0.12, 0.09,
            curtain(f, (196, 204, 208), WHITE, t=0.08, z=0.12), (216, 220, 222),
            wall_colour=(196, 204, 208), n=8)
    parked(model, fr, [(1.72, -1.3 + 0.2 * k) for k in (1, 2, 3, 5, 6, 9, 10)],
           seed=6)
    motorcar(model, fr, 1.12, 0.9, (226, 190, 50), a=90)
    motorcar(model, fr, 0.95, -0.75, (180, 44, 38), a=90, kind="old")
    for s, p, a in ((1.5, -1.6, 0), (1.5, -0.3, 0), (1.5, 1.0, 0),
                    (0.3, 1.5, 0)):
        street_lamp(model, fr, s, p, 0.45, a=a)
    for k, (s, p) in enumerate(((0.45, 0.0), (0.6, 0.15), (0.8, -0.1),
                                (1.0, 0.3), (0.3, -0.9), (1.35, -0.9))):
        person(model, fr, s, p, k=k)
    fence(model, [(fr.world(1.95, -1.68, 0)[:2], fr.world(1.95, 1.3, 0)[:2]),
                  (fr.world(-0.9, -1.68, 0)[:2], fr.world(1.95, -1.68, 0)[:2])],
          WHITE, h=0.05)
    for s, p in ((-1.86, -1.4), (-1.86, -0.4), (-1.86, 0.7), (-1.86, 1.5)):
        leafy(model, fr, s, p, 0.5, seed=1)
    return model


def high_2():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, COBBLE, setts=0.07, discs=(
        (0.0, 0.0, 0.34, GRASS),)))
    stone = (212, 196, 184)
    wall = windows(fr, render_coat(fr, stone), PANES, (236, 226, 214), t=0.17,
                   z=0.27, z0=0.03, w=0.34, h=0.5, sill=0.28, top=0.82)
    slate = (86, 98, 98)
    side = along(fr, 0, 0, 90)
    o, i = 1.16, 0.52
    for f in (fr, side):
        for b in (-1, 1):
            p0, p1 = sorted((b * o, b * i))
            pitched(model, f, -o, o, p0, p1, 0.84, 1.2, wall, slate,
                    wall_colour=stone, hip=0.32)
    for z in (0.28, 0.8):
        for f in (fr, side):
            for b in (-1, 1):
                p0, p1 = sorted((b * o, b * i))
                cornice(model, f, -o, o, p0, p1, z, (232, 220, 206), out=0.012,
                        h=0.022)
    # Curved gables over the gates, dormers and chimneys along the roofs.
    for f, sgn in ((fr, 1), (fr, -1), (side, 1), (side, -1)):
        g = along(f, 0, 0, 0 if sgn > 0 else 180)
        add_block(model, g, 1.12, 1.18, -0.24, 0.24, 0.0, 0.92, stone,
                  side_shader=windows(g, render_coat(g, stone), PANES,
                                      (236, 226, 214), t=0.16, z=0.27,
                                      z0=0.3, w=0.4, h=0.5, sill=0.28,
                                      top=0.85))
        for a, b in ((0.24, 0.05), (0.19, 0.05), (0.12, 0.05)):
            z = 0.92 + (0.24 - a) * 0.95
            add_block(model, g, 1.1, 1.18, -a, a, z, z + b, stone)
        arch_door(model, g, (1.18, -0.075), (1.18, 0.075), (-1, 0), 0.25,
                  (82, 50, 42), (236, 226, 214))
        for p in (-0.85, -0.5, 0.5, 0.85):
            dormer(model, g, 1.09, p, 0.89, 0, (226, 212, 200), slate, w=0.12,
                   h=0.14, depth=0.24)
        for p in (-0.62, 0.62):
            stack(model, g, 0.84, p, 1.1, 1.33, w=0.045,
                  colour=(214, 196, 184))
    for s, p in ((0.15, 0.15), (-0.18, 0.05), (0.05, -0.2)):
        poplar(model, fr, s, p, 0.95, colour=(84, 136, 48))
    return model


# --- Unite d'habitation -------------------------------------------------------

def loggias(fr, *, t=0.105, z=0.17, z0=0.24, top=9.0):
    """Le Corbusier's facade: deep loggias between white fins, their
    side walls in primary colours."""
    paints = np.array(((206, 60, 44), (232, 190, 60), (60, 104, 170),
                       (66, 140, 110), (70, 78, 90), (70, 78, 90),
                       (88, 100, 112)), float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        a, b = (s + p) / t, (wz - z0) / z
        ia, ib = np.floor(a).astype(int), np.floor(b).astype(int)
        n = hash_noise01((ia & 0xffff).astype(np.uint32),
                         (ib & 0xffff).astype(np.uint32))
        fa, fb = a - ia, b - ib
        rgb = paints[np.minimum((n * len(paints)).astype(int), len(paints) - 1)]
        rgb = np.where((fb < 0.42)[:, None], (196, 194, 186), rgb)
        inner = (fb >= 0.42) & (fa > 0.45)
        rgb = np.where(inner[:, None], np.array((54, 66, 84), float)
                       * (0.8 + 0.6 * n)[:, None], rgb)
        rgb = np.where(((fa < 0.17) | (fb < 0.12))[:, None], (214, 212, 204),
                       rgb)
        rgb = np.where((wz > top)[:, None], (206, 204, 196), rgb)
        return rgb.astype(float), np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def radiant():
    model = Model()
    fr, hs, hp = P33
    plot_ground(model, P33, D33, yard(fr, (104, 128, 62), blotch=0.3, zones=(
        (1.2, 1.95, -1.65, -0.2, ASPHALT), (0.45, 1.25, -0.75, -0.45, PAVING),
        (-1.95, 1.95, -0.75, -0.62, PAVING)),
        lines=bay_lines(-1.5, -0.5, 1.55, 5)))
    conc = (196, 194, 186)
    s0, s1, p0, p1 = -0.95, -0.2, -1.62, 1.62
    top = 2.3
    # Pilotis, the slab on them, the blank end wall, the roof terrace.
    for k in range(8):
        p = p0 + 0.14 + (p1 - p0 - 0.28) * k / 7
        for s in (s0 + 0.14, s1 - 0.14):
            ring_solid(model, fr, rect(s - 0.045, s + 0.045, p - 0.05, p + 0.05),
                       0.0, rect(s - 0.075, s + 0.075, p - 0.07, p + 0.07), 0.24,
                       conc)
    add_block(model, fr, s0, s1, p0, p1, 0.24, top, conc, side_shader=loggias(fr),
              top_shader=felt(fr, (176, 166, 156)))
    blank = render_coat(fr, (150, 148, 144))
    mid = -0.05
    for p in (p0, p1):
        a, b = sorted((p, p + (0.012 if p > 0 else -0.012)))
        add_block(model, fr, s0, s1, a, b, 0.24, top, (150, 148, 144),
                  side_shader=blank)
    for s in (s0, s1):
        a, b = sorted((s, s + (0.014 if s > -0.5 else -0.014)))
        add_block(model, fr, a, b, mid - 0.16, mid + 0.16, 0.24, top,
                  (206, 204, 198), side_shader=windows(
                      fr, render_coat(fr, (206, 204, 198)), PANES, WHITE,
                      t=0.11, z=0.17, z0=0.24, w=0.4, h=0.5, sill=0.3))
    for a in ((s0, s1, p0, p0 + 0.03), (s0, s1, p1 - 0.03, p1),
              (s0, s0 + 0.03, p0, p1), (s1 - 0.03, s1, p0, p1)):
        add_block(model, fr, *a, top, top + 0.07, conc)
    add_block(model, fr, -0.8, -0.35, -1.2, -0.35, top, top + 0.12,
              (96, 98, 102), side_shader=curtain(fr, (110, 130, 150), WHITE,
                                                 t=0.1, z=0.13, z0=top))
    add_block(model, fr, -0.72, -0.4, -0.18, 0.18, top, top + 0.27, conc,
              side_shader=render_coat(fr, conc))
    ring_solid(model, fr, rect(-0.7, -0.5, 0.62, 0.82), top,
               rect(-0.76, -0.44, 0.56, 0.88), top + 0.24, conc)
    vaulted(model, along(fr, 0, 0, 90), 1.1, 1.45, 0.4, 0.75, top, 0.13,
            render_coat(fr, conc), conc, wall_colour=conc, n=8)
    add_block(model, fr, -0.2, 0.12, -0.24, 0.14, 0.22, 0.25, conc)
    for p in (-0.2, 0.1):
        add_beam(model, fr.world(0.09, p, 0), fr.world(0.09, p, 0.22), 0.03, conc)
    # The park round it.
    parked(model, fr, [(1.55, -1.4), (1.55, -1.2), (1.55, -0.8)], seed=4)
    street_lamp(model, fr, 1.2, -0.25)
    street_lamp(model, fr, 1.2, -1.6)
    trees = ((0.4, 0.3, 0), (0.7, 0.75, 1), (0.35, 1.0, 0), (1.0, 0.2, 2),
             (1.35, 0.6, 1), (1.6, 1.2, 2), (0.95, 1.35, 1), (0.45, 1.55, 0),
             (1.75, 0.2, 2), (0.3, -1.2, 0), (0.7, -1.5, 2), (-1.45, -1.3, 2),
             (-1.6, -0.3, 1), (-1.35, 0.5, 0), (-1.6, 1.25, 2), (1.3, 1.55, 0))
    for k, (s, p, kind) in enumerate(trees):
        if kind == 0:
            poplar(model, fr, s, p, 0.62)
        elif kind == 1:
            fir(model, fr, s, p, 0.55)
        else:
            leafy(model, fr, s, p, 0.55, seed=k)
    for s, p in ((0.95, -0.2), (1.8, 0.7), (0.65, 0.05), (0.2, -0.95)):
        shrub(model, fr, s, p, 0.09)
    for k, (s, p) in enumerate(((0.3, -0.55), (0.7, -0.6), (1.1, -0.5))):
        person(model, fr, s, p, k=k)
    bench(model, fr, 0.6, -0.36, a=-90)
    return model


# --- Churches -----------------------------------------------------------------

def church_05():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, (176, 134, 108), setts=0.07, zones=(
        (0.3, 1.2, 0.2, 1.2, GRASS), (-0.55, 0.22, 0.35, 1.2, ASPHALT))))
    brick, red = (190, 140, 96), (150, 44, 48)
    wall = windows(fr, masonry(fr, brick), PANES, (226, 200, 150), t=0.2, z=0.5,
                   z0=0.05, w=0.32, h=0.6, sill=0.24, top=0.5)
    p0, p1, mid = -1.12, -0.18, -0.65
    # A barrel nave, lower aisles, the great arch of the front.
    vaulted(model, fr, -0.9, 0.55, p0 + 0.12, p1 - 0.12, 0.55, 0.36, wall, red,
            wall_colour=brick, n=12)
    for a, b in ((p0, p0 + 0.14), (p1 - 0.14, p1)):
        add_block(model, fr, -0.8, 0.45, a, b, 0.0, 0.34, brick, side_shader=wall)
        add_block(model, fr, -0.82, 0.47, a - 0.015, b + 0.015, 0.34, 0.37, red)
    for k, (r, c) in enumerate(((0.4, (206, 160, 100)), (0.35, red),
                                (0.3, (226, 190, 120)), (0.25, (120, 60, 50)),
                                (0.2, (60, 48, 60)))):
        arch_door(model, fr, (0.55, mid - r), (0.55, mid + r), (-1, 0),
                  0.55 + r * 0.85, c, c, off=0.012 + 0.012 * k)
    wall_quad(model, fr, (0.57, mid - 0.07), (0.57, mid + 0.07), 0.0, 0.2, 0.05,
              (110, 66, 40), (-1, 0))
    vaulted(model, fr, 0.55, 0.78, mid - 0.12, mid + 0.12, 0.2, 0.1,
            masonry(fr, brick), red, z0=0.17, wall_colour=brick, n=8)
    for q in (-0.1, 0.1):
        add_frustum(model, fr, 0.74, mid + q, 0.02, 0.018, 0.0, 0.19, WHITE, n=8)
    steps(model, fr, 0.78, 0.9, mid - 0.16, mid + 0.16, 0.03, n=2)
    # Apse behind, the drum and onion dome over the crossing.
    add_frustum(model, fr, -0.9, mid, 0.3, 0.3, 0.0, 0.5, brick, n=14,
                side_shader=wall)
    add_spheroid(model, fr, -0.9, mid, 0.5, 0.32, red, dome=True, rings=4, n=14)
    ds = -0.15
    add_frustum(model, fr, ds, mid, 0.19, 0.17, 0.78, 1.18, brick, n=14,
                side_shader=windows(fr, masonry(fr, brick), PANES,
                                    (236, 210, 160), t=0.105, z=0.4, z0=0.8,
                                    w=0.4, h=0.5, sill=0.35))
    add_frustum(model, fr, ds, mid, 0.21, 0.21, 1.16, 1.19, GOLD, n=14)
    prof = [(0.17, 0.0), (0.225, 0.08), (0.23, 0.15), (0.17, 0.25),
            (0.08, 0.34), (0.025, 0.42), (0.004, 0.46)]
    for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
        add_frustum(model, fr, ds, mid, r0, r1, 1.19 + z0, 1.19 + z1, red, n=16,
                    material=METAL)
    add_spheroid(model, fr, ds, mid, 1.66, 0.025, GOLD, rings=4, n=8,
                 material=METAL)
    cross(model, fr, ds, mid, 1.67, 0.18, w=0.018)
    # The parish hall across the back.
    pitched(model, along(fr, 0, 0, 90), -0.15, 1.15, 0.62, 1.12, 0.4, 0.62, wall,
            red, wall_colour=brick)
    colonnade(model, fr, -0.52, 0.05, 1.1, 6, 0.0, 0.26, colour=(120, 70, 60))
    add_block(model, fr, -0.62, -0.48, -0.1, 1.15, 0.26, 0.285, (112, 104, 108))
    parked(model, fr, [(-0.2, 0.55 + 0.21 * k) for k in range(3)], seed=5)
    # The garden with a fountain.
    fountain(model, fr, 0.75, 0.7, 0.13)
    for a in ((0.36, 0.42, 0.28, 1.14), (1.08, 1.14, 0.28, 1.14),
              (0.48, 1.02, 0.28, 0.34), (0.48, 1.02, 1.08, 1.14)):
        hedge(model, fr, *a, h=0.06)
    for a, b in ((0.52, 0.45), (0.98, 0.45), (0.52, 0.95), (0.98, 0.95)):
        shrub(model, fr, a, b, 0.06, colour=(150, 90, 60))
    for s, p in ((1.0, -0.95), (1.0, -0.35), (0.3, 0.12), (1.0, 0.1),
                 (0.7, -1.1), (0.7, -0.2)):
        lantern(model, fr, s, p, 0.25)
    for k, (s, p) in enumerate(((1.0, -0.6), (1.08, -0.7), (0.95, -0.1))):
        person(model, fr, s, p, k=k)
    fir(model, fr, -1.1, 1.05, 0.5)
    leafy(model, fr, -1.1, 0.05, 0.5, seed=3)
    return model


def sacred_heart():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, PAVING, setts=0.09, zones=(
        (-1.25, -0.95, -1.25, 1.25, GRASS), (0.6, 1.25, 0.1, 1.25, ASPHALT)),
        lines=bay_lines(0.2, 1.1, 0.95, 4)))
    glass, bar = (84, 112, 176), (170, 184, 210)
    s0, s1, p0, p1, top = -0.8, 0.35, -0.55, 0.85, 0.95
    add_block(model, fr, s0, s1, p0, p1, 0.05, top, glass,
              side_shader=curtain(fr, glass, bar, t=0.1, z=0.13, z0=0.05,
                                  bar=0.14, lit=0.35), material=GLASS,
              top_shader=felt(fr, (206, 186, 156)))
    add_block(model, fr, s0 - 0.03, s1 + 0.03, p0 - 0.03, p1 + 0.03, 0.0, 0.05,
              (176, 172, 164))
    for a in ((s0, s1, p0, p0 + 0.04), (s0, s1, p1 - 0.04, p1),
              (s0, s0 + 0.04, p0, p1), (s1 - 0.04, s1, p0, p1)):
        add_block(model, fr, *a, top, top + 0.035, (190, 196, 206))
    # The two tall doors, closed, in a darker blue with their nails.
    wall_quad(model, fr, (s1, p0 + 0.06), (s1, p1 - 0.06), 0.05, 0.62, 0.008,
              (52, 78, 150), (-1, 0))
    for k in range(9):
        p = p0 + 0.1 + (p1 - p0 - 0.2) * k / 8
        wall_quad(model, fr, (s1, p - 0.007), (s1, p + 0.007), 0.05, 0.62, 0.012,
                  (130, 156, 210), (-1, 0))
    wall_quad(model, fr, (s1, 0.14), (s1, 0.16), 0.05, 0.62, 0.016,
              (226, 230, 236), (-1, 0))
    # The bell tower: a steel frame wrapped in mesh, a white cross on it.
    ts, tp, w, h = 0.55, -0.95, 0.14, 1.5
    steel = (98, 88, 84)
    for a in (-w, w):
        for b in (-w, w):
            add_beam(model, fr.world(ts + a, tp + b, 0),
                     fr.world(ts + a, tp + b, h), 0.03, steel)
    for k in range(9):
        z0, z1 = h * k / 9, h * (k + 1) / 9
        for (a, b), (c, d) in (((-w, -w), (-w, w)), ((-w, w), (w, w)),
                               ((w, w), (w, -w)), ((w, -w), (-w, -w))):
            add_beam(model, fr.world(ts + a, tp + b, z1),
                     fr.world(ts + c, tp + d, z1), 0.018, steel)
            q = (a, b, c, d) if k % 2 else (c, d, a, b)
            add_beam(model, fr.world(ts + q[0], tp + q[1], z0),
                     fr.world(ts + q[2], tp + q[3], z1), 0.012,
                     shade(steel, 1.15))
    add_block(model, fr, ts - 0.08, ts + 0.08, tp - 0.08, tp + 0.08, 1.02, 1.42,
              (58, 54, 56))
    # The cross hangs on all four sides of the bell chamber.
    for k in range(4):
        g = along(fr, ts, tp, 90 * k)
        for a, b, z0, z1 in ((-0.024, 0.024, 1.02, 1.42),
                             (-0.085, 0.085, 1.24, 1.29)):
            wall_quad(model, g, (w, a), (w, b), z0, z1, 0.03, WHITE, (-1, 0))
    for k, (s, p, hh) in enumerate((
            (-1.08, -0.9, 0.55), (-1.1, -0.3, 0.5), (-1.08, 0.35, 0.58),
            (-1.08, 0.95, 0.52), (-0.35, 1.08, 0.5), (0.3, 1.08, 0.5),
            (0.55, 0.45, 0.46), (0.55, 0.95, 0.46), (-0.5, -0.9, 0.55))):
        leafy(model, fr, s, p, hh, seed=k, colour=((70, 116, 46), (96, 136, 52),
                                                   (120, 150, 60))[k % 3])
    motorcar(model, fr, 0.95, 0.31, (150, 50, 44))
    motorcar(model, fr, 0.95, 0.76, (60, 100, 150))
    for p in (0.1, 1.15):
        street_lamp(model, fr, 1.15, p, 0.45, a=180)
    for p in (-0.3, -0.1):
        add_beam(model, fr.world(0.75, p, 0), fr.world(0.75, p, 0.55), 0.012,
                 WHITE)
    for k, (s, p) in enumerate(((0.55, -0.4), (0.7, -0.5), (1.0, -0.6))):
        person(model, fr, s, p, k=k)
    bench(model, fr, 1.0, -0.2, a=180)
    return model


# --- Museum -------------------------------------------------------------------

def museum():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, COBBLE, setts=0.07, zones=(
        (-1.0, 0.25, -1.0, 1.0, GRASS), (-0.45, -0.3, -1.0, 1.0, (196, 176, 130)),
        (-1.0, 0.25, -0.08, 0.08, (196, 176, 130)))))
    stone = (128, 120, 108)
    wall = masonry(fr, stone, h=0.045, w=0.09, vary=0.34)
    for a in ((-1.14, -1.04, -1.1, 1.1), (-1.1, 0.4, -1.14, -1.04),
              (-1.1, 0.4, 1.04, 1.14)):
        low_wall(model, fr, *a, 0.34, stone, wall)
    red = (142, 66, 52)
    round_tower(model, fr, -1.06, 1.06, 0.14, 0.95, stone, roof=red, roof_h=0.3,
                windows_at=(0.45, 0.8))
    round_tower(model, fr, -1.06, -1.06, 0.14, 0.75, stone, roof=red,
                roof_h=0.3, windows_at=(0.6,))
    round_tower(model, fr, 0.35, -1.08, 0.12, 0.62, stone, roof=red,
                roof_h=0.28, windows_at=(0.45,))
    # The gallery across the front, a raised lantern over each hall.
    timber = (150, 92, 76)
    lit = windows(fr, masonry(fr, timber), PANES, (232, 220, 198), t=0.155,
                  z=0.25, z0=0.05, w=0.42, h=0.5, sill=0.3)
    side = along(fr, 0, 0, 90)
    pitched(model, side, -0.92, 1.12, -0.98, -0.3, 0.55, 0.82, lit, red,
            wall_colour=timber)
    for q in (-0.45, 0.62):
        pitched(model, side, q - 0.2, q + 0.2, -0.8, -0.48, 0.86, 0.98, lit, red,
                z0=0.7, wall_colour=timber)
        pitched(model, fr, 0.7, 1.08, q - 0.2, q + 0.2, 0.55, 0.76, lit, red,
                wall_colour=timber)
        arch_door(model, fr, (1.08, q - 0.05), (1.08, q + 0.05), (-1, 0), 0.22,
                  (72, 44, 34), (232, 220, 198))
    for q in (-0.82, 0.08, 1.0):
        stack(model, fr, 0.62, q, 0.72, 0.96, colour=(120, 64, 52))
    # Trees and the well in the yard.
    for k, (s, p, h) in enumerate(((-0.75, -0.65, 0.55), (-0.75, 0.55, 0.6),
                                   (-0.1, -0.7, 0.5), (-0.05, 0.75, 0.52),
                                   (-0.8, -0.2, 0.46), (0.0, 0.35, 0.44))):
        leafy(model, fr, s, p, h, seed=k, colour=(76, 150, 52))
    add_frustum(model, fr, -0.37, 0.0, 0.1, 0.1, 0.0, 0.07, stone, n=12)
    add_frustum(model, fr, -0.37, 0.0, 0.13, 0.02, 0.18, 0.26, (196, 130, 60),
                n=10)
    for d in (-0.08, 0.08):
        add_beam(model, fr.world(-0.37, d, 0), fr.world(-0.37, d, 0.19), 0.014,
                 (90, 66, 44))
    for k, (s, p) in enumerate(((1.15, 0.1), (1.12, -0.2), (-0.3, 0.5))):
        person(model, fr, s, p, k=k)
    lantern(model, fr, 1.17, 0.95)
    lantern(model, fr, 1.17, -0.95)
    return model


# --- Court house --------------------------------------------------------------

def courthouse():
    model = Model()
    fr, hs, hp = P33
    plot_ground(model, P33, D33, yard(fr, GRASS, zones=(
        (1.15, 1.95, -0.42, 0.42, PAVING), (-0.35, 0.35, -1.73, -1.2, PAVING),
        (1.05, 1.25, -1.5, 1.5, PAVING), (-1.5, 1.25, -1.45, -1.25, PAVING))))
    brick, stone = (198, 118, 68), (222, 216, 202)
    base = render_coat(fr, stone)
    wall = windows(fr, masonry(fr, brick, vary=0.18), PANES, stone, t=0.18,
                   z=0.34, z0=0.24, w=0.4, h=0.52, sill=0.24, top=0.92)
    top = 1.0
    roof = (150, 128, 112)

    def wing(s0, s1, p0, p1, t=top):
        add_block(model, fr, s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015, 0.0,
                  0.24, stone, side_shader=windows(
                      fr, base, PANES, stone, t=0.18, z=0.24, z0=0.0, w=0.36,
                      h=0.4, sill=0.34))
        flat_block(model, fr, s0, s1, p0, p1, t, wall, z0=0.24, roof=roof,
                   parapet=0.0, wall_colour=brick)
        cornice(model, fr, s0, s1, p0, p1, 0.56, stone, out=0.01, h=0.018)
        # Cornice, and a balustrade round the roof.
        for a in ((s0 - 0.03, s1 + 0.03, p0 - 0.03, p0 + 0.03),
                  (s0 - 0.03, s1 + 0.03, p1 - 0.03, p1 + 0.03),
                  (s0 - 0.03, s0 + 0.03, p0, p1), (s1 - 0.03, s1 + 0.03, p0, p1)):
            add_block(model, fr, *a, t - 0.04, t + 0.03, stone)
            add_block(model, fr, a[0] + 0.012, a[1] - 0.012, a[2] + 0.012,
                      a[3] - 0.012, t + 0.03, t + 0.085, stone,
                      side_shader=sheeting(fr, stone, pitch=0.04, depth=0.35))
        for s in (s0, s1):
            for p in (p0, p1):
                add_block(model, fr, s - 0.035, s + 0.035, p - 0.035, p + 0.035,
                          t, t + 0.11, stone)
    # A cross-shaped plan: the main block, four corner pavilions.
    wing(-1.35, 0.7, -0.8, 0.8)
    wing(-0.95, 0.35, -1.12, 1.12)
    for s0, s1 in ((-1.6, -0.95), (0.35, 0.98)):
        for p0, p1 in ((-1.3, -0.7), (0.7, 1.3)):
            wing(s0, s1, p0, p1)
    # The portico in front, a smaller one at each side.
    colonnade(model, fr, 0.96, -0.52, 0.52, 6, 0.12, 0.62, r=0.034)
    add_block(model, fr, 0.68, 1.02, -0.6, 0.6, 0.0, 0.12, stone)
    add_block(model, fr, 0.68, 1.03, -0.6, 0.6, 0.62, 0.7, stone)
    pitched(model, fr, 0.68, 1.02, -0.56, 0.56, 0.7, 0.88, base, (176, 160, 146),
            z0=0.69, wall_colour=stone, over=0.03)
    steps(model, fr, 1.02, 1.24, -0.45, 0.45, 0.12, n=5)
    arch_door(model, fr, (0.705, -0.08), (0.705, 0.08), (-1, 0), 0.42,
              (70, 44, 34), stone)
    for side in (-1, 1):
        g = along(fr, -0.3, 0, 90 * side)
        colonnade(model, g, 1.26, -0.3, 0.3, 4, 0.08, 0.56, r=0.03)
        add_block(model, g, 1.1, 1.32, -0.36, 0.36, 0.0, 0.08, stone)
        add_block(model, g, 1.1, 1.32, -0.36, 0.36, 0.56, 0.64, stone)
        steps(model, g, 1.32, 1.44, -0.25, 0.25, 0.08, n=3)
        arch_door(model, g, (1.13, -0.07), (1.13, 0.07), (-1, 0), 0.36,
                  (70, 44, 34), stone)
    # The dome on its drum.
    c = -0.3
    add_frustum(model, fr, c, 0, 0.36, 0.36, top, top + 0.07, stone, n=20)
    add_frustum(model, fr, c, 0, 0.29, 0.29, top + 0.07, top + 0.25, stone, n=20,
                side_shader=windows(fr, base, PANES, stone, t=0.085, z=0.18,
                                    z0=top + 0.07, w=0.4, h=0.55, sill=0.25))
    add_frustum(model, fr, c, 0, 0.32, 0.32, top + 0.25, top + 0.28, stone, n=20)
    add_spheroid(model, fr, c, 0, top + 0.28, 0.28, (206, 92, 38), dome=True,
                 rise=0.95, rings=7, n=20, material=METAL)
    add_frustum(model, fr, c, 0, 0.04, 0.035, top + 0.54, top + 0.62, GOLD, n=8)
    add_beam(model, fr.world(c, 0, top + 0.6), fr.world(c, 0, top + 0.86), 0.012,
             GOLD)
    for s, p in ((-0.85, 0.45), (-0.85, -0.45), (0.3, 0.5), (0.3, -0.5)):
        ring_solid(model, fr, rect(s - 0.11, s + 0.11, p - 0.08, p + 0.08), top,
                   rect(s - 0.03, s + 0.03, p - 0.02, p + 0.02), top + 0.08,
                   (110, 160, 170), material=GLASS)
    for s, p in ((-1.25, 0.0), (0.05, 0.85), (0.05, -0.85), (-0.7, 0.9)):
        stack(model, fr, s, p, top, top + 0.24, w=0.055, colour=(206, 116, 60),
              pots=3)
    # Statues, trees, benches.
    for s, p in ((1.5, -0.55), (1.5, 0.55)):
        add_block(model, fr, s - 0.05, s + 0.05, p - 0.05, p + 0.05, 0.0, 0.16,
                  stone)
        add_frustum(model, fr, s, p, 0.03, 0.022, 0.16, 0.34, (110, 124, 110),
                    n=8)
        add_spheroid(model, fr, s, p, 0.36, 0.022, (110, 124, 110), rings=4, n=8)
    for s, p in ((1.35, -0.95), (1.35, 0.95), (0.55, -1.5), (-1.2, -1.55),
                 (-1.75, 0.0), (0.6, 1.5), (-1.1, 1.5)):
        poplar(model, fr, s, p, 0.45, colour=(66, 120, 66))
    for s, p, colour in ((1.7, -1.4, (120, 52, 58)), (1.7, 1.4, (150, 128, 74)),
                         (-1.75, -1.4, (58, 86, 44)), (-1.75, 1.4, (70, 110, 48))):
        leafy(model, fr, s, p, 0.68, colour=colour, seed=2)
    for s, p, a in ((1.55, -0.95, 0), (1.55, 0.95, 0)):
        bench(model, fr, s, p, a=a, colour=(180, 40, 36))
    for p in (-0.42, 0.42):
        lantern(model, fr, 1.8, p)
    for k, (s, p) in enumerate(((1.4, 0.1), (1.6, -0.15), (1.75, 0.2),
                                (1.12, 0.1))):
        person(model, fr, s, p, k=k)
    return model


SITES = {
    "Firestation": Site("city/firestation", D12, firestation, winter=True),
    "library_holy_genevieve": Site("city/library_holy_genevieve", D22, library,
                                   P22, winter=True),
    "ELEMENTARY_SCHOOL_1": Site("city/elementary_school_1", D32, elementary_1,
                                P32, winter=True),
    "ELEMENTARY_SCHOOL_2": Site("city/elementary_school_2", D22, elementary_2,
                                P22, winter=True),
    "HIGH_SCHOOL_1": Site("city/high_school_1", D33, high_1, P33, winter=True),
    "HIGH_SCHOOL_2": Site("city/high_school_2", D22, high_2, P22, winter=True),
    "radiant_house": Site("city/radiant_house", D33, radiant, P33, winter=True),
    "CHURCH_05": Site("city/church_05", D22, church_05, P22, winter=True),
    "Sacred_heart_church": Site("city/sacred_heart_munchen", D22, sacred_heart,
                                P22, winter=True),
    "MUSEUM_0": Site("city/no-winter/museum_0", D22, museum, P22),
    "rmax_courthouse": Site("city/no-winter/rmax_courthouse", D33, courthouse,
                            P33),
}


if __name__ == "__main__":
    main(SITES, SPECIAL_DIR)
