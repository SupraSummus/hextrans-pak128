"""3D models of pak128's bakery, brewery, canneries, meat packing plant
and chicken farm for the hex grid.

Each stands on the plot its `Dims` have in `props.PLOTS`, a rectangle
inside the hex outline, `s` towards its front.

    python3 -m factories.hex_food_plants.scene
    python3 -m factories.hex_food_plants.scene --preview sheet.png
"""
from __future__ import annotations

import random
from pathlib import Path

from tools.threed.building_kit import (
    add_beam, ground, plot_corners, wall_quad)
from tools.threed.factory_kit import (
    chimney, crate_stack, fence_round, fenced_plot)
from tools.threed.props import (
    along, dock_door, fir, flat_block, hedge, leafy, motorcar, parked, person,
    pipe, pitched, plot_of, poplar, roof_units, shrub, silo, steel_tank,
    street_lamp, truck, vaulted, wall_sign)
from tools.threed.render import Model
from tools.threed.sites import Site, main
from tools.threed.solids import add_block, add_frustum
from tools.threed.textures import (
    felt, masonry, render_coat, seams, sheeting, water, windows, yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent

COBBLE = (158, 154, 144)
ASPHALT = (88, 88, 92)
LINE = (224, 222, 210)
GRASS = (92, 128, 58)
GLASS = (62, 80, 108)
WHITE = (232, 230, 222)


def bays(s0, s1, p, n, *, across=False, length=0.17):
    """White lines round `n` parking bays from `s0` to `s1`, the bays
    crossing the line `p`."""
    out = []
    for k in range(n + 1):
        t = s0 + (s1 - s0) * k / n
        a, b = p - length, p + length
        out.append((a, t, b, t, 0.014, LINE) if across
                   else (t, a, t, b, 0.014, LINE))
    return out


# --- Bakery -------------------------------------------------------------------

BAKERY_DIMS = (3, 3)
BAKERY = plot_of(BAKERY_DIMS)


def bakery():
    model = Model()
    fr, hs, hp = BAKERY
    lot = [(1.0, 1.92, -1.65, 1.65, ASPHALT)]
    ground(model, yard(fr, COBBLE, zones=lot, setts=0.07,
                       lines=bays(-1.5, 0.9, 1.25, 12, across=True)),
           BAKERY_DIMS, plot_corners(fr, hs, hp))
    brick = masonry(fr, (196, 178, 146))
    wall = windows(fr, brick, GLASS, WHITE, t=0.24, z=0.3, z0=0.05, w=0.42,
                   h=0.4, sill=0.38, top=0.34)
    # Two brick blocks and the long bakehouse behind them.
    for s0, s1, p0, p1, top, w in (
            (-1.75, -0.15, -1.45, 1.45, 0.46, brick),
            (-0.15, 0.55, -1.5, -0.75, 0.56, wall),
            (-0.35, 0.5, 0.25, 1.5, 0.62, wall)):
        flat_block(model, fr, s0, s1, p0, p1, top, w, roof=(124, 122, 118),
                   wall_colour=(196, 178, 146))
        add_block(model, fr, s0 - 0.006, s1 + 0.006, p0 - 0.006, p1 + 0.006,
                  0.36, 0.4, (176, 44, 38))
    roof_units(model, fr, ((-0.05, -1.2), (0.3, -1.0)), 0.56)
    roof_units(model, fr, ((-0.1, 0.55), (0.15, 1.1), (-0.15, 1.2)), 0.62)
    roof_units(model, fr, ((-1.4, -0.9), (-0.8, 0.1), (-1.3, 0.5)), 0.46,
               size=0.1)
    for p in (-0.45, -0.3, -0.15):
        add_frustum(model, fr, -0.6, p, 0.04, 0.04, 0.46, 0.66, (182, 184, 186),
                    n=10)
        add_frustum(model, fr, -0.6, p, 0.06, 0.02, 0.66, 0.7, (150, 152, 156),
                    n=10)
    # Shop front between the wings.
    add_block(model, fr, -0.2, -0.05, -0.72, 0.22, 0.0, 0.34, (212, 208, 196))
    for k in range(5):
        wall_quad(model, fr, (-0.05, -0.68 + k * 0.18),
                  (-0.05, -0.53 + k * 0.18), 0.05, 0.28, 0.008,
                  (120, 156, 190), (-1, 0))
    add_block(model, fr, -0.06, 0.12, -0.72, 0.22, 0.32, 0.345, (176, 44, 38))
    wall_sign(model, fr, "BAKERY", (0.88, 0.5), "p", 1, 0.43, dot=0.024)
    mouth = chimney(model, fr, -1.5, -1.25, 1.55, r0=0.085, r1=0.06)
    chimney(model, fr, -1.5, 1.2, 1.4, r0=0.08, r1=0.055)
    dock_door(model, fr, (0.55, -1.4), (0.55, -1.15), (-1, 0))
    dock_door(model, fr, (0.55, -1.08), (0.55, -0.83), (-1, 0))
    truck(model, fr, 0.82, -1.27, cab=(48, 90, 170))
    crate_stack(model, fr, 0.72, -0.62, n=2)
    crate_stack(model, fr, 0.86, -0.48, n=1)
    parked(model, fr, [(1.25, -1.4 + 0.2 * k) for k in (0, 1, 3, 4, 7, 8, 10)],
           seed=3)
    for p in (-1.1, -0.2, 0.7, 1.5):
        poplar(model, fr, 1.8, p, 0.5, colour=(64, 112, 52))
    for p in (-0.55, -0.35, -0.15, 0.05):
        shrub(model, fr, 0.3, p, 0.07)
    person(model, fr, 0.35, -0.25, k=1)
    person(model, fr, 0.7, 0.4, k=4)
    street_lamp(model, fr, 1.0, 0.0)
    street_lamp(model, fr, 1.0, 1.55)
    return model, mouth


# --- Brewery ------------------------------------------------------------------

BREWERY_DIMS = (4, 4)
BREWERY = plot_of(BREWERY_DIMS)
LIME = (226, 222, 212)
CLAY_TILES = (168, 72, 50)


def brewery():
    model = Model()
    fr, hs, hp = BREWERY
    ground(model, yard(fr, (166, 162, 156), setts=0.08,
                       discs=((0.6, 0.2, 0.5, (140, 136, 132)),)),
           BREWERY_DIMS, plot_corners(fr, hs, hp))
    lime = render_coat(fr, LIME)
    tall = windows(fr, lime, (58, 70, 104), (176, 172, 164), t=0.28, z=0.62,
                   z0=0.05, w=0.3, h=0.55, sill=0.25, top=0.6)
    # The malting tower in the back corner, a brewhouse along the back,
    # a bottling hall down the right side.
    s0, s1, p0, p1 = -2.55, -1.45, 0.85, 2.0
    tower = windows(fr, lime, (58, 70, 104), (176, 172, 164), t=0.32, z=0.4,
                    z0=0.1, w=0.3, h=0.42, sill=0.3, top=1.5)
    flat_block(model, fr, s0, s1, p0, p1, 1.62, tower, roof=(140, 138, 134),
               parapet=0.09, wall_colour=LIME)
    add_block(model, fr, s0 - 0.03, s1 + 0.03, p0 - 0.03, p1 + 0.03, 1.5, 1.55,
              (204, 198, 186))
    add_block(model, fr, -2.25, -1.75, 1.15, 1.7, 1.62, 1.72, (176, 174, 168),
              top_shader=felt(fr, (92, 104, 96)))
    hall = along(fr, 0, 0, 90)           # its `s` runs along `p`
    pitched(model, hall, -1.95, 0.85, 1.55, 2.45, 0.66, 1.05, tall,
            CLAY_TILES, wall_colour=LIME)
    pitched(model, fr, -1.45, 1.15, 1.05, 1.95, 0.66, 1.05, tall, CLAY_TILES,
            wall_colour=LIME)
    for s, p in ((-0.9, 1.35), (0.3, 1.35)):
        for d in (-0.07, 0.0, 0.07):
            add_frustum(model, fr, s, p + d, 0.032, 0.03, 0.85, 1.28,
                        (150, 132, 112), n=8)
    # The board on the brewhouse roof, the gate under it.
    f = along(fr, -1.62, -0.55)
    for q in (-0.5, 0.5):
        add_beam(model, f.world(-0.08, q, 0.7), f.world(0.0, q, 1.12), 0.02,
                 (60, 52, 46))
    wall_sign(model, fr, "ACME", (-0.55, -1.62), "p", 1, 1.05, dot=0.032,
              ink=(40, 32, 28), board=(226, 206, 160))
    wall_sign(model, fr, "BREWERY", (-0.55, -1.62), "p", 1, 0.76, dot=0.032,
              ink=(40, 32, 28), board=(226, 206, 160))
    wall_quad(model, fr, (-1.55, -0.72), (-1.55, -0.38), 0.0, 0.36, 0.01,
              (150, 40, 44), (-1, 0))
    add_block(model, fr, -1.55, -1.3, -1.7, -0.9, 0.3, 0.325, (150, 168, 196))
    # Grain silos on the left, lager tanks on the right.
    for s in (-0.75, -0.3):
        silo(model, fr, s, -1.8, 0.21, 1.15, (216, 212, 200), cone=0.7,
             material=None)
        for d in (-0.02, 0.02):
            add_beam(model, fr.world(s + 0.215, -1.8 + d, 0),
                     fr.world(s + 0.215, -1.8 + d, 1.15), 0.01, (70, 70, 72))
    for i in range(3):
        for j in range(3):
            s, p = 1.5 + i * 0.26, 1.25 + j * 0.27
            for a, b in ((-0.07, -0.07), (0.07, 0.07), (0.07, -0.07)):
                add_beam(model, fr.world(s + a, p + b, 0),
                         fr.world(s + a, p + b, 0.2), 0.016, (120, 124, 130))
            silo(model, fr, s, p, 0.115, 0.62, (222, 224, 222), z0=0.18,
                 cone=0.45, n=14, bands=2)
            add_frustum(model, fr, s, p, 0.118, 0.118, 0.34, 0.42,
                        (222, 180, 60), n=14)
    # The old stone store at the front, the porter's hut, the wall.
    rubble = masonry(fr, (150, 138, 124), h=0.06, w=0.1, vary=0.42)
    pitched(model, along(fr, 0, 0, 90), -2.0, -0.35, -2.55, -1.75, 0.42, 0.82,
            windows(fr, rubble, (80, 112, 104), (196, 200, 190), t=0.4, z=0.42,
                    z0=0.0, w=0.3, h=0.5, sill=0.28),
            (132, 134, 128), wall_colour=(150, 138, 124))
    pitched(model, fr, 2.0, 2.3, 0.25, 0.6, 0.22, 0.32,
            sheeting(fr, (128, 82, 52), pitch=0.04), (134, 136, 140),
            wall_colour=(128, 82, 52), tiles=seams)
    for a in ((-2.7, -2.62, -2.1, 0.8), (-2.7, 2.7, -2.13, -2.05),
              (2.62, 2.7, 0.85, 2.13), (1.15, 2.7, 2.05, 2.13)):
        add_block(model, fr, *a, 0.0, 0.17, (214, 208, 190),
                  side_shader=render_coat(fr, (214, 208, 190)))
    truck(model, fr, -0.75, -0.35, a=70, cab=(170, 40, 36),
          colour=(150, 44, 38))
    truck(model, fr, 0.2, 0.55, a=20, cab=(48, 120, 66), colour=(58, 130, 72))
    truck(model, fr, 1.35, 0.45, a=-10, cab=(70, 120, 180), load="flat")
    for k in range(4):
        add_frustum(model, fr, 1.2 + 0.07 * k, 0.45, 0.035, 0.035, 0.06, 0.13,
                    (150, 100, 56), n=8)
    for s, p in ((-1.2, -0.9), (0.9, -0.25)):
        crate_stack(model, fr, s, p, n=2, size=0.05)
    for s, p in ((2.4, -0.15), (2.4, 0.85), (0.3, -1.2)):
        street_lamp(model, fr, s, p, 0.45)
    for k, (s, p) in enumerate(((-1.15, -0.3), (0.5, -0.4), (1.9, 0.1))):
        person(model, fr, s, p, k=k)
    return model, None


# --- Canneries ----------------------------------------------------------------

CANNERY_DIMS = (3, 3)
CANNERY = plot_of(CANNERY_DIMS)


def cannery():
    model = Model()
    fr, hs, hp = CANNERY
    ground(model, yard(fr, GRASS, zones=((-1.95, 0.2, -1.7, 1.7, ASPHALT),
                                         (0.2, 1.95, -0.3, 0.25, ASPHALT)),
                       lines=bays(-1.55, -0.55, 0.4, 5, across=True)),
           CANNERY_DIMS, plot_corners(fr, hs, hp))
    fence_round(model, plot_corners(fr, hs, hp, 0.05), WHITE)
    brick = masonry(fr, (198, 160, 118))
    wall = windows(fr, brick, GLASS, WHITE, t=0.3, z=0.4, z0=0.04, w=0.4,
                   h=0.4, sill=0.35, top=0.4)
    for s0, s1, p0, p1, top in ((-1.75, -0.8, -1.55, -0.45, 0.5),
                                (-1.75, -0.95, -0.45, 0.55, 0.44),
                                (-0.8, 0.0, -1.2, -0.3, 0.42),
                                (-1.6, -0.45, 0.85, 1.55, 0.46)):
        flat_block(model, fr, s0, s1, p0, p1, top, wall, roof=(56, 54, 56),
                   wall_colour=(198, 160, 118), trim=(226, 206, 170))
    roof_units(model, fr, ((-1.4, -1.1), (-1.1, 1.2), (-1.4, 0.2)), 0.46)
    mouth = chimney(model, fr, -0.95, -0.4, 1.3, r0=0.075, r1=0.055)
    chimney(model, fr, -0.8, -0.38, 1.3, r0=0.075, r1=0.055)
    chimney(model, fr, -1.45, 0.98, 1.2, r0=0.05, r1=0.035,
            color=(188, 84, 46))
    dock_door(model, fr, (0.0, -1.1), (0.0, -0.8), (-1, 0))
    dock_door(model, fr, (0.0, -0.7), (0.0, -0.4), (-1, 0))
    wall_sign(model, fr, "CANNERY", (-1.18, -0.8), "p", 1, 0.5, dot=0.026,
              board=(236, 230, 216), ink=(176, 36, 32))
    truck(model, fr, -0.1, 1.2, cab=(160, 40, 36), colour=(172, 48, 42))
    truck(model, fr, 0.35, -0.95, cab=(210, 170, 50), load="tipper",
          colour=(206, 164, 48))
    for s, p, n in ((0.45, -1.4, 3), (0.3, -1.52, 2), (0.6, -1.3, 1)):
        crate_stack(model, fr, s, p, n=n)
    # The pond garden in front.
    cp = along(fr, 1.05, 1.0)
    add_frustum(model, cp, 0, 0, 0.42, 0.42, 0.0, 0.006, (120, 108, 82), n=16)
    add_frustum(model, cp, 0, 0, 0.37, 0.37, 0.004, 0.009, (58, 92, 138),
                n=16, top_shader=water(fr, (58, 92, 138)))
    for k, (s, p, h) in enumerate(((0.55, 0.55, 0.62), (0.6, 1.5, 0.55),
                                   (1.6, 0.6, 0.6), (1.6, 1.45, 0.5),
                                   (1.0, -0.95, 0.6), (1.55, -1.35, 0.66),
                                   (1.6, -0.6, 0.55))):
        leafy(model, fr, s, p, h, seed=k)
    parked(model, fr, [(-1.45 + 0.2 * k, 0.66) for k in (0, 2)], a=90, seed=1)
    return model, mouth


FISH_DIMS = (3, 2)
FISH = plot_of(FISH_DIMS)
BOARDS = (206, 204, 184)
RED_TRIM = (124, 48, 42)


def old_fish_cannery():
    model = Model()
    fr, hs, hp = FISH
    fenced_plot(model, fr, hs, hp, yard(fr, (136, 106, 76), blotch=0.3, discs=(
        (0.7, -0.4, 0.5, (118, 92, 66)), (0.2, 1.2, 0.6, (150, 118, 86)))),
        FISH_DIMS, (120, 86, 52))
    wall = windows(fr, sheeting(fr, BOARDS, pitch=0.045, depth=0.08), GLASS,
                   RED_TRIM, t=0.28, z=0.36, z0=0.02, w=0.36, h=0.4, sill=0.34)
    side = along(fr, 0, 0, 90)
    # The tall house with its clerestory, the low one in front of it.
    pitched(model, side, -1.35, 0.1, 0.25, 1.1, 0.86, 1.18, wall, (62, 60, 62),
            wall_colour=BOARDS, tiles=seams)
    pitched(model, side, -0.95, -0.25, 0.42, 0.92, 1.25, 1.45, wall,
            (62, 60, 62), z0=1.0, wall_colour=BOARDS, tiles=seams)
    pitched(model, fr, -0.35, 0.8, 0.35, 1.05, 0.7, 0.98, wall, (104, 104, 106),
            wall_colour=BOARDS, tiles=seams)
    pitched(model, side, 1.02, 1.6, -0.45, 0.15, 0.36, 0.52, wall, (62, 60, 62),
            wall_colour=BOARDS, tiles=seams)
    add_block(model, fr, -0.7, -0.35, -0.35, 0.4, 0.42, 0.7, BOARDS,
              side_shader=wall, top_shader=felt(fr, (80, 78, 78)))
    for q in (-0.3, 0.3):
        add_beam(model, fr.world(-0.38, q, 0), fr.world(-0.38, q, 0.42), 0.03,
                 (96, 72, 50))
    wall_sign(model, fr, "SIMUCANS CO", (-0.62, -0.4), "p", 1, 1.46,
              dot=0.024, board=(30, 28, 30))
    wall_sign(model, fr, "SEAFOOD", (0.7, 0.8), "p", 1, 0.6, dot=0.018,
              board=(30, 28, 30))
    for k in range(3):
        steel_tank(model, fr, 0.15 + 0.06 * k, -1.45 + 0.36 * k, 0.155, 0.62,
                   (196, 164, 104), ladder=k == 1, bands=3)
    mouth = chimney(model, fr, -0.95, -1.25, 1.7, r0=0.055, r1=0.045,
                    color=(46, 44, 46))
    chimney(model, fr, 0.0, 0.55, 1.3, r0=0.035, r1=0.03, color=(46, 44, 46))
    pipe(model, fr, ((-0.2, 0.45, 1.0), (-0.2, 0.45, 1.16), (0.25, 0.45, 1.16),
                     (0.25, 0.45, 0.95)), 0.05, (52, 50, 52))
    # Outside stairs up the front house, stock in the yard.
    for k in range(7):
        add_block(model, fr, 0.8, 0.95, 0.4 + k * 0.05, 0.45 + k * 0.05,
                  k * 0.045, k * 0.045 + 0.03, RED_TRIM)
    dock_door(model, fr, (0.8, 0.8), (0.8, 1.0), (-1, 0), h=0.22,
              colour=(110, 60, 50))
    truck(model, fr, 0.75, -0.45, a=90, cab=(70, 96, 120), colour=BOARDS)
    for s, p in ((0.95, 0.2), (0.6, 1.5), (0.75, 1.6)):
        crate_stack(model, fr, s, p, n=2, size=0.05)
    for k in range(5):
        add_frustum(model, fr, -0.9 + 0.1 * (k % 3), 1.75 + 0.11 * (k // 3),
                    0.045, 0.045, 0.0, 0.11, (150, 104, 60), n=10)
    return model, mouth


# --- Meat packing -------------------------------------------------------------

MEAT = plot_of(FISH_DIMS)
RED_BOARDS = (176, 66, 64)


def meat_packing_plant():
    model = Model()
    fr, hs, hp = MEAT
    fenced_plot(model, fr, hs, hp, yard(fr, GRASS, zones=(
        (-1.05, 1.0, -1.35, 1.45, (112, 112, 112)),
        (0.9, 1.25, -0.3, 0.15, (112, 112, 112)))), FISH_DIMS, (214, 178, 120))
    wall = windows(fr, sheeting(fr, RED_BOARDS, pitch=0.05, depth=0.1), GLASS,
                   WHITE, t=0.27, z=0.34, z0=0.02, w=0.36, h=0.42, sill=0.36)
    side = along(fr, 0, 0, 90)
    pitched(model, side, -0.9, 1.2, 0.25, 1.0, 0.72, 1.08, wall, (84, 84, 86),
            wall_colour=RED_BOARDS)
    pitched(model, fr, -0.3, 0.6, 0.45, 1.15, 0.7, 1.02, wall, (84, 84, 86),
            wall_colour=RED_BOARDS)
    plain = sheeting(fr, RED_BOARDS, pitch=0.05, depth=0.1)
    vaulted(model, fr, -0.3, 0.65, -0.95, 0.15, 0.52, 0.12, plain,
            (58, 66, 80), wall_colour=RED_BOARDS, tiles=seams)
    add_block(model, fr, -0.7, 0.1, -1.25, -0.95, 0.0, 0.46, RED_BOARDS,
              side_shader=plain, top_shader=felt(fr, (58, 66, 80)))
    wall_sign(model, fr, "SWIFT", (-0.62, 0.65), "p", 1, 0.36, dot=0.021,
              board=(150, 36, 40))
    wall_sign(model, fr, "SWIFT", (0.15, -0.95), "s", -1, 0.3, dot=0.024,
              board=(150, 36, 40))
    dock_door(model, fr, (0.65, -0.28), (0.65, 0.05), (-1, 0), h=0.24)
    wall_quad(model, fr, (0.6, 0.74), (0.6, 0.86), 0.0, 0.2, 0.012, WHITE,
              (-1, 0))
    mouth = chimney(model, fr, -0.05, -0.05, 1.35, color=(188, 124, 86),
                    r0=0.07, r1=0.055)
    chimney(model, fr, 0.25, -0.12, 1.15, color=(188, 124, 86), r0=0.06,
            r1=0.05)
    truck(model, fr, 0.87, -0.65, a=90, cab=(40, 70, 130))
    truck(model, fr, 0.8, 1.3, a=180, cab=(170, 40, 36), colour=(214, 204, 180))
    for s, p in ((0.78, -1.1), (0.85, -1.2)):
        crate_stack(model, fr, s, p, n=2, size=0.05)
    for k, (s, p) in enumerate(((-1.0, 1.8), (1.0, 1.85), (-0.9, -1.85))):
        leafy(model, fr, s, p, 0.6, seed=k)
    return model, mouth


# --- Chicken farm -------------------------------------------------------------

CHICKEN = plot_of((3, 3))


def chicken_farm():
    model = Model()
    fr, hs, hp = CHICKEN
    ground(model, yard(fr, (104, 122, 58), blotch=0.36, zones=(
        (-1.4, 1.95, 0.42, 0.72, (150, 128, 94)),), discs=(
        (-0.2, 1.2, 0.4, (128, 118, 70)), (-1.35, 1.1, 0.42, (134, 108, 72)))),
        (3, 3), plot_corners(fr, hs, hp))
    fence_round(model, plot_corners(fr, hs, hp, 0.05), (150, 126, 90))
    side = along(fr, 0, 0, 90)
    coop = windows(fr, render_coat(fr, (226, 224, 216)), (74, 58, 44),
                   (160, 156, 144), t=0.19, z=0.26, z0=0.0, w=0.46, h=0.42,
                   sill=0.34)
    # Three long houses across the plot, a feed silo at each.
    for s in (-1.35, -0.2, 0.95):
        pitched(model, side, -1.5, 0.35, -s - 0.33, -s + 0.33, 0.26, 0.5, coop,
                (58, 72, 72), wall_colour=(226, 224, 216), tiles=seams)
        for k in range(5):
            add_block(model, fr, s - 0.035, s + 0.035, -1.35 + 0.36 * k,
                      -1.27 + 0.36 * k, 0.5, 0.56, (150, 154, 156))
        silo(model, fr, s - 0.45, 0.2, 0.09, 0.5, (210, 212, 212), cone=0.7)
    pitched(model, fr, 0.75, 1.5, 0.95, 1.5, 0.3, 0.52,
            windows(fr, masonry(fr, (176, 128, 92)), GLASS, WHITE, t=0.25,
                    z=0.3, w=0.4, h=0.42, sill=0.34), (124, 126, 130),
            wall_colour=(176, 128, 92))
    pitched(model, fr, 0.0, 0.62, 1.0, 1.5, 0.26, 0.4,
            sheeting(fr, (134, 134, 132)), (150, 152, 154), tiles=seams)
    cp = along(fr, -1.35, 1.1)
    add_frustum(model, cp, 0, 0, 0.3, 0.3, 0.0, 0.008, (56, 86, 120), n=16,
                top_shader=water(fr, (56, 86, 120)))
    motorcar(model, fr, 1.75, 1.2, (52, 92, 170), a=90, kind="estate")
    truck(model, fr, 0.35, 0.57, cab=(190, 150, 50), colour=(214, 206, 180))
    # Hens at large.
    rng = random.Random(4)
    for _ in range(26):
        s, p = rng.uniform(-0.9, 1.8), rng.uniform(0.45, 0.92)
        add_frustum(model, fr, s, p, 0.016, 0.008, 0.0, 0.03,
                    rng.choice(((240, 238, 230), (188, 120, 70))), n=5)
    for k, (s, p, h) in enumerate(((-1.75, 1.45, 0.7), (-1.0, 1.5, 0.55),
                                   (1.75, 0.9, 0.5))):
        leafy(model, fr, s, p, h, seed=k)
    fir(model, fr, -1.75, 0.75, 0.7)
    hedge(model, fr, 1.62, 1.7, -1.5, 0.3)
    return model, None


SITES = {
    "bakery": Site("bakery", BAKERY_DIMS, bakery, BAKERY),
    "brewery": Site("brewery", BREWERY_DIMS, brewery, BREWERY),
    "cannery": Site("cannery", CANNERY_DIMS, cannery, CANNERY),
    "old_fish_cannery": Site("old_fish_cannery", FISH_DIMS, old_fish_cannery,
                             FISH),
    "meat_packing_plant": Site("meat_packing_plant", FISH_DIMS,
                               meat_packing_plant, MEAT),
    "chicken_farm": Site("chicken_farm", (3, 3), chicken_farm, CHICKEN),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
