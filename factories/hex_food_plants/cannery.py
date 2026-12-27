"""The cannery: a high hall with a low one before it under two brick
stacks, a third behind, and the office across a garden with a pond, the
two joined by a duct over the lawn."""
from __future__ import annotations

from factories.hex_food_plants.parts import (
    FR, PLOT, cartons, cooler, hoist, pickets, pond)
from tools.threed.building_kit import ground
from tools.threed.factory_kit import brick_stack, warning_lights
from tools.threed.laid import bricks
from tools.threed.plot import (
    gateway, ladder, lathe, limb, on_wall, sashes, wall_sign)
from tools.threed.props import along, cypress, fir, flat_block, truck
from tools.threed.render import Model
from tools.threed.solids import add_block
from tools.threed.special_colours import LAMP_RED, WINDOW
from tools.threed.textures import weathered, yard
from tools.threed.trees import SPINDLE, tree

IRON = (120, 118, 116)
STUCCO = (306, 252, 194)
COPING = (264, 220, 174)
TAR = (40, 40, 40)
TARMAC = (84, 88, 92)
MEADOW = (98, 114, 46)
LINE = (250, 240, 30)
DOOR = (172, 172, 134)
FRAME = (16, 16, 16)
BAR = (236, 240, 246)
BIRCH = (226, 226, 222)


def dashes(s0, p0, s1, p1, n=8):
    """A dashed yellow line."""
    def at(t):
        return s0 + (s1 - s0) * t, p0 + (p1 - p0) * t
    return [(*at((k + 0.1) / n), *at((k + 0.7) / n), 0.022, LINE)
            for k in range(n)]


def lot():
    lines = [q for s in (0.6, 0.21, -0.08) for q in dashes(s, -0.25, s, 0.38)]
    lines += [q for p in (-0.875, -0.56) for q in dashes(1.03, p, 1.7, p)]
    lines += [q for s in (-1.09, -1.42) for q in dashes(s, 1.27, s, 1.86)]
    return yard(FR, MEADOW, blotch=0.4, grain=0.34, lines=lines, zones=(
        (0.3, 1.73, -1.78, 0.36, TARMAC), (-0.2, 1.2, -0.3, 0.4, TARMAC),
        (-1.46, -1.06, 1.2, 1.87, TARMAC)), discs=(
            (0.33, 1.24, 0.46, (146, 142, 78)),
            (0.9, 0.75, 0.2, (92, 104, 42)), (-0.6, -0.3, 0.25, (92, 104, 42))))


def hall(model, s0, s1, p0, p1, top):
    """A stuccoed block under a tarred roof behind a parapet."""
    coat = weathered(STUCCO, (247, 187, 135), size=0.09, share=0.36)
    flat_block(model, FR, s0, s1, p0, p1, top - 0.035, coat, roof=TAR,
               wall_colour=STUCCO, trim=COPING)


def roller(model, side, wall, a, b, h=0.2):
    gateway(model, FR, side, wall, (a + b) / 2, abs(b - a), h, leaf=DOOR,
            frame=FRAME)
    for k in range(1, 4):
        on_wall(model, FR, side, wall, ((a + b) / 2,), abs(b - a) - 0.05,
                h * k / 4, h * k / 4 + 0.006, (138, 138, 104), 0.015)


def panes(model, side, wall, a, b, z0, z1, rows=2):
    """A strip of steel windows."""
    sashes(model, FR, side, wall, ((a + b) / 2,), abs(b - a), z0, z1 - z0,
           cols=max(2, round(abs(b - a) / 0.045)), rows=rows, glass=WINDOW,
           frame=BAR)


def bulkhead(model, side, wall, at, z):
    on_wall(model, FR, side, wall, (at,), 0.035, z, z + 0.018, (250, 246, 90),
            0.012)


def birch(model, s, p, h, r):
    tree(model, FR, s, p, h, r, (142, 184, 92), foot=0.2, bark=BIRCH)


def cannery():
    model = Model()
    ground(model, PLOT, lot())

    # The high hall, front and back alike.
    s0, s1, p0, p1 = -0.12, 1.04, -1.79, -1.0
    hall(model, s0, s1, p0, p1, 0.54)
    for side, wall in (("s", s1), ("back s", s0)):
        panes(model, side, wall, -1.71, -1.09, 0.36, 0.49)
        for p in (-1.27, -1.18, -1.09):
            on_wall(model, FR, side, wall, (p,), 0.085, 0.1, 0.235, FRAME)
            on_wall(model, FR, side, wall, (p,), 0.06, 0.11, 0.225, WINDOW,
                    0.01)
    gateway(model, FR, "s", s1, -1.65, 0.13, 0.25, leaf=DOOR, frame=FRAME)
    bulkhead(model, "s", s1, -1.52, 0.23)
    panes(model, "back p", p1, 0.2, 0.82, 0.36, 0.49)
    panes(model, "p", p0, 0.1, 0.8, 0.36, 0.49)
    roller(model, "p", p0, 0.3, 0.62)
    ladder(model, FR, (0.855, p1 + 0.01), (0.925, p1 + 0.01), 0.27, 0.56,
           IRON, w=0.07)
    # The low hall with the lorry doors, two stacks through its roof.
    low = -0.27
    hall(model, -0.25, s1, p1, low, 0.27)
    roller(model, "s", s1, -0.86, -0.57)
    ladder(model, FR, (s1 + 0.01, -0.505), (s1 + 0.01, -0.435), 0.0, 0.29,
           IRON, w=0.07)
    roller(model, "back p", low, 0.61, 0.91)
    panes(model, "back p", low, 0.29, 0.51, 0.07, 0.2)
    roller(model, "back p", low, -0.08, 0.21)
    bulkhead(model, "back p", low, -0.15, 0.19)
    mouth = brick_stack(model, FR, -0.01, -0.8, ((0.93, 0.076), (1.28, 0.055)))
    brick_stack(model, FR, -0.01, -0.57, ((0.93, 0.076), (1.28, 0.055)))
    # The one behind.
    side = -0.76
    hall(model, -1.31, -0.12, -1.58, side, 0.235)
    panes(model, "back p", side, -0.84, -0.53, 0.05, 0.18)
    ladder(model, FR, (-0.985, side + 0.01), (-0.915, side + 0.01), 0.0, 0.25,
           IRON, w=0.07)
    panes(model, "back p", side, -1.14, -1.05, 0.05, 0.18)
    panes(model, "p", -1.58, -0.6, -0.3, 0.05, 0.18)
    panes(model, "p", -1.58, -1.1, -0.8, 0.05, 0.18)
    panes(model, "back s", -1.31, -1.42, -1.2, 0.05, 0.18)
    roller(model, "back s", -1.31, -1.08, -0.82, 0.18)

    # The office, on a footing of rubble towards the garden.
    s0, s1, p0, p1 = -1.64, -0.78, -0.06, 1.25
    hall(model, s0, s1, p0, p1, 0.25)
    rubble = bricks(FR, (150, 138, 128))
    for r in ((s1, s1 + 0.05, 0.12, 0.36), (s1, s1 + 0.05, 0.5, 0.78),
              (s1 - 0.16, s1 + 0.05, p1, p1 + 0.05),
              (s1, s1 + 0.05, 0.98, p1)):
        add_block(model, FR, *r, 0.0, 0.07, (150, 138, 128),
                  side_shader=rubble)
    kw = dict(cols=2, rows=2, glass=WINDOW, frame=BAR)
    sashes(model, FR, "s", s1, (0.21, 0.69), 0.12, 0.08, 0.125, **kw)
    gateway(model, FR, "s", s1, 0.44, 0.11, 0.18, leaf=(74, 66, 52),
            frame=FRAME)
    sashes(model, FR, "back s", s0, (0.15, 0.45, 0.75, 1.05), 0.12, 0.08,
           0.125, **kw)
    sashes(model, FR, "p", p0, (-1.45, -0.95), 0.12, 0.08, 0.125, **kw)
    ladder(model, FR, (-0.865, p1 + 0.01), (-0.795, p1 + 0.01), 0.0, 0.26,
           IRON, w=0.07)
    panes(model, "back p", p1, -1.05, -0.88, 0.07, 0.19)
    roller(model, "back p", p1, -1.41, -1.1, 0.19)
    rust = (190, 62, 6)
    z = 1.2
    lathe(model, FR, -1.125, 0.135, [(0.2, 0.042, rust), (0.88, 0.042, rust),
                                     (0.88, 0.028, rust), (z - 0.2, 0.028,
                                                           (90, 34, 14)),
                                     (z, 0.028, (30, 16, 12))], n=12)
    warning_lights(model, FR, -1.125, 0.135, 0.032, z - 0.02)

    # The duct between the hoods on the two roofs.
    steel = (150, 150, 150)
    for p, a, b in ((-1.02, 0.2, 0.12), (0.22, 0.215, 0.12)):
        add_block(model, FR, -1.07 - b, -1.07 + b, p - 0.14, p + 0.14, a,
                  a + 0.05, steel, top_shader=masonry_plate(steel))
        add_block(model, FR, -1.07 - 0.7 * b, -1.07 + 0.7 * b, p - 0.1,
                  p + 0.1, a + 0.05, a + 0.08, steel,
                  top_shader=masonry_plate(steel))
    add_block(model, FR, -1.11, -1.03, -0.95, 0.15, 0.235, 0.3, steel,
              side_shader=weathered(steel, (110, 110, 112), size=0.06))
    cooler(model, 0.31, -1.35, 0.505)
    cooler(model, -1.31, 1.02, 0.215)
    for s, p, z0, h in ((0.46, -1.63, 0.505, 0.36),
                        (-1.435, 0.61, 0.215, 0.44)):
        limb(model, FR, [(s, p, z0), (s, p, z0 + h)], 0.014, (206, 206, 206))

    # The gate under the firm's name.
    for p in (-1.7, -0.89):
        limb(model, FR, [(1.67, p, 0.0), (1.67, p, 0.47)], 0.034,
             (210, 210, 210))
    add_block(model, FR, 1.655, 1.685, -1.71, -0.88, 0.3, 0.47,
              (206, 206, 206))
    for side, wall in (("s", 1.685), ("back s", 1.655)):
        wall_sign(model, FR, "CANNERY", side, wall, -1.295, 0.31,
                  dot=0.0215, ink=LAMP_RED, board=(206, 206, 206),
                  off=0.004, pad=0)
    pickets(model, [(1.7, -1.76), (1.05, -1.76)],
            [(1.67, -0.89), (1.04, -0.89)],
            [(1.67, 0.4), (1.67, 1.82), (-1.06, 1.82)],
            [(-1.5, 1.82), (-1.72, 1.82), (-1.72, 0.0)],
            [(-1.35, -0.74), (-1.35, -0.08)])
    cartons(model, (1.6, 0.01, 0.2), (1.58, 0.23, 0.18), (1.3, 0.13, 0.33),
            (1.3, 0.34, 0.24))
    hoist(model, 1.52, -0.24, 90)
    lorry = along(FR, -1.26, 1.52, 90)
    truck(model, lorry, 0.0, 0.0, cab=(166, 10, 8), colour=(134, 8, 8),
          length=0.6)
    for side, wall in (("back p", 0.071), ("p", -0.071)):
        wall_sign(model, lorry, "MEAT", side, wall, -0.07, 0.07,
                  dot=0.0194, ink=(222, 206, 206), board=None, off=0.004,
                  bold=True)

    # The garden.
    pond(model, 0.33, 1.24, 0.38, wide=1.05, seed=0.4,
         ducks=((0.02, -0.12), (0.06, -0.06), (0.09, -0.01), (0.12, 0.05)))
    birch(model, 1.17, 0.84, 0.86, 0.25)
    birch(model, 1.44, 1.35, 0.87, 0.18)
    birch(model, 1.42, 1.62, 0.92, 0.18)
    tree(model, FR, 0.22, 0.78, 0.9, 0.26, (70, 116, 66), foot=0.18)
    tree(model, FR, 0.04, 1.5, 0.68, 0.27, (92, 116, 60), foot=0.12)
    tree(model, FR, 1.47, 0.66, 0.58, 0.085, (72, 160, 44), SPINDLE,
         foot=0.06, evergreen=True)
    cypress(model, FR, -1.64, -1.54, 0.32, r=0.055, colour=(60, 106, 60))
    fir(model, FR, -0.72, 1.6, 0.34, r=0.08, colour=(66, 70, 30))
    return model, mouth


def masonry_plate(colour):
    """Sheet steel in small plates."""
    return weathered(colour, (112, 112, 112), size=0.05, share=0.5)
