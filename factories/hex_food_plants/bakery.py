"""The bakery: two high blocks of speckled stone with a red line round
them, the bakehouse between, its shop windows in the corner over a bed
of firs, and a car park along the street."""
from __future__ import annotations

import math

from factories.hex_food_plants.parts import (
    DIMS, FR, PLOT, cartons, cooler, hoist, pickets)
from tools.threed.building_kit import ground, plot_corners
from tools.threed.factory_kit import brick_stack
from tools.threed.plot import box, gateway, lathe, limb, plate, sashes
from tools.threed.props import (
    along, fir, flat_block, motorcar, shade, truck)
from tools.threed.render import Model
from tools.threed.solids import add_block, add_solid, ngon
from tools.threed.textures import masonry, yard
from tools.threed.trees import SPINDLE, tree

STONE = (244, 226, 204)
ROOF = (124, 124, 124)
RED = (240, 8, 8)
FRAME = (20, 24, 24)
SHOP_FRAME = (62, 90, 96)
SHOP_GLASS = (236, 228, 255)
MEADOW = (98, 114, 46)
PAVING = (122, 130, 112)
TARMAC = (74, 74, 74)
KERB = (196, 196, 190)
YELLOW, BLUE = (250, 240, 40), (0, 120, 250)
MAGENTA, BEIGE, RUST = (166, 52, 122), (214, 206, 146), (166, 88, 76)
STREET = 1.86


def forecourt():
    """Setts, two lawns, and the car park with its bays and islands."""
    lines = [(s, 0.73, s, 1.09, 0.02, BLUE if 0.2 < s < 0.75 else YELLOW)
             for s in (-1.4, -1.17, -0.94, -0.73, -0.53, -0.33, -0.12, 0.22,
                       0.46, 0.7, 0.92, 1.12, 1.46)]
    # A hatched triangle at either end, off limits.
    for end, step in ((1.68, -0.05), (-1.62, 0.05)):
        for k in range(4):
            lines.append((end + step * k, 0.76, end + step * k * 0.5,
                          1.0 - 0.06 * k, 0.018, YELLOW))
    islands = [(-1.5, 0.21), (0.52, 1.46)]
    zones = [(1.6, STREET, -1.86, -1.7, MEADOW),
             (0.7, STREET, -0.86, -0.7, MEADOW),
             (0.97, STREET, -0.72, 0.26, MEADOW),
             (0.0, 0.32, -0.72, 0.31, MEADOW),
             (-1.66, 1.72, 0.72, STREET, TARMAC)]
    for a, b in islands:
        zones += [(a - 0.02, b + 0.02, 1.55, STREET, KERB),
                  (a, b, 1.57, 1.84, MEADOW)]
    return yard(FR, PAVING, blotch=0.12, grain=0.4, lines=lines, zones=zones)


def block(model, s0, s1, p0, p1, top):
    """A stone block, the red line round it at the height of a door."""
    coat = masonry(FR, STONE, h=0.03, w=0.035, vary=0.36, joint=1.0)
    flat_block(model, FR, s0, s1, p0, p1, top - 0.03, coat, roof=ROOF,
               parapet=0.03, wall_colour=(226, 206, 182))
    for side, wall, a, b in (("s", s1, p0, p1), ("back s", s0, p0, p1),
                             ("p", p0, s0, s1), ("back p", p1, s0, s1)):
        plate(model, FR, side, wall, box(a, b, 0.135, 0.172), RED, off=0.004)


def shop_window(model, side, wall, a, b, z0, z1, posters):
    """Small panes, a few cakes among them."""
    sashes(model, FR, side, wall, ((a + b) / 2,), abs(b - a), z0, z1 - z0,
           cols=round(abs(b - a) / 0.05), rows=4, glass=SHOP_GLASS,
           frame=SHOP_FRAME)
    for k, t in enumerate(posters):
        at = a + (b - a) * t
        z = z0 + (z1 - z0) * (0.35 + 0.3 * (k % 2))
        plate(model, FR, side, wall, box(at - 0.03, at + 0.03, z - 0.03,
                                         z + 0.035),
              ((224, 120, 30), (70, 110, 220), (190, 80, 60))[k % 3],
              off=0.014)


def poster(model, side, wall, at, w, z0, z1, colour):
    plate(model, FR, side, wall, box(at - w / 2, at + w / 2, z0, z1),
          SHOP_FRAME)
    plate(model, FR, side, wall, box(at - w / 2 + 0.016, at + w / 2 - 0.016,
                                     z0 + 0.016, z1 - 0.016), SHOP_GLASS,
          off=0.01)
    z = z0 + 0.35 * (z1 - z0)
    plate(model, FR, side, wall, [(at - 0.04, z - 0.03), (at + 0.04, z - 0.03),
                                  (at + 0.025, z + 0.05),
                                  (at - 0.025, z + 0.05)], colour, off=0.014)


def cowl(model, s, p, z):
    """A pale hood on a roof, open to one side."""
    f = along(FR, s, p, 45)     # its `p` is the way it opens
    r = 0.1
    foot = [f.world(a, b, z) for a, b in ngon(0, 0, r, 14)]
    lip = [f.world(a, 0.01 + b * 0.65, z + 0.11 - 0.75 * b)
           for a, b in ngon(0, 0, r, 14)]
    add_solid(model, foot, lip, (34, 34, 34), side_color=(206, 206, 206))


def loading_door(model, side, wall, at, w=0.3, h=0.225):
    gateway(model, FR, side, wall, at, w, h, leaf=(122, 120, 92), frame=FRAME)


def bakery():
    model = Model()
    ground(model, forecourt(), DIMS, plot_corners(*PLOT))
    high, low = 0.64, 0.34
    a0, a1, b1, back = 0.7, 1.61, -0.02, -1.6
    left, mid, right = -1.77, -0.735, 0.32
    block(model, back, a0, -1.7, mid, low)
    block(model, a0, a1, left, mid, high)
    block(model, -1.63, b1, mid, right, high)

    # The bakehouse's shop windows, in the corner between the blocks.
    for at, colour in ((0.715, (226, 124, 30)), (0.565, (236, 226, 190))):
        poster(model, "back p", mid + 0.004, at, 0.145, 0.02, 0.27, colour)
    shop_window(model, "back p", mid, 0.0, 0.39, 0.08, 0.25, (0.25, 0.7, 0.9))
    shop_window(model, "s", b1, mid, -0.03, 0.06, 0.235, (0.08, 0.8, 0.9))
    loading_door(model, "s", a1, -1.525)
    loading_door(model, "s", a1, -0.995)
    gateway(model, FR, "back p", mid, 1.505, 0.11, 0.24, leaf=(72, 62, 54),
            frame=FRAME)
    # Doors and lights on the sides away from the street.
    small = dict(cols=3, rows=2, glass=(88, 104, 116), frame=(206, 210, 212))
    loading_door(model, "back s", -1.63, 0.05)
    sashes(model, FR, "back s", -1.63, (-0.5,), 0.24, 0.22, 0.13, **small)
    loading_door(model, "back s", back, -1.05)
    gateway(model, FR, "back s", back, -1.4, 0.12, 0.23, leaf=(72, 62, 54),
            frame=FRAME)
    sashes(model, FR, "p", -1.7, (-1.25, -0.75, -0.25), 0.26, 0.19, 0.11,
           **small)
    sashes(model, FR, "p", left, (0.95, 1.36), 0.24, 0.3, 0.14, **small)


    mouth = brick_stack(model, FR, 0.6, -1.7, ((0.7, 0.082), (1.14, 0.07),
                                               (1.54, 0.056)))
    brick_stack(model, FR, -1.71, -0.26, ((0.86, 0.07), (1.18, 0.056)))
    for s, p in ((1.46, -1.62), (1.05, -1.6), (-0.2, -0.57), (-0.92, -0.57)):
        cowl(model, s, p, 0.61)
    cooler(model, 1.27, -0.98, 0.61)
    cooler(model, -1.11, 0.05, 0.61)
    for k in range(5):
        lathe(model, FR, -1.36, -1.42 + 0.116 * k, [
            (0.3, 0.024, (214, 214, 214)), (0.43, 0.024, (24, 24, 24)),
            (0.47, 0.024, (24, 24, 24))], n=8)
    limb(model, FR, [(-1.56, -1.66, 0.3), (-1.56, -1.66, 0.42)], 0.014, FRAME)
    dish = along(FR, -1.56, -1.66, 45)
    plate(model, dish, "s", 0.0, [
        (0.05 * math.cos(a), 0.44 + 0.05 * math.sin(a))
        for a in (math.pi * k / 6 for k in range(12))], (206, 206, 206))
    plate(model, dish, "back s", 0.0, [
        (0.05 * math.cos(a), 0.44 + 0.05 * math.sin(a))
        for a in (math.pi * k / 6 for k in range(12))], (206, 206, 206))

    # The delivery yard.
    pickets(model, [(0.97, -0.7), (0.97, 0.25), (1.82, 0.25), (1.82, -0.12)])
    cartons(model, (1.31, -0.51, 0.24), (1.31, -0.28, 0.24), (1.31, 0.08, 0.2))
    hoist(model, 1.74, -1.6, 90)
    truck(model, FR, 1.65, -1.0, length=0.5, cab=(6, 96, 206), load="tipper",
          colour=(150, 34, 30))
    for p in (-0.55, -0.3, -0.05, 0.2):
        fir(model, FR, 0.2, p, 0.22, r=0.05, colour=(54, 58, 26))

    # The car park.
    for s, p, colour, kind, a in (
            (1.3, 0.88, MAGENTA, "saloon", 90), (0.81, 0.92, RUST, "saloon",
                                                 90),
            (0.03, 0.88, MAGENTA, "estate", 90), (-0.43, 0.88, BEIGE, "estate",
                                                  90),
            (-1.28, 0.9, MAGENTA, "saloon", 90)):
        motorcar(model, FR, s, p, colour, a=a, kind=kind)
    for s in (-0.97, -0.25, 1.18):
        tree(model, FR, s, 1.72, 0.7, 0.085, (72, 150, 44), SPINDLE, foot=0.07,
             evergreen=True)
    for s, p in ((1.78, 1.77), (1.42, 1.69), (0.56, 1.77), (0.17, 1.69),
                 (-1.46, 1.69), (-1.78, 1.6)):
        add_block(model, FR, s - 0.016, s + 0.016, p - 0.016, p + 0.016, 0.0,
                  0.08, (250, 210, 26), side_color=shade((250, 210, 26), 0.95))
    return model, mouth
