"""The radiant house, Le Corbusier's Unite d'habitation: seventeen storeys
of loggias on splayed legs.  pak128 drew all four sides: a blank stretch
beside the end with loggias, a shaft of small panes in the front only, and
the other end blank."""
from __future__ import annotations

import numpy as np

from tools.threed.building_kit import ground
from tools.threed.hex_synth import hash_noise01
from tools.threed.laid import concrete, gravel
from tools.threed.panes import SomeLit
from tools.threed.plot import box, palings, plate
from tools.threed.props import (
    along, leafy, motorcar, person, poplar, rect, ring_solid, shrub,
    turned_frame)
from tools.threed.render import Model
from tools.threed.sights import picnic
from tools.threed.solids import (
    add_block, add_frustum, add_prism, ngon)
from tools.threed.special_colours import WINDOW
from tools.threed.textures import curtain, weathered, windows, yard
from tools.threed.trees import SKIRTS, tree

DIMS = (3, 3)
FR = turned_frame(DIMS, 60)
PLOT = (FR, 1.86, 1.86)
HOUSE = along(FR, 0.07, -0.07)

CONCRETE = (222, 218, 216)
PALE = (298, 291, 286)
LAWN = (110, 108, 26)
PATH = (92, 94, 98)
TARMAC = (112, 114, 118)
WHITE = (240, 238, 232)
DARK = (42, 62, 64)

S0, S1, P0, P1 = -0.53, 0.36, -1.69, 1.8
BLANK = -1.13                           # the long walls are blank up to here
SHAFT = (0.27, 0.68)
FOOT, TOP, RIM = 0.17, 1.93, 2.05
FLOOR = 1.97

# Three storeys, 22 px in pak128: a flat of two with one colour, and one
# more.  From the top down, where each begins and what it is.
UNIT = 0.346
LIT = 0.2      # the share of the flats where somebody is in


def loggias(t, high=UNIT, first=0):
    """The facade: loggias `t` wide, a coloured wall in each, over and over
    every `high`.  Of the 22 rows of a unit it leaves out the `first`."""
    paints = 1.3 * np.array((
        (236, 78, 84), (20, 150, 190), (214, 208, 250), (250, 242, 190),
        (250, 242, 190), (232, 236, 24), (30, 176, 84), (250, 160, 104),
        (252, 252, 252)), float)

    def shader(wx, wy, sx, sy, wz):
        s, p = HOUSE.local(wx, wy)
        a = (s + p + 9.03) / t
        b = (TOP + 20 * high - wz) / high
        ia, ib = np.floor(a), np.floor(b)
        x, y = (a - ia) * t / 0.155 * 8, first + (b - ib) * (22 - first)
        single = y >= 13
        n = hash_noise01((ia % 997).astype(np.uint32),
                         (2 * ib + single).astype(np.uint32) % 997)
        glass = np.where((n * 7 % 1 < 0.7)[:, None], (74, 122, 120),
                         (112, 126, 142)).astype(float)
        glass[n * 31 % 1 < LIT] = WINDOW
        # In the shade under the slab above, and behind the frame.
        shade = (y < 1.6) | ((y > 9.5) & (y < 11)) | ((y > 16) & (y < 17.4))
        rgb = np.where((shade | (x < 2.2))[:, None], (14, 50, 50), glass)
        paint = paints[(n * 97 % 1.0 * len(paints)).astype(int)]
        side = x > t / 0.155 * 8 - 1.8
        rgb = np.where(side[:, None], paint, rgb)
        rail = (y > 8) & (y < 9.5)
        balcony = ((y > 13) & (y < 16)) | (y > 19.5)
        rgb = np.where((rail & ~side)[:, None], (255, 252, 250), rgb)
        slats = np.where((np.floor(x) % 2 < 1)[:, None], (300, 289, 286),
                         (263, 251, 248))
        rgb = np.where(balcony[:, None], slats, rgb)
        rgb = np.where((x < 1.3)[:, None], (300, 291, 286), rgb)
        return rgb.astype(float), np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def house(model):
    fr = HOUSE
    blank = weathered(CONCRETE, (204, 200, 198), size=0.018, share=0.5)
    # Glass and dark behind the legs.
    add_block(model, fr, S0 + 0.2, S1 - 0.2, P0 + 0.1, P1 - 0.1, 0.0, FOOT, DARK,
              side_shader=curtain(fr, (70, 90, 96), (44, 54, 58)))
    for p in np.arange(P0 + 0.12, P1 - 0.05, 0.19):
        for s, out in ((S0 + 0.12, -1), (S1 - 0.12, 1)):
            if p < BLANK or (out > 0 and SHAFT[0] - 0.05 < p < SHAFT[1] + 0.05):
                continue
            a, b = sorted((s - 0.02 * out, s + 0.03 * out))
            c, d = sorted((s - 0.05 * out, s + 0.11 * out))
            ring_solid(model, fr, rect(a, b, p - 0.02, p + 0.02), 0.0,
                       rect(c, d, p - 0.04, p + 0.04), FOOT, CONCRETE)
    for s in (-0.42, -0.2, 0.02, 0.24):
        for p, out in ((P0 + 0.1, -1),):
            ring_solid(model, fr, rect(s - 0.02, s + 0.02, p - 0.02, p + 0.02),
                       0.0, rect(s - 0.045, s + 0.045, p - 0.1, p + 0.04), FOOT,
                       CONCRETE)
    # Two broad legs carry the blank end.
    for a, b, c, d in ((S0 + 0.12, S0 + 0.28, S0, S0 + 0.36),
                       (S1 - 0.28, S1 - 0.12, S1 - 0.36, S1)):
        ring_solid(model, fr, rect(a, b, P1 - 0.12, P1 - 0.02), 0.0,
                   rect(c, d, P1 - 0.16, P1), FOOT, CONCRETE)
    add_block(model, fr, S0, S1, P0, P1, FOOT, TOP, PALE,
              side_shader=loggias(0.155), side_color=PALE)
    end = loggias(0.2225, 0.134, first=15)      # single storeys only
    for shader, a, b in ((end, P0 - 0.01, P0), (blank, P1, P1 + 0.015)):
        add_block(model, fr, S0, S1, a, b, FOOT, TOP, CONCRETE,
                  side_shader=shader)
    for a, b, side, wall in ((S0 - 0.015, S0, "back s", S0 - 0.015),
                             (S1, S1 + 0.015, "s", S1 + 0.015)):
        add_block(model, fr, a, b, P0, BLANK, 0.0, TOP, CONCRETE,
                  side_shader=blank)
        # A paler foot, a seam of holes and a door at the back.
        plate(model, fr, side, wall, box(P0, BLANK, 0, 0.22), PALE, off=0.008)
        plate(model, fr, side, wall, box(BLANK - 0.05, BLANK, 0.22, TOP), PALE)
        for z in np.arange(0.26, TOP - 0.03, 0.06):
            plate(model, fr, side, wall, box(BLANK - 0.11, BLANK - 0.08, z,
                                             z + 0.03), (120, 118, 118))
        if side == "back s":
            plate(model, fr, side, wall, box(-1.3, -1.25, 0, 0.12), (40, 62, 66),
                  off=0.012)
    shaft = windows(fr, weathered((232, 228, 226), (204, 200, 200), size=0.05),
                    (96, 104, 108), (252, 252, 252), t=0.082, z=0.108, z0=0.27,
                    w=0.42, h=0.42, sill=0.3, vary=0.5)
    add_block(model, fr, S1, S1 + 0.02, *SHAFT, 0.0, TOP, WHITE,
              side_shader=shaft)
    plate(model, fr, "s", S1 + 0.02, box(*SHAFT, 0, 0.13), PALE)
    plate(model, fr, "s", S1 + 0.02, box(0.33, 0.45, 0.03, 0.09), (120, 118, 118),
          off=0.012)


def terrace(model):
    """The roof: a gymnasium, the lift tower, vents and a sand pit."""
    fr, z = HOUSE, FLOOR
    deck = weathered((206, 188, 184), (190, 172, 168), size=0.2, share=0.4)
    add_block(model, fr, S0, S1, P0, P1, TOP, z, PALE, top_shader=deck)
    ring_solid(model, fr, rect(-0.44, 0.27, 0.9, 1.7), z,
               rect(-0.44, 0.27, 0.9, 1.7), z + 0.006, (180, 172, 164))
    t = 0.02        # of the parapet
    for a in ((S0 - t, S1 + t, P0 - t, P0), (S0 - t, S1 + t, P1, P1 + t),
              (S0 - t, S0, P0, P1), (S1, S1 + t, P0, P1)):
        add_block(model, fr, *a, TOP, RIM, (226, 222, 214), side_color=PALE)
    black = (32, 32, 34)
    add_block(model, fr, -0.43, 0.12, -1.22, 0.28, z, z + 0.12, black,
              side_shader=curtain(fr, SomeLit(0.4, (36, 36, 40)),
                                  (112, 110, 104), t=0.09, z=0.13, z0=z))
    # White between the strips of glass at the back and the ends.
    plate(model, fr, "back s", -0.43, box(-0.75, -0.5, z, z + 0.12), WHITE)
    plate(model, fr, "back p", 0.28, box(-0.2, 0.12, z, z + 0.12), (150, 146, 142))
    add_block(model, fr, -0.47, 0.16, -1.26, 0.32, z + 0.12, z + 0.15, PALE)
    add_block(model, fr, -0.45, 0.14, -1.24, 0.3, z + 0.15, z + 0.152,
              (118, 118, 118), top_shader=concrete(fr, (118, 118, 118)))
    # A ramp from the gymnasium's roof.
    ring = [(-0.4, 0.32), (-0.2, 0.32), (-0.2, 0.68), (-0.4, 0.68)]
    ring_solid(model, fr, ring, z, [(-0.4, 0.32), (-0.2, 0.32), (-0.2, 0.4),
                                    (-0.4, 0.4)], z + 0.13, (170, 164, 158))
    tower = (180, 158, 152)
    add_block(model, fr, -0.02, 0.24, 0.42, 0.66, z, z + 0.36, tower,
              side_shader=weathered(tower, (156, 134, 130), size=0.05),
              top_shader=gravel(fr, (88, 88, 90)))
    for side, wall, m in (("back p", 0.66, 0.1), ("back s", -0.02, 0.54)):
        for k in range(3):
            for j in range(2):
                plate(model, fr, side, wall, box(
                    m + 0.045 * (k - 1) - 0.014, m + 0.045 * (k - 1) + 0.014,
                    z + 0.17 + 0.06 * j, z + 0.2 + 0.06 * j), (110, 96, 96))
        plate(model, fr, side, wall, box(m - 0.02, m + 0.03, z, z + 0.08),
              (40, 84, 92))
    add_frustum(model, fr, 0.27, 0.55, 0.055, 0.055, z, z + 0.12, (58, 34, 28),
                n=10)
    for s, p in ((-0.22, -1.44), (-0.3, 1.62)):
        big = p < 0
        h, r = (0.17, 0.045) if big else (0.09, 0.022)
        add_frustum(model, fr, s, p, r, r, z, z + h, (212, 212, 212), n=10)
        add_frustum(model, fr, s, p, r * 1.05, r * 1.05, z + h, z + h + 0.015,
                    (46, 46, 48), n=10)
    add_prism(model, fr, [(-0.02 + 1.25 * (s + 0.02), p) for s, p in
                          ngon(-0.02, -1.5, 0.1, 14)], z, z + 0.008,
              (212, 156, 118), side_color=(150, 90, 76))
    add_block(model, fr, 0.14, 0.22, -1.32, -1.2, z, z + 0.09, (190, 170, 160))
    person(model, fr, 0.16, -1.48, k=5, z=z)


def grounds():
    line = (246, 246, 244)
    lines = [(1.2, -1.26, 1.86, -1.26, 0.03, line)]
    lines += [(s, -1.42, s, -1.05, 0.016, line) for s in (1.35, 1.52, 1.69)]
    lines += [(s, -1.55, s, -1.28, 0.016, line) for s in (0.55, 0.78, 0.98)]
    road = [(-1.62, 1.1), (-1.6, 0.4), (-1.68, -0.3), (-1.62, -0.75),
            (-1.4, -1.2), (-1.05, -1.42)]
    # The path that winds along the far edge of the park.
    lines += [(*a, *b, 0.17, PATH) for a, b in zip(
        [(-1.0, 1.75), (-1.3, 1.55), *road], [(-1.3, 1.55), *road])]
    lines += [(1.16, -0.1, 1.86, -0.02, 0.13, PATH), (0.85, 0.1, 1.2, -0.12, 0.13,
                                                      PATH),
              (1.1, 0.9, 1.86, 0.85, 0.12, PATH), (0.85, 0.3, 1.16, 0.95, 0.12,
                                                   PATH)]
    water = (88, 118, 138)
    return yard(FR, LAWN, blotch=0.45, grain=0.18, lines=lines, zones=(
        (0.36, 0.52, -1.1, 1.86, LAWN),
        (0.62, 0.9, -1.1, 1.6, PATH), (S0, S1, P0, 1.86, (74, 84, 86)),
        (-0.72, S0, -1.86, 1.86, PATH), (-1.2, S0, -1.86, -1.05, TARMAC),
        (S0, 1.0, -1.86, -1.13, TARMAC), (0.9, 1.86, -1.86, -0.56, TARMAC),
        (S0, 1.0, 1.5, 1.86, (96, 116, 128)), (0.62, 1.0, 1.05, 1.86, water)),
        discs=((1.0, 0.45, 0.25, water), (0.95, 0.65, 0.2, water)))


def park(model):
    fr = FR
    motorcar(model, fr, 0.95, -1.42, (238, 238, 60), a=90)
    motorcar(model, fr, 1.15, -1.5, (222, 24, 40), a=90)
    motorcar(model, fr, 1.43, -1.04, (246, 220, 30), a=90, kind="van")
    fence = (238, 236, 206)
    palings(model, fr, [(0.92, -1.12), (1.16, -1.12), (1.16, -0.4), (1.24, -0.4)],
            0, 0.08, fence, pitch=0.06, w=0.5)
    palings(model, fr, [(1.3, -0.52), (1.84, -0.52)], 0, 0.08, fence, pitch=0.06,
            w=0.5)
    lime, deep = (66, 158, 24), (34, 58, 14)
    for s, p, h in ((0.99, -0.9, 0.42), (1.02, -0.63, 0.42), (1.05, -0.39, 0.42),
                    (0.8, 0.22, 0.42), (1.05, 0.1, 0.45), (1.27, 0.12, 0.68),
                    (0.9, 0.86, 0.46), (0.96, 1.22, 0.75), (1.42, 1.1, 0.72),
                    (1.3, 1.42, 0.56), (1.6, 1.52, 0.52), (-0.98, 1.45, 0.8),
                    (-0.96, 1.08, 0.8), (-1.07, 0.68, 0.52), (-1.42, 0.71, 0.45),
                    (-1.6, -0.05, 0.82), (-1.2, 1.62, 0.25), (-1.1, 1.6, 0.26),
                    (-1.0, 1.58, 0.25), (-1.0, -0.12, 0.2)):
        poplar(model, fr, s, p, h, colour=lime)
    for s, p, h, r in ((1.6, 0.12, 0.75, 0.24), (1.55, 0.72, 0.78, 0.22),
                       (1.75, 1.15, 0.5, 0.15), (1.38, 0.62, 0.4, 0.13)):
        tree(model, fr, s, p, h, r, deep, SKIRTS, foot=0.06, evergreen=True)
    for s, p, h, r, c in ((-1.53, -1.67, 0.62, 0.24, (96, 118, 26)),
                          (-1.62, 1.51, 0.62, 0.24, (96, 118, 26)),
                          (0.72, 1.5, 0.5, 0.16, (110, 150, 50)),
                          (-0.93, 0.14, 0.56, 0.17, (72, 118, 26)),
                          (-0.79, -0.95, 0.52, 0.17, (72, 118, 26)),
                          (0.95, 1.6, 0.42, 0.13, (96, 140, 40))):
        leafy(model, fr, s, p, h, r=r, colour=c)
    for s, p in ((-0.98, -1.8), (-0.86, -1.8), (-0.74, -1.8), (-1.14, -1.05),
                 (0.52, -1.03), (1.12, -1.03), (1.18, -0.36), (1.02, -0.2),
                 (1.1, 1.75), (0.95, 1.76), (0.45, 1.78)):
        shrub(model, fr, s, p, 0.065, colour=(28, 82, 22))
    for k, (s, p) in enumerate(((-1.0, -1.6), (0.75, -1.0), (0.87, 0.16),
                                (0.98, 0.0), (1.52, -0.06), (-0.62, -1.4),
                                (-1.7, 0.3))):
        person(model, fr, s, p, k=k)
    picnic(model, fr, -1.5, 0.55, a=20, colour=(226, 220, 30))
    picnic(model, fr, -1.62, -0.66, a=60, colour=(50, 70, 170))
    add_block(model, fr, -1.25, -1.2, -0.42, -0.27, 0, 0.1, (150, 116, 118))
    # The stair that comes down from the blank end.
    for k in range(5):
        add_block(model, HOUSE, S0 - 0.09 - 0.06 * k, S0 - 0.03 - 0.06 * k, 1.6,
                  1.68, 0, 0.17 - 0.034 * k, (178, 176, 174))


def radiant_house():
    model = Model()
    ground(model, PLOT, grounds())
    house(model)
    terrace(model)
    park(model)
    return model
