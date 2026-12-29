"""The modern filling station: a long shop and the pumps under green
roofs with grey ribs, a price board, white lamps and kerbed beds with
young trees."""
from __future__ import annotations

import math

from tools.threed.building_kit import ground
from tools.threed.plot import (
    box, edges, gateway, lathe, on_wall, plate, sashes, wall_sign)
from tools.threed.props import (
    lying_tank, motorcar, ring_solid, text_width, truck, turned_frame)
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_post, limb, rect)
from tools.threed.special_colours import LAMP_YELLOW, WINDOW_BLUE
from tools.threed.textures import lettering, render_coat, weathered, yard
from tools.threed.trees import SPINDLE, tree

DIMS = (3, 3)
# The original's square.
PLOT = (turned_frame(DIMS, 60), 1.86, 1.86)
FR = PLOT[0]

TARMAC = (80, 80, 80)
GRASS = (114, 126, 54)
KERB = (176, 170, 168)
STONE = (124, 142, 128)
DOT = 0.0165        # of the signs on the roofs
LEAF, MOSS, DEEP = (2, 138, 12), (1, 122, 10), (0, 106, 8)  # the roofs
RIB = (164, 164, 164)
MINT = (190, 236, 224)
YELLOW = (252, 246, 80)
IRON = (18, 18, 18)

# Kerbed beds: `s0, s1, p0, p1`.
BEDS = ((1.62, 1.84, -1.84, -0.85), (1.4, 1.84, -0.14, 1.4),
        (0.95, 1.84, 1.66, 1.84), (-1.84, -0.86, 1.6, 1.84),
        (-1.84, -1.62, -1.84, -0.92), (-1.84, -1.64, 0.0, 1.6))


def grounds():
    lines = [(0.9 - 0.27 * k, 1.8, 0.74 - 0.27 * k, 1.8, 0.03, (150, 146, 62))
             for k in range(7)]
    lines += [(1.84, -0.84, 1.84, -0.15, 0.04, KERB),
              (0.93, 1.84, -0.85, 1.84, 0.04, KERB),
              (-1.84, -0.9, -1.84, 0.0, 0.04, KERB)]
    lines += [(1.36, 1.0, 0.98, 1.0, 0.018, (170, 170, 170))]
    # Bays: hatched for deliveries behind the shop, blue for the disabled.
    for k in range(3):
        a = 1.5 - 0.24 * k
        lines.append((a, -1.5 + 0.24 * k, a - 0.16, -1.2 + 0.24 * k, 0.09,
                      (120, 114, 50)))
        a = -1.34 - 0.12 * k
        lines.append((a, -1.3 + 0.2 * k, a + 0.1, -1.0 + 0.2 * k, 0.07,
                      (112, 106, 52)))
    signs = [(-0.42 + 0.05 * a, -0.66 + 0.05 * b, 0.03, (176, 190, 214))
             for a, b in ((-1, -2), (0, -1), (1, -1), (0, 0), (1, 1), (-1, 1),
                          (0, 2))]
    return yard(FR, TARMAC, blotch=0.36, grain=0.12, lines=lines, discs=signs,
                zones=((-0.62, -0.2, -0.85, -0.48, (72, 104, 156)),))


def beds(model):
    for s0, s1, p0, p1 in BEDS:
        add_block(model, FR, s0, s1, p0, p1, 0.0, 0.035, KERB,
                  side_color=(112, 110, 108))
        add_block(model, FR, s0 + 0.045, s1 - 0.045, p0 + 0.045, p1 - 0.045,
                  0.035, 0.04, GRASS, top_shader=yard(FR, GRASS, grain=0.4))
    for s0, s1, p in ((0.95, 1.84, 1.835), (-1.84, -0.86, 1.835)):
        add_block(model, FR, s0, s1, p - 0.015, p + 0.012, 0.0, 0.045,
                  (240, 236, 126))


def green_roof(model, s0, s1, p0, p1, z, rise, signs, skirt=MINT):
    """A round roof of green panels between grey ribs, hipped at its ends,
    a pennon on each rib; `signs` of `(text, s)` are painted on both long
    sides."""
    f, mid, half = FR, (p0 + p1) / 2, (p1 - p0) / 2
    lip, top, hip = z + 0.045, z + rise, 0.9 * half

    def bend(turn):
        """A level line on the roof, and how high it lies."""
        up, inn = math.sin(turn), half * (1 - math.cos(turn))
        return rect(s0 + hip * up, s1 - hip * up, p0 + inn, p1 - inn), \
            lip + (top - lip) * up
    eave = rect(s0, s1, p0, p1)
    bends = [bend(math.radians(turn)) for turn in (0, 38, 60, 90)]
    ring_solid(model, f, eave, z, eave, lip, skirt)
    for low, high, green in zip(bends, bends[1:], (LEAF, MOSS, DEEP)):
        ring_solid(model, f, *low, *high, green)
    knee = bends[1][1]

    def rib(*points):
        limb(model, f, points, 0.018, RIB)
    for ring, h in ((eave, z), bends[0]):
        for a, b in edges(ring):
            rib((*a, h), (*b, h))
    for k, corner in enumerate(eave):
        rib((*corner, z), *((*ring[k], h) for ring, h in bends))
    rib(*((s, mid, top) for s in (s0 + hip, s1 - hip)))
    # A green lip under the skirt.
    for a, b in edges(eave):
        limb(model, f, [(*a, z - 0.008), (*b, z - 0.008)], 0.014, (0, 112, 6))
    wide = {s: text_width(text, DOT) / 2 + DOT for text, s in signs}
    n = round((s1 - s0 - 2 * hip) / 0.24)
    flags = ((20, 100, 230), (60, 220, 10), (255, 240, 20))
    for k in range(n + 1):
        s = s1 - hip + (s0 - s1 + 2 * hip) * k / n
        for q in (0, -1):        # the two long sides
            # Not across the letters.
            free = all(abs(s - at) > w for at, w in wide.items())
            rib(*((s, ring[q][1], h)
                  for ring, h in bends[0 if free else 1:]))
        limb(model, f, [(s, mid, top), (s, mid, top + 0.09)], 0.016, IRON)
        limb(model, f, [(s, mid, top + 0.08), (s - 0.07, mid, top + 0.09)],
             0.022, flags[k % 3])
    for text, s in signs:
        w = wide[s]
        for q in (-1, 1):       # it reads from the left seen from outside
            z0 = (lip + knee) / 2 - 3.5 * 1.12 * DOT
            lean = (bends[1][0][0][1] - p0) / (knee - lip)
            slope = [(s + a, mid + q * (half - lean * (h - lip)), h)
                     for a, h in ((-w, z0 - 0.006), (w, z0 - 0.006),
                                  (w, knee - 0.004), (-w, knee - 0.004))]
            add_face(model, [f.world(a, b + 0.006 * q, h + 0.006)
                             for a, b, h in slope], LEAF,
                     outward=f.world(s, mid, 0), shader=lettering(
                         f, text, (250, 255, 250), None, along="s",
                         start=s + q * (w - DOT), z0=z0, dot=-q * DOT,
                         tall=1.12))


def shop(model):
    s0, s1, p0, p1 = -1.06, 0.9, -1.6, -1.14
    add_block(model, FR, -1.2, 1.22, -1.72, -0.8, 0.0, 0.02, (150, 150, 150),
              top_shader=weathered((158, 158, 158), (126, 126, 126), size=0.3))
    add_block(model, FR, s0, s1, p0, p1, 0.0, 0.3, STONE,
              side_shader=render_coat(FR, STONE))
    green = (4, 106, 8)
    for side, wall in (("back p", p1), ("p", p0)):
        for a, b in ((0.7, 0.16), (-0.42, -0.95)):
            m, w = (a + b) / 2, a - b
            plate(model, FR, side, wall, box(m - w / 2, m + w / 2, 0.07, 0.24),
                  WINDOW_BLUE)
            for k in range(1, 4):
                on_wall(model, FR, side, wall, (b + w * k / 4,), 0.014, 0.07,
                        0.24, (108, 130, 206), 0.01)
        gateway(model, FR, side, wall, -0.13, 0.27, 0.25, leaf=WINDOW_BLUE,
                frame=green, leaves=2)
    for p in (-1.52, -1.26):
        gateway(model, FR, "s", s1, p, 0.09, 0.24, leaf=green, frame=IRON)
    sashes(model, FR, "back s", s0, (-1.37,), 0.26, 0.1, 0.13,
           glass=WINDOW_BLUE, frame=green)
    for s in (0.94, -1.1):
        for p in (-1.62, -1.12):
            lathe(model, FR, s, p, [(0.0, 0.055, (92, 102, 96)),
                                    (0.03, 0.055, (92, 102, 96)),
                                    (0.03, 0.036, (128, 138, 130)),
                                    (0.3, 0.036, (128, 138, 130))], n=10)
    green_roof(model, -1.2, 1.0, -1.66, -1.06, 0.25, 0.27, (
        ("COFFEE", 0.6), ("SENTCO", -0.15),
        ("DELI", -0.9)))
    # An air dish on the roof, a drinks machine and a bench below.
    limb(model, FR, [(0.78, -1.24, 0.38), (0.78, -1.24, 0.47)], 0.014, IRON)
    for side in ("s", "back s"):
        plate(model, FR, side, 0.78, [
            (-1.24 + 0.05 * math.cos(a), 0.5 + 0.05 * math.sin(a))
            for a in (math.pi * k / 6 for k in range(12))], (206, 206, 206))
    add_block(model, FR, 0.1, 0.24, -1.12, -1.03, 0.03, 0.14, (142, 12, 16),
              side_shader=speckle_shader((132, 12, 16)))
    add_block(model, FR, -0.62, -0.4, -1.06, -0.98, 0.03, 0.09,
              (70, 136, 134))


def pumps(model):
    p0, p1 = 0.24, 0.84
    green_roof(model, -1.24, 0.94, p0, p1, 0.29, 0.29, (
        ("UNLEADED", 0.33), ("ETHANOL", -0.75)),
        skirt=(0, 104, 0))
    grey = (150, 150, 150)
    for s in (0.72, -0.12, -0.92):
        add_block(model, FR, s - 0.09, s + 0.09, 0.27, 0.86, 0.0, 0.03,
                  (122, 122, 122))
        for p in (0.36, 0.74):
            lathe(model, FR, s, p, [(0.03, 0.085, grey), (0.05, 0.085, grey),
                                    (0.05, 0.065, grey), (0.32, 0.065, grey)],
                  n=12)
        # Two pumps between the columns, hoses and all.
        for p in (0.48, 0.62):
            add_block(model, FR, s - 0.05, s + 0.05, p - 0.035, p + 0.035, 0.03,
                      0.17, (222, 222, 220), side_shader=speckle_shader(
                          (120, 96, 84)))
            add_block(model, FR, s - 0.05, s + 0.05, p - 0.037, p + 0.037, 0.17,
                      0.2, (226, 186, 40))


def price_board(model):
    s0, s1, p0, p1 = 1.45, 1.71, 0.53, 0.63
    pine = (0, 98, 4)
    for s in (s0 + 0.06, s1 - 0.06):
        lathe(model, FR, s, (p0 + p1) / 2, [(0.0, 0.05, (166, 166, 166)),
                                            (0.22, 0.05, (166, 166, 166))],
                                            n=10)
    add_block(model, FR, s0, s1, p0, p1, 0.2, 0.92, pine)
    add_block(model, FR, s0 - 0.008, s1 + 0.008, p0 - 0.008, p1 + 0.008, 0.9,
              0.92, MINT, top_shader=speckle_shader((0, 84, 4)))
    m = (s0 + s1) / 2
    for side, wall in (("back p", p1), ("p", p0)):
        wall_sign(model, FR, "SP", side, wall, m, 0.71, dot=0.0165,
                  ink=MINT, board=None, off=0.006)
        plate(model, FR, side, wall, box(s0 + 0.05, s1 - 0.05, 0.27, 0.64),
              (0, 66, 2))
        for k in range(5):
            z = 0.3 + 0.068 * k
            plate(model, FR, side, wall, box(m - 0.09, m + 0.09, z, z + 0.036),
                  (10, 190, 10), off=0.01)


def tall_lamp(model, s, p, ds, dp):
    white = (244, 244, 244)
    add_post(model, FR, s, p, 0.07, 0.0, 0.045, (92, 96, 92))
    limb(model, FR, [(s, p, 0.03), (s, p, 1.1), (s + ds, p + dp, 1.18)], 0.032,
         white)
    add_post(model, FR, s + ds, p + dp, 0.03, 1.13, 1.16, LAMP_YELLOW)


CARS = (
    (0.83, -0.47, -90, (232, 22, 36), "estate"),
    (0.34, -0.6, -90, (10, 226, 100), "saloon"),
    (-0.8, -0.48, -90, (190, 60, 150), "saloon"),
    (-1.42, -1.12, -90, (10, 46, 176), "saloon"),
    (0.33, 0.6, -90, (32, 76, 104), "saloon"),
    (0.17, 1.02, -90, (252, 188, 60), "saloon"),
    (-0.52, 0.98, -90, (226, 14, 20), "old"),
    (-1.36, 0.42, -90, (136, 4, 30), "saloon"))


def modern_fuel_station():
    model = Model()
    ground(model, PLOT, grounds())
    beds(model)
    shop(model)
    pumps(model)
    price_board(model)
    for s, p, ds, dp in ((1.72, -0.05, -0.22, 0.0), (1.7, 1.52, -0.22, 0.0),
                         (-1.72, 0.0, 0.0, -0.2), (-1.68, 1.54, 0.0, -0.2)):
        tall_lamp(model, s, p, ds, dp)
    for s, p in ((1.72, -1.69), (1.74, -0.97), (-1.74, -1.67), (-1.74, -0.98)):
        tree(model, FR, s, p, 0.72, 0.25, (92, 108, 24), foot=0.34, airy=True)
    for s, p in ((1.6, 0.18), (1.6, 1.09), (-1.75, 0.2), (-1.75, 0.68),
                 (-1.75, 1.14)):
        tree(model, FR, s, p, 0.34, 0.095, (130, 160, 44), SPINDLE, foot=0.16)
    for s, p, a, colour, kind in CARS:
        motorcar(model, FR, s, p, colour, a=a, kind=kind)
    # The delivery: a blue tanker inside a row of cones.
    steel = (108, 126, 172)
    truck(model, FR, -1.36, 1.38, a=180, cab=(74, 96, 140), load="flat",
          colour=(110, 70, 80), length=0.66)
    lying_tank(model, FR, -1.27, 1.38, 0.17, 0.44, 0.095, steel)
    for side, wall in (("back p", 1.478), ("p", 1.282)):
        plate(model, FR, side, wall, box(-1.45, -1.12, 0.16, 0.19),
              (206, 200, 40))
    for s, p in ((-1.42, 0.95), (-1.22, 1.1), (-0.9, 1.26), (-0.76, 1.5)):
        add_frustum(model, FR, s, p, 0.045, 0.045, 0.0, 0.012, (240, 122, 10),
                    n=6)
        add_frustum(model, FR, s, p, 0.034, 0.008, 0.012, 0.12, (252, 132, 10),
                    n=8)
    # The skip behind the shop.
    navy = (12, 12, 142)
    ring_solid(model, FR, rect(1.36, 1.56, -1.66, -1.38), 0.0,
               rect(1.32, 1.6, -1.7, -1.34), 0.17, navy)
    add_block(model, FR, 1.36, 1.56, -1.66, -1.38, 0.17, 0.175, (30, 30, 50))
    # Road signs and a hydrant at the drives.
    for side, wall in (("s", 1.44), ("back s", 1.42)):
        plate(model, FR, side, wall, [
            (1.69 + 0.065 * math.cos(a), 0.17 + 0.065 * math.sin(a))
            for a in (math.pi * k / 6 for k in range(12))], navy)
        plate(model, FR, side, wall, box(1.672, 1.7, 0.14, 0.2),
              (236, 236, 240), off=0.012)
    limb(model, FR, [(1.43, 1.69, 0.0), (1.43, 1.69, 0.12)], 0.02, RIB)
    lathe(model, FR, 1.07, 1.75, [(0.03, 0.035, (150, 10, 10)),
                                  (0.1, 0.035, (150, 10, 10)),
                                  (0.13, 0.0, (150, 10, 10))], n=8)
    lathe(model, FR, -0.02, 1.72, [(0.0, 0.1, KERB), (0.03, 0.1, KERB)], n=10)
    limb(model, FR, [(-0.02, 1.72, 0.03), (-0.02, 1.72, 0.19)], 0.014, RIB)
    for side, wall in (("back p", 1.725), ("p", 1.715)):
        plate(model, FR, side, wall, [(-0.02, 0.15), (0.03, 0.195),
                                      (-0.02, 0.24), (-0.07, 0.195)], YELLOW)
    return model
