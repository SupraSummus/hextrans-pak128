"""HIGH_SCHOOL_1: three wings and a spine of pale rough stone, three
storeys under a dark red roof, with its car park, poplars, bicycle shed and
the cafe beside it."""
from __future__ import annotations

from tools.threed.building_kit import ground
from tools.threed.laid import stones
from tools.threed.plot import (
    COBBLE, box, cobbled, guard, limb, on_wall, plate, sashes)
from tools.threed.props import along, motorcar, person, turned_frame, wheel
from tools.threed.render import Model
from tools.threed.solids import (
    add_block, add_frustum, add_solid, add_spheroid)
from tools.threed.special_colours import WINDOW, WINDOW_LILAC
from tools.threed.textures import sheeting, trail, weathered, yard
from tools.threed.trees import SPINDLE, tree

DIMS = (3, 3)
FR = turned_frame(DIMS, 120)
PLOT = (FR, 1.86, 1.86)

STONE = (299, 289, 247)
COPING = (262, 249, 208)
ROOF = (58, 8, 4)
FRAME = (156, 116, 100)
KERB = (226, 226, 222)
ASPHALT = (88, 92, 94)
LAWN = (112, 128, 44)
MAST = (44, 46, 62)

TOP, RIM = 0.9, 0.96
FRONT, SPINE, BACK = -0.28, -1.06, -1.85
P0, P1 = -1.72, 1.2
WINGS = ((P0, -1.34), (-0.44, -0.04), (0.83, P1))
STOREYS = (0.735, 0.435, 0.12)
COLUMNS = [-1.578 + 0.2326 * k for k in range(7)] + [
    0.127 + 0.2326 * k for k in range(5)]


def windows(model, side, wall, at, floors):
    for z in floors:
        sashes(model, FR, side, wall, at, 0.135, z, 0.135, cols=2, rows=2,
               glass=WINDOW, frame=FRAME)


def door(model, side, wall, t):
    plate(model, FR, side, wall, box(t - 0.07, t + 0.07, 0, 0.27), (40, 40, 44),
          off=0.006)
    plate(model, FR, side, wall, box(t - 0.045, t + 0.055, 0.1, 0.255),
          WINDOW, off=0.01)
    plate(model, FR, side, wall, box(t - 0.045, t + 0.055, 0.01, 0.09),
          (78, 66, 58), off=0.01)
    plate(model, FR, side, wall, box(t - 0.02, t + 0.02, 0.285, 0.305),
          WINDOW_LILAC, off=0.02)


def block(model):
    wall = weathered(STONE, (277, 263, 221), size=0.016, share=0.5)
    red = yard(FR, ROOF, blotch=0.4, grain=0.7)
    boxes = [(SPINE, FRONT, P0, P1)] + [(BACK, SPINE, a, b) for a, b in WINGS]
    for b in boxes:
        add_block(model, FR, *b, 0, TOP, STONE, side_shader=wall, top_shader=red)
    ring = [(FRONT, P0), (FRONT, P1), (BACK, P1), (BACK, WINGS[2][0]),
            (SPINE, WINGS[2][0]), (SPINE, WINGS[1][1]), (BACK, WINGS[1][1]),
            (BACK, WINGS[1][0]), (SPINE, WINGS[1][0]), (SPINE, WINGS[0][1]),
            (BACK, WINGS[0][1]), (BACK, P0)]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        limb(model, FR, [(*a, RIM - 0.03), (*b, RIM - 0.03)], 0.055, COPING)
    # Twelve windows to a storey, the door in the place of two.
    windows(model, "s", FRONT, COLUMNS, STOREYS[:2])
    windows(model, "s", FRONT, COLUMNS[:5] + COLUMNS[7:], STOREYS[2:])
    plate(model, FR, "s", FRONT, box(-0.5, -0.1, 0, 0.32), (150, 148, 160),
          off=0.008)
    for t in (-0.385, -0.215):
        plate(model, FR, "s", FRONT, box(t - 0.07, t + 0.07, 0.02, 0.28),
              WINDOW, off=0.014)
    plate(model, FR, "s", FRONT, box(-0.305, -0.295, 0.02, 0.28), (20, 20, 24),
          off=0.016)
    for side, wall in (("back p", P1), ("p", P0)):
        windows(model, side, wall, (-1.01, -1.707), STOREYS[:2])
        for s in (-1.01, -1.707):
            door(model, side, wall, s)
        on_wall(model, FR, side, wall, (-0.47, -1.32), 0.05, 0.27, 0.29,
                (50, 52, 70), 0.02)
    # The courts between the wings and the backs, which pak128 hides.
    for side, wall in (("p", WINGS[1][0]), ("back p", WINGS[1][1]),
                       ("back p", WINGS[0][1]), ("p", WINGS[2][0])):
        windows(model, side, wall, (-1.707, -1.36), STOREYS)
    for a, b in WINGS:
        windows(model, "back s", BACK, ((a + b) / 2,), STOREYS)
    for a, b in ((WINGS[0][1], WINGS[1][0]), (WINGS[1][1], WINGS[2][0])):
        at = [a + (b - a) * (k + 0.5) / 4 for k in range(4)]
        windows(model, "back s", SPINE, at, STOREYS[:2])
        windows(model, "back s", SPINE, (at[0], at[1], at[3]), STOREYS[2:])
        door(model, "back s", SPINE, at[2])


def roof(model):
    grille = weathered((150, 156, 168), (30, 32, 38), size=0.014, share=0.9)
    for s, p in ((-0.69, -1.5), (-0.73, -0.36), (-0.7, 0.79)):
        add_block(model, FR, s - 0.14, s + 0.14, p - 0.07, p + 0.07, TOP,
                  TOP + 0.1, (128, 132, 146), side_color=(108, 112, 126),
                  top_shader=grille)
        plate(model, along(FR, s, p), "s", 0.14, box(-0.03, 0.03, TOP,
                                                     TOP + 0.06), (24, 24, 28))
    pale = (206, 206, 204)
    for s, p, h in ((-0.8, -0.95, 0.03), (-0.66, 0.12, 0.03), (-0.99, 0.5, 0.03),
                    (-1.6, -0.24, 0.09), (-1.66, -0.12, 0.05),
                    (-1.45, 0.98, 0.09), (-1.5, -1.52, 0.05)):
        add_frustum(model, FR, s, p, 0.028, 0.028, TOP, TOP + h, pale, n=8)


# Where cars turned in the snow, from the street round the island.
WAYS = (((0.8, 1.86), (0.85, 0.8), (0.92, 0.1), (0.95, -0.7), (0.8, -1.15),
         (0.45, -1.3), (0.1, -1.1), (0.02, -0.6), (0.05, 0.4), (0.3, 0.75),
         (0.72, 0.9), (0.95, 1.86)),
        ((0.88, 1.86), (0.78, 0.7), (0.85, 0.35), (1.1, 0.2)),
        ((0.8, 0.9), (0.88, -0.2), (1.05, -0.45)))


def grounds():
    light, brown = (176, 174, 172), (120, 122, 60)
    k, cobbles = 0.022, cobbled(FR)
    return yard(FR, COBBLE, laid=stones, zones=(
        (-1.86, 1.77, -1.86, 1.86, ASPHALT),
        (1.08, 1.74, -1.86, 0.5, light),
        (1.5, 1.72, -1.8, 0.48, LAWN),
        # The cafe's square and the strip on the other side.
        (-1.86, 0.65, 0.95, 1.86, KERB),
        (-1.86, 0.65 - k, 0.95 + k, 1.86, cobbles),
        (-1.86, FRONT + 0.02, -1.86, 1.23, brown),
        (-1.86, 0.62, -1.86, -1.62, KERB),
        (-1.86, 0.62 - k, -1.86, -1.62 - k, cobbles),
        # The island.
        (0.26, 0.65, -0.97, 0.42, KERB),
        (0.26 + k, 0.65 - k, -0.97 + k, 0.42 - k, LAWN),
        (1.2, 1.77, 0.95, 1.86, light), (1.77, 1.86, -1.86, 1.86, cobbles)),
        swept=[trail([(-0.2, -1.6), (-0.2, 1.2)], 0.12),
               trail([(-1.8, 1.3), (-0.05, 1.3)], 0.12),
               *(trail(way, 0.035, 0.45, gauge=0.09) for way in WAYS)])


def shed(model):
    """The bicycle shed: a pale roof that slants to glass."""
    f = along(FR, 1.5, 1.37)
    post, w = (150, 150, 156), 0.38
    for p in (-w, 0.0, w):
        limb(model, f, [(0.16, p, 0), (0.16, p, 0.16)], 0.02, post)
        limb(model, f, [(-0.17, p, 0), (-0.17, p, 0.25)], 0.02, post)
    pane = (150, 152, 166)
    add_block(model, f, 0.155, 0.165, -w, w, 0.02, 0.12, pane)
    for p in (-w, w):
        add_block(model, f, -0.17, 0.16, p - 0.004, p + 0.004, 0.02, 0.13, pane)
    ring = [(0.21, -w - 0.03, 0.15), (0.21, w + 0.03, 0.15),
            (-0.21, w + 0.03, 0.27), (-0.21, -w - 0.03, 0.27)]
    tin = sheeting(FR, (214, 214, 214), pitch=0.09, depth=0.12)
    add_solid(model, [f.world(*q) for q in ring],
              [f.world(s, p, z + 0.012) for s, p, z in ring], (214, 214, 214),
              top_shader=tin)
    for k in range(4):
        cycle(model, f, 0.0, -0.27 + 0.17 * k, None)


def cycle(model, f, s, p, rider):
    g = along(f, s, p, 0)
    for d in (-0.05, 0.05):
        wheel(model, g, d, 0.0, 0.032, (200, 200, 204), w=0.012)
    limb(model, g, [(-0.05, 0, 0.035), (0.02, 0, 0.06), (0.05, 0, 0.035)], 0.012,
         rider or (180, 60, 50))
    if rider:
        limb(model, g, [(0.0, 0, 0.06), (0.0, 0, 0.14)], 0.045, rider)
        add_spheroid(model, g, 0, 0, 0.165, 0.022, (220, 176, 60))


def motorcycle(model, s, p):
    g = along(FR, s, p, 60)
    red = (214, 24, 24)
    for d in (-0.08, 0.08):
        wheel(model, g, d, 0.0, 0.045, (90, 90, 92), w=0.03)
    limb(model, g, [(-0.08, 0, 0.05), (0.0, 0, 0.085), (0.08, 0, 0.05)], 0.035,
         red)
    limb(model, g, [(0.0, 0, 0.08), (0.02, 0, 0.17)], 0.07, (220, 190, 90))
    add_spheroid(model, g, 0.02, 0, 0.19, 0.03, (236, 214, 170))


def cafe(model):
    for k, s in enumerate((0.1, -0.29, -0.7, -1.13, -1.54)):
        p = 1.68 - 0.02 * (k % 2)
        add_frustum(model, FR, s, p, 0.013, 0.013, 0, 0.14, (60, 40, 30), n=6)
        dots = weathered((216, 16, 80), (40, 20, 210), size=0.04, share=0.6)
        add_frustum(model, FR, s, p, 0.115, 0.03, 0.12, 0.2, (190, 20, 120),
                    n=12, side_shader=dots)
        for t in (s, s - 0.19):
            add_block(model, FR, t - 0.055, t + 0.055, p - 0.05, p + 0.05, 0.04,
                      0.06, (176, 112, 12))
            for d in (-0.085, 0.085):
                add_block(model, FR, t - 0.025, t + 0.025, p + d - 0.02,
                          p + d + 0.02, 0, 0.05, (120, 74, 14))
        person(model, FR, s - 0.19, p + 0.1, k=k, z=-0.02)


def high_school():
    model = Model()
    ground(model, PLOT, grounds())
    block(model)
    roof(model)
    # The car park within its white fence.
    white = (244, 244, 244)
    guard(model, FR, [(1.04, -1.82), (1.74, -1.82), (1.74, 0.52), (1.16, 0.52)],
          0, 0.1, white, w=0.022, step=0.09, closed=False)
    for s, p, c, kind in (
            (1.32, -1.7, (236, 84, 66), "van"), (1.36, -1.43, (74, 142, 184), ""),
            (1.36, -1.17, (188, 156, 124), ""), (1.36, -0.92, (92, 124, 180), ""),
            (1.38, -0.68, (184, 20, 12), ""), (1.35, -0.09, (246, 14, 14), ""),
            (1.35, 0.22, (168, 166, 196), "")):
        motorcar(model, FR, s, p, c, kind=kind or "saloon")
    motorcar(model, FR, 0.44, 0.71, (222, 214, 130))
    motorcar(model, FR, 0.03, -0.62, (226, 230, 232), a=90)
    motorcycle(model, 0.94, -1.02)
    # The island with its sign and poplars.
    limb(model, FR, [(0.5, -0.64, 0), (0.5, -0.64, 0.05)], 0.02, MAST)
    add_block(model, FR, 0.49, 0.515, -0.67, -0.25, 0.03, 0.17, (176, 176, 178),
              side_shader=weathered((190, 190, 190), (140, 140, 144), size=0.03))
    for s, p, h in ((0.5, -0.86, 1.34), (0.5, 0.2, 1.33)):
        tree(model, FR, s, p, h, 0.18, (40, 126, 32), SPINDLE, foot=0.06)
    for k in range(4):
        s, p = 0.42, 1.05 + 0.227 * k
        add_frustum(model, FR, s, p, 0.035, 0.05, 0, 0.05, (130, 72, 48), n=8)
        tree(model, FR, s, p, 0.42, 0.055, (62, 142, 44), SPINDLE, foot=0.12,
             evergreen=True)
    add_frustum(model, FR, -0.86, -1.79, 0.05, 0.05, 0, 0.13, (36, 36, 190), n=10)
    shed(model)
    cafe(model)
    cycle(model, along(FR, 1.02, 0.6, 30), 0, 0, (52, 170, 100))
    cycle(model, along(FR, 1.07, 1.3, 30), 0, 0, (90, 150, 220))
    person(model, FR, -0.1, 0.3, k=0)
    for p in (0.66, 0.82):
        limb(model, FR, [(1.76, p, 0), (1.76, p, 0.09)], 0.022, white)
    for s, p in ((1.02, 0.6), (1.16, -1.0), (1.16, -0.3)):
        limb(model, FR, [(s, p, 0), (s, p, 0.07)], 0.03, white)
    for s, p in ((1.2, -1.76), (0.6, -1.61), (0.03, -1.64), (1.14, -1.05),
                 (1.15, -0.32), (1.18, 0.44), (0.0, 0.94), (0.61, 0.97),
                 (1.12, 0.87), (1.8, 0.93), (1.2, 1.76), (0.62, 1.78)):
        limb(model, FR, [(s, p, 0), (s, p, 0.42)], 0.017, MAST)
        limb(model, FR, [(s, p, 0.42), (s - 0.05, p + 0.03, 0.42)], 0.022, MAST)
        limb(model, FR, [(s - 0.05, p + 0.03, 0.41), (s - 0.08, p + 0.05, 0.41)],
             0.024, WINDOW_LILAC)
    return model
