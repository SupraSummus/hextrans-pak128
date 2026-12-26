"""The two large post offices: the old one under its hipped roofs, and
the modern block with the stair in a steel cage.

`s` runs towards the front, the lower left of the original's screen, and
`p` along it towards the lower right.
"""
from __future__ import annotations

import math

from tools.threed.building_kit import ground
from tools.threed.panes import SomeLit
from tools.threed.plot import gateway, limb, on_wall, sashes, wall_sign
from tools.threed.props import (
    along, pitched, rect, ring_solid, shade, turned_frame)
from tools.threed.render import Model
from tools.threed.sights import steps
from tools.threed.solids import add_block, add_frustum, add_solid
from tools.threed.special_colours import WINDOW_GREY, WINDOW_LILAC
from tools.threed.trees import tree
from tools.threed.textures import (
    felt, masonry, render_coat, roofing, yard)

from .slab import TILE

PAIR = (2, 1)
MIDDLE = turned_frame(PAIR, 120)
DEPTH = 0.51        # half of the modern one's plot, where the hexes meet
# The original's two tiles.
PLOT = MIDDLE, TILE / 2, TILE


# --- The old one --------------------------------------------------------------

CREAM = (255, 246, 198)
TILES = (104, 91, 92)
STONE = (188, 188, 190)
GLASS, SASH, REVEAL = (160, 152, 170), (240, 236, 236), (110, 92, 84)
FLOORS = ((0.07, 0.15), (0.3, 0.15), (0.6, 0.11))


def tiles(fr, colour):
    return roofing(fr, colour, course=0.03, tab=0.025, vary=0.3)


def lights(model, fr, side, wall, at, w, z, h, *, rows=2):
    """Windows with lace behind them, on dark sills."""
    on_wall(model, fr, side, wall, at, w + 0.02, z - 0.016, z, REVEAL,
            0.004)
    sashes(model, fr, side, wall, at, w, z, h, rows=rows,
           glass=SomeLit(0.3, GLASS, WINDOW_GREY),
           frame=SASH)


def old_house(model, fr, s0, s1, p0, p1, ridge, hip, coat):
    """A part of it, its ridge along `s`: a tiled skirt runs round below
    the windows of the attic."""
    pitched(model, fr, s0, s1, p0, p1, 0.74, ridge, coat, TILES,
            wall_colour=CREAM, hip=hip, over=0.06, tiles=tiles)
    d = 0.012
    add_block(model, fr, s0 - d, s1 + d, p0 - d, p1 + d, 0.0, 0.04, STONE)
    d = 0.055
    ring_solid(model, fr, rect(s0 - d, s1 + d, p0 - d, p1 + d), 0.5,
               rect(s0, s1, p0, p1), 0.57, TILES, side_shader=yard(
                   fr, TILES, blotch=0.1, grain=0.3))


def old_post():
    model = Model()
    ground(model, PLOT, yard(
        MIDDLE, (112, 138, 66), blotch=0.3, grain=0.3, zones=(
            (0.4, 1.0, -TILE, 0.8, (150, 150, 150)),
            (0.2, 1.0, -0.3, 0.17, (150, 150, 150)))))
    fr = MIDDLE
    coat = render_coat(fr, CREAM, stain=0.05)
    back, inner, front = -0.48, 0.33, 0.52
    a0, a1, b0, b1 = -0.96, -0.32, 0.18, 0.785      # the two wings
    side = along(fr, 0, 0, 90)      # its `s` is our `p`, its `p` our `-s`
    old_house(model, side, a0, b1, -inner, -back, 1.15, 0.4, coat)
    for p0, p1 in ((a0, a1), (b0, b1)):
        old_house(model, fr, -0.2, front, p0, p1, 0.99, 0.3, coat)
    for z, h in FLOORS:
        lights(model, fr, "s", front, (-0.75, -0.53, 0.37, 0.6), 0.09, z, h)
        lights(model, fr, "s", inner, [-0.22], 0.085, z, h)
        for face, wall in (("back p", b1), ("p", a0)):
            lights(model, fr, face, wall, (0.37, 0.19, 0.01, -0.17, -0.34),
                   0.085, z, h)
        lights(model, fr, "back s", back, (-0.78, -0.58, 0.41, 0.61), 0.09,
               z, h)
        if z > 0.1:
            lights(model, fr, "s", inner, [0.0], 0.085, z, h)
    lights(model, fr, "back s", back, (-0.24, -0.06, 0.12), 0.085, *FLOORS[2])
    e, gate = TILE / 2 - 0.03, -0.06
    porch(model, fr, back, gate)
    # The door between the wings, its canopy and the sign over it.
    gateway(model, fr, "s", inner, 0.0, 0.12, 0.25, leaf=(206, 188, 226),
            frame=(70, 58, 60))
    steps(model, fr, inner, front - 0.02, -0.12, 0.17, 0.05, (176, 176, 178),
          n=3)
    add_block(model, fr, inner, inner + 0.1, -0.08, 0.1, 0.26, 0.29, TILES)
    yellow = (250, 206, 20)
    add_block(model, fr, inner, inner + 0.03, -0.17, 0.05, 0.3, 0.34, yellow)
    add_block(model, fr, 0.36, 0.48, a1, a1 + 0.03, 0.06, 0.11, yellow)
    add_block(model, fr, front, front + 0.025, -0.47, -0.4, 0.05, 0.1, yellow)
    # Dormers in the hips, the chimney.
    for p in (-0.64, 0.48):
        dormer(model, along(fr, front - 0.02, p))
    for p in (-0.61, -0.28, -0.1, 0.07, 0.38):
        dormer(model, along(fr, back + 0.02, p, 180))
    for s in (0.05, -0.22):
        dormer(model, along(fr, s, b1 - 0.015, 90))
        dormer(model, along(fr, s, a0 + 0.015, -90))
    brick = (128, 96, 80)
    add_block(model, fr, -0.03, 0.08, -0.42, -0.31, 0.9, 1.19, brick,
              side_shader=masonry(fr, brick, h=0.025, w=0.05))
    # The wall round the garden, open before the house and beside it, a lamp
    # on either side of the street gate.
    for line in (((-e, gate - 0.33), (-e, -1.2), (e, -1.2), (e, -1.0)),
                 ((e, 0.84), (e, 1.2)),
                 ((0.3, 1.2), (-e, 1.2), (-e, gate + 0.33))):
        for (s0, p0), (s1, p1) in zip(line, line[1:]):
            s0, s1 = sorted((s0, s1))
            p0, p1 = sorted((p0, p1))
            t = 0.025
            add_block(model, MIDDLE, s0 - t, s1 + t, p0 - t, p1 + t, 0.0, 0.1,
                      STONE, side_shader=masonry(MIDDLE, STONE, h=0.04,
                                                 w=0.09))
    green = (70, 116, 98)
    for p in (gate - 0.33, gate + 0.33):
        limb(model, fr, [(-e, p, 0.0), (-e, p, 0.22)], 0.024, green)
        add_frustum(model, fr, -e, p, 0.045, 0.012, 0.22, 0.27, green,
                    n=8)
    green = (96, 146, 44)
    for s, p, h in ((0.2, 1.0, 0.62), (-0.24, 1.05, 0.62), (0.26, -1.05, 0.66),
                    (-0.14, -1.08, 0.66)):
        tree(model, MIDDLE, s, p, h, 0.38 * h, green, airy=True)
    return model


def porch(model, fr, wall, mid):
    """The street door, in a bay that bows out of the back under a flat
    roof."""
    w, bow = 0.33, 0.055
    plan = [(wall, mid - w), (wall - bow, mid - w / 3),
            (wall - bow, mid + w / 3), (wall, mid + w)]
    top = [(s - 0.01, p) for s, p in plan]
    for outline, z0, z1, colour in ((plan, 0.0, 0.53, CREAM),
                                    (top, 0.53, 0.59, (150, 152, 154))):
        add_solid(model, [fr.world(*q, z0) for q in outline],
                  [fr.world(*q, z1) for q in outline], colour)
    for k, ((s0, p0), (s1, p1)) in enumerate(zip(plan, plan[1:])):
        f = along(fr, (s0 + s1) / 2, (p0 + p1) / 2,
                  180 - math.degrees(math.atan2(s1 - s0, p1 - p0)))
        if k == 1:
            gateway(model, f, "s", 0.0, 0.0, 0.11, 0.22,
                    leaf=(206, 188, 226), frame=(70, 58, 60))
        else:
            lights(model, f, "s", 0.0, [0.0], 0.14, 0.05, 0.18)
        lights(model, f, "s", 0.0, [0.0], 0.14, 0.32, 0.16)
        on_wall(model, f, "s", 0.0, [0.0], 0.18, 0.25, 0.29, (250, 206, 20),
                0.012)
    for p in (mid - w, mid + w):
        add_block(model, fr, wall - 0.035, wall + 0.01, p - 0.03, p + 0.03,
                  0.0, 0.64, CREAM)


def dormer(model, f):
    """A small window under a gable that runs into the roof, looking
    along `s` from the origin."""
    pitched(model, f, -0.16, 0.0, -0.055, 0.055, 0.86, 0.9,
            render_coat(f, TILES), TILES, z0=0.76, wall_colour=TILES,
            over=0.02, thick=0.012, tiles=tiles)
    lights(model, f, "s", 0.0, [0.0], 0.06, 0.79, 0.065, rows=1)


# --- The modern one -----------------------------------------------------------

GREY, KERB = (208, 208, 208), (142, 142, 142)
YELLOW = (246, 216, 10)
VIOLET = (236, 222, 255)
STEEL = (196, 196, 198)
TOP = 1.4
FRONT, BACK, END = 0.41, -0.35, 1.21


def outline(grow=0.0, r=0.2, n=5):
    """The plan of the block, from the front corner at `-END` round: its
    corners are sharp in front and round at the back."""
    q = r + grow
    arc = [(math.sin(a), math.cos(a)) for a in
           (math.pi / 2 * k / n for k in range(n + 1))]
    back = [(BACK + r - q * x, END - r + q * y) for x, y in arc]
    return [(FRONT + grow, -END - grow), (FRONT + grow, END + grow), *back,
            *[(s, -p) for s, p in reversed(back)]]


def ring(model, fr, outer, inner, z0, z1, colour):
    """A band between two closed outlines, or along part of them."""
    for a, b, c, d in zip(outer, outer[1:], inner[1:], inner):
        add_solid(model, [fr.world(*q, z0) for q in (a, b, c, d)],
                  [fr.world(*q, z1) for q in (a, b, c, d)], colour)


def glazed_front(model, fr):
    """The street front and its round corners: bands of windows from one
    end wall to the other, shop windows below, a yellow canopy."""
    glass, dark = (150, 176, 166), (44, 50, 50)

    def way(grow, s):
        """Along the walls from `s` on one end round to `s` on the other."""
        _, right, *curve = outline(grow)
        return [(s, right[1]), *curve, (s, -right[1])]

    def bay_posts(s, z0, z1):
        """Dark posts between the panes, evenly along the walls."""
        line = way(-0.002, s)
        run = [0.0]
        for a, b in zip(line, line[1:]):
            run.append(run[-1] + math.dist(a, b))
        n = round(run[-1] / 0.135)
        for k in range(n + 1):
            at = run[-1] * k / n
            i = min(sum(r <= at for r in run), len(line) - 1)
            t = (at - run[i - 1]) / (run[i] - run[i - 1])
            (s0, p0), (s1, p1) = line[i - 1], line[i]
            q = s0 + (s1 - s0) * t, p0 + (p1 - p0) * t
            limb(model, fr, [(*q, z0), (*q, z1)], 0.026, dark)

    for s, z0, z1 in ((0.28, 0.0, 0.3), *((0.115, z, z + 0.125) for z in
                                          (0.52, 0.83, 1.14))):
        ring(model, fr, way(0.006, s), way(0.0, s), z0, z1, glass)
        bay_posts(s, z0, z1)
    ring(model, fr, way(0.05, FRONT), way(0.0, FRONT), 0.3, 0.385, YELLOW)
    for p in (-0.45, 0.63):
        gateway(model, fr, "back s", BACK - 0.012, p, 0.28, 0.24, leaf=(
            104, 128, 120), frame=dark, leaves=2)
    for p in (-0.7, 0.1, 0.9):
        add_block(model, fr, BACK - 0.05, BACK, p - 0.04, p + 0.04, 0.15,
                  0.19, YELLOW)
    wall_sign(model, fr, "POSTAMT", "back s", BACK, 0.55, 1.266, dot=0.0185,
              ink=(104, 104, 106), board=None, off=0.01)


def stair(model, fr, p0, p1):
    """The stair before the front: landings in a lattice of steel, the
    lift doors beside them."""
    out, deck = FRONT + 0.075, (120, 120, 122)
    a, b, lift = p0, p0 + 0.31, p0 + 0.36       # the flights lie from a to b
    storey = TOP / 4
    on_wall(model, fr, "s", FRONT, [(p0 + p1) / 2], p1 - p0, 0.0, TOP,
            (112, 112, 114))
    for k in range(4):
        z = storey * k
        add_block(model, fr, FRONT, out, p0, p1, z + storey - 0.03,
                  z + storey, deck)
        on_wall(model, fr, "s", FRONT, [lift + 0.11], 0.09, z + 0.03, z + 0.2,
                (240, 164, 50), 0.012)
        for q0, q1 in ((a, b), (b, a)):
            limb(model, fr, [(out, q0, z + 0.02), (out, q1, z + storey)],
                 0.018, STEEL)
        limb(model, fr, [(FRONT + 0.035, a, z),
                         (FRONT + 0.035, b, z + storey)], 0.03,
             (150, 150, 152))
        limb(model, fr, [(out, lift, z + 0.12), (out, p1, z + 0.12)], 0.014,
             STEEL)
    for p in (a, b, lift, p1):
        limb(model, fr, [(out, p, 0.0), (out, p, TOP)], 0.026, STEEL)
    add_block(model, fr, FRONT - 0.12, out + 0.01, p0 - 0.01, p1 + 0.01, TOP,
              TOP + 0.07, KERB, top_shader=felt(fr, (120, 120, 120)))


def modern_post():
    model = Model()
    fr = MIDDLE
    ground(model, (fr, DEPTH, TILE),
           yard(fr, (158, 156, 156), setts=0.08, grain=0.2))
    plan = outline()
    add_solid(model, [fr.world(*q, 0.0) for q in plan],
              [fr.world(*q, TOP) for q in plan], GREY,
              side_shader=render_coat(fr, GREY, stain=0.04),
              top_shader=yard(fr, (206, 206, 206), blotch=0.06, grain=0.05))
    rim, inside = outline(0.012), outline(-0.05)
    ring(model, fr, rim + rim[:1], inside + inside[:1], TOP, TOP + 0.05, KERB)

    for side, wall in (("s", FRONT), ("back s", BACK)):
        for z in (0.45, 0.77, 1.08):        # the joints between the storeys
            on_wall(model, fr, side, wall, [0.0], 2 * END - 0.4, z, z + 0.012,
                    shade(GREY, 0.93), 0.003)

    # The yard side is nearly blank: slits of the back stairs, low windows of
    # the sorting hall, a duct.
    slits = ((-1.06, 0.53), (-0.68, 0.51), (-0.3, 0.47), (1.05, 0.5))
    for p, z0 in slits:
        for k in range(3):
            on_wall(model, fr, "s", FRONT, [p], 0.035, z0 + 0.315 * k,
                    z0 + 0.315 * k + 0.115, WINDOW_LILAC)
    on_wall(model, fr, "s", FRONT, (-1.02, -0.79, -0.46, -0.23), 0.14, 0.16,
            0.225, VIOLET)
    for p in (-0.9, -0.76):
        add_block(model, fr, FRONT, FRONT + 0.05, p - 0.045, p + 0.045, 0.03,
                  0.11, (214, 212, 196))
    limb(model, fr, [(FRONT + 0.015, 0.21, 0.0), (FRONT + 0.015, 0.21, TOP)],
         0.03, (140, 140, 142))
    for z in (0.2, 0.52, 0.83, 1.15):
        on_wall(model, fr, "s", FRONT, [0.09], 0.05, z, z + 0.05,
                (150, 150, 150))
    add_block(model, fr, FRONT, FRONT + 0.05, 0.98, 1.14, 0.0, 0.14,
              (190, 190, 190))
    stair(model, fr, 0.35, 0.92)
    glazed_front(model, fr)
    for z in (0.12, 0.52, 0.83, 1.14):
        on_wall(model, fr, "back p", END, [0.33], 0.03, z, z + 0.12,
                WINDOW_LILAC)
        on_wall(model, fr, "p", -END, (0.3, 0.36), 0.03, z, z + 0.12,
                WINDOW_LILAC)

    # On the roof: the stair's head, tanks and fans, a rail.
    add_block(model, fr, 0.14, FRONT - 0.03, -0.17, 0.05, TOP, TOP + 0.13,
              (206, 206, 206), top_shader=felt(fr, (130, 130, 130)))
    on_wall(model, fr, "back p", 0.05, [0.26], 0.13, TOP + 0.01, TOP + 0.11,
            (200, 150, 20))
    for s, p in ((0.08, 0.22), (0.1, 0.41), (-0.1, 0.62), (-0.18, 0.87)):
        for d in (-0.035, 0.035):
            add_block(model, fr, s - 0.05, s + 0.05, p + d - 0.03,
                      p + d + 0.03, TOP, TOP + 0.08 + d, (224, 220, 200))
    for s, p in ((0.2, 0.84), (0.12, 0.95)):
        add_frustum(model, fr, s, p, 0.05, 0.04, TOP, TOP + 0.11,
                    (240, 240, 240), n=10)
    limb(model, fr, [(0.0, 0.5, TOP + 0.05), (0.18, 0.5, TOP + 0.05),
                     (0.18, 0.72, TOP + 0.05)], 0.03, STEEL)
    limb(model, fr, [(-0.2, -0.75, TOP + 0.05), (-0.2, 0.9, TOP + 0.05)],
         0.014, (240, 240, 240))
    for p in (-0.75, -0.02, 0.5):
        add_block(model, fr, -0.225, -0.175, p - 0.05, p + 0.05, TOP,
                  TOP + 0.06, shade(GREY, 0.9))
    return model
