"""MANOR_0: a brick manor on a U plan round a paved court, dormers and tall
chimneys on its red roofs, a terrace to the left and yews on the lawn."""
from __future__ import annotations

from tools.threed.building_kit import wall_quad
from tools.threed.drawn import area, band, fine_tiles
from tools.threed.plot import lathe, on_wall, sashes
from tools.threed.props import (
    along, pitched, plot_ground, plot_of, shade, shrub)
from tools.threed.render import Model
from tools.threed.sights import dormer, stack
from tools.threed.solids import add_block
from tools.threed.textures import foliage, masonry, render_coat, yard
from tools.threed.trees import SPINDLE, tree

DIMS = (2, 2)
PLOT = plot_of(DIMS, (120, 1.24, 1.24))
TURN = -18              # of the house on its plot
BRICK, RED, CREAM = (196, 140, 100), (226, 108, 100), (252, 228, 180)
SASH, PANE = (246, 242, 246), (122, 116, 138)
EAVE, RIDGE = 0.46, 0.88
# The wings, `(s0, s1, p0, p1)`, the front corner of the house in the
# origin: along the front, and back from it on the left and the right.
FRONT, LEFT, RIGHT = ((-0.62, 0.0, 0.0, 1.83), (-1.42, -0.1, 0.0, 0.6),
                      (-1.42, -0.1, 1.12, 1.83))


def wing(model, f, box, brick, roof=RED, ridge=RIDGE):
    s0, s1, p0, p1 = box
    if s1 - s0 < p1 - p0:
        f = along(f, 0.0, 0.0, 90)
        s0, s1, p0, p1 = p0, p1, -s1, -s0
    pitched(model, f, s0, s1, p0, p1, EAVE, ridge, brick, roof,
            wall_colour=BRICK, over=0.06, hip=0.3, tiles=fine_tiles)


def openings(model, f):
    """Two rows of sashes on every side."""
    low, high = 0.08, 0.28
    front = [0.14, 0.47, 0.83, 1.66]
    sashes(model, f, "s", 0.0, front, 0.13, low, 0.14, frame=SASH, glass=PANE)
    sashes(model, f, "s", 0.0, [*front, 1.07], 0.11, high, 0.13, frame=SASH,
           glass=PANE)
    for z in (low, high):
        for side, wall, at in (
                ("p", 0.0, [-1.2, -0.9, -0.6, -0.3]),
                ("back p", 1.83, [-1.1, -0.8, -0.5, -0.2]),
                ("back s", -1.42, [0.15, 0.45]),
                ("back s", -1.42, [1.3, 1.62]),
                ("back s", -0.62, [0.74, 0.98]),
                ("back p", 0.6, [-1.2, -0.85]), ("p", 1.12, [-1.1, -0.8])):
            sashes(model, f, side, wall, at, 0.11, z, 0.13, frame=SASH,
                   glass=PANE)


def bays(model, f, brick):
    # The front door under a small hood and the white bay beside it.
    on_wall(model, f, "s", 0.0, [1.06], 0.14, 0.0, 0.2, (226, 196, 150),
            0.006)
    on_wall(model, f, "s", 0.0, [1.06], 0.08, 0.0, 0.17, (50, 38, 36), 0.01)
    add_block(model, f, 0.0, 0.07, 0.96, 1.16, 0.2, 0.22, (214, 186, 140))
    add_block(model, f, 0.0, 0.1, 1.18, 1.44, 0.0, 0.42, (236, 206, 176),
              side_shader=brick)
    add_block(model, f, 0.0, 0.105, 1.175, 1.445, 0.24, 0.4, SASH)
    for z, h in ((0.06, 0.15), (0.26, 0.13)):
        sashes(model, f, "s", 0.105, [1.31], 0.22, z, h, cols=3, frame=SASH,
               glass=(150, 146, 166))
    add_block(model, f, -0.02, 0.13, 1.15, 1.47, 0.42, 0.45, RED)
    # The round bay on the corner, glazed all round, under a stone cap.
    s, p = 0.09, 0.07
    lathe(model, f, s, p, [(0.0, 0.105, BRICK), (0.13, 0.105, SASH),
                           (0.25, 0.105, CREAM), (0.25, 0.125, CREAM),
                           (0.37, 0.01, CREAM)], n=8)
    for k in range(8):
        g = along(f, s, p, 45 * k + 22.5)
        for q in (-0.018, 0.018):
            wall_quad(model, g, (0.098, q - 0.014), (0.098, q + 0.014), 0.15,
                      0.23, 0.004, PANE, (-1, 0))


def chimney(model, f, s, p, z0, z1, w=0.05):
    stack(model, f, s, p, z0, z1, w=w, colour=(206, 118, 84), pots=2)


def grounds(model, fr, f):
    """The lawn, the path to the door, the court and the terrace, whose
    brick rim bows out from the left side."""
    def to(points):
        return [fr.local(*f.world(s, p, 0)[:2]) for s, p in points]
    lawn = yard(fr, (108, 132, 46), blotch=0.3, grain=0.3)
    layers = (
        (band([(0.82, 0.02), (1.2, 0.02)], 0.2),
         yard(fr, (136, 146, 130), setts=0.04, grain=0.4)),
        (area(to([(-1.0, 0.0), (-1.0, -0.12), (-0.62, -0.32), (-0.2, -0.34),
                  (0.12, -0.2), (0.2, 0.0)])),
         yard(fr, (168, 104, 74), setts=0.04, grain=0.4)),
        (area(to([(-1.3, 0.6), (-0.6, 0.6), (-0.6, 1.12), (-1.3, 1.12)])),
         yard(fr, (130, 138, 124), setts=0.04, grain=0.4)))

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        rgb, keep = lawn(wx, wy, sx, sy)
        for where, coat in layers:
            on = where(s, p)
            rgb[on] = coat(wx, wy, sx, sy)[0][on]
        return rgb, keep
    plot_ground(model, PLOT, DIMS, shader)


def manor():
    model = Model()
    fr = PLOT[0]
    f = along(fr, 0.41, -0.95, TURN)
    grounds(model, fr, f)
    brick = masonry(f, BRICK, h=0.026, w=0.06, vary=0.3)
    wing(model, f, FRONT, brick)
    wing(model, f, LEFT, brick)
    # A low back kitchen across the end of the court.
    pitched(model, along(f, 0.0, 0.0, 90), 0.5, 1.0, 1.14, 1.42, 0.34, 0.54,
            brick, RED, wall_colour=BRICK, tiles=fine_tiles)
    wing(model, f, RIGHT, brick, (236, 170, 138))
    # The garden front is plastered, with ivy up the other.
    add_block(model, f, -1.42, -0.004, -0.004, 0.0, 0.0, EAVE - 0.02, CREAM,
              side_shader=render_coat(f, CREAM))
    ivy = foliage((62, 92, 44), 0.05, gaps=0.35)
    for q, w, h in ((0.32, 0.05, 0.3), (0.64, 0.07, 0.42), (1.5, 0.08, 0.4),
                    (1.79, 0.07, 0.44)):
        add_block(model, f, 0.0, 0.012, q - w / 2, q + w / 2, 0.0, h,
                  (62, 92, 44), side_shader=ivy, top_shader=ivy)
    openings(model, f)
    bays(model, f, brick)
    red = shade(RED, 0.98)
    for p in (0.23, 0.52, 0.89, 1.3, 1.65):
        dormer(model, f, -0.05, p, 0.55, 0, SASH, red, w=0.1, h=0.1,
               depth=0.16, glass=(170, 160, 180))
    for s in (-1.12, -0.9, -0.68, -0.46):
        dormer(model, f, s, 0.06, 0.56, -90, SASH, red, w=0.1, h=0.1,
               depth=0.16, glass=(170, 160, 180))
    for s in (-1.05, -0.75, -0.45):
        dormer(model, f, s, 1.77, 0.56, 90, SASH, red, w=0.1, h=0.1,
               depth=0.16, glass=(170, 160, 180))
    for s, p, z0, z1, w in ((-0.08, 0.05, 0.4, 0.74, 0.04),
                            (-0.31, 0.68, 0.7, 1.05, 0.05),
                            (-0.31, 1.03, 0.7, 1.06, 0.04),
                            (-0.7, 1.41, 0.7, 1.14, 0.05),
                            (-0.45, 1.57, 0.6, 1.1, 0.08)):
        chimney(model, f, s, p, z0, z1, w)
    for s, p, h, r in ((-1.06, -0.82, 0.74, 0.13), (-0.72, -1.0, 0.74, 0.14),
                       (-0.38, -1.08, 0.74, 0.15), (1.04, -1.08, 0.56, 0.12),
                       (1.1, -0.86, 0.54, 0.12)):
        tree(model, fr, s, p, h, r, (74, 116, 52), SPINDLE, foot=0.03,
             evergreen=True)
    for s, p, r, colour in ((-0.02, -0.16, 0.09, (128, 128, 44)),
                            (-0.95, -0.07, 0.07, (112, 60, 42)),
                            (-0.7, -0.1, 0.07, (72, 104, 44)),
                            (-0.5, -0.14, 0.07, (120, 52, 36)),
                            (-0.3, -0.12, 0.06, (150, 110, 88))):
        shrub(model, f, s, p, r, colour=colour)
    return model
