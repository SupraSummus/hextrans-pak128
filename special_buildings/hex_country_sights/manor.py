"""MANOR_0: a brick manor on a U plan round a paved court, dormers and tall
chimneys on its red roofs, a terrace to the left and yews on the lawn."""
from __future__ import annotations

from tools.threed.building_kit import ground, wall_quad
from tools.threed.drawn import area, band
from tools.threed.laid import bricks, stones
from tools.threed.plot import cobbled, lathe, on_wall, sashes
from tools.threed.props import along, plot_of, shrub
from tools.threed.render import Model
from tools.threed.sights import stack
from tools.threed.solids import add_block
from tools.threed.textures import foliage, yard
from tools.threed.trees import thuja
from tools.threed.words import built

DIMS = (2, 2)
PLOT = plot_of(DIMS, (120, 1.24, 1.24))
TURN = -18              # of the house on its plot
BRICK, RED, CREAM = (196, 140, 100), (226, 108, 100), (320, 288, 236)
SASH, PANE = (246, 242, 246), (122, 116, 138)


def house(model, f):
    """Its walls and roofs, the front corner in the origin."""
    windows = dict(wide=6, low=3, high=10, rim="white", panes=2, paint="pane")
    dormers = dict(wide=6, high=7, paint="white", glass="pane",
                   roof="ridge")
    wing = dict(storeys=2, storey=15, paint="cream")
    roof = dict(kind="hip", eaves=2)
    brick = dict(paint="brick", brick=dict(paint="mortar", share=0.12))
    built(
        model, f, paints=dict(
            brick=(170, 112, 78), mortar=(205, 160, 125), pane=(118, 112, 135),
            roof=(212, 100, 92), ridge=(172, 66, 62), pale=(222, 158, 130),
            cream=(240, 214, 170), ivy=(62, 92, 44)),
        right=wing | brick | dict(
            at=[76, -39], wide=37, deep=68, windows=windows | dict(
                right=4, back=2, left=[14, 30]),
            roof=roof | dict(high=27, paint="pale", dormers=dormers | dict(
                right=[18, 34, 50]))),
        left=wing | dict(
            at=[15.5, -39], wide=31, deep=68,
            windows=windows | dict(left=4, back=2, right=[38, 54]),
            roof=roof | dict(high=27, dormers=dormers | dict(
                left=[14, 26, 38, 50]))),
        kitchen=dict(
            at=[44, -66], wide=27, deep=14, high=21, **brick,
            roof=dict(high=12)),
        front=wing | brick | dict(
            at=[47.25, -11.5], wide=94.5, deep=23,
            windows=windows | dict(front=[7, 24, 43, 86], back=[38, 51]),
            windows_hall=windows | dict(front=[55], floors="upper"),
            blotches=dict(paint="ivy", share=0.08),
            roof=roof | dict(high=20, dormers=dormers | dict(
                front=[12, 28, 46, 67, 85]))))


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
         cobbled(fr)),
        (area(to([(-1.0, 0.0), (-1.0, -0.12), (-0.62, -0.32), (-0.2, -0.34),
                  (0.12, -0.2), (0.2, 0.0)])),
         yard(fr, (168, 104, 74), laid=stones)),
        (area(to([(-1.3, 0.6), (-0.44, 0.6), (-0.44, 1.12), (-1.3, 1.12)])),
         cobbled(fr)))

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        rgb, keep = lawn(wx, wy, sx, sy, wz)
        for where, coat in layers:
            on = where(s, p)
            rgb[on] = coat(wx, wy, sx, sy, wz)[0][on]
        return rgb, keep
    ground(model, PLOT, shader)


def manor():
    model = Model()
    fr = PLOT[0]
    f = along(fr, 0.41, -0.95, TURN)
    grounds(model, fr, f)
    house(model, f)
    ivy = foliage((62, 92, 44), 0.05, gaps=0.35)
    for q, w, h in ((0.32, 0.05, 0.3), (0.64, 0.07, 0.42), (1.5, 0.08, 0.4),
                    (1.79, 0.07, 0.44)):
        add_block(model, f, 0.0, 0.012, q - w / 2, q + w / 2, 0.0, h,
                  (62, 92, 44), side_shader=ivy, top_shader=ivy)
    bays(model, f, bricks(f, BRICK))
    for s, p, z0, z1, w in ((-0.08, 0.05, 0.4, 0.74, 0.04),
                            (-0.3, 0.68, 0.6, 1.0, 0.05),
                            (-0.3, 1.03, 0.6, 1.03, 0.04),
                            (-0.7, 1.41, 0.7, 1.14, 0.05),
                            (-0.45, 1.57, 0.6, 1.1, 0.08)):
        chimney(model, f, s, p, z0, z1, w)
    for s, p, h, r in ((-1.06, -0.82, 0.74, 0.13), (-0.72, -1.0, 0.74, 0.14),
                       (-0.38, -1.08, 0.74, 0.15), (1.04, -1.08, 0.56, 0.12),
                       (1.1, -0.86, 0.54, 0.12)):
        thuja(model, fr, s, p, h, r, (74, 116, 52))
    for s, p, r, colour in ((-0.02, -0.16, 0.09, (128, 128, 44)),
                            (-0.95, -0.07, 0.07, (112, 60, 42)),
                            (-0.7, -0.1, 0.07, (72, 104, 44)),
                            (-0.5, -0.14, 0.07, (120, 52, 36)),
                            (-0.3, -0.12, 0.06, (150, 110, 88))):
        shrub(model, f, s, p, r, colour=colour)
    return model
