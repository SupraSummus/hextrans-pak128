"""The French garden: beds in clipped hedges round four fountains.

It is the same from all four sides but for the colours of the flowers.
"""
from __future__ import annotations

from tools.threed.building_kit import ground
from tools.threed.plot import limb
from tools.threed.props import bench, person, plot_of
from tools.threed.render import Model
from tools.threed.solids import add_block, add_frustum, add_spheroid
from tools.threed.special_colours import LAMP_YELLOW
from tools.threed.textures import flowers, mesh, water, yard
from tools.threed.trees import SPINDLE, tree

DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR = PLOT[0]

GRAVEL = (240, 232, 206)
BOX, BOX_SIDE = (158, 138, 70), (144, 158, 88)
SOIL, LEAF = (112, 52, 44), (34, 78, 34)
RED = ((220, 54, 20), (232, 70, 30), (250, 236, 226))
WHITE = ((250, 240, 255), (228, 190, 226), (255, 255, 255))
YELLOW = ((255, 250, 20), (240, 210, 20), (250, 250, 190))
HEDGE, CORNER, SIDE, MIDDLE = 0.08, 0.64, 0.72, 0.47


def box_hedge(model, s0, s1, p0, p1):
    add_block(model, FR, s0, s1, p0, p1, 0.0, HEDGE, BOX,
              top_shader=yard(FR, BOX, blotch=0.12, grain=0.2),
              side_shader=yard(FR, BOX_SIDE, blotch=0.2, grain=0.24))


def parterre(model, s0, s1, p0, p1, blooms, t=0.12):
    """A bed in its hedge."""
    for a in ((s0, s1, p0, p0 + t), (s0, s1, p1 - t, p1),
              (s0, s0 + t, p0 + t, p1 - t), (s1 - t, s1, p0 + t, p1 - t)):
        box_hedge(model, *a)
    if blooms:
        add_block(model, FR, s0 + t, s1 - t, p0 + t, p1 - t, 0.0, 0.05, LEAF,
                  top_shader=flowers(LEAF, *blooms, share=0.6))
    else:
        add_block(model, FR, s0 + t, s1 - t, p0 + t, p1 - t, 0.0, 0.02, SOIL)


def fountain(model, s, p):
    stone, basin = (170, 170, 124), (126, 174, 224)
    add_frustum(model, FR, s, p, 0.15, 0.15, 0.0, 0.05, stone, n=20)
    add_frustum(model, FR, s, p, 0.115, 0.115, 0.05, 0.053, basin, n=20,
                top_shader=water(FR, basin))
    spray = (232, 242, 255)
    add_frustum(model, FR, s, p, 0.022, 0.012, 0.05, 0.22, spray, n=6)
    for r, z, up in ((0.085, 0.16, 1.1), (0.055, 0.22, 1.2)):
        add_spheroid(model, FR, s, p, z, r, spray, rise=up, dome=True, rings=4,
                     n=10, shader=mesh(spray))


def lamp(model, s, p):
    black = (44, 46, 52)
    limb(model, FR, [(s, p, 0.0), (s, p, 0.24)], 0.018, black)
    add_block(model, FR, s - 0.015, s + 0.015, p - 0.015, p + 0.015, 0.23, 0.265,
              LAMP_YELLOW)
    add_block(model, FR, s - 0.022, s + 0.022, p - 0.022, p + 0.022, 0.265, 0.28,
              black)


def french_garden():
    model = Model()
    ground(model, PLOT, yard(FR, GRAVEL, blotch=0.06))
    e, m, t = 1.25, MIDDLE, 0.1
    for a in (1, -1):
        for b in (1, -1):
            parterre(model, *sorted((a * CORNER, a * e)),
                     *sorted((b * CORNER, b * e)),
                     WHITE if a != b else YELLOW)
            # A quarter of the middle, its corner cut for the fountain.
            q = (*sorted((a * t / 2, a * (m - t))), *sorted((b * t / 2,
                                                            b * (m - t))))
            add_block(model, FR, *q, 0.0, 0.05, LEAF,
                      top_shader=flowers(LEAF, *RED, share=0.6))
            for x0, x1, y0, y1 in ((m - t, m, 0, m - 0.09),
                                   (0, m - 0.09, m - t, m)):
                box_hedge(model, *sorted((a * x0, a * x1)),
                          *sorted((b * y0, b * y1)))
            fountain(model, a * 0.6, b * 0.6)
            lamp(model, a * 0.83, b * 0.42)
            lamp(model, a * 0.42, b * 0.83)
    for a in ((-t / 2, t / 2, -m + t, m - t), (-m + t, -t / 2, -t / 2, t / 2),
              (t / 2, m - t, -t / 2, t / 2)):
        box_hedge(model, *a)
    for k in (1, -1):
        parterre(model, -0.42, 0.42, *sorted((k * SIDE, k * e)), ())
        parterre(model, *sorted((k * SIDE, k * e)), -0.42, 0.42, ())
        for q in (-0.19, 0.17):
            for s, p in ((q, k * 1.0), (k * 1.0, q)):
                tree(model, FR, s, p, 0.42, 0.075, (28, 130, 8), SPINDLE,
                     foot=0.05, evergreen=True)
        black = (52, 54, 58)
        bench(model, FR, 0.0, k * 0.66, a=-90 * k, colour=black)
        bench(model, FR, k * 0.66, 0.0, a=90 + 90 * k, colour=black)
    for s, p, k in ((-0.84, 0.58, 0), (-0.87, 0.52, 2), (-0.76, -0.14, 3),
                    (0.12, -0.52, 0), (0.42, 0.86, 5), (0.36, 0.92, 0)):
        person(model, FR, s, p, k=k)
    return model
