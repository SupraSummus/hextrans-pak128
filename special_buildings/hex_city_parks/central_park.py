"""Little Central Park: a lake, a pond and gravel walks under dense
trees, in a stone wall with wooden gates.

`s` runs towards the lower right of the original's screen, `p` along the
park towards the upper right.  Two by six hexes are longer than the six
square tiles of the original; the park keeps its length and leaves the
rest to the engine's ground.
"""
from __future__ import annotations

import functools
import itertools

from tools.threed.building_kit import ground
from tools.threed.factory_kit import fence
from tools.threed.plot import limb
from tools.threed.props import along, person, pitched, plot_of, shade, shrub
from tools.threed.render import Model
from tools.threed.solids import add_block
from tools.threed.textures import masonry, render_coat, yard
from tools.threed.trees import BROAD, MOUND, SKIRTS, SPINDLE, clumped, ragged, tree

from .pools import pools

DIMS = (2, 6)
PLOT = plot_of(DIMS, (0, 1.24, 3.72))
FR = PLOT[0]

GRASS, GRAVEL, WATER = (102, 122, 46), (250, 242, 206), (134, 156, 222)
STONE, WOOD = (243, 243, 242), (74, 52, 34)

WALKS = (
    ((-1.13, -3.56), (-1.0, -3.33), (-0.92, -3.0)),
    ((-0.96, -3.34), (-0.83, -3.54), (-0.42, -3.71)),
    ((0.0, -3.39), (-0.04, -2.85), (0.21, -2.72), (0.71, -2.62), (0.63, -2.18),
     (0.74, -1.97), (0.51, -1.81), (0.08, -1.91)),
    ((0.3, -2.76), (0.71, -2.78), (1.22, -2.78)),
    ((0.44, -2.95), (0.78, -3.29), (1.06, -3.45)),
    ((-0.96, -2.18), (-0.79, -1.91), (-0.55, -1.96), (-0.72, -1.69),
     (-0.99, -1.38), (-1.17, -1.07), (-0.87, -1.16)),
    ((-0.65, -2.2), (-0.79, -1.91)),
    ((0.54, -1.35), (0.78, -0.72), (1.22, -0.82)),
    ((0.37, -0.5), (0.61, -0.5)),
    ((0.78, 0.15), (1.22, 0.14)),
    ((-0.31, 0.37), (-0.67, 0.34), (-1.04, 0.51), (-1.18, 0.9), (-0.77, 1.31),
     (-0.94, 1.68), (-0.75, 1.82), (-0.29, 1.94), (0.25, 1.89), (0.66, 1.97),
     (1.22, 1.97)),
    ((-0.79, 0.17), (-0.67, 0.34)),
    ((-1.22, 2.04), (-0.94, 1.68)),
    ((1.07, 1.7), (1.09, 2.16)),
    ((-0.82, 2.86), (-0.53, 2.67), (-0.72, 2.57)),
    ((-0.81, 3.41), (-0.33, 3.15), (-0.04, 3.2), (-0.12, 3.61)),
    ((0.2, 3.2), (-0.04, 3.2)),
    ((0.78, 2.72), (1.22, 2.71)),
    *(((-1.22, p), (-1.0, p + 0.1)) for p in (-2.66, -1.73, -0.37, 0.27, 2.46,
                                              3.4)))
POOLS = (
    [(-0.9, 0.65), (-0.92, 1.02), (-0.55, 1.24), (-0.16, 1.53), (0.2, 1.56),
     (0.59, 1.75), (0.8, 1.48), (0.73, 1.12), (0.88, 0.68), (0.93, 0.39),
     (0.76, 0.27), (0.47, 0.37), (0.03, 0.61), (-0.24, 0.54), (-0.62, 0.49)],
    [(-0.64, -1.81), (-0.87, -1.45), (-0.87, -1.21), (-0.62, -1.21),
     (-0.41, -1.47), (-0.12, -1.47), (0.32, -1.47), (0.15, -1.74),
     (-0.09, -1.74), (-0.41, -1.67)],
    [(0.62, -3.59), (0.45, -3.23), (0.72, -3.33), (0.78, -3.54)],
    [(0.85, 3.18), (0.87, 3.5), (0.97, 3.44), (0.95, 3.16)],
    [(0.08, 3.42), (0.01, 3.58), (0.07, 3.58), (0.15, 3.4)])

LAMPS = ((0.92, 1.89), (0.93, 1.2), (0.86, 0.23), (0.13, 0.15), (0.88, -0.84),
         (-0.69, 0.05), (0.92, -2.15), (-0.5, -2.2), (0.94, -2.68),
         (0.19, -2.84), (-1.14, -1.2))
dense = functools.partial(tree, dense=True)
# How the trees of each kind are made, and `(s, p, height, radius)` of
# each as they measure on the sheet.
TREES = (
    (dense, dict(colour=(74, 160, 26), outline=SPINDLE, foot=0.06), (
        (0.77, -2.67, 0.41, 0.06), (1.06, -2.24, 0.34, 0.06),
        (1.05, -2.73, 0.33, 0.06), (1.12, 0.17, 0.49, 0.08),
        (1.03, 0.55, 0.67, 0.1), (1.08, 1.33, 0.37, 0.06),
        (-1.02, 0.82, 0.36, 0.06), (-0.08, 3.02, 0.71, 0.1),
        (-0.09, 3.6, 0.68, 0.1), (0.22, 3.6, 0.66, 0.1),
        (0.83, 3.44, 0.89, 0.1), (1.06, 3.38, 0.74, 0.1),
        (0.99, 3.6, 0.78, 0.1))),
    (dense, dict(colour=(48, 136, 44), outline=SPINDLE, foot=0.07), (
        (-1.08, -3.48, 1.2, 0.15), (-1.08, -3.12, 1.2, 0.15),
        (0.05, -1.36, 1.2, 0.15), (0.02, -1.15, 0.9, 0.11))),
    (clumped, dict(colour=(98, 136, 22)), (
        (-0.35, -3.4, 0.94, 0.25), (0.93, -1.41, 0.82, 0.28))),
    (dense, dict(colour=(34, 82, 34), outline=MOUND, foot=0.16), (
        (-0.48, -2.81, 0.51, 0.2), (0.15, -1.06, 0.53, 0.21),
        (0.94, -1.97, 0.61, 0.21), (0.08, 0.27, 0.61, 0.21),
        (0.96, -0.39, 0.7, 0.24), (0.83, -0.6, 0.51, 0.21),
        (-0.63, 1.89, 0.51, 0.21), (0.15, 2.38, 0.41, 0.21),
        (0.74, 3.07, 0.53, 0.22), (-0.95, 3.5, 0.46, 0.15))),
    (clumped, dict(colour=(134, 168, 52)), (
        (-1.04, -2.08, 0.6, 0.15), (-1.08, -0.2, 0.54, 0.14),
        (-1.08, 0.11, 0.53, 0.14), (-1.06, 2.31, 0.5, 0.16))),
    (dense, dict(colour=(70, 118, 80), outline=MOUND, foot=0.08), (
        (-1.0, -1.59, 0.54, 0.21), (-0.84, 3.33, 0.91, 0.22),
        (-0.43, 3.48, 0.59, 0.21))),
    (dense, dict(colour=(22, 98, 24), outline=SKIRTS, foot=0.06, evergreen=True), (
        (-1.02, -0.93, 0.68, 0.2), (0.91, -1.02, 0.59, 0.15),
        (1.02, 0.91, 0.67, 0.2), (-1.02, 1.32, 0.68, 0.21),
        (0.81, 2.12, 0.61, 0.2))),
    (dense, dict(colour=(50, 60, 18), outline=SKIRTS, foot=0.05, evergreen=True), (
        (0.34, -2.56, 0.88, 0.28),)),
    (ragged, dict(colour=(44, 110, 62), outline=BROAD, foot=0.2), (
        (-0.24, -1.45, 0.92, 0.27), (-0.19, 2.19, 1.35, 0.39))),
    (ragged, dict(colour=(40, 82, 40), outline=BROAD, foot=0.28), (
        (-1.0, 0.45, 0.59, 0.21), (-0.58, -0.33, 0.53, 0.21),
        (0.59, -0.58, 0.53, 0.16), (1.02, 1.52, 0.51, 0.2),
        (0.85, 2.54, 0.49, 0.2))))
SHRUBS = ((0.08, -1.81, 0.14), (1.01, -2.48, 0.14), (-0.56, 1.37, 0.14),
          (0.15, 1.7, 0.14), (-0.5, 3.03, 0.12), (1.03, 2.2, 0.12),
          (0.78, -3.1, 0.06), (0.9, -3.09, 0.05), (1.05, -3.1, 0.05),
          (0.11, -3.42, 0.06), (0.39, -3.1, 0.06))
GATES = {       # the middles of the openings in each side of the wall
    "+s": (-2.83, -1.9, -0.82, 0.14, 1.69, 1.97, 2.7),
    "-s": (-2.66, -1.73, -1.04, -0.37, 0.27, 1.95,
           2.46, 3.4), "-p":
    (-1.1, -0.42, 0.3), "+p": (0.6,)}


def wall(model):
    """The stone wall, a pair of wooden gate leaves in each opening."""
    t, h, wide = 0.05, 0.13, 0.17
    coat = masonry(FR, STONE, h=0.05, w=0.1, vary=0.2, joint=0.95)
    for side, gates in GATES.items():
        edge, half = (1.24, 3.72) if side[1] == "s" else (3.72, 1.24)
        q0, q1 = sorted(((edge - t) * int(side[0] + "1"),
                         edge * int(side[0] + "1")))

        def piece(a, b, z, colour, **kw):
            box = (q0, q1, a, b) if side[1] == "s" else (a, b, q0, q1)
            add_block(model, FR, *box, 0.0, z, colour, **kw)
        ends = [-half, *(g + d * wide / 2 for g in gates for d in (-1, 1)), half]
        for a, b in zip(ends[::2], ends[1::2]):
            piece(a, b, h, STONE, side_shader=coat)
        for g in gates:
            for k in (-1, 1):
                for x, z in ((0.078, 0.16), (0.053, 0.145), (0.028, 0.13)):
                    piece(g + k * x - 0.007, g + k * x + 0.007, z, WOOD)


def furniture(model):
    for s, p in ((-0.53, -2.32), (-0.31, -0.26), (0.09, 2.12)):
        f, red = along(FR, s, p), (250, 10, 24)
        add_block(model, f, -0.15, 0.15, -0.06, 0.06, 0.075, 0.09, red)
        for q in (-0.11, 0.11):
            add_block(model, f, -0.15, 0.15, q - 0.025, q + 0.025, 0.04, 0.05,
                      red)
        for x in (-0.09, 0.09):
            add_block(model, f, x - 0.01, x + 0.01, -0.1, 0.1, 0.0, 0.06,
                      (110, 20, 20))
    # The keeper's hut and the drinks stall.
    pink = (216, 180, 180)
    pitched(model, FR, 0.13, 0.34, -3.28, -3.1, 0.13, 0.22,
            render_coat(FR, pink), (176, 146, 146), wall_colour=pink, over=0.02)
    blue = (150, 196, 232)
    add_block(model, FR, 0.09, 0.21, 3.18, 3.3, 0.0, 0.16, blue)
    add_block(model, FR, 0.08, 0.22, 3.17, 3.31, 0.16, 0.18, shade(blue, 0.75))
    for s, p in LAMPS:
        limb(model, FR, [(s, p, 0.0), (s, p, 0.2)], 0.016, (40, 42, 44))
        add_block(model, FR, s - 0.013, s + 0.013, p - 0.013, p + 0.013, 0.2,
                  0.23, (255, 240, 110))
    fence(model, [(FR.world(0.4, -3.06, 0)[:2], FR.world(1.18, -3.03, 0)[:2])],
          (190, 192, 190), h=0.06, post_every=0.04)
    for k, (s, p) in enumerate(((0.32, -2.81), (-0.93, 1.1), (-0.88, 1.15),
                                (0.7, -0.8), (0.4, 1.93), (-0.1, 3.3))):
        person(model, FR, s, p, k=k)


def central_park():
    model = Model()
    gravel = [(*a, *b, 0.19, GRAVEL) for walk in WALKS
              for a, b in itertools.pairwise(walk)]
    ground(model, PLOT, pools(FR, yard(
        FR, GRASS, lines=gravel, blotch=0.24, grain=0.24), WATER, POOLS))
    wall(model)
    furniture(model)
    for grow, look, places in TREES:
        for s, p, h, r in places:
            grow(model, FR, s, p, h, r, **look)
    for s, p, r in SHRUBS:
        shrub(model, FR, s, p, r, colour=(38, 92, 34))
    return model
