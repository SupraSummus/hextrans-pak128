"""The botanical garden: a hall of glass in a dark frame, the keeper's
house with a lean-to of white glass, and three trees between them.

`s` runs towards the lower left of the original's screen, `p` towards the
lower right.  Two hexes are 1.0 wide where they meet and the original's
tile 1.24, so the strip of grass in front of the glass is narrower.
"""
from __future__ import annotations

import numpy as np

from tools.threed.plot import gateway, limb, on_wall, sashes
from tools.threed.props import (
    along, person, pitched, plot_ground, plot_of)
from tools.threed.render import Model
from tools.threed.solids import add_block, add_face
from tools.threed.textures import cloud, flowers, masonry, roofing, yard
from tools.threed.trees import MOUND, SKIRTS, ragged

DIMS = (1, 2)
PLOT = plot_of(DIMS, (90, 1.24, 0.5))
FR = PLOT[0]

IRON, WHITE = (62, 62, 72), (222, 224, 236)
BRICK, SLATE = (222, 124, 84), (66, 98, 148)
LAWN, BUSHES = (118, 126, 48), (24, 78, 28)


def behind_glass(pane, share):
    """Panes of a colour with the plants showing through, more of them
    towards the ground."""
    pane = np.array(pane, float)
    dark, light = np.array((26, 62, 30), float), np.array((92, 190, 92), float)

    def shader(wx, wy, sx, sy, wz):
        n = cloud(wx + 0.7 * wz, wy - 0.7 * wz, 0.022)[:, None]
        m = cloud(wx - wz, wy + wz, 0.05, 1)
        seen = np.clip(share + 0.9 * (m - 0.5) - 0.8 * wz, 0.1, 0.9)[:, None]
        rgb = pane * (1 - seen) + (dark + (light - dark) * n * n) * seen
        return rgb, np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def glazed(model, section, p0, p1, bays, bar, pane, share, w):
    """A glass hall along `p`: `section`, `(s, z)` points from the ground
    on one side over the roof to the other, glazed between `bays` ribs."""
    middle = FR.world(sum(s for s, _ in section) / len(section),
                      (p0 + p1) / 2, 0.1)
    coat = behind_glass(pane, share)
    for a, b in zip(section, section[1:]):
        add_face(model, [FR.world(a[0], p0, a[1]), FR.world(a[0], p1, a[1]),
                         FR.world(b[0], p1, b[1]), FR.world(b[0], p0, b[1])],
                 pane, outward=middle, shader=coat)
        limb(model, FR, [(b[0], p0, b[1]), (b[0], p1, b[1])], w, bar)
    for p in (p0, p1):
        floor = section[0]
        for a, b in zip(section[1:], section[2:]):
            add_face(model, [FR.world(floor[0], p, floor[1]),
                             FR.world(a[0], p, a[1]), FR.world(b[0], p, b[1])],
                     pane, outward=middle, shader=coat)
    for k in range(bays + 1):
        p = p0 + (p1 - p0) * k / bays
        limb(model, FR, [(s, p, z) for s, z in section], w, bar)


def hall(model):
    front, back, top = -0.04, -1.02, 0.41
    glazed(model, ((front, 0.0), (front, 0.29), (front - 0.15, top),
                   (back + 0.15, top), (back, 0.29), (back, 0.0)),
           -0.3, 0.47, 4, IRON, (186, 192, 190), 0.75, 0.02)
    # The end towards the lower right is a wall of posts.
    for k in range(1, 6):
        s = front + (back - front) * k / 6
        limb(model, FR, [(s, 0.475, 0.0), (s, 0.475, top)], 0.022, IRON)
    for z in (0.02, 0.28):
        limb(model, FR, [(front, 0.475, z), (back, 0.475, z)], 0.02, IRON)
    for p in (-0.05, 0.2):
        limb(model, FR, [(front - 0.15, p, top), (back + 0.15, p, top)], 0.026,
             IRON)


def house(model):
    s0, s1, p0, p1 = 0.3, 0.98, -0.52, 0.16
    pitched(model, FR, s0, s1, p0, p1, 0.33, 0.64,
            masonry(FR, BRICK, h=0.03, w=0.06), SLATE, wall_colour=BRICK,
            hip=0.32, over=0.09)
    lilac, blue = (226, 206, 250), (58, 86, 170)
    on_wall(model, FR, "s", s1, [-0.14], 0.3, 0.07, 0.24, blue, 0.004)
    sashes(model, FR, "s", s1, (-0.22, -0.06), 0.13, 0.08, 0.15, cols=3, rows=1,
           glass=lilac, frame=blue)
    gateway(model, FR, "s", s1, -0.41, 0.12, 0.25, leaf=blue, frame=blue)
    sashes(model, FR, "s", s1, [-0.4], 0.07, 0.1, 0.13, cols=1, rows=1,
           glass=lilac, frame=blue)
    sashes(model, FR, "back s", s0, (-0.35, -0.05), 0.14, 0.09, 0.14,
           glass=lilac, frame=blue)
    sashes(model, FR, "back p", p0, (0.5, 0.8), 0.13, 0.09, 0.14, glass=lilac,
           frame=blue)
    # Long dormers in the two slopes towards the camera.
    cream = (255, 232, 196)
    for f, wide in ((along(FR, 0.95, -0.17), 0.36),
                    (along(FR, 0.66, 0.12, 90), 0.24)):
        a, b, low, high = -wide / 2, wide / 2, 0.37, 0.465
        add_block(model, f, -0.1, 0.0, a, b, low, high, cream)
        sashes(model, f, "s", 0.0, (a / 2, b / 2), b - 0.02, low + 0.012,
               0.065, rows=1, glass=lilac, frame=(70, 74, 140))
        add_face(model, [f.world(0.03, a - 0.03, high),
                         f.world(0.03, b + 0.03, high),
                         f.world(-0.16, b, high + 0.05),
                         f.world(-0.16, a, high + 0.05)], SLATE,
                 outward=f.world(0, 0, 0), shader=roofing(f, SLATE))
    add_block(model, FR, 0.36, 0.42, -0.24, -0.18, 0.4, 0.66, (250, 214, 176))
    add_block(model, FR, 0.365, 0.415, -0.235, -0.185, 0.66, 0.68, (30, 26, 24))


def lean_to(model):
    """White glass against the wall of the house."""
    s0, s1, p0, p1 = 0.43, 1.02, 0.16, 0.42
    coat = behind_glass((214, 222, 220), 0.75)
    middle = FR.world(0.7, 0.2, 0.05)
    section = ((p1, 0.0), (p1, 0.14), (p0, 0.26))
    for a, b in zip(section, section[1:]):
        add_face(model, [FR.world(s0, *a), FR.world(s1, *a), FR.world(s1, *b),
                         FR.world(s0, *b)], WHITE, outward=middle, shader=coat)
        limb(model, FR, [(s0, *b), (s1, *b)], 0.018, WHITE)
    for s in (s0, s1):
        add_face(model, [FR.world(s, p0, 0.0), *(FR.world(s, *q)
                                                 for q in section)], WHITE,
                 outward=middle, shader=coat)
    for k in range(5):
        s = s0 + (s1 - s0) * k / 4
        limb(model, FR, [(s, *q) for q in section], 0.016, WHITE)


def garden(model):
    trunk = (168, 104, 46)
    for s, p, h, r, colour in ((-0.02, -0.3, 1.08, 0.25, (80, 104, 20)),
                               (0.1, -0.22, 0.74, 0.22, (80, 104, 20)),
                               (0.2, 0.12, 0.64, 0.27, (104, 146, 68))):
        ragged(model, FR, s, p, h, r, colour, MOUND, foot=0.3, bark=trunk)
    ragged(model, FR, 0.22, -0.4, 0.95, 0.22, (86, 120, 84), SKIRTS, foot=0.1,
           evergreen=True)
    # The wire fence between the lean-to and the hall.
    for s in (0.3, 0.13):
        limb(model, FR, [(s, 0.4, 0.0), (s, 0.4, 0.15)], 0.024, WHITE)
    for z in (0.05, 0.1):
        limb(model, FR, [(0.3, 0.4, z), (-0.04, 0.4, z)], 0.008, (30, 52, 24))
    # Tulips and the name of the garden before the house.
    add_block(model, FR, 1.04, 1.14, -0.3, 0.34, 0.0, 0.03, LAWN,
              top_shader=flowers((74, 116, 32), (255, 240, 60), (240, 30, 30),
                                 (40, 130, 255), share=0.35))
    for p in (-0.42, -0.33):
        limb(model, FR, [(1.1, p, 0.0), (1.1, p, 0.09)], 0.014, (40, 36, 34))
    add_block(model, FR, 1.09, 1.11, -0.42, -0.33, 0.045, 0.1, (250, 240, 236))
    person(model, FR, 1.15, -0.46, k=2)


def green_house():
    model = Model()
    plot_ground(model, PLOT, DIMS, yard(FR, LAWN, blotch=0.3, grain=0.35, zones=(
        (-1.24, 0.0, -0.5, 0.5, BUSHES), (0.96, 1.06, -0.5, -0.33,
                                         (124, 120, 92)))))
    hall(model)
    house(model)
    lean_to(model)
    garden(model)
    return model
