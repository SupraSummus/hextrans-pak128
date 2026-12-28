"""The extended station hall: a round hall between a row of shops and a
car rental, round a forecourt.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right; the drum stands in the far corner.
"""
from __future__ import annotations

import numpy as np

from tools.threed.building_kit import ground
from tools.threed.laid import gravel
from tools.threed.plot import limb, on_wall, wall_sign
from tools.threed.props import (
    along, bench, flat_block, leafy, motorcar, person, plot_of, rect,
    ring_solid, shrub, walls_of)
from tools.threed.render import GLASS, Material, Model
from tools.threed.solids import add_block, add_face, add_frustum
from tools.threed.special_colours import WINDOW, WINDOW_LILAC
from tools.threed.textures import (
    curtain, glazing, render_coat, stripes, trail, yard)
from tools.threed.trees import poplar

HALL_DIMS = (2, 2)
HALL_PLOT = plot_of(HALL_DIMS, (120, 1.24, 1.24))
FR = HALL_PLOT[0]

WHITE, GRAVEL = (300, 293, 287), (230, 209, 197)
TARMAC, FLAGS = (89, 93, 94), (112, 113, 118)
VERGE = (104, 94, 40)
BAR = (206, 200, 200)
BLUE = (166, 194, 238)
DRUM = (-0.77, -0.77)
PLASTER = Material(glow=0.85)   # white all round


def rotunda(z0, z1, half, *, slits=False):
    """Two windows in the drum, towards the forecourt and away from it,
    `half` degrees to either side of their middle, and `slits` between."""
    white, pane, bar = (np.array(c, float) for c in (WHITE, WINDOW, BAR))

    def shader(wx, wy, sx, sy, wz):
        s, p = FR.local(wx, wy)
        off = np.degrees(np.arctan2(p - DRUM[1], s - DRUM[0])) % 180 - 45
        rgb = np.repeat(white[None], len(wx), 0)
        lit = np.abs(off) < half
        if slits:
            lit |= (np.abs(off - 90) < 17) & ((off - 73) % 12 < 9)
        lit &= (wz > z0) & (wz < z1)
        t, z = (off + half) / (half / 3), (wz - z0) / 0.056
        rgb[lit] = pane
        rgb[lit & ((t % 1.0 < 0.1) | (z % 1.0 < 0.3))] = bar
        return rgb, np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def drum(model):
    s, p = DRUM
    n, r = 32, 0.5
    add_frustum(model, FR, s, p, r - 0.05, r - 0.05, 0.0, 0.18, WINDOW, n=n,
                side_shader=rotunda(0.0, 0.18, 36))
    add_frustum(model, FR, s, p, r, r, 0.18, 0.58, WHITE, n=n,
                side_shader=rotunda(0.29, 0.55, 33, slits=True),
                material=PLASTER)
    add_frustum(model, FR, s, p, r + 0.02, r + 0.02, 0.58, 0.62,
                (190, 190, 192), n=n)
    seam = (150, 160, 162)
    add_frustum(model, FR, s, p, r - 0.01, r - 0.01, 0.6, 0.624, GRAVEL, n=n,
                top_shader=yard(FR, GRAVEL, lines=[
                    (s - 1, p + d, s + 1, p + d, 0.03, seam)
                    for d in (-0.22, 0.22)]))
    skylight(model, s - 0.24, p + 0.2, 0.624)


def skylight(model, s, p, z):
    add_block(model, FR, s - 0.05, s + 0.05, p - 0.05, p + 0.05, z, z + 0.02,
              (120, 150, 152))
    add_block(model, FR, s - 0.025, s + 0.025, p - 0.025, p + 0.025, z + 0.02,
              z + 0.024, (214, 220, 220))


def shops(model):
    """The low row on the left, a cafe under striped awnings at its end."""
    s0, s1, p0, p1, top = -0.35, 1.1, -1.12, -0.64, 0.25
    coat = render_coat(FR, WHITE, stain=0.05)
    kw = dict(roof=GRAVEL, wall_colour=WHITE)
    flat_block(model, FR, s0, s1, p0, p1, top, coat, **kw)
    add_block(model, FR, 0.08, 0.11, p0, p1, top, top + 0.035, WHITE)
    for s, p in ((0.8, -0.9), (0.42, -0.95), (-0.02, -0.95)):
        skylight(model, s, p, top)
    glass = dict(z0=0.03, z1=0.19, colour=WINDOW)
    on_wall(model, FR, "s", s1, (-0.92, -0.8, -0.71), 0.075, **glass)
    on_wall(model, FR, "s", s1, [-1.06], 0.07, 0.0, 0.17, (100, 70, 54))
    for face, wall in (("back p", p1), ("p", p0)):
        on_wall(model, FR, face, wall, [0.4 - 0.12 * k for k in range(5)], 0.1,
                **glass)
        on_wall(model, FR, face, wall, (0.9, 0.7, 0.55), 0.13, **glass)
    # The awnings, tables and potted plants under them.
    a, b = 0.48, 0.98
    for wall, out in ((p1, 0.13), (p0, -0.11)):
        add_face(model, [FR.world(a, wall, 0.21), FR.world(b, wall, 0.21),
                         FR.world(b, wall + out, 0.13),
                         FR.world(a, wall + out, 0.13)], (230, 160, 80),
                 outward=FR.world(0.7, wall, 0.0), shader=stripes(
                     FR, (240, 150, 70), (90, 150, 90), pitch=0.05))
        for k in range(4):
            s, p = 0.55 + 0.12 * k, wall + 0.85 * out
            add_block(model, FR, s - 0.02, s + 0.02, p - 0.02, p + 0.02, 0.0,
                      0.05, (60, 50, 46))
            shrub(model, FR, s, p, 0.035, colour=(70, 96, 60))
    # The badge on the roof's edge, the pylon at the corner.
    f = along(FR, 0.42, p1 + 0.01, 90)
    for r, c, off in ((0.07, (230, 170, 30), 0.0), (0.045, (40, 190, 40),
                                                    0.012)):
        ring_solid(model, f, rect(off, off + 0.012, -r, r), 0.27 - r / 2,
                   rect(off, off + 0.012, -r, r), 0.27 + r / 2, c)
    add_block(model, FR, 1.11, 1.2, -0.68, -0.56, 0.0, 0.38, WHITE)
    for k in range(6):
        for face, wall, at in (("back p", -0.56, 1.155), ("p", -0.68, 1.155)):
            on_wall(model, FR, face, wall, [at], 0.05, 0.04 + 0.055 * k,
                    0.078 + 0.055 * k, (255, 110, 40))


def rental(model):
    """The blue glazed hall on the right."""
    s0, s1, p0, p1, top = -1.13, -0.5, 0.31, 1.2, 0.48
    add_block(model, FR, s0, s1, p0, p1, 0.0, top, BLUE, material=GLASS,
              side_shader=curtain(FR, BLUE, (196, 214, 246), t=0.15, z=0.16,
                                  bar=0.08, sky=0.16),
              top_shader=gravel(FR, GRAVEL))
    for a in walls_of(s0, s1, p0, p1, 0.03):
        add_block(model, FR, *a, top, top + 0.05, WHITE)
    skylight(model, -0.95, 0.45, top)
    dark = (36, 40, 44)
    on_wall(model, FR, "s", s1, [0.77], 0.28, 0.0, 0.2, dark)
    on_wall(model, FR, "back p", p1, [-0.9], 0.26, 0.0, 0.18, dark)
    on_wall(model, FR, "back s", s0, [0.7], 0.28, 0.0, 0.16, (96, 130, 190))
    # Beside the drum the wall is plastered, a strip of windows on top.
    on_wall(model, FR, "p", p0, [-0.94], 0.38, 0.0, top, (250, 230, 218))
    on_wall(model, FR, "p", p0, (-1.03, -0.85), 0.16, 0.38, 0.43, WINDOW,
            0.01)
    wall_sign(model, FR, "RENT", "s", s1, 0.78, 0.42, dot=0.029,
              ink=(330, 40, 24), board=None, off=0.03, bold=True)
    # The link to the drum.
    flat_block(model, FR, -1.08, -0.62, -0.35, p0, 0.28, render_coat(
        FR, WHITE, stain=0.05), roof=GRAVEL, wall_colour=WHITE)
    on_wall(model, FR, "s", -0.62, [0.17], 0.18, 0.0, 0.18, WINDOW)
    on_wall(model, FR, "back s", -1.08, [0.16], 0.13, 0.0, 0.17, (94, 62, 44))
    add_block(model, FR, -1.16, -1.08, -0.09, 0.06, 0.0, 0.24, WHITE)
    on_wall(model, FR, "back s", -1.16, [-0.015], 0.08, 0.0, 0.16,
            (176, 176, 180))


def shelter(model):
    """The glazed bus shelter in the middle, its roof an arch."""
    f = along(FR, 0.0, 0.05)
    teal = (120, 176, 172)
    net = glazing(f, (190, 214, 212), teal, s=0.06, p=0.06, w=0.3)
    arc = ((-0.13, 0.15), (-0.09, 0.19), (0.0, 0.21), (0.09, 0.19),
           (0.13, 0.15))
    for (a, y), (b, z) in zip(arc, arc[1:]):
        add_face(model, [f.world(a, -0.2, y), f.world(a, 0.2, y),
                         f.world(b, 0.2, z), f.world(b, -0.2, z)], teal,
                 outward=f.world(0, 0, 0), shader=net)
    for q in (-0.19, 0.0, 0.19):
        for a in (-0.12, 0.12):
            limb(model, f, [(a, q, 0.0), (a, q, 0.16)], 0.014, teal)
    bench(model, f, -0.05, 0.05)


def cycles(model, s, p):
    """A rack across the pavement, half full."""
    f = along(FR, s, p)
    for k in range(9):
        c = (150, 110, 96) if k > 3 else (224, 26, 30)
        x = -0.26 + 0.065 * k
        limb(model, f, [(x, -0.05, 0.0), (x, -0.03, 0.075), (x, 0.03, 0.075),
                        (x, 0.05, 0.0)], 0.014, c)


def station_hall():
    model = Model()
    fr = FR
    ground(model, HALL_PLOT, yard(fr, TARMAC, blotch=0.12, zones=(
        (-1.3, 1.3, -1.3, -0.45, FLAGS), (-1.3, -0.4, -1.3, 0.3, FLAGS),
        (0.05, 1.1, -0.02, 0.22, FLAGS), (-0.3, 1.3, 1.07, 1.3, VERGE)),
        lines=[(0.95, -0.4, 0.75, -0.4, 0.05, (226, 226, 224)),
               (-0.38, -0.44, 1.24, -0.44, 0.03, (70, 66, 62)),
               (-0.38, -0.44, -0.38, 0.31, 0.03, (70, 66, 62))],
        swept=[trail(way, 0.035, 0.45, gauge=0.09) for way in (
            ((1.24, -0.32), (0.3, -0.32), (-0.1, -0.2), (-0.15, 0.4),
             (0.0, 0.62), (1.24, 0.62)),
            ((1.24, 0.3), (0.7, 0.35), (-0.1, 0.4), (-0.4, 0.7)))]))
    shops(model)
    drum(model)
    rental(model)
    shelter(model)
    cycles(model, 0.5, 0.1)
    for s, p, c, a in ((0.38, -0.27, (255, 226, 20), 180),
                       (1.0, 0.42, (186, 106, 96), 180),
                       (0.57, 0.47, (222, 218, 70), 180),
                       (-0.28, 0.77, (52, 112, 176), 0)):
        motorcar(model, fr, s, p, c, a=a)
    leafy(model, fr, 0.86, 0.98, 0.62, colour=(112, 138, 34))
    poplar(model, fr, 0.27, 1.14, 0.44, 0.06, colour=(50, 146, 20))
    poplar(model, fr, -0.06, 1.14, 0.44, 0.06, colour=(50, 146, 20))
    white = (236, 236, 236)
    for s, p in ((1.12, 0.25), (1.18, -0.14), (0.47, -0.14), (-0.28, -0.25),
                 (0.42, 0.24), (-0.24, 0.24)):
        limb(model, fr, [(s, p, 0.0), (s, p, 0.4)], 0.02, white)
        add_block(model, fr, s - 0.035, s + 0.035, p - 0.02, p + 0.02, 0.4,
                  0.42, WINDOW_LILAC)
    for k, (s, p) in enumerate((
            (-0.3, -0.7), (-0.24, -0.66), (0.17, -0.14), (0.21, -0.1),
            (1.0, -0.06), (0.86, 0.02), (-0.2, 0.2), (0.32, 0.12),
            (-0.35, -0.3), (0.6, -0.48))):
        person(model, fr, s, p, k=k)
    return model
