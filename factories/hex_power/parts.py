"""What several of the power plants share: the plot of three by three
tiles, lamps and walls open at the top."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.plot import limb
from tools.threed.props import along, plot_of, rect, shade
from tools.threed.render import LIT
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.special_colours import LAMP_YELLOW
from tools.threed.textures import yard

CONCRETE = (190, 188, 180)
DARK = (58, 60, 66)
BIG = plot_of((3, 3))
FR = BIG[0]


def patch(model, fr: Frame, r, colour, shader=None):
    """Ground on the plan rectangle `r`, `(s0, s1, p0, p1)`, alone,
    swept in winter."""
    shader = shader or yard(fr, colour, blotch=0.1)
    shader.winter = shader
    add_face(model, [fr.world(s, p, 0.003) for s, p in rect(*r)], colour,
             outward=fr.world(0, 0, -1), shader=shader)


def lamp(model, fr: Frame, s, p, h, a=90.0):
    """A thin mast, its light `a` degrees from `s`, lit at night."""
    f = along(fr, s, p, a)
    limb(model, f, [(0, 0, 0), (0, 0, h)], 0.016, (150, 152, 152))
    add_block(model, f, 0.0, 0.035, -0.01, 0.01, h - 0.025, h - 0.008,
              LAMP_YELLOW, material=LIT)
    add_block(model, f, 0.0, 0.035, -0.01, 0.01, h - 0.008, h, DARK)


def rounded(s0, s1, p0, p1, r, n=4):
    """The plan of a block with round corners."""
    return [(s + r * math.cos(a), p + r * math.sin(a))
            for q, (s, p) in enumerate(((s1 - r, p1 - r), (s0 + r, p1 - r),
                                        (s0 + r, p0 + r), (s1 - r, p0 + r)))
            for a in ((q + k / n) * math.pi / 2 for k in range(n + 1))]


def hollow(model, fr: Frame, poly, inner, floor, top, colour, inside,
           **kw):
    """The upper end of a wall round `poly`, open above a roof at
    `floor`: its outside, the rim as far as `inner` and the inside."""
    mid = tuple(np.mean(poly, axis=0))
    n = len(poly)
    for k in range(n):
        a, b, c, d = poly[k], poly[(k + 1) % n], inner[(k + 1) % n], inner[k]
        add_face(model, [fr.world(*a, floor), fr.world(*b, floor),
                         fr.world(*b, top), fr.world(*a, top)], colour,
                 outward=fr.world(*mid, floor), **kw)
        add_face(model, [fr.world(*q, top) for q in (a, b, c, d)],
                 shade(colour, 0.9), outward=fr.world(*mid, floor - 9))
        away = [2 * q - m for q, m in zip(d, mid)]
        add_face(model, [fr.world(*d, floor), fr.world(*c, floor),
                         fr.world(*c, top), fr.world(*d, top)], inside,
                 outward=fr.world(*away, floor))
