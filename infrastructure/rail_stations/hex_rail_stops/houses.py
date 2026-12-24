"""The rail stops with a house on the far platform, and the bare one."""
from __future__ import annotations

import math

from tools.threed.plot import Look, gabled, guard, limb, on_wall
from tools.threed.props import lean_to, ribbed, vaulted
from tools.threed.solids import Frame, add_block, add_frustum
from tools.threed.textures import render_coat, weathered
from tools.threed.through_stop import Reach, spaced

from .parts import (
    BLACK, STONE, Z, platforms, poster, seat, turned)

PANE, VERGE = (52, 52, 54), (214, 208, 200)


def tiled(fr: Frame, base):
    """Tiles too small to see but by their tones."""
    return weathered(base, [int(c * 1.16) for c in base], size=0.025)


def bare(under, house, over, fr: Frame, reach: Reach, look: Look):
    platforms(under, over, fr, reach, look, STONE, seam=True)


# --- VillageTrainStop ---------------------------------------------------------

TAN, TILE, TIN = (140, 116, 84), (190, 100, 60), (98, 96, 92)


def village(under, house, over, fr: Frame, reach: Reach, look: Look):
    platforms(under, over, fr, reach, look, STONE, seam=True)
    station(under, fr, look)
    lean_to(over, fr, (0.34, 0.395), (0.62, 0.31), reach.p0, reach.p1,
            look.roof(TIN),
            top_shader=None if look.snow else ribbed(fr, TIN, pitch=0.077))
    for p in spaced(reach, 0.62):
        add_block(over, fr, 0.55, 0.595, p - 0.022, p + 0.022, Z, 0.325,
                  BLACK)
    for p in (-0.47, 0.13, 0.48):
        seat(over, fr, 0.53, p, (74, 8, 10), long=0.17)
    # The board with the trains.
    add_block(over, fr, 0.23, 0.26, -0.575, -0.545, Z, 0.2, BLACK)
    lean_to(over, fr, (0.19, 0.27), (0.31, 0.215), -0.6, -0.52,
            (206, 206, 202), t=0.03, side_color=BLACK)


def station(model, fr: Frame, look: Look):
    """A tall house under a round roof with a lower wing, a glazed front
    and a porch."""
    s0, s1, p0, p1, eave = -0.605, -0.2, -0.11, 0.55, 0.385
    f = turned(fr, (s0 + s1) / 2, (p0 + p1) / 2)
    half, long = (s1 - s0) / 2, (p1 - p0) / 2
    roof = look.roof(TILE)
    vaulted(model, f, -long, long, -half, half, eave, 0.13,
            render_coat(fr, TAN, stain=0.2), roof, wall_colour=TAN)
    vaulted(model, f, -long - 0.015, long + 0.015, -half - 0.03, half + 0.03,
            eave - 0.005, 0.145, None, roof, z0=eave, wall_colour=TAN,
            tiles=None if look.snow else tiled)
    for p in (p0 - 0.035, p1 + 0.035):
        limb(model, f, [(p - (p0 + p1) / 2, (half + 0.03) * math.cos(a),
                         eave + 0.15 * math.sin(a))
                        for a in (math.pi * k / 8 for k in range(9))], 0.016,
             VERGE)
    for p in (0.06, 0.36):          # vents
        add_frustum(model, fr, -0.33, p, 0.045, 0.04, 0.5, 0.56, (72, 60, 48),
                    n=8)
    on_wall(model, fr, "s", s1, [0.03 + 0.085 * k for k in range(5)], 0.066,
            0.27, 0.355, PANE)
    on_wall(model, fr, "p", p0, (-0.3,), 0.1, 0.29, 0.35, PANE)
    on_wall(model, fr, "back p", p1, (-0.4,), 0.12, Z, 0.2, PANE)
    # The glazed front.
    add_block(model, fr, s1, -0.125, 0.0, 0.44, Z, 0.2, TAN)
    lean_to(model, fr, (s1, 0.255), (-0.105, 0.2), -0.015, 0.455,
            look.roof((112, 90, 66)))
    on_wall(model, fr, "s", -0.125, (0.05, 0.14, 0.26, 0.38), 0.06, 0.07,
            0.17, PANE)
    # The wing and its porch.
    gabled(model, fr, s0, -0.32, -0.45, p0, 0.225, 0.33, TAN, roof,
           ridge_on="p", over=0.03,
           tiles=None if look.snow else tiled)
    on_wall(model, fr, "p", -0.45, (-0.46,), 0.1, 0.1, 0.2, PANE)
    lean_to(model, fr, (-0.33, 0.245), (-0.175, 0.185), -0.6, p0 - 0.01, roof)
    for p in (-0.58, -0.4):
        limb(model, fr, [(-0.19, p, Z), (-0.19, p, 0.18)], 0.016,
             (140, 142, 146))
    on_wall(model, fr, "s", -0.32, (-0.2, -0.35), 0.08, Z, 0.19,
            (48, 38, 30))


# --- OfficeTrainStop ----------------------------------------------------------

BRICK, BAND, RED = (158, 108, 82), (66, 60, 52), (96, 14, 16)


def office(under, house, over, fr: Frame, reach: Reach, look: Look):
    """A brick block, half of its upper floor out over the platform
    behind a red balcony."""
    platforms(under, over, fr, reach, look, STONE, seam=True)
    back, front, out = -0.61, -0.28, -0.165
    p0, p1, wing, floor, top = -0.38, 0.56, 0.155, 0.17, 0.475
    coat = render_coat(fr, BRICK, stain=0.2)
    flat = (150, 86, 56)
    paint = tiled(fr, flat)
    for s1, a, z0 in ((front, p0, Z), (out, wing, floor)):
        add_block(under, fr, back, s1, a, p1, z0, top - 0.09, BRICK,
                  side_shader=coat)
        add_block(under, fr, back - 0.008, s1 + 0.012, a - 0.012, p1 + 0.008,
                  top - 0.09, top, BAND, top_shader=paint)
    on_wall(under, fr, "s", front, (-0.18, -0.05), 0.105, Z, 0.21, RED)
    on_wall(under, fr, "s", front, (0.35,), 0.34, Z, 0.16, (44, 38, 36))
    on_wall(under, fr, "s", out, (0.2, 0.3, 0.4, 0.5), 0.07, 0.25, 0.345,
            BLACK)
    on_wall(under, fr, "p", wing, (-0.22,), 0.06, 0.25, 0.345, BLACK)
    add_block(under, fr, front, out + 0.045, wing - 0.045, p1 + 0.03, floor,
              floor + 0.02, BAND)
    guard(under, fr, [(front, wing - 0.04), (out + 0.04, wing - 0.04),
                      (out + 0.04, p1 + 0.025)], floor + 0.02, 0.065,
          (124, 22, 26), w=0.013, step=0.045, closed=False)
    for s, colour in ((-0.53, (196, 92, 92)), (-0.38, (92, 92, 160))):
        poster(under, fr, s, p0, colour)
    limb(under, fr, [(-0.19, -0.54, Z), (-0.19, -0.54, 0.36)], 0.02,
         (84, 76, 66))
    limb(under, fr, [(-0.19, -0.54, 0.35), (-0.26, -0.54, 0.35)], 0.02,
         (84, 76, 66))
