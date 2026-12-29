"""The road depot: patched red render, a flat tiled roof in two steps."""
from __future__ import annotations

from tools.threed.laid import tiles
from tools.threed.plot import on_wall
from tools.threed.props import along
from tools.threed.shaders import everywhere, pixel_noise
from tools.threed.solids import Frame, add_block
from tools.threed.special_colours import PLAYER
from tools.threed.textures import cloud

from .shell import (
    BACK, EXIT, LEFT, RIGHT, shade_floor, side, vent, wall)

RED, GREY = (142, 58, 52), (140, 122, 116)
TILES = (190, 112, 82)
RIM, EDGE = (118, 26, 24), PLAYER[0][4]
STEEL, GAP = (56, 82, 98), (140, 82, 76)
NIGHT = (22, 32, 46)
W, D, EAVE = 0.55, 0.575, 0.49  # half its plan, the lower roof
TOP_W, TOP = 0.35, 0.625        # the raised part, as deep as the house
DOOR = (-0.36, 0.3)


def patched(fr: Frame):
    """Red paint, gone from the grey render below in large patches."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        n = 0.7 * cloud(s + p, wz, 0.16, 2) + 0.3 * cloud(s + p, wz, 0.05)
        m = (n + 0.7 * wz > 0.72)[:, None]
        rgb = [[float(c) for c in GREY]] * (1 - m) + m * [
            [float(c) for c in RED]]
        k = 0.82 + 0.2 * cloud(s + p, wz * 0.3, 0.05, 1) + \
            0.06 * pixel_noise(sx, sy)
        return everywhere(rgb * k[:, None])
    return shader


def depot(model, fr: Frame):
    coat = patched(fr)
    roof = tiles(along(fr, 0, -D - 0.03), TILES)
    shade_floor(model, fr, -W, W, -D, D)
    for which, half, deep, door in (
            (EXIT, W, D, [(DOOR[0], EAVE - 0.02), (DOOR[1], EAVE - 0.02)]),
            (RIGHT, D, W, None), (BACK, W, D, None), (LEFT, D, W, None)):
        wall(model, side(fr, which), -half, half, -deep, EAVE, RED,
             top_shader=coat, side_color=GREY, inside=NIGHT, door=door)
    # A gutter of light along the foot of the walls inside.
    for s in (-W + 0.035, W - 0.055):
        add_block(model, fr, s, s + 0.02, -D, D, 0.0, 0.05, (104, 116, 124))
    back = side(fr, BACK)
    on_wall(model, back, "p", -D, (-0.02,), 0.58, 0.0, EAVE - 0.03, GAP)
    on_wall(model, back, "p", -D, [-0.26 + 0.12 * k for k in range(5)], 0.1,
            0.0, EAVE - 0.02, STEEL, 0.01)

    e = 0.025
    add_block(model, fr, -W - e, W + e, -D - e, D + e, EAVE, EAVE + 0.018,
              RIM, top_shader=roof)
    add_block(model, fr, -TOP_W, TOP_W, -D, D, EAVE, TOP, RED,
              side_shader=coat)
    add_block(model, fr, -TOP_W - 0.02, TOP_W + 0.02, -D - 0.02, D + 0.02,
              TOP, TOP + 0.015, RIM)
    add_block(model, fr, -TOP_W - 0.02, TOP_W + 0.02, -D - 0.02, D + 0.02,
              TOP + 0.015, TOP + 0.03, EDGE)
    add_block(model, fr, -TOP_W, TOP_W, -D, D, TOP + 0.03, TOP + 0.034,
              TILES, top_shader=roof)
    for k in range(6):
        p = -0.49 + 0.194 * k
        for s in (-0.17, 0.24):
            vent(model, fr, s, p, TOP + 0.034)
        for s in (-0.47, 0.47):
            vent(model, fr, s, p, EAVE + 0.018)
    add_block(model, fr, -0.06, 0.12, -0.03, 0.0, TOP + 0.034, TOP + 0.06,
              (52, 54, 58))
