"""Kit of the signs and signals: where one stands on the hex tile, and the
parts it is made of.

A sign has an image for each of the six edges, `image[<edge>][<state>]`
(engine `roadsign_desc_t::place`), and stands beside the way
at a corner of that edge (`stand`).
Its frame has `+s` facing the traffic it is for,
and `+p` on the right of who reads it.
"""
from __future__ import annotations

from functools import partial

import numpy as np

from .building_kit import AMBIENT
from .livery import render_owned
from .render import LIT, HexCamera, Material, Model
from .solids import Frame, add_block, add_face
from .way import HEX_CORNERS, RIBI_BIT_NAMES, edge_frame, edge_midpoint, \
    ribi_label, right_corner

# From the tile centre to the corner a sign stands by.
CORNER_PULL = 0.8

# The `.dat` key and the name of each edge.
EDGES = tuple((ribi_label(1 << b), edge)
              for b, edge in enumerate(RIBI_BIT_NAMES))
# The key of each axis, and the lower of its edges.
AXES = tuple((ribi_label(1 << b | 1 << b + 3), RIBI_BIT_NAMES[b])
             for b in range(3))

POST_RGB = (214, 196, 176)
FOOT_RGB = (120, 104, 92)
POST_HALF_W = 0.016
FOOT_HALF_W = 0.022
FOOT_TOP = 0.04

RED, GREEN, YELLOW = range(3)
# Lit, in the colours that the engine keeps bright at night
# (`special_colours.LAMPS`), and dark.
LAMPS = {RED: ((255, 33, 29), (70, 22, 18)),
         GREEN: ((1, 221, 1), (16, 60, 30)),
         YELLOW: ((255, 255, 83), (72, 58, 14))}

BOARD_RGB = (22, 22, 24)
GLYPH_RGB = (255, 255, 255)
SLASH_RGB = (255, 60, 40)
BOARD_HALF_W = 0.03
BOARD_HALF_H = 0.042


def stand(edge: str, *, inward: bool, left: bool = False) -> Frame:
    """Frame at the corner on the right of the traffic that crosses
    `edge`, into the tile (`inward`) or out of it, `+s` facing that
    traffic; on its `left` where it drives on the left."""
    mx, my = edge_midpoint(edge)
    cx, cy = HEX_CORNERS[right_corner(edge, inward != left)]
    return Frame((mx, my) if inward else (-mx, -my),
                 origin=(CORNER_PULL * cx, CORNER_PULL * cy))


def in_front(fr: Frame) -> bool:
    """Whether what stands at `fr` (`stand`) is on the camera's side of
    the way, before its vehicles; not beside a way along the view."""
    x, y = fr.origin
    return y - (x * fr.u[0] + y * fr.u[1]) * fr.u[1] < -1e-6


# --- Parts --------------------------------------------------------------------

def plate(m: Model, fr: Frame, s: float, corners, rgb, *, facing=1,
          shader=None, material=None) -> None:
    """Face at `s` looking along `facing` times `+s`, over `(p, z)`
    corners."""
    add_face(m, [fr.world(s, p, z) for p, z in corners], rgb,
             outward=fr.world(s - facing, 0.0, 0.0), shader=shader,
             material=material)


def rect(p0, p1, z0, z1):
    return [(p0, z0), (p1, z0), (p1, z1), (p0, z1)]


def lamp(m: Model, fr: Frame, s: float, p: float, z: float, r: float,
         shown: int, on: bool = True) -> None:
    """Lamp of radius `r` of the colour `shown`, lit if `on`."""
    lit, dark = LAMPS[shown]
    plate(m, fr, s, rect(p - r, p + r, z - r, z + r), lit if on else dark,
          material=LIT if on else None)


def post(m: Model, fr: Frame, top: float) -> None:
    add_block(m, fr, -FOOT_HALF_W, FOOT_HALF_W, -FOOT_HALF_W, FOOT_HALF_W,
              0.0, FOOT_TOP, FOOT_RGB)
    add_block(m, fr, -POST_HALF_W, POST_HALF_W, -POST_HALF_W, POST_HALF_W,
              FOOT_TOP, top, POST_RGB)


# Marks on a board, `(rgb, (p, z) corners)` from its centre, drawn in
# order, each over the last: a fork for a choose area, struck through
# at its end, and bars for one way.
_G = 0.006
FORK = [(GLYPH_RGB, rect(-_G / 2, _G / 2, -0.026, 0.004))] + [
    (GLYPH_RGB, [(0.0, 0.0), (side * 0.016, 0.022),
                 (side * (0.016 - _G), 0.026), (-side * _G, 0.006)])
    for side in (-1, 1)]
END = FORK + [(SLASH_RGB, [(-0.02, -0.03), (-0.012, -0.03),
                           (0.02, 0.03), (0.012, 0.03)])]
BARS = [(GLYPH_RGB, rect(-0.014, 0.014, dz - _G / 2, dz + _G / 2))
        for dz in (-0.018, 0.0, 0.018)]


def board(m: Model, fr: Frame, s: float, p: float, z: float, marks) -> None:
    """Black board centred on `(p, z)`, with `marks` on it."""
    plate(m, fr, s, rect(p - BOARD_HALF_W, p + BOARD_HALF_W,
                         z - BOARD_HALF_H, z + BOARD_HALF_H), BOARD_RGB)
    for i, (rgb, corners) in enumerate(marks, 1):
        plate(m, fr, s + 0.001 * i,
              [(p + dp, z + dz) for dp, dz in corners], rgb)


# A plate, its face and its back, or its picture could not be read on
# whichever side the sun is not.
FACE, BACK = Material(glow=0.85), Material(glow=0.6)

# One pixel of a picture, a pixel of the hex cell seen square on.
PIXEL_W, PIXEL_H = 1 / 64, 1 / 52


def picture(m: Model, fr: Frame, s: float, p: float, z: float, rows,
            colours, back, *, mirror: bool = False) -> None:
    """The bitmap `rows`, its characters keyed in `colours` and `.`
    open, on a sheet centred on `(p, z)` that faces `+s`; its other side
    is the colour `back`."""
    if mirror:
        rows = [row[::-1] for row in rows]
    assert len({len(row) for row in rows}) == 1, rows
    w, h = len(rows[0]) * PIXEL_W, len(rows) * PIXEL_H
    face = np.array([[colours.get(c, (0, 0, 0)) for c in row]
                     for row in rows], float)
    drawn = np.array([[c != "." for c in row] for row in rows])

    def painted(rgb):
        def shader(wx, wy, sx, sy, wz):
            _, at = fr.local(wx, wy)
            col = np.clip(((at - p + w / 2) / PIXEL_W).astype(int),
                          0, len(rows[0]) - 1)
            row = np.clip(((z + h / 2 - wz) / PIXEL_H).astype(int),
                          0, len(rows) - 1)
            return rgb[row, col], drawn[row, col]
        shader.wants_z = True
        return shader

    sheet = rect(p - w / 2, p + w / 2, z - h / 2, z + h / 2)
    plate(m, fr, s, sheet, back, shader=painted(face), material=FACE)
    plate(m, fr, s - 0.002, sheet, back, facing=-1,
          shader=painted(np.full_like(face, back)), material=BACK)


# --- Bake ---------------------------------------------------------------------

def sign_cells(name: str, states: int, build, sides=EDGES):
    """The images of the sign `name` for `bake_keyed`: the model
    `build(state, edge)` for each of its states and `sides`."""
    yield from _cells(name, states, build, sides, HexCamera())


def axis_cells(name: str, build):
    """Those of what stands on both ways of an axis, `build(state, fr)`
    open or closed on the way along `fr`, in the light of a building."""
    yield from _cells(name, 2, lambda state, edge: build(
        state, edge_frame(edge)), AXES, HexCamera(ambient=AMBIENT))


def _cells(name, states, build, sides, camera):
    for state in range(states):
        for key, edge in sides:
            yield name, f"image[{key}][{state}]", \
                render_owned(build(state, edge), camera)


def axis_views(path: str, build) -> list:
    """What stands on both ways of an axis over pak128's, `image[0-3]`:
    N-S and E-W in the first state of `build(state, fr)`, then in the
    second."""
    from .square_diff import View
    return [View(path, partial(build, k // 2, Frame(((0, 1), (1, 0))[k % 2])), 0, 1,
                 key=f"image[{k}]", ambient=AMBIENT) for k in range(4)]
