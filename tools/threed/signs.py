"""Kit of the signs and signals: where one stands on the hex tile, and the
parts it is made of.

A sign has an image for each of the six edges, `image[<edge>][<state>]`
(engine `roadsign_desc_t::place`), and stands beside the way
at a corner of that edge (`stand`).
It may have two more, `image[<edge>_cw]` and `image[<edge>_ccw]`,
for the bends that lead to the edge (`LEANS`),
and `image_left` of each for where traffic keeps to the left.
Its frame has `+s` facing the traffic it is for,
and `+p` on the right of who reads it.
"""
from __future__ import annotations

import math
from functools import partial

import numpy as np

from .building_kit import AMBIENT
from .render import LIT, HexCamera, Material, Model, render
from .solids import Frame, add_face
from .special_colours import LAMP_GREEN, LAMP_RED, LAMP_YELLOW
from .square_diff import View
from .way import (
    HEX_CORNERS, RIBI_BIT_NAMES, edge_frame, edge_midpoint, ribi_label,
    right_corner)

# From the tile centre to the corner a sign stands by.
CORNER_PULL = 0.8

# The `.dat` key and the name of each edge.
EDGES = tuple((ribi_label(1 << b), edge)
              for b, edge in enumerate(RIBI_BIT_NAMES))
# The key of each axis, and the lower of its edges.
AXES = tuple((ribi_label(1 << b | 1 << b + 3), RIBI_BIT_NAMES[b])
             for b in range(3))

# The edge that the mirror of `mirrored` shows in the place of each.
IN_MIRROR = {edge: edge.translate(str.maketrans("EW", "WE"))
             for edge in RIBI_BIT_NAMES}


RED, GREEN, YELLOW = range(3)
# Lit, in the colours that the engine keeps bright at night
# (`special_colours.LAMPS`), and dark.
LAMPS = {RED: (LAMP_RED, (70, 22, 18)),
         GREEN: (LAMP_GREEN, (16, 60, 30)),
         YELLOW: (LAMP_YELLOW, (72, 58, 14))}

BOARD_RGB = (22, 22, 24)


# How far anticlockwise a way heads off the axis of the edge it leaves over,
# in degrees, by what the `.dat` key adds to the edge
# (engine `roadsign_desc_t::get_lean`).
LEANS = {"_cw": 30, "": 0, "_ccw": -30}


def stand(edge: str, *, inward: bool, left: bool = False, lean: float = 0,
          beside: float = CORNER_PULL / 2) -> Frame:
    """Frame by the corner on the right of the traffic that crosses
    `edge`, into the tile (`inward`) or out of it, `+s` facing that
    traffic; on its `left` where it drives on the left.  The way heads out
    over the edge `lean` degrees (`LEANS`) off its axis; the frame is
    `beside` it, half an edge being to the corner of a straight one."""
    mx, my = edge_midpoint(edge)
    cx, cy = HEX_CORNERS[right_corner(edge, inward != left)]
    a = math.atan2(my, mx) + math.radians(lean)
    ux, uy = math.cos(a), math.sin(a)
    along = CORNER_PULL * (cx * ux + cy * uy) - (mx * ux + my * uy)
    side = beside if inward != left else -beside    # left of the way out
    return Frame((ux, uy) if inward else (-ux, -uy),
                 origin=(mx + along * ux - side * uy,
                         my + along * uy + side * ux))


def to_eye(fr: Frame) -> Frame:
    """`fr`, turned about its own post by 30 degrees towards the camera if
    it stands edge-on to it, beside a way that runs across the view: what
    a signal shows would not be seen there."""
    x, y = fr.u
    if abs(y) > 1e-6:
        return fr
    return Frame((math.copysign(math.sqrt(0.75), x), -0.5), origin=fr.origin)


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
        return shader

    sheet = rect(p - w / 2, p + w / 2, z - h / 2, z + h / 2)
    plate(m, fr, s, sheet, back, shader=painted(face), material=FACE)
    plate(m, fr, s - 0.002, sheet, back, facing=-1,
          shader=painted(np.full_like(face, back)), material=BACK)


# The boards of the signals: a fork for a choose area, struck through at
# its end, and bars for one way.
FORK = ("KKKKK",
        "KWKWK",
        "KWKWK",
        "KKWKK",
        "KKWKK",
        "KKKKK")
END = ("KKKKR",
       "KWKRK",
       "KWRWK",
       "KRWKK",
       "RKWKK",
       "KKKKK")
BARS = ("KWWWK",
        "KKKKK",
        "KWWWK",
        "KKKKK",
        "KWWWK")
BOARD_HALF_W = 5 * PIXEL_W / 2


def board(m: Model, fr: Frame, s: float, p: float, z: float, rows,
          white=(255, 255, 255), red=(255, 60, 40)) -> None:
    """Black board centred on `(p, z)`, with the mark `rows` on it."""
    picture(m, fr, s, p, z, rows, {
        "K": BOARD_RGB, "W": white, "R": red}, BOARD_RGB)


# --- Bake ---------------------------------------------------------------------

CAMERA = HexCamera(ambient=AMBIENT)     # in the light of a building


def leaving(edge: str, lean: float, **kw) -> Frame:
    """Where a signal stands: for the trains that leave over `edge`."""
    return stand(edge, inward=False, lean=lean, **kw)


def mirrored(model: Model) -> Model:
    """`model` as in a mirror along the N-S axis."""
    def across(p):
        return (-p[0], *p[1:])

    out = model.moved(across, across, across)
    # Seen in a mirror, corners in counterclockwise order run clockwise.
    out.quads = [
        (a, d, c, b, *look, normals and [normals[k] for k in (0, 3, 2, 1)])
        for a, b, c, d, *look, normals in out.quads]
    return out


def sign_cells(name: str, states: int, build, place=leaving, leans=LEANS):
    """The images of the sign `name` for `bake_keyed`: the model
    `build(state, fr)` for each of its states, standing at
    `place(edge, lean)` for each edge and each of the `leans` it has
    images for; the others show the straight one.  For trains that keep
    to the left it is what a mirror shows beside the mirrored way, so its
    arms still reach for the track."""
    yield from _cells(name, states, build, [
        (key + suffix, place(edge, lean)) for key, edge in EDGES
        for suffix, lean in leans.items()])
    yield from _cells(
        name, states, lambda state, fr: mirrored(build(state, fr)),
        [(key + suffix, place(IN_MIRROR[edge], -lean)) for key, edge in EDGES
         for suffix, lean in leans.items()], "image_left")


def axis_cells(name: str, build):
    """Those of what stands on both ways of an axis, `build(state, fr)`
    open or closed on the way along `fr`."""
    yield from _cells(name, 2, build, [(key, edge_frame(edge))
                                       for key, edge in AXES])


def _cells(name, states, build, sides, image="image"):
    for state in range(states):
        for key, fr in sides:
            yield name, f"{image}[{key}][{state}]", \
                render(build(state, fr), CAMERA)


def edge_views(path: str, build, along: float, right: float) -> list:
    """What stands by each edge, `build(fr)`, over pak128's, that far
    `along` the way out over it and to the `right`; built askew to the
    view, so that `to_eye` leaves it and a mast has its ladder behind."""
    d = math.sqrt(0.5)
    return [View(path, partial(build, Frame((-x, -y), origin=(
        along * x + right * y, along * y - right * x))), 45, 1,
        key=f"image[{key}]", ambient=AMBIENT) for key, (x, y) in (
            ("n", (d, d)), ("e", (d, -d)), ("s", (-d, -d)), ("w", (-d, d)))]


def axis_views(path: str, build) -> list:
    """What stands on both ways of an axis over pak128's, `image[0-3]`:
    N-S and E-W in the first state of `build(state, fr)`, then in the
    second."""
    return [View(path, partial(build, state, Frame(way)), 0, 1,
                 key=f"image[{2 * state + k}]", ambient=AMBIENT)
            for state in (0, 1) for k, way in enumerate(((0, 1), (1, 0)))]
