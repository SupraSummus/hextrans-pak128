"""Traffic lights for the hex grid, keyed by the arms of the junction.

The engine draws a traffic light as two images,
the arms of the junction in `ribi_t::lower_half` (SE, S, SW)
before the vehicles and those in `upper_half` (NW, N, NE) behind them,
and finds each in the light list by that set of arms and the state:
`lightimage[<arms>][<state>]`, the states N-S, NW-SE and NE-SW green,
then the same three yellow
(engine `roadsign_desc_t::get_light_image_id`).
`lightimage_left` is the same list for drive-on-left.

Each arm has a post with a head facing the traffic that comes in on it,
at the corner on that traffic's right, or on its left under drive-on-left.
Every corner is on the right of one edge and on the left of the other,
so the posts of a junction never meet.

The icon and the cursor stay on the legacy sheet.

    python3 -m infrastructure.road_signs.hex_trafficlights.scene
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.threed.bespoke import bake_atlas
from tools.threed.render import HexCamera, Model, face_shade, render
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.way import HEX_CORNERS, HEX_EDGES, RIBI_BIT_NAMES, \
    edge_midpoint, ribi_label
from tools.threed.way_bake import replace_dat_images

SIGNS_DIR = Path(__file__).resolve().parent.parent
NAME = "p128_sign_road_trafficlights"

LOWER_HALF = ("SE", "S", "SW")
UPPER_HALF = ("NW", "N", "NE")
# The axis of each edge, numbered as the states are.
AXIS = {"N": 0, "S": 0, "NW": 1, "SE": 1, "NE": 2, "SW": 2}
STATES = 6

# From the tile centre to the corner a post stands by.
CORNER_PULL = 0.8

POST_RGB = (104, 104, 110)
HOUSING_RGB = (38, 38, 40)
# Lit and dark, top to bottom.
LAMPS = (((255, 44, 32), (72, 22, 18)),
         ((255, 196, 20), (74, 60, 14)),
         ((48, 232, 72), (16, 62, 24)))
RED, YELLOW, GREEN = range(3)

POST_HALF_W = 0.012
POST_TOP = 0.2
HEAD_HALF_W = 0.04
HEAD_DEPTH = 0.045
HEAD_TOP = 0.37
LAMP_HALF = 0.021
LAMP_PITCH = 0.052


def lamp(edge: str, state: int) -> int:
    """The lamp lit on the head of `edge`'s arm in `state`."""
    if AXIS[edge] != state % 3:
        return RED
    return GREEN if state < 3 else YELLOW


def post_frame(edge: str, left: bool) -> Frame:
    """Frame at the post of `edge`'s arm, `+s` facing the traffic that
    comes in on it."""
    mx, my = edge_midpoint(edge)
    a, b = HEX_EDGES[edge]
    # HEX_EDGES runs each edge anticlockwise, so its second corner is on
    # the right of the traffic coming in over it.
    cx, cy = HEX_CORNERS[a if left else b]
    return Frame((mx, my), origin=(CORNER_PULL * cx, CORNER_PULL * cy))


def glowing(rgb, fr: Frame):
    """Shader that draws a face looking along `+s` in `rgb` whatever
    the sun: a lamp that is lit."""
    paint = np.array(rgb, float) / face_shade((*fr.u, 0.0))

    def shader(wx, wy, sx, sy):
        return np.tile(paint, (len(wx), 1)), np.ones(len(wx), bool)
    return shader


def light(model: Model, fr: Frame, lit: int) -> None:
    """Post at the frame's origin and a head of three lamps facing `+s`."""
    add_block(model, fr, -POST_HALF_W, POST_HALF_W, -POST_HALF_W, POST_HALF_W,
              0.0, POST_TOP, POST_RGB)
    head_bottom = HEAD_TOP - 3 * LAMP_PITCH - 0.01
    add_block(model, fr, -HEAD_DEPTH / 2, HEAD_DEPTH / 2,
              -HEAD_HALF_W, HEAD_HALF_W, head_bottom, HEAD_TOP, HOUSING_RGB)
    face = HEAD_DEPTH / 2 + 0.002
    for i, (on, off) in enumerate(LAMPS):
        z = HEAD_TOP - 0.005 - LAMP_PITCH * (i + 0.5)
        pts = [fr.world(face, p, z + dz) for p, dz in
               ((-LAMP_HALF, -LAMP_HALF), (LAMP_HALF, -LAMP_HALF),
                (LAMP_HALF, LAMP_HALF), (-LAMP_HALF, LAMP_HALF))]
        add_face(model, pts, off, outward=fr.world(0, 0, z),
                 shader=glowing(on, fr) if i == lit else None)


def half_mask(half: tuple[str, ...]) -> int:
    return sum(1 << RIBI_BIT_NAMES.index(e) for e in half)


# Every set of arms within one half, the sets the engine keys the list by.
ARM_SETS = [r for r in range(1, 64)
            if not r & half_mask(LOWER_HALF) or not r & half_mask(UPPER_HALF)]


def cell(arms: int, state: int, left: bool) -> np.ndarray:
    m = Model()
    for b, edge in enumerate(RIBI_BIT_NAMES):
        if arms >> b & 1:
            light(m, post_frame(edge, left), lamp(edge, state))
    return render(m, HexCamera())


def bake_pakset() -> None:
    """Atlas of the distinct cells, and the light lists keyed on it."""
    cols = len(ARM_SETS)
    index: dict[bytes, int] = {}
    cells, lines = [], []
    for name in ("lightimage", "lightimage_left"):
        for state in range(STATES):
            for arms in ARM_SETS:
                key = f"{name}[{ribi_label(arms)}][{state}]"
                img = cell(arms, state, name.endswith("_left"))
                i = index.setdefault(img.tobytes(), len(index))
                if i == len(cells):
                    cells.append((key, img))
                lines.append(f"{key}={NAME}_hex.{i // cols}.{i % cols}")
    bake_atlas(out_png=SIGNS_DIR / f"{NAME}_hex.png",
               entries=[(key, lambda img=img: img) for key, img in cells],
               cols_per_row=cols, verbose=False)
    replace_dat_images(SIGNS_DIR / f"{NAME}.dat", {"traffic_light": lines})


if __name__ == "__main__":
    bake_pakset()
