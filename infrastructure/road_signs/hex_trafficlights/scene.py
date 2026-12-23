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

from tools.threed.building_kit import bake_keyed
from tools.threed.render import HexCamera, Model, render
from tools.threed.signs import FACE, GREEN, RED, YELLOW, lamp, stand
from tools.threed.solids import Frame, add_block
from tools.threed.way import RIBI_BIT_NAMES, ribi_label

SIGNS_DIR = Path(__file__).resolve().parent.parent
NAME = "p128_sign_road_trafficlights"

LOWER_HALF = ("SE", "S", "SW")
UPPER_HALF = ("NW", "N", "NE")
# The axis of each edge, numbered as the states are.
AXIS = {"N": 0, "S": 0, "NW": 1, "SE": 1, "NE": 2, "SW": 2}
STATES = 6

POST_RGB = (186, 186, 192)
HOUSING_RGB = (38, 38, 40)

POST_HALF_W = 0.012
POST_TOP = 0.3
HEAD_HALF_W = 0.04
HEAD_DEPTH = 0.045
HEAD_TOP = 0.45
LAMP_R = 0.021
LAMP_PITCH = 0.052


def shown(edge: str, state: int) -> int:
    """The lamp lit on the head of `edge`'s arm in `state`."""
    if AXIS[edge] != state % 3:
        return RED
    return GREEN if state < 3 else YELLOW


def light(model: Model, fr: Frame, lit: int) -> None:
    """Post at the frame's origin and a head of three lamps facing `+s`."""
    add_block(model, fr, -POST_HALF_W, POST_HALF_W, -POST_HALF_W, POST_HALF_W,
              0.0, POST_TOP, POST_RGB, material=FACE)
    head_bottom = HEAD_TOP - 3 * LAMP_PITCH - 0.01
    add_block(model, fr, -HEAD_DEPTH / 2, HEAD_DEPTH / 2,
              -HEAD_HALF_W, HEAD_HALF_W, head_bottom, HEAD_TOP, HOUSING_RGB)
    face = HEAD_DEPTH / 2 + 0.002
    for i, colour in enumerate((RED, YELLOW, GREEN)):
        lamp(model, fr, face, 0.0, HEAD_TOP - 0.005 - LAMP_PITCH * (i + 0.5),
             LAMP_R, colour, colour == lit)


def half_mask(half: tuple[str, ...]) -> int:
    return sum(1 << RIBI_BIT_NAMES.index(e) for e in half)


# Every set of arms within one half, the sets the engine keys the list by.
ARM_SETS = [r for r in range(1, 64)
            if not r & half_mask(LOWER_HALF) or not r & half_mask(UPPER_HALF)]


def cells():
    for name in ("lightimage", "lightimage_left"):
        for state in range(STATES):
            for arms in ARM_SETS:
                m = Model()
                for b, edge in enumerate(RIBI_BIT_NAMES):
                    if arms >> b & 1:
                        light(m, stand(edge, inward=True,
                                       left=name.endswith("_left")),
                              shown(edge, state))
                yield ("traffic_light", f"{name}[{ribi_label(arms)}][{state}]",
                       render(m, HexCamera()))


def bake_pakset() -> None:
    bake_keyed(SIGNS_DIR / f"{NAME}.dat", cells(), cols=len(ARM_SETS))


if __name__ == "__main__":
    bake_pakset()
