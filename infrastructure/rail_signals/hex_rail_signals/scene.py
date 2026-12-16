"""Rail signals for the hex grid, an image for each of the six edges.

The engine shows a signal for the trains that leave its tile over an
edge by the image of that edge in the signal's state,
`image[<edge>][<state>]` (engine `signal_t::calc_image`, which shows
the edges of the way the signal does not block).
As in pak128, the signal stands on the right of those trains,
by the corner they pass on the way out, and faces them.

A kind of signal shows a column of units in each state,
a home unit at stop or clear and a distant one at caution or clear;
a style draws a unit as a semaphore arm (classic) or a colour light
(modern).
The standard signals of 1920 to 1970 have the classic states
followed by the modern ones, which the engine shows on electrified
track (`signal_t::calc_image`).
The states are red, green and, for the pre- and priority signals,
yellow (engine `roadsign_t::STATE_RED` and on).

The icon and the cursor stay on the legacy sheet.

    python3 -m infrastructure.rail_signals.hex_rail_signals.scene
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Callable

from tools.threed.bespoke import bake_distinct
from tools.threed.render import HexCamera, Model, glowing, render
from tools.threed.solids import Frame, add_block, add_face, add_roof
from tools.threed.way import HEX_CORNERS, RIBI_BIT_NAMES, edge_midpoint, \
    ribi_label, right_corner
from tools.threed.way_bake import replace_dat_images

SIGNALS_DIR = Path(__file__).resolve().parent.parent
NAME = "p128_sign_rail_signals_classic_modern"

HOME, DISTANT = "home", "distant"
RED, GREEN, YELLOW = range(3)

# From the tile centre to the corner the post stands by.
CORNER_PULL = 0.8

POST_RGB = (214, 196, 176)
FOOT_RGB = (120, 104, 92)
ARM_RGB = {HOME: (255, 84, 40), DISTANT: (255, 228, 40)}
ARM_BAND_RGB = {HOME: (255, 255, 250), DISTANT: (26, 26, 28)}
ARM_BACK_RGB = (255, 255, 250)
HOUSING_RGB = (30, 30, 32)
HOOD_RGB = (140, 140, 146)
BOARD_RGB = (22, 22, 24)
GLYPH_RGB = (255, 255, 255)
SLASH_RGB = (255, 60, 40)
CABINET_RGB = (220, 220, 222)
HUT_WALL_RGB = (230, 200, 160)
HUT_ROOF_RGB = (152, 72, 56)
# Lit and dark.
LAMPS = {RED: ((255, 44, 32), (70, 22, 18)),
         GREEN: ((60, 236, 110), (16, 60, 30)),
         YELLOW: ((255, 200, 24), (72, 58, 14))}

POST_HALF_W = 0.016
FOOT_HALF_W = 0.022
FOOT_TOP = 0.04
# A post is UNITS_BOTTOM high, and PITCH more for each arm or light.
UNITS_BOTTOM = 0.3
PITCH = 0.08

ARM_LEN = 0.14
ARM_HALF_H = 0.016
ARM_HALF_T = 0.005
ARM_RAISED = math.radians(45.0)
# The white or black band across the arm, as shares of its length.
ARM_BAND = (0.68, 0.8)

LAMP_R = 0.032
HOUSING_RIM = 0.008
HOUSING_DEPTH = 0.03
# From the post to the lamps, towards the track.
BRACKET = 0.05

BOARD_HALF_W = 0.03
BOARD_HALF_H = 0.042
BOARD_Z = 0.2


def colour(role: str, clear: bool) -> int:
    """The lamp a unit shows: green at clear, else red, or yellow for
    caution on a distant unit."""
    if clear:
        return GREEN
    return YELLOW if role == DISTANT else RED


def plate(m: Model, fr: Frame, s: float, corners, rgb, *, facing=1,
          shader=None) -> None:
    """Face at `s` looking along `facing` times `+s`, over `(p, z)`
    corners."""
    add_face(m, [fr.world(s, p, z) for p, z in corners], rgb,
             outward=fr.world(s - facing, 0.0, 0.0), shader=shader)


def rect(p0, p1, z0, z1):
    return [(p0, z0), (p1, z0), (p1, z1), (p0, z1)]


def lamp(m: Model, fr: Frame, s: float, p: float, z: float, r: float,
         shown: int) -> None:
    """Lamp of radius `r`, lit in the colour `shown`."""
    lit, dark = LAMPS[shown]
    plate(m, fr, s, rect(p - r, p + r, z - r, z + r), dark,
          shader=glowing(lit, (*fr.u, 0.0)))


def post(m: Model, fr: Frame, top: float) -> None:
    add_block(m, fr, -FOOT_HALF_W, FOOT_HALF_W, -FOOT_HALF_W, FOOT_HALF_W,
              0.0, FOOT_TOP, FOOT_RGB)
    add_block(m, fr, -POST_HALF_W, POST_HALF_W, -POST_HALF_W, POST_HALF_W,
              FOOT_TOP, top, POST_RGB)


def arm(m: Model, fr: Frame, z: float, role: str, clear: bool) -> None:
    """Semaphore arm pivoting on the post's track side at height `z`,
    level at stop and raised at clear, with the spectacle at the pivot
    lit in the colour it shows."""
    a = ARM_RAISED if clear else 0.0
    dp, dz = -math.cos(a), math.sin(a)  # along the arm, towards the track
    root = -POST_HALF_W

    def quad(t0, t1):
        return [(root + dp * t - dz * h, z + dz * t + dp * h)
                for t, h in ((t0, -ARM_HALF_H), (t1, -ARM_HALF_H),
                             (t1, ARM_HALF_H), (t0, ARM_HALF_H))]
    blade = quad(0.0, ARM_LEN)
    plate(m, fr, ARM_HALF_T, blade, ARM_RGB[role])
    plate(m, fr, -ARM_HALF_T, blade, ARM_BACK_RGB, facing=-1)
    plate(m, fr, ARM_HALF_T + 0.001,
          quad(ARM_BAND[0] * ARM_LEN, ARM_BAND[1] * ARM_LEN),
          ARM_BAND_RGB[role])
    plate(m, fr, ARM_HALF_T + 0.002, rect(root - 0.016, root, z - 0.02, z),
          HOUSING_RGB)
    lamp(m, fr, ARM_HALF_T + 0.003, root - 0.008, z - 0.01, 0.006,
         colour(role, clear))


def light(m: Model, fr: Frame, z: float, role: str, clear: bool) -> None:
    """Colour-light head of one lamp at height `z`, on a bracket from
    the post's track side, with a hood over it."""
    p = -POST_HALF_W - BRACKET
    add_block(m, fr, -0.006, 0.006, p, -POST_HALF_W, z - 0.006, z + 0.006,
              POST_RGB)
    h = LAMP_R + HOUSING_RIM
    add_block(m, fr, -HOUSING_DEPTH / 2, HOUSING_DEPTH / 2,
              p - h, p + h, z - h, z + h, HOUSING_RGB)
    add_block(m, fr, HOUSING_DEPTH / 2, HOUSING_DEPTH / 2 + 0.016,
              p - h, p + h, z + LAMP_R, z + h, HOOD_RGB)
    lamp(m, fr, HOUSING_DEPTH / 2 + 0.001, p, z, LAMP_R,
         colour(role, clear))


def hut(m: Model, fr: Frame) -> None:
    """Signal box, behind the post."""
    s0, s1, p0, p1 = 0.03, 0.12, 0.02, 0.1
    add_block(m, fr, s0, s1, p0, p1, 0.0, 0.11, HUT_WALL_RGB)
    pm = (p0 + p1) / 2
    for eave in (p0 - 0.01, p1 + 0.01):
        add_roof(m, fr, s0 - 0.01, s1 + 0.01, eave, pm, 0.1, 0.15, 0.01,
                 HUT_ROOF_RGB)


def cabinet(m: Model, fr: Frame) -> None:
    """Relay cabinet, behind the post."""
    add_block(m, fr, 0.03, 0.08, 0.02, 0.09, 0.0, 0.07, CABINET_RGB)


@dataclass(frozen=True)
class Style:
    unit: Callable[[Model, Frame, float, str, bool], None]
    # What works a choose signal's points: by hand or by relay.
    box: Callable[[Model, Frame], None]


CLASSIC = Style(arm, hut)
MODERN = Style(light, cabinet)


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


def board(m: Model, fr: Frame, marks) -> None:
    """Black board on the post's track side, with `marks` on it."""
    c = -POST_HALF_W - BOARD_HALF_W
    plate(m, fr, POST_HALF_W,
          rect(c - BOARD_HALF_W, c + BOARD_HALF_W,
               BOARD_Z - BOARD_HALF_H, BOARD_Z + BOARD_HALF_H), BOARD_RGB)
    for i, (rgb, corners) in enumerate(marks, 1):
        plate(m, fr, POST_HALF_W + 0.001 * i,
              [(c + p, BOARD_Z + z) for p, z in corners], rgb)


@dataclass(frozen=True)
class Kind:
    # The units of each state, top first, as `(role, clear)`.
    aspects: tuple
    board: list | None = None
    box: bool = False


STOP, GO = (HOME, False), (HOME, True)
CAUTION, AHEAD = (DISTANT, False), (DISTANT, True)

SIGNAL = Kind(((STOP,), (GO,)))
PRE = Kind(((CAUTION,), (AHEAD,), (CAUTION,)))
PRIORITY = Kind(((CAUTION, STOP), (AHEAD, GO), (CAUTION, GO)))
LONG = Kind(((STOP, STOP), (GO, GO)))
CHOOSE = Kind(SIGNAL.aspects, FORK, box=True)
END_OF_CHOOSE = Kind(((),), END)
ONE_WAY = Kind(((),), BARS)

# Each signal of the .dat by name: its kind, and its styles in the
# order of its states.
SIGNALS = {
    "Classic_Signals_right": (SIGNAL, (CLASSIC,)),
    "Classic_preSignals_right": (PRE, (CLASSIC,)),
    "Classic_prioritySignals_right": (PRIORITY, (CLASSIC,)),
    "Classic_LongSignals_right": (LONG, (CLASSIC,)),
    "Classic_ChooseSignals_right": (CHOOSE, (CLASSIC,)),
    "Signals": (SIGNAL, (CLASSIC, MODERN)),
    "preSignals": (PRE, (CLASSIC, MODERN)),
    "prioritySignals": (PRIORITY, (CLASSIC, MODERN)),
    "LongSignals": (LONG, (CLASSIC, MODERN)),
    "ChooseSignals": (CHOOSE, (CLASSIC, MODERN)),
    "EndOfChooseSignals": (END_OF_CHOOSE, (CLASSIC,)),
    "OneWaySignals": (ONE_WAY, (CLASSIC,)),
    "Modern_Signals_right": (SIGNAL, (MODERN,)),
    "Modern_preSignals_right": (PRE, (MODERN,)),
    "Modern_prioritySignals_right": (PRIORITY, (MODERN,)),
    "Modern_LongSignals_right": (LONG, (MODERN,)),
    "Modern_ChooseSignals_right": (CHOOSE, (MODERN,)),
    "Modern_EndOfChooseSignals_right": (END_OF_CHOOSE, (MODERN,)),
    "Modern_OneWaySignals_right": (ONE_WAY, (MODERN,)),
}


def frame(edge: str) -> Frame:
    """Frame at the post for the trains leaving over `edge`, `+s`
    facing them and `+p` away from the track."""
    mx, my = edge_midpoint(edge)
    cx, cy = HEX_CORNERS[right_corner(edge, inward=False)]
    return Frame((-mx, -my), origin=(CORNER_PULL * cx, CORNER_PULL * cy))


def build(kind: Kind, style: Style, state: int, fr: Frame) -> Model:
    units = kind.aspects[state]
    top = UNITS_BOTTOM + len(units) * PITCH
    m = Model()
    post(m, fr, top)
    for i, (role, clear) in enumerate(units):
        style.unit(m, fr, top - (i + 0.5) * PITCH, role, clear)
    if kind.board:
        board(m, fr, kind.board)
    if kind.box:
        style.box(m, fr)
    return m


def bake_pakset() -> None:
    """Atlas of the distinct cells, and the image lines of each signal
    keyed on it."""
    keys, cells = [], []
    for name, (kind, styles) in SIGNALS.items():
        for row, (style, state) in enumerate(
                product(styles, range(len(kind.aspects)))):
            for b, edge in enumerate(RIBI_BIT_NAMES):
                keys.append((name, f"image[{ribi_label(1 << b)}][{row}]"))
                cells.append(render(build(kind, style, state, frame(edge)),
                                    HexCamera()))
    refs = bake_distinct(SIGNALS_DIR / f"{NAME}_hex.png", cells,
                         len(RIBI_BIT_NAMES))
    lines: dict[str, list[str]] = {name: [] for name in SIGNALS}
    for (name, key), ref in zip(keys, refs):
        lines[name].append(f"{key}={ref}")
    replace_dat_images(SIGNALS_DIR / f"{NAME}.dat", lines)


if __name__ == "__main__":
    bake_pakset()
