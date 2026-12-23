"""Rail signals for the hex grid, an image for each of the six edges.

The engine shows a signal for the trains that leave its tile over an
edge by the image of that edge in the signal's state,
`image[<edge>][<state>]` (engine `signal_t::calc_image`, which shows
the edges of the way the signal does not block).
As in pak128, the signal stands on the right of those trains,
by the corner they pass on the way out, and faces them;
the board of a one-way track stands where they come in.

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
from functools import partial
from itertools import product
from pathlib import Path
from typing import Callable

from infrastructure.rail_signals.hex_early_signals import scene as early
from tools.threed.building_kit import add_beam, bake_keyed
from tools.threed.render import Model
from tools.threed.signs import (
    BARS, END, FACE, FORK, GREEN, RED, YELLOW, board, lamp, plate, sign_cells,
    stand)
from tools.threed.solids import Frame, add_block, add_solid, ngon
from tools.threed.square_diff import View
from tools.threed.way import HEX_OPPOSITE_EDGE

SIGNALS_DIR = Path(__file__).resolve().parent.parent
NAME = "p128_sign_rail_signals_classic_modern"

HOME, DISTANT = "home", "distant"

# The painted plates keep pak128's colours on whichever side the light
# falls (`signs.FACE`); the mast takes the light.
ARM_RGB = {HOME: (244, 76, 10), DISTANT: (250, 242, 20)}
ARM_BAND_RGB = {HOME: (255, 255, 250), DISTANT: (16, 16, 18)}
ARM_BACK_RGB = (255, 255, 250)
IRON_RGB = (22, 22, 24)
HOOD_RGB = (74, 78, 80)
TIMBER_RGB = (236, 214, 198)
FOOT_RGB = (118, 92, 72)
PLATFORM_RGB = (128, 102, 82)
LADDER_RGB = (58, 44, 35)

# The mast: a tarred foot, a stout post to the platform with a ladder
# up its back, and above it a slim one, PITCH more for each arm or light
# over another.
FOOT_TOP = 0.08
PLATFORM_Z = 0.265
PITCH = 0.1
MAST_HALF_W = 0.019
TOP_HALF_W = 0.011
RUNG_STEP = 0.058

ARM_LEN = 0.17
ARM_HALF_H = 0.021
ARM_HALF_T = 0.004
# A clear arm drops, in the lower quadrant.
ARM_DROPPED = math.radians(50.0)
# The band across the arm, as shares of its length, and the notch in the
# end of a distant one.
ARM_BAND = (0.62, 0.76)
NOTCH = 0.16

HEAD_R = 0.05
HEAD_DEPTH = 0.03
LAMP_R = 0.02
# From the post to the heads, towards the track.
BRACKET = 0.07

BOARD_Z = 0.2

# Where pak128 stands a signal, towards the edge its image is keyed by
# and to the right of it: at the edge its trains leave over, or, an
# inward one, at that they come in over and farther off the track.
SQUARE_AT = {False: (0.47, 0.3), True: (-0.45, 0.44)}


def colour(role: str, clear: bool) -> int:
    """The lamp a unit shows: green at clear, else red, or yellow for
    caution on a distant unit."""
    if clear:
        return GREEN
    return YELLOW if role == DISTANT else RED


def mast(m: Model, fr: Frame, top: float) -> None:
    w, t = MAST_HALF_W, TOP_HALF_W
    add_block(m, fr, -w, w, -w, w, 0.0, FOOT_TOP, FOOT_RGB)
    add_block(m, fr, -w, w, -w, w, FOOT_TOP, PLATFORM_Z, TIMBER_RGB)
    add_block(m, fr, -t, t, -t, t, PLATFORM_Z, top, TIMBER_RGB)
    add_block(m, fr, -w - 0.03, w + 0.012, -w - 0.014, w + 0.014,
              PLATFORM_Z - 0.01, PLATFORM_Z + 0.008, PLATFORM_RGB)
    back = -w - 0.026
    for p in (-0.028, 0.028):
        add_block(m, fr, back - 0.004, back + 0.004, p - 0.004, p + 0.004,
                  0.0, PLATFORM_Z, LADDER_RGB)
    for k in range(int(PLATFORM_Z / RUNG_STEP)):
        z = (k + 0.5) * RUNG_STEP
        add_block(m, fr, back - 0.004, back + 0.004, -0.028, 0.028, z - 0.006,
                  z + 0.006, LADDER_RGB)


def arm(m: Model, fr: Frame, z: float, role: str, clear: bool) -> None:
    """Semaphore arm pivoting on the post at height `z`, level at stop
    and dropped at clear, with the spectacle at the pivot lit in the
    colour it shows."""
    a = ARM_DROPPED if clear else 0.0
    dp, dz = -math.cos(a), -math.sin(a)     # along it, towards the track

    def shape(*corners):
        return [(dp * t - dz * h, z + dz * t + dp * h) for t, h in corners]

    def quad(t0, t1):
        return shape((t0, -ARM_HALF_H), (t1, -ARM_HALF_H),
                     (t1, ARM_HALF_H), (t0, ARM_HALF_H))
    s = TOP_HALF_W + 0.004
    if role == DISTANT:
        cut = (1 - NOTCH) * ARM_LEN
        blade = [quad(0.0, cut)] + [
            shape((cut, 0.0), (cut, h), (ARM_LEN, h)) for h in
            (-ARM_HALF_H, ARM_HALF_H)]
    else:
        blade = [quad(0.0, ARM_LEN)]
    band = quad(ARM_BAND[0] * ARM_LEN, ARM_BAND[1] * ARM_LEN)
    for corners in blade:
        plate(m, fr, s, corners, ARM_RGB[role], material=FACE)
        plate(m, fr, s - 0.002, corners, ARM_BACK_RGB, facing=-1,
              material=FACE)
    plate(m, fr, s + 0.001, band, ARM_BAND_RGB[role], material=FACE)
    plate(m, fr, s - 0.003, band, IRON_RGB, facing=-1)
    add_block(m, fr, -TOP_HALF_W, s + 0.002, -0.018, 0.016, z - 0.03,
              z + 0.024, IRON_RGB)
    lamp(m, fr, s + 0.003, -0.002, z - 0.002, 0.009, colour(role, clear))


def light(m: Model, fr: Frame, z: float, role: str, clear: bool,
          p: float = -TOP_HALF_W - BRACKET) -> None:
    """Colour light at height `z`: a lamp in a round black disc under a
    hood, on a strut from the post."""
    if p:
        add_beam(m, fr.world(0.0, 0.0, z - 0.075), fr.world(0.0, p, z - 0.02),
                 0.016, TIMBER_RGB)
    front = HEAD_DEPTH + TOP_HALF_W
    disc = ngon(p, z, HEAD_R, n=12)

    def ring(s):
        return [fr.world(s, q, at) for q, at in disc]
    add_solid(m, ring(TOP_HALF_W), ring(front), IRON_RGB)
    add_block(m, fr, front - 0.004, front + 0.022, p - 0.036, p + 0.036,
              z + 0.034, z + 0.044, HOOD_RGB)
    lamp(m, fr, front + 0.001, p, z - 0.002, LAMP_R, colour(role, clear))


def arms(m: Model, fr: Frame, units, beside: bool) -> None:
    n = len(units)
    mast(m, fr, PLATFORM_Z + n * PITCH + 0.02)
    for i, unit in enumerate(units):
        arm(m, fr, PLATFORM_Z + (n - i) * PITCH, *unit)


def lights(m: Model, fr: Frame, units, beside: bool) -> None:
    """The lights over each other or, `beside`, the lower on the
    bracket and the upper on the post next to it."""
    if beside:
        mast(m, fr, PLATFORM_Z + PITCH)
        (role, clear), home = units
        light(m, fr, PLATFORM_Z + PITCH, role, clear, 0.02)
        light(m, fr, PLATFORM_Z + PITCH, *home, -2 * HEAD_R + 0.01)
        return
    n = len(units)
    mast(m, fr, PLATFORM_Z + n * PITCH)
    for i, unit in enumerate(units):
        light(m, fr, PLATFORM_Z + (n - i) * PITCH, *unit)


def by_hand(m: Model, fr: Frame, clear: bool) -> None:
    """The signalman's lever beside the track, his hut on the far side."""
    early.lever(m, fr, clear)
    early.hut(m, Frame(fr.u, origin=fr.world(0.05, 0.1, 0.0)[:2]))


def by_relay(m: Model, fr: Frame, clear: bool) -> None:
    """The point motor beside the track, a lamp on it."""
    early.plinth(m, fr)
    s, p = early.STOP
    add_block(m, fr, s - 0.018, s + 0.018, p - 0.03, p + 0.03, 0.035, 0.05,
              IRON_RGB)
    lamp(m, fr, s + 0.02, p, 0.045, 0.009, colour(HOME, clear))


@dataclass(frozen=True)
class Style:
    # Draws the post and what it carries.
    units: Callable[[Model, Frame, tuple, bool], None]
    # What works a choose signal's points: by hand or by relay.
    box: Callable[[Model, Frame, bool], None]


CLASSIC = Style(arms, by_hand)
MODERN = Style(lights, by_relay)


@dataclass(frozen=True)
class Kind:
    # The units of each state, top first, as `(role, clear)`.
    aspects: tuple
    board: list | None = None
    box: bool = False
    # Whether two lights stand side by side.
    beside: bool = False
    # Whether it stands where its trains come in, not where they leave.
    inward: bool = False


STOP, GO = (HOME, False), (HOME, True)
CAUTION, AHEAD = (DISTANT, False), (DISTANT, True)

SIGNAL = Kind(((STOP,), (GO,)))
PRE = Kind(((CAUTION,), (AHEAD,), (CAUTION,)))
PRIORITY = Kind(((CAUTION, STOP), (AHEAD, GO), (CAUTION, GO)),
                beside=True)
LONG = Kind(((STOP, STOP), (GO, GO)))
CHOOSE = Kind(SIGNAL.aspects, FORK, box=True)
END_OF_CHOOSE = Kind(((),), END)
ONE_WAY = Kind(((),), BARS, inward=True)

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


def build(kind: Kind, style: Style, state: int, fr: Frame) -> Model:
    m = Model()
    style.units(m, fr, kind.aspects[state], kind.beside)
    if kind.board:
        # On the post's track side.
        board(m, fr, MAST_HALF_W, -MAST_HALF_W - 0.012, BOARD_Z, kind.board)
    if kind.box:
        style.box(m, fr, kind.aspects[state][0][1])
    return m


def place(kind: Kind, edge: str) -> Frame:
    return stand(HEX_OPPOSITE_EDGE[edge] if kind.inward else edge,
                 inward=kind.inward)


def cells():
    for name, (kind, styles) in SIGNALS.items():
        rows = list(product(styles, range(len(kind.aspects))))
        yield from sign_cells(name, len(rows), lambda row, edge: build(
            kind, *rows[row], place(kind, edge)))


def square_views():
    """Each signal in its first state and style on pak128's grid."""
    out = []
    for name, (kind, styles) in SIGNALS.items():
        for key, u in (("n", (0, 1)), ("e", (1, 0)), ("s", (0, -1)),
                       ("w", (-1, 0))):
            along, right = SQUARE_AT[kind.inward]
            fr = Frame((-u[0], -u[1]), origin=(
                along * u[0] + right * u[1], along * u[1] - right * u[0]))
            out.append(View(
                f"infrastructure/rail_signals/{NAME}.dat/{name}",
                partial(build, kind, styles[0], 0, fr), 0, 1,
                key=f"image[{key}]"))
    return out


def bake_pakset() -> None:
    bake_keyed(SIGNALS_DIR / f"{NAME}.dat", cells())


if __name__ == "__main__":
    bake_pakset()
