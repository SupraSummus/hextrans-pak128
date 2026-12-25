"""Signals of the suspended monorail for the hex grid.

pak128 hangs them in the air, for the feet of the track stand anywhere.
Here a leg of the track stands on each edge it crosses
(`hex_schwebebahn`), and the signal is on an arm from the leg on the
right of the trains that leave over that edge, at the height of the
cars.
The lenses stand out of the head under thin hoods, so that a lit one
shows from the side and past the edge too, as pak128 draws them.
A head has a green lamp over a red one, or over a yellow one where it
tells of the next signal; the long block signal has two green ones, and
the priority signal a red one to the side of a distant head.

    python3 -m infrastructure.schwebebahn_all.hex_schwebebahn_signals.scene
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

from tools.threed.building_kit import bake_keyed
from tools.threed.render import LIT, Model
from tools.threed.signs import (
    BARS, BOARD_HALF_W, END, FORK, GREEN, LAMPS, RED, YELLOW, board,
    sign_cells)
from tools.threed.solids import Frame, add_block

DAT = Path(__file__).resolve().parents[1] / "p128_sign_schwebebahn_signals.dat"

HOUSING_RGB = (74, 72, 80)
HOOD_RGB = (16, 16, 18)
ARM_RGB = (72, 104, 140)

HEAD_S = -0.14               # just inside the leg on the tile's edge
HEAD_P = 0.0
LEG_P = -0.16
TOP = 0.42
PITCH = 0.066
LAMP_R = 0.02
HALF_W = 0.032
HALF_T = 0.016
LENS = 0.034                 # how far a lens stands out


@dataclass(frozen=True)
class Kind:
    """The lamps of the head, top first, those of the head beside it,
    and which are lit in each state, counted through both."""
    head: tuple = ()
    side: tuple = ()
    lit: tuple = ((),)
    marks: list | None = None


SIGNALS = {
    "Signal_Monorail": Kind((GREEN, RED), lit=((1,), (0,))),
    "preSignal_Monorail": Kind((GREEN, YELLOW), lit=((1,), (0,), (1,))),
    "choose_signal_monorail": Kind((GREEN, RED), lit=((1,), (0,)),
                                   marks=FORK),
    "long_signal_monorail": Kind((GREEN, GREEN, RED), lit=((2,), (0, 1))),
    "end_of_choose_monorail": Kind(marks=END),
    "one_way_signal_monorail": Kind(marks=BARS),
    "prioritySignal_Monorail": Kind((GREEN, YELLOW), (RED,),
                                    lit=((2,), (0,), (1,))),
}


def head(m: Model, fr: Frame, p: float, lamps, lit) -> None:
    """Lamps one under the other from `TOP` down, `lit` a flag to each."""
    add_block(m, fr, HEAD_S - HALF_T, HEAD_S + HALF_T, p - HALF_W, p + HALF_W,
              TOP - PITCH * len(lamps), TOP, HOUSING_RGB)
    for i, (colour, on) in enumerate(zip(lamps, lit)):
        z = TOP - PITCH * (i + 0.5)
        add_block(m, fr, HEAD_S + HALF_T, HEAD_S + HALF_T + LENS, p - HALF_W,
                  p + HALF_W, z + LAMP_R, z + LAMP_R + 0.008, HOOD_RGB)
        add_block(m, fr, HEAD_S + HALF_T, HEAD_S + HALF_T + LENS, p - LAMP_R,
                  p + LAMP_R, z - LAMP_R, z + LAMP_R,
                  LAMPS[colour][0 if on else 1],
                  material=LIT if on else None)


def build(kind: Kind, state: int, fr: Frame) -> Model:
    m = Model()
    add_block(m, fr, HEAD_S - 0.008, HEAD_S + 0.008, LEG_P, HEAD_P,
              TOP - 0.03, TOP - 0.014, ARM_RGB)
    lit = [i in kind.lit[state] for i in range(len(kind.head + kind.side))]
    n = len(kind.head)
    if kind.head:
        head(m, fr, HEAD_P, kind.head, lit[:n])
    if kind.side:
        head(m, fr, HEAD_P + 2 * HALF_W, kind.side, lit[n:])
    if kind.marks:
        beside = HALF_W + BOARD_HALF_W if kind.head else 0.0
        board(m, fr, HEAD_S + HALF_T, HEAD_P + beside, TOP - 0.05,
              kind.marks)
    return m


def cells():
    for name, kind in SIGNALS.items():
        # the legs stand along the edge, however the track leads to it
        yield from sign_cells(name, len(kind.lit), partial(build, kind),
                              leans={"": 0})


def bake_pakset() -> None:
    bake_keyed(DAT, cells())


if __name__ == "__main__":
    bake_pakset()
