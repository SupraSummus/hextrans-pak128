"""The hand signals of the first railways and the rail gate, for the hex
grid.

A signalman's hut stands on the right of the trains that leave the tile,
as the posts of `hex_rail_signals` do, a board on it in the colour of
the signal.  He comes out to wave a flag, white for clear and yellow for
caution; what stops a train is a striped post, the barrier of the long
block signal, or on a choose signal the lever frame by the mast.

The gate closes one axis: two pillars across it and a pair of leaves,
swung open along the track.

    python3 -m infrastructure.rail_signals.hex_early_signals.scene
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from tools.threed.building_kit import bake_keyed
from tools.threed.props import along
from tools.threed.laid import fieldstone, shingles
from tools.threed.render import LIT, Model
from tools.threed.shaders import speckle_shader
from tools.threed.signs import (
    BOARD_RGB, FACE, FORK, axis_cells, axis_views, board, edge_views, leaving,
    plate, rect, sign_cells)
from tools.threed.solids import Frame, add_block, add_post, add_roof
from tools.threed.special_colours import LAMP_RED, LAMP_YELLOW, OWNER

SIGNALS_DIR = Path(__file__).resolve().parent.parent

# The boards and the window shine at night (`special_colours.LAMPS`).
RED, YELLOW = LAMP_RED, LAMP_YELLOW
WHITE = (255, 255, 255)
STRIPE_RGB = (222, 70, 20)
BARRIER_RGB = (212, 16, 16)
WALL_RGB = (214, 190, 166)
ROOF_RGB = (160, 76, 62)
WINDOW_RGB = (87, 101, 111)
DOOR_RGB = (74, 48, 38)
STONE_RGB = (214, 214, 214)
TIMBER_RGB = (194, 170, 154)
TIMBER_DARK_RGB = (92, 70, 55)
LADDER_RGB = (58, 44, 35)
IRON_RGB = (30, 28, 28)
COAT_RGB = (240, 140, 20)
TROUSERS_RGB = (72, 68, 66)
SKIN_RGB = (236, 160, 160)

# The owner's, of the planks in turn and of their upper edge.
GATE_RGB, GATE_DARK_RGB, GATE_EDGE_RGB = (OWNER[k] for k in (4, 2, 5))
PILLAR_RGB = (182, 173, 173)

# In the frame of `signs.stand`: the hut outside, then towards the track
# the signalman and what stops the train.
HUT = (-0.06, 0.065, -0.015, 0.095)      # s0, s1, p0, p1
HUT_EAVE, HUT_RIDGE = 0.135, 0.175
EAVES = 0.006                            # over the walls
# From the track to the frame: the hut ends with the tile on the inside of
# a bend, where the tile is narrowest.
BESIDE = math.sqrt(3) / 4 - HUT[3] - EAVES
# Where pak128 stands it: along the way out and to the right of it.
SQUARE_AT = (0.4, 0.4)
MAN = (0.12, -0.07)
STOP = (0.0, -0.14)
MAST = (-0.03, -0.055)

# Half as wide as the stout and as the slim part of a mast.
MAST_HALF_W, MAST_TOP_HALF_W = 0.013, 0.0095
PLATFORM_Z, BOARD_Z = 0.265, 0.205
LADDER_W, RUNG_STEP = 0.034, 0.052


def hut(m: Model, fr: Frame, colour=None) -> None:
    """The hut under a barrel roof, with a board of the signal's `colour` if
    it has one."""
    s0, s1, p0, p1 = HUT
    rubble = fieldstone(fr, WALL_RGB)
    add_block(m, fr, s0, s1, p0, p1, 0.0, HUT_EAVE, WALL_RGB,
              side_shader=rubble)
    pm = (p0 + p1) / 2
    for side in (-1, 1):
        # From an eave to the ridge, the gable under each stretch.
        reach = side * (p1 - pm + EAVES)
        arc = [(pm + reach * math.cos(a), HUT_EAVE + (
            HUT_RIDGE - HUT_EAVE) * math.sin(a))
            for a in (0.0, math.pi / 6, math.pi / 3, math.pi / 2)]
        for (p, z), (q, top) in zip(arc, arc[1:]):
            add_roof(m, fr, s0 - EAVES, s1 + EAVES, p, q, z, top, 0.006,
                     ROOF_RGB, shader=shingles(along(fr, 0.0, p), ROOF_RGB))
            for s, facing in ((s0, -1), (s1, 1)):
                plate(m, fr, s, [(p, HUT_EAVE), (q, HUT_EAVE), (q, top),
                                 (p, z)], WALL_RGB, facing=facing,
                      shader=rubble)
    # The board faces the train, the windows the sides, the door the end.
    if colour:
        plate(m, fr, s1 + 0.002, rect(pm - 0.034, pm + 0.034, 0.065, 0.13),
              BOARD_RGB)
        plate(m, fr, s1 + 0.004, rect(pm - 0.018, pm + 0.018, 0.08, 0.115),
              colour, material=LIT)
    plate(m, fr, s0 - 0.002, rect(pm - 0.025, pm + 0.025, 0.0, 0.105),
          DOOR_RGB, facing=-1)
    for p in (p0 - 0.003, p1):
        add_block(m, fr, s0 + 0.03, s1 - 0.025, p, p + 0.003, 0.075,
                  0.115, WINDOW_RGB, material=LIT)


def man(m: Model, fr: Frame, s: float, p: float, z: float, flag=None):
    """A signalman on a floor at `z`, waving a `flag` over the track."""
    add_block(m, fr, s - 0.014, s + 0.014, p - 0.018, p + 0.018, z, z + 0.045,
              TROUSERS_RGB)
    add_block(m, fr, s - 0.016, s + 0.016, p - 0.024, p + 0.024, z + 0.045,
              z + 0.09, COAT_RGB, material=FACE)
    add_block(m, fr, s - 0.012, s + 0.012, p - 0.014, p + 0.014, z + 0.09,
              z + 0.115, SKIN_RGB)
    if flag:
        add_block(m, fr, s, s + 0.008, p - 0.075, p - 0.024, z + 0.085,
                  z + 0.093, TROUSERS_RGB)
        add_block(m, fr, s - 0.008, s + 0.016, p - 0.115, p - 0.06, z + 0.08,
                  z + 0.125, flag, material=FACE)


def stop_post(m: Model, fr: Frame, clear: bool) -> None:
    """Striped post beside the track."""
    s, p = STOP
    add_post(m, fr, s, p, 0.018, 0.0, 0.012, (120, 120, 120))
    for k in range(6):
        add_post(m, fr, s, p, 0.011, 0.012 + k * 0.022,
                 0.012 + (k + 1) * 0.022, STRIPE_RGB if k % 2 else WHITE,
                 material=FACE)


def plinth(m: Model, fr: Frame) -> None:
    s, p = STOP
    add_block(m, fr, s - 0.05, s + 0.05, p - 0.05, p + 0.05, 0.0, 0.05,
              STONE_RGB)


def barrier(m: Model, fr: Frame, clear: bool) -> None:
    """Barrier on a plinth, down over the track or raised."""
    plinth(m, fr)
    s, p = STOP
    for ds in (-0.018, 0.018):
        add_block(m, fr, s + ds - 0.006, s + ds + 0.006, p - 0.01, p + 0.01,
                  0.05, 0.09, TIMBER_DARK_RGB)
    for k in range(10):
        t0, t1 = 0.03 * k - 0.02, 0.03 * (k + 1) - 0.02
        rgb = WHITE if k % 2 else BARRIER_RGB
        if clear:
            add_post(m, fr, s, p, 0.006, 0.075 + t0, 0.075 + t1, rgb,
                     material=FACE)
        else:
            add_block(m, fr, s - 0.006, s + 0.006, p - t1, p - t0,
                      0.079, 0.091, rgb, material=FACE)


def lever(m: Model, fr: Frame, clear: bool) -> None:
    """The lever that sets the points, worked for a clear signal."""
    plinth(m, fr)
    s, p = STOP
    add_block(m, fr, s - 0.008, s + 0.008, p - 0.032, p - 0.016, 0.05, 0.09,
              IRON_RGB)
    if clear:
        man(m, fr, s, p + 0.015, 0.05)


def mast(m: Model, fr: Frame, top: float) -> None:
    """The mast of a signal: a tarred foot, a post to the platform, which
    juts out on both sides, and above it a slim one.  The ladder stands next
    to it, behind, or to the side where the eye looks along the track."""
    w, t = MAST_HALF_W, MAST_TOP_HALF_W
    add_post(m, fr, 0.0, 0.0, w, 0.0, 0.08, TIMBER_DARK_RGB)
    add_post(m, fr, 0.0, 0.0, w, 0.08, PLATFORM_Z, TIMBER_RGB)
    add_post(m, fr, 0.0, 0.0, t, PLATFORM_Z, top, TIMBER_RGB)
    add_block(m, fr, -w - 0.01, w + 0.01, -w - 0.028, w + 0.028,
              PLATFORM_Z - 0.01, PLATFORM_Z + 0.008, TIMBER_DARK_RGB)
    out = Frame(fr.u if fr.front_sign() else fr.v,
                origin=fr.world(0.0, 0.0, 0.0)[:2])
    near, far = -w - 0.008, -w - 0.008 - LADDER_W
    for s in (near, far):
        add_block(m, out, s - 0.007, s + 0.007, -0.006, 0.006, 0.0,
                  PLATFORM_Z, LADDER_RGB)
    for k in range(int(PLATFORM_Z / RUNG_STEP)):
        z = (k + 0.5) * RUNG_STEP
        add_block(m, out, far, near, -0.004, 0.004, z - 0.008, z + 0.008,
                  LADDER_RGB)


def mast_board(m: Model, fr: Frame, rows, **paints) -> None:
    """The board of a signal, held out before its mast."""
    board(m, fr, MAST_HALF_W + 0.028, 0.0, BOARD_Z, rows, **paints)


def lever_frame(m: Model, fr: Frame, clear: bool) -> None:
    """The lever and a bare mast with the board of a choose area."""
    lever(m, fr, clear)
    at = Frame(fr.u, origin=fr.world(*MAST, 0.0)[:2])
    mast(m, at, PLATFORM_Z + 0.12)
    mast_board(m, at, FORK)


@dataclass(frozen=True)
class Kind:
    """The colour of the hut's board, what stops the train, and the
    state and the flag of each of the signal's states."""
    board: tuple
    stop: object | None
    states: tuple


STAY, GO, SLOW = (False, None), (True, WHITE), (True, YELLOW)

SIGNALS = {
    "Early_Signals_right": Kind(RED, stop_post, (STAY, GO)),
    "Early_preSignals_right": Kind(YELLOW, None, (STAY, GO, STAY)),
    "Early_prioritySignals": Kind(YELLOW, stop_post, (STAY, GO, SLOW)),
    "Early_LongSignals_right": Kind(RED, barrier, (STAY, GO)),
    "Early_ChooseSignals_right": Kind(RED, lever_frame, (STAY, GO)),
}


def build(kind: Kind, state: int, fr: Frame) -> Model:
    clear, flag = kind.states[state]
    m = Model()
    hut(m, fr, kind.board)
    if kind.stop:
        kind.stop(m, fr, clear)
    if flag:
        man(m, fr, *MAN, 0.0, flag)
    return m


# --- The gate -----------------------------------------------------------------

GATE_TOP = 0.26
# From and to where a pillar stands across the track, half its size along
# it, and how high the leaves arch over the rails.
PILLAR, PILLAR_HALF, ARCH = (0.3, 0.5), 0.032, 0.075
LEAF_PLANKS = 8


def gate(open_: int, fr: Frame) -> Model:
    """The gate over the way along `fr`, open away from the camera."""
    m = Model()
    inner, outer = PILLAR
    away = 1 if fr.u[1] > 0 else -1
    for side in (-1, 1):
        add_block(m, fr, -PILLAR_HALF, PILLAR_HALF,
                  *sorted((side * inner, side * outer)), 0.0, GATE_TOP,
                  PILLAR_RGB, side_shader=speckle_shader(PILLAR_RGB))
        for k in range(LEAF_PLANKS):
            a, b = (inner * t / LEAF_PLANKS for t in (k, k + 1))
            foot = ARCH * max(0.0, 1 - ((inner - b) / 0.22) ** 2)
            for z0, z1, colour in (
                    (foot, GATE_TOP - 0.022,
                     GATE_DARK_RGB if k % 2 else GATE_RGB),
                    (GATE_TOP - 0.022, GATE_TOP - 0.01, GATE_EDGE_RGB)):
                if open_:
                    along = [away * (PILLAR_HALF + t) for t in (a, b)]
                    over = [side * inner, side * (inner - 0.02)]
                else:
                    along = [-0.01, 0.01]
                    over = [side * (inner - a), side * (inner - b)]
                add_block(m, fr, *sorted(along), *sorted(over), z0, z1,
                          colour)
    return m


def square_views():
    root = "infrastructure/rail_signals/p128_sign_rail"
    return [v for name, kind in SIGNALS.items() for v in edge_views(
        f"{root}_signals_early.dat/{name}", partial(build, kind, 0),
        *SQUARE_AT)] + axis_views(f"{root}gate.dat/Railgate", gate)


def cells():
    for name, kind in SIGNALS.items():
        yield from sign_cells(name, len(kind.states), partial(build, kind),
                              partial(leaving, beside=BESIDE))


def bake_pakset() -> None:
    bake_keyed(SIGNALS_DIR / "p128_sign_rail_signals_early.dat",
               cells())
    bake_keyed(SIGNALS_DIR / "p128_sign_railgate.dat",
               axis_cells("Railgate", gate), cols=3)


if __name__ == "__main__":
    bake_pakset()
