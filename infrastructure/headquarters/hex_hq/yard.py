"""The first three headquarters: a log cabin with its lorry in a fenced
meadow among trees, joined by a Nissen hut and a pick-up, and at last by
a longer hut, a red car, picnic tables and lamps along the drive."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.drawn import area, band, drawn
from tools.threed.plot import lathe, limb, on_wall, plate, wall_sign
from tools.threed.props import (
    along, flag, motorcar, pitched, rect, truck, turned_frame, vaulted)
from tools.threed.render import Model
from tools.threed.sights import picnic
from tools.threed.snow import SNOW, frosted
from tools.threed.solids import add_block
from tools.threed.special_colours import LAMP_YELLOW
from tools.threed.textures import cloud, masonry, yard
from tools.threed.trees import BROAD, SKIRTS, SPINDLE, tree

DIMS = (3, 3)
# The meadow is smaller than the original's tiles, and its middle lies
# `OFF` nearer than theirs, from which `FR` measures what stands on it.
E, OFF = 1.79, 0.07
PLOT = (turned_frame(DIMS, 120), E, E)
FR = along(PLOT[0], -OFF, -OFF)
EDGE = E + OFF

LAWN, EARTH, TARMAC = (124, 158, 60), (156, 108, 44), (124, 124, 130)
POST, WIRE = (150, 76, 6), (196, 196, 200)
TIMBER, RUST, SHINGLE = (126, 78, 26), (116, 36, 20), (132, 132, 126)
FLAGS = (192, 150, 146)
OLIVE, FIR, GREEN = (80, 96, 12), (38, 82, 40), (40, 124, 34)

# `(s, p, height, crown radius, colour, outline, options)`.
WOODS = (
    (1.57, -1.42, 0.58, 0.16, OLIVE, SKIRTS, {}),
    (1.39, -0.88, 1.33, 0.33, OLIVE, SKIRTS, {}),
    (0.44, -1.15, 0.58, 0.16, OLIVE, SKIRTS, {}),
    (1.6, 0.76, 1.02, 0.22, FIR, SKIRTS, {}),
    (-0.72, -1.09, 1.0, 0.24, GREEN, SPINDLE, {}),
    (-1.41, -1.27, 0.4, 0.1, GREEN, SPINDLE, {}),
    (-1.28, -0.61, 0.66, 0.14, (62, 112, 28), SPINDLE, {}),
    (1.16, 1.32, 0.66, 0.14, GREEN, SPINDLE, {}),
    (0.39, 1.46, 0.65, 0.14, GREEN, SPINDLE, {}),
)
BIRCHES = ((-0.92, 0.13, 0.88, 0.21), (-1.01, 1.2, 1.5, 0.37))
# What the hut and the cars took the place of.
FELLED = (
    (0.34, -0.45, 1.3, 0.31, (34, 108, 36), BROAD, {}),
    (-0.47, -0.24, 1.36, 0.18, FIR, SKIRTS, dict(foot=0.3)),
    (-0.72, 0.6, 0.35, 0.08, FIR, SKIRTS, {}),
    (0.36, 0.9, 0.35, 0.08, FIR, SKIRTS, {}),
    (0.99, -0.32, 0.4, 0.1, (36, 140, 54), SPINDLE, {}),
)
GATE = (-0.87, -0.25)      # from the middle of the meadow


@frosted
def birch(model, s, p, h, r):
    """A thin crown round a dense one, on thin white stems that spread
    into it."""
    leaf, bark = (44, 118, 40), (240, 234, 238)
    for k, airy in ((0.74, False), (1.0, True)):
        tree(model, FR, s, p, 0.76 * h, k * r, leaf, z=0.24 * h, foot=0,
             bark=bark, airy=airy)
    for a in (0.5, 2.2, 3.8, 5.4):
        d, e = r * math.cos(a), r * math.sin(a)
        limb(model, FR, [(s + 0.08 * d, p + 0.08 * e, 0.0),
                         (s + 0.3 * d, p + 0.3 * e, 0.5 * h)], 0.016 * h, bark)


def fence(model):
    """Two wires on posts that stand by turns before and behind them,
    open where the drive leaves."""
    out, n = E - 0.08, 21
    for turn in (0, 90, 180, 270):
        f = along(PLOT[0], 0.0, 0.0, turn)
        gate = (-GATE[1], -GATE[0]) if turn == 90 else (9, 9)
        ts = np.linspace(-out, out, n + 1)
        for k, t in enumerate(ts[:-1]):
            if gate[0] - 0.05 < t < gate[1]:
                continue
            s = out - 0.05 * (k % 2)
            limb(model, f, [(s, t, 0.0), (s, t, 0.135)], 0.034, POST)
        for a, b in ((-out, gate[0]), (gate[1], out)) if turn == 90 \
                else ((-out, out),):
            for d, z in ((0.0, 0.115), (0.05, 0.06)):
                limb(model, f, [(out - d, a, z), (out - d, b, z)], 0.012, WIRE)


def ground(model, huts, snow):
    lo, hi = 0.03 - E + OFF, EDGE - 0.03
    meadow = area(rect(lo, hi, lo, hi), ragged=0.03)
    mud = area([(0.28, 0.45), (0.72, 0.95), (0.2, 1.12), (-0.12, 1.36),
                (-0.32, 0.9)], ragged=0.05)
    if snow:
        # The lorry's tracks, and some mud where the pick-up turned.
        layers = [(meadow, yard(FR, SNOW, blotch=0.06, grain=0.08))]
        if huts:
            layers += [(lambda s, p: mud(s, p) & (cloud(s, p, 0.12) > 0.55),
                        yard(FR, EARTH))]
        layers += [(band([(s, 0.5), (s, EDGE)], 0.07), yard(FR, TARMAC))
                   for s in (-0.45, -0.28)]
        drawn(model, (FR, EDGE, EDGE), *layers, swept=True)
        return
    layers = [(meadow, yard(FR, LAWN, blotch=0.14, grain=0.4))]
    tarmac = yard(FR, TARMAC, blotch=0.2, grain=0.16)
    if huts:
        layers += [(mud, yard(FR, EARTH)),
                   (area(rect(0.3, 0.62, -0.1, 0.57)), tarmac)]
    layers += [(area(rect(-0.52, 0.36, 0.0, 0.6), ragged=0.015),
                yard(FR, (96, 90, 106), blotch=0.3)),
               (area(rect(0.05, 0.42, 0.0, 0.47)),
                yard(FR, FLAGS, setts=0.06, blotch=0.3, grain=0.3)),
               (area([(-0.52, 0.5), (-0.52, EDGE), (-0.21, EDGE), (-0.21, 0.5)]),
                tarmac)]
    drawn(model, (FR, EDGE, EDGE), *layers)


def cabin(model):
    """Dark logs under a hipped roof that also covers a porch in front."""
    logs = masonry(FR, TIMBER, h=0.03, w=9.0, vary=0.3, joint=0.6)
    add_block(model, FR, -0.22, 0.08, 0.06, 0.42, 0.0, 0.16, TIMBER,
              side_shader=logs)
    pitched(model, FR, -0.21, 0.32, 0.04, 0.44, 0.155, 0.28, None, SHINGLE,
            z0=0.15, hip=0.18)
    for (a, b), (c, d) in (((0.36, 0.0), (0.36, 0.48)),
                           ((0.36, 0.48), (-0.25, 0.48)),
                           ((-0.25, 0.48), (-0.25, 0.0)),
                           ((-0.25, 0.0), (0.36, 0.0))):
        limb(model, FR, [(a, b, 0.153), (c, d, 0.153)], 0.018, RUST)
    for q in (0.04, 0.44):
        limb(model, FR, [(0.33, q, 0.0), (0.33, q, 0.155)], 0.024,
             (150, 92, 24))
    limb(model, FR, [(0.13, 0.44, 0.0), (0.13, 0.44, 0.155)], 0.024,
         (150, 92, 24))
    on_wall(model, FR, "s", 0.08, (0.16,), 0.09, 0.0, 0.13, (52, 32, 12))
    on_wall(model, FR, "s", 0.08, (0.32,), 0.07, 0.07, 0.12, (226, 224, 216))
    for side, wall, at in (("back p", 0.42, (-0.13, 0.01)),
                           ("p", 0.06, (-0.13, 0.01)),
                           ("back s", -0.22, (0.14, 0.34))):
        on_wall(model, FR, side, wall, at, 0.055, 0.06, 0.125,
                (226, 224, 216))


def corrugated(rf, colour):
    """Sheets bent over the hut, their ribs running up it."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, _ = FR.local(wx, wy)
        k = 0.92 + 0.13 * np.sin(2 * math.pi * s / 0.05)
        return colour * k[:, None], np.ones(len(s), bool)
    return shader


def nissen_hut(model, s0, s1):
    """Corrugated iron to the ground, the name in blue letters on top."""
    p0, p1, rise = -0.54, -0.07, 0.31
    vaulted(model, FR, s0, s1, p0, p1, 0.02, rise - 0.02, None,
            (196, 164, 162), tiles=corrugated)
    mid = (p0 + p1) / 2
    planks = masonry(FR, (112, 86, 80), h=0.6, w=0.035, vary=0.3)
    for side, wall in (("s", s1), ("back s", s0)):
        arc = [(mid - 0.21 * math.cos(a), 0.265 * math.sin(a))
               for a in np.linspace(0, math.pi, 9)]
        plate(model, FR, side, wall, arc, (112, 86, 80), off=0.008,
              shader=planks)
        on_wall(model, FR, side, wall, (mid,), 0.012, 0.0, 0.22, (60, 40, 36),
                0.012)
        on_wall(model, FR, side, wall, (mid - 0.07, mid + 0.07), 0.08, 0.11,
                0.165, (120, 140, 132), 0.013)
    for a, b in ((s1, s1 + 0.1), (s0 - 0.1, s0)):
        add_block(model, FR, a, b, p0, p1, 0.0, 0.006, TARMAC)
    # A porch on the side of the cabin, a window next to it.
    add_block(model, FR, 0.2, 0.34, -0.16, 0.08, 0.0, 0.25, (196, 196, 192),
              side_color=(84, 56, 30))
    on_wall(model, FR, "s", 0.34, (-0.02,), 0.06, 0.03, 0.2, (56, 34, 16))
    on_wall(model, FR, "back p", 0.08, (0.27,), 0.05, 0.12, 0.19,
            (226, 224, 216))
    # The letters stand on the ridge; from behind they are bare metal.
    f, dot = along(FR, 0.0, mid, 90), 0.0185
    top = 0.02 + rise - 0.03
    blue, dark = (70, 210, 255), (26, 104, 170)
    for d, ink in ((0.0, dark), (0.012, dark), (0.024, blue)):
        wall_sign(model, f, "SIMUTRANS", "s", d - 0.03, 0.0, top,
                  dot=dot, ink=ink, board=None, off=0.0, bold=True)
    wall_sign(model, f, "SNARTUMIS", "back s", -0.031, 0.0, top, dot=dot,
              ink=dark, board=None, off=0.0, bold=True)


def lamp(model, s, p):
    limb(model, FR, [(s, p, 0.0), (s, p, 0.115)], 0.03, (142, 142, 142))
    add_block(model, FR, s - 0.022, s + 0.022, p - 0.022, p + 0.022, 0.1,
              0.13, LAMP_YELLOW)
    add_block(model, FR, s - 0.022, s + 0.022, p - 0.022, p + 0.022, 0.13,
              0.134, (120, 116, 30))


def round_sign(model, s, p):
    limb(model, FR, [(s, p, 0.0), (s, p, 0.13)], 0.022, (92, 92, 92))
    f = along(FR, s, p, 45)
    ring = [(0.055 * math.cos(a), 0.175 + 0.055 * math.sin(a))
            for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    for side, wall, c in (("s", 0.014, (202, 202, 202)),
                          ("back s", -0.014, (140, 140, 140))):
        plate(model, f, side, wall, ring, c)


def yard_hq(huts=0, snow=False) -> Model:
    """`huts`: 0 none, 1 the short one, 2 the long one and all that came
    with it."""
    model = Model()
    ground(model, huts, snow)
    fence(model)
    cabin(model)
    truck(model, FR, -0.4, 0.37, a=90, cab=(96, 164, 250), load="tipper",
          colour=(40, 72, 150), length=0.54)
    flag(model, FR, 0.82, 0.24, 0.52, ((116, 170, 226),), w=0.12, fh=0.12,
         a=130)
    lathe(model, FR, 0.82, 0.24, [(0.52, 0.018, (226, 206, 30)),
                                  (0.55, 0.018, (226, 206, 30))], n=6)
    for s, p, h, r, colour, outline, kw in WOODS + (() if huts else FELLED):
        grow, fir = (tree, True) if colour == FIR else (frosted(tree), False)
        grow(model, FR, s, p, h, r, colour, outline,
             **{"foot": 0.14, "evergreen": fir, **kw})
    for at in BIRCHES:
        birch(model, *at)
    if not huts:
        return model
    nissen_hut(model, *((-0.55, 0.65) if huts == 1 else (-0.78, 0.95)))
    truck(model, FR, 0.23, 0.87, a=-45, cab=(206, 206, 206), load="flat",
          colour=(150, 104, 60), length=0.36)
    if huts == 1:
        return model
    motorcar(model, FR, 0.46, 0.29, (226, 30, 40), a=90)
    for s, p in ((1.32, -0.14), (-0.47, -1.25)):
        picnic(model, FR, s, p, a=15, colour=(214, 186, 180), size=1.5)
    for s, p in ((-0.57, 0.91), (-0.57, 1.2), (-0.57, 1.49), (-0.57, 1.78),
                 (-0.1, 0.66), (0.27, 0.66), (0.7, 0.64)):
        lamp(model, s, p)
    round_sign(model, -0.6, 0.58)
    return model
