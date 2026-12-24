"""3D models of pak128's grain mill and supermarket for the hex grid.

Each stands on the plot of its original: `s` runs towards the side the
original turned to the lower left of the screen, `p` towards the lower
right.  The grain mill is `Dims=1,3`, a column of three hexes along
`s` that is narrower than the original's plot, so the gravel is a narrower
strip and the middle of the mill stands over its edge.
The supermarket (`market.py`) is `Dims=4,4`.

    python3 -m factories.hex_food.scene
    python3 -m factories.hex_food.scene --preview sheet.png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from factories.hex_food import market
from tools.threed.building_kit import add_beam
from tools.threed.factory_kit import SOOT, brick_stack
from tools.threed.plot import gateway, on_wall, sashes
from tools.threed.props import plot_ground, poplar, rect, shrub, turned_frame
from tools.threed.render import LIT, Model
from tools.threed.sites import Site, main
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_prism, add_solid, add_spheroid)
from tools.threed.special_colours import LAMPS
from tools.threed.textures import cloud, felt, gravelled, masonry, yard

FACTORIES_DIR = Path(__file__).resolve().parent.parent


# --- Grain mill ---------------------------------------------------------------

MILL_DIMS = (1, 3)
MILL = turned_frame(MILL_DIMS, 90)
MILL_PLOT = (MILL, 1.86, 0.5)
SETTS = (188, 172, 146)
SLATE = (77, 77, 78)
MILL_PANES = (88, 74, 62)
MILL_SASH = (70, 60, 50)


def hood(model, fr: Frame, s, p, z):
    """A tall ventilator on a roof, its mouth cut slantwise."""
    pale = (206, 206, 206)
    add_frustum(model, fr, s, p, 0.075, 0.075, z, z + 0.14, pale, n=10)
    add_solid(model, [fr.world(a, b, z + 0.14) for a, b in
                      rect(s - 0.075, s + 0.075, p - 0.06, p + 0.06)],
              [fr.world(a, b, z + 0.29) for a, b in
               rect(s - 0.075, s + 0.06, p + 0.02, p + 0.09)], pale)
    add_face(model, [fr.world(s - 0.075, p + 0.064, z + 0.14),
                     fr.world(s + 0.075, p + 0.064, z + 0.14),
                     fr.world(s + 0.06, p + 0.094, z + 0.29),
                     fr.world(s - 0.075, p + 0.094, z + 0.29)], (52, 52, 54),
             outward=fr.world(s, p - 0.2, z + 0.2))


def forklift(model, fr: Frame, s, p):
    yellow = (255, 236, 40)
    add_block(model, fr, s - 0.1, s + 0.1, p - 0.065, p + 0.065, 0.03, 0.11,
              yellow)
    add_block(model, fr, s - 0.1, s - 0.03, p - 0.065, p + 0.065, 0.11, 0.14,
              yellow)
    for ds in (-0.065, 0.065):
        add_block(model, fr, s + ds - 0.028, s + ds + 0.028, p - 0.07,
                  p + 0.07, 0.0, 0.055, SOOT)
    for ds, dp in rect(-0.09, 0.09, -0.055, 0.055):
        add_beam(model, fr.world(s + ds, p + dp, 0.1),
                 fr.world(s + ds, p + dp, 0.21), 0.014, SOOT)
    add_block(model, fr, s - 0.1, s + 0.1, p - 0.065, p + 0.065, 0.21, 0.225,
              SOOT)
    for dp in (-0.035, 0.035):
        add_beam(model, fr.world(s + 0.11, p + dp, 0),
                 fr.world(s + 0.11, p + dp, 0.17), 0.014, SOOT)
        add_beam(model, fr.world(s + 0.11, p + dp, 0.015),
                 fr.world(s + 0.22, p + dp, 0.015), 0.014, SOOT)


def grain_mill() -> tuple[Model, tuple]:
    model = Model()
    fr = MILL
    pebbles = gravelled(MILL_PLOT, 0.02, [(0.86, 1.86, -0.42, -0.03)])
    lawn = yard(fr, (104, 122, 48), blotch=0.4, grain=0.3)

    def ground(wx, wy, sx, sy):
        rgb, keep = pebbles(wx, wy, sx, sy)
        s, p = fr.local(wx, wy)
        near = np.minimum(np.hypot(s - 1.6, (p - 0.4) * 1.3),
                          np.hypot(s + 1.62, (p - 0.4) * 1.1))
        r = 0.32 * (0.85 + 0.3 * cloud(s, p, 0.2))
        rgb[near < r] = (66, 60, 44)
        bed = near < r - 0.02
        rgb[bed] = lawn(wx, wy, sx, sy)[0][bed]
        return rgb, keep
    plot_ground(model, MILL_PLOT, MILL_DIMS, ground)

    # Three blocks of one height; the middle one stands forward.
    top = 0.84
    wall = masonry(fr, SETTS, h=0.05, w=0.075, vary=0.16, joint=0.8)
    p0, blocks = -0.39, ((0.2, 0.86, 0.43), (-0.65, 0.2, 0.61),
                         (-1.28, -0.65, 0.4))
    for s0, s1, p1 in blocks:
        add_prism(model, fr, rect(s0, s1, p0, p1), 0.0, top, SETTS,
                  side_shader=wall, top_shader=felt(fr, SLATE, patch=0.1))
    rim = [(0.86, p0)]
    for s0, s1, p1 in blocks:
        rim += [(s1, p1), (s0, p1)]
    rim.append((-1.28, p0))
    for (a, b), (c, d) in zip(rim, rim[1:] + rim[:1]):
        add_beam(model, fr.world(a, b, top + 0.012),
                 fr.world(c, d, top + 0.012), 0.028, (124, 122, 118))

    floors = (0.1, 0.41, 0.69)
    pane = dict(h=0.115, cols=1, rows=1, glass=MILL_PANES, frame=MILL_SASH)
    for k, z in enumerate(floors):
        front = ((0.15, 0.31), (-0.3, -0.15, 0.0, 0.15, 0.31),
                 (-0.3, -0.15, 0.15, 0.31))[k]
        sashes(model, fr, "s", 0.86, front, 0.095, z, **pane)
        sashes(model, fr, "s", 0.2, (0.52,), 0.095, z, **pane)
        sashes(model, fr, "back p", 0.43, (0.75, 0.58), 0.09, z, **pane)
        sashes(model, fr, "back p", 0.43, (0.385,), 0.18, z, **pane)
        middle = (-0.24, -0.395, -0.55) + ((0.08, -0.08) if k != 1 else ())
        sashes(model, fr, "back p", 0.61, middle, 0.095, z, **pane)
        sashes(model, fr, "back p", 0.4, (-0.8, -0.99, -1.18), 0.1, z, **pane)
        sashes(model, fr, "p", p0, np.linspace(-1.15, 0.72, 10), 0.095, z,
               **pane)
        sashes(model, fr, "back s", -1.28, (-0.25, -0.05, 0.15, 0.3), 0.095, z,
               **pane)
    # A few panes catch the light.
    lit = {**pane, "glass": (126, 132, 138)}
    for side, at, t, z in (("s", 0.86, -0.3, 0.69), ("s", 0.86, -0.3, 0.41),
                           ("s", 0.86, 0.31, 0.1), ("back p", 0.43, 0.58, 0.1),
                           ("back p", 0.61, -0.395, 0.69),
                           ("back p", 0.61, -0.395, 0.41),
                           ("back p", 0.4, -0.99, 0.1)):
        sashes(model, fr, side, at + 0.005, (t,), 0.095, z, **lit)
    for k in range(7):
        on_wall(model, fr, "back p", 0.61, (0.01,), 0.2, 0.33 + 0.042 * k,
                0.36 + 0.042 * k, (190, 190, 188))
    gateway(model, fr, "s", 0.86, -0.2, 0.31, 0.22, leaf=(188, 186, 140))

    hood(model, fr, -0.41, -0.05, top)
    hood(model, fr, -0.63, -0.05, top)
    add_block(model, fr, -0.32, 0.0, 0.22, 0.36, top, top + 0.09,
              (124, 132, 158), top_shader=grille(fr))
    add_frustum(model, fr, 0.675, 0.145, 0.03, 0.03, top, top + 0.25,
                (236, 234, 232), n=8)
    add_frustum(model, fr, 0.675, 0.145, 0.026, 0.026, top + 0.25, top + 0.28,
                SOOT, n=8)
    add_beam(model, fr.world(-0.78, 0.18, top), fr.world(-0.78, 0.18, 1.22),
             0.014, (240, 240, 240))
    add_spheroid(model, fr, -0.78, 0.18, 1.23, 0.013, LAMPS[3], rings=3, n=6,
                 material=LIT)

    brick_stack(model, fr, -1.42, -0.06, ((1.1, 0.082), (1.55, 0.068),
                                          (1.95, 0.055)))
    mouth = brick_stack(model, fr, -1.42, -0.35, ((1.11, 0.082), (1.56, 0.068),
                                                  (1.98, 0.055)))
    forklift(model, fr, 1.04, 0.14)
    poplar(model, fr, 1.68, 0.4, 0.62, colour=(84, 178, 44))
    poplar(model, fr, -1.54, 0.4, 0.62, colour=(84, 178, 44))
    shrub(model, fr, -1.4, 0.36, 0.09, colour=(20, 78, 32))
    return model, mouth


def grille(fr: Frame):
    """The grille of a cooler, dark slots both ways."""
    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        slot = (s / 0.04 % 1.0 < 0.5) & (p / 0.045 % 1.0 < 0.6)
        rgb = np.full((len(wx), 3), 140.0)
        rgb[slot] = (34, 36, 44)
        return rgb, np.ones(len(wx), bool)
    return shader


SITES = {
    "grain_mill": Site("grain_mill", MILL_DIMS, grain_mill, MILL_PLOT),
    "supermarket": Site("supermarket", market.MARKET_DIMS, market.supermarket,
                        market.MARKET_PLOT, shrink=True),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
