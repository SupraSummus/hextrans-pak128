"""The transformer stations of the powerlines for the hex grid: the yard
at a power station and the substation at a consumer, with a red bolt
over the one that works.

The icons and the cursors are images of the same lists and stay on the
legacy sheet.

    python3 -m infrastructure.powerlines.hex_transformers.scene
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.building import fade
from tools.threed.building_kit import AMBIENT, bake_keyed
from tools.threed.factory_kit import lattice_tower
from tools.threed.livery import render_owned
from tools.threed.props import hedge, lying_tank, pitched
from tools.threed.render import HexCamera, Model
from tools.threed.shaders import ground_shader
from tools.threed.signs import picture
from tools.threed.sites import scaled
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_solid)
from tools.threed.special_colours import LAMP_RED as RED, PLAYER
from tools.threed.square_diff import TILE, View
from tools.threed.textures import masonry
from tools.threed.wires import WIRE, bar, runs

DAT = Path(__file__).resolve().parent.parent / "Trafo_128.dat"

# The yards are laid out on pak128's tile, a square of side 1 with the
# camera to the lower right of `(s, p)`, and brought on the hexes at the
# size and in the turn that shows the same two sides.
PLOT = Frame((1.0, 0.0))
TURN = 60
HALF = 0.49                 # of the plot

WIRE_RGB = PLAYER[0][2]
IRON_RGB = (66, 62, 34)     # of the gantries
POLE_RGB = (40, 36, 26)
GREEN, RIB_GREEN, BRICK = (26, 152, 118), (14, 104, 82), (134, 72, 50)
GLASS, ORANGE = (150, 214, 230), (206, 140, 36)
MACHINE_RGB = (112, 146, 140)

BOLT = ("RRRRR....",
        "RRRR.....",
        "RRRR.....",
        "RRRR.RRRR",
        ".RRRRRRRR",
        ".RRRRRRR.",
        ".RRRRRRR.",
        ".RR..RR..",
        "....RRR..",
        "....RR...",
        ".R.RRRR.R",
        ".RRRRRRRR",
        "..RRRRRR.",
        "...RRRR..",
        "....RR...")


def lightning(m: Model, x: float, z: float) -> None:
    """The red bolt over a station that works, facing the camera."""
    picture(m, Frame((0.0, -1.0)), 0.0, x, z, BOLT, {"R": RED}, RED)


def on_hexes(m: Model) -> Model:
    return scaled(m, TILE).turned(-math.radians(TURN), (0, 0), (0, 0))


def pole(m: Model, s: float, p: float, h: float, half: float = 0.005,
         colour=POLE_RGB, z0: float = 0.0) -> None:
    add_block(m, PLOT, s - half, s + half, p - half, p + half, z0, h, colour)


def gantry(m: Model, s: float, p0: float, p1: float, top: float) -> None:
    """Two lattice posts and the lattice beam between them."""
    for p in (p0, p1):
        lattice_tower(m, PLOT, s, p, 0.045, 0.036, top, IRON_RGB, levels=5,
                      w=0.01)
    for z in (top - 0.05, top):
        bar(m, PLOT, (s, p0, z), (s, p1, z), 0.012, IRON_RGB)
    for k, (a, b) in enumerate(runs((s, p0), (s, p1), 0.05)):
        za, zb = (top - 0.05, top)[::1 if k % 2 else -1]
        bar(m, PLOT, (*a, za), (*b, zb), 0.007, (108, 102, 62))


def transformer(m, s, p, ds, dp, h, green=GREEN, rods=3) -> None:
    """A tank with cooling ribs on a brown foot, insulators on it."""
    add_block(m, PLOT, s - ds, s + ds, p - dp, p + dp, 0.0, h * 0.3, BRICK)
    add_block(m, PLOT, s - 0.86 * ds, s + 0.86 * ds, p - 0.86 * dp,
              p + 0.86 * dp, h * 0.3, h, green)
    for i in range(5):
        for a, b, half in ((s, p + dp * 0.36 * (i - 2), (ds, 0.008)),
                           (s + ds * 0.36 * (i - 2), p, (0.008, dp))):
            add_block(m, PLOT, a - half[0], a + half[0], b - half[1],
                      b + half[1], h * 0.4, h * 0.88, RIB_GREEN)
    for i in range(rods):
        insulator(m, s, p + dp * 0.6 * (2 * (i + 0.5) / rods - 1), h, h + 0.08)


def insulator(m, s, p, z0, z1, colour=GLASS) -> None:
    add_frustum(m, PLOT, s, p, 0.013, 0.01, z0, z1, colour, n=6)


def source() -> Model:
    """The yard at a power station: transformers under wires strung
    between two gantries, a hedge on either side of them."""
    m = Model()
    h = HALF
    add_face(m, [PLOT.world(s, p, 0.0) for s, p in
                 ((-h, -h), (h, -h), (h, h), (-h, h))], (188, 180, 110),
             outward=(0, 0, -1), shader=ground_shader((188, 180, 110),
                                                      grain=0.5))
    for s0, s1 in ((-h, -h + 0.06), (h - 0.06, h)):
        hedge(m, PLOT, s0, s1, -h, h, 0.15, (62, 104, 58))
    # Two gantries, and the wires from one to the other.
    ends, across, top = (-0.36, 0.3), (-0.05, 0.45), 0.5
    for s in ends:
        gantry(m, s, *across, top)
    for k in range(6):
        p = across[0] + (across[1] - across[0]) * (k + 0.5) / 6
        bar(m, PLOT, (ends[0], p, top - 0.02), (ends[1], p, top - 0.02), WIRE,
            WIRE_RGB)
    # A brick housing with a green roof, and transformers about it.
    add_block(m, PLOT, -0.07, 0.1, -0.11, 0.06, 0.0, 0.1, BRICK)
    add_block(m, PLOT, 0.1, 0.104, -0.08, 0.03, 0.03, 0.08, ORANGE)
    add_block(m, PLOT, -0.04, 0.07, -0.114, -0.11, 0.03, 0.08, ORANGE)
    add_frustum(m, PLOT, 0.015, -0.025, 0.13, 0.07, 0.1, 0.17, GREEN, n=4)
    transformer(m, -0.22, -0.13, 0.06, 0.08, 0.1, rods=0)
    transformer(m, -0.17, 0.17, 0.07, 0.08, 0.15)
    transformer(m, 0.19, 0.36, 0.08, 0.1, 0.24, rods=0)
    transformer(m, -0.24, 0.38, 0.07, 0.07, 0.2, rods=0)
    # Insulators in rows on their feet, bushings with red heads.
    for s, p, n in ((0.16, 0.1, 4), (0.24, 0.1, 4), (0.16, 0.17, 3),
                    (-0.32, 0.03, 3), (-0.28, 0.08, 3), (-0.04, 0.33, 4)):
        bar(m, PLOT, (s, p - 0.02, 0.05), (s, p + 0.04 * n, 0.05), 0.012,
            BRICK)
        for i in range(n):
            insulator(m, s, p + 0.04 * i, 0.05, 0.17)
    for s, p in ((-0.19, 0.15), (-0.13, 0.21), (-0.32, 0.17), (0.0, 0.12)):
        insulator(m, s, p, 0.1, 0.23, (170, 112, 74))
        insulator(m, s, p, 0.23, 0.26, (226, 86, 44))
    for s, top in ((-0.05, 0.36), (0.02, 0.33)):        # two orange combs
        for i in range(5):
            pole(m, s, 0.17 + 0.03 * i, top - 0.02 * (i % 2), 0.005, ORANGE)
        for z in (0.14, 0.22, 0.29):
            bar(m, PLOT, (s, 0.17, z), (s, 0.29, z), 0.007, ORANGE)
    # The pole the line comes in on, others, and the lamps along the front.
    pole(m, -0.31, -0.31, 0.43, 0.007)
    for z in (0.34, 0.4):
        bar(m, PLOT, (-0.31, -0.4, z), (-0.31, -0.22, z), 0.009, POLE_RGB)
    for s, p in ((0.09, -0.32), (0.28, -0.17)):
        pole(m, s, p, 0.34)
    for s in (-0.3, 0.02, 0.34):
        pole(m, s, -0.45, 0.17, 0.005, (110, 52, 30))
        pole(m, s - 0.15, -0.45, 0.08, 0.005, RIB_GREEN)
        pole(m, s, -0.45, 0.19, 0.009, (250, 240, 30), z0=0.17)
    return m


def drum(m, s, p, r) -> None:
    """A cable drum standing on its rims, its axle along `p`."""
    for a, b, q, c in ((-0.065, -0.045, r, (150, 104, 20)),
                       (-0.045, 0.045, r * 0.6, (104, 74, 70)),
                       (0.045, 0.065, r, (214, 154, 40))):
        lo, hi = ([(s + q * math.cos(t), p + x, r + q * math.sin(t))
                   for t in np.arange(16) * math.tau / 16] for x in (a, b))
        # `add_solid` fills its top ring: the face towards the camera.
        add_solid(m, hi, lo, c, side_color=(214, 154, 40))
    add_block(m, PLOT, s - 0.015, s + 0.015, p - 0.07, p - 0.065, r - 0.015,
              r + 0.015, (226, 196, 110))


def machine(m, s, p, length, r) -> None:
    """A round machine along `s`, banded, its end an open brown hole."""
    lying_tank(m, PLOT, s, p, r, length, r, MACHINE_RGB, cap=0.1)
    for k in range(4):
        lying_tank(m, PLOT, s + length * ((k + 0.5) / 4 - 0.5), p, r, 0.014,
                   r + 0.008, (146, 172, 160), cap=0.0)
    end = s + length / 2 + 0.11 * r
    lying_tank(m, PLOT, end, p, r, 0.004, 0.55 * r, BRICK, cap=0.0)


def station() -> Model:
    """The substation at a consumer: a stone tower with the wires going
    in under its eaves, in a walled yard of machines and a cable drum."""
    m = Model()
    h = HALF
    paving = ground_shader((140, 138, 190), grain=0.3)
    add_face(m, [PLOT.world(s, p, 0.0) for s, p in
                 ((-h, -h), (h, -h), (h, h), (-h, h))], (140, 138, 190),
             outward=(0, 0, -1), shader=paving)
    # A strip of pale stones inside the gate.
    add_block(m, PLOT, 0.2, h - 0.01, -0.36, 0.38, 0.0, 0.006,
              (196, 194, 190), top_shader=ground_shader(
                  (196, 194, 190), grain=0.6))
    wall = (118, 116, 118)
    for s0, s1, p0, p1 in ((-h, h, -h, -h + 0.045), (-h, h, h - 0.045, h),
                           (-h, -h + 0.045, -h, h),
                           (h - 0.045, h, -h, -h + 0.1),
                           (h - 0.045, h, h - 0.12, h)):
        side = PLOT if s1 - s0 > p1 - p0 else Frame((0.0, 1.0))
        add_block(m, PLOT, s0, s1, p0, p1, 0.0, 0.14, wall,
                  side_shader=masonry(side, wall, w=0.12, h=0.07, vary=0.15,
                                      joint=0.88))
    # The gate, a low trellis.
    for k in range(11):
        pole(m, h - 0.01, -0.36 + 0.07 * k, 0.075, 0.006, (120, 92, 92))
    for z in (0.03, 0.07):
        bar(m, PLOT, (h - 0.01, -0.38, z), (h - 0.01, 0.37, z), 0.006,
            (120, 92, 92))

    s0, s1, p0, p1, eave = -0.2, 0.12, -0.12, 0.2, 0.55
    stone = (232, 216, 148)
    pitched(m, PLOT, s0, s1, p0, p1, eave, 0.68,
            masonry(PLOT, stone, w=0.16, h=0.08, vary=0.12, joint=0.86),
            (232, 92, 46), wall_colour=stone, over=0.05)
    mid = (p0 + p1) / 2
    add_block(m, PLOT, s1, s1 + 0.004, mid - 0.03, mid + 0.03, 0.0, 0.14,
              (150, 76, 24))
    add_block(m, PLOT, s1, s1 + 0.004, mid - 0.022, mid + 0.022, 0.24, 0.32,
              (120, 62, 40))
    add_block(m, PLOT, s1 + 0.004, s1 + 0.006, mid - 0.012, mid + 0.012, 0.25,
              0.31, (200, 200, 220))
    for i in range(4):
        t = 0.05 + 0.073 * i
        for a, b in ((s0 + t, p0 - 0.018), (s1 + 0.018, p0 + t)):
            add_block(m, PLOT, a - 0.016, a + 0.016, b - 0.016, b + 0.016,
                      eave - 0.085, eave - 0.05, (255, 255, 255))
            add_block(m, PLOT, a - 0.007, a + 0.007, b - 0.007, b + 0.007,
                      eave - 0.05, eave - 0.03, (20, 20, 20))
    machine(m, 0.04, -0.3, 0.26, 0.095)
    machine(m, -0.34, 0.02, 0.18, 0.09)
    # A motor, all ribs.
    for k in range(6):
        add_block(m, PLOT, -0.42 + 0.036 * k, -0.4 + 0.036 * k, -0.36, -0.2,
                  0.0, 0.17 - 0.02 * (k % 2), MACHINE_RGB)
    add_block(m, PLOT, -0.42, -0.2, -0.33, -0.23, 0.0, 0.14, (62, 88, 84))
    transformer(m, -0.02, 0.33, 0.06, 0.06, 0.2, rods=2)
    drum(m, 0.14, 0.36, 0.15)
    add_block(m, PLOT, 0.3, 0.4, -0.35, -0.27, 0.0, 0.06, (206, 140, 36))
    add_block(m, PLOT, 0.29, 0.41, -0.36, -0.26, 0.06, 0.075, (170, 172, 196))
    for s, p, top in ((-0.37, -0.12, 0.76), (-0.3, 0.32, 0.82)):
        pole(m, s, p, top, 0.012, (70, 86, 86))
    return m


# --- Bake ---------------------------------------------------------------------

ICONS = ("Image[4]=> Trafo_128.2.3", "Image[5]=Trafo_128.3.3")


# The object, its yard and where the bolt hangs, beside the middle and
# over the ground.
YARDS = (("PowerSource", source, -0.55, 0.92), ("PowerDest", station, 0.6, 1.0))


def cells():
    """Idle and working, in summer and the same in winter."""
    for name, build, x, z in YARDS:
        for k in range(4):
            m = on_hexes(build())
            if k % 2:
                lightning(m, x, z)
            camera = HexCamera(ambient=AMBIENT)
            yield name, f"Image[{k}]", fade(render_owned(
                m, camera, lamps=[RED], ground=True), camera)


def square_views():
    return [View(f"infrastructure/powerlines/Trafo_128.dat/{name}", build, 0,
                 1, key="image[0]") for name, build, _, _ in YARDS]


def bake_pakset() -> None:
    bake_keyed(DAT, cells(), extra=ICONS, size=176)


if __name__ == "__main__":
    bake_pakset()
