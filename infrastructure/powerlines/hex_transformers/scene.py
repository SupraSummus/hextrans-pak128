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

from tools.threed.building_kit import (
    AMBIENT, bake_keyed, footprint_outline, ground)
from tools.threed.factory_kit import lattice_tower
from tools.threed.props import hedge, lying_tank, pitched
from tools.threed.render import HexCamera, Model, render
from tools.threed.shaders import ground_shader
from tools.threed.signs import picture
from tools.threed.solids import Frame, add_block, add_frustum, add_solid
from tools.threed.textures import masonry
from tools.threed.wires import bar, piece

DAT = Path(__file__).resolve().parent.parent / "Trafo_128.dat"

WIRE_RGB = (44, 92, 140)

BOLT = ("RRRRR...",
        "RRRRRR..",
        ".RRR.RRR",
        "..RRRRR.",
        "...RRR..",
        ".....RR.",
        "....RR..",
        ".R..RR.R",
        ".RRRRRRR",
        "..RRRRR.",
        "...RRR..",
        "....R...")


def lightning(m: Model, x: float, z: float) -> None:
    """The red bolt over a station that works, facing the camera."""
    picture(m, Frame((0.0, -1.0)), 0.0, x, z, BOLT, {"R": (255, 20, 20)},
            (255, 20, 20))


def sides(inset: float):
    """The frame along each side of the tile, `inset` into it, `+p` to
    the middle, and the side's length; the one before the camera last."""
    return [piece(a, b) for a, b in sorted(
        footprint_outline((1, 1), inset), key=lambda ab: -ab[0][1] - ab[1][1])]


def gantry(m: Model, fr: Frame, s: float, half_w: float, top: float) -> None:
    """Two lattice posts and the lattice beam between them."""
    rust = (112, 98, 62)
    for p in (-half_w, half_w):
        lattice_tower(m, fr, s, p, 0.03, 0.03, top, rust, levels=8, w=0.015)
    for z in (top - 0.06, top):
        bar(m, fr, (s, -half_w, z), (s, half_w, z), 0.011, rust)
    n = 8
    for i in range(n):
        ends = (top - 0.06, top)[::1 if i % 2 else -1]
        bar(m, fr, *((s, half_w * (2 * (i + k) / n - 1), z)
                     for k, z in enumerate(ends)), 0.007, (82, 70, 44))


def transformer(m, fr, s, p, size, green=(24, 138, 108)) -> None:
    """A tank with cooling ribs and three insulators on it."""
    h = size * 1.1
    add_block(m, fr, s - size * 0.6, s + size * 0.6, p - size, p + size, 0.0,
              h * 0.25, (126, 74, 44))
    add_block(m, fr, s - size * 0.5, s + size * 0.5, p - size * 0.85,
              p + size * 0.85, h * 0.25, h, green)
    for i in range(5):
        q = p + size * 0.36 * (i - 2)
        add_block(m, fr, s - size * 0.62, s + size * 0.62, q - size * 0.06,
                  q + size * 0.06, h * 0.35, h * 0.9, (16, 100, 80))
    for i in (-1, 0, 1):
        add_frustum(m, fr, s, p + i * size * 0.5, 0.02, 0.012, h, h + 0.1,
                    (150, 210, 226), n=6)


def source(works: bool) -> Model:
    """The yard at a power station: transformers under wires strung
    between two gantries, a hedge round them."""
    m = Model()
    fr = Frame((math.sqrt(3) / 2, 0.5))
    ground(m, ground_shader((178, 170, 110), grain=0.5), (1, 1))
    for side, size in sides(0.03):
        hedge(m, side, 0.0, size, 0.0, 0.07, 0.11, (52, 104, 48))
    for s in (-0.42, 0.42):
        gantry(m, fr, s, 0.3, 0.62)
    for i in range(5):
        p = -0.24 + 0.12 * i
        for a, b in (((-0.42, 0.61), (0.0, 0.55)), ((0.0, 0.55),
                                                    (0.42, 0.61))):
            bar(m, fr, (a[0], p, a[1]), (b[0], p, b[1]), 0.007, WIRE_RGB)
    transformer(m, fr, -0.14, 0.02, 0.14)
    transformer(m, fr, 0.24, 0.12, 0.11)
    transformer(m, fr, 0.2, -0.34, 0.1)
    transformer(m, fr, -0.34, 0.42, 0.09)
    for i in range(4):
        add_frustum(m, fr, 0.02 + 0.07 * i, -0.16, 0.018, 0.014, 0.0, 0.22,
                    (156, 212, 228), n=6)
    pole = Frame((0.0, -1.0), origin=(-0.62, -0.05))
    add_block(m, pole, -0.012, 0.012, -0.012, 0.012, 0.0, 0.5, (70, 54, 40))
    for z in (0.4, 0.47):
        bar(m, pole, (0, -0.08, z), (0, 0.08, z), 0.01, (70, 54, 40))
    if works:
        lightning(m, -0.56, 0.9)
    return m


def drum(m, fr, s, p, r) -> None:
    """A cable drum standing on its rims, its axle along `s`."""
    for a, b, q, c in ((-0.07, -0.05, r, (190, 138, 44)),
                       (-0.05, 0.05, r * 0.7, (108, 70, 40)),
                       (0.05, 0.07, r, (190, 138, 44))):
        ring = [(q * math.cos(t), r + q * math.sin(t))
                for t in np.arange(12) * math.tau / 12]
        lo = [fr.world(s + a, p + x, z) for x, z in ring]
        hi = [fr.world(s + b, p + x, z) for x, z in ring]
        # `add_solid` fills its top ring: the face towards the camera.
        add_solid(m, lo, hi, c)
    add_block(m, fr, s + 0.07, s + 0.075, p - 0.025, p + 0.025, r - 0.025,
              r + 0.025, (60, 40, 24))


def station(works: bool) -> Model:
    """The substation at a consumer: a stone tower with the wires going
    in under its eaves, in a walled yard of machines and cable drums."""
    m = Model()
    fr = Frame((0.5, -math.sqrt(3) / 2))
    ground(m, ground_shader((168, 168, 186), grain=0.35), (1, 1))
    *closed, (front, size) = sides(0.02)
    for side, s0, s1 in [(side, 0.0, end) for side, end in closed] + [
            (front, 0.0, 0.3 * size), (front, 0.7 * size, size)]:
        stones = masonry(side, (150, 148, 150), w=0.12, h=0.05, vary=0.2,
                         joint=0.85)
        add_block(m, side, s0, s1, 0.0, 0.05, 0.0, 0.13, (128, 126, 128),
                  side_shader=stones, top_shader=stones)
    tower = Frame(fr.u, origin=(-0.08, 0.18))
    stone = (226, 208, 144)
    pitched(m, tower, -0.17, 0.17, -0.17, 0.17, 0.78, 0.95,
            masonry(tower, stone, w=0.09, h=0.05, vary=0.25, joint=0.86),
            (222, 92, 46), wall_colour=stone, over=0.05)
    add_block(m, tower, 0.17, 0.175, -0.045, 0.045, 0.0, 0.18, (138, 74, 34))
    add_block(m, tower, 0.17, 0.175, -0.02, 0.02, 0.36, 0.46, (70, 40, 34))
    for i in range(4):
        q = -0.12 + 0.08 * i
        add_block(m, tower, 0.17, 0.2, q - 0.014, q + 0.014, 0.64, 0.68,
                  (250, 250, 250))
        add_block(m, tower, q - 0.014, q + 0.014, 0.17, 0.2, 0.64, 0.68,
                  (250, 250, 250))
    iron = (104, 130, 122)
    lying_tank(m, fr, -0.3, -0.42, 0.1, 0.24, 0.09, iron)
    lying_tank(m, fr, 0.28, 0.42, 0.1, 0.2, 0.09, iron)
    transformer(m, fr, 0.0, 0.5, 0.11, green=iron)
    transformer(m, fr, 0.4, 0.12, 0.09)
    drum(m, fr, 0.34, -0.26, 0.13)
    drum(m, fr, 0.14, -0.42, 0.13)
    for x, y, h in ((-0.62, 0.32, 1.0), (0.62, 0.2, 0.9)):
        at = Frame((0.0, -1.0), origin=(x, y))
        add_block(m, at, -0.016, 0.016, -0.016, 0.016, 0.0, h, (70, 92, 86))
    if works:
        lightning(m, -0.46, 1.2)
    return m


# --- Bake ---------------------------------------------------------------------

ICONS = ("Image[4]=> Trafo_128.2.3", "Image[5]=Trafo_128.3.3")


def cells():
    """Idle and working, in summer and the same in winter."""
    for name, build in (("PowerSource", source), ("PowerDest", station)):
        for k in range(4):
            yield name, f"Image[{k}]", render(build(works=k % 2 == 1),
                                              HexCamera(ambient=AMBIENT))


def bake_pakset() -> None:
    bake_keyed(DAT, cells(), extra=ICONS, size=176)


if __name__ == "__main__":
    bake_pakset()
