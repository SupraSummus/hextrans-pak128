"""Bakes the cacti of the desert for the hex grid: a saguaro with three
arms, a slender one with two, and an organ pipe without, each in five
sizes of its own object, the last of them withered.

    python3 -m landscape.groundobj_static.hex_cacti.scene
"""
from __future__ import annotations

import math
from pathlib import Path

from landscape.trees.hex_trees import plants
from tools.threed.bespoke import bake_distinct
from tools.threed.building_kit import rewrite_images
from tools.threed.sprite_kit import Body

HERE = Path(__file__).resolve().parent
SEASONS = 4

# Kind -> height by size, radius to the height, arms as (direction in
# degrees, foot, top and reach as parts of the height, thickness), the
# colour in each season, the withered one.
CACTI = {
    "cactus000": (
        (0.50, 0.66, 0.90, 1.20, 1.22), 0.062,
        ((180, 0.42, 0.80, 0.21, 0.6), (20, 0.44, 0.90, 0.17, 0.55),
         (75, 0.50, 0.98, 0.14, 0.5)),
        ((104, 150, 70), (108, 134, 62), (112, 116, 56), (106, 138, 64)),
        (118, 100, 36)),
    "cactus001": (
        (0.39, 0.48, 0.61, 0.78, 0.78), 0.055,
        ((180, 0.36, 0.72, 0.19, 0.55), (-10, 0.34, 0.76, 0.18, 0.55)),
        ((90, 142, 66), (104, 154, 58), (128, 172, 58), (110, 156, 62)),
        (166, 144, 68)),
    "cactus002": (
        (0.42, 0.51, 0.63, 0.80, 0.80), 0.052, (),
        ((122, 158, 92), (134, 166, 92), (152, 184, 94), (134, 168, 92)),
        (168, 146, 8)),
}


def column(m: Body, x, y, z0, z1, r, colour) -> None:
    """A ribbed stem with a rounded head."""
    n = 12
    dark = tuple(int(0.78 * c) for c in colour)
    ring = [(math.cos(math.tau * k / n), math.sin(math.tau * k / n))
            for k in range(n)]
    levels = ((z0, 1.0), (z1 - 0.9 * r, 1.0), (z1 - 0.3 * r, 0.72),
              (z1, 0.25))
    for (za, fa), (zb, fb) in zip(levels, levels[1:]):
        for k in range(n):
            (a, b), (c, d) = ring[k], ring[(k + 1) % n]
            m.face([(x + r * fa * a, y + r * fa * b, za),
                    (x + r * fa * c, y + r * fa * d, za),
                    (x + r * fb * c, y + r * fb * d, zb),
                    (x + r * fb * a, y + r * fb * b, zb)],
                   colour if k % 2 else dark, (x, y, (za + zb) / 2))
    m.solid([(x + 0.25 * r * a, y + 0.25 * r * b, z1 - 0.01)
             for a, b in ring],
            [(x + 0.25 * r * a, y + 0.25 * r * b, z1) for a, b in ring],
            colour)


def cactus(height, slim, arms, colour) -> Body:
    m = Body()
    r = slim * height
    column(m, 0.0, 0.0, 0.0, height, r, colour)
    for turn, foot, top, reach, thick in arms:
        # the arms' directions are the screen's, and `draw` turns by -30
        a = math.radians(turn + 30)
        x, y = height * reach * math.cos(a), height * reach * math.sin(a)
        elbow = height * (foot + 0.07)
        m.bar((0.0, 0.0, height * foot), (0.8 * x, 0.8 * y, elbow - 0.01),
              1.7 * thick * r, colour)
        m.bar((0.75 * x, 0.75 * y, elbow - 0.01), (x, y, elbow + 0.03),
              1.7 * thick * r, colour)
        column(m, x, y, elbow, height * top, thick * r, colour)
    return m


if __name__ == "__main__":
    for kind, (heights, slim, arms, seasons, withered) in CACTI.items():
        for size, height in enumerate(heights):
            dat = HERE.parent / f"{kind}_{size}.dat"
            colours = seasons if size < 4 else [
                tuple((2 * w + c) // 3 for w, c in zip(withered, colour))
                for colour in seasons]
            refs = bake_distinct(
                dat.with_name(f"{dat.stem}_hex.png"),
                [plants.draw(cactus(height, slim, arms, colour))
                 for colour in colours], SEASONS)
            rewrite_images(dat, {dat.stem: [f"image[0][{k}]={ref}"
                                            for k, ref in enumerate(refs)]})
