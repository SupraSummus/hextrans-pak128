"""Bakes the cacti of the desert for the hex grid: a saguaro with two
slender arms, one with two stouter ones, and an organ pipe without, each in five
sizes of its own object, the last of them withered.

    python3 -m landscape.groundobj_static.hex_cacti.scene
"""
from __future__ import annotations

import math
from copy import copy
from functools import partial
from pathlib import Path

from landscape.trees.hex_trees import plants
from tools.threed.bespoke import bake_distinct
from tools.threed.building_kit import rewrite_images
from tools.threed.sprite_diff import Sprite
from tools.threed.sprite_kit import Body

HERE = Path(__file__).resolve().parent
SEASONS = 4

# Kind -> height by size, radius to the height, arms as (direction in
# degrees, foot, top and reach as parts of the height, thickness), the
# colour in each season, the withered one.
CACTI = {
    "cactus000": (
        (0.50, 0.66, 0.90, 1.20, 1.22), 0.058,
        ((180, 0.40, 0.78, 0.18, 0.45), (10, 0.42, 0.74, 0.11, 0.45)),
        ((104, 150, 70), (108, 134, 62), (112, 116, 56), (106, 138, 64)),
        (118, 100, 36)),
    "cactus001": (
        (0.39, 0.48, 0.61, 0.76, 0.76), 0.052,
        ((180, 0.40, 0.72, 0.14, 0.55), (-10, 0.36, 0.76, 0.14, 0.55)),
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
        rise = height * (top - foot)
        # Out in a bow, then up.
        bow = [(x * math.sin(b), y * math.sin(b),
                height * foot + 0.45 * rise * (1 - math.cos(b)))
               for b in (math.pi / 8 * k for k in range(5))]
        for p, q in zip(bow, bow[1:]):
            m.bar(p, q, 1.7 * thick * r, colour)
        column(m, x, y, bow[-1][2] - 0.01, height * top, thick * r, colour)
    return m


def models():
    """`(object, one body a season)`."""
    for kind, (heights, slim, arms, seasons, withered) in CACTI.items():
        for size, height in enumerate(heights):
            colours = seasons if size < 4 else [
                tuple((2 * w + c) // 3 for w, c in zip(withered, colour))
                for colour in seasons]
            yield f"{kind}_{size}", [cactus(height, slim, arms, colour)
                                     for colour in colours]


def originals() -> list[Sprite]:
    return [Sprite("cacti", "landscape/groundobj_static", 128, name,
                   f"image[0][{k}]", partial(copy, body))
            for name, bodies in models() for k, body in enumerate(bodies)]


if __name__ == "__main__":
    for name, bodies in models():
        dat = HERE.parent / f"{name}.dat"
        refs = bake_distinct(dat.with_name(f"{name}_hex.png"),
                             [plants.draw(body) for body in bodies], SEASONS)
        rewrite_images(dat, {name: [f"image[0][{k}]={ref}"
                                    for k, ref in enumerate(refs)]})
