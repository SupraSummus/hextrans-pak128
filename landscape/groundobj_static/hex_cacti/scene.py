"""Bakes the cacti of the desert for the hex grid: a saguaro with three
arms, one with two thin ones, and a column without, each in five sizes
of its own object, the last of them withered.

    python3 -m landscape.groundobj_static.hex_cacti.scene
"""
from __future__ import annotations

import math
from copy import copy
from functools import partial
from pathlib import Path

import numpy as np

from landscape.trees.hex_trees import plants
from tools.threed.bespoke import bake_distinct
from tools.threed.building_kit import rewrite_images
from tools.threed.old_sheets import Directory
from tools.threed.sprite_diff import Sprite
from tools.threed.sprite_kit import Body

HERE = Path(__file__).resolve().parent
SEASONS = 4

# A limb is points `(x, v, radius)` as the eye sees them, `x` to the
# right of the foot and `v` up, all as parts of the height.
SAGUARO = (
    ((0, 0, 0.058), (0, 0.45, 0.056), (0, 0.70, 0.047), (0, 0.97, 0.045)),
    ((0, 0.42, 0.031), (-0.09, 0.43, 0.034), (-0.14, 0.50, 0.034),
     (-0.17, 0.62, 0.031), (-0.19, 0.78, 0.023)),
    ((0, 0.42, 0.029), (0.08, 0.44, 0.031), (0.11, 0.52, 0.031),
     (0.12, 0.69, 0.022)),
    ((0.03, 0.50, 0.016), (0.07, 0.58, 0.021), (0.08, 0.78, 0.018)),
)
THIN_ARMED = (
    ((0, 0, 0.058), (0, 0.60, 0.056), (0, 0.70, 0.049), (0, 0.97, 0.045)),
    ((0, 0.45, 0.021), (-0.08, 0.46, 0.026), (-0.13, 0.55, 0.027),
     (-0.17, 0.71, 0.021)),
    ((0, 0.39, 0.023), (0.10, 0.40, 0.026), (0.15, 0.50, 0.029),
     (0.165, 0.74, 0.025)),
)
COLUMN = (((0, 0, 0.045), (0, 0.12, 0.06), (0, 0.70, 0.058),
           (0, 0.90, 0.043), (0, 0.97, 0.031)),)
# Kind -> height by size, limbs, the colour in each season, the
# withered one.
CACTI = {
    "cactus000": (
        (0.465, 0.64, 0.885, 1.175, 1.175), SAGUARO,
        ((102, 130, 60), (101, 119, 56), (99, 108, 51), (101, 122, 46)),
        (99, 93, 36)),
    "cactus001": (
        (0.36, 0.455, 0.585, 0.735, 0.735), THIN_ARMED,
        ((105, 134, 62), (111, 145, 63), (118, 145, 54), (119, 157, 42)),
        (139, 130, 60)),
    "cactus002": (
        (0.365, 0.465, 0.595, 0.75, 0.75), COLUMN,
        ((118, 145, 78), (135, 168, 89), (135, 158, 76), (148, 188, 60)),
        (153, 135, 2)),
}


def limb(m: Body, points, height, colour) -> None:
    """A ribbed limb with a rounded end, light on its left."""
    n = 18
    spine = [plants.at(x * height, v * height) for x, v, _ in points]
    radii = [r * height for _, _, r in points]
    ahead = np.subtract(spine[-1], spine[-2])
    ahead = plants.scaled(ahead, radii[-1] / math.hypot(*ahead))
    spine.append(plants.moved(spine[-1], (0.6, ahead)))
    radii.append(0.55 * radii[-1])
    rings = []
    for k, (p, r) in enumerate(zip(spine, radii)):
        t = np.subtract(spine[min(k + 1, len(spine) - 1)],
                        spine[max(k - 1, 0)])
        a = np.cross(t, plants.OUTWARDS)
        a = plants.scaled(a, r / math.hypot(*a))
        b = np.cross(a, t)
        b = plants.scaled(b, r / math.hypot(*b))
        rings.append([plants.moved(p, (math.cos(w), a), (math.sin(w), b))
                      for w in (math.tau * i / n for i in range(n))])
    for low, high in zip(rings, rings[1:]):
        middle = np.mean([*low, *high], 0)
        for i in range(n):
            j = (i + 1) % n
            face = [low[i], low[j], high[j], high[i]]
            out = np.subtract(np.mean(face, 0), middle)
            left = -math.sumprod(out, plants.RIGHT) / math.hypot(*out)
            tone = (1.0 + 0.20 * left) * (1.16 if i % 2 else 0.86)
            m.face(face, tuple(min(int(tone * c), 255) for c in colour),
                   middle)
    end = np.mean(rings[-1], 0)
    for i in range(n):
        m.face([rings[-1][i], rings[-1][(i + 1) % n], end], colour, spine[-2])


def cactus(height, limbs, colour) -> Body:
    m = Body()
    for points in limbs:
        limb(m, points, height, colour)
    return m


def models():
    """`(object, one body a season)`."""
    for kind, (heights, limbs, seasons, withered) in CACTI.items():
        for size, height in enumerate(heights):
            colours = seasons if size < 4 else [withered] * SEASONS
            yield f"{kind}_{size}", [cactus(height, limbs, colour)
                                     for colour in colours]


def originals() -> list[Sprite]:
    return [Sprite("cacti", "landscape/groundobj_static", 128, name,
                   f"image[0][{k}]", partial(copy, body), Directory.plant)
            for name, bodies in models() for k, body in enumerate(bodies)]


if __name__ == "__main__":
    for name, bodies in models():
        dat = HERE.parent / f"{name}.dat"
        refs = bake_distinct(dat.with_name(f"{name}_hex.png"),
                             [plants.draw(body) for body in bodies], SEASONS)
        rewrite_images(dat, {name: [f"image[0][{k}]={ref}"
                                    for k, ref in enumerate(refs)]})
