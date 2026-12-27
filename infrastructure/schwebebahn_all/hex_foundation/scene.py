"""The brick block that carries a monorail's station or depot over the
ground, two height steps high and as wide as the tile, a walled-up arch
in each side.  It looks the same from every side, so one layout does.

    python3 -m infrastructure.schwebebahn_all.hex_foundation.scene
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed import jobs
from tools.threed.building_kit import bake_tiles, rewrite_images
from tools.threed.hex_synth import HEX_CORNER_XY
from tools.threed.laid import bricks
from tools.threed.plot import edges
from tools.threed.render import Model, engine_z_per_step
from tools.threed.shaders import ground_shader
from tools.threed.solids import Frame, add_face

MONORAIL_DIR = Path(__file__).resolve().parent.parent

TOP = engine_z_per_step(2)
BRICK, INFILL, STONE = (226, 100, 52), (124, 52, 44), (176, 160, 150)
ROOF = (116, 121, 121)
ARCH_HALF_W, SPRING, RISE, RING = 0.34, 0.2, 0.17, 0.05


def wall_shader(fr: Frame, middle: float):
    """Brick courses round an arch filled with darker brick, stone along
    the top and in every other step of the jambs; `middle` is the wall's
    along `s`."""
    brick = bricks(fr, BRICK)
    infill = bricks(fr, INFILL)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = brick(wx, wy, sx, sy, wz)
        dark, _ = infill(wx, wy, sx, sy, wz)
        s = np.abs(fr.local(wx, wy)[0] - middle)

        def under(grow):
            return (s < ARCH_HALF_W + grow) & (wz < SPRING + (RISE + grow)
                    * np.sqrt(np.clip(1 - (s / (ARCH_HALF_W + grow)) ** 2,
                                      0, 1)))
        rgb = np.where(under(RING)[:, None], rgb * 0.8, rgb)
        rgb = np.where(under(0.0)[:, None], dark, rgb)
        jambs = (s > ARCH_HALF_W) & (s < ARCH_HALF_W + RING) & (wz < SPRING)
        stone = (wz > TOP - 0.035) | jambs & (wz % 0.1 < 0.05)
        return np.where(stone[:, None],
                        np.array(STONE, float), rgb), keep
    shader.wants_z = True
    return shader


def block() -> Model:
    m = Model()
    roof = ground_shader(ROOF, grain=0.12)
    for a, b in edges(HEX_CORNER_XY[::-1]):
        d = np.subtract(b, a)
        size = math.hypot(*d)
        fr = Frame(tuple(d / size), origin=tuple(a))
        add_face(m, [(*a, 0.0), (*b, 0.0), (*b, TOP), (*a, TOP)], BRICK,
                 outward=(0.0, 0.0, TOP / 2),
                 shader=wall_shader(fr, size / 2))
        add_face(m, [(*a, TOP), (*b, TOP), (0.0, 0.0, TOP)], ROOF,
                 outward=(0.0, 0.0, 0.0), shader=roof)
    return m


def bake(dat: Path) -> None:
    lines = bake_tiles([block()], (1, 1),
                       dat.with_name("monorail_foundation_hex.png"), layouts=1)
    rewrite_images(dat, {"MonorailGround": lines, "MonorailFoundation": lines})


def bake_pakset() -> None:
    # Through `jobs`: the depots write to this file as well.
    jobs.each(bake, [(MONORAIL_DIR / "ls-depot-monorail.dat",)])


if __name__ == "__main__":
    bake_pakset()
