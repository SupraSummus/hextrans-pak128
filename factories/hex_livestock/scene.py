"""3D models of pak128's sheep farm, cattle farm and fish pond for the
hex grid.

The sheep farm (`sheep.py`, `Dims=3,3`) and the fish pond (`Dims=3,4`)
stand on the plots of their originals; the cattle farm (`cattle.py`,
`Dims=5,5`) brings little ground.

    python3 -m factories.hex_livestock.scene
    python3 -m factories.hex_livestock.scene --preview sheet.png
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.factory_kit import log
from tools.threed.hex_synth import hash_noise01
from tools.threed.outline import depth
from tools.threed.props import along, plot_ground, plot_of
from tools.threed.render import Model
from tools.threed.sites import Site, main
from tools.threed.solids import add_spheroid
from tools.threed.square_diff import View
from tools.threed.textures import cloud, foliage
from tools.threed.trees import tree

from .cattle import CATTLE_DIMS, CATTLE_PLOT, FARM, cow_farm
from .sheep import SHEEP_DIMS, SHEEP_PLOT, sheep_farm

FACTORIES_DIR = Path(__file__).resolve().parent.parent

# --- Fish pond ----------------------------------------------------------------

POND_DIMS = (3, 4)
POND_PLOT = plot_of(POND_DIMS, (90, 2.48, 1.86))    # as large as the original's
PONDS = POND_PLOT[0]
# The shore of the original, `s` towards the lower left of its screen and
# `p` towards the lower right.
SHORE = np.array((
    (1.87, -1.66), (2.0, -1.05), (2.2, -0.21), (2.36, 0.79), (2.26, 1.02),
    (1.97, 1.25), (1.55, 1.41), (1.03, 1.54), (0.61, 1.57), (0.39, 1.47),
    (-0.06, 1.6), (-0.48, 1.76), (-0.94, 1.7), (-1.39, 1.44), (-1.87, 1.34),
    (-2.34, 1.3), (-2.41, 1.17), (-2.36, 0.92), (-2.26, 0.57), (-1.87, 0.18),
    (-1.55, 0.12), (-1.16, 0.05), (-0.71, -0.14), (-0.29, -0.24), (0.39, -0.72),
    (0.66, -0.97), (0.88, -1.24), (1.32, -1.47)))
MEADOW, MEADOW_DARK = (140, 158, 74), (74, 94, 20)
REEDS, REEDS_DARK = (198, 168, 112), (112, 92, 54)
POND_WATER, POND_SKY = (142, 158, 186), (190, 196, 210)
DUCKWEED = (152, 160, 130)
BIRCH = (226, 218, 210)


def pond_shader():
    """Rough grass, darker towards the edges of the plot, a rim of dry
    reeds and the pond: the sky lies paler on its far end, duckweed
    drifts at both."""
    def mix(a, b, k):
        return np.array(a, float) * (1 - k[:, None]) \
            + np.array(b, float) * k[:, None]

    def shader(wx, wy, sx, sy):
        s, p = PONDS.local(wx, wy)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        off = depth(SHORE, s, p)
        edge = np.minimum(2.48 - np.abs(s), 1.86 - np.abs(p))
        light = np.clip(edge / 0.55, 0, 1) * (0.45 + 0.75 * cloud(s, p, 0.5))
        rgb = mix(MEADOW_DARK, MEADOW, np.clip(light, 0, 1)) \
            * (0.78 + 0.44 * n)[:, None]
        reeds = np.abs(off) < 0.02 + 0.05 * cloud(s, p, 0.12)
        rgb[reeds] = (mix(REEDS_DARK, REEDS, cloud(s, p, 0.3, 1))
                      * (0.86 + 0.28 * n)[:, None])[reeds]
        wet = (off > 0) & ~reeds
        far = np.clip(0.35 - 0.3 * s, 0, 1)
        water = mix(POND_WATER, POND_SKY, far) * (0.97 + 0.05 * n)[:, None]
        weed = np.clip(3 * cloud(s, p, 0.13, 2) - 1.9, 0, 0.6) \
            * np.clip(2 * np.abs(s + 0.1) - 2.4, 0, 1) * (0.5 + n)
        water = water * (1 - weed[:, None]) \
            + np.array(DUCKWEED, float) * weed[:, None]
        rgb[wet] = water[wet]
        return rgb, np.ones(len(wx), bool)
    return shader


def crown(model, s, p, z, r, colour, *, rise=1.0):
    """Leaves round `(s, p, z)`, `r` wide and `rise * r` up and down."""
    tree(model, PONDS, s, p, 2 * rise * r, r, colour, z=z - rise * r, foot=0.0)


def twigs(model, s, p, h, colour, *, n=11, spread=0.35):
    """A bare shrub: stems fanning out from one root, forked."""
    for k in range(n):
        a, q = 2.4 * k, spread * h * (0.3 + 0.7 * (k % 4) / 3)
        end = (s + q * math.cos(a), p + q * math.sin(a), h * (1 - 0.1 * (k % 4)))
        fork = tuple(x + (y - x) * 0.55 for x, y in zip((s, p, 0.0), end))
        for x, y, w in (((s, p, 0.0), end, 0.016),
                        (fork, (fork[0] + 0.12 * h * math.cos(a + 1.3),
                                fork[1] + 0.12 * h * math.sin(a + 1.3),
                                0.86 * h), 0.012)):
            add_beam(model, PONDS.world(*x), PONDS.world(*y), w, colour)


def fish_pond():
    """The pond in its meadow: two birches and three bushes on the bank,
    willows and bare dogwood along the near shore, islands of reeds."""
    model = Model()
    plot_ground(model, POND_PLOT, POND_DIMS, pond_shader())
    tree(model, PONDS, -0.49, -1.42, 1.18, 0.28, (108, 160, 88), bark=BIRCH)
    tree(model, PONDS, -1.87, -0.9, 1.02, 0.2, (136, 150, 58), bark=BIRCH)
    for s, p, r in ((0.32, -1.58, 0.15), (-0.27, -1.61, 0.17),
                    (0.36, -1.11, 0.17)):
        crown(model, s, p, 0.7 * r, r, (96, 116, 58))
    pink = (196, 140, 130)
    for s, p, h in ((-0.55, -0.27, 0.42), (-0.81, -0.2, 0.75), (0.34, -0.62, 0.28),
                    (-0.02, -0.36, 0.26), (-0.72, -0.08, 0.32), (-1.6, 0.22, 0.34)):
        twigs(model, s, p, h, pink)
    twigs(model, 0.16, -0.48, 0.2, (150, 120, 60))
    crown(model, 0.16, -0.48, 0.25, 0.17, (190, 160, 66), rise=0.7)
    twigs(model, -1.16, -0.08, 0.3, (150, 140, 70), spread=0.15)
    crown(model, -1.16, -0.08, 0.4, 0.1, (176, 172, 78), rise=1.5)
    crown(model, -1.6, 0.22, 0.38, 0.2, (136, 126, 70), rise=0.95)
    crown(model, -2.02, 0.32, 0.08, 0.15, (128, 118, 96), rise=0.7)
    crown(model, -0.24, -0.38, 0.13, 0.06, (92, 120, 62))
    for s, p, rs, colour in ((-0.65, 1.11, 0.22, (178, 146, 78)),
                             (-2.02, 0.9, 0.19, (150, 146, 100))):
        for d, k in ((-0.45, 0.62), (0.0, 1.0), (0.45, 0.62)):
            add_spheroid(model, PONDS, s - d * rs, p + d * rs, 0.0, rs * k, colour,
                         rise=0.4, dome=True, rings=4, n=12,
                         shader=foliage(colour))
    # A drifting log.
    log(model, along(PONDS, 1.45, 0.92, 115), 0, 0, 0.012, 0.32, 0.028,
        bark=(134, 112, 100), end=(166, 146, 126))
    return model


SITES = {
    "sheep_farm": Site("sheep_farm", SHEEP_DIMS, sheep_farm, SHEEP_PLOT,
                       shrink=True),
    "cow_farm": Site("cow_farm", CATTLE_DIMS, cow_farm, CATTLE_PLOT),
    "fish_pond": Site("fish_pond", POND_DIMS, fish_pond, POND_PLOT),
}


def square_views():
    """The cattle farm, moved off the middle of its hexes."""
    yield View("factories/cow_farm.dat/cow_farm", cow_farm, 30, 1.24,
               middle=tuple(FARM.origin))


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
