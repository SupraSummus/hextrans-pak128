"""3D models of pak128's grain mill and supermarket for the hex grid.

Each stands on a fenced rectangular plot, as the refinery does
(`factories/hex_oil`); a tile the plot does not reach stays empty.
The grain mill is `Dims=1,3`, a column of three hexes running N-S: its
plot is the strip down the middle of the column, the silos at the
back, the mill house in the middle and the flour store at the front.
The supermarket is `Dims=4,4`: the store on the back half of the
largest rectangle along the long diagonal, its car park on the front
half.

    python3 -m factories.hex_food.scene
    python3 -m factories.hex_food.scene --preview sheet.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from infrastructure.road_stops.hex_parking.scene import ERAS, car, lamp
from tools.threed.building import tile_centre
from tools.threed.building_kit import (
    SQRT3, STOREY, Palette, centre_frame, facade, wall_quad)
from tools.threed.factory_kit import (
    bake_factories, chimney, cylinder, fenced_plot, lorry, preview_factories,
    windows_band)
from tools.threed.hex_synth import hash_noise01
from tools.threed.render import Model
from tools.threed.shaders import ground_shader, speckle_shader
from tools.threed.solids import Frame, add_block, add_frustum

FACTORIES_DIR = Path(__file__).resolve().parent.parent

PAVING = (150, 146, 138)
ASPHALT = (92, 92, 96)
HEDGE = (58, 100, 50)


# --- Grain mill ---------------------------------------------------------------

MILL_DIMS = (1, 3)
MILL = centre_frame(MILL_DIMS)
# The column runs S; its strip between the hexes' notches is 1 wide.
COLUMN = Frame((0.0, -1.0), origin=tile_centre(0, 1))
MILL_PLOT = (1.5 * SQRT3, 0.5)
MILL_BRICK = Palette(wall=(140, 118, 100), trim=(206, 196, 178),
                     roof=(96, 94, 96), glass=(56, 66, 84))
SILO = (204, 202, 194)


def flat_top(model, fr, s0, s1, p0, p1, top, pal):
    add_block(model, fr, s0, s1, p0, p1, 0.0, top, pal.wall,
              side_shader=speckle_shader(pal.wall))
    add_block(model, fr, s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015,
              top, top + 0.035, pal.trim)
    add_block(model, fr, s0 + 0.02, s1 - 0.02, p0 + 0.02, p1 - 0.02,
              top + 0.01, top + 0.03, pal.roof)


def grain_mill() -> tuple[Model, tuple]:
    model = Model()
    fenced_plot(model, COLUMN, *MILL_PLOT, ground_shader(PAVING), MILL_DIMS,
                (70, 70, 72))
    # The plot's strip, in the mill's frame: |s/2 + p √3/2| < 0.46.
    # Silo bin at the back: two rows of round silos under a gallery.
    bs, bp = -1.45, 0.84
    for ds, dp in ((-0.2, -0.12), (0.2, -0.12), (-0.2, 0.22), (0.2, 0.22)):
        cylinder(model, MILL, bs + ds - 0.1 * dp, bp + dp - 0.4 * ds, 0.15,
                 0.0, 1.55, SILO)
    add_block(model, MILL, bs - 0.3, bs + 0.3, bp - 0.25, bp + 0.08, 1.55,
              1.72, SILO, side_shader=speckle_shader(SILO))
    # Two stacks of the boiler house behind the silos.
    chimney(model, MILL, -2.1, 1.0, 1.7, r0=0.07, r1=0.05)
    mouth = chimney(model, MILL, -1.7, 1.2, 1.7, r0=0.07, r1=0.05)
    # Mill house: five storeys, stepped down the column in two blocks.
    top = 5 * STOREY
    for cs, cp in ((-0.15, 0.09), (0.3, -0.17)):
        s0, s1, p0, p1 = cs - 0.36, cs + 0.36, cp - 0.24, cp + 0.24
        flat_top(model, MILL, s0, s1, p0, p1, top, MILL_BRICK)
        facade(model, MILL, (s1, p0), (s1, p1), (-1, 0), MILL_BRICK,
               storeys=5, bays=2)
        facade(model, MILL, (s0, p0), (s1, p0), (0, 1), MILL_BRICK,
               storeys=5, bays=3)
    add_block(model, MILL, -0.3, 0.0, 0.0, 0.2, top + 0.03, top + 0.2,
              MILL_BRICK.wall, side_shader=speckle_shader(MILL_BRICK.wall))
    # Gallery from the silos to the mill house.
    add_block(model, MILL, -1.25, -0.5, 0.42, 0.56, 0.95, 1.05, SILO,
              side_shader=speckle_shader(SILO))
    # Flour store at the front: a low block, a loading dock, a lorry.
    fs, fp = 1.3, -0.72
    flat_top(model, MILL, fs - 0.3, fs + 0.3, fp - 0.2, fp + 0.2,
             1.5 * STOREY, MILL_BRICK)
    facade(model, MILL, (fs + 0.3, fp - 0.2), (fs + 0.3, fp + 0.2), (-1, 0),
           MILL_BRICK, storeys=1, bays=2, door=True)
    lorry(model, COLUMN, 2.1, 0.0, cab=(200, 196, 186), box=(236, 232, 214),
          length=0.4)
    return model, mouth


# --- Supermarket --------------------------------------------------------------

MARKET_DIMS = (4, 4)
MARKET = centre_frame(MARKET_DIMS)
MARKET_PLOT = (3.5, SQRT3)
STORE = Palette(wall=(222, 220, 212), trim=(48, 82, 160),
                roof=(150, 152, 150), glass=(70, 100, 170))
TOWER_ROOF = (176, 82, 60)
SHOP_FRONT = 0.0


def car_park_shader():
    """Asphalt with white bays across `s` in two rows, a drive between
    them, and paving along the shop front."""
    base, paving = np.array(ASPHALT, float), np.array(PAVING, float)

    def shader(wx, wy, sx, sy):
        s, p = MARKET.local(wx, wy)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        rgb = base * (0.92 + 0.14 * n)[:, None]
        walk = s < SHOP_FRONT + 0.35
        rgb[walk] = paving * (0.92 + 0.12 * n[walk])[:, None]
        rows = ((np.abs(s - 1.15) < 0.32) | (np.abs(s - 2.65) < 0.32)) \
            & (np.abs(p) < 1.45)
        bay = rows & (np.abs((p / 0.24) % 1.0 - 0.5) > 0.46)
        rgb[bay] = (226, 226, 220)
        return rgb, np.ones(len(wx), bool)

    return shader


def tower(model, s, p, top):
    """Entrance tower: a square block above the roof, banded, under a
    shallow pyramid."""
    w = 0.22
    add_block(model, MARKET, s - w, s + w, p - w, p + w, 0.0, top, STORE.wall,
              side_shader=speckle_shader(STORE.wall))
    for z in (top * 0.55, top * 0.8):
        add_block(model, MARKET, s - w - 0.01, s + w + 0.01, p - w - 0.01,
                  p + w + 0.01, z, z + 0.05, STORE.trim)
    add_frustum(model, MARKET, s, p, w * 1.45, 0.0, top, top + 0.16,
                TOWER_ROOF, n=4, top_shader=None)


def supermarket() -> tuple[Model, None]:
    model = Model()
    fenced_plot(model, MARKET, *MARKET_PLOT, car_park_shader(), MARKET_DIMS,
                (90, 96, 100))
    # The store: one storey and a half under a flat roof with plant on
    # it, a glass front behind a canopy, towers at the corners.
    s0, s1, w = -3.2, SHOP_FRONT, 1.5
    top = 2 * STOREY
    add_block(model, MARKET, s0, s1, -w, w, 0.0, top, STORE.wall,
              side_shader=speckle_shader(STORE.wall))
    add_block(model, MARKET, s0 - 0.02, s1 + 0.02, -w - 0.02, w + 0.02, top,
              top + 0.05, STORE.trim)
    add_block(model, MARKET, s0 + 0.03, s1 - 0.03, -w + 0.03, w - 0.03,
              top + 0.01, top + 0.06, STORE.roof,
              top_shader=speckle_shader(STORE.roof))
    for s in (-2.6, -1.8, -1.0):
        for p in (-0.7, 0.4):
            add_block(model, MARKET, s - 0.12, s + 0.12, p - 0.09, p + 0.09,
                      top + 0.06, top + 0.13, (214, 216, 218))
    wall_quad(model, MARKET, (s1, -0.95), (s1, 0.95), 0.0, top - 0.08, 0.008,
              STORE.glass, (-1, 0))
    wall_quad(model, MARKET, (s1, -1.1), (s1, 1.1), top - 0.08, top + 0.05,
              0.012, STORE.trim, (-1, 0))
    add_block(model, MARKET, s1, s1 + 0.25, -1.0, 1.0, 0.2, 0.23,
              STORE.trim)
    windows_band(model, MARKET, (s0, -w), (s1, -w), (0, 1), 0.12, top - 0.1,
                 8, STORE.glass)
    for p in (-w + 0.05, w - 0.05):
        tower(model, s1 - 0.05, p, top + 0.32)
    # Hedge along the front, lamps and cars on the car park.
    add_block(model, MARKET, s1 + 0.38, s1 + 0.46, -1.45, -0.25, 0.0, 0.07,
              HEDGE, side_shader=speckle_shader(HEDGE))
    add_block(model, MARKET, s1 + 0.38, s1 + 0.46, 0.25, 1.45, 0.0, 0.07,
              HEDGE, side_shader=speckle_shader(HEDGE))
    for s in (1.9, 3.35):
        for p in (-1.1, 0.0, 1.1):
            lamp(model, MARKET, s, p, "back")
    era = ERAS[-1]
    for k, (s, bay) in enumerate(((1.15, -5), (1.15, -2), (1.15, -1),
                                  (1.15, 3), (2.65, -4), (2.65, 0),
                                  (2.65, 1), (2.65, 4))):
        car(model, MARKET, s, (bay + 0.5) * 0.24, era.car,
            era.colours[k % len(era.colours)], "back")
    lorry(model, MARKET, -2.0, -w - 0.2, cab=(40, 80, 160),
          box=(236, 236, 232))
    return model, None


# name: (stem, dims, build[, plot])
FACTORIES = {
    "grain_mill": ("grain_mill", MILL_DIMS, grain_mill, (COLUMN, *MILL_PLOT)),
    "supermarket": ("supermarket", MARKET_DIMS, supermarket,
                    (MARKET, *MARKET_PLOT)),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write each one on grass here instead of baking")
    a = ap.parse_args()
    if a.preview:
        preview_factories(FACTORIES, a.preview)
    else:
        bake_factories(FACTORIES, FACTORIES_DIR)
