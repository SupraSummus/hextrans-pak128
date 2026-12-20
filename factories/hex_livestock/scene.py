"""3D models of pak128's sheep farm, cattle yard and fish pond for the
hex grid.

Each stands on a fenced rectangular plot along the long diagonal of
its rhombus, as the refinery does (`factories/hex_oil`); a tile the
plot does not reach stays empty.  The sheep farm is `Dims=3,3`: the
farmhouse at the back of the plot, sheep on the pasture in front of
it.  The cattle yard is `Dims=5,5`: two barrel-roofed cow sheds and a
thatched farmhouse at the back, the pen and the lorry yard at the
front.  The fish pond is `Dims=3,4`: one long pond behind a dike, a
hut and a jetty at its back end.

    python3 -m factories.hex_livestock.scene
    python3 -m factories.hex_livestock.scene --preview sheet.png
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np

from tools.threed.building_kit import (
    SQRT3, STOREY, Palette, centre_frame, gabled_block, hall, plot_corners,
    vault, wall_quad)
from tools.threed.city import tree
from tools.threed.factory_kit import (
    bake_factories, cylinder, fence, fence_round, fenced_plot, lorry,
    open_shed, preview_factories, tractor, windows_band)
from tools.threed.hex_synth import hash_noise01
from tools.threed.render import Model
from tools.threed.solids import Frame, add_block, add_spheroid

FACTORIES_DIR = Path(__file__).resolve().parent.parent

PASTURE = (104, 140, 64)
DIRT = (140, 122, 94)
GRAVEL = (146, 140, 128)
MUD = (110, 96, 72)
WATER = (64, 104, 132)
WOOD = (104, 74, 50)
TREE = (70, 118, 50)


def zone_shader(fr: Frame, base, zones=(), discs=(), grain=0.16):
    """Ground of colour `base` with per-pixel grain, painted over with
    `zones`, `(s0, s1, p0, p1, colour)` rectangles of `fr`, then
    `discs`, `(s, p, radius, colour)` with a ragged rim."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        s, p = fr.local(wx, wy)
        k = (1 - grain / 2 + grain * n)[:, None]
        rgb = base * k
        for s0, s1, p0, p1, colour in zones:
            m = (s > s0) & (s < s1) & (p > p0) & (p < p1)
            rgb[m] = np.array(colour, float) * k[m]
        for cs, cp, r, colour in discs:
            m = np.hypot(s - cs, p - cp) < r * (0.9 + 0.2 * n)
            rgb[m] = np.array(colour, float) * k[m]
        return rgb, np.ones(len(wx), bool)

    return shader


def scatter(rng, n, s0, s1, p0, p1, keep=lambda s, p: True, gap=0.14):
    """`n` points in the rectangle, `keep` true and at least `gap`
    apart, for animals on a pasture."""
    out = []
    while len(out) < n:
        s, p = rng.uniform(s0, s1), rng.uniform(p0, p1)
        if keep(s, p) and all(math.dist((s, p), q) > gap for q in out):
            out.append((s, p))
    return out


def heading(fr: Frame, s, p, a) -> Frame:
    """Frame at `(s, p)` of `fr`, turned `a` from it."""
    u = (math.cos(a) * fr.u[0] + math.sin(a) * fr.v[0],
         math.cos(a) * fr.u[1] + math.sin(a) * fr.v[1])
    return Frame(u, origin=fr.world(s, p, 0.0)[:2])


# --- Sheep farm ---------------------------------------------------------------

SHEEP_DIMS = (3, 3)
SHEEP = centre_frame(SHEEP_DIMS)
SHEEP_PLOT = (2.0, SQRT3)
BRICK_HOUSE = Palette(wall=(160, 82, 62), trim=(230, 220, 200),
                      roof=(92, 90, 94), glass=(56, 66, 84))
SHED = Palette(wall=(150, 150, 150), trim=(170, 170, 172),
               roof=(176, 178, 180))
FLEECE = (232, 228, 214)
POND = (0.75, -1.0, 0.4)


def sheep(model, fr: Frame, s, p, a):
    f = heading(fr, s, p, a)
    add_spheroid(model, f, 0.0, 0.0, 0.05, 0.05, FLEECE, rise=0.7, rings=4,
                 n=8)
    add_block(model, f, 0.04, 0.075, -0.014, 0.014, 0.04, 0.07, (50, 46, 44))


def sheep_farm() -> tuple[Model, None]:
    model = Model()
    ps, pp, pr = POND
    fenced_plot(model, SHEEP, *SHEEP_PLOT, zone_shader(SHEEP, PASTURE, zones=[
        (-1.95, -0.9, -1.7, 1.7, DIRT)], discs=[
        (-0.2, 0.3, 0.35, (122, 150, 70)), (1.2, 0.8, 0.45, (92, 130, 58)),
        (ps, pp, pr + 0.06, MUD), (ps, pp, pr, WATER)]), SHEEP_DIMS, WOOD)
    fence(model, [(SHEEP.world(-0.85, -1.67, 0)[:2],
                   SHEEP.world(-0.85, 0.5, 0)[:2]),
                  (SHEEP.world(-0.85, 0.85, 0)[:2],
                   SHEEP.world(-0.85, 1.67, 0)[:2])], WOOD)
    # Long low farmhouse across the back of the plot.
    house = Frame(SHEEP.v, origin=SHEEP.world(-1.45, 0.0, 0.0)[:2])
    gabled_block(model, house, -1.0, 0.75, 0.27, 1, BRICK_HOUSE, pitch=0.2,
                 door=True, stepped=False, bays=6)
    cylinder(model, SHEEP, -1.6, 1.3, 0.12, 0.0, 0.5, (196, 198, 198),
             roof="dome", n=14)
    # Open machine shed and the tractor in the yard.
    shed = Frame(SHEEP.u, origin=SHEEP.world(-1.4, -1.25, 0.0)[:2])
    open_shed(model, shed, -0.3, 0.3, 0.2, 0.2, SHED, posts=3)
    tractor(model, SHEEP, -1.05, -0.65)
    for s, p in ((1.55, -1.3), (1.0, -1.45), (-0.3, 1.45)):
        tree(model, SHEEP, s, p, 0.6, TREE, False)
    rng = random.Random(1)
    flock = scatter(rng, 20, -0.6, 1.8, -1.5, 1.5, lambda s, p: (
        math.dist((s, p), (ps, pp)) > pr + 0.12
        and math.dist((s, p), (1.55, -1.3)) > 0.25
        and math.dist((s, p), (1.0, -1.45)) > 0.25))
    for s, p in flock:
        sheep(model, SHEEP, s, p, rng.uniform(0, 2 * math.pi))
    return model, None


# --- Cattle yard --------------------------------------------------------------

COW_DIMS = (5, 5)
COWS = centre_frame(COW_DIMS)
COW_PLOT = (3.5, 1.5 * SQRT3)
BARN = Palette(wall=(226, 226, 220), trim=(200, 200, 196),
               roof=(128, 128, 130), glass=(60, 90, 170))
THATCH = Palette(wall=(232, 226, 206), trim=(84, 58, 40),
                 roof=(196, 168, 86), glass=(56, 66, 84))
RAIL = (214, 176, 70)
BARN_DOOR = (120, 74, 44)
COW_COATS = ((40, 38, 38), (236, 234, 228), (128, 82, 50))
PEN = (1.95, -1.3, 1.35, 1.1)     # centre s, p and half extents


def cow(model, fr: Frame, s, p, a, coat):
    f = heading(fr, s, p, a)
    for ds in (-0.055, 0.055):
        for dp in (-0.025, 0.025):
            add_block(model, f, ds - 0.01, ds + 0.01, dp - 0.01, dp + 0.01,
                      0.0, 0.05, (60, 54, 50))
    add_block(model, f, -0.08, 0.08, -0.035, 0.035, 0.045, 0.11, coat,
              side_color=tuple(int(c * 0.85) for c in coat))
    add_block(model, f, 0.08, 0.12, -0.022, 0.022, 0.07, 0.115,
              (60, 54, 50))


def barn(model, fr: Frame, s0, s1, w):
    """A cow shed under a barrel roof, windows down the side the camera
    sees and a door at each end."""
    eave = 1.1 * STOREY
    hall(model, fr, s0, s1, vault(w, eave, 0.3), BARN)
    windows_band(model, fr, (s0, -w), (s1, -w), (0, 1), 0.1, eave - 0.05,
                 max(4, round((s1 - s0) / 0.3)), BARN.glass)
    wall_quad(model, fr, (s1, -0.16), (s1, 0.16), 0.0, 0.22, 0.008,
              BARN_DOOR, (-1, 0))


def cow_farm() -> tuple[Model, None]:
    model = Model()
    cs, cp, hs, hp = PEN
    fenced_plot(model, COWS, *COW_PLOT, zone_shader(COWS, PASTURE, zones=[
        (-3.45, 0.6, -0.05, 2.55, GRAVEL), (0.6, 3.45, 0.1, 2.55, GRAVEL),
        (cs - hs, cs + hs, cp - hp, cp + hp, MUD)], discs=[
        (cs, cp, 0.6, (120, 118, 74)), (-1.8, -1.2, 0.6, (120, 150, 70))]),
        COW_DIMS, WOOD)
    # Two cow sheds side by side at the back.
    barn(model, Frame(COWS.u, origin=COWS.world(0, 0.55, 0)[:2]), -3.0, 0.4,
         0.48)
    barn(model, Frame(COWS.u, origin=COWS.world(0, 1.85, 0)[:2]), -2.6, 0.5,
         0.45)
    cylinder(model, COWS, 0.95, 1.2, 0.17, 0.0, 0.85, (196, 198, 198),
             roof="dome", n=16)
    # Thatched, timber-framed farmhouse at the back left.
    house = Frame(COWS.u, origin=COWS.world(-2.2, -1.5, 0)[:2])
    gabled_block(model, house, -0.5, 0.5, 0.3, 1, THATCH, pitch=0.32,
                 door=True, stepped=False, bays=3)
    for t in (-0.25, 0.0, 0.25):
        add_block(model, house, t - 0.012, t + 0.012, -0.305, -0.3, 0.0,
                  STOREY, THATCH.trim)
    add_block(model, house, -0.3, -0.22, 0.05, 0.13, 0.3, 0.65,
              (150, 80, 60))
    for s, p in ((-2.9, -0.9), (-1.2, -1.95), (-0.6, -1.6)):
        tree(model, COWS, s, p, 0.65, TREE, False)
    # The pen, a hay rack in it and the herd.
    pen = Frame(COWS.u, origin=COWS.world(cs, cp, 0)[:2])
    fence_round(model, plot_corners(pen, hs, hp), RAIL)
    open_shed(model, pen, -0.3, 0.3, 0.12, 0.16, Palette(
        wall=WOOD, trim=WOOD, roof=(70, 110, 60)), posts=3)
    add_block(model, pen, -0.27, 0.27, -0.08, 0.08, 0.0, 0.09, (200, 176, 96))
    rng = random.Random(2)
    herd = scatter(rng, 14, -hs + 0.15, hs - 0.15, -hp + 0.15, hp - 0.15,
                   lambda s, p: abs(s) > 0.45 or abs(p) > 0.3, gap=0.22)
    for k, (s, p) in enumerate(herd):
        cow(model, pen, s, p, rng.uniform(0, 2 * math.pi),
            COW_COATS[k % len(COW_COATS)])
    # Lorries in the yard: milk and cattle.
    lorry(model, COWS, 1.9, 0.8, cab=(110, 60, 150), box=(226, 228, 232),
          length=0.44)
    lorry(model, COWS, 2.4, 1.8, cab=(60, 70, 160), box=(180, 150, 100),
          length=0.44)
    return model, None


# --- Fish pond ----------------------------------------------------------------

POND_DIMS = (3, 4)
PONDS = centre_frame(POND_DIMS)
POND_PLOT = (2.75, 0.75 * SQRT3)
WATER_RECT = (-1.85, 2.35, -0.92, 0.92)
HUT = Palette(wall=(150, 110, 70), trim=(110, 80, 52), roof=(90, 70, 60),
              glass=(56, 66, 84), plinth=(120, 110, 96))


def pond_shader():
    """Grass on the dike, a pond with rounded corners inside it: a muddy
    rim, the water darker away from the bank, ripples."""
    grass, mud = np.array(PASTURE, float), np.array(MUD, float)
    water = np.array(WATER, float)
    s0, s1, p0, p1 = WATER_RECT
    r = 0.3

    def shader(wx, wy, sx, sy):
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        s, p = PONDS.local(wx, wy)
        # Distance inside the rounded rectangle (negative outside).
        ds = np.minimum(s - s0, s1 - s)
        dp = np.minimum(p - p0, p1 - p)
        qs, qp = np.maximum(r - ds, 0), np.maximum(r - dp, 0)
        inside = np.minimum(ds, dp)
        inside = np.where((qs > 0) & (qp > 0), r - np.hypot(qs, qp), inside)
        rgb = grass * (0.92 + 0.16 * n)[:, None]
        rim = (inside > -0.02) & (inside < 0.07)
        rgb[rim] = mud * (0.9 + 0.2 * n[rim])[:, None]
        wet = inside >= 0.07
        depth = np.clip((inside[wet] - 0.07) / 0.5, 0, 1)
        ripple = 0.95 + 0.1 * (np.sin(sy[wet] * 0.9 + sx[wet] * 0.15) > 0.7)
        rgb[wet] = water * ((1.15 - 0.25 * depth) * ripple)[:, None]
        return rgb, np.ones(len(wx), bool)

    return shader


def fish_pond() -> tuple[Model, None]:
    model = Model()
    fenced_plot(model, PONDS, *POND_PLOT, pond_shader(), POND_DIMS, WOOD)
    # Hut at the back end, a jetty out into the pond, a boat.
    hut = Frame(PONDS.v, origin=PONDS.world(-2.35, -0.55, 0)[:2])
    gabled_block(model, hut, -0.3, 0.3, 0.2, 1, HUT, pitch=0.16, door=True,
                 stepped=False, bays=2)
    add_block(model, PONDS, -2.0, -1.3, -0.62, -0.5, 0.02, 0.035, (150, 120,
                                                                    84))
    for s in (-1.7, -1.4):
        for p in (-0.62, -0.5):
            add_block(model, PONDS, s - 0.012, s + 0.012, p - 0.012,
                      p + 0.012, 0.0, 0.035, WOOD)
    boat = Frame(PONDS.u, origin=PONDS.world(-1.1, -0.25, 0)[:2])
    add_block(model, boat, -0.14, 0.14, -0.05, 0.05, 0.0, 0.035, (150, 76,
                                                                   50))
    add_block(model, boat, -0.12, 0.12, -0.035, 0.035, 0.03, 0.036,
              (80, 56, 40))
    # The outlet monk at the front end of the dike.
    add_block(model, PONDS, 2.4, 2.55, -0.08, 0.08, 0.0, 0.14, (170, 166,
                                                                 156))
    # Reeds in the corners, willows along the far bank.
    rng = random.Random(3)
    for cs, cp in ((-1.6, 0.7), (2.1, -0.7), (1.0, 0.8)):
        for _ in range(10):
            s, p = cs + rng.uniform(-0.15, 0.15), cp + rng.uniform(-0.08, 0.08)
            add_block(model, PONDS, s - 0.006, s + 0.006, p - 0.006,
                      p + 0.006, 0.0, rng.uniform(0.06, 0.11), (96, 120, 56))
    for s in (-1.2, 0.0, 1.3):
        tree(model, PONDS, s, 1.12, 0.6, TREE, False)
    return model, None


# name: (stem, dims, build[, plot])
FACTORIES = {
    "sheep_farm": ("sheep_farm", SHEEP_DIMS, sheep_farm, (SHEEP, *SHEEP_PLOT)),
    "cow_farm": ("cow_farm", COW_DIMS, cow_farm, (COWS, *COW_PLOT)),
    "fish_pond": ("fish_pond", POND_DIMS, fish_pond, (PONDS, *POND_PLOT)),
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
