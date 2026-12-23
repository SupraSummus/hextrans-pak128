"""3D models of pak128's sheep farm, cattle yard and fish pond for the
hex grid.

The two farms stand on a fenced rectangular plot along the long diagonal
of their rhombus; a tile the plot does not reach stays empty.
The sheep farm is `Dims=3,3`: the farmhouse at the back of the plot,
sheep on the pasture in front of it.  The cattle yard is `Dims=5,5`: two
barrel-roofed cow sheds and a thatched farmhouse at the back, the pen
and the lorry yard at the front.  The fish pond is `Dims=3,4`, on the
plot of its original.

    python3 -m factories.hex_livestock.scene
    python3 -m factories.hex_livestock.scene --preview sheet.png
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np

from tools.threed.building_kit import (
    SQRT3, STOREY, Palette, add_beam, centre_frame, gabled_block, hall,
    plot_corners, vault, wall_quad)
from tools.threed.city import tree
from tools.threed.factory_kit import (
    cylinder, fence, fence_round, fenced_plot, log, lorry, open_shed, tractor,
    windows_band)
from tools.threed.hex_synth import hash_noise01
from tools.threed.props import along, plot_ground, plot_of, shade
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.solids import (
    Frame, add_block, add_frustum, add_spheroid)
from tools.threed.textures import cloud, foliage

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


def offshore(s, p):
    """Distance from the shore, negative on the land."""
    near = np.full(len(s), np.inf)
    inside = np.zeros(len(s), bool)
    for (s0, p0), (s1, p1) in zip(SHORE, np.roll(SHORE, -1, axis=0)):
        ds, dp = s1 - s0, p1 - p0
        t = np.clip(((s - s0) * ds + (p - p0) * dp) / (ds * ds + dp * dp), 0, 1)
        near = np.minimum(near, np.hypot(s - s0 - t * ds, p - p0 - t * dp))
        if dp:
            inside ^= ((p0 > p) != (p1 > p)) & (s < s0 + (p - p0) * ds / dp)
    return np.where(inside, near, -near)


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
        off = offshore(s, p)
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
        return np.clip(rgb, 0, 255), np.ones(len(wx), bool)
    return shader


def crown(model, s, p, z, r, colour, *, rise=1.0, seed=0):
    """A loose crown of clumps round `(s, p, z)`, `r` wide and `rise * r`
    up and down."""
    rng = random.Random(seed)
    add_spheroid(model, PONDS, s, p, z, 0.8 * r, colour, rise=rise, rings=6,
                 n=9, shader=foliage(colour))
    for k in range(9):
        a, h = 2.4 * k, 0.16 * (k - 4.5)
        d = 0.62 * r * math.sqrt(1 - h * h)
        c = shade(colour, rng.uniform(0.86, 1.1) + 0.05 * h)
        add_spheroid(model, PONDS, s + d * math.cos(a), p + d * math.sin(a),
                     z + h * rise * r, 0.42 * r, c, rings=5, n=7,
                     shader=foliage(c))


def birch(model, s, p, h, r, colour):
    add_frustum(model, PONDS, s, p, 0.026, 0.016, 0.0, 0.5 * h,
                (226, 218, 210), n=7,
                side_shader=speckle_shader((226, 218, 210)))
    crown(model, s, p, 0.6 * h, r, colour, rise=0.44 * h / r, seed=1)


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
    birch(model, -0.49, -1.42, 1.18, 0.28, (108, 160, 88))
    birch(model, -1.87, -0.9, 1.02, 0.2, (136, 150, 58))
    for s, p, r in ((0.32, -1.58, 0.15), (-0.27, -1.61, 0.17),
                    (0.36, -1.11, 0.17)):
        crown(model, s, p, 0.7 * r, r, (96, 116, 58), seed=r)
    pink = (196, 140, 130)
    for s, p, h in ((-0.55, -0.27, 0.42), (-0.81, -0.2, 0.75), (0.34, -0.62, 0.28),
                    (-0.02, -0.36, 0.26), (-0.72, -0.08, 0.32), (-1.6, 0.22, 0.34)):
        twigs(model, s, p, h, pink)
    twigs(model, 0.16, -0.48, 0.2, (150, 120, 60))
    crown(model, 0.16, -0.48, 0.25, 0.17, (190, 160, 66), rise=0.7, seed=4)
    twigs(model, -1.16, -0.08, 0.3, (150, 140, 70), spread=0.15)
    crown(model, -1.16, -0.08, 0.4, 0.1, (176, 172, 78), rise=1.5, seed=5)
    crown(model, -1.6, 0.22, 0.38, 0.2, (136, 126, 70), rise=0.95, seed=6)
    crown(model, -2.02, 0.32, 0.08, 0.15, (128, 118, 96), rise=0.7, seed=7)
    crown(model, -0.24, -0.38, 0.13, 0.06, (92, 120, 62), seed=8)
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
    "sheep_farm": Site("sheep_farm", SHEEP_DIMS, sheep_farm,
                       (SHEEP, *SHEEP_PLOT)),
    "cow_farm": Site("cow_farm", COW_DIMS, cow_farm, (COWS, *COW_PLOT)),
    "fish_pond": Site("fish_pond", POND_DIMS, fish_pond, POND_PLOT),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
