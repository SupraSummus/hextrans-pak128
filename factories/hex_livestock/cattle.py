"""The cattle farm: two long sheds under barrel roofs, a thatched house
and the pen between them.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right.  The original draws no ground but its yard, the path
and the clamp, so the engine's grass lies under the rest.  Its square of
five by five tiles is larger than the hexes; what it draws fits them,
moved a little to the back.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import ground, plot_corners
from tools.threed.factory_kit import fence
from tools.threed.hex_synth import hash_noise01
from tools.threed.outline import depth, distance, from_original
from tools.threed.plot import gateway, limb, on_wall, sashes
from tools.threed.props import (
    along, lying_tank, pitched, rect, ring_solid, shade, tractor,
    turned_frame, vaulted, wheels)
from tools.threed.render import GLASS, Model
from tools.threed.solids import add_block, add_face, add_solid
from tools.threed.textures import cloud, seams, sheeting, timbered, weathered

CATTLE_DIMS = (5, 5)
FARM = along(turned_frame(CATTLE_DIMS, 120), -0.29, 0.0)
# What of the hexes it needs level.
CATTLE_PLOT = along(FARM, 0.0, -0.27), 3.14, 2.87

RAIL = (246, 160, 32)
PLASTER, SMUDGE = (230, 226, 226), (204, 198, 198)
SHEET = (138, 133, 128)
BOARD, BRACE = (176, 98, 14), (112, 58, 8)
PANE, SILL = (16, 60, 196), (250, 250, 255)
DARK = (58, 58, 62)
THATCH = (232, 190, 20)
ASPHALT, VERGE = (124, 121, 116), (104, 116, 70)
PATH = (62, 82, 62)

YARD = ((-3.02, 0.55), (-3.05, 2.1), (-0.1, 2.1), (0.0, 1.95), (0.4, 2.05),
        (0.62, 2.42), (3.12, 2.45), (3.12, 1.86), (1.0, 1.8), (0.4, 1.16),
        (0.36, 0.66), (0.1, 0.74), (-0.1, 0.55))
TRACK = ((1.79, -2.18), (1.43, -2.06), (1.05, -2.12), (0.71, -2.2),
         (0.4, -2.21), (0.1, -2.12), (-0.11, -2.05))
# The cows, as `from_original` takes them, and which of two ways each looks.
HERD = ((-159, -4, 1), (-207, -24, 0), (-167, -22, 1), (-134, -34, 1),
        (-150, -48, 0), (-139, -68, 1), (-112, -82, 0), (-81, -53, 1),
        (-63, -69, 1), (-74, -86, 0), (-54, -98, 1), (-18, -78, 0),
        (-1, -59, 1))


def tarmac(wx, wy, sx, sy):
    """The yard and the trodden path; the engine's grass elsewhere."""
    s, p = FARM.local(wx, wy)
    n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
    off = depth(YARD, s, p) + 0.07 * (cloud(s, p, 0.18) - 0.5)
    trodden = distance(TRACK, s, p) < 0.055 + 0.03 * cloud(s, p, 0.1, 1)
    rgb = np.array(ASPHALT, float) * (
        0.93 + 0.08 * cloud(s, p, 0.5, 2) + 0.06 * n)[:, None]
    rgb[off < 0.03] = VERGE
    rgb[trodden] = np.outer(0.85 + 0.3 * n[trodden], PATH)
    return np.clip(rgb, 0, 255), (off > 0) | trodden


def leaf(model, fr, side, wall, at, w, h):
    """A boarded door with a brace across."""
    on_wall(model, fr, side, wall, [at], w, 0.0, h, BOARD, 0.01)
    for z in (0.012, h - 0.014):
        on_wall(model, fr, side, wall, [at], w, z - 0.008, z + 0.008, BRACE,
                0.014)
    for d in (-w / 2 + 0.01, w / 2 - 0.01):
        on_wall(model, fr, side, wall, [at + d], 0.016, 0.0, h, BRACE,
                0.014)
    if w > 0.15:
        out = 0.012 if side in ("s", "back p") else -0.012
        a, b = (at - w / 2, 0.01), (at + w / 2, h - 0.01)
        limb(model, fr, [(t, wall + out, z) if side in ("p", "back p")
                         else (wall + out, t, z) for t, z in (a, b)], 0.014,
             BRACE)


def shed(model, front, ajar=False):
    """A cattle shed 1.24 deep behind `s = front`."""
    back, p0, p1, eave = front - 1.24, -3.1, 0.6, 0.355
    side = along(FARM, 0, 0, 90)        # its `s` is our `p`, its `p` our `-s`
    wall = weathered(PLASTER, SMUDGE, size=0.2)
    vaulted(model, side, p0, p1, -front, -back, eave, 0.31, wall, SHEET,
            wall_colour=PLASTER, n=14,
            tiles=lambda f, c: seams(f, c, pitch=0.075))
    # Eleven windows, a door and the opening the herd uses, on both sides.
    for face, at in (("s", front), ("back s", back)):
        glazed = [-2.92 + 0.235 * k for k in (0, 1, 2, 3, *range(6, 15))]
        on_wall(model, FARM, face, at, glazed, 0.165, 0.165, 0.27, SILL)
        on_wall(model, FARM, face, at, glazed, 0.13, 0.18, 0.255, PANE, 0.01)
        on_wall(model, FARM, face, at, [g - 0.025 for g in glazed], 0.05,
                0.21, 0.255, (6, 14, 60), 0.013)
        on_wall(model, FARM, face, at, [-2.0, -1.74], 0.15, 0.0, 0.19, SILL,
                0.004)
        leaf(model, FARM, face, at, -2.0, 0.115, 0.175)
        on_wall(model, FARM, face, at, [-1.74], 0.15, 0.0, 0.17, DARK, 0.008)
    for face, at in (("back p", p1), ("p", p0)):
        on_wall(model, FARM, face, at, [front - 0.17], 0.13, 0.0, 0.18, SILL)
        leaf(model, FARM, face, at, front - 0.17, 0.09, 0.165)
        mid, w = front - 0.62, 0.62
        if ajar and face == "back p":
            on_wall(model, FARM, face, at, [mid - 0.03], w - 0.06, 0.0, 0.27,
                    DARK)
            leaf(model, FARM, face, at, mid + w / 4, w / 2, 0.27)
            for f in ("s", "back s"):       # the other one stands open
                leaf(model, FARM, f, mid - w / 2, at + 0.16, 0.3, 0.27)
        else:
            for d in (-w / 4, w / 4):
                leaf(model, FARM, face, at, mid + d, w / 2, 0.27)


def farmhouse(model):
    """Timber framed, its gables boarded, thatched."""
    s0, s1, p0, p1, eave, ridge = 1.1, 2.44, -2.93, -2.24, 0.24, 0.5
    mid = (p0 + p1) / 2
    plaster, beam = (236, 240, 250), (52, 34, 40)
    wall = timbered(FARM, plaster, beam, t=0.105, z=0.12, w=0.16)
    pitched(model, FARM, s0, s1, p0, p1, eave, ridge, wall, THATCH,
            wall_colour=plaster, over=0.07, thick=0.045,
            tiles=thatch)
    boards = sheeting(FARM, (112, 92, 92), pitch=0.05, depth=0.35)
    for s, out in ((s0 - 0.012, -1), (s1 + 0.012, 1)):
        add_face(model, [FARM.world(s, p0 - 0.02, eave - 0.01),
                         FARM.world(s, p1 + 0.02, eave - 0.01),
                         FARM.world(s, mid, ridge + 0.005)], (112, 92, 92),
                 outward=FARM.world(s - out, mid, 0.2), shader=boards)
    blue = dict(glass=(134, 168, 250), frame=(250, 252, 255))
    for face, at in (("back p", p1), ("p", p0)):
        sashes(model, FARM, face, at, (1.24, 1.5, 2.05, 2.3), 0.1, 0.1, 0.09,
               rows=1, **blue)
        gateway(model, FARM, face, at, 1.78, 0.11, 0.2, leaf=(76, 100, 96),
                frame=beam)
    for face, at in (("s", s1), ("back s", s0)):
        sashes(model, FARM, face, at, (mid - 0.2, mid + 0.18), 0.1, 0.1, 0.09,
               rows=1, **blue)
    add_block(model, FARM, 1.59, 1.7, mid - 0.055, mid + 0.055, 0.4, 0.68,
              (196, 196, 200))
    add_block(model, FARM, 1.62, 1.67, mid - 0.025, mid + 0.025, 0.68, 0.683,
              (70, 70, 74))


def thatch(fr, colour):
    base = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        low = np.clip((np.abs(p) - 0.3) / 0.12, 0, 1)
        k = 0.8 + 0.34 * n + 0.1 * cloud(s, p, 0.2) - 0.2 * low
        return np.clip(base * k[:, None], 0, 255), np.ones(len(wx), bool)
    return shader


def cow(model, s, p, a):
    """Black and white."""
    f = along(FARM, s, p, a)
    white, black = (250, 250, 250), (30, 30, 32)
    for ds in (-0.06, 0.05):
        for q in (-0.022, 0.022):
            add_block(model, f, ds - 0.009, ds + 0.009, q - 0.009, q + 0.009,
                      0.0, 0.055, white if ds < 0 else black)
    add_block(model, f, -0.075, 0.065, -0.034, 0.034, 0.05, 0.11, white)
    for a0, a1, z0 in ((-0.045, -0.005, 0.07), (0.035, 0.068, 0.06)):
        add_block(model, f, a0, a1, -0.036, 0.036, z0, 0.112, black)
    add_block(model, f, 0.065, 0.115, -0.018, 0.018, 0.075, 0.12, black)
    add_block(model, f, 0.1, 0.118, -0.016, 0.016, 0.07, 0.095, white)


def pen(model):
    def rails(*points):
        edges = [FARM.world(s, p, 0)[:2] for s, p in points]
        fence(model, list(zip(edges, edges[1:])), RAIL, h=0.12,
              post_every=0.36)
    rails((-0.13, -1.83), (2.97, -1.83), (2.97, 1.74), (1.1, 1.74),
          (0.63, 1.27), (0.64, 0.77), (0.9, 0.75))
    rails((0.63, 0.49), (0.62, -1.65), (-0.13, -1.65))
    # The herd's way from the shed behind, the gate between the two.
    for p in (-1.83, -1.65):
        rails((-1.38, p), (-1.86, p))
    rails((-1.4, 0.58), (-1.87, 0.58))
    for x, y, a in HERD:
        cow(model, *from_original(x, y), 118 if a else 152)
    # The trough under its roof.
    f = along(FARM, 1.84, -0.44, 90)
    add_block(model, f, -0.22, 0.22, -0.06, 0.06, 0.02, 0.075, (132, 140, 196),
              side_color=(250, 120, 10))
    for d in (-0.225, 0.225):
        add_block(model, f, d - 0.012, d + 0.012, -0.065, 0.065, 0.0, 0.085,
                  (232, 44, 20))
    r, z, n = 0.13, 0.21, 8
    arc = [(-r * math.cos(math.pi * k / n), z + 0.1 * math.sin(math.pi * k / n))
           for k in range(n + 1)]
    for (q0, z0), (q1, z1) in zip(arc, arc[1:]):
        add_solid(model, [f.world(d, q, y) for d, q, y in (
            (-0.24, q0, z0), (0.24, q0, z0), (0.24, q1, z1), (-0.24, q1, z1))],
            [f.world(d, q, y + 0.012) for d, q, y in (
                (-0.24, q0, z0), (0.24, q0, z0), (0.24, q1, z1),
                (-0.24, q1, z1))], (84, 114, 90))
    for d in (-0.22, 0.22):
        for q in (-r + 0.012, r - 0.012):
            limb(model, f, [(d, q, 0.0), (d, q, z + 0.02)], 0.014,
                 (60, 84, 66))
    # The slurry tanker on its rounds.
    tractor(model, FARM, 1.22, -0.2, (255, 72, 18), (226, 226, 226), a=90)
    f = along(FARM, 1.22, -0.6, 90)
    lying_tank(model, f, 0.0, 0.0, 0.12, 0.34, 0.062, (120, 158, 130))
    wheels(model, f, (-0.12,), 0.075, 0.035)
    limb(model, f, [(0.16, 0.0, 0.06), (0.27, 0.0, 0.06)], 0.016, DARK)


def milk_tanker(model, f):
    """`f` is on its middle, `s` the way it drives."""
    w, blue = 0.09, (118, 112, 220)
    wheels(model, f, (-0.27, -0.19, 0.05, 0.13, 0.31), w * 0.92, 0.032)
    add_block(model, f, -0.31, 0.2, -w * 0.7, w * 0.7, 0.05, 0.075,
              (110, 110, 116))
    lying_tank(model, f, -0.08, 0.0, 0.15, 0.46, 0.08, (255, 246, 244))
    for q in (-0.081, 0.081):
        add_block(model, f, -0.3, 0.14, q - 0.003, q + 0.003, 0.13, 0.15,
                  (70, 100, 200))
    for s in (-0.22, -0.08, 0.06):
        add_block(model, f, s - 0.02, s + 0.02, -0.02, 0.02, 0.225, 0.24,
                  (226, 226, 232))
    add_block(model, f, -0.32, -0.305, -w * 0.8, w * 0.8, 0.05, 0.09,
              (206, 90, 60))
    cab(model, f, 0.22, 0.36, w, blue, top=(196, 130, 240))


def cab(model, f, s0, s1, w, colour, *, top=None, h=0.25):
    ring_solid(model, f, rect(s0, s1, -w, w), 0.05, rect(s0, s1, -w, w), 0.14,
               colour)
    ring_solid(model, f, rect(s0, s1, -w, w), 0.14,
               rect(s0, s1 - 0.015, -w, w), 0.2, (60, 70, 100),
               side_color=(60, 70, 100), material=GLASS)
    add_block(model, f, s0, s0 + 0.06, -w * 1.01, w * 1.01, 0.14, 0.2, colour)
    ring_solid(model, f, rect(s0, s1 - 0.012, -w, w), 0.2,
               rect(s0, s1 - 0.05, -w * 0.94, w * 0.94), h, top or colour)


def cattle_truck(model, f):
    """An American bonneted tractor, its slatted trailer full."""
    w, blue = 0.09, (150, 146, 246)
    wheels(model, f, (-0.42, -0.34, 0.03, 0.11, 0.4), w * 0.92, 0.034)
    add_block(model, f, -0.48, 0.16, -w * 0.7, w * 0.7, 0.05, 0.085,
              (92, 92, 104))
    # The herd's backs, then the boards and stakes round them.
    add_block(model, f, -0.46, 0.09, -w * 0.8, w * 0.8, 0.085, 0.13,
              (120, 112, 100))
    for k in range(7):
        for q in (-0.036, 0.036):
            c = (238, 238, 238) if (k + (q > 0)) % 3 else (34, 34, 36)
            add_block(model, f, -0.45 + 0.077 * k, -0.4 + 0.077 * k,
                      q - 0.026, q + 0.026, 0.13, 0.225, c)
    for z in (0.095, 0.13, 0.165, 0.2):
        for a, b in zip(rect(-0.48, 0.11, -w, w),
                        rect(-0.48, 0.11, -w, w)[1:] + [(-0.48, -w)]):
            limb(model, f, [(*a, z), (*b, z)], 0.017, RAIL)
    for s in np.linspace(-0.48, 0.11, 6):
        for q in (-w, w):
            limb(model, f, [(s, q, 0.08), (s, q, 0.225)], 0.016,
                 shade(RAIL, 0.85))
    cab(model, f, 0.17, 0.3, w, blue)
    ring_solid(model, f, rect(0.3, 0.46, -w * 0.62, w * 0.62), 0.05,
               rect(0.3, 0.44, -w * 0.5, w * 0.5), 0.145, blue)
    for q in (-w * 0.8, w * 0.8):
        add_block(model, f, 0.34, 0.45, q - 0.018, q + 0.018, 0.05, 0.09, blue)
    add_block(model, f, 0.455, 0.475, -w * 0.9, w * 0.9, 0.03, 0.06,
              (236, 236, 246))


def clamp(model):
    """The silage under its sheet: a bank along the yard, steep on the
    side of the yard."""
    lines = ((2.02, 0.0), (2.2, 0.1), (2.5, 0.07), (2.53, 0.0))
    colours = ((140, 126, 92), (156, 146, 118), (92, 88, 74))
    s0, s1 = -3.1, -0.08
    for ((p, z), (q, y), colour) in zip(lines, lines[1:], colours):
        add_face(model, [FARM.world(s0, p, z), FARM.world(s1, p, z),
                         FARM.world(s1, q, y), FARM.world(s0, q, y)], colour,
                 outward=FARM.world(-1.5, 2.3, -1.0),
                 shader=weathered(colour, shade(colour, 0.86), size=0.3))
    for s, out in ((s0, -1), (s1, 1)):
        add_face(model, [FARM.world(s, p, z) for p, z in lines],
                 (206, 206, 160), outward=FARM.world(s - out, 2.3, 0.0))


def cow_farm():
    model = Model()
    ground(model, tarmac, CATTLE_DIMS, plot_corners(*CATTLE_PLOT))
    shed(model, -0.12)
    shed(model, -1.88, ajar=True)
    farmhouse(model)
    pen(model)
    clamp(model)
    milk_tanker(model, along(FARM, -1.07, 1.15, 180))
    cattle_truck(model, along(FARM, 2.26, 2.2))
    return model
