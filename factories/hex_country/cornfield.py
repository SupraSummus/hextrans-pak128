"""The cornfield: ripe corn cut along one side, the harvester filling the
trailer on the stubble, a verge with markers and a rail fence.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.factory_kit import fence
from tools.threed.hex_synth import hash_noise01
from tools.threed.outline import distance
from tools.threed.plot import limb
from tools.threed.props import (
    along, old_pine, plot_ground, rect, ring_solid, shade, tractor,
    turned_frame, wheel)
from tools.threed.render import GLASS, Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import add_block, add_frustum
from tools.threed.textures import cloud

from .rows import cells, crop

DIMS = (3, 3)
HALF = 1.86
FIELD = turned_frame(DIMS, 120)
PLOT = FIELD, HALF, HALF

STANDING = -1.82, 1.5, -1.84, 0.46      # what is still to cut
STUBBLE, STRAW, SOIL = (152, 128, 88), (188, 172, 118), (98, 68, 44)
PATH = (134, 100, 80)
VERGE, TUFT = (84, 108, 34), (152, 170, 96)
RED, GRAIN = (214, 44, 18), (238, 176, 92)
HUB = (176, 178, 184)


def stubble(wx, wy, sx, sy):
    """Stubble in the lines of the harvester, darker where the corn has
    just stood, a path inside the fence and grass along the edges."""
    s, p = FIELD.local(wx, wy)
    n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
    wob = 0.05 * (cloud(s, p, 0.12) - 0.5)

    def lay(rgb, colour, k):
        k = np.clip(k, 0, 1)[:, None]
        return rgb * (1 - k) + np.array(colour, float) * k
    rgb = np.repeat(np.array(STUBBLE, float)[None], len(s), 0)
    rgb = lay(rgb, STRAW, 2.6 * cloud(s * 0.25, p, 0.045, 1) - 1.3)
    rgb = lay(rgb, SOIL, 0.8 * cloud(s, p, 0.3, 2) - 0.35)
    s0, s1, p0, p1 = STANDING
    edge = distance(((s0, p1), (s1, p1), (s1, p0)), s, p)
    rgb = lay(rgb, SOIL, 0.85 - edge / 0.16)
    rgb = lay(rgb, PATH, (np.maximum(s - 1.6, p - 1.63) + wob) / 0.04)
    grass = np.minimum(HALF - np.abs(s), HALF - p) + wob < 0.13
    rgb[grass] = np.where((n[grass] > 0.8)[:, None], TUFT, VERGE)
    return np.clip(rgb * (0.86 + 0.28 * n)[:, None], 0, 255), \
        np.ones(len(s), bool)


def ripe(fr):
    """Pale straw, dotted with the shadow between the stalks."""
    straw, gold, dark = (np.array(c, float) for c in
                         ((214, 199, 134), (196, 175, 104), (128, 100, 58)))

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        n = cells(s / 0.03 + 80, p / 0.03 + 90)
        k = np.clip(2 * cloud(s * 0.3, p, 0.12) - 0.5, 0, 1)[:, None]
        rgb = straw * k + gold * (1 - k)
        t, q = s / 0.078 + 40, (p + wz) / 0.078 + 40
        gap = (t % 1.0 < 0.4) & (q % 1.0 < 0.4) & (cells(t, q) < 0.6)
        rgb = np.where((gap | (wz < 0.07 * n))[:, None], dark, rgb)
        return np.clip(rgb * (0.94 + 0.12 * n)[:, None], 0, 255), \
            np.ones(len(s), bool)
    shader.wants_z = True
    return shader


def harvester(model, s, p):
    """The combine, its reel towards `+s`, unloading to `+p`."""
    f = along(FIELD, s, p)
    dark, steel = (60, 58, 62), (96, 40, 30)
    for q in (-0.105, 0.105):
        wheel(model, f, 0.1, q, 0.075, HUB, w=0.05)
        wheel(model, f, -0.2, q, 0.05, HUB)
    ring_solid(model, f, rect(-0.28, 0.12, -0.09, 0.09), 0.08,
               rect(-0.32, 0.08, -0.1, 0.1), 0.25, RED)
    ring_solid(model, f, rect(-0.27, 0.02, -0.1, 0.1), 0.25,
               rect(-0.22, -0.02, -0.07, 0.07), 0.3, shade(RED, 0.86))
    ring_solid(model, f, rect(0.05, 0.19, -0.075, 0.075), 0.14,
               rect(0.05, 0.17, -0.07, 0.07), 0.27, (84, 150, 190),
               material=GLASS)
    add_block(model, f, 0.03, 0.2, -0.085, 0.085, 0.27, 0.295, (240, 236, 224))
    limb(model, f, [(0.12, 0, 0.13), (0.27, 0, 0.05)], 0.07, RED)
    ring_solid(model, f, rect(0.25, 0.37, -0.17, 0.17), 0.012,
               rect(0.23, 0.29, -0.17, 0.17), 0.09, RED)
    for k in range(5):
        t = 2 * math.pi * k / 5
        ds, dz = 0.045 * math.cos(t), 0.045 * math.sin(t)
        limb(model, f, [(0.35 + ds, -0.16, 0.075 + dz),
                        (0.35 + ds, 0.16, 0.075 + dz)], 0.011, shade(RED, 1.2))
    add_block(model, f, -0.24, -0.16, -0.05, 0.05, 0.3, 0.33, dark)
    limb(model, f, [(-0.14, 0.06, 0.24), (-0.18, 0.24, 0.33),
                    (-0.23, 0.38, 0.33), (-0.25, 0.42, 0.29)], 0.034,
         (224, 96, 62))
    # The grain it lets fall.
    add_frustum(model, f, -0.26, 0.43, 0.05, 0.02, 0.15, 0.28, GRAIN, n=7,
                side_shader=speckle_shader(GRAIN))
    add_block(model, f, 0.18, 0.2, -0.1, -0.06, 0.12, 0.3, steel)


def trailer(model, s, p):
    f, wood = along(FIELD, s, p), (156, 88, 62)
    for ds in (-0.1, 0.09):
        for q in (-0.075, 0.075):
            wheel(model, f, ds, q, 0.042, HUB)
    ring_solid(model, f, rect(-0.15, 0.14, -0.08, 0.08), 0.06,
               rect(-0.17, 0.16, -0.1, 0.1), 0.14, wood)
    ring_solid(model, f, rect(-0.155, 0.145, -0.085, 0.085), 0.141,
               rect(-0.05, 0.05, -0.02, 0.02), 0.2, GRAIN,
               side_shader=speckle_shader(GRAIN))
    limb(model, f, [(0.14, 0, 0.06), (0.26, 0, 0.06)], 0.018, (50, 48, 48))


def marker(model, s, p):
    """A yellow diamond on a white post."""
    pole, face = (214, 214, 210), (255, 244, 120)
    limb(model, FIELD, [(s, p, 0.0), (s, p, 0.17)], 0.016, pole)
    for z0, r0, z1, r1 in ((0.16, 0.0, 0.2, 0.036), (0.2, 0.036, 0.24, 0.0)):
        add_frustum(model, FIELD, s, p, r0, r1, z0, z1, face, n=8)


def crow(model, s, p, a):
    f, black = along(FIELD, s, p, a), (22, 20, 24)
    limb(model, f, [(-0.03, 0, 0.012), (0.01, 0, 0.028), (0.03, 0, 0.034)],
         0.016, black)


def cornfield():
    model = Model()
    plot_ground(model, PLOT, DIMS, stubble)
    crop(model, FIELD, *STANDING, 0.14, ripe(FIELD), row=0.115, gap=0.0,
         top=0.9, ragged=0.13, seed=1)
    harvester(model, -0.42, 0.7)
    trailer(model, -0.68, 1.13)
    tractor(model, FIELD, -0.29, 1.13, (22, 146, 26), HUB)
    fence(model, [(FIELD.world(1.68, a, 0)[:2], FIELD.world(1.68, b, 0)[:2])
                  for a, b in ((-1.83, 0.78), (1.06, 1.79))], (104, 92, 92),
          h=0.11, post_every=0.25)
    for s in (1.5, 0.46, -0.6, -1.6):
        marker(model, s, 1.79)
    old_pine(model, FIELD, 1.27, 1.5, 0.74, a=135)
    for s, p, a in ((0.17, 1.02, 20), (0.42, 1.48, 100), (0.57, 1.44, -30)):
        crow(model, s, p, a)
    return model
