"""The chicken farm: three long black-roofed houses with a feed silo
behind each, a fan turning in every front gable, and the farmer's brick
bungalow and garage by the pond."""
from __future__ import annotations

import math

from factories.hex_food_plants.parts import FR, PLOT, pond
from tools.threed.building_kit import ground
from tools.threed.laid import blocks, bricks
from tools.threed.plot import (
    gabled, gateway, lathe, limb, on_wall, plate, sashes)
from tools.threed.render import Model
from tools.threed.shaders import everywhere
from tools.threed.solids import add_block, add_spheroid
from tools.threed.special_colours import WINDOW
from tools.threed.textures import cloud, render_coat, seams, weathered, yard
from tools.threed.trees import cypress

import numpy as np

PHASES = 2

WHITEWASH = (329, 329, 329)
FOOTING = (150, 132, 126)
TARRED = (12, 22, 20)
SASH = (136, 98, 84)
FAN = (142, 116, 54)
BRICK = (204, 146, 88)
TIN = (198, 196, 196)
OLD_TIN = (112, 112, 112)
RUST = (206, 160, 156)
MEADOW = (98, 114, 46)
BARE = (92, 78, 24)
OCHRE = (150, 118, 28)
SILO = (226, 226, 230)

HOUSES = (-1.125, 0.0, 1.125)           # middle of each along `p`
FRONT, HALF, EAVE, RIDGE = 1.84, 0.445, 0.32, 0.48
POND = (-1.27, -0.7)


def meadow():
    """Rough grass, bare where it is trodden, ochre round the pond."""
    discs = [(*POND, 0.44, OCHRE), (-1.55, -0.3, 0.2, OCHRE),
             (-1.7, 0.2, 0.18, (134, 150, 60)), (-0.8, 0.1, 0.16, OCHRE)]
    zones = []
    for p in HOUSES:
        zones += [(-0.34, 0.02, p - 0.3, p + 0.4, BARE)]
        discs += [(-0.6, p + 0.1, 0.17, (116, 108, 46))]
    base = yard(FR, MEADOW, blotch=0.5, grain=0.34, zones=zones, discs=discs)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = base(wx, wy, sx, sy, wz)
        s, p = FR.local(wx, wy)
        dry = np.clip((cloud(s, p, 0.3, 4) - 0.55) * 2.0, 0, 0.6)[:, None]
        return rgb * (1 - dry) + np.array((138, 128, 50.0)) * dry, keep
    return shader


def coat():
    """Whitewash, grey where it wears off."""
    return weathered(WHITEWASH, (263, 263, 263), size=0.11, share=0.42)


def fan(model, side, wall, p, phase):
    """A cross of blades before a round hole."""
    z, r = 0.41, 0.062
    ring = [(p + r * math.cos(a), z + r * math.sin(a))
            for a in (math.pi * k / 5 for k in range(10))]
    plate(model, FR, side, wall, ring, FAN)
    for k in range(2):
        a = math.pi * (k / 2 + phase / 4 + 0.05)
        c, s = math.cos(a), math.sin(a)
        plate(model, FR, side, wall, [
            (p + r * u * c - 0.013 * v * s, z + r * u * s + 0.013 * v * c)
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], (10, 10, 10),
            off=0.01)


def hen_house(model, p, phase):
    a, b = p - HALF, p + HALF
    gabled(model, FR, 0.0, FRONT, a, b, EAVE, RIDGE, WHITEWASH, TARRED,
           coat=coat(), over=0.012,
           tiles=lambda fr, c: weathered_roof(fr))
    add_block(model, FR, -0.012, FRONT + 0.012, a - 0.012, b + 0.012, 0.0,
              0.045, FOOTING, side_shader=blocks(FR, FOOTING))
    kw = dict(glass=WINDOW, frame=SASH, bar=0.026)
    along_side = [0.11 + 0.2326 * k for k in range(8)]
    across = [p - 0.35 + 0.2326 * k for k in range(4)]
    for side, wall in (("p", a), ("back p", b)):
        sashes(model, FR, side, wall, along_side, 0.135, 0.155, 0.145, **kw)
    sashes(model, FR, "s", FRONT, across, 0.135, 0.155, 0.145, **kw)
    sashes(model, FR, "back s", 0.0, (across[0], across[3]), 0.135, 0.155,
           0.145, **kw)
    gateway(model, FR, "back s", 0.0, p, 0.24, 0.27, leaf=(120, 96, 74),
            leaves=2)
    fan(model, "s", FRONT, p, phase)
    fan(model, "back s", 0.0, p, phase)


def weathered_roof(fr):
    """Tar, a green bloom under the ridge."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = np.clip(1.5 * cloud(s, p * 0.7, 0.22) + 0.2 - 3.0 * np.abs(p),
                    0, 1)[:, None]
        rgb = np.array(TARRED, float) * (0.55 + 1.4 * k)
        return everywhere(rgb)
    return shader


def feed_silo(model, p):
    s, q = -0.15, p - 0.12
    steel = weathered(SILO, (190, 176, 176), size=0.07, share=0.3)
    lathe(model, FR, s, q, [(0.0, 0.108, SILO), (0.63, 0.108, SILO)], n=20,
          side_shader=steel)
    add_spheroid(model, FR, s, q, 0.63, 0.108, (186, 186, 192), rise=0.55,
                 dome=True)


def bungalow(model):
    s0, s1, p0, p1 = -1.58, -0.98, 0.9, 1.79
    brick = bricks(FR, BRICK)

    def tin(colour):
        def roof(fr, _):
            ribs = seams(fr, colour, pitch=0.075)
            rust = np.array(RUST, float)

            def shader(wx, wy, sx, sy, wz):
                rgb, keep = ribs(wx, wy, sx, sy, wz)
                s, p = fr.local(wx, wy)
                rgb[cloud(s, p, 0.07, 6) > 0.86] = rust
                return rgb, keep
            return shader
        return roof
    gabled(model, FR, s0, s1, p0, p1, 0.28, 0.38, BRICK, TIN, ridge_on="p",
           coat=brick, over=0.012, tiles=tin(TIN))
    # The garage leans on its left end, its door further back.
    grey = (126, 120, 116)
    gabled(model, FR, -1.54, -1.17, 0.36, p0 + 0.02, 0.28, 0.367, grey,
           OLD_TIN, ridge_on="p", coat=render_coat(FR, grey, stain=0.3),
           over=0.012, tiles=tin(OLD_TIN))
    gateway(model, FR, "s", -1.17, 0.57, 0.3, 0.25, leaf=(136, 136, 144),
            frame=(24, 24, 30))
    for k in range(1, 5):
        on_wall(model, FR, "s", -1.17, (0.57,), 0.25, 0.046 * k,
                0.046 * k + 0.008, (104, 104, 112), 0.015)
    gateway(model, FR, "s", s1, 1.0, 0.13, 0.215, leaf=(76, 66, 56))
    frame, dark = (222, 222, 226), (56, 64, 84)
    for p, glass in ((1.21, WINDOW), (1.68, dark)):     # lit by the door
        sashes(model, FR, "s", s1, (p,), 0.15, 0.1, 0.16, glass=glass,
               frame=frame)
    kw = dict(glass=dark, frame=frame)
    sashes(model, FR, "back s", s0, (1.12, 1.52), 0.15, 0.1, 0.16, **kw)
    sashes(model, FR, "back p", p1, (-1.2,), 0.22, 0.09, 0.16, **kw)
    sashes(model, FR, "back p", p1, (-1.47,), 0.14, 0.11, 0.15, **kw)
    sashes(model, FR, "p", 0.36, (-1.35,), 0.13, 0.1, 0.12, **kw)
    limb(model, FR, [(-1.33, 1.17, 0.36), (-1.33, 1.17, 0.44)], 0.03,
         (206, 206, 208))


def tuft(model, s, p, seed):
    """Blades of long grass by a wall."""
    for k in range(5):
        a = seed * 2.4 + k * 1.3
        q = (s + 0.03 * math.cos(a), p + 0.05 * math.sin(2 * a))
        limb(model, FR, [(*q, 0.0), (q[0] + 0.01, q[1] + 0.01,
                                     0.06 + 0.03 * ((seed + k) % 3))], 0.01,
             ((72, 142, 28), (54, 112, 24))[k % 2])


def chicken_farm(phase):
    model = Model()
    ground(model, PLOT, meadow())
    for p in HOUSES:
        hen_house(model, p, phase)
        feed_silo(model, p)
        for k in range(9):
            tuft(model, FRONT + 0.03, p - 0.4 + 0.1 * k, k)
        for k in range(4):
            tuft(model, 1.7 - 0.45 * k, p + HALF + 0.03, k + 3)
            tuft(model, 1.5 - 0.45 * k, p - HALF - 0.03, k + 5)
    bungalow(model)
    for k in range(7):
        tuft(model, -0.94, 1.3 + 0.06 * k, k)
        tuft(model, -1.0 - 0.09 * k, 1.82, k + 2)
    # The pond with its ducks under a lone cypress.
    pond(model, *POND, 0.34, ducks=((-0.01, -0.18), (0.03, -0.23),
                                   (0.05, -0.16), (0.11, -0.1),
                                   (0.25, -0.12)))
    cypress(model, FR, -0.93, -0.38, 0.46, r=0.07, colour=(58, 104, 50))
    return model
