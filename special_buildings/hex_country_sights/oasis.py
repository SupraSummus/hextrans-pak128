"""sh_oasis_seasons: a pool that ripples in a rim of sand, boulders and
three palms round it.  Its winter is frozen over."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.props import along, plot_of, shade
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.sights import rock
from tools.threed.solids import add_face, add_frustum
from tools.threed.textures import cloud, weathered, yard

from .drawn import area, drawn

DIMS = (2, 2)
PLOT = plot_of(DIMS, (120, 1.24, 1.24))
PHASES, FRAME_MS = 6, 110

SHORE = [(-0.17, -1.22), (-0.54, -0.85), (-0.81, -0.54), (-0.85, -0.35),
         (-1.03, -0.17), (-1.03, 0.08), (-0.77, 0.4), (-0.5, 0.43),
         (-0.5, 0.62), (-0.66, 0.95), (-0.47, 1.13), (-0.3, 1.2),
         (-0.11, 1.2), (0.15, 1.16), (0.36, 0.94), (0.44, 0.67), (0.65, 0.42),
         (0.84, 0.09), (0.83, -0.29), (0.65, -0.55), (0.48, -0.89),
         (0.46, -1.06), (0.33, -1.16), (0.07, -1.18)]
POOL = [(-0.52, -0.76), (-0.64, -0.64), (-0.69, -0.47), (-0.64, -0.33),
        (-0.61, -0.18), (-0.51, -0.05), (-0.33, 0.04), (-0.2, 0.11),
        (-0.16, 0.24), (-0.2, 0.38), (-0.24, 0.53), (-0.13, 0.67),
        (0.04, 0.68), (0.22, 0.65), (0.37, 0.48), (0.4, 0.36), (0.47, 0.16),
        (0.54, 0.04), (0.5, -0.16), (0.48, -0.35), (0.39, -0.48),
        (0.2, -0.57), (0.09, -0.71), (-0.12, -0.7), (-0.23, -0.66),
        (-0.36, -0.67)]
STONE = (232, 204, 150)
REED = (52, 112, 40)


def grown(ring, by):
    """The polygon `ring` moved `by` away from its middle."""
    cs, cp = np.mean(ring, axis=0)
    out = []
    for s, p in ring:
        k = 1 + by / math.dist((s, p), (cs, cp))
        out.append((cs + (s - cs) * k, cp + (p - cp) * k))
    return out


def ripples(fr, phase):
    """Low waves that cross the pool once a cycle."""
    base = np.array((104, 158, 196), float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        way = s * 0.8 - p * 0.6 + 0.12 * cloud(s, p, 0.2)
        wave = np.sin(2 * math.pi * (way / 0.15 - phase / PHASES))
        k = 0.97 + 0.07 * cloud(s, p, 0.4, 1) + 0.05 * wave
        k = np.where(wave * cloud(s, p, 0.12, 2) > 0.72, k * 1.12, k)
        return np.clip(base * k[:, None], 0, 255), np.ones(len(wx), bool)
    return shader


def palm(model, fr, s, p, h, r, leaf, *, turn=0.0):
    """A bare trunk under five fronds that arch out and droop, a rib and
    leaflets hanging on both sides of it."""
    trunk = (176, 140, 82)
    lean = fr.world(s + 0.02, p, h)
    for k in range(6):
        a, b = k / 6, (k + 1) / 6
        add_frustum(model, fr, s + 0.02 * a, p, 0.018 - 0.005 * a,
                    0.015 - 0.005 * a, h * a, h * b,
                    shade(trunk, 0.9 if k % 2 else 1.08), n=6)
    top = np.array(lean)
    for k in range(5):
        a = turn + 2 * math.pi * k / 5
        out = np.array((math.cos(a), math.sin(a), 0.0))
        side = np.array((-out[1], out[0], 0.0))
        rib = [top + out * r * t + np.array((0, 0, r * (1.5 * t - 1.6 * t * t)))
               for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
        wide = [r * w for w in (0.03, 0.15, 0.2, 0.18, 0.03)]
        for i in range(4):
            for d in (-1, 1):
                def edge(j):
                    return rib[j] + side * d * wide[j] \
                        - np.array((0, 0, 0.55 * wide[j]))
                tone = shade(leaf, (1.12, 0.92)[(i + (d > 0)) % 2])
                add_face(model, [rib[i], rib[i + 1], edge(i + 1), edge(i)],
                         tone, outward=top - np.array((0, 0, 5.0)),
                         shader=speckle_shader(tone))


def tuft(model, fr, s, p, r, colour=REED):
    """A clump of blades."""
    for k in range(18):
        a = 2.4 * k
        q = r * (0.35 + 0.6 * (k % 3) / 2)
        f = along(fr, s + 0.4 * q * math.cos(a), p + 0.4 * q * math.sin(a),
                  math.degrees(a))
        tone = shade(colour, 0.75 + 0.2 * (k % 3))
        add_face(model, [f.world(0, -0.2 * r, 0), f.world(0, 0.2 * r, 0),
                         f.world(q, 0, r * (1.1 - 0.25 * (k % 3)))], tone)


def boulders(model, fr, spots):
    for k, (s, p, r, h) in enumerate(spots):
        rock(model, fr, s, p, r, h, shade(STONE, (1.0, 0.86, 1.08)[k % 3]),
             a=67 * k)


def oasis(phase, frozen=False):
    model = Model()
    fr = PLOT[0]
    sand = weathered((190, 168, 76), (160, 138, 56), size=0.07, share=0.45)
    wet = yard(fr, (196, 178, 108), blotch=0.2)

    def grit(wx, wy, sx, sy):
        return sand(wx, wy, sx, sy, np.zeros(len(wx)))
    # In winter the ice melts the snow back to a thin rim of sand.
    if frozen:
        layers = ((area(SHORE, ragged=0.03),
                   yard(fr, (234, 236, 242), blotch=0.05)),
                  (area(grown(POOL, 0.04)), grit),
                  (area(POOL), yard(fr, (206, 212, 224), blotch=0.1)))
    else:
        layers = ((area(SHORE, ragged=0.03), grit),
                  (area(grown(POOL, 0.06)), wet),
                  (area(POOL), ripples(fr, phase)))
    drawn(model, PLOT, DIMS, *layers, swept=frozen)
    olive, fresh = (124, 162, 82), (122, 200, 56)
    sway = 0.03 * math.sin(2 * math.pi * phase / PHASES)
    palm(model, fr, -0.92, 0.23, 0.56, 0.31, olive, turn=0.5 + sway)
    palm(model, fr, -0.46, 0.61, 0.83, 0.36, olive, turn=1.1 + sway)
    palm(model, fr, -0.12, -1.16, 0.69, 0.24, fresh, turn=0.2 + sway)
    boulders(model, fr, (
        (-0.72, 0.03, 0.14, 0.11), (-0.6, 0.18, 0.13, 0.1),
        (-0.48, 0.28, 0.08, 0.06),
        (0.8, 0.3, 0.1, 0.12), (0.92, 0.42, 0.14, 0.15), (1.02, 0.6, 0.09, 0.1),
        (0.72, -0.98, 0.12, 0.09), (0.82, -0.8, 0.14, 0.13),
        (0.9, -0.62, 0.13, 0.11),
        (-0.74, -1.0, 0.1, 0.07), (-0.7, -0.86, 0.07, 0.05)))
    for s, p, r in ((-0.36, 0.77, 0.09), (-0.05, 0.84, 0.12),
                    (-0.76, -0.1, 0.07), (-0.6, 0.02, 0.08), (-0.5, 0.17, 0.08),
                    (-0.38, 0.27, 0.06), (0.99, 0.4, 0.09), (0.95, 0.24, 0.07),
                    (0.86, -0.88, 0.07), (0.95, -0.72, 0.07),
                    (0.66, -1.13, 0.08), (-0.84, -1.06, 0.07)):
        tuft(model, fr, s, p, r, (60, 176, 50) if p > 0.7 else REED)
    return model


def frozen_oasis(phase):
    return oasis(0, frozen=True)
