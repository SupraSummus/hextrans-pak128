"""The timber dock: a heap of logs under a yellow gantry that reaches
over the water, sawn boards behind it and an orange crane."""
from __future__ import annotations

import math
import random

from tools.threed.plot import Look, limb
from tools.threed.props import lifted, shade
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.textures import weathered

from .quay import IRON, Shore, quay, slewing_crane

YELLOW, ORANGE = (246, 236, 20), (226, 156, 34)
BARK, CUT = (148, 146, 126), (170, 126, 84)
RAILS = (104, 98, 128)
S, P0, P1, H = 0.21, -0.88, 0.31, 0.44      # the gantry
LEG = -0.61


def dock(model, fr: Frame, shore: Shore, look: Look):
    quay(model, fr, shore, look, (138, 132, 134), wall=0.2, blotch=0.12)

    def on_quay(m):
        logs(m, fr, look)
        boards(m, fr, look)
        gantry(m, fr, look)
        slewing_crane(m, fr, 0.56, 0.42, 0.24, 0.52, ORANGE,
                      (0.1, 0.38, 0.95), mast=(150, 86, 20))
    lifted(model, shore.step, on_quay)


def log(model, fr: Frame, s0, s1, p, z, r, look: Look, tone):
    bark = shade(BARK, tone)
    ring = [(p + r * math.cos(math.pi * k / 3 + 0.5),
             z + r * math.sin(math.pi * k / 3 + 0.5)) for k in range(6)]
    axis = fr.world((s0 + s1) / 2, p, z)
    for k, (a, y0) in enumerate(ring):
        b, y1 = ring[(k + 1) % 6]
        up = (y0 + y1) / 2 - z
        add_face(model, [fr.world(s0, a, y0), fr.world(s1, a, y0),
                         fr.world(s1, b, y1), fr.world(s0, b, y1)],
                 look.roof(bark) if up > r * 0.7 else bark, outward=axis)
    for s in (s0, s1):
        for k in (0, 2):
            add_face(model, [fr.world(s, *ring[0]), fr.world(s, *ring[k + 1]),
                             fr.world(s, *ring[k + 2]),
                             fr.world(s, *ring[min(k + 3, 5)])],
                     shade(CUT, tone), outward=axis)


def logs(model, fr: Frame, look: Look):
    """Three heaps end to end, each three layers high in the middle."""
    rng = random.Random(4)
    r = 0.036
    for a, b in ((-0.59, -0.25), (-0.21, 0.15), (0.19, 0.58)):
        for row in range(3):
            n = 9 - 2 * row
            for k in range(n):
                p = -0.2 + (k - (n - 1) / 2) * 2 * r * 1.06
                z = r + row * r * 1.72
                log(model, fr, a + rng.uniform(-0.015, 0.01),
                    b + rng.uniform(-0.01, 0.015), p, z, r, look,
                    rng.uniform(0.82, 1.12))


def boards(model, fr: Frame, look: Look):
    for s0, s1, p0, p1, h in ((-0.6, -0.1, 0.42, 0.55, 0.09),
                              (-0.08, 0.42, 0.4, 0.53, 0.15)):
        for k in range(round(h / 0.03)):
            z = 0.03 * k
            add_block(model, fr, s0, s1, p0, p1, z, z + 0.02, (154, 142, 108))
            add_block(model, fr, s0 + 0.01, s1 - 0.01, p0 + 0.01, p1 - 0.01,
                      z + 0.02, z + 0.03, RAILS)
        add_block(model, fr, s0, s1, p0 + 0.01, p0 + 0.09, h, h + 0.02,
                  look.roof(ORANGE), side_color=ORANGE,
                  top_shader=None if look.snow else
                  weathered(ORANGE, (170, 84, 20), size=0.08, share=0.5))


def gantry(model, fr: Frame, look: Look):
    """The gantry on two rails along the quay, a trolley on top."""
    w = 0.045
    dark = shade(YELLOW, 0.72)

    def girder(a, b, z):
        """A hollow box girder: four chords and a web."""
        ds, dp = (w / 2, 0.0) if a[0] == b[0] else (0.0, w / 2)
        for sign in (-1, 1):
            for y in (z, z + 0.05):
                limb(model, fr, [(a[0] + sign * ds, a[1] + sign * dp, y),
                                 (b[0] + sign * ds, b[1] + sign * dp, y)],
                     0.019, look.roof(YELLOW) if y > z else YELLOW)
        limb(model, fr, [(*a, z + 0.025), (*b, z + 0.025)], 0.03, dark)
    for s in (-S, S):
        girder((s, P0), (s, P1), H - 0.03)
        for p in (LEG, P1 - 0.02):
            for q in (-0.016, 0.016):
                limb(model, fr, [(s + q, p, 0.02), (s + q, p, H)], 0.02,
                     YELLOW)
            limb(model, fr, [(s, p, 0.02), (s, p, H)], 0.024, dark)
    for p in (P0, LEG, P1):
        girder((-S, p), (S, p), H - 0.03)
    for p in (LEG, P1 - 0.02):
        limb(model, fr, [(-S, p, 0.035), (S, p, 0.035)], 0.03, YELLOW)
        limb(model, fr, [(-0.6, p, 0.004), (0.6, p, 0.004)], 0.02, RAILS)
        add_block(model, fr, -0.08, 0.06, p - 0.035, p + 0.035, 0.05, 0.11,
                  YELLOW, side_color=dark)
        for s in (-S - 0.05, S + 0.05):
            add_block(model, fr, s - 0.035, s + 0.035, p - 0.02, p + 0.02,
                      0.004, 0.04, (150, 142, 30))
    # The trolley, its hoist and grab.
    for p in (-0.24, -0.08):
        limb(model, fr, [(-S, p, H + 0.02), (S, p, H + 0.02)], 0.022, YELLOW)
    add_block(model, fr, -0.1, 0.1, -0.23, -0.09, H + 0.02, H + 0.08,
              look.roof(YELLOW), side_color=dark)
    add_block(model, fr, -0.05, 0.03, -0.2, -0.13, H + 0.08, H + 0.11,
              look.roof(YELLOW), side_color=dark)
    add_block(model, fr, -0.06, 0.06, -0.21, -0.11, H - 0.06, H - 0.01,
              (142, 34, 40))
    for s in (-0.05, 0.05):
        limb(model, fr, [(s, -0.16, H - 0.05), (s, -0.16, 0.24)], 0.008, IRON)
