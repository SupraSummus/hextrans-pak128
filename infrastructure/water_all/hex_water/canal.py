"""The canal stops: a cabin on a boardwalk along the far bank, benches
and a sign or goods along the near one.

A bank and what stands on it are built in a frame whose `s` runs along
the way.
"""
from __future__ import annotations

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.props import along, shade
from tools.threed.render import LIT
from tools.threed.solids import Frame, add_block, add_face, add_solid
from tools.threed.special_colours import PLAYER
from tools.threed.textures import _cells
from tools.threed.through_stop import Reach, slab, spaced

OWNER, WHITE, SUN = PLAYER[0], (236, 236, 236), (255, 249, 13)
DARK, POST = (18, 18, 20), (191, 96, 0)
IN, OUT, Z = 0.455, 0.62, 0.02
MID = (IN + OUT) / 2


def boards(fr: Frame):
    """Grey setts, light and dark."""
    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        n = _cells(s / 0.022, p / 0.022)
        base = np.where((n < 0.3)[:, None], (118, 122, 112),
                        np.where((n < 0.8)[:, None], (164, 168, 156),
                                 (222, 228, 218)))
        return base.astype(float), np.ones(len(wx), bool)
    return shader


def bank(model, fr: Frame, reach: Reach, side):
    """Boards low over the water, an orange pile's end under their edge."""
    slab(model, fr, reach, *sorted((side * IN, side * OUT)), Z,
         (164, 168, 156), top_shader=boards(fr), side_color=(120, 120, 112))
    s = side * (IN - 0.006)
    for p in spaced(reach, 0.31):
        add_block(model, fr, s - 0.012, s + 0.012, p - 0.018, p + 0.018,
                  -0.012, Z - 0.008, POST)


def stop(under, house, over, fr, reach, look, *, goods):
    # On either bank `s` runs with the way and `p` out, away from it.
    far, near = along(fr, -MID, 0.0, 90), along(fr, MID, 0.0, -90)
    end = reach.at(1)           # of the way, the one farther from the camera
    bank(under, fr, reach, -1)
    bank(over, fr, reach, 1)
    cabin(under, far, end)
    if goods:
        tank(over, near, -0.42 * end)
        for s in (0.05, -0.22):
            crate(over, near, -s * end)
        return
    for s in (-0.24, 0.24):
        seat(over, near, s)
    mailbox(over, near, -0.02 * end)
    sign(over, near, -0.4 * end)


def cabin(model, f: Frame, end):
    """The owner's corrugated cabin, its windows to the water and the
    door in them nearest to `end` of `s`, 1 or -1."""
    a, b = sorted((-0.42 * end, 0.3 * end))
    w, h = 0.06, 0.19
    z0, z1 = Z, Z + h
    add_block(model, f, a, b, -w, w, z0, z1, OWNER[5])
    add_block(model, f, a - 0.006, b + 0.006, -w - 0.006, w + 0.006, z1,
              z1 + 0.012, (128, 128, 128),
              side_color=OWNER[5])
    n = 18
    for k in range(n):              # ribs, every other one in the shade
        s = a + (b - a) * (k + 0.5) / n
        step = OWNER[(4, 5, 6, 3)[k % 4]]
        for q in (-w - 0.004, w):
            add_block(model, f, s - (b - a) / n / 2 * 0.98,
                      s + (b - a) / n / 2 * 0.98, q, q + 0.004, z0, z1, step)

    def opening(s, half, lo, hi, colour, out=0.012):
        add_block(model, f, s - half, s + half, -w - out, -w - 0.004,
                  Z + lo, Z + hi, colour)
    opening(0.22 * end, 0.045, 0.0, 0.165, DARK)
    opening(0.225 * end, 0.032, 0.01, 0.155, (92, 76, 58), 0.018)
    for s in (0.04 * end, -0.22 * end):
        opening(s, 0.045, 0.06, 0.145, DARK)
        opening(s - 0.006, 0.032, 0.075, 0.135, (112, 124, 134),
                0.018)
    for s, out in ((a, -0.004), (b, 0.004)):
        add_block(model, f, *sorted((s, s + out)), -0.022, 0.022, Z + 0.06,
                  Z + 0.14, DARK)


def seat(model, f: Frame, s):
    wood = (134, 92, 20)
    add_block(model, f, s - 0.1, s + 0.1, -0.035, 0.02, Z + 0.035, Z + 0.05,
              (116, 72, 26))
    add_block(model, f, s - 0.1, s + 0.1, 0.02, 0.032, Z + 0.05, Z + 0.105,
              wood)
    for q in (-0.08, 0.08):
        add_block(model, f, s + q - 0.008, s + q + 0.008, -0.03, 0.03, Z,
                  Z + 0.036, (40, 40, 40))


def mailbox(model, f: Frame, s):
    """The owner's round-topped box."""
    w, d = 0.05, 0.045
    add_block(model, f, s - w, s + w, -d, d, Z, Z + 0.14, OWNER[3],
              side_color=OWNER[3])
    lid = [(s - w, -d), (s + w, -d), (s + w, d), (s - w, d)]
    top = [(s - w * 0.6, -d * 0.6), (s + w * 0.6, -d * 0.6),
           (s + w * 0.6, d * 0.6), (s - w * 0.6, d * 0.6)]
    add_solid(model, [f.world(*q, Z + 0.14) for q in lid],
              [f.world(*q, Z + 0.17) for q in top], OWNER[5])
    add_block(model, f, s - 0.03, s + 0.03, -d - 0.004, -d, Z + 0.1, Z + 0.125,
              DARK)


def sign(model, f: Frame, s):
    """Two boards of the owner's on one post, towards the water."""
    top = Z + 0.5
    add_block(model, f, s - 0.014, s + 0.014, -0.014, 0.014, Z, top,
              (176, 164, 152))
    for z, ink, marks in (
            (top - 0.13, WHITE, ((0.035, 0.075), (0.06, 0.035),
                                 (0.085, 0.075), (0.11, 0.035))),
            (top - 0.29, SUN, ((0.045, 0.04), (0.045, 0.065), (0.075, 0.03),
                               (0.075, 0.08), (0.1, 0.055)))):
        add_block(model, f, s - 0.008, s + 0.008, -0.155, -0.014, z, z + 0.12,
                  OWNER[3])
        for q in (-0.013, 0.008):
            for dp, dz in marks:
                add_block(model, f, s + q, s + q + 0.005, -0.027 - dp,
                          0.001 - dp, z + dz - 0.011, z + dz + 0.011, ink,
                          material=LIT)


def tank(model, f: Frame, s):
    """A white tank lying on the boards."""
    r, half = 0.062, 0.15
    ring = [(q, Z + z) for q, z in
            ((-r, 0.0), (r, 0.0), (r, 0.075), (r * 0.55, 0.118),
             (-r * 0.55, 0.118), (-r, 0.075))]
    add_solid(model, [f.world(s - half, q, z) for q, z in ring],
              [f.world(s + half, q, z) for q, z in ring], (228, 220, 220))
    add_face(model, [f.world(s - half, *ring[k]) for k in (0, 1, 2, 5)],
             (228, 220, 220), outward=f.world(s, 0.0, Z))
    add_face(model, [f.world(s - half, *ring[k]) for k in (5, 2, 3, 4)],
             (228, 220, 220), outward=f.world(s, 0.0, Z))


def crate(model, f: Frame, s):
    add_block(model, f, s - 0.052, s + 0.052, -0.052, 0.052, Z, Z + 0.1,
              (198, 100, 24), side_color=(168, 80, 14))
    for ds in (-0.03, 0.03):
        add_beam(model, f.world(s + ds, -0.056, Z), f.world(s + ds, -0.056,
                                                            Z + 0.1), 0.01,
                 shade((168, 80, 14), 0.7))
