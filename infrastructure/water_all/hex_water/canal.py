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
IN, OUT, Z = 0.468, 0.625, 0.016
MID = (IN + OUT) / 2
COPING = 0.34           # half of `canal_020` with its walls


def water_side(reach: Reach):
    """Where the boards begin: on the hexes at the narrow canal, so that
    they reach over the water of the wide one."""
    return COPING if reach.on_hex else IN


def boards(fr: Frame):
    """Setts about a pixel wide, from grey to nearly white."""
    tones = np.array([(110, 116, 100), (146, 152, 134), (172, 178, 162),
                      (198, 206, 188), (234, 240, 228)], float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        n = _cells(s / 0.0155, p / 0.0155)
        return tones[(n * 4.99).astype(int)], np.ones(len(wx), bool)
    return shader


def bank(model, fr: Frame, reach: Reach, side):
    """Boards low over the water, an orange pile's end under their edge."""
    edge = water_side(reach)
    slab(model, fr, reach, *sorted((side * edge, side * (edge + OUT - IN))), Z,
         (164, 168, 156), top_shader=boards(fr), side_color=(120, 120, 112))
    s = side * (edge - 0.006)
    for p in spaced(reach, 0.31):
        add_block(model, fr, s - 0.012, s + 0.012, p - 0.018, p + 0.018,
                  -0.028, Z - 0.004, POST)


def stop(under, house, over, fr, reach, look, *, goods):
    # On either bank `s` runs with the way and `p` out, away from it.
    mid = water_side(reach) + MID - IN
    far, near = along(fr, -mid, 0.0, 90), along(fr, mid, 0.0, -90)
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
    a, b = sorted((-0.37 * end, 0.36 * end))
    w, h = 0.05, 0.18
    z0, z1 = Z, Z + h
    add_block(model, f, a, b, -w, w, z0, z1, OWNER[5])
    add_block(model, f, a - 0.006, b + 0.006, -w - 0.006, w + 0.006, z1,
              z1 + 0.012, (128, 128, 128),
              side_color=OWNER[5])
    n = 18
    for k in range(n):              # ribs, every other one in the shade
        s = a + (b - a) * (k + 0.5) / n
        step = OWNER[(5, 6, 7, 4)[k % 4]]
        for q in (-w - 0.004, w):
            add_block(model, f, s - (b - a) / n / 2 * 0.98,
                      s + (b - a) / n / 2 * 0.98, q, q + 0.004, z0, z1, step)

    def opening(s, half, lo, hi, colour, out=0.012):
        add_block(model, f, s - half, s + half, -w - out, -w - 0.004,
                  Z + lo, Z + hi, colour)
    opening(0.27 * end, 0.045, 0.0, 0.165, DARK)
    opening(0.275 * end, 0.032, 0.01, 0.155, (92, 76, 58), 0.018)
    for s in (0.09 * end, -0.17 * end):
        opening(s, 0.045, 0.06, 0.145, DARK)
        opening(s - 0.006, 0.032, 0.075, 0.135, (112, 124, 134),
                0.018)
    for s, out in ((a, -0.004), (b, 0.004)):
        add_block(model, f, *sorted((s, s + out)), -0.022, 0.022, Z + 0.06,
                  Z + 0.14, DARK)


def seat(model, f: Frame, s):
    wood = (134, 92, 20)
    add_block(model, f, s - 0.085, s + 0.085, -0.03, 0.02, Z + 0.028, Z + 0.04,
              (116, 72, 26))
    add_block(model, f, s - 0.085, s + 0.085, 0.02, 0.032, Z + 0.04, Z + 0.085,
              wood)
    for q in (-0.065, 0.065):
        add_block(model, f, s + q - 0.008, s + q + 0.008, -0.03, 0.03, Z,
                  Z + 0.029, (40, 40, 40))


def mailbox(model, f: Frame, s):
    """The owner's round-topped box."""
    w, d = 0.04, 0.036
    add_block(model, f, s - w, s + w, -d, d, Z, Z + 0.12, OWNER[3],
              side_color=OWNER[3])
    lid = [(s - w, -d), (s + w, -d), (s + w, d), (s - w, d)]
    top = [(s - w * 0.6, -d * 0.6), (s + w * 0.6, -d * 0.6),
           (s + w * 0.6, d * 0.6), (s - w * 0.6, d * 0.6)]
    add_solid(model, [f.world(*q, Z + 0.12) for q in lid],
              [f.world(*q, Z + 0.145) for q in top], OWNER[5])
    add_block(model, f, s - 0.03, s + 0.03, -d - 0.004, -d, Z + 0.08, Z + 0.1,
              DARK)


def sign(model, f: Frame, s):
    """Two boards of the owner's on one post, towards the water."""
    top = Z + 0.5
    add_block(model, f, s - 0.014, s + 0.014, -0.014, 0.014, Z, top,
              (176, 164, 152))
    for z, ink, marks in (
            (top - 0.115, WHITE, ((0.035, 0.075), (0.06, 0.035),
                                 (0.085, 0.075), (0.11, 0.035))),
            (top - 0.255, SUN, ((0.045, 0.04), (0.045, 0.065), (0.075, 0.03),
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
    r, half = 0.052, 0.145
    ring = [(q, Z + z) for q, z in
            ((-r, 0.0), (r, 0.0), (r, 0.062), (r * 0.55, 0.098),
             (-r * 0.55, 0.098), (-r, 0.062))]
    add_solid(model, [f.world(s - half, q, z) for q, z in ring],
              [f.world(s + half, q, z) for q, z in ring], (228, 220, 220))
    add_face(model, [f.world(s - half, *ring[k]) for k in (0, 1, 2, 5)],
             (228, 220, 220), outward=f.world(s, 0.0, Z))
    add_face(model, [f.world(s - half, *ring[k]) for k in (5, 2, 3, 4)],
             (228, 220, 220), outward=f.world(s, 0.0, Z))


def crate(model, f: Frame, s):
    add_block(model, f, s - 0.042, s + 0.042, -0.042, 0.042, Z, Z + 0.08,
              (198, 100, 24), side_color=(168, 80, 14))
    for ds in (-0.022, 0.022):
        add_beam(model, f.world(s + ds, -0.046, Z),
                 f.world(s + ds, -0.046, Z + 0.075), 0.01,
                 shade((168, 80, 14), 0.7))
