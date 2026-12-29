"""Aerials that turn, and the radar, which is little else."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.plot import on_wall
from tools.threed.props import along
from tools.threed.shaders import everywhere
from tools.threed.solids import Frame, add_block, add_face, add_frustum, limb
from tools.threed.textures import sheeting

from .parts import BLACK


def reflector(model, f: Frame, back, r, half, z0, z1, inner, outer, *, n=12):
    """An upright mirror, an arc of radius `r` and `half` degrees either
    way whose middle lies `back` behind the axis of `f`; it looks along
    `s`.  `inner` and `outer` are the colours of its strips by turns."""
    def at(k):
        a = math.radians(half * (2 * k / n - 1))
        return r - back - r * math.cos(a), r * math.sin(a)
    for k in range(n):
        for off, tints, eye in ((0.0, inner, -1.0), (-0.008, outer, 1.0)):
            (a, b), (c, d) = at(k), at(k + 1)
            add_face(model, [f.world(a + off, b, z0), f.world(c + off, d, z0),
                             f.world(c + off, d, z1), f.world(a + off, b, z1)],
                     tints[k % len(tints)], outward=f.world(a + eye, b, z0))
    return at(0), at(n)


def dish(model, fr: Frame, s, p, z, turn, colour):
    """A small aerial on its axis `(s, p)`, looking `turn` degrees from
    `s`, with the feed in front of it."""
    f = along(fr, s, p, turn)
    pale, dark = (tuple(int(c * k) for c in colour) for k in (1.0, 0.72))
    reflector(model, f, 0.06, 0.13, 65, z, z + 0.14, (dark,), (pale,), n=8)
    limb(model, f, [(-0.05, 0.0, z + 0.02), (0.11, 0.0, z + 0.03),
                    (0.12, 0.0, z + 0.08)], 0.014, dark)


def radar(model, fr: Frame, turn=0):
    """A hut of rusty sheet with a curved aerial on a pole."""
    s0, s1, p0, p1, top = -0.14, 0.33, -0.34, 0.26, 0.49
    skin = (240, 224, 218)
    add_block(model, fr, s0, s1, p0, p1, 0.0, top, skin,
              side_shader=sheeting(fr, skin, pitch=0.06, depth=0.14,
                                   rust=(176, 110, 90)))
    e = 0.02
    add_block(model, fr, s0 - e, s1 + e, p0 - e, p1 + e, top, top + 0.02,
              (52, 52, 54), top_shader=sheeting_top(fr))
    on_wall(model, fr, "p", p0, (0.06,), 0.2, 0.0, 0.2, (86, 48, 24))
    for side, wall, at in (("s", s1, 0.1), ("back s", s0, 0.0),
                           ("back p", p1, 0.1)):
        on_wall(model, fr, side, wall, (at,), 0.21, 0.22, 0.42,
                (120, 100, 92))
        on_wall(model, fr, side, wall, (at,), 0.18, 0.235, 0.405, (62, 40, 26),
                0.01)
    for p in (-0.02, 0.06):         # a ladder to the window
        limb(model, fr, [(s1 + 0.1, p, 0.0), (s1 + 0.01, p, 0.24)], 0.014,
             BLACK)
    for k in range(4):
        z = 0.04 + 0.05 * k
        s = s1 + 0.1 - 0.09 * z / 0.24
        limb(model, fr, [(s, -0.02, z), (s, 0.06, z)], 0.012, BLACK)
    s, p = 0.11, -0.05
    add_frustum(model, fr, s, p, 0.04, 0.035, top + 0.02, 0.9,
                (222, 206, 200), n=10, side_shader=sheeting(
                    fr, (222, 206, 200), pitch=0.05, depth=0.1,
                    rust=(150, 84, 62)))
    f = along(fr, s, p, -5 - 20 * turn)
    add_frustum(model, fr, s, p, 0.05, 0.05, 0.88, 0.95, (120, 134, 138), n=10)
    low, high, r, back = 0.77, 1.0, 0.42, 0.25
    white, red = (240, 238, 232), (226, 66, 24)
    ends = reflector(model, f, back, r, 56, low, high,
                     ((44, 44, 46), (78, 78, 80)),
                     (white, red, white, white, red), n=20)
    lattice = (176, 176, 178)       # the frame across the open side
    for z in (low, high):
        limb(model, f, [(*ends[0], z), (*ends[1], z)], 0.012, lattice)
        limb(model, f, [(-back, 0.0, z), (ends[0][0], 0.0, z)], 0.012,
             lattice)
    a, b = ends[0][1], ends[1][1]
    n = 10
    for z0, z1 in ((low, low + 0.07), (high - 0.07, high)):
        limb(model, f, [(ends[0][0], a + (b - a) * k / n, (z0, z1)[k % 2])
                        for k in range(n + 1)], 0.01, lattice)


def sheeting_top(fr: Frame):
    """Dark sheets in ribs along `s`."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.8 + 0.4 * (np.floor(p / 0.035) % 2)
        return everywhere(k[:, None] * [[62.0, 62.0, 64.0]])
    return shader
