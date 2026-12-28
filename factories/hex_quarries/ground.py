"""What the quarries share: ground that is dug out, its colours, and what
stands on the bottom of a pit."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.hex_synth import hash_noise01
from tools.threed.plot import limb
from tools.threed.props import along, rect, ring_solid, shade, terrain
from tools.threed.render import GLASS, GROUND, Model
from tools.threed.solids import add_block, add_face
from tools.threed.textures import cloud


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def grain(sx, sy, seed=0):
    return hash_noise01((sx + 91 * seed).astype(np.uint32),
                        (sy + 37 * seed).astype(np.uint32))


def lay(rgb, colour, k):
    """`colour` over `rgb` by the share `k`, 0 to 1."""
    k = np.clip(k, 0, 1)[:, None]
    return rgb * (1 - k) + np.array(colour, float) * k


PAINT = 0.01                    # a point of the painted ground, world units


def painted(plot, height, paint):
    """The shader of the ground `height(s, p)` that looks up what `paint`,
    a shader too, says of every point of the plot: a pit has thousands of
    faces, and asking `paint` for each would be slow."""
    fr, hs, hp = plot
    i, j = (k.ravel() for k in np.indices(
        (round(2 * hs / PAINT) + 1, round(2 * hp / PAINT) + 1)))
    # Off the round numbers, where a colour ends and rounding would choose.
    s, p = (i + 1e-4) * PAINT - hs, (j + 3e-5) * PAINT - hp
    wx, wy = (np.array(fr.origin)[:, None] + np.outer(fr.u, s)
              + np.outer(fr.v, p))
    rgb, keep = paint(wx, wy, i, j, height(s, p))
    shape = i.max() + 1, j.max() + 1
    rgb, keep = rgb.reshape(*shape, 3), keep.reshape(shape)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        at = tuple(np.clip((x + half) / PAINT + 0.5, 0, n - 1).astype(int)
                   for x, half, n in zip((s, p), (hs, hp), shape))
        return rgb[at], keep[at]
    return shader


def land(model, plot, height, paint, step=0.07):
    """The whole ground of `plot` as the surface `height(s, p)`, a
    function of arrays, and round it the engine's own, which hides the
    pit from who looks in from the side (`Site.dug`)."""
    fr, hs, hp = plot
    ns, np_ = round(2 * hs / step), round(2 * hp / step)
    s, p = np.meshgrid(np.linspace(-hs, hs, ns + 1),
                       np.linspace(-hp, hp, np_ + 1), indexing="ij")
    z = height(s.ravel(), p.ravel())
    table = {(round(a, 6), round(b, 6)): float(c)
             for a, b, c in zip(s.ravel(), p.ravel(), z)}
    terrain(model, fr, lambda a, b: table[round(a, 6), round(b, 6)],
            -hs, hs, -hp, hp, ns, np_, painted(plot, height, paint), whole=True)
    if z.min() >= 0:
        return
    around(model, fr, rect(-hs, hs, -hp, hp))


def around(model, fr, ring):
    """The engine's ground round the rectangle `ring` of plan corners, for
    a model that reaches below it."""
    (s0, p0), (s1, p1) = ring[0], ring[2]
    # A little lower than the real one, where it shades nothing.
    low, far = -0.1, 3.0
    S0, S1, P0, P1 = s0 - far, s1 + far, p0 - far, p1 + far
    for a in ((s1, S1, P0, P1), (S0, s0, P0, P1), (s0, s1, p1, P1),
              (s0, s1, P0, p0)):
        add_face(model, [fr.world(*q, low) for q in rect(*a)], (0, 0, 0),
                 GROUND, outward=fr.world(0, 0, -9))
    for a, b in zip(ring, ring[1:] + ring[:1]):
        add_face(model, [fr.world(*a, low), fr.world(*b, low),
                         fr.world(*b, 0), fr.world(*a, 0)], (0, 0, 0),
                 GROUND, outward=fr.world(0, 0, low / 2))


def place(model, fr, s, p, z, draw, *, a=0.0, size=1.0):
    """What `draw(model, frame)` builds round the origin of a frame at
    `(s, p)`, turned `a` degrees, lifted to `z` and scaled by `size`."""
    part = Model()
    f = along(fr, s, p, a)
    draw(part, f)
    x0, y0 = f.origin
    first = len(model.verts)
    model.verts += [(x0 + size * (x - x0), y0 + size * (y - y0), z + size * h)
                    for x, y, h in part.verts]
    model.quads += [(*(first + i for i in q[:4]), *q[4:]) for q in part.quads]


def dozer(model, f, colour=(236, 222, 30), glass=(20, 130, 150)):
    """A bulldozer, its blade towards `+s`."""
    for q in (-0.07, 0.07):
        ring_solid(model, f, rect(-0.12, 0.08, q - 0.022, q + 0.022), 0.0,
                   rect(-0.1, 0.06, q - 0.022, q + 0.022), 0.06, (34, 36, 50))
    add_block(model, f, -0.12, 0.09, -0.05, 0.05, 0.03, 0.12, colour)
    ring_solid(model, f, rect(-0.11, 0.02, -0.055, 0.055), 0.12,
               rect(-0.1, 0.0, -0.05, 0.05), 0.165, glass, material=GLASS)
    add_block(model, f, -0.12, 0.015, -0.062, 0.062, 0.165, 0.18, colour)
    for q in (-0.05, 0.05):
        limb(model, f, [(-0.02, q * 1.9, 0.04), (0.14, q * 1.9, 0.04)], 0.02,
             shade(colour, 0.8))
    ring_solid(model, f, rect(0.14, 0.175, -0.13, 0.13), 0.0,
               rect(0.125, 0.15, -0.13, 0.13), 0.085, colour)


def pebbles(model, fr, spots, colours=((226, 190, 140), (232, 176, 160),
                                       (96, 62, 36))):
    """Little heaps of loose stones at `spots`."""
    for k, (s, p) in enumerate(spots):
        for j in range(6):
            a = 2.4 * j + k
            r = 0.01 + 0.004 * (j % 3)
            x, y = s + 0.022 * j ** 0.6 * math.cos(a), \
                p + 0.035 * j ** 0.6 * math.sin(a)
            ring_solid(model, fr, rect(x - r, x + r, y - r, y + r), 0.0,
                       rect(x - r / 2, x + r / 2, y - r / 2, y + r / 2),
                       0.022, colours[(j + k) % len(colours)])


def blotches(s, p):
    """Fine and coarse noise, -0.5 to 0.5."""
    return 0.6 * cloud(s, p, 0.09, 3) + 0.4 * cloud(s, p, 0.3, 4) - 0.5
