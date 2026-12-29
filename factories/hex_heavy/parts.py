"""Parts that several of the heavy factories have."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.factory_kit import warning_lights
from tools.threed.plot import INWARD, box, lathe, plate
from tools.threed.props import along, rect, wheels
from tools.threed.shaders import everywhere
from tools.threed.solids import add_block, add_face, add_frustum, add_solid
from tools.threed.special_colours import WINDOW, shade
from tools.threed.textures import cloud, curtain


OLIVE = (98, 104, 34)


def strip(model, fr, side, wall, a, b, z0, z1, n, *, rows=1,
          glass=WINDOW, bar=(244, 244, 244), w=0.2, off=0.008):
    """A strip of glass on the wall at `wall` on a `side` of
    `plot.INWARD`, from `a` to `b` in `n` panes and `rows`."""
    f = along(fr, a, wall) if INWARD[side][1] else along(fr, wall, a)
    plate(model, fr, side, wall, box(a, b, z0, z1), glass, off=off,
          shader=curtain(f, glass, bar, t=(b - a) / n, z=(z1 - z0) / rows,
                         z0=z0, bar=w, sky=0.12))


def artic(model, fr, s, p, *, a=0.0, cab=(150, 196, 236),
          body=(232, 232, 232), stripe=(226, 60, 50), roof=(150, 148, 140),
          length=0.75, size=1.0, load=None, bonnet=False):
    """An articulated lorry centred on `(s, p)`, its cab `a` degrees from
    `s`; pak128 parks them by its factories in two sizes.  `load`, given
    the frame, the ends of the trailer and its half width, puts something
    else on it than a box of colour `body`.  An American one has a `bonnet`
    before its cab, and the `stripe` runs down behind its door."""
    f = along(fr, s, p, a)
    k = size
    back, front = -length / 2, length / 2
    w = 0.085 * k
    if bonnet:
        front -= 0.15 * k
        nose(model, f, front, w, k, cab)
        for side, q in (("p", -w), ("back p", w)):
            plate(model, f, side, q, box(front - 0.17 * k, front - 0.12 * k,
                                         0.05 * k, 0.21 * k), stripe)
    joint = front - 0.21 * k
    wheels(model, f, (back + 0.07 * k, back + 0.15 * k, joint - 0.05 * k,
                      front - 0.06 * k), w, 0.034 * k)
    add_block(model, f, back, joint + 0.08 * k, -w * 0.8, w * 0.8, 0.04 * k,
              0.07 * k, (40, 40, 46))
    if load:
        load(f, back, joint - 0.01, w)
    else:
        add_block(model, f, back, joint - 0.01, -w, w, 0.07 * k, 0.26 * k, body)
        add_block(model, f, back, joint - 0.01, -w, w, 0.26 * k, 0.264 * k, roof)
        for side, q in (("p", -w), ("back p", w)):
            plate(model, f, side, q, box(back + 0.05, joint - 0.06, 0.155 * k,
                                         0.19 * k), stripe)
    s0, s1, z0, z1 = joint + 0.02 * k, front, 0.14 * k, 0.235 * k
    add_block(model, f, s0, s1, -w, w, 0.03 * k, z0, cab)
    lean = 0.035 * k
    add_solid(model, [f.world(x, y, z0) for x, y in rect(s0, s1, -w, w)],
              [f.world(x, y, z1) for x, y in rect(s0 + 0.01, s1 - lean,
                                                  -w * 0.9, w * 0.9)], cab)

    def pane(z, y):             # on the front, which leans back
        return f.world(s1 - lean * (z - z0) / (z1 - z0) + 0.004, y, z)
    lo, hi = z0 + 0.012 * k, z1 - 0.02 * k
    add_face(model, [pane(lo, -w * 0.82), pane(lo, w * 0.82),
                     pane(hi, w * 0.76), pane(hi, -w * 0.76)], (62, 72, 92),
             outward=f.world(0, 0, 0.1))
    for side, q in (("p", -w * 0.97), ("back p", w * 0.97)):
        plate(model, f, side, q, box(front - 0.1 * k, front - 0.045 * k,
                                     0.15 * k, 0.2 * k), shade(cab, 0.42),
              off=0.004)


def nose(model, f, s, w, k, colour):
    """A bonnet before the cab that ends at `s`, falling to the front,
    between the arches of its wheels."""
    wheels(model, f, (s + 0.08 * k,), w * 0.95, 0.034 * k)
    end = s + 0.15 * k
    add_solid(model, [f.world(x, y, 0.05 * k) for x, y in
                      rect(s, end, -w * 0.62, w * 0.62)],
              [f.world(x, y, (0.15 if x == s else 0.125) * k) for x, y in
               rect(s, end - 0.012 * k, -w * 0.52, w * 0.52)], colour)
    for q in (-w * 0.78, w * 0.78):
        add_block(model, f, s + 0.035 * k, end - 0.01 * k, q - w * 0.2,
                  q + w * 0.2, 0.055 * k, 0.09 * k, colour)
    add_block(model, f, end - 0.004, end + 0.014 * k, -w * 0.94, w * 0.94,
              0.028 * k, 0.058 * k, (236, 236, 246))


def plated(fr, s, p, base, *, stain=(120, 76, 72), share=0.35, n=24, h=0.13,
           seam=0.82):
    """Steel plates round the axis at `(s, p)`, `n` to a ring `h` high,
    streaked downwards with `stain`."""
    base, stain = np.array(base, float), np.array(stain, float)

    def shader(wx, wy, sx, sy, wz):
        a, b = fr.local(wx, wy)
        t = np.arctan2(b - p, a - s) * n / (2 * math.pi)
        m = np.clip((cloud(t * 0.7, wz * 0.6, 1.0, 5) - 1 + share) * 2.5, 0,
                    1)[:, None]
        k = np.where(((wz / h) % 1.0 < 0.13) | (t % 1.0 < 0.13), seam, 1.0)
        rgb = (base * (1 - m) + stain * m) * k[:, None]
        return everywhere(rgb)
    return shader


def stack(model, fr, s, p, r, h, colour=(130, 94, 90)):
    """A sooty chimney; returns its mouth."""
    add_frustum(model, fr, s, p, r * 1.08, r, 0.0, h, colour, n=16,
                side_shader=plated(fr, s, p, colour, stain=(64, 38, 38),
                                   share=0.5, n=10, h=0.3))
    add_frustum(model, fr, s, p, r * 1.1, r * 1.1, h - 0.12, h, (44, 32, 32),
                n=16)
    add_frustum(model, fr, s, p, r * 0.7, r * 0.7, h, h + 0.004, (12, 10, 10),
                n=12)
    warning_lights(model, fr, s, p, r * 1.15, h - 0.06)
    return fr.world(s, p, h)


def windows(model, fr, side, wall, at, z0, z1, *, w=0.045, glass=WINDOW,
            frame=(206, 208, 166)):
    """Tall panes `w` wide centred on each of `at`, a pale rim round."""
    for t in at:
        plate(model, fr, side, wall, box(t - w / 2 - 0.012, t + w / 2 + 0.012,
                                         z0 - 0.012, z1 + 0.012), frame,
              off=0.004)
        plate(model, fr, side, wall, box(t - w / 2, t + w / 2, z0, z1), glass,
              off=0.008)


def vent(model, fr, s, p, z):
    """A pipe out of a roof under a dark cowl."""
    lathe(model, fr, s, p, [(z, 0.026, (240, 240, 240)),
                            (z + 0.1, 0.026, (36, 36, 38)),
                            (z + 0.11, 0.036, (36, 36, 38)),
                            (z + 0.16, 0.02, (36, 36, 38))], n=8)


def knob(model, fr, s, p, z, r=0.062):
    """The olive valve on top of a tank."""
    lathe(model, fr, s, p, [(z - 0.03, r * 0.7, OLIVE), (z + 0.01, r, OLIVE),
                            (z + 0.06, r, OLIVE), (z + 0.1, r * 0.4, OLIVE)],
          n=9)
