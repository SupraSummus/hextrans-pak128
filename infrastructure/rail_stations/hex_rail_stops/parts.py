"""What the rail stops share: two platforms and what stands on them.

The tracks of the hex grid are wider for their tile than pak128's, so
the platforms begin at `IN` from the middle, not at 0.11.
"""
from __future__ import annotations

import numpy as np

from tools.threed.plot import PLOT, Look, box, limb, on_wall, plate
from tools.threed.props import along
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.special_colours import LAMPS, PLAYER
from tools.threed.textures import yard
from tools.threed.through_stop import Reach, slab

OWNER = PLAYER[0]
IN, Z = 0.165, 0.05
PALE, STONE = (208, 200, 200), (178, 176, 170)
SIDE = (146, 144, 140)
MAROON, SIGN = (100, 40, 42), (212, 204, 52)
BLACK, LIGHT = (20, 20, 22), LAMPS[10]


def platforms(under, over, fr: Frame, reach: Reach, look: Look, colour, *,
              line=None, seam=False, zones=()):
    """Both, with a coloured `line` along the track or pak128's grey
    `seam`; in winter with snow along the outside."""
    marks = [(sign, 0.0, 0.018, line) for sign in (-1, 1) if line]
    marks += [(sign, 0.055, 0.07, (120, 118, 114)) for sign in (-1, 1)
              if seam]
    paint = [(*sorted((sign * (IN + a), sign * (IN + b))), -1, 1, c)
             for sign, a, b, c in marks]
    if look.snow:
        for sign in (-1, 1):
            for p0, p1 in ((-1, -0.35), (-0.1, 0.3), (0.42, 1)):
                paint.append((*sorted((sign * 0.52, sign * 0.6)), p0, p1,
                              look.roof(colour)))
    for sign, model in ((-1, under), (1, over)):
        slab(model, fr, reach, *sorted((sign * IN, sign * PLOT)), Z, colour,
             side_color=SIDE,
             top_shader=yard(fr, colour, blotch=0.05, grain=0.07,
                             zones=[*zones, *paint]))


def seat(model, fr: Frame, s, p, colour=MAROON, *, long=0.2):
    """A bench along the way, facing it."""
    out = 1 if s > 0 else -1
    a, b = p - long / 2, p + long / 2
    add_block(model, fr, *sorted((s - out * 0.03, s + out * 0.02)), a, b,
              Z + 0.045, Z + 0.06, colour)
    add_block(model, fr, *sorted((s + out * 0.02, s + out * 0.032)), a, b,
              Z + 0.05, Z + 0.135, colour)
    for q in (a + 0.025, b - 0.025):
        add_block(model, fr, s - 0.02, s + 0.02, q - 0.008, q + 0.008, Z,
                  Z + 0.045, (92, 92, 96))


def signpost(model, fr: Frame, s, p):
    """A yellow board on a post of the owner's colour."""
    add_block(model, fr, s - 0.016, s + 0.016, p - 0.016, p + 0.016, Z,
              Z + 0.17, OWNER[3])
    add_block(model, fr, s - 0.045, s + 0.045, p - 0.03, p + 0.03, Z + 0.15,
              Z + 0.19, SIGN, side_color=(150, 150, 60))


def lamp(model, fr: Frame, s, p, *, h=0.36, arm=0.06):
    """The owner's lamp post, its head to `arm` along the way."""
    add_block(model, fr, s - 0.014, s + 0.014, p - 0.014, p + 0.014, Z, Z + h,
              OWNER[5])
    q = p + arm
    add_block(model, fr, s - 0.022, s + 0.022, q - 0.03, q + 0.03,
              Z + h - 0.045, Z + h - 0.03, BLACK)
    add_block(model, fr, s - 0.018, s + 0.018, q - 0.026, q + 0.026,
              Z + h - 0.075, Z + h - 0.045, LIGHT)


STAIRS = 0.11, 0.155            # half the way down, across and along


def stairs(model, fr: Frame, s, p):
    """The dark way down to the underpass."""
    a, b = STAIRS
    add_face(model, [fr.world(s + ds * a, p + dp * b, Z + 0.003) for ds, dp in
                     ((-1, -1), (1, -1), (1, 1), (-1, 1))], (96, 96, 96),
             outward=fr.world(s, p, -1),
             shader=yard(fr, (92, 92, 92),
                         zones=[(-1, 1, p + b - 0.09, p + b, (146, 144, 144)),
                                (-1, 1, p - b, p - b + 0.08, (112, 78, 46))]))


def fenced_stairs(model, fr: Frame, s, p):
    """Stairs between bars of the owner's colour."""
    stairs(model, fr, s, p)
    a, b = STAIRS
    ring = [(s - a, p - b), (s - a, p + b), (s + a, p + b), (s + a, p - b)]
    for q, r in zip(ring, ring[1:]):
        n = 7 if q[0] == r[0] else 4
        limb(model, fr, [(*q, Z + 0.1), (*r, Z + 0.1)], 0.016, OWNER[3])
        for k in range(n + 1):
            at = [u + (v - u) * k / n for u, v in zip(q, r)]
            limb(model, fr, [(*at, Z), (*at, Z + 0.1)], 0.011, OWNER[6])


def walled_stairs(model, fr: Frame, s, p):
    """Stairs between low walls of the owner's colour."""
    stairs(model, fr, s, p)
    a, b, t = *STAIRS, 0.022
    for s0, s1, p0, p1 in ((s - a, s - a + t, p - b, p + b),
                           (s + a - t, s + a, p - b, p + b),
                           (s - a, s + a, p + b - t, p + b)):
        add_block(model, fr, s0, s1, p0, p1, Z, Z + 0.085, OWNER[4],
                  side_color=OWNER[3])


def roof_over_way(fr: Frame, profile, p0, p1):
    """The quads `[4 corners]` of a roof whose section is `profile`,
    `(s, z)` points."""
    for (a, y), (b, z) in zip(profile, profile[1:]):
        yield [fr.world(a, p0, y), fr.world(b, p0, z), fr.world(b, p1, z),
               fr.world(a, p1, y)]


def poster(model, fr: Frame, s, wall, colour):
    """A framed poster on a wall that faces `-p`."""
    on_wall(model, fr, "p", wall, (s,), 0.1, 0.09, 0.22, (44, 42, 46), 0.008)
    plate(model, fr, "p", wall, box(s - 0.034, s + 0.034, 0.115, 0.205),
          colour, off=0.014)


def boards(f: Frame, base, *, pitch=0.05):
    """Upright planks of three tones."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        k = 0.88 + 0.12 * (np.floor(f.local(wx, wy)[0] / pitch) % 3)
        return base * k[:, None], np.ones(len(wx), bool)
    return shader


def turned(fr: Frame, s, p) -> Frame:
    """The frame at `(s, p)` whose `s` runs along the way."""
    return along(fr, s, p, 90)
