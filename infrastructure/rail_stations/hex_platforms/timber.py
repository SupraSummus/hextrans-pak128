"""Fabio Gonella's two stations: a wooden roof on concrete pillars over the
platform, and one that arches out over the track."""
from __future__ import annotations

from tools.threed.laid import planks
from tools.threed.plot import PLOT
from tools.threed.snow import Swept
from tools.threed.solids import Frame, add_block, add_post, limb
from tools.threed.special_colours import OWNER, SECOND
from tools.threed.textures import render_coat
from tools.threed.through_stop import Reach, spaced

from .parts import (
    BACK, PLANK, Z, across, end_beam, frames, gravel, platform,
    surface)

PILLAR, RAW = (168, 168, 168), (184, 174, 164)
FASCIA = OWNER[4]


def ground(here, there, fr: Frame, reach: Reach):
    platform(here, fr, reach, (188, 188, 188), side=(176, 176, 176),
             blotch=0.05, grain=0.06,
             kerbs=((0.0, 0.035, (196, 194, 182)),
                    (0.035, 0.065, (204, 172, 72))))
    gravel(there, fr, reach)


# --- On the platform ----------------------------------------------------------

def seats(model, fr: Frame, p, n):
    """`n` seats side by side, facing the way."""
    for k in range(n):
        q = p + 0.09 * (k - (n - 1) / 2)
        add_block(model, fr, -0.575, -0.49, q - 0.04, q + 0.04, Z + 0.035,
                  Z + 0.055, OWNER[6])
        add_block(model, fr, -0.6, -0.575, q - 0.028, q + 0.028, Z + 0.055,
                  Z + 0.13, OWNER[4])
        add_post(model, fr, -0.54, q, 0.01, Z, Z + 0.035, RAW)


def sign(model, fr: Frame, reach: Reach, k, *, z, posts):
    """The station's name across end `k`, on `posts` or hung from the
    roof."""
    p = (reach.p0, reach.p1)[k] + (-0.02 if k else 0.02)
    a, b = -0.5, -0.19
    add_block(model, fr, a, b, p - 0.013, p + 0.013, z - 0.095, z, OWNER[7])
    # Its letters, too small to read.
    for side in (-1, 1):
        for i in range(8):
            s = a + 0.045 + 0.032 * i
            add_post(model, fr, s, p + side * 0.008, 0.0085, z - 0.065,
                     z - 0.03, OWNER[5])
    for s in (a + 0.012, b - 0.012):
        add_post(model, fr, s, p, 0.012, Z, z - 0.08, RAW) if posts else \
            add_post(model, fr, s + 0.02 * (-1 if s > -0.3 else 1), p, 0.01, z,
                     z + 0.06, RAW)


def notice(model, fr: Frame):
    """The timetable in a frame of the owner's second colour."""
    for p in (-0.07, 0.06):
        add_post(model, fr, BACK, p, 0.015, Z, 0.225, SECOND[5])
    add_block(model, fr, BACK - 0.007, BACK + 0.007, -0.07, 0.06, 0.07, 0.215,
              (240, 230, 222))
    for side in (-1, 1):
        for i, z in enumerate((0.105, 0.14, 0.175)):
            for p in (-0.03, 0.015):
                add_post(model, fr, BACK + side * 0.005, p + 0.012 * (i % 2),
                         0.008, z - 0.007, z + 0.007, (150, 128, 118))


def stairs(model, fr: Frame, k):
    """The way down, from the side of end `k` of the row; bars round the
    rest of it."""
    s0, s1 = -0.59, -0.39
    a, b = (-0.29, 0.065) if k else (0.29, -0.065)     # open, closed
    add_block(model, fr, s0, s1, *sorted((a, b)), Z, Z + 0.004, (92, 90, 90))
    add_block(model, fr, s0, s1, *sorted((a, a + (b - a) * 0.4)), Z + 0.004,
              Z + 0.006, (150, 114, 100))
    ring = [(s0, a), (s0, b), (s1, b), (s1, a)]
    for q, r in zip(ring, ring[1:]):
        n = 10 if q[0] == r[0] else 6
        limb(model, fr, [(*q, 0.115), (*r, 0.115)], 0.014, OWNER[2])
        for i in range(n + 1):
            at = [u + (v - u) * i / n for u, v in zip(q, r)]
            limb(model, fr, [(*at, Z), (*at, 0.11)], 0.01, OWNER[2])


def furniture(model, fr: Frame, reach: Reach, *, z, posts):
    """In a row a notice between seats at both ends; at its ends signs,
    and the stairs."""
    for k, end in enumerate(reach.ends):
        if end:
            sign(model, fr, reach, k, z=z, posts=posts)
        else:
            seats(model, fr, 0.52 * (1 if k else -1), 2)
    if all(reach.ends):
        seats(model, fr, 0.0, 4)
    elif any(reach.ends):
        stairs(model, fr, reach.ends[1])
    else:
        notice(model, fr)


def pillars(model, fr: Frame, reach: Reach, top):
    coat = render_coat(fr, PILLAR)
    for p in spaced(reach, 0.62):
        add_post(model, fr, -0.58, p, 0.034, Z, top, PILLAR, side_shader=coat)


# --- Roofs --------------------------------------------------------------------

EAVE = 0.045        # of a roof, that no snow stays on


def roof(over, fr: Frame, reach: Reach, profile, t):
    """Planks through `profile`, bare in winter along both eaves."""
    def inwards(a, b):
        k = EAVE / abs(b[0] - a[0])
        return tuple(u + (v - u) * k for u, v in zip(a, b))
    low, high = inwards(*profile[:2]), inwards(*profile[:-3:-1])
    for part, material in (((profile[0], low), Swept()),
                           ((low, *profile[1:-1], high), None),
                           ((high, profile[-1]), Swept())):
        surface(over, fr, reach, part, PLANK, t=t, side=FASCIA,
                shader=planks(fr, PLANK), material=material)


def canopy(here, there, over, fr: Frame, reach: Reach):
    ground(here, there, fr, reach)
    furniture(here, fr, reach, z=0.27, posts=False)
    pillars(here, fr, reach, 0.31)
    roof(over, fr, reach, [(-PLOT, 0.31), (-0.225, 0.375)], 0.032)


# The arch over the platform and the way, as places on pak128's plot.
ARCH = [(-PLOT, 0.43), (-0.25, 0.545), (0.08, 0.655), (0.33, 0.705),
        (PLOT, 0.715)]


def arch(here, there, over, fr: Frame, reach: Reach):
    ground(here, there, fr, reach)
    furniture(here, fr, reach, z=0.23, posts=True)
    pillars(here, fr, reach, 0.42)
    for k, p in enumerate((reach.p0, reach.p1)):
        if reach.ends[k]:
            add_post(here, fr, -0.58, p + (-0.036 if k else 0.036), 0.036, Z,
                     0.42, PILLAR, side_shader=render_coat(fr, PILLAR))
    # The rail under the eaves.
    limb(here, fr, [(BACK, reach.p0, 0.31), (BACK, reach.p1, 0.31)], 0.035,
         OWNER[5])
    for p in (0.0, *frames(reach)):
        limb(here, fr, [(BACK, p, 0.31), (BACK, p, 0.41)], 0.035, OWNER[4])
    line = [(across(reach, s), z) for s, z in ARCH]
    roof(over, fr, reach, line, 0.026)
    end_beam(over, fr, reach, [(s, z - 0.015) for s, z in line], 0.026,
             OWNER[5])
