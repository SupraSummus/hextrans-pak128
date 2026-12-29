"""Parts for factories, on top of `building_kit`.

Each takes a `Frame` and plan coordinates in it.  Round parts (chimneys,
silos, tanks, logs) are polygons fine enough to read round at 128 px.
"""
from __future__ import annotations

import math

from .building_kit import add_beam
from .laid import bricks
from .render import LIT
from .solids import Frame, add_face, add_frustum, add_spheroid
from .special_colours import LAMP_RED
from .textures import streaked

STACK = (186, 64, 38)
SOOT = (46, 42, 40)
STEEL = (120, 124, 130)
YELLOW = (220, 180, 40)
BARK = (112, 80, 54)
CUT_WOOD = (204, 168, 112)

# The cooling unit on many of their roofs, a `vent` of `city_things.py`.
COOLER = dict(deep=0.28, wide=0.16, high=0.08, paint=(124, 130, 152))


# --- Structures ---------------------------------------------------------------

def warning_lights(model, fr: Frame, s, p, r, z):
    """The red lights round the top of a chimney, lit at night."""
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        add_spheroid(model, fr, s + r * math.cos(a), p + r * math.sin(a), z,
                     0.014, LAMP_RED, material=LIT)


def brick_stack(model, fr: Frame, s, p, steps):
    """A round chimney in drums, each a little narrower than the one
    below: `steps` of `(z, r)`, the top of a drum and its radius.
    Returns its mouth."""
    brick = streaked(fr, bricks(fr, STACK),
                     (60, 22, 18), length=0.09, h=0.2, share=0.42)
    foot = 0.0
    for z, r in steps:
        add_frustum(model, fr, s, p, r * 1.05, r * 0.96, foot, z, STACK, n=14,
                    side_shader=brick)
        add_frustum(model, fr, s, p, r * 1.04, r * 1.04, z - 0.012, z,
                    tuple(c // 2 for c in STACK), n=14)
        foot = z
    add_frustum(model, fr, s, p, r * 0.7, r * 0.7, foot, foot + 0.005, SOOT,
                n=12)
    warning_lights(model, fr, s, p, r * 1.15, foot - 0.07)
    return fr.world(s, p, foot)


def legs(model, fr: Frame, s, p, r, h, color):
    """Four legs and a ring under a raised silo."""
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        x, y = s + r * math.cos(a), p + r * math.sin(a)
        add_beam(model, fr.world(x, y, 0.0), fr.world(x, y, h), 0.03, color)
    for k in range(4):
        a0, a1 = math.pi / 4 + k * math.pi / 2, math.pi / 4 + (k + 1) * math.pi / 2
        add_beam(model, fr.world(s + r * math.cos(a0), p + r * math.sin(a0), h * 0.5),
                 fr.world(s + r * math.cos(a1), p + r * math.sin(a1), h * 0.5),
                 0.018, color)


# --- Stock --------------------------------------------------------------------

def log(model, fr: Frame, s, p, z, length, r, n=8, *, bark=BARK,
        end=CUT_WOOD):
    """A log (or a paper roll) along `s` centred on `(s, p, z)`, cut
    ends showing."""
    ring = [(p + r * math.cos(2 * math.pi * k / n),
             z + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    s0, s1 = s - length / 2, s + length / 2
    for (p0, z0), (p1, z1) in zip(ring, ring[1:] + ring[:1]):
        add_face(model, [fr.world(s0, p0, z0), fr.world(s1, p0, z0),
                         fr.world(s1, p1, z1), fr.world(s0, p1, z1)],
                 bark, outward=fr.world(s, p, z))
    for se, out in ((s0, s0 - 1), (s1, s1 + 1)):
        for k in range(1, n - 1, 2):
            pts = [ring[0], ring[k], ring[k + 1], ring[min(k + 2, n - 1)]]
            add_face(model, [fr.world(se, q, zz) for q, zz in pts], end,
                     outward=fr.world(se - (out - se), p, z))


def lattice_tower(model, fr: Frame, s, p, base, top, h, color, *,
                  levels=None, w=0.025, z0=0.0):
    """Four legs leaning in from `base` to `top` half-width, `h` high
    from `z0`, braced across every face at each level."""
    levels = levels or max(3, round(h / 0.25))

    def corner(i, z):
        r = base + (top - base) * z / h
        return fr.world(s + (-1 if i in (0, 3) else 1) * r,
                        p + (-1 if i in (0, 1) else 1) * r, z0 + z)

    for i in range(4):
        add_beam(model, corner(i, 0), corner(i, h), w, color)
    for k in range(1, levels + 1):
        low, high = h * (k - 1) / levels, h * k / levels
        for i in range(4):
            j = (i + 1) % 4
            add_beam(model, corner(i, high), corner(j, high), w * 0.8, color)
            add_beam(model, corner(i, low), corner(j, high), w * 0.6, color)
