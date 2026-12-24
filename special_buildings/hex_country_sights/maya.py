"""Percival_Maya_Temple: a stepped pyramid in a walled court, a track to
its two stairs and coaches parked outside the inner wall.  pak128 drew it
from all four sides."""
from __future__ import annotations

import math

from tools.threed.building_kit import wall_quad
from tools.threed.drawn import area, band, drawn
from tools.threed.props import along, rect, ring_solid, shade, turned_frame
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import add_block, add_face
from tools.threed.textures import masonry, render_coat, weathered, windows, yard

DIMS = (3, 3)
# The original's square; `Site.shrink` brings it inside the hexes.
PLOT = (turned_frame(DIMS, 60), 1.86, 1.86)
SAND = (204, 168, 112)
RUBBLE = (124, 111, 98)
EARTH = (96, 72, 40)
MIDDLE = -0.2           # of the pyramid along `s`
TIER, TIERS = 0.12, 7
FOOT, HEAD = 0.86, 0.33     # half the lowest and the topmost tier
STAIR = 0.13            # half its width between the balustrades


def pyramid(model, fr):
    c = along(fr, MIDDLE, 0.0)
    blocks = masonry(fr, SAND, h=0.022, w=0.035, vary=0.35)
    ledge = speckle_shader(shade(SAND, 0.8))
    top = TIER * TIERS
    for k in range(TIERS):
        r = FOOT + (HEAD - FOOT) * k / (TIERS - 1)
        z = TIER * k
        # The wall leans in under a lip.
        ring_solid(model, c, rect(-r, r, -r, r), z,
                   rect(*(d * (r - 0.02) for d in (-1, 1, -1, 1))),
                   z + TIER - 0.03, SAND, side_shader=blocks)
        add_block(model, c, -r, r, -r, r, z + TIER - 0.03, z + TIER, SAND,
                  top_shader=ledge)
        for turn in range(4):
            f = along(c, 0.0, 0.0, 90 * turn)
            n = int((r - STAIR - 0.1) / 0.17)
            for j in range(n + 1):
                for side in (-1, 1):
                    q = side * (STAIR + 0.12 + 0.17 * j)
                    if abs(q) < r - 0.03:
                        wall_quad(model, f, (r, q - 0.024), (r, q + 0.024),
                                  z + 0.015, z + 0.08, 0.004, (44, 30, 18),
                                  (-1, 0))
    for turn in range(4):
        stair(model, along(c, 0.0, 0.0, 90 * turn), top, blocks)
    # The shrine: a dark gap, a slab over it and the thick roof.
    add_block(model, c, -0.22, 0.22, -0.22, 0.22, top, top + 0.03,
              shade(SAND, 0.4))
    add_block(model, c, -0.23, 0.23, -0.23, 0.23, top + 0.03, top + 0.055,
              shade(SAND, 0.7))
    add_block(model, c, -0.24, 0.24, -0.24, 0.24, top + 0.055, top + 0.13,
              SAND, side_shader=render_coat(fr, SAND),
              top_shader=yard(fr, SAND, blotch=0.05, grain=0.3))


def stair(model, f, top, blocks):
    """A stair up the `+s` side between two balustrades."""
    foot, head, n = 1.0, HEAD - 0.06, 42
    for k in range(n):
        s = foot - (foot - head) * k / n
        add_block(model, f, head - 0.02, s, -STAIR, STAIR, top * k / n,
                  top * (k + 1) / n, shade(SAND, 0.86 if k % 2 else 0.74))
    w = 0.045
    for side in (-1, 1):
        q0, q1 = sorted((side * STAIR, side * (STAIR + w)))
        a = [(foot + 0.07, 0.0), (foot + 0.07, 0.025), (head, top + 0.035),
             (head, 0.0)]
        mid = f.world(0.6, (q0 + q1) / 2, 0.1)
        add_face(model, [f.world(s, q, z) for (s, z), q in
                         zip((a[1], a[1], a[2], a[2]), (q0, q1, q1, q0))],
                 shade(SAND, 1.15), outward=mid)
        add_face(model, [f.world(s, q, z) for (s, z), q in
                         zip((a[0], a[0], a[1], a[1]), (q0, q1, q1, q0))],
                 shade(SAND, 1.1), outward=mid)
        for q in (q0, q1):
            add_face(model, [f.world(s, q, z) for s, z in a], SAND,
                     outward=mid, shader=blocks)


def wall(model, fr, a, b, *, h=0.1, t=0.09):
    """A dry stone wall between two plan points, rounded on top."""
    f = along(fr, *a, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
    n = math.dist(a, b)
    stones = masonry(f, RUBBLE, h=0.2, w=0.035, vary=0.5)
    ring_solid(model, f, rect(-t / 2, n + t / 2, -t / 2, t / 2), 0.0,
               rect(-t / 2, n + t / 2, -t / 2, t / 2), h * 0.75, RUBBLE,
               side_shader=stones)
    ring_solid(model, f, rect(-t / 2, n + t / 2, -t / 2, t / 2), h * 0.75,
               rect(-t / 4, n + t / 4, -t / 5, t / 5), h, shade(RUBBLE, 1.1),
               side_shader=weathered(shade(RUBBLE, 1.15), (96, 84, 74),
                                     size=0.05))


def booth(model, fr, s, p, colour):
    """A ticket booth, its counter open on the sides the track passes."""
    r = 0.05
    add_block(model, fr, s - r, s + r, p - r, p + r, 0.0, 0.04, colour)
    add_block(model, fr, s - r, s + r, p - r, p + r, 0.04, 0.1,
              (228, 228, 226))
    for a, b, inward in (((s + r, p - 0.03), (s + r, p + 0.03), (-1, 0)),
                         ((s - 0.03, p - r), (s + 0.03, p - r), (0, 1))):
        wall_quad(model, fr, a, b, 0.045, 0.09, 0.004, (24, 24, 28), inward)
    r += 0.012
    add_block(model, fr, s - r, s + r, p - r, p + r, 0.1, 0.135, colour)


def coach(model, fr, s, p, a):
    """A white coach with a blue line, its front `a` degrees from `s`."""
    f = along(fr, s, p, a)
    white, blue = (240, 240, 242), (30, 34, 110)
    l, w = 0.165, 0.066
    for d in (-0.1, 0.1):
        add_block(model, f, d - 0.026, d + 0.026, -w - 0.002, w + 0.002, 0.0,
                  0.05, (30, 30, 32))
    add_block(model, f, -l, l, -w, w, 0.02, 0.04, (150, 150, 156))
    add_block(model, f, -l, l, -w, w, 0.04, 0.055, blue)
    glazed = windows(f, render_coat(f, white, stain=0.04), (22, 24, 30),
                     (90, 92, 98), t=0.066, z=0.115, z0=0.055, w=0.78, h=0.5,
                     sill=0.24)
    add_block(model, f, -l, l, -w, w, 0.055, 0.17, white, side_shader=glazed)
    for end in (-1, 1):
        wall_quad(model, f, (end * l, -w * 0.8), (end * l, w * 0.8), 0.075,
                  0.13, 0.004, (22, 24, 30), (-end, 0))


def maya_temple():
    model = Model()
    fr = PLOT[0]
    earth = yard(fr, EARTH, blotch=0.4)
    drawn(model, PLOT, DIMS,
          (band([(-0.4, -1.32), (1.6, -1.32)], 0.12), earth),
          (band([(0.98, -1.3), (1.02, 0.18)], 0.1), earth),
          (area([(1.38, -1.16), (1.38, 0.0), (1.52, 1.37), (1.82, 1.37),
                 (1.84, -1.4), (1.5, -1.36)]), earth))
    pyramid(model, fr)
    left, right, back, front = -1.6, 1.58, -1.34, 1.8
    for a, b in (((back, left), (front, left)), ((back, right), (front, right)),
                 ((back, left), (back, right)), ((1.24, -0.62), (1.24, right))):
        wall(model, fr, a, b)
    booth(model, fr, 1.31, -0.74, (168, 34, 40))
    booth(model, fr, 1.74, -1.5, (30, 40, 170))
    for s, p in ((1.555, -0.085), (1.55, 0.17), (1.555, 0.725), (1.55, 0.98),
                 (1.56, 1.22)):
        coach(model, fr, s, p, -45)
    return model
