"""What the road stops are put together from.

Either side of the road is built in a frame of its own: `s` runs away
from the road and `p` along it, to the end where a stop has its sign, so
the two sides are one another turned half round.
"""
from __future__ import annotations

import math

import numpy as np

from infrastructure.road_stops.hex_terminals.bus import dotted
from tools.threed.laid import cobbles
from tools.threed.plot import COBBLE, PLOT, box, limb, plate
from tools.threed.props import along, lean_to, rect, ribbed
from tools.threed.render import LIT, Material
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.special_colours import LAMP_YELLOW, PLAYER
from tools.threed.textures import sheeting, weathered, yard
from tools.threed.through_stop import Reach, slab, spaced

OWNER = PLAYER[0]
IN, Z = 0.4, 0.044              # the kerb, the platform
KERB, IRON = (152, 152, 152), (52, 54, 60)
YELLOW, BLACK = (255, 226, 0), (18, 18, 20)
PALE, SUN = (240, 240, 244), (255, 249, 60)
BEIGE, BROWN = (204, 186, 174), (160, 84, 16)
TIN, STAIN = (176, 176, 176), (196, 160, 160)
MAROON, BENCH = (104, 44, 48), (84, 42, 28)
PANE = (250, 251, 252)


def sides(fr: Frame, reach: Reach):
    """The frame and reach of the near and of the far side, each moved as
    near to the road as in pak128."""
    aside = reach.beside(IN) - IN
    reach = reach._replace(way=-aside)
    p0, p1, ends = reach.p0, reach.p1, reach.ends
    return ((along(fr, aside, 0.0), reach),
            (along(fr, -aside, 0.0, 180), reach._replace(p0=-p1, p1=-p0,
                                                   ends=ends[::-1])))


def pavement(model, f: Frame, reach: Reach):
    """Cobbles between kerbs, down to the road in a ramp at an open end."""
    ramp, kerb = 0.1, 0.025
    p0, p1 = (p + ramp * end * (1 if p < 0 else -1)
              for p, end in zip(reach[:2], reach.ends))
    slab(model, f, Reach(p0, p1, reach.ends), IN, PLOT, Z, KERB,
         side_color=IRON)
    stones = cobbles(f, COBBLE)

    def paint(ring, colour, shader=None):
        add_face(model, [f.world(*q) for q in ring], colour,
                 outward=f.world(0, 0, -1), shader=shader)
    a, b, up = IN + kerb, PLOT - kerb, 0.002
    paint([(s, p, Z + up) for s, p in rect(a, b, p0, p1)], KERB, stones)
    for top, foot, end in ((p0, reach.p0, reach.ends[0]),
                           (p1, reach.p1, reach.ends[1])):
        if not end:
            continue
        low = foot + kerb * (1 if foot < 0 else -1)
        tip = 0.014
        paint([(IN, top, Z), (PLOT, top, Z), (PLOT, foot, tip),
               (IN, foot, tip)], KERB)
        paint([(a, top, Z + up), (b, top, Z + up), (b, low, tip + 0.01 + up),
               (a, low, tip + 0.01 + up)], KERB, stones)
        for s in (IN, PLOT):
            add_face(model, [f.world(s, top, 0.0), f.world(s, top, Z),
                             f.world(s, foot, tip), f.world(s, foot, 0.0)],
                     IRON, outward=f.world((IN + PLOT) / 2, foot, 0.0))


def zigzag(model, f: Frame, reach: Reach):
    """The yellow line of a bus bay, on the road along the kerb: teeth
    that lean one way, the other where pak128 mirrored its view."""
    n = round((reach.p1 - reach.p0) / 0.31)
    step, w = (reach.p1 - reach.p0) / n, 0.014
    lean, begin = (0.64, 0.31) if reach.mirrored else (0.36, 0.5)
    near, far = IN - 0.03, IN - 0.23
    line = [(far, reach.p0 + step * (lean + begin - 1))]
    for k in range(n + 1):
        p = reach.p0 + step * (k + begin)
        line += [(near, p), (far, p + step * lean)]
    line = _between(line, reach.p0, reach.p1)
    # At an open end it stops at the kerb.
    if reach.ends[0]:
        line = line[1:] if line[1][0] == near else [(IN, reach.p0), *line[1:]]
    if reach.ends[1]:
        line = line[:-1] if line[-2][0] == near else [*line[:-1],
                                                      (IN, reach.p1)]
    for (a, p), (b, q) in zip(line, line[1:]):
        k = w / math.hypot(b - a, q - p)
        da, dp = (p - q) * k, (b - a) * k
        add_face(model, [f.world(s, r, 0.005) for s, r in
                         ((a - da, p - dp), (b - da, q - dp),
                          (b + da, q + dp), (a + da, p + dp))],
                 (216, 172, 24), outward=f.world(0, 0, -1))


def _between(line, p0, p1):
    """The part of a `line` along `p` from `p0` to `p1`."""
    out = []
    for (a, p), (b, q) in zip(line, line[1:]):
        t0, t1 = max(0, (p0 - p) / (q - p)), min(1, (p1 - p) / (q - p))
        if t0 < t1:
            ends = [(a + (b - a) * t, p + (q - p) * t) for t in (t0, t1)]
            out += ends if not out else ends[1:]
    return out


def pole(model, f: Frame, s, p, top, colour, *, foot=None, band=None,
         w=0.0105):
    """A post up to `top`, its `foot` painted, an owner's `band` above."""
    cuts = [Z, Z + 0.13, Z + 0.22, top]
    for z0, z1, c in zip(cuts, cuts[1:], (foot or colour, band or colour,
                                          colour)):
        add_block(model, f, s - w, s + w, p - w, p + w, z0, z1, c)


def flag(model, f: Frame, s0, s1, p, z, ink, marks, *, h=0.115):
    """A board of the owner's across the way, with `marks` on it, given
    in its width and height; they are as light on either side."""
    add_block(model, f, s0, s1, p - 0.007, p + 0.007, z, z + h, OWNER[4])
    for side, wall in (("p", p - 0.007), ("back p", p + 0.007)):
        for a, b, c, d in marks:
            w = s1 - s0
            plate(model, f, side, wall, box(s0 + a * w, s0 + b * w, z + c * h,
                                            z + d * h), ink,
                  material=LIT)


# Two pairs of dots for a timetable, and a post horn.
DOTS = [(a, a + 0.14, c, c + 0.2) for a, c in
        ((0.16, 0.5), (0.36, 0.25), (0.42, 0.6), (0.62, 0.35), (0.7, 0.65))]
HORN = [(0.25, 0.7, 0.62, 0.8), (0.25, 0.4, 0.3, 0.62),
        (0.4, 0.75, 0.3, 0.46), (0.62, 0.78, 0.46, 0.62)]


def stop_sign(model, f: Frame, reach: Reach, *, foot=None, colour=BEIGE,
              ink=PALE):
    """At the end of the row, over the platform."""
    p = reach.p1 - (0.15 if reach.mirrored else 0.19)
    pole(model, f, 0.57, p, 0.52, colour, foot=foot)
    flag(model, f, 0.385, 0.558, p, 0.415, ink, DOTS)


def seat(model, f: Frame, s, p, colour, *, half=0.085):
    """A bench facing the road."""
    add_block(model, f, s - 0.035, s + 0.02, p - half, p + half, Z + 0.035,
              Z + 0.05, colour)
    add_block(model, f, s + 0.02, s + 0.034, p - half, p + half, Z + 0.045,
              Z + 0.105, colour)
    for q in (p - half + 0.02, p + half - 0.02):
        add_block(model, f, s - 0.02, s + 0.02, q - 0.007, q + 0.007, Z,
                  Z + 0.035, IRON)


def letter_box(model, f: Frame, s, p):
    """Yellow and round-topped, its slot to the road."""
    w = 0.04
    add_block(model, f, s - w, s + w, p - w, p + w, Z + 0.015, Z + 0.125,
              YELLOW, side_color=(226, 188, 4))
    add_block(model, f, s - w * 0.7, s + w * 0.7, p - w * 0.7, p + w * 0.7,
              Z + 0.125, Z + 0.15, SUN)
    plate(model, f, "back s", s - w, box(p - 0.03, p + 0.03, Z + 0.085,
                                         Z + 0.105), BLACK)


def post_sign(model, f: Frame, p):
    """The horn, facing the road from between two poles."""
    for q in (-0.09, 0.09):
        pole(model, f, 0.55, p + q, 0.42, (204, 190, 182))
    flag(model, along(f, 0.55, p, 90), -0.076, 0.076, 0.0, 0.3, LAMP_YELLOW,
         HORN)


def shelter(model, f: Frame, kind):
    """A hut open to the road, a bench inside: of `wood`, `tin` or
    `glass`."""
    s0, s1, half, top, t = 0.475, 0.6, 0.11, 0.24, 0.014
    if kind == "glass":
        for s in (s0, s1):
            for p in (-half, half):
                limb(model, f, [(s, p, Z), (s, p, top)], 0.02, OWNER[4])
        for ring in ([(s1, -half), (s1, half)], [(s0, -half), (s1, -half)],
                     [(s0, half), (s1, half)]):
            add_face(model, [f.world(*ring[0], Z), f.world(*ring[1], Z),
                             f.world(*ring[1], top), f.world(*ring[0], top)],
                     PANE, outward=f.world(0.5, 0, 0.1), shader=dotted(PANE))
        lid = rect(s0 - 0.03, s1 + 0.03, -half - 0.03, half + 0.03)
        add_face(model, [f.world(*q, top) for q in lid], PANE,
                 outward=f.world(0.5, 0, 0), shader=dotted(PANE))
        for a, b in zip(lid, lid[1:] + lid[:1]):
            limb(model, f, [(*a, top), (*b, top)], 0.018, OWNER[4])
    else:
        wall = BROWN if kind == "wood" else TIN
        ribs = sheeting(f, wall, pitch=0.038)
        for a, b, c, d in ((s1 - t, s1, -half, half),
                           (s0, s1, -half, -half + t),
                           (s0, s1, half - t, half)):
            add_block(model, f, a, b, c, d, Z, top, wall,
                      side_shader=ribs)
        roof = (112, 112, 112) if kind == "wood" else (204, 196, 196)
        add_block(model, f, s0 - 0.03, s1 + 0.03, -half - 0.03, half + 0.03,
                  top, top + 0.02, roof, side_color=(92, 60, 40) if
                  kind == "wood" else TIN,
                  top_shader=weathered(roof, STAIN if kind == "tin" else
                                       (92, 92, 92)))
    seat(model, f, 0.55, 0.0, MAROON, half=0.08)


ROOF = (0.27, 0.63), (0.65, 0.48)       # the edges of the canopy, `(s, z)`


def canopy(model, f: Frame, reach: Reach, *, glass, foot, post):
    """A roof that falls away from the road, benches between its posts.
    It stops short of the sign and shelters a letter box, `post`, where
    the row ends on the other side."""
    (s0, z0), (s1, z1) = ROOF
    p0, p1 = reach.p0, reach.p1 - 0.27 * reach.ends[1]
    steel = OWNER[6] if glass else TIN
    aside = 0.04 * reach.mirrored
    posts = [p - aside for p in spaced(Reach(p0, p1, reach.ends), 0.41)]
    for k, p in enumerate(posts):
        pole(model, f, 0.58, p, 0.49, steel, foot=foot, band=OWNER[5],
             w=0.013)
        limb(model, f, [(0.565, p, 0.31), (0.53, p, 0.31)], 0.012, KERB)
        add_block(model, f, 0.5, 0.535, p - 0.014, p + 0.014, 0.285, 0.302,
                  LAMP_YELLOW)
        if k:
            seat(model, f, 0.52, (posts[k - 1] + p) / 2, BENCH)
    if post:
        p = posts[0]
        letter_box(model, f, 0.5, p)
        flag(model, f, 0.44, 0.57, p - 0.02, 0.33, SUN, HORN, h=0.12)
    if not glass:
        r0, r1 = reach.roof()
        lean_to(model, f, ROOF[0], ROOF[1], r0, r1 + p1 - reach.p1, TIN,
                side_color=(140, 140, 140), top_shader=ribbed(
                    f, TIN, pitch=0.062, dark=0.86, stain=STAIN))
        return
    rim = [(s0, p0, z0), (s1, p0, z1), (s1, p1, z1), (s0, p1, z0)]
    add_face(model, [f.world(*q) for q in rim], PALE, outward=f.world(0, 0, 0),
             shader=dotted(PALE, run=2), material=Material(glow=0.88))
    mid, zm = (s0 + s1) / 2, (z0 + z1) / 2
    for a, b, c in ((rim[0], rim[3], 3), (rim[1], rim[2], 3),
                    ((mid, p0, zm), (mid, p1, zm), 5),
                    *(((s0, p, z0), (s1, p, z1), 5) for p in
                      ([p0, p1, (p0 + p1) / 2]))):
        limb(model, f, [a, b], 0.02 if c == 3 else 0.014, OWNER[c + 1])


# --- The goods platform -------------------------------------------------------

HIGH = 0.095
# The boxes on the bank in a row and at its end, on the near and the far
# side, and the same where pak128 mirrored the view: the place, the length
# and the height of each.
CRATES = {
    False: ((((-0.45, 0.06, 0.04), (-0.09, 0.11, 0.08), (0.4, 0.13, 0.055)),
             ((-0.23, 0.5, 0.08), (0.33, 0.07, 0.045))),
            (((-0.3, 0.12, 0.08),), ((-0.38, 0.16, 0.08),))),
    True: ((((0.0, 0.46, 0.08), (0.32, 0.09, 0.055)),
            ((0.45, 0.12, 0.09), (-0.18, 0.3, 0.075))),
           (((-0.43, 0.12, 0.08), (-0.24, 0.14, 0.08)),
            ((-0.27, 0.13, 0.08),)))}


def loading_bank(model, f: Frame, reach: Reach):
    """A platform as high as a lorry's bed, dashes along its edge."""
    grey = (176, 176, 174)
    edge = [(IN - 1, IN + 0.03, a, a + 0.045, SUN if k % 2 else BLACK)
            for k, a in enumerate(np.arange(-0.99, 0.99, 0.045))]
    slab(model, f, reach, IN + 0.01, PLOT, HIGH, grey,
         side_color=(136, 136, 136),
         top_shader=yard(f, grey, blotch=0.05, grain=0.08, zones=edge))
    for p, end, side in ((reach.p0, reach.ends[0], "p"),
                         (reach.p1, reach.ends[1], "back p")):
        if not end:
            continue
        for k in range(4):              # and up its corner
            plate(model, f, side, p, box(IN + 0.01, IN + 0.026, HIGH * k / 4,
                                         HIGH * (k + 1) / 4),
                  SUN if k % 2 else BLACK)
        q = p + (0.05 if p < 0 else -0.05)
        for s in (0.5, 0.56):
            add_block(model, f, s - 0.007, s + 0.007, q - 0.007, q + 0.007,
                      HIGH, HIGH + 0.12, KERB)
        flag(model, f, 0.475, 0.585, q, HIGH + 0.08, OWNER[7],
             [(0.3, 0.7, 0.25, 0.4), (0.3, 0.45, 0.4, 0.75),
              (0.45, 0.7, 0.6, 0.75)])


def crates(model, f: Frame, places):
    """Boxes along the back of the bank."""
    wood = (198, 146, 94)
    grain = weathered(wood, (150, 92, 52), size=0.04)
    for p, long, high in places:
        add_block(model, f, 0.55 - 0.6 * high, 0.55 + 0.6 * high,
                  p - long / 2, p + long / 2, HIGH, HIGH + high, wood,
                  top_shader=grain, side_shader=grain)
