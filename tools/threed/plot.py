"""Kit for a one-tile building that follows its pak128 original.

The square tile, 128 px wide, becomes the plot of `PLOT`, so in a cell
of the original, `x` px right of its middle and `y` px above its lower
tip,

    x = 51.6 (s + p)        y = 32 + 63.5 z - 25.4 (s - p)

and what stands on the plot is read off the cell with these.  `s` runs
towards the lower right and `p` towards the upper right, so the walls
that show face `+s` and `-p`.  `tools/threed/square_diff.py` lays the
model over the original.
"""
from __future__ import annotations

import math
from functools import partial

import numpy as np

from .building_kit import APRON, apron, ground, wall_quad
from .frame import PLOT
from .laid import stones
from .panes import pane
from .props import along, pitched, ring_solid, text_width, wheel
from .render import HEX_SUN_DIR, METAL, unit
from .shaders import everywhere, pixel_noise, speckle_shader
from .sights import arch_door
from .solids import (
    Frame, add_block, add_face, add_frustum, add_level, add_prism, add_solid,
    limb, ngon, rect)
from .special_colours import WINDOW, shade
from .textures import flowers, lettering, mesh, render_coat, seams, yard

COBBLE = (128, 135, 118)
KERB = (198, 200, 188)
LAWN = (96, 140, 62)
DARK_STONE = (58, 56, 62)
GOLD = (222, 186, 70)
WHITE = (236, 236, 232)
RED = (190, 46, 40)
SLATE = (84, 86, 96)
GLASS = (60, 72, 92)
LEAF = (64, 112, 52)
TRUNK = (84, 60, 42)
# The outline of the plot and that of the hex tile, from the left end of
# the edge at `-p` on.
SQUARE_RING = [(-PLOT, -PLOT), (PLOT, -PLOT), (PLOT, PLOT), (-PLOT, PLOT)]
APOTHEM = math.sqrt(3) / 2
HEX_RING = [(-0.5, -APOTHEM), (0.5, -APOTHEM), (1.0, 0.0), (0.5, APOTHEM),
            (-0.5, APOTHEM), (-1.0, 0.0)]


def paved(model, fr: Frame, colour, *, to_hex=False, **paint):
    """The ground of the plot, of `colour`, painted over as by
    `textures.yard`; `to_hex` it goes on to the edges of the tile."""
    shader = yard(fr, colour, **paint)
    ground(model, (fr, PLOT, PLOT), shader)
    if to_hex:
        apron(model, (1, 1), shader)


def cobbled(fr: Frame):
    """The cobbles of pak128's squares and pavements."""
    return yard(fr, COBBLE, laid=stones)


def platform(model, fr: Frame, s0, s1, p0, p1, h, colour, *, to_hex=False,
             **paint):
    """A slab `h` high on part of the plot, painted as by `textures.yard`;
    `to_hex` its sides on the edge of the plot go out to that of the
    tile."""
    kw = dict(top_shader=yard(fr, colour, blotch=0.12, grain=0.08, **paint))
    add_prism(model, fr, rect(s0, s1, p0, p1), 0.0, h, colour, **kw)
    if to_hex:
        far = (math.copysign(1.0, v) if abs(v) == PLOT else v
               for v in (s0, s1, p0, p1))
        add_prism(model, fr, within(HEX_RING, rect(*far)), 0.0, h, colour,
                  APRON, **kw)


def shrunk(ring, t):
    """A `ring` as above drawn in by `t` on all sides."""
    k = 1 + t / ring[0][1]
    return [(s * k, p * k) for s, p in ring]


def within(ring, poly):
    """The part of a convex plan polygon inside a convex `ring`."""
    for (a, b), (c, d) in edges(ring):
        # How far inside the edge a point is; the centre is 1.
        def depth(q):
            return 1 - (q[0] * (d - b) - q[1] * (c - a)) / (a * d - b * c)
        kept = []
        for q, r in edges(poly):
            m, n = depth(q), depth(r)
            if m >= 0:
                kept.append(q)
            if m * n < 0:
                kept.append(tuple(u + (v - u) * m / (m - n)
                                  for u, v in zip(q, r)))
        poly = kept
    return poly


BLOOMS = ((190, 60, 160), (60, 180, 180), (220, 210, 40))
CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))     # left, front, right, back


def bed_square(model, fr: Frame, colour=(108, 166, 50), **paint):
    """Cobbles with a square bed in each corner, a pale kerb round it, a
    flower here and there, painted over as by `paved`."""
    beds = [(min(a * 0.25, a * 0.6), max(a * 0.25, a * 0.6),
             min(b * 0.25, b * 0.6), max(b * 0.25, b * 0.6))
            for a, b in CORNERS]
    paved(model, fr, COBBLE, laid=stones, **paint, zones=[
        (s0 - 0.02, s1 + 0.02, p0 - 0.02, p1 + 0.02, KERB)
        for s0, s1, p0, p1 in beds])
    bloom = flowers(colour, *BLOOMS, share=0.07)
    for s0, s1, p0, p1 in beds:
        add_level(model, fr, rect(s0, s1, p0, p1), 0.005, colour, shader=bloom)


# The walls, by the side of the frame they face, and their inward
# directions: +s, -p and the two behind them.
INWARD = {"s": (-1, 0), "p": (0, 1), "back s": (1, 0), "back p": (0, -1)}


def bays(side, wall, at, w):
    """Ends and inward direction of stretches `w` wide at each of `at`
    along the wall at `wall` on a `side` of `INWARD`."""
    for t in at:
        a, b = t - w / 2, t + w / 2
        yield (((a, wall), (b, wall)) if side.endswith("p") else
               ((wall, a), (wall, b))) + (INWARD[side],)


def on_wall(model, fr: Frame, side, wall, at, w, z0, z1, colour, off=0.006,
            **kw):
    """A plate on each of the `bays`."""
    for a, b, inward in bays(side, wall, at, w):
        wall_quad(model, fr, a, b, z0, z1, off, colour, inward, **kw)


def edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def plate(model, fr: Frame, side, wall, pts, colour, *, off=0.006, **kw):
    """A flat convex shape on the wall at `wall` on a `side` of
    `INWARD`: `pts` are `(t, z)`, `t` along the wall.  `kw` goes to
    `add_face`."""
    ds, dp = INWARD[side]
    t0, z0 = pts[0]
    colour = pane(colour, (t0, wall) if dp else (wall, t0), z0)
    at = [(t - ds * off, wall - dp * off, z) if dp else
          (wall - ds * off, t - dp * off, z) for t, z in pts]
    q = [fr.world(*a) for a in at]
    inside = np.add(q[0], np.subtract(fr.world(ds, dp, 0.0),
                                      fr.world(0.0, 0.0, 0.0)))
    for i in range(1, len(q) - 1, 2):
        add_face(model, [q[0], q[i], q[i + 1], q[min(i + 2, len(q) - 1)]],
                 colour, outward=inside, **kw)


box = rect      # on a wall: `(t0, t1, z0, z1)`


def wall_sign(model, fr: Frame, text, side, wall, at, z0, *, dot=0.022, ink,
              board, off=0.014, pad=2, tall=1.05, **kw):
    """`text` on the wall at `wall` on a `side` of `INWARD`, its middle
    at `at`, reading left to right from outside.  `board` None: the
    letters alone.  On the hexes a dot less than 0.0165 wide or 0.0185
    high loses strokes.  `kw` goes to `add_face`."""
    # Seen from outside, `t` grows to the left on the two walls behind.
    right = -1 if side.startswith("back") else 1
    width, m = text_width(text, dot), pad * dot
    half, z1 = width / 2 + m, z0 + 7 * dot * tall
    paint = lettering(fr, text, ink, board, start=at - right * width / 2,
                      along="s" if side.endswith("p") else "p", z0=z0,
                      dot=right * dot, tall=tall)
    whole = box(at - half, at + half, z0 - m * 0.7, z1 + m * 0.7)
    plate(model, fr, side, wall, whole, board or ink, off=off, shader=paint,
          **kw)
    if board:       # its back, where it stands free
        plate(model, fr, side, wall, whole, shade(board, 0.7), off=off / 2)


def guard(model, fr: Frame, points, z, h, colour, *, w=0.011, step=0.12,
          closed=True, rails=(0.5, 1.0), rail=None):
    """Railings through plan `points` on a platform `z` high: posts `w`
    thick, `step` apart, and rails `rail` thick at shares of `h`."""
    for a, b in edges(points) if closed else zip(points, points[1:]):
        n = max(1, round(math.dist(a, b) / step))
        for k in range(n + 1):
            s, p = (a[i] + (b[i] - a[i]) * k / n for i in (0, 1))
            limb(model, fr, [(s, p, z), (s, p, z + h)], w, colour)
        for q in rails:
            limb(model, fr, [(*a, z + q * h), (*b, z + q * h)], rail or w,
                 colour)


def fence(model, fr: Frame, points, colour, *, h=0.07, step=0.18,
          closed=False):
    """A wooden fence on the ground through plan `points`."""
    guard(model, fr, points, 0.0, h, colour, w=0.016, step=step,
          closed=closed, rails=(0.45, 0.9), rail=0.01)


def railing(model, fr: Frame, s, p, r, z, h, colour, *, n=14):
    """A round balustrade on `z`, a post at each of its `n` corners."""
    guard(model, fr, ngon(s, p, r, n), z, h, colour, w=0.012, step=math.inf,
          rails=(0.55, 1.0), rail=0.01)


def netting(model, fr: Frame, points, h, colour, *, step=0.4, z0=0.0):
    """A tall fence of netting through plan `points`, from `z0` up to
    `h`."""
    guard(model, fr, points, z0, h - z0, colour, w=0.013, step=step,
          closed=False, rails=(1.0,), rail=0.011)
    wires = mesh(colour)
    for a, b in zip(points, points[1:]):
        quad = [fr.world(*q, z) for q, z in
                ((a, z0), (b, z0), (b, h), (a, h))]
        for q in (quad, quad[::-1]):
            model.add_quad(q, colour, shader=wires)


def sashes(model, fr: Frame, side, wall, at, w, z0, h, *, cols=2, rows=2,
           glass=(88, 102, 112), frame=(218, 222, 226), bar=0.009):
    """Windows `w` by `h` centred on each of `at` along the wall at `wall`
    on a `side` of `INWARD`, glazed in `cols` by `rows` panes, `bar` apart."""
    rim = 0.018
    for a, b, inward in bays(side, wall, at, w):
        paint = pane(glass, a, z0)
        a, b = np.array(a), np.array(b)
        wall_quad(model, fr, a, b, z0, z0 + h, 0.006, frame, inward)
        a, b, low = a + (b - a) * rim / w, b - (b - a) * rim / w, z0 + rim
        step, rise = (b - a) / cols, (h - 2 * rim) / rows
        d = bar / 2 * (b - a) / w
        for i in range(cols):
            for j in range(rows):
                wall_quad(model, fr, a + i * step + d, a + (i + 1) * step - d,
                          low + j * rise + bar / 2,
                          low + (j + 1) * rise - bar / 2,
                          0.01, paint, inward)


def gateway(model, fr: Frame, side, wall, at, w, h, *, leaf=(164, 164, 172),
            frame=(28, 28, 34), leaves=1):
    """A gate of `leaves` in a dark frame."""
    on_wall(model, fr, side, wall, [at], w, 0.0, h, frame, 0.006)
    inner = (w - 0.03) / leaves
    on_wall(model, fr, side, wall,
            [at + inner * (k - (leaves - 1) / 2) for k in range(leaves)],
            inner - 0.018, 0.0, h - 0.018, leaf, 0.012)


def arches(model, fr: Frame, side, wall, at, w, h, colour, surround,
           **kw):
    """An `arch_door` on each of the `bays`."""
    for a, b, inward in bays(side, wall, at, w):
        arch_door(model, fr, a, b, inward, h, colour, surround, **kw)


def gabled(model, fr: Frame, s0, s1, p0, p1, eave, ridge, wall, roof, *,
           ridge_on="s", coat=None, **kw):
    """`pitched`, its ridge along `s` or `p` of the frame."""
    if ridge_on == "p":
        fr = along(fr, 0.0, 0.0, 90)
        s0, s1, p0, p1 = p0, p1, -s1, -s0
    pitched(model, fr, s0, s1, p0, p1, eave, ridge,
            coat or render_coat(fr, wall), roof, wall_colour=wall, **kw)


def farmhouse(model, fr: Frame, s0, s1, p0, p1, eave, ridge, brick, roof, *,
              coat, tiles, gable, shutter, windows, doors):
    """A brick farmhouse along `p` under a roof of sheets with painted
    gables: on each side its `windows`, between shutters, and its door."""
    gabled(model, fr, s0, s1, p0, p1, eave, ridge, brick, roof, ridge_on="p",
           coat=coat, over=0.035, tiles=tiles)
    walls = {"s": s1, "back s": s0, "p": p0, "back p": p1}
    for side in ("p", "back p"):
        plate(model, fr, side, walls[side],
              [(s0, eave), (s1, eave), ((s0 + s1) / 2, ridge)], gable)
    for side, at in windows.items():
        on_wall(model, fr, side, walls[side], at, 0.165, 0.09, 0.22, shutter)
        sashes(model, fr, side, walls[side], at, 0.09, 0.09, 0.13,
               glass=WINDOW, frame=(238, 238, 238))
    for side, at in doors.items():
        gateway(model, fr, side, walls[side], at, 0.1, 0.235,
                leaf=(78, 64, 52))


def profiled(model, f: Frame, s0, s1, profile, wall, roof, coat, *,
             z0=0.0, over=0.02, tiles=seams):
    """A block along `s` of `f`, from `z0`, under the roof whose section is
    `profile`, `(p, z)` points from its low to its high `p`."""
    (p0, low), (p1, high) = profile[0], profile[-1]
    for side, at, z in (("p", p0, low), ("back p", p1, high)):
        plate(model, f, side, at, box(s0, s1, z0, z), wall, off=0.0,
              shader=coat)
    for side, at in (("back s", s0), ("s", s1)):
        plate(model, f, side, at, [(p0, z0), *profile, (p1, z0)], wall,
              off=0.0, shader=coat)
    for (a, za), (b, zb) in zip(profile, profile[1:]):
        # The eaves hang past the walls down the slope.
        slope = (zb - za) / (b - a)
        if a == p0:
            a, za = a - over, za - over * slope
        if b == p1:
            b, zb = b + over, zb + over * slope
        low, high = ([f.world(s, p, z + dz) for s, p, z in (
            (s0 - over, a, za), (s1 + over, a, za), (s1 + over, b, zb),
            (s0 - over, b, zb))] for dz in (0.0, 0.02))
        add_solid(model, low, high, roof, top_shader=tiles(f, roof))


def viewer(fr: Frame, s=0.0, p=0.0) -> Frame:
    """Frame at `(s, p)` whose `s` comes towards the camera, `p` to the
    right: the way the statues look."""
    return along(fr, s, p, -45)


def loft(model, f: Frame, rings, colour, *, n=10, **kw):
    """A skin over ovals `(z, s, p, half s, half p)`, one above another.
    `kw` goes to `add_solid`."""
    def oval(z, s, p, rs, rp):
        return [f.world(s + rs * math.cos(a), p + rp * math.sin(a), z)
                for a in (2 * math.pi * k / n for k in range(n))]
    for a, b in zip(rings, rings[1:]):
        add_solid(model, oval(*a), oval(*b), colour, **kw)


pipe = partial(limb, material=METAL)


def polished(centre, r, base):
    """The sheen of a steel ball round `centre`: a pale patch where it
    faces the sun, darker away from it."""
    centre, base = np.array(centre, float), np.array(base, float)
    sun = -np.array(HEX_SUN_DIR, float)

    def shader(wx, wy, sx, sy, wz):
        up = (np.stack([wx, wy, wz], 1) - centre) / r
        d = np.clip(up[:, 0] * sun[0] + up[:, 1] * sun[1] + up[:, 2] * sun[2],
                    0, 1)
        k = 0.62 + 0.3 * d + 0.4 * d ** 6
        k = k * (0.94 + 0.12 * pixel_noise(sx, sy))
        return everywhere(base * k[:, None])
    return shader


def rod(model, f: Frame, points, r, colour, *, n=8, **kw):
    """A round bar `r` thick to all sides through `(s, p, z)` points."""
    at = [np.array(f.world(*q)) for q in points]
    for a, b in zip(at, at[1:]):
        d = unit(b - a)
        u = unit(np.cross(d, (0.0, 0.0, 1.0) if abs(d[2]) < 0.9
                          else (1.0, 0.0, 0.0)))
        v = np.cross(d, u)
        out = [math.cos(t) * u + math.sin(t) * v
               for t in (2 * math.pi * k / n for k in range(n))]
        for x, y in zip(out, out[1:] + out[:1]):
            add_face(model, [a + r * x, a + r * y, b + r * y, b + r * x],
                     colour, outward=(a + b) / 2, normals=[x, y, y, x], **kw)


def aerial(model, fr: Frame, s, p, z, r, a, colour=(214, 214, 214)):
    """A small aerial at `z`, facing `a` degrees from `s`."""
    f = along(fr, s, p, a)
    ring = [(r * math.cos(k * math.pi / 5), r * math.sin(k * math.pi / 5))
            for k in range(10)]
    for (a0, b0), (a1, b1) in zip(ring, ring[1:] + ring[:1]):
        tri = [(0.0, 0.0, z), (r * 0.4, a0, z + b0), (r * 0.4, a1, z + b1)]
        for side, tone in ((1, colour), (-1, shade(colour, 0.7))):
            add_face(model, [f.world(q + side * 0.003, *rest)
                             for q, *rest in tri], tone,
                     outward=f.world(-side, 0, z))
    limb(model, f, [(0, 0, z), (r * 0.7, 0, z)], 0.012, (58, 60, 66))


def lathe(model, fr: Frame, s, p, rings, *, n=20, **kw):
    """Frusta on one axis: `rings` of `(z, r, colour)` from the ground up,
    the colour that of the side up to the next.  Two rings at one height
    make a step."""
    for (z0, r0, colour), (z1, r1, _) in zip(rings, rings[1:]):
        if z1 > z0:
            add_frustum(model, fr, s, p, r0, r1, z0, z1, colour, n=n, **kw)


def pyramid(model, fr: Frame, s, p, rings, colour, **kw):
    """A roof over a square tower, its eaves along the walls: `rings` of
    `(z, half width)` from the eaves up.  `kw` goes to `add_solid`."""
    square = [[fr.world(s + a * w, p + b * w, z) for a, b in CORNERS]
              for z, w in rings]
    for low, high in zip(square, square[1:]):
        add_solid(model, low, high, colour, **kw)


def spire(model, fr: Frame, s, p, z, w, h, colour):
    pyramid(model, fr, s, p, [(z, w), (z + h, 0.0)], colour,
            side_shader=speckle_shader(colour))


def slab(model, fr: Frame, bounds, colour):
    """Paving on the `bounds`, `(s0, s1, p0, p1)`, alone."""
    add_level(model, fr, rect(*bounds), 0.003, colour,
              shader=yard(fr, colour, laid=stones))


def ladder(model, fr: Frame, a, b, z0, z1, colour=(44, 58, 86), *, w=0.05):
    """A ladder on plan point `a`, its rungs towards `b`."""
    d, step = math.dist(a, b), 0.05
    far = tuple(u + (v - u) * w / d for u, v in zip(a, b))
    for q in (a, far):
        limb(model, fr, [(*q, z0), (*q, z1)], 0.014, colour)
    for k in range(int((z1 - z0) / step)):
        z = z0 + step * (k + 0.5)
        limb(model, fr, [(*a, z), (*far, z)], 0.012, colour)


def palings(model, fr: Frame, points, z0, z1, colour, *, pitch=0.058, w=0.45,
            rails=(1.0,), closed=False):
    """A fence of upright bars through plan `points`, `w` of each `pitch`
    a bar, with rails at shares of its height."""
    base = np.array(colour, float)
    for (a, b), (c, d) in edges(points) if closed else zip(points, points[1:]):
        f = along(fr, a, b, math.degrees(math.atan2(d - b, c - a)))

        def bars(wx, wy, sx, sy, wz, f=f):
            z = (wz - z0) / (z1 - z0)
            keep = (f.local(wx, wy)[0] / pitch) % 1.0 < w
            for r in rails:
                keep |= np.abs(z - r) < 0.02 / (z1 - z0)
            return np.repeat(base[None], len(wx), 0), keep
        face = [fr.world(*q, z) for q, z in
                (((a, b), z0), ((c, d), z0), ((c, d), z1), ((a, b), z1))]
        for side in (-1, 1):
            add_face(model, face, colour, shader=bars,
                     outward=f.world(0.0, side, z0))


def horse(model, f: Frame, s, p, colour):
    """One that stands along `f`."""
    f = along(f, s, p)
    dark = shade(colour, 0.7)
    add_block(model, f, -0.085, 0.075, -0.028, 0.028, 0.085, 0.15, colour)
    for d in (-0.072, 0.06):
        for q in (-0.018, 0.018):
            limb(model, f, [(d, q, 0.0), (d, q, 0.09)], 0.017, dark)
    limb(model, f, [(0.065, 0, 0.14), (0.12, 0, 0.22)], 0.036, colour)
    limb(model, f, [(0.11, 0, 0.215), (0.16, 0, 0.19)], 0.028, colour)
    limb(model, f, [(-0.085, 0, 0.14), (-0.11, 0, 0.06)], 0.015, dark)


def coach(model, f: Frame, body, top, *, horses):
    """A stage coach along `f`, `horses` at `(s, p, colour)` before it."""
    for x, r in ((-0.09, 0.058), (0.13, 0.045)):
        for q in (-0.075, 0.075):
            wheel(model, f, x, q, r, (150, 130, 100), w=0.014)
    add_block(model, f, -0.13, 0.17, -0.03, 0.03, 0.055, 0.075, (60, 40, 34))
    ring_solid(model, f, rect(-0.12, 0.08, -0.05, 0.05), 0.07,
               rect(-0.15, 0.11, -0.06, 0.06), 0.22, body)
    for side in ("p", "back p"):
        on_wall(model, f, side, -0.055 if side == "p" else 0.055,
                (-0.07, 0.03), 0.055, 0.14, 0.2, (40, 60, 56), 0.004)
    add_block(model, f, 0.1, 0.17, -0.05, 0.05, 0.1, 0.13, body)
    ring_solid(model, f, rect(-0.17, 0.13, -0.075, 0.075), 0.22,
               rect(-0.15, 0.11, -0.055, 0.055), 0.25, top)
    limb(model, f, [(0.17, 0, 0.07), (0.5, 0, 0.1)], 0.012, (84, 60, 44))
    for s, p, colour in horses:
        horse(model, f, s, p, colour)
