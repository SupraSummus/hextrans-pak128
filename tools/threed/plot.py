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

import numpy as np

from .building_kit import add_beam, wall_quad
from .hex_synth import HEX_CORNER_XY, hash_noise01
from .props import along, pitched, rect, shade
from .render import HEX_SUN_DIR, unit
from .shaders import speckle_shader
from .sights import arch_door
from .solids import (
    Frame, add_face, add_frustum, add_prism, add_solid, add_spheroid, ngon)
from .textures import flowers, render_coat, seams, yard
from .trees import SKIRTS, SPINDLE, tree

SNOW = (238, 240, 244)
COBBLE = (144, 150, 132)
SETTS = {"setts": 0.045, "grain": 0.55}     # its stones, light and dark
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
PLOT = 0.62     # half a square plot that just fits in the hex
# The outline of the plot and that of the hex tile, from the left end of
# the edge at `-p` on.
SQUARE_RING = [(-PLOT, -PLOT), (PLOT, -PLOT), (PLOT, PLOT), (-PLOT, PLOT)]
APOTHEM = math.sqrt(3) / 2
HEX_RING = [(-0.5, -APOTHEM), (0.5, -APOTHEM), (1.0, 0.0), (0.5, APOTHEM),
            (-0.5, APOTHEM), (-1.0, 0.0)]


class Look:
    """What a builder needs besides the frame: the season, and whether
    the ground ends with the plot or is carried on to the edges of the
    hex (`to_hex`)."""

    def __init__(self, snow=False, to_hex=False):
        self.snow, self.to_hex = snow, to_hex

    def roof(self, colour):
        return SNOW if self.snow else colour

    def lawn(self, colour=LAWN):
        return tuple(int(c * 0.3 + s * 0.7) for c, s in zip(colour, SNOW)) \
            if self.snow else colour

    def out(self, v):
        """A plan coordinate `v` at the edge of the plot moves to 1, past
        the hex, when the ground is carried on.  What ends a kerb's width
        short of the edge moves too, so that a bed covers the kerb
        behind it."""
        at_edge = abs(v) > PLOT - 0.03
        return math.copysign(1.0, v) if self.to_hex and at_edge else v


def paved(model, fr: Frame, look: Look, colour, *, zones=(), discs=(),
          lines=(), **kw):
    """The ground of the plot, of `colour`, painted over as by
    `textures.yard`, under smooth snow in winter.  `render` cuts it to
    the hex."""
    if look.snow:
        kw = {}
    out = look.out
    # A line that meets the edge goes on at a right angle to it.
    ends = [(s, p, out(s), out(p), *rest) for s0, p0, s1, p1, *rest in lines
            for s, p in ((s0, p0), (s1, p1)) if (out(s), out(p)) != (s, p)]
    add_face(model, [fr.world(s, p, 0.003) for s, p in
                     rect(*map(out, (-PLOT, PLOT, -PLOT, PLOT)))], colour,
             outward=fr.world(0, 0, -1),
             shader=yard(fr, look.lawn(colour),
                         zones=[(*map(out, z[:4]), look.lawn(z[4]))
                                for z in zones],
                         discs=[(*d[:3], look.lawn(d[3])) for d in discs],
                         lines=[*lines, *ends], **kw))


def platform(model, fr: Frame, look: Look, s0, s1, p0, p1, h, colour,
             **kw):
    """A slab `h` high on part of the plot, carried on like the paving
    but cut to the hex here, to have sides there.  `kw` goes to
    `textures.yard` as it is: a pattern has to run past the plot itself."""
    poly = rect(*map(look.out, (s0, s1, p0, p1)))
    if look.to_hex:
        poly = in_hex(fr, poly)
    top = look.lawn(colour)
    add_prism(model, fr, poly, 0.0, h, top, side_color=colour,
              top_shader=yard(fr, top, blotch=0.12, grain=0.08, **kw))


def shrunk(ring, t):
    """A `ring` as above drawn in by `t` on all sides."""
    k = 1 + t / ring[0][1]
    return [(s * k, p * k) for s, p in ring]


def in_hex(fr: Frame, poly):
    """The part of a convex plan polygon inside the hex."""
    hexagon = [fr.local(x, y) for x, y in HEX_CORNER_XY]
    for (a, b), (c, d) in zip(hexagon, hexagon[1:] + hexagon[:1]):
        # How far inside the edge a point is; the centre is 1.
        def depth(q):
            return 1 - (q[0] * (d - b) - q[1] * (c - a)) / (a * d - b * c)
        kept = []
        for q, r in zip(poly, poly[1:] + poly[:1]):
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


def bed_square(model, fr: Frame, look: Look, colour=(108, 166, 50)):
    """Cobbles with a square bed in each corner, a pale kerb round it, a
    flower here and there."""
    beds = [(min(a * 0.25, a * 0.6), max(a * 0.25, a * 0.6),
             min(b * 0.25, b * 0.6), max(b * 0.25, b * 0.6))
            for a, b in CORNERS]
    paved(model, fr, look, COBBLE, **SETTS, zones=[
        (s0 - 0.02, s1 + 0.02, p0 - 0.02, p1 + 0.02, KERB)
        for s0, s1, p0, p1 in beds])
    leaf = look.lawn(colour)
    bloom = flowers(leaf, *((leaf,) if look.snow else BLOOMS), share=0.07)
    for s0, s1, p0, p1 in beds:
        add_face(model, [fr.world(s, p, 0.005) for s, p in
                         rect(*map(look.out, (s0, s1, p0, p1)))], leaf,
                 outward=fr.world(0, 0, -1), shader=bloom)


def cypress(model, fr: Frame, s, p, r, h, look: Look, colour=(58, 164, 24),
            z=0.0):
    """A slim evergreen on a short trunk, standing on `z`."""
    tree(model, fr, s, p, h, r, colour, SPINDLE, z=z, foot=0.12,
         evergreen=True, snow=look.snow)


def pine(model, fr: Frame, s, p, h, r, look: Look, colour, *, foot=0.1):
    """A conifer, its trunk bare up to `foot` of its height."""
    tree(model, fr, s, p, h, 1.3 * r, colour, SKIRTS, foot=foot, evergreen=True,
         snow=look.snow)


def broadleaf(model, fr: Frame, s, p, h, r, look: Look, colour=(62, 100, 44)):
    """A tree `h` tall, its crown `r` round."""
    tree(model, fr, s, p, h, r, colour, snow=look.snow)


def railing(model, fr: Frame, s, p, r, z, h, colour, *, n=14):
    """A round balustrade of posts and two rails, on `z`."""
    ring = ngon(s, p, r, n)
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        limb(model, fr, [(a, b, z), (a, b, z + h)], 0.012, colour)
        for q in (h * 0.55, h):
            limb(model, fr, [(a, b, z + q), (c, d, z + q)], 0.01, colour)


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


def on_wall(model, fr: Frame, side, wall, at, w, z0, z1, colour, off=0.006):
    """A plate on each of the `bays`."""
    for a, b, inward in bays(side, wall, at, w):
        wall_quad(model, fr, a, b, z0, z1, off, colour, inward)


def edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def plate(model, fr: Frame, side, wall, pts, colour, *, off=0.006, **kw):
    """A flat convex shape on the wall at `wall` on a `side` of
    `INWARD`: `pts` are `(t, z)`, `t` along the wall.  `kw` goes to
    `add_face`."""
    ds, dp = INWARD[side]
    at = [(t - ds * off, wall - dp * off, z) if dp else
          (wall - ds * off, t - dp * off, z) for t, z in pts]
    q = [fr.world(*a) for a in at]
    inside = np.add(q[0], np.subtract(fr.world(ds, dp, 0.0),
                                      fr.world(0.0, 0.0, 0.0)))
    for i in range(1, len(q) - 1, 2):
        add_face(model, [q[0], q[i], q[i + 1], q[min(i + 2, len(q) - 1)]],
                 colour, outward=inside, **kw)


def box(a, b, z0, z1):
    return [(a, z0), (b, z0), (b, z1), (a, z1)]


def guard(model, fr: Frame, points, z, h, colour, *, w=0.011, step=0.12,
          closed=True):
    """Railings through plan `points` on a platform `z` high."""
    for a, b in edges(points) if closed else zip(points, points[1:]):
        n = max(1, round(math.dist(a, b) / step))
        for k in range(n + 1):
            s, p = (a[i] + (b[i] - a[i]) * k / n for i in (0, 1))
            limb(model, fr, [(s, p, z), (s, p, z + h)], w, colour)
        for q in (h * 0.5, h):
            limb(model, fr, [(*a, z + q), (*b, z + q)], w, colour)


def sashes(model, fr: Frame, side, wall, at, w, z0, h, *, cols=2, rows=2,
           glass=(88, 102, 112), frame=(218, 222, 226)):
    """Windows `w` by `h` centred on each of `at` along the wall at `wall`
    on a `side` of `INWARD`, glazed in `cols` by `rows` panes."""
    rim, bar = 0.018, 0.009
    for a, b, inward in bays(side, wall, at, w):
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
                          0.01, glass, inward)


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


def limb(model, f: Frame, points, w, colour):
    """A beam `w` thick through `(s, p, z)` points."""
    for a, b in zip(points, points[1:]):
        add_beam(model, f.world(*a), f.world(*b), w, colour)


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
        k = k * (0.94 + 0.12 * hash_noise01(sx.astype(np.uint32),
                                            sy.astype(np.uint32)))
        return base * k[:, None], np.ones(len(wx), bool)
    shader.wants_z = True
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


def dome(model, fr: Frame, s, p, z, r, colour, *, n=16, rise=1.0):
    """A hemisphere; `rise` scales its height."""
    add_spheroid(model, fr, s, p, z, r, colour, rise=rise, dome=True,
                 rings=5, n=n)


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


def slab(model, fr: Frame, look: Look, rect, colour):
    """Paving on `rect`, `(s0, s1, p0, p1)`, alone."""
    s0, s1, p0, p1 = rect
    add_face(model, [fr.world(s, p, 0.003) for s, p in
                     ((s0, p0), (s1, p0), (s1, p1), (s0, p1))], colour,
             outward=fr.world(0, 0, -1),
             shader=yard(fr, look.lawn(colour), setts=0.045, grain=0.3))


def ladder(model, fr: Frame, a, b, z0, z1, colour=(44, 58, 86), *, w=0.05,
           step=0.05):
    """A ladder on plan point `a`, its rungs towards `b`."""
    d = math.dist(a, b)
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
        bars.wants_z = True
        face = [fr.world(*q, z) for q, z in
                (((a, b), z0), ((c, d), z0), ((c, d), z1), ((a, b), z1))]
        for side in (-1, 1):
            add_face(model, face, colour, shader=bars,
                     outward=f.world(0.0, side, z0))
