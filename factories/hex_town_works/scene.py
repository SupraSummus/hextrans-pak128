"""3D models of pak128 town works for the hex grid: the publisher, the
concrete works, the food processing plant, the car dealer and the dairy.

Each is `Dims=2,2` on the square plot of its original: `s` runs towards
the side the original turned to the lower left of the screen, `p`
towards the lower right.

    python3 -m factories.hex_town_works.scene
    python3 -m factories.hex_town_works.scene --preview sheet.png
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.frame import Frame
from tools.threed.hex_synth import hash_noise01
from tools.threed.plot import (
    INWARD, gateway, lathe, limb, on_wall, railing, sashes)
from tools.threed.props import (
    PANE, along, fir, lying_tank, motorcar, pile, plot_ground, plot_of, rect,
    shade, street_lamp, wall_sign, wheels)
from tools.threed.render import METAL, Model
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_prism, add_solid, add_spheroid)
from tools.threed.textures import (
    cloud, curtain, felt, foliage, glazing, masonry, render_coat, roofing,
    seams, streaked, weathered, yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent
DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR, HS, HP = PLOT

BLACK = (28, 28, 32)


# --- Parts --------------------------------------------------------------------

def edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def plate(model, side, wall, pts, colour, *, off=0.006, shader=None):
    """A flat convex shape on the wall at `wall` on a `side` of
    `INWARD`: `pts` are `(t, z)`, `t` along the wall."""
    ds, dp = INWARD[side]
    at = [(t - ds * off, wall - dp * off, z) if dp else
          (wall - ds * off, t - dp * off, z) for t, z in pts]
    q = [FR.world(*a) for a in at]
    inside = FR.world(at[0][0] + ds, at[0][1] + dp, at[0][2])
    for i in range(1, len(q) - 1, 2):
        add_face(model, [q[0], q[i], q[i + 1], q[min(i + 2, len(q) - 1)]],
                 colour, outward=inside, shader=shader)


def box(a, b, z0, z1):
    return [(a, z0), (b, z0), (b, z1), (a, z1)]


def arched(a, b, z0, spring, rise, n=8):
    """The outline of a window with an arched head."""
    mid, half = (a + b) / 2, (b - a) / 2
    return [(a, z0), (b, z0)] + [
        (mid + half * math.cos(math.pi * k / n),
         spring + rise * math.sin(math.pi * k / n)) for k in range(n + 1)]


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


def walls_of(s0, s1, p0, p1, t):
    """The strips `t` wide along the four sides of a plan rectangle."""
    return ((s0, s1, p0, p0 + t), (s0, s1, p1 - t, p1),
            (s0, s0 + t, p0, p1), (s1 - t, s1, p0, p1))


def parapet(model, strips, z0, z1, colour, shader, coping):
    """Low walls on the plan rectangles `strips` round a flat roof."""
    for r in strips:
        add_block(model, FR, *r, z0, z1, colour, side_shader=shader)
        add_block(model, FR, *r, z1, z1 + 0.006, coping)


def bonneted(model, f: Frame, length, colour):
    """The front of an old lorry `length` long, centred on `f` and headed
    along its `s`, on a chassis; returns the back of its cab."""
    l, w, dark = length / 2, 0.075, shade(colour, 0.8)
    add_block(model, f, -l, l - 0.02, -w * 0.7, w * 0.7, 0.03, 0.05, BLACK)
    wheels(model, f, (-l + 0.06, -l + 0.14, l - 0.07), w, 0.034)
    add_block(model, f, l - 0.15, l, -w * 0.72, w * 0.72, 0.04, 0.115, colour,
              side_color=dark)
    add_block(model, f, l, l + 0.004, -w * 0.45, w * 0.45, 0.055, 0.1, BLACK)
    for side in (-1, 1):
        add_block(model, f, l - 0.13, l + 0.01, side * w * 0.86 - 0.012,
                  side * w * 0.86 + 0.012, 0.05, 0.075, colour,
                  side_color=dark)
    c0, c1 = l - 0.25, l - 0.14
    add_block(model, f, c0, c1, -w, w, 0.04, 0.125, colour, side_color=dark)
    add_block(model, f, c0 + 0.006, c1 - 0.006, -w * 0.94, w * 0.94, 0.125,
              0.175, PANE)
    add_block(model, f, c0, c1, -w * 0.96, w * 0.96, 0.175, 0.19, colour)
    return c0


# --- Publisher ----------------------------------------------------------------

BRICK = (176, 130, 92)
TIN = (198, 194, 184)
CAB = (214, 184, 40)
CANVAS = (222, 216, 202)
GRAVEL = (104, 104, 98)
KERB = (200, 198, 190)


def delivery_lorry(model, s, p, a):
    f = along(FR, s, p, a)
    back = bonneted(model, f, 0.5, CAB)
    add_block(model, f, -0.25, back - 0.01, -0.078, 0.078, 0.05, 0.19, CANVAS)
    add_block(model, f, -0.25, back - 0.01, -0.05, 0.05, 0.19, 0.208, CANVAS)


def yard_wall(model):
    """Brick between pale posts round the plot, iron bars for a gate."""
    e, t, h = HS - 0.03, 0.025, 0.13
    brick = masonry(FR, BRICK, h=0.03, w=0.06, vary=0.25)
    gate = (0.03, 0.62)
    for r in ((e - t, e + t, -e, e), (-e - t, -e + t, -e, e),
              (-e, e, -e - t, -e + t), (-e, gate[0], e - t, e + t),
              (gate[1], e, e - t, e + t)):
        add_block(model, FR, *r, 0.0, h, BRICK, side_shader=brick)
        add_block(model, FR, *r, h, h + 0.008, shade(BRICK, 1.12))
    steps = [-e + 2 * e * k / 8 for k in range(9)]
    posts = [(q, w) for w in (-e, e) for q in steps] \
        + [(w, q) for w in (-e, e) for q in steps
           if w < 0 or not gate[0] < q < gate[1]] + [(e, g) for g in gate]
    for p, s in posts:
        add_block(model, FR, s - 0.03, s + 0.03, p - 0.03, p + 0.03, 0.0,
                  h + 0.03, KERB)
    for q in np.arange(gate[0] + 0.05, gate[1] - 0.02, 0.042):
        limb(model, FR, [(q, e, 0.0), (q, e, h)], 0.012, (52, 52, 54))
    for z in (0.03, h):
        limb(model, FR, [(gate[0], e, z), (gate[1], e, z)], 0.014, BLACK)


def publisher():
    model = Model()
    slab = (124, 130, 130)
    plot_ground(model, PLOT, DIMS, yard(
        FR, (138, 134, 118), setts=0.06, grain=0.5, blotch=0.3, zones=[
            (0.0, 0.62, -0.56, -0.02, slab), (0.12, 1.2, -1.0, -0.9, slab),
            (0.12, 1.2, -1.2, -1.0, (92, 72, 48)),
            (-1.22, -0.6, 0.0, 0.85, (112, 94, 70)),
            (0.8, 1.2, 0.75, 1.2, (72, 72, 72))]))
    yard_wall(model)

    # The tower, ten storeys without a break.
    s0, s1, z, t = -1.2, -0.03, 1.86, 0.035
    wall = masonry(FR, BRICK, h=0.02, w=0.04, vary=0.2, joint=0.93)
    add_block(model, FR, s0, s1, s0, s1, 0.0, z, BRICK, side_shader=wall,
              top_shader=felt(FR, GRAVEL, patch=0.1))
    parapet(model, walls_of(s0, s1, s0, s1, t), z, z + 0.035, BRICK, wall,
            shade(BRICK, 1.1))
    rows = [0.225 + 0.19 * k for k in range(9)]
    front = (-0.166, -0.35, -0.54, -0.735, -0.915, -1.1)
    panes = dict(cols=1, rows=1, glass=(132, 152, 154), frame=(150, 104, 70))
    for sill in rows:
        for side, wall_at, at in (("back p", s1, front), ("back s", s0, front),
                                  ("p", s0, front), ("s", s1, (-0.646,))):
            sashes(model, FR, side, wall_at, at, 0.085, sill - 0.045, 0.1,
                   **panes)
    # Two lorry bays under one lintel, a ramp down from each.
    on_wall(model, FR, "s", s1, (-0.29,), 0.6, 0.0, 0.26, (118, 72, 46))
    for p in (-0.42, -0.16):
        on_wall(model, FR, "s", s1, (p,), 0.21, 0.0, 0.22, slab, 0.012)
    add_block(model, FR, s1, s1 + 0.04, -0.6, 0.0, 0.26, 0.28, (56, 48, 42))
    for p in (-0.57, -0.29, -0.01):
        add_block(model, FR, 0.0, 0.62, p - 0.012, p + 0.012, 0.0, 0.025,
                  (118, 72, 46))
    # The cellar stairs behind their railings.
    guard(model, FR, [(1.17, -1.0), (0.12, -1.0)], 0.0, 0.07, (150, 152, 150),
          closed=False, step=0.25)

    # Two ducts from the plant beside the bays up over the parapet.
    add_block(model, FR, s1, 0.1, -1.09, -0.68, 0.0, 0.1, TIN)
    for p in (-0.97, -0.835):
        for k in range(16):
            q = 0.1 + k * 0.115
            add_frustum(model, FR, 0.035, p, 0.056, 0.052, q, q + 0.115, TIN,
                        n=14)
        bend = [(0.035 - 0.1 * (1 - math.cos(a)), p,
                 1.94 + 0.08 * math.sin(a)) for a in
                (math.pi * k / 8 for k in range(9))]
        for a, b in zip(bend, bend[1:]):
            limb(model, FR, [a, b], 0.1, TIN)
        for q in bend:
            add_spheroid(model, FR, *q, 0.055, TIN, rings=6, n=12)
        add_frustum(model, FR, bend[-1][0], p, 0.055, 0.055, z, 1.94, TIN, n=14)

    # On the roof: the lift house, four coolers and the hoarding.
    h0, h1, top = s0, -0.79, 2.03
    add_block(model, FR, h0, h1, h0, h1, z, top, BRICK, side_shader=wall,
              top_shader=felt(FR, GRAVEL, patch=0.1))
    parapet(model, walls_of(h0, h1, h0, h1, t), top, top + 0.02, BRICK, wall,
            shade(BRICK, 1.1))
    for s in (-0.7, -0.54):
        for p in (-1.07, -0.87):
            add_block(model, FR, s - 0.06, s + 0.06, p - 0.08, p + 0.08,
                      z + 0.02, z + 0.1, TIN, side_color=shade(TIN, 0.85))
            on_wall(model, FR, "s", s + 0.06, (p - 0.035, p + 0.035), 0.05,
                    z + 0.04, z + 0.08, (120, 118, 112))
    p, a0, a1, b0, b1 = -0.12, -1.13, -0.18, z + 0.14, z + 0.46
    blue, steel = (62, 62, 130), (190, 190, 188)
    add_block(model, FR, a0, a1, p - 0.015, p, b0, b1, steel)
    for side, at in (("back p", p), ("p", p - 0.015)):
        plate(model, side, at, box(a0 + 0.03, a1 - 0.03, b0, b1 - 0.02), blue)
        for t0 in (-0.3, -0.48):
            plate(model, side, at, [(t0, b1 - 0.02), (t0 + 0.055, b1 - 0.02),
                                    (t0 - 0.12, b0), (t0 - 0.175, b0)],
                  (160, 134, 40), off=0.012)
    for s in (-0.22, -0.48, -0.77, -1.07):
        limb(model, FR, [(s, p, z), (s, p, b0)], 0.02, steel)
        limb(model, FR, [(s, p - 0.02, b1 - 0.06), (s, p - 0.24, z)], 0.016,
             steel)
        limb(model, FR, [(s, p - 0.14, z + 0.13), (s, p, z + 0.13)], 0.014,
             steel)

    # Paper in bales under two green canopies.
    for p in (0.02, 0.3):
        add_solid(model, *[[FR.world(s, q, h + dz) for s, q, h in
                            ((-1.19, p, 0.27), (-0.93, p, 0.23),
                             (-0.93, p + 0.26, 0.23), (-1.19, p + 0.26, 0.27))]
                           for dz in (0.0, 0.012)], (120, 164, 122),
                  top_shader=seams(FR, (120, 164, 122), pitch=0.06,
                                   across=True))
    for p in (0.01, 0.29, 0.57):
        limb(model, FR, [(-1.19, p, 0.0), (-1.19, p, 0.33)], 0.03, BLACK)
        limb(model, FR, [(-1.19, p, 0.26), (-0.93, p, 0.22)], 0.018, BLACK)
    for k in range(14):
        s, q = -1.12 + 0.13 * (k % 4), 0.08 + 0.17 * (k // 4) + 0.03 * (k % 2)
        add_block(model, FR, s - 0.055, s + 0.055, q - 0.07, q + 0.07, 0.0,
                  0.07 + 0.04 * (k * 5 % 3), shade((128, 104, 78),
                                                 0.85 + 0.1 * (k * 3 % 4)))
    for s, p, a in ((0.24, -0.45, 0), (0.24, 0.17, 90), (0.05, 0.17, 90),
                    (-0.52, 0.44, -90), (-0.92, 0.9, 0), (-0.92, 1.08, 0)):
        delivery_lorry(model, s, p, a)
    # A forklift, and a barrow of the same yellow.
    add_block(model, FR, 0.86, 1.0, 0.68, 0.78, 0.02, 0.1, CAB)
    add_block(model, FR, 0.94, 1.0, 0.66, 0.7, 0.02, 0.17, CAB)
    add_block(model, FR, 0.63, 0.72, 0.88, 0.98, 0.03, 0.1, CAB)
    return model


# --- Concrete works -----------------------------------------------------------

SAND = (204, 166, 112)
MUD = (108, 84, 76)
SILO = (122, 116, 98)
CROWN = (222, 214, 190)
CONCRETE = (142, 138, 118)
DECK = (204, 198, 180)
RAIL = (104, 98, 98)
ORANGE = (242, 134, 12)
WALL = (112, 78, 60)
PLANKS = (124, 88, 68)


def silo_side(fr: Frame, height):
    """Sheets streaked from the rim down, dust thrown up from the ground
    and a few red runs under the rim."""
    base, dust = np.array(SILO, float), np.array(SAND, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = np.arctan2(p, s)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        k = 0.8 + 0.34 * cloud(t * 9, t * 0, 0.3) + 0.06 * n
        rgb = base * k[:, None]
        rgb[n < 0.55 - wz / 0.4] = dust * 0.72
        red = (cloud(t * 9, t * 0, 0.8, 5) > 0.82) \
            & (height - wz < 0.16 * cloud(t * 9, t * 0, 0.12, 2))
        rgb[red] = (120, 62, 54)
        return np.clip(rgb, 0, 255), np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def silo(model, fr: Frame, s, p, r, h):
    f = along(fr, s, p)
    add_frustum(model, f, 0, 0, r, r, 0.0, h, SILO, n=28,
                side_shader=silo_side(f, h))
    add_frustum(model, f, 0, 0, r * 1.01, r * 0.1, h, h + 0.07, CROWN, n=28,
                side_shader=weathered(CROWN, shade(CROWN, 0.92), size=0.3))
    add_frustum(model, f, 0, 0, 0.045, 0.045, h + 0.05, h + 0.1, CROWN, n=10)


def elevator(model, fr: Frame, front, r, ladder):
    """A pair of silos along `s`, the nearer at the origin, and the bucket
    elevator that fills them, on their `front` side: +1 or -1 along `p`."""
    def block(a0, a1, b0, b1, z0, z1, colour, **kw):
        add_block(model, fr, a0, a1, *sorted((front * b0, front * b1)), z0, z1,
                  colour, **kw)

    def ring(a0, a1, b0, b1):
        return rect(a0, a1, front * b0, front * b1)
    silo(model, fr, 0.0, 0.0, r, 0.73)
    silo(model, fr, -0.62, 0.0, 0.3, 0.77)
    coat = render_coat(fr, CONCRETE, stain=0.3)
    block(-0.39, -0.28, 0.2, 0.36, 0.0, 0.75, CONCRETE, side_shader=coat)
    block(-0.41, -0.27, 0.1, 0.38, 0.75, 1.1, CONCRETE, side_shader=coat)
    # The head on its platform, the duct beside it.
    block(-0.5, -0.2, 0.02, 0.42, 1.1, 1.125, DECK)
    guard(model, fr, ring(-0.49, -0.21, 0.03, 0.41), 1.125, 0.12, RAIL)
    block(-0.4, -0.28, 0.1, 0.3, 1.125, 1.29, CONCRETE, side_shader=coat)
    block(-0.4, -0.28, 0.14, 0.27, 1.29, 1.34, shade(DECK, 0.9))
    block(-0.5, -0.43, 0.02, 0.09, 0.75, 1.46, (104, 92, 76),
          side_shader=weathered((104, 92, 76), (66, 58, 48), size=0.1))
    # The walk to the hatch of the nearer silo.
    block(-0.27, 0.06, -0.06, 0.08, 0.84, 0.86, DECK)
    guard(model, fr, ring(-0.26, 0.05, -0.05, 0.07), 0.86, 0.11, RAIL)
    for a in (-0.18, 0.02):
        limb(model, fr, [(a, 0.0, 0.76), (a, 0.0, 0.85)], 0.03, RAIL)
    # A caged ladder.
    b = front * 0.35
    for a in (ladder - 0.03, ladder + 0.03):
        limb(model, fr, [(a, b, 0.0), (a, b, 1.12)], 0.012, (152, 144, 130))
    for k in range(18):
        z = 0.05 + 0.06 * k
        limb(model, fr, [(ladder - 0.03, b, z), (ladder + 0.03, b, z)], 0.012,
             (152, 144, 130))
        if k % 3 == 2:
            guard(model, fr, ring(ladder - 0.035, ladder + 0.035, 0.35, 0.41),
                  z, 0.001, (152, 144, 130), w=0.01, step=9)


def mixer(model, s, p, a):
    f = along(FR, s, p, a)
    back = bonneted(model, f, 0.56, (206, 40, 40))
    lime = (194, 194, 14)
    lean = Frame(f.u, origin=f.world((back - 0.28) / 2, 0, 0)[:2])
    rings = ((-0.13, 0.195, 0.045), (-0.08, 0.17, 0.085), (0.0, 0.155, 0.1),
             (0.07, 0.135, 0.08), (0.11, 0.125, 0.04))
    for (a0, z0, r0), (a1, z1, r1) in zip(rings, rings[1:]):
        at = [[lean.world(q, r * math.cos(t), z + r * math.sin(t)) for t in
               (2 * math.pi * k / 12 for k in range(12))]
              for q, z, r in ((a0, z0, r0), (a1, z1, r1))]
        for k in range(12):
            j = (k + 1) % 12
            add_face(model, [at[0][k], at[0][j], at[1][j], at[1][k]], lime,
                     outward=lean.world((a0 + a1) / 2, 0, (z0 + z1) / 2))
    add_block(model, f, -0.28, -0.22, -0.03, 0.03, 0.08, 0.25, (196, 30, 110))


def excavator(model, s, p):
    """A large tracked digger facing `+s`, its bucket on the ground."""
    f = along(FR, s, p)
    for q in (-0.13, 0.13):
        add_block(model, f, -0.24, 0.24, q - 0.04, q + 0.04, 0.0, 0.085, BLACK)
        add_block(model, f, -0.2, 0.26, q - 0.042, q + 0.042, 0.085, 0.095,
                  (170, 168, 178))
    dark = shade(ORANGE, 0.78)
    add_block(model, f, -0.3, 0.14, -0.14, 0.14, 0.12, 0.27, ORANGE,
              side_color=dark)
    add_block(model, f, -0.302, 0.142, -0.142, 0.142, 0.145, 0.165, BLACK)
    add_block(model, f, 0.0, 0.18, 0.02, 0.14, 0.12, 0.27, ORANGE,
              side_color=dark)
    add_block(model, f, 0.06, 0.185, 0.03, 0.144, 0.18, 0.25, PANE)
    add_block(model, f, -0.24, -0.1, -0.07, 0.07, 0.27, 0.28, dark)
    limb(model, f, [(0.1, -0.05, 0.24), (0.26, -0.05, 0.46),
                    (0.74, -0.05, 0.55)], 0.055, ORANGE)
    limb(model, f, [(0.7, -0.05, 0.58), (0.84, -0.05, 0.12)], 0.045, ORANGE)
    limb(model, f, [(0.3, -0.05, 0.52), (0.72, -0.05, 0.6)], 0.018,
         (104, 112, 140))
    add_solid(model, [f.world(a, b, 0.0) for a, b in rect(0.7, 0.82, -0.12,
                                                         0.02)],
              [f.world(a, b, 0.12) for a, b in rect(0.72, 0.9, -0.13, 0.03)],
              dark)


def garage(model):
    """Brick under a boarded roof: a gable at the back, hipped down to a
    pair of pale doors in front."""
    s0, s1, p0, p1, eave, ridge = -1.13, -0.54, 0.17, 1.02, 0.235, 0.43
    brick = masonry(FR, WALL, h=0.03, w=0.06, vary=0.3)
    add_block(model, FR, s0, s1, p0, p1, 0.0, eave, WALL, side_shader=brick)
    mid, o = (p0 + p1) / 2, 0.06
    a0, a1, b0, b1 = s0 - 0.02, s1 + o, p0 - o, p1 + o
    top = (a1 - 0.36, mid, ridge)
    back, inside = (a0, mid, ridge), FR.world(-0.9, mid, 0.1)
    boards = dict(course=0.05, tab=0.09, vary=0.34)
    for pts, f in (
            (((a0, b0, eave), (a1, b0, eave), top, back), along(FR, 0, mid)),
            (((a0, b1, eave), (a1, b1, eave), top, back), along(FR, 0, mid)),
            (((a1, b0, eave), (a1, b1, eave), top), along(FR, top[0], 0, 90))):
        add_face(model, [FR.world(*q) for q in pts], PLANKS, outward=inside,
                 shader=roofing(f, PLANKS, **boards))
    add_face(model, [FR.world(*q) for q in ((a0, b0, eave), (a0, b1, eave),
                                           back)], PLANKS, outward=inside)
    ring = rect(a0, a1, b0, b1)
    add_prism(model, FR, ring, eave - 0.015, eave, shade(PLANKS, 0.7))
    for p in (0.385, 0.8):
        gateway(model, FR, "s", s1, p, 0.4, 0.21, leaf=(252, 238, 202),
                frame=(74, 46, 34))
    for side, wall, at in (("back p", p1, (-0.68, -0.98)),
                           ("p", p0, (-0.7, -0.96)),
                           ("back s", s0, (0.4, 0.8))):
        on_wall(model, FR, side, wall, at, 0.1, 0.03, 0.18, (122, 62, 18))
    # The dormer.
    s, p = -0.6, 0.5
    add_block(model, FR, s - 0.2, s, p - 0.06, p + 0.06, eave, 0.385,
              (104, 48, 38))
    on_wall(model, FR, "s", s, (p,), 0.05, 0.28, 0.375, (240, 232, 20))
    add_block(model, FR, s - 0.22, s + 0.03, p - 0.08, p + 0.08, 0.385, 0.4,
              (124, 62, 48))


def concretefactory():
    model = Model()
    plot_ground(model, PLOT, DIMS, yard(
        FR, SAND, blotch=0.2, grain=0.14,
        zones=[(0.0, 1.25, 0.06, 1.12, (72, 74, 74)),
               (-0.08, 1.2, 0.45, 1.16, MUD)],
        discs=[(-0.2, -0.15, 0.42, MUD), (0.4, -0.1, 0.24, MUD)],
        lines=[(s, 0.0, s, HP, 0.022, (74, 82, 112)) for s in (-0.33, -0.46)]))
    elevator(model, along(FR, 0.87, -0.55), 1, 0.325, -0.46)
    elevator(model, along(FR, -0.93, -0.33, 90), -1, 0.3, -0.18)

    # The water tower, a railing round its top.
    stone = weathered((206, 194, 168), (134, 122, 98), size=0.07)
    s, p = 0.52, -1.02
    lathe(model, FR, s, p, [(z, r, (168, 158, 134)) for z, r in (
        (0.0, 0.07), (0.95, 0.06), (1.1, 0.085), (1.22, 0.15), (1.3, 0.21),
        (1.38, 0.225), (1.46, 0.2), (1.53, 0.15), (1.56, 0.12), (1.56, 0))],
        side_shader=stone, top_shader=stone)
    railing(model, FR, s, p, 0.14, 1.54, 0.12, RAIL)
    # The blue tank on its legs.
    s, p, blue = -0.12, -0.92, (104, 104, 176)
    for a, b in rect(-0.08, 0.08, -0.08, 0.08):
        limb(model, FR, [(s + a, p + b, 0.0), (s + a, p + b, 0.85)], 0.025,
             shade(blue, 0.6))
    lathe(model, FR, s, p, [(0.8, 0.05, blue), (0.86, 0.11, blue),
                            (1.02, 0.11, blue)], material=METAL)
    add_spheroid(model, FR, s, p, 1.02, 0.11, blue, dome=True, rise=0.8,
                 rings=5, material=METAL)
    # The tank on its side, on trestles.
    lying_tank(model, FR, 0.95, -1.07, 0.21, 0.36, 0.13, (150, 150, 172),
               cap=0.1)
    for s in (0.8, 1.08):
        for q in (-1.16, -0.98):
            limb(model, FR, [(s, q, 0.0), (s, q, 0.14)], 0.025, (66, 48, 46))
        limb(model, FR, [(s, -1.18, 0.1), (s, -0.96, 0.1)], 0.025, (66, 48, 46))

    garage(model)
    brick = masonry(FR, WALL, h=0.03, w=0.06, vary=0.3)
    e, t = 1.2, 0.02
    for r in ((e - t, e + t, 0.26, 1.17), (-0.1, e, 1.17 - t, 1.17 + t),
              (-0.1 - t, -0.1 + t, 0.34, 1.17), (0.54 - t, 0.54 + t, 0.5, 1.17),
              (-1.2, -0.52, 1.19 - t, 1.19 + t), (-1.22, -1.18, 0.12, 1.2)):
        add_block(model, FR, *r, 0.0, 0.17, WALL, side_shader=brick)
        add_block(model, FR, *r, 0.17, 0.176, (156, 112, 96))
    pile(model, FR, 0.86, 0.8, 0.3, 0.2, (176, 166, 158))
    pile(model, FR, 0.22, 0.82, 0.27, 0.17, (158, 138, 110))
    excavator(model, 0.29, 0.21)
    mixer(model, -0.16, -0.2, 90)
    return model


# --- Food processing ----------------------------------------------------------

RED_BRICK = (184, 142, 132)
COPING = (128, 112, 106)
BAND = (112, 116, 112)
ROOF = (142, 138, 128)
DUCT = (178, 182, 202)
FACTORY_GLASS = (96, 106, 146)


def grass_rim(tarmac):
    """Tarmac under the plant, grass along the edges where no lorry
    turns."""
    ground = yard(FR, tarmac, blotch=0.4, grain=0.12)
    grass = yard(FR, (104, 114, 40), blotch=0.4, grain=0.3)

    def shader(wx, wy, sx, sy):
        s, p = FR.local(wx, wy)
        rgb, keep = ground(wx, wy, sx, sy)
        ragged = 0.09 + 0.07 * cloud(s, p, 0.08)
        near = np.minimum(HS - np.abs(s), HP - np.abs(p)) < ragged
        gate = np.minimum(s, p) > 0.55
        rgb[near & ~gate] = grass(wx, wy, sx, sy)[0][near & ~gate]
        return rgb, keep
    return shader


def trailer(model, s, p):
    """A box trailer along `p`, on its wheels and its rest."""
    f, l, w = along(FR, s, p, 90), 0.31, 0.08
    white = (228, 230, 216)
    add_block(model, f, -l, l, -w, w, 0.07, 0.235, white,
              side_shader=render_coat(f, white))
    add_block(model, f, -l, l, -w * 0.7, w * 0.7, 0.235, 0.25, (214, 218, 210))
    add_block(model, f, l, l + 0.004, -w * 0.9, w * 0.9, 0.08, 0.225,
              (150, 150, 184))
    wheels(model, f, (-l + 0.06, -l + 0.14), w * 0.9, 0.035)
    for q in (-w * 0.7, w * 0.7):
        limb(model, f, [(l - 0.08, q, 0.0), (l - 0.08, q, 0.08)], 0.02, BLACK)


def food_roof(model, z):
    """What stands on the roof of the plant, `z` high."""
    brick = masonry(FR, RED_BRICK, h=0.024, w=0.05, vary=0.25)

    def shaft(s0, s1, p0, p1, h):
        add_block(model, FR, s0, s1, p0, p1, z, z + h, RED_BRICK,
                  side_shader=brick)
        for q in (h - 0.05, h - 0.015):
            add_block(model, FR, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01,
                      z + q, z + q + 0.02, BAND)

    def cylinder(s, p, r, z0, z1, colour, **kw):
        add_frustum(model, FR, s, p, r, r, z + z0, z + z1, colour, n=12, **kw)
    shaft(0.67, 0.77, -0.96, -0.77, 0.43)
    add_block(model, FR, 0.68, 0.76, -0.95, -0.78, z + 0.435, z + 0.44, BLACK)
    shaft(0.7, 0.8, -0.43, -0.33, 0.38)
    # The aerial, painted for aircraft.
    red, white, foot = (226, 50, 50), (246, 246, 246), 0.38
    for top, w, colour in ((0.54, 0.05, red), (0.7, 0.05, white),
                           (0.86, 0.05, red), (1.03, 0.022, white),
                           (1.21, 0.022, red), (1.33, 0.022, white)):
        limb(model, FR, [(0.75, -0.38, z + foot), (0.75, -0.38, z + top)], w,
             colour)
        foot = top
    add_spheroid(model, FR, 0.75, -0.38, z + foot, 0.02, red, rings=4, n=8)
    # The water tank on its legs.
    for a, b in rect(0.42, 0.56, -0.96, -0.82):
        limb(model, FR, [(a, b, z), (a, b, z + 0.28)], 0.022, (62, 58, 54))
    cream = (214, 204, 172)
    cylinder(0.49, -0.89, 0.115, 0.28, 0.47, cream, side_shader=weathered(
        cream, (170, 152, 118), size=0.1))
    add_frustum(model, FR, 0.49, -0.89, 0.115, 0.03, z + 0.47, z + 0.5,
                (176, 140, 110), n=12)
    # Three flues on a plinth of their own.
    shaft(-0.225, 0.075, -0.325, -0.115, 0.16)
    for s in (0.03, -0.075, -0.18):
        cylinder(s, -0.23, 0.03, 0.16, 0.39, (218, 216, 204))
        cylinder(s, -0.23, 0.031, 0.39, 0.43, BLACK)
        cylinder(s, -0.23, 0.03, 0.43, 0.45, (112, 22, 22))
    # Skylights: a blue one and a row of white frames, each leaning back
    # from its low edge.
    for f, length, depth, bar, glass in (
            (along(FR, -0.25, -0.54), 0.67, 0.14, (124, 136, 176),
             (76, 88, 132)),
            (along(FR, -0.62, 0.32, -90), 0.94, 0.16, (232, 228, 230),
             (164, 152, 156))):
        foot = rect(0.0, length, -depth, 0.0)
        add_solid(model, [f.world(a, b, z) for a, b in foot],
                  [f.world(a, b, z + (0.01 if b == 0 else 0.11))
                   for a, b in foot], bar,
                  top_shader=glazing(f, glass, bar, s=0.094, p=depth, w=0.2))
    # Coolers of rusty sheet on slabs.
    for p in (-0.43, -0.125, 0.18):
        add_block(model, FR, -0.62, -0.45, p - 0.085, p + 0.085, z, z + 0.02,
                  (150, 88, 66))
        cylinder(-0.535, p, 0.06, 0.02, 0.11, (182, 86, 42))
        cylinder(-0.535, p, 0.064, 0.11, 0.135, (108, 116, 114))
    # Ducts along the back wall.
    add_block(model, FR, -0.9, -0.05, -0.99, -0.92, z + 0.02, z + 0.09, DUCT)
    add_block(model, FR, -0.98, -0.84, -0.99, -0.84, z, z + 0.13, DUCT)
    add_block(model, FR, -0.12, -0.05, -0.99, -0.72, z + 0.02, z + 0.09, DUCT)
    for s in (-0.34, -0.26, -0.18, -0.1):
        limb(model, FR, [(s, -0.78, z), (s, -0.78, z + 0.06),
                         (s, -0.92, z + 0.06)], 0.018, DUCT)
    # Louvred hoods, goosenecks, a hatch and small vents.
    for p in (-0.4, -0.29, -0.18):
        add_block(model, FR, 0.21, 0.31, p - 0.03, p + 0.03, z, z + 0.13,
                  (136, 112, 88))
        add_block(model, FR, 0.2, 0.32, p - 0.04, p + 0.04, z + 0.13, z + 0.155,
                  (96, 74, 48))
    add_block(model, FR, 0.5, 0.66, -0.36, -0.24, z + 0.03, z + 0.06,
              (214, 218, 210))
    for s in (0.52, 0.62, 0.72, 0.82):
        limb(model, FR, [(s, -0.17, z), (s, -0.17, z + 0.08),
                         (s, -0.12, z + 0.08), (s, -0.12, z + 0.05)], 0.018,
             (156, 164, 172))
    for s, p in ((0.86, -0.83), (0.86, -0.72), (0.86, -0.61), (-0.88, -0.72),
                 (-0.38, 0.29)):
        cylinder(s, p, 0.015, 0.0, 0.04, DUCT)
        add_spheroid(model, FR, s, p, z + 0.05, 0.03, (220, 222, 240), rings=4,
                     n=8)
    for s, p in ((-0.72, 0.52), (-0.38, 0.14), (-0.38, 0.38), (0.9, -0.5)):
        cylinder(s, p, 0.015, 0.0, 0.09, (200, 202, 222))
    for p in (-0.1, -0.02, 0.06, 0.14):
        add_block(model, FR, -0.92, -0.84, p - 0.025, p + 0.025, z, z + 0.035,
                  (150, 160, 134))


def food_processing_plant():
    model = Model()
    plot_ground(model, PLOT, DIMS, grass_rim((92, 82, 76)))
    s0, s1, inner = -1.12, 1.114, -0.09
    p0, p1, mid = -1.13, 1.15, 0.106
    floor, top, t = 1.4, 1.49, 0.085
    wall = streaked(FR, masonry(FR, RED_BRICK, h=0.024, w=0.055, vary=0.22),
                    (92, 64, 70), length=0.09, h=0.05, share=0.3)
    for r in (rect(s0, s1, p0, mid), rect(s0, inner, mid, p1)):
        add_prism(model, FR, r, 0.0, floor, RED_BRICK, side_shader=wall,
                  top_shader=felt(FR, ROOF))
    parapet(model, ((s0, s1, p0, p0 + t), (s0, s0 + t, p0, p1),
                    (s1 - t, s1, p0, mid), (inner - t, s1, mid - t, mid),
                    (inner - t, inner, mid, p1), (s0, inner, p1 - t, p1)),
            floor, top, RED_BRICK, wall, COPING)
    plan = [(s0, p0), (s1, p0), (s1, mid), (inner, mid), (inner, p1), (s0, p1)]
    for (a, b), (c, d) in edges(plan):
        for z in (1.43, 1.47):
            limb(model, FR, [(a, b, z), (c, d, z)], 0.018, BAND)
    food_roof(model, floor)

    panes = curtain(FR, FACTORY_GLASS, (76, 82, 112), t=0.052, z=0.065,
                    z0=0.02, bar=0.2, lit=0.35)
    rows = ((0.255, 0.52, 0.0), (0.575, 0.84, 0.0), (0.92, 1.1, 0.17))
    for side, at_wall, at in (
            ("s", s1, (-0.78, -0.27)), ("s", inner, (0.475, 0.875)),
            ("back p", mid, (0.87, 0.46)), ("back p", p1, (-0.34, -0.75)),
            ("back s", s0, (-0.83, -0.4, 0.03, 0.46, 0.85)),
            ("p", p0, (-0.85, -0.42, 0.01, 0.44, 0.85))):
        for c in at:
            a, b = c - 0.15, c + 0.15
            for z0, spring, rise in rows:
                plate(model, side, at_wall, arched(a, b, z0, spring, rise)
                      if rise else box(a, b, z0, spring), FACTORY_GLASS,
                      shader=panes)
                on_wall(model, FR, side, at_wall, (c,), 0.32, z0 - 0.02, z0,
                        (136, 134, 134), 0.012)

    # The loading dock, and a door on the street.
    add_block(model, FR, 0.22, 1.02, mid, 0.25, 0.0, 0.08, BAND,
              side_color=(108, 72, 66))
    on_wall(model, FR, "back p", mid, (0.92, 0.62, 0.32), 0.17, 0.08, 0.235,
            (132, 146, 152))
    gateway(model, FR, "back p", p1, -0.93, 0.17, 0.24, leaf=(92, 106, 116),
            frame=(48, 40, 46))
    # Creeper on the wing's foot.
    for k in range(26):
        p, h = 0.14 + 0.038 * k, 0.05 + 0.03 * (k * 7 % 5)
        h *= 1.3 - 0.6 * k / 26
        add_block(model, FR, inner, inner + 0.025, p - 0.02, p + 0.02, 0.0, h,
                  (104, 50, 46), side_shader=foliage((104, 50, 46)))
    trailer(model, 0.66, 0.6)
    trailer(model, 0.33, 0.6)
    return model


# --- Car dealer ---------------------------------------------------------------

PLASTER = (222, 176, 98)
TAR = (66, 66, 68)
LINE = (190, 178, 20)
LAWN = (98, 112, 40)
SHOP_GLASS = (192, 190, 214)
FRAME_GREY = (134, 132, 134)
SIGN_RED = (226, 20, 10)
PURPLE = (124, 10, 178)


def poster(model, side, wall, c):
    """A car on a white flash across a red board."""
    a, b, z0, z1 = c - 0.08, c + 0.08, 0.08, 0.27
    # `t` grows to the left on a wall that faces `+p`.
    k = 1 if side == "s" else -1
    plate(model, side, wall, box(a, b, z0, z1), SIGN_RED)
    plate(model, side, wall, [
        (c - k * 0.08, z0 + 0.06), (c + k * 0.08, z0),
        (c + k * 0.08, z0 + 0.12), (c - k * 0.08, z1)], (255, 255, 255), off=0.01)
    plate(model, side, wall, [
        (c - 0.06, 0.14), (c + 0.06, 0.14), (c + 0.05, 0.175),
        (c - 0.03, 0.195)], (22, 60, 102), off=0.014)


def shop_window(model, side, wall, c, w, z0, z1, leaves, glass=SHOP_GLASS):
    on_wall(model, FR, side, wall, (c,), w, z0, z1, FRAME_GREY)
    n = w / leaves
    on_wall(model, FR, side, wall, [c + n * (k - (leaves - 1) / 2)
                                    for k in range(leaves)], n - 0.022,
            z0 + 0.015, z1 - 0.015, glass, 0.01)


def tow_truck(model, s, p):
    """An orange breaker's lorry headed along `s`, a car on its hook."""
    f, orange = along(FR, s, p), (226, 112, 60)
    back = bonneted(model, f, 0.44, orange)
    add_block(model, f, -0.22, back - 0.01, -0.07, 0.07, 0.05, 0.09, orange)
    for q in (-0.03, 0.03):
        limb(model, f, [(back - 0.05, q, 0.09), (-0.24, q, 0.22)], 0.018,
             (62, 92, 150))
        limb(model, f, [(-0.12, q, 0.09), (-0.13, q, 0.17)], 0.018,
             (62, 92, 150))
    limb(model, f, [(-0.24, 0.0, 0.22), (-0.26, 0.0, 0.06)], 0.012, BLACK)
    motorcar(model, f, -0.4, 0.0, (240, 142, 10))


def autoshop3():
    model = Model()
    s0, s1, p0, p1, cut, eave = -1.06, -0.166, -1.17, 0.565, 0.13, 0.42
    kerb = (146, 146, 142)
    beds = [(0.96, HS, -HP, -0.35), (0.0, HS, -HP, -1.1),
            (1.08, HS, 0.44, HP), (0.17, HS, 1.1, HP), (-HS, -0.7, 1.1, HP)]
    t = 0.026
    out = [(a0 - (t if a0 > -HS else 0), a1 + (t if a1 < HS else 0),
            b0 - (t if b0 > -HP else 0), b1 + (t if b1 < HP else 0), kerb)
           for a0, a1, b0, b1 in beds]
    inside = [(a0 if a0 > -HS else -HS + t, min(a1, HS - t),
               b0 if b0 > -HP else -HP + t, min(b1, HP - t), LAWN)
              for a0, a1, b0, b1 in beds]
    stalls = [(-0.14, p, 0.28, p) for p in (-1.05, -0.86, -0.61, -0.255,
                                            -0.025, 0.44)] \
        + [(0.64, p, 1.04, p) for p in (0.45, 0.68, 0.9)] \
        + [(-1.17, 0.88, -0.78, 0.88)]
    hatch = [(-0.14, -0.61, -0.14, -0.255), (0.28, -0.61, 0.28, -0.255)] \
        + [(max(-0.14, -0.14 + d), -0.61 + max(0.0, -d),
            min(0.28, -0.14 + d + 0.355), -0.61 + min(0.355, 0.42 - d))
           for d in np.arange(-0.28, 0.42, 0.07)]
    plot_ground(model, PLOT, DIMS, yard(
        FR, TAR, blotch=0.7, grain=0.12, zones=out + inside,
        discs=[(0.07, -0.43, 0.13, (46, 46, 46))],
        lines=[(*v, 0.018, LINE) for v in stalls + hatch]))

    coat = render_coat(FR, PLASTER)
    plan = [(s0, p0), (s1, p0), (s1, p1 - cut), (s1 - cut, p1), (s0, p1)]
    grey = (110, 110, 110)
    add_prism(model, FR, plan, 0.0, 0.4, PLASTER, side_shader=coat,
              top_shader=felt(FR, (104, 104, 104), patch=0.2))
    # Purple under red, and the grey fascia that hides the roof's edge.
    centre = ((s0 + s1) / 2, (p0 + p1) / 2)
    for (a, b), (c, d) in edges(plan):
        n = np.array((d - b, a - c)) / math.dist((a, b), (c, d))
        if n @ (np.array((a, b)) - centre) < 0:
            n = -n
        for z0, z1, colour, o in ((0.3, 0.335, PURPLE, 0.008),
                                  (0.335, 0.36, SIGN_RED, 0.01),
                                  (0.36, eave, grey, 0.012)):
            add_prism(model, FR, [tuple(at + k * n) for at, k in (
                ((a, b), o), ((c, d), o), ((c, d), -0.04), ((a, b), -0.04))],
                      z0, z1, colour)

    for side, wall, c in (("s", s1, -1.0), ("back p", p1, -0.89),
                          ("back s", s0, -0.95), ("p", p0, -0.35)):
        poster(model, side, wall, c)
    shop_window(model, "s", s1, -0.78, 0.21, 0.07, 0.285, 3)
    shop_window(model, "s", s1, -0.135, 0.33, 0.03, 0.29, 3)
    shop_window(model, "s", s1, 0.29, 0.21, 0.07, 0.285, 2)
    shop_window(model, "back p", p1, -0.42, 0.18, 0.07, 0.285, 2)
    shop_window(model, "back p", p1, -0.67, 0.21, 0.1, 0.29, 4, (84, 74, 66))
    for c in (-0.6, -0.15, 0.3):
        shop_window(model, "back s", s0, c, 0.24, 0.1, 0.285, 3)
    shop_window(model, "p", p0, -0.75, 0.24, 0.1, 0.285, 3)
    # The workshop, open, a lift and a tyre rack in the dark of it.
    on_wall(model, FR, "s", s1, (-0.435,), 0.21, 0.0, 0.29, (62, 54, 50))
    on_wall(model, FR, "s", s1, (-0.49, -0.38), 0.025, 0.05, 0.27,
            (26, 84, 132), 0.01)
    on_wall(model, FR, "s", s1, (-0.45,), 0.05, 0.12, 0.17, (190, 142, 30),
            0.012)
    # The door across the corner.
    a, b = np.array((s1, p1 - cut)), np.array((s1 - cut, p1))
    f = along(FR, *((a + b) / 2), 45)
    add_block(model, f, 0.0, 0.05, -0.085, 0.085, 0.0, 0.015, (150, 150, 150))
    for off, w, z0, z1, colour in ((0.006, 0.085, 0.015, 0.28, FRAME_GREY),
                                   (0.01, 0.07, 0.23, 0.27, (90, 78, 70)),
                                   (0.01, 0.032, 0.025, 0.215, SHOP_GLASS)):
        for q in ((-0.037, 0.037) if w < 0.05 else (0.0,)):
            add_block(model, f, -0.01, off, q - w, q + w, z0, z1, colour)

    # The sign, lamps along its top, on the roof behind the front.
    s, c, half = -0.27, -0.42, 0.46
    z0 = eave
    add_block(model, FR, s - 0.03, s, c - half, c + half, z0, z0 + 0.21,
              (255, 255, 255))
    add_block(model, FR, s - 0.03, s + 0.002, c - half, c - half + 0.3,
              z0 + 0.21, z0 + 0.235, SIGN_RED)
    add_block(model, FR, s - 0.03, s + 0.004, c + half - 0.3, c + half,
              z0 - 0.01, z0 + 0.02, SIGN_RED)
    for facing, wall in ((1, s), (-1, s - 0.03)):
        wall_sign(model, FR, "AUTO SHOP", (c, wall), "p", facing, z0 + 0.035,
                  dot=0.0185, ink=(24, 66, 108), board=(255, 255, 255),
                  off=0.006, pad=1)
    for k in range(9):
        p = c - half + 0.06 + 0.1 * k
        add_block(model, FR, s, s + 0.03, p - 0.018, p + 0.018, z0 + 0.215,
                  z0 + 0.232, (250, 240, 70))
    for p in (c - half + 0.02, c + half - 0.02):
        limb(model, FR, [(s - 0.03, p, z0 + 0.17), (s - 0.2, p, 0.4)], 0.02,
             BLACK)
    add_block(model, FR, -0.84, -0.69, 0.13, 0.31, 0.4, 0.5, (176, 174, 172),
              side_color=(122, 92, 68))
    add_frustum(model, FR, -0.6, -0.98, 0.045, 0.045, 0.4, 0.47, (62, 62, 24))
    add_spheroid(model, FR, -0.6, -0.98, 0.5, 0.075, (84, 86, 30), rise=0.7)
    limb(model, FR, [(-0.87, -0.66, 0.4), (-0.87, -0.66, 0.52)], 0.022,
         (164, 164, 164))

    motorcar(model, FR, 0.07, -0.73, (184, 26, 28), kind="old")
    motorcar(model, FR, -0.92, 0.75, (236, 236, 236), kind="old")
    tow_truck(model, 0.52, 0.33)
    for s, p, colour, lid in ((0.07, -1.02, (10, 100, 176), BLACK),
                              (-0.42, 0.66, (10, 130, 96), (16, 150, 112))):
        add_block(model, FR, s - 0.09, s + 0.09, p - 0.05, p + 0.05, 0.015,
                  0.11, colour)
        add_block(model, FR, s - 0.08, s + 0.08, p - 0.045, p + 0.045, 0.11,
                  0.12, lid)
    # Racks of tyres on the verge.
    blue = (8, 74, 138)
    for s, p in ((0.7, -1.0), (0.88, -0.86), (1.03, -0.55)):
        for z in (0.03, 0.075, 0.12):
            add_block(model, FR, s - 0.03, s + 0.03, p - 0.09, p + 0.09, z,
                      z + 0.012, blue)
        for q in (-0.09, -0.03, 0.03, 0.09):
            for d in (-0.03, 0.03):
                limb(model, FR, [(s + d, p + q, 0.0), (s + d, p + q, 0.14)],
                     0.014, blue)
        for q in (-0.06, 0.0, 0.06):
            add_block(model, FR, s - 0.02, s + 0.02, p + q - 0.02, p + q + 0.02,
                      0.087, 0.115, BLACK)
    for s, p in ((1.11, -1.11), (1.1, -0.76), (1.16, 0.65)):
        fir(model, FR, s, p, 0.36, r=0.1, colour=(74, 128, 24))
    street_lamp(model, FR, 1.18, 1.18, 0.34, a=180, arm=0.05)
    return model


# --- Dairy --------------------------------------------------------------------

LIME_WASH = (250, 247, 245)
RIBBED = (110, 102, 92)
STEEL_WHITE = (222, 224, 232)
TIMBER = (160, 100, 54)
EDGE = (176, 168, 10)


def fan(model, s, p, z, phase):
    """Four blades in a ring; three phases turn one into the next."""
    add_frustum(model, FR, s, p, 0.115, 0.105, z - 0.02, z + 0.02,
                (176, 176, 184), n=20)
    add_frustum(model, FR, s, p, 0.085, 0.085, z + 0.02, z + 0.022,
                (62, 92, 72), n=20)
    for k in range(4):
        a = math.pi / 2 * (k + phase / 3)
        at = [(s, p)] + [(s + 0.082 * math.cos(a + d),
                          p + 0.082 * math.sin(a + d)) for d in (0, 0.45, 0.9)]
        add_face(model, [FR.world(*q, z + 0.026) for q in at],
                 (112, 178, 126), outward=FR.world(s, p, 0))
    add_frustum(model, FR, s, p, 0.018, 0.018, z + 0.02, z + 0.034,
                (206, 214, 210), n=8)


def dairy(phase):
    model = Model()
    plot_ground(model, PLOT, DIMS, yard(
        FR, (134, 134, 140), setts=0.05, blotch=0.06, grain=0.04,
        zones=[(-0.6, 0.2, 0.3, HP, (72, 72, 78))]))
    # The hall across `p`: a low arch, a raised one over its middle.
    s0, s1, mid, half, lift = -1.23, 1.23, -0.37, 0.85, 0.3
    d0, d1 = -0.65, 0.2         # the dock, let into the wall
    eave, low, high, crown = 0.455, 0.74, 0.842, 0.88
    # Half of the gable's outline, `(across, z)` from the eave to the crown.
    bow = math.radians(62)
    flank = [(half - (half - lift) * (1 - math.cos(a)) / (1 - math.cos(bow)),
              eave + (low - eave) * math.sin(a) / math.sin(bow))
             for a in (bow * k / 7 for k in range(8))]
    middle = [(lift * (1 - k / 4), high + (crown - high)
               * (1 - (1 - k / 4) ** 2)) for k in range(5)]
    coat = render_coat(FR, LIME_WASH, stain=0.08)
    for side in (-1, 1):
        for part in (flank, middle):
            for (q0, z0), (q1, z1) in zip(part, part[1:]):
                ring = [(s, mid + side * q, z) for s, q, z in (
                    (s0 - 0.015, q0, z0), (s1 + 0.015, q0, z0),
                    (s1 + 0.015, q1, z1), (s0 - 0.015, q1, z1))]
                add_solid(model, *[[FR.world(s, p, z + dz) for s, p, z in ring]
                                   for dz in (0.0, 0.018)], shade(RIBBED, 0.6),
                          top_shader=seams(FR, RIBBED, pitch=0.075))
        wall = "back p" if side > 0 else "p"
        for part in ((box(s0, s1, 0.0, eave),) if side < 0 else
                     (box(s0, d0, 0.0, eave), box(d1, s1, 0.0, eave),
                      box(d0, d1, 0.27, eave))):
            plate(model, wall, mid + side * half, part, LIME_WASH, off=0.0,
                  shader=coat)
        plate(model, wall, mid + side * lift, box(s0, s1, low, high),
              (236, 234, 238), off=0.0)
        for k in range(8):
            s = -1.085 + 0.31 * k
            plate(model, wall, mid + side * lift,
                  box(s - 0.07, s + 0.07, 0.768, 0.832), (236, 232, 226),
                  off=0.004)
            plate(model, wall, mid + side * lift,
                  box(s - 0.055, s + 0.055, 0.78, 0.82), (74, 68, 62),
                  off=0.008)
    outline = [(half, 0.0)] + flank + middle
    outline += [(-q, z) for q, z in reversed(outline)]
    blue = curtain(FR, (44, 54, 196), (172, 172, 204), t=0.052, z=0.075,
                   z0=0.215, bar=0.2, lit=0.4)
    for side, wall in (("s", s1), ("back s", s0)):
        for (q0, z0), (q1, z1) in zip(outline, outline[1:]):
            plate(model, side, wall, [(mid, 0.0), (mid + q0, z0),
                                      (mid + q1, z1)], LIME_WASH, off=0.0,
                  shader=coat)
        for c, w, z1, rise in ((-0.87, 0.25, 0.36, 0.07), (-0.515, 0.16, 0.56,
                               0.05), (-0.24, 0.16, 0.56, 0.05),
                               (0.1, 0.25, 0.36, 0.07)):
            plate(model, side, wall, arched(c - w / 2, c + w / 2, 0.215, z1,
                                            rise), (44, 54, 196), shader=blue)

    for c in (-1.0, -0.6, -0.2, 0.2, 0.6, 1.0):
        plate(model, "p", mid - half,
              arched(c - 0.1, c + 0.1, 0.14, 0.28, 0.06), (44, 54, 196),
              shader=blue)

    # On the roof: two fans, four cowls and two flues.
    for s in (0.7, 0.215):
        fan(model, s, -0.4, crown + 0.01, phase)
    for s, h, colour in ((1.06, 0.07, (110, 156, 176)), (-0.285, 0.1,
                         (66, 172, 216)), (-0.53, 0.1, (66, 172, 216)),
                         (-0.75, 0.1, (66, 172, 216))):
        lathe(model, FR, s, -0.38, [
            (crown, 0.022, colour), (crown + h, 0.022, colour),
            (crown + h, 0.038, colour), (crown + h + 0.03, 0.036, colour),
            (crown + h + 0.045, 0.0, colour)], n=12)
    for p in (-0.49, -0.225):
        limb(model, FR, [(-1.05, p, 0.86), (-1.05, p, 1.02)], 0.04,
             (172, 170, 172))
        limb(model, FR, [(-1.05, p, 1.02), (-1.05, p, 1.1)], 0.042,
             (74, 72, 74))

    # The street side: a door over a ramp, two oval windows, the dock.
    wall = mid + half
    plate(model, "back p", wall, arched(0.84, 1.01, 0.1, 0.22, 0.05),
          (92, 88, 92))
    add_solid(model, [FR.world(s, p, 0.0) for s, p in rect(0.83, 1.02, wall,
                                                          0.78)],
              [FR.world(s, p, 0.1 if p == wall else 0.005)
               for s, p in rect(0.83, 1.02, wall, 0.78)], TIMBER,
              top_shader=seams(FR, TIMBER, pitch=0.05, across=True),
              side_color=(206, 200, 190))
    for s in (0.65, 0.455):
        for r, colour, off in ((1.25, (240, 238, 232), 0.005),
                               (1.0, (74, 68, 62), 0.009)):
            plate(model, "back p", wall, [
                (s + 0.05 * r * math.cos(a), 0.195 + 0.035 * r * math.sin(a))
                for a in (2 * math.pi * k / 12 for k in range(12))], colour,
                off=off)
    add_block(model, FR, 0.89, 0.95, wall, wall + 0.02, 0.3, 0.32,
              (240, 226, 90))
    plate(model, "back p", 0.18, box(d0, d1, 0.0, 0.27), (116, 114, 120),
          off=0.0)
    for side, s in (("s", d0), ("back s", d1)):
        plate(model, side, s, box(0.18, wall, 0.0, 0.27), (206, 204, 208),
              off=0.0)
    for r in ((d0, d1, 0.18, 0.34), (0.19, 0.32, wall, 1.1),
              (d0, -0.59, 0.34, wall), (-0.72, -0.59, wall, 1.1)):
        add_block(model, FR, *r, 0.0, 0.02, BLACK)
        add_block(model, FR, *r, 0.02, 0.055, EDGE)
        a0, a1, b0, b1 = r
        add_block(model, FR, a0 + 0.012, a1 - 0.012, b0, b1 - 0.012, 0.055,
                  0.06, TIMBER, top_shader=seams(FR, TIMBER, pitch=0.045,
                                                 across=b1 > 1))
    for s, strokes in ((-0.05, (0.0,)), (-0.34, (-0.022, 0.022))):
        plate(model, "back p", wall, box(s - 0.06, s + 0.06, 0.325, 0.44),
              (178, 222, 30), off=0.008)
        for q in strokes:
            plate(model, "back p", wall, box(s + q - 0.01, s + q + 0.01, 0.35,
                                             0.415), (104, 40, 104), off=0.012)
    # The milk tanks, piped to the hall.
    for p in (0.61, 0.89):
        add_frustum(model, FR, -0.85, p, 0.11, 0.11, 0.0, 0.5, STEEL_WHITE,
                    n=20, material=METAL)
        add_spheroid(model, FR, -0.85, p, 0.5, 0.11, STEEL_WHITE, dome=True,
                     rise=0.55, rings=5, n=20, material=METAL)
        wall_sign(model, FR, "M", (p, -0.74), "p", 1, 0.3, dot=0.024,
                  ink=(56, 146, 178), board=None, off=0.004)
    for z in (0.13, 0.18):
        limb(model, FR, [(-0.735, wall, z), (-0.735, 0.92, z)], 0.014,
             (206, 196, 196))
    return model


SITES = {
    "autoshop3": Site("autoshop3", DIMS, autoshop3, PLOT),
    "publisher": Site("publisher", DIMS, publisher, PLOT),
    "food_processing_plant": Site("food_processing_plant", DIMS,
                                  food_processing_plant, PLOT),
    "dairy": Site("dairy", DIMS, dairy, PLOT, phases=3, frame_ms=300),
    "Concretefactory": Site("concretefactory", DIMS, concretefactory, PLOT),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
