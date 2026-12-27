"""What the five red-brick town halls are made of.  They are one building
that grows, so every part has one size and the halls differ in how many
of them they have (`hall.py`).

A part stands by the corner `(S1, P1)` of the hall, where pak128 drew the
nearest one: the portal left of it, later the tower on it."""
from __future__ import annotations

import math
from itertools import product

import numpy as np

from tools.threed.building_kit import wall_quad
from tools.threed.laid import bricks, fieldstone, slates
from tools.threed.panes import SomeLit, pane
from tools.threed.plot import (
    CORNERS, arches, guard, lathe, limb, on_wall)
from tools.threed.props import along, plot_of, shade
from tools.threed.sights import arch_curve, archway
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_solid)
from tools.threed.special_colours import WINDOW_GREY
from tools.threed.textures import cloud, render_coat

DIMS = (2, 2)
PLOT = plot_of(DIMS, (120, 1.24, 1.24))
FR = PLOT[0]
E = 1.24

BRICK = (254, 94, 62)
CREAM, IVORY = (266, 258, 200), (300, 294, 268)
ASHLAR = (176, 172, 166)
SLATE = (160, 160, 158)
GLASS, NIGHT = (92, 82, 92), (62, 56, 52)
# A few are lit, as pak128 had it.
SOME = SomeLit(0.25, GLASS, WINDOW_GREY)
GREEN, COPPER = (0, 120, 6), (128, 176, 142)

# Heights: the plinth, the band on it, the two storeys above, and what
# the taller halls have as a third.
PLINTH, BAND = 0.245, 0.31
LOW, HIGH = (0.33, 0.54), (0.68, 0.87)
LEDGE, THIRD = (0.9, 0.98), (1.02, 1.19)
EAVE, TALL_EAVE = 0.92, 1.27
PITCH = 1.48
STRIPES = (0.35, 0.39, 0.57, 0.61, 0.65, 1.0, 1.04, 1.2)


def coat(top):
    """Paints a wall by its height: ashlar, a cream band, bricks with
    cream courses, and a cream frieze below `top`."""
    upper = bricks(FR, BRICK)
    lower = render_coat(FR, ASHLAR, stain=0.25)
    cream = np.array(CREAM, float)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = upper(wx, wy, sx, sy, wz)
        s, p = FR.local(wx, wy)
        k = (0.92 + 0.12 * cloud(s + p, wz, 0.05))[:, None]
        pale = (wz < BAND) | (wz > top - 0.05)
        for z in STRIPES:
            pale |= np.abs(wz - z) < 0.008
        rgb = np.where(pale[:, None], cream * k, rgb)
        low = wz < PLINTH
        rgb[low] = lower(wx, wy, sx, sy, wz)[0][low]
        return rgb, keep
    shader.wants_z = True
    return shader


def wing(model, s0, s1, p0, p1, top):
    """A block of the hall up to its eaves, a cornice round it."""
    add_block(model, FR, s0, s1, p0, p1, 0.0, top, BRICK,
              side_shader=coat(top))
    for z0, z1, w in ((top - 0.03, top, 0.02),
                      *(((*LEDGE, 0.014),) if top > 1 else ())):
        add_block(model, FR, s0 - w, s1 + w, p0 - w, p1 + w, z0, z1, CREAM)


def glazed(model, side, wall, at, w, z0, z1, *, cols=2, rows=4, glass=SOME,
           frame=IVORY):
    """A window at each of `at`, its bars as wide as half a pane."""
    on_wall(model, FR, side, wall, at, w, z0, z1, frame, 0.012)
    u, v = w / (3 * cols + 1), (z1 - z0) / (3 * rows + 1)
    for t, j in product(at, range(rows)):
        on_wall(model, FR, side, wall,
                [t + u * (3 * i + 2 - (3 * cols + 1) / 2)
                 for i in range(cols)], 2 * u, z0 + v * (3 * j + 1),
                z0 + v * (3 * j + 3), pane(glass, (t, wall), z0), 0.016)


def windows(model, side, wall, at, top, *, cellar=True, low=True,
            third=True, glass=SOME):
    """A strip of pale bricks with windows, one over another, at each of
    `at`."""
    on_wall(model, FR, side, wall, at, 0.135, BAND if low else 0.62, 0.9,
            CREAM, 0.008, shader=bricks(FR, CREAM))
    for z0, z1 in (LOW, HIGH)[0 if low else 1:]:
        glazed(model, side, wall, at, 0.1, z0, z1, glass=glass)
    if cellar:
        glazed(model, side, wall, at, 0.085, 0.03, 0.16, rows=3, glass=NIGHT,
               frame=shade(ASHLAR, 1.12))
    if top > 1 and third:
        on_wall(model, FR, side, wall, at, 0.17, THIRD[0] - 0.03, top - 0.04,
                CREAM, 0.008)
        glazed(model, side, wall, at, 0.14, *THIRD, cols=3, rows=3,
               glass=glass)


# --- Roofs --------------------------------------------------------------------

def slope(model, pts):
    """A roof plane through `(s, p, z)` points, the first two its eave."""
    top = [FR.world(s, p, z + 0.018) for s, p, z in pts]
    low = [FR.world(*q) for q in pts]
    under = np.mean(low, axis=0) - (0, 0, 9.0)
    eave = Frame(np.subtract(low[1], low[0])[:2], origin=low[0][:2])
    add_face(model, top, SLATE, outward=under,
             shader=slates(eave, SLATE))
    add_face(model, [low[0], low[1], top[1], top[0]], CREAM,
             outward=np.mean(top, axis=0))


def ridge_along_p(model, s0, s1, p0, p1, eave):
    """A gabled roof over a wing whose ridge runs along `p`."""
    mid, top = (s0 + s1) / 2, eave + PITCH * (s1 - s0) / 2
    for s in (s0, s1):
        slope(model, [(s, p0, eave), (s, p1, eave), (mid, p1, top),
                      (mid, p0, top)])


def ridge_along_s(model, s0, s1, p0, p1, eave):
    mid, top = (p0 + p1) / 2, eave + PITCH * (p1 - p0) / 2
    for p in (p0, p1):
        slope(model, [(s0, p, eave), (s1, p, eave), (s1, mid, top),
                      (s0, mid, top)])


def corner_roof(model, a, b, eave):
    """Over two wings that meet at the corner `(S1, P1)`, hipped there:
    `a` is `(s0, s1, p0)` of the front one, `b` `(p0, p1, s0)` of the one
    along the right side, of the same width."""
    s0, s1, left = a
    p0, p1, back = b
    ms, mp = (s0 + s1) / 2, (p0 + p1) / 2
    top = eave + PITCH * (s1 - s0) / 2
    hip = (ms, mp, top)
    slope(model, [(s1, left, eave), (s1, p1, eave), hip, (ms, left, top)])
    slope(model, [(s1, p1, eave), (back, p1, eave), (back, mp, top), hip])
    slope(model, [(s0, left, eave), (s0, p0, eave), hip, (ms, left, top)])
    slope(model, [(s0, p0, eave), (back, p0, eave), (back, mp, top), hip])


# Half its width and its height, in shares of the roof's behind it.
SCROLL = ((1.07, -0.12), (1.07, 0.09), (0.96, 0.1), (0.78, 0.27),
          (0.64, 0.42), (0.64, 0.52), (0.54, 0.53), (0.4, 0.66), (0.4, 0.75),
          (0.3, 0.76), (0.1, 0.94), (0.05, 1.06))


def scrolled_gable(model, f, half, eave, glass):
    """The curved gable at the end `s = 0` of `f`, a pair of windows and
    two brick panels in it."""
    rise = PITCH * half
    rings = [[f.world(s, q * w * half, eave + t * rise) for s, q in
              ((-0.01, -1), (0.02, -1), (0.02, 1), (-0.01, 1))]
             for w, t in SCROLL]
    stucco = render_coat(f, CREAM, stain=0.12)
    for low, high in zip(rings, rings[1:]):
        add_solid(model, low, high, CREAM, side_shader=stucco)
    out = Frame(f.u, origin=f.world(0.02, 0, 0)[:2])

    def panel(q, w, z0, z1, colour, off):
        wall_quad(model, out, (0.0, q - w / 2), (0.0, q + w / 2),
                  eave + z0 * rise, eave + z1 * rise, off, colour, (-1, 0))
    for w, z in ((1.9, 0.03), (1.2, 0.5), (0.72, 0.74)):
        panel(0.0, w * half, z - 0.03, z, shade(CREAM, 0.78), 0.004)
    for d in (-1, 1):
        panel(d * 0.5 * half, 0.4 * half, 0.05, 0.21, BRICK, 0.004)
        panel(d * 0.12 * half, 0.24 * half, 0.05, 0.44, IVORY, 0.004)
        panel(d * 0.12 * half, 0.12 * half, 0.08, 0.4, glass, 0.008)


def facing(side, wall, t):
    """The frame at `t` on a wall whose `s` runs out of it."""
    turn = {"s": 0, "back p": 90, "back s": 180, "p": -90}[side]
    return along(FR, *((wall, t) if side.endswith("s") else (t, wall)), turn)


def end_gable(model, side, wall, mid, half, eave, glass=WINDOW_GREY):
    scrolled_gable(model, facing(side, wall, mid), half, eave, glass)


def balcony(model, side, wall, t, w, z):
    """White rails on a slab `w` wide, dark between them."""
    f, out, w = facing(side, wall, t), 0.045, w / 2
    add_block(model, f, 0.0, out, -w, w, z - 0.025, z, CREAM)
    add_block(model, f, 0.0, out - 0.015, -w, w, z, z + 0.07, NIGHT)
    guard(model, f, [(0.0, -w), (out, -w), (out, w), (0.0, w)], z, 0.08,
          IVORY, step=0.04, closed=False, rails=(1.0,))


# --- The portal ---------------------------------------------------------------

BAY = (-0.887, -0.327)          # from P1


def portal(model, s1, p1, eave, *, glass=SOME, attic=WINDOW_GREY):
    """A bay before the front with the great door, a balcony over it, a
    gable of its own, and the terrace with its two flights of steps."""
    a, b = p1 + BAY[0], p1 + BAY[1]
    mid, half, face = (a + b) / 2, (b - a) / 2, s1 + 0.065
    add_block(model, FR, s1, face, a, b, 0.0, eave, BRICK,
              side_shader=coat(eave))
    stucco = render_coat(FR, CREAM, stain=0.12)
    add_block(model, FR, s1, face + 0.012, a - 0.005, b + 0.005, 0.0, 0.52,
              CREAM, side_shader=stucco)
    arches(model, FR, "s", face + 0.012, (mid,), 0.165, 0.49, NIGHT,
           shade(CREAM, 0.8))
    for d in (-0.045, 0.045):
        on_wall(model, FR, "s", face + 0.026, (mid + d,), 0.045, 0.36, 0.42,
                shade(GLASS, 1.2), 0.004)
    on_wall(model, FR, "s", face + 0.012, (mid - 0.18, mid + 0.18), 0.035,
            0.3, 0.45, shade(IVORY, 0.8))
    # The balcony, and the windows from there up.
    balcony(model, "s", face, mid, b - a - 0.02, 0.54)
    tiers = [(0.62, 0.86)] + ([(1.0, 1.2)] if eave > 1 else [])
    for z0, z1 in tiers:
        on_wall(model, FR, "s", face, (mid,), 0.24, z0 - 0.02, z1 + 0.03,
                CREAM, 0.006)
        glazed(model, "s", face, [mid + d for d in (-0.075, 0.0, 0.075)],
               0.066, z0, z1, cols=1, glass=glass)
    for z0, z1, w in ((eave - 0.03, eave, 0.014),
                      *(((*LEDGE, 0.01),) if eave > 1 else ())):
        add_block(model, FR, s1, face + w, a - w, b + w, z0, z1, CREAM)
    for d in (-1, 1):
        slope(model, [(face, mid + d * half, eave),
                      (s1 - 0.29, mid + d * half, eave),
                      (s1 - 0.29, mid, eave + PITCH * half),
                      (face, mid, eave + PITCH * half)])
    end_gable(model, "s", face, mid, half, eave, attic)
    terrace(model, face, a, b, s1)


def terrace(model, face, a, b, s1):
    front, h, run = face + 0.265, 0.2, 0.235
    stone, white, teal = shade(ASHLAR, 1.06), (248, 248, 246), (170, 226, 226)
    ashlar = render_coat(FR, stone, stain=0.2)
    add_block(model, FR, face, front, a, b, 0.0, h, white, side_color=stone,
              side_shader=ashlar)
    n = 7
    for d, edge in ((-1, a), (1, b)):
        for k in range(n):
            q = sorted((edge, edge + d * run * (n - k) / n))
            add_block(model, FR, s1, front - 0.03, *q, h * k / n,
                      h * (k + 1) / n, white, side_color=teal)
        # The cheek of the flight under its sloping coping.
        foot = edge + d * run
        add_solid(model,
                  [FR.world(s, q, 0.0) for s, q in
                   ((front - 0.03, edge), (front, edge), (front, foot),
                    (front - 0.03, foot))],
                  [FR.world(s, q, z) for s, q, z in
                   ((front - 0.03, edge, h + 0.04), (front, edge, h + 0.04),
                    (front, foot, 0.05), (front - 0.03, foot, 0.05))],
                  stone, side_shader=ashlar)
        limb(model, FR, [(front - 0.015, edge, h + 0.07),
                         (front - 0.015, foot, 0.09)], 0.055, CREAM)
        add_block(model, FR, front - 0.05, front + 0.01, foot - 0.025,
                  foot + 0.025, 0.0, 0.15, CREAM)
    add_block(model, FR, front - 0.04, front + 0.01, a, b, h, h + 0.05, CREAM)
    on_wall(model, FR, "s", front, ((a + b) / 2,), b - a, h - 0.015, h,
            shade(ASHLAR, 0.45), 0.006)
    mid = (a + b) / 2 - 0.08
    on_wall(model, FR, "s", front, (mid,), 0.27, 0.02, 0.165, IVORY, 0.004)
    on_wall(model, FR, "s", front, (mid - 0.08, mid, mid + 0.08), 0.045, 0.025,
            0.15, NIGHT, 0.008)


# --- The tower ----------------------------------------------------------------

SIDE = 0.377


def tower(model, s1, p1, *, lift=0.0, glass=SOME):
    """On the corner itself; that of the largest halls is taller by `lift`
    in its shaft and half as much in the octagon."""
    s0, p0, top = s1 - SIDE, p1 - SIDE, 1.89 + lift
    add_block(model, FR, s0, s1, p0, p1, 0.0, top, BRICK, side_shader=coat(9))
    on = 0.012
    for z0, z1, w in ((PLINTH, BAND, on), (0.93, 1.0, 0.014),
                      (top, top + 0.1, 0.006)):
        add_block(model, FR, s0 - w, s1 + w, p0 - w, p1 + w, z0, z1, CREAM)
    stone = (190, 182, 158)
    mid_s, mid_p = (s0 + s1) / 2, (p0 + p1) / 2
    walls = (("s", s1, mid_p), ("back p", p1, mid_s), ("back s", s0, mid_p),
             ("p", p0, mid_s))
    for side, wall, t in walls:
        # Cream teeth up the corners.
        for k in range(round(26 + lift / 0.06)):
            z = 0.33 + 0.06 * k
            if 0.9 < z < 1.0:
                continue
            on_wall(model, FR, side, wall, (t - SIDE / 2 + 0.014,
                                            t + SIDE / 2 - 0.014),
                    0.028, z, z + 0.028, CREAM, 0.004)
        for z0, z1, w, cols in ((0.36, 0.52, 0.07, 1), (0.67, 0.87, 0.1, 2),
                                (1.03, 1.2, 0.13, 2),
                                (1.36 + lift / 3, 1.47 + lift / 3, 0.13, 2)):
            on_wall(model, FR, side, wall, (t,), w + 0.05, z0 - 0.03,
                    z1 + 0.03, CREAM, 0.006)
            glazed(model, side, wall, (t,), w, z0, z1, cols=cols,
                   rows=3 if cols > 1 else 1, glass=glass)
        for d, z, h in ((0.0, top - 0.29, 0.09 + lift / 2),
                        (-0.1, top - 0.13, 0.09), (0.1, top - 0.13, 0.09)):
            on_wall(model, FR, side, wall, (t + d,), 0.045, z - 0.01 - lift / 2,
                    z + h + 0.01 - lift / 2, IVORY, 0.006)
            on_wall(model, FR, side, wall, (t + d,), 0.022, z - lift / 2,
                    z + h - lift / 2, NIGHT, 0.01)
    # A light behind the front's lowest window, a door with a balcony over
    # it on the right.
    on_wall(model, FR, "s", s1, (mid_p,), 0.05, 0.38, 0.5, (250, 236, 110),
            0.026)
    arches(model, FR, "back p", p1, (mid_s,), 0.12, 0.23, NIGHT, CREAM)
    balcony(model, "back p", p1, mid_s, 0.22, 0.58)
    # The platform: a low parapet, spikes, the octagon in the middle.
    deck = top + 0.1
    add_block(model, FR, s0, s1, p0, p1, deck, deck + 0.004, (246, 246, 246))
    for a, b in CORNERS:
        for c, d in ((a, b), (a, 0.33 * b), (0.33 * a, b)):
            s = mid_s + c * (SIDE / 2 - 0.012)
            p = mid_p + d * (SIDE / 2 - 0.012)
            add_frustum(model, FR, s, p, 0.018, 0.006, deck,
                        deck + (0.2 if c == a and d == b else 0.11), CREAM,
                        n=4)
    r, z = 0.125, deck + 0.44 + lift / 2
    f = along(FR, mid_s, mid_p, 22.5)
    lathe(model, f, 0.0, 0.0, [
        (deck, r, stone), (deck + 0.23, r, shade(stone, 0.8)),
        (deck + 0.25, r, stone), (z, r, GREEN), (z, r * 1.1, GREEN),
        (z + 0.06, r * 0.98, GREEN), (z + 0.12, 0.068, stone),
        (z + 0.23, 0.068, (52, 84, 66)), (z + 0.3, 0.068, GREEN),
        (z + 0.3, 0.075, GREEN), (z + 0.4, 0.004, GREEN)], n=8)
    for k in range(8):
        g = along(FR, mid_s, mid_p, 45 * k)
        d = r * math.cos(math.pi / 8)
        if k % 2 == 0:
            wall_quad(model, g, (d, -0.034), (d, 0.034), deck + 0.05,
                      deck + 0.19, 0.004, IVORY, (-1, 0))
            wall_quad(model, g, (d, -0.018), (d, 0.018), deck + 0.06,
                      deck + 0.175, 0.008, NIGHT, (-1, 0))
            wall_quad(model, g, (d, -0.03), (d, 0.03), z - 0.12, z - 0.06,
                      0.004, (246, 246, 240), (-1, 0))
        wall_quad(model, g, (0.063, -0.012), (0.063, 0.012), z + 0.15,
                  z + 0.2, 0.004, IVORY if k % 2 == 0 else NIGHT, (-1, 0))


# --- What only the largest have -----------------------------------------------

def gallery(model, p1, s0, s1):
    """A glazed gallery under a copper roof along the third storey of
    the right side."""
    out, z0, z1 = 0.075, 0.9, 1.235
    n = round((s1 - s0) / 0.2326)
    pitch = (s1 - s0) / n
    on_wall(model, FR, "back p", p1, ((s0 + s1) / 2,), s1 - s0, z0, z1,
            (96, 94, 84), 0.006)
    on_wall(model, FR, "back p", p1, [s0 + pitch * (k + 0.8)
                                      for k in range(n)], 0.06, z0, z1,
            (34, 32, 28), 0.012)
    glazed(model, "back p", p1, [s0 + pitch * (k + 0.4) for k in range(n)],
           0.08, z0 + 0.06, z1 - 0.05, rows=5, glass=GLASS)
    for a, b in ((z0, z0 + 0.045), (z1 - 0.03, z1)):
        add_block(model, FR, s0, s1, p1, p1 + out, a, b, CREAM)
    for k in range(n + 1):
        s = s0 + pitch * k
        add_block(model, FR, max(s0, s - 0.025), min(s1, s + 0.025),
                  p1 + out - 0.03, p1 + out, z0, z1, CREAM)
    for d in (0.0, 0.065):
        limb(model, FR, [(s0, p1 + out - 0.01, z0 + d),
                         (s1, p1 + out - 0.01, z0 + d)], 0.02, IVORY)
    slab = [(s0 - 0.01, p1 + out + 0.01, z1), (s1 + 0.01, p1 + out + 0.01, z1),
            (s1 + 0.01, p1, TALL_EAVE), (s0 - 0.01, p1, TALL_EAVE)]
    low = [FR.world(*q) for q in slab]
    add_solid(model, low, [(x, y, z + 0.015) for x, y, z in low], COPPER,
              side_color=IVORY, top_shader=slates(FR, COPPER))


def chimney(model, s, p, z0, z1):
    add_block(model, FR, s - 0.039, s + 0.039, p - 0.039, p + 0.039, z0, z1,
              (222, 196, 180), side_shader=fieldstone(FR, (222, 196, 180)))
    add_block(model, FR, s - 0.022, s + 0.022, p - 0.022, p + 0.022, z1,
              z1 + 0.003, (20, 18, 18))


def gateway(model, s0, s1, p0, p1, top):
    """The arch under the front wing, a red rib round it; what of the
    wing stands over it."""
    curve = arch_curve(p0, p1, 0.32, 0.46)
    archway(model, FR, s0, s1, curve, top, BRICK, shader=coat(top))
    limb(model, FR, [(s1 + 0.004, p0, 0.0), *((s1 + 0.004, p, z)
                                              for p, z in curve),
                     (s1 + 0.004, p1, 0.0)], 0.022, (128, 32, 28))
    for z0, z1, w in ((top - 0.03, top, 0.02), (*LEDGE, 0.014)):
        add_block(model, FR, s0 - w, s1 + w, p0, p1, z0, z1, CREAM)


def side_steps(model, s1, p):
    """The blue door left of the gateway and the steps beside it."""
    on_wall(model, FR, "s", s1, (p - 0.045,), 0.09, 0.0, 0.2, (150, 196, 220),
            0.008)
    for k in range(5):
        add_block(model, FR, s1, s1 + 0.06, p, p + 0.075 - 0.012 * k,
                  0.036 * k, 0.036 * (k + 1), (246, 246, 246),
                  side_color=(140, 184, 206))


# --- The fountain -------------------------------------------------------------

PHASES = 8


def fountain(model, s, p, phase):
    """Coloured rings about a small basin on a pillar.  Its jet goes up
    once in a cycle and comes down as drops."""
    lathe(model, FR, s, p, [
        (0.0, 0.22, (66, 66, 68)), (0.012, 0.22, (66, 66, 68)),
        (0.012, 0.19, (176, 52, 20)), (0.03, 0.185, (176, 52, 20)),
        (0.03, 0.17, (224, 142, 34)), (0.05, 0.155, (224, 142, 34)),
        (0.05, 0.125, (112, 170, 250)), (0.055, 0.125, (112, 170, 250)),
        (0.055, 0.03, (250, 226, 186)), (0.13, 0.028, (250, 226, 186)),
        (0.13, 0.07, (252, 236, 216)), (0.15, 0.075, (112, 170, 250)),
        (0.153, 0.075, (112, 170, 250))], n=16)
    t = phase / PHASES
    for k in range(9):
        age = t - 0.045 * (k % 3)
        if age <= 0:
            continue
        z = 0.15 + 2.0 * age - 2.35 * age * age
        r = (0.05 + 0.05 * (k % 3)) * age * 2
        a = 2.4 * k + 0.4
        if z < 0.06 or r > 0.14:
            continue
        at = (s + r * math.cos(a), p + r * math.sin(a))
        limb(model, FR, [(*at, z - 0.035), (*at, z + 0.035)], 0.016,
             (120, 172, 246) if k % 2 else (90, 132, 200))
