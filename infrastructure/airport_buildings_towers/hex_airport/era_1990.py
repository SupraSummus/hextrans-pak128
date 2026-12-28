"""The airport of 1990: cream walls in floors between navy bands, blue
roofs, rows of glass in navy frames; and its tower, whose aerial turns."""
from __future__ import annotations

import math
from functools import partial

from tools.threed.panes import SomeLit
from tools.threed.plot import INWARD, guard, limb, on_wall
from tools.threed.props import along, rect, walls_of
from tools.threed.shaders import everywhere, pixel_noise
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_prism, ngon)
from tools.threed.textures import cloud, seams

from . import parts
from .aerials import dish
from .parts import (
    ASH, BRIGHT, DIM, GREY, H, LILAC, MILK, PALE, SLATE, forecourt, lamp_post,
    pane, terrace)

CREAM, NAVY = (268, 251, 210), (20, 50, 116)
ROOF, SHEET = (88, 130, 164), (78, 116, 168)
TEAL, RIB = (12, 142, 170), (240, 222, 188)
SHUTTER = (87, 101, 110)         # as `SLATE`, but dark at night
FIRST, STOREY = 0.31, 0.331     # floor of the first storey, one more
BAND = 0.075                    # its navy edge, below the floor
SIDES = tuple(INWARD)
band = partial(parts.band, colour=NAVY, h=BAND)
glazed = partial(parts.glazed, frame=NAVY)


def wash(fr: Frame, base):
    """Cream stone, a little uneven."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.95 + 0.06 * pixel_noise(sx, sy) + 0.03 * cloud(s + p, wz, 0.1)
        return everywhere(k[:, None] * [[float(c) for c in base]])
    return shader


def body(model, fr: Frame, s0, s1, p0, p1, z0, z1, **kw):
    add_block(model, fr, s0, s1, p0, p1, z0, z1, CREAM,
              side_shader=wash(fr, CREAM), **kw)


def slabs(fr: Frame, base):
    """A sheet roof in large faint fields."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.9 + 0.2 * cloud(s, p, 0.22)
        return everywhere(k[:, None] * [[float(c) for c in base]])
    return shader


def by_side(front, end):
    """A colour of glass for each of the `SIDES`: pak128 lit the ends of
    a house less than its front, and a pane keeps its exact colour."""
    return dict(zip(SIDES, (end, front, end, front)))


def office(model, fr: Frame, half, floors, z0, glass):
    """Storeys of one long window on every side."""
    for k in range(floors):
        z = z0 + STOREY * k
        body(model, fr, -half, half, -half, half, z, z + STOREY - BAND)
        band(model, fr, -half, half, -half, half, z + STOREY)
        for side in SIDES:
            wall = half if side in ("s", "back p") else -half
            glazed(model, fr, side, wall, -half + 0.035, half - 0.035,
                   z + 0.055, z + 0.235, 8, glass[side], blind=0.22)


def ground_floor(model, fr: Frame, glass, doors):
    """A shop window at both ends of every side and a paved recess with
    a door between them."""
    a, inner = 0.145, 0.46
    terrace(model, fr, (-H, H, -H, H), 0.004)
    top = FIRST - BAND
    body(model, fr, -inner, inner, -inner, inner, 0.0, top)
    for s0, s1 in ((-H, -a), (a, H)):
        for p0, p1 in ((-H, -a), (a, H)):
            body(model, fr, s0, s1, p0, p1, 0.0, top)
    band(model, fr, -H, H, -H, H, FIRST)
    for side in SIDES:
        out = 1 if side in ("s", "back p") else -1
        for t in (-0.42, 0.42):
            glazed(model, fr, side, out * H, t - 0.13, t + 0.13, 0.035, 0.2,
                   2, glass[side])
        glazed(model, fr, side, out * inner, -0.02, 0.13, 0.0, 0.2, 1,
               doors[side])


def rooflight(model, fr: Frame, s, p0, p1, w, h, n, z):
    """A ridge of glass along `p`, its ends cream."""
    a, b = s - w / 2, s + w / 2
    for sign, foot in ((-1, a), (1, b)):
        out = fr.world(s, (p0 + p1) / 2, z - 1.0)
        add_face(model, [fr.world(foot, p0, z), fr.world(foot, p1, z),
                         fr.world(s, p1, z + h), fr.world(s, p0, z + h)], RIB,
                 outward=out)
        t = 0.016 / w * 2               # the frame, a share of the slope
        step = (p1 - p0) / n
        for k in range(n):
            c, d = p0 + step * k + 0.005, p0 + step * (k + 1) - 0.005
            q = [(foot + (s - foot) * u, r, z + h * u + 0.006)
                 for u, r in ((t, c), (t, d), (0.97, d), (0.97, c))]
            add_face(model, [fr.world(*v) for v in q], TEAL, outward=out)
    for p, sign in ((p0, -1), (p1, 1)):
        add_face(model, [fr.world(a, p, z), fr.world(b, p, z),
                         fr.world(s, p, z + h)], CREAM,
                 outward=fr.world(s, p - sign, z))


def flat_roof(model, fr: Frame, half, z):
    """The blue roof behind a navy edge."""
    add_face(model, [fr.world(s, p, z + 0.004) for s, p in
                     rect(-half + 0.02, half - 0.02, -half + 0.02,
                          half - 0.02)], ROOF,
             outward=fr.world(0, 0, 0), shader=slabs(fr, ROOF))


def block(model, fr: Frame, floors, glass, doors, lights):
    """An office block of `floors` above the ground floor."""
    ground_floor(model, fr, by_side(*glass[0]), by_side(*doors))
    office(model, fr, H, floors, FIRST, by_side(*glass[1]))
    z = FIRST + STOREY * floors
    flat_roof(model, fr, H, z)
    lights(model, fr, z)


def many_lights(model, fr: Frame, z):
    for k in range(6):
        for p in (-0.36, 0.33):
            rooflight(model, fr, -0.5 + 0.2 * k, p - 0.2, p + 0.2, 0.19,
                      0.075, 4, z)


def long_lights(model, fr: Frame, z):
    for k in range(3):
        rooflight(model, fr, -0.38 + 0.38 * k, -0.47, 0.49, 0.3, 0.12, 4, z)


big_terminal = partial(
    block, floors=6, glass=((MILK, LILAC), (LILAC, SLATE)),
    doors=(SLATE, DIM), lights=many_lights)
big_post = partial(
    block, floors=6, glass=((MILK, LILAC), (LILAC, SLATE)),
    doors=(SLATE, DIM), lights=long_lights)
small_terminal = partial(
    block, floors=2, glass=((BRIGHT, GREY), (GREY, SomeLit(0.4, ASH))),
    doors=(ASH, GREY), lights=many_lights)
small_post = partial(
    block, floors=2, glass=((PALE, ASH), (GREY, SomeLit(0.5, ASH))),
    doors=(ASH, DIM), lights=long_lights)


def post_office(model, fr: Frame):
    """Two storeys, a terrace on them and a smaller third."""
    ground_floor(model, fr, by_side(LILAC, DIM), by_side(SLATE, DIM))
    z = FIRST + STOREY
    body(model, fr, -H, H, -H, H, FIRST, z - BAND)
    band(model, fr, -H, H, -H, H, z)
    for side in SIDES:
        wall = H if side in ("s", "back p") else -H
        a, b = (-0.28, 0.31) if side.endswith("p") else (-0.25, 0.3)
        glazed(model, fr, side, wall, a, b, FIRST + 0.055, FIRST + 0.235, 4,
               by_side(BRIGHT, ASH)[side], blind=0.2)
    terrace(model, fr, (-H, H, -H, H), z + 0.004)
    t = 0.03
    for q in ((-H, H, -H, -H + t), (-H, H, H - t, H), (-H, -H + t, -H, H),
              (H - t, H, -H, H)):
        add_block(model, fr, *q, z, 0.765, CREAM, side_shader=wash(fr, CREAM))
    for s0, p0, s1, p1 in ((-H + t, -H + t, -H + t, H - t),
                           (-H + t, H - t, H - t, H - t),
                           (H - t, H - t, H - t, -H + t),
                           (H - t, -H + t, -H + t, -H + t)):
        inner = [fr.world(s0 * 0.995, p0 * 0.995, h) for h in (z, 0.755)] + [
            fr.world(s1 * 0.995, p1 * 0.995, h) for h in (0.755, z)]
        add_face(model, inner, NAVY, outward=fr.world(
            (s0 + s1), (p0 + p1), 0.7))
    half, top = 0.36, 0.975
    body(model, fr, -half, half, -half, half, z, top - BAND)
    band(model, fr, -half, half, -half, half, top)
    for side in SIDES:
        wall = half if side in ("s", "back p") else -half
        glass = by_side(GREY, SLATE)[side]
        for a, b, n in ((-0.29, -0.21, 2), (-0.12, 0.1, 3), (0.18, 0.29, 2)):
            glazed(model, fr, side, wall, a, b, z + 0.05, z + 0.21, n, glass)
    flat_roof(model, fr, half, top)
    for k in range(3):
        rooflight(model, fr, -0.17 + 0.2 * k, -0.21, 0.23, 0.17, 0.07, 3, top)


# --- Low buildings ------------------------------------------------------------

def entrance(model, fr: Frame):
    """Two storeys with a wing towards the forecourt, four lamps on it;
    the back is blank."""
    forecourt(model, fr)
    parts = ((-H, H, 0.24, H), (-0.27, 0.27, -0.11, 0.3))
    top = FIRST + STOREY
    for q in parts:
        body(model, fr, *q, 0.0, top - BAND)
        band(model, fr, *q, FIRST)
        band(model, fr, *q, top)
    for s0, s1, p0, p1 in parts:
        add_face(model, [fr.world(s, p, top + 0.004) for s, p in
                         rect(s0 + 0.02, s1 - 0.02, p0 + 0.02, p1 - 0.02)],
                 ROOF, outward=fr.world(0, 0, 0), shader=slabs(fr, ROOF))
    low, high = (0.035, 0.2), (FIRST + 0.055, FIRST + 0.235)

    def rooms(side, wall, a, b, n, front, glass, up=None):
        glazed(model, fr, side, wall, a, b, *low, n, front)
        c, d = up or (a, b)
        glazed(model, fr, side, wall, c, d, *high, n + 2, glass, blind=0.2)
    rooms("p", -0.11, -0.12, 0.17, 2, GREY, PALE, (-0.23, 0.23))
    rooms("s", 0.27, -0.09, 0.19, 2, ASH, ASH)
    rooms("back s", -0.27, -0.09, 0.19, 2, ASH, ASH)
    rooms("p", 0.24, 0.32, 0.59, 2, GREY, ASH)
    rooms("p", 0.24, -0.59, -0.32, 2, PALE, PALE)
    rooms("s", H, 0.28, 0.58, 2, DIM, DIM)
    rooms("back s", -H, 0.28, 0.58, 2, GREY, PALE)
    for s in (-0.41, 0.42):
        for p in (-0.5, -0.15):
            lamp_post(model, fr, s, p, 0.295, (24, 62, 66), (20, 110, 140))


def gates(model, fr: Frame):
    """One long storey of waiting rooms under a sheet roof."""
    forecourt(model, fr)
    d, top = 0.265, 0.32
    body(model, fr, -H, H, -d, d, 0.0, top - BAND)
    band(model, fr, -H, H, -d, d, top)
    for side, wall, glass in (("p", -d, LILAC), ("back p", d, LILAC)):
        for t in (-0.43, -0.145, 0.145, 0.43):
            glazed(model, fr, side, wall, t - 0.13, t + 0.13, 0.03, 0.225, 2,
                   glass, blind=0.52)
    e = 0.02
    add_block(model, fr, -H - e, H + e, -d - e, d + e, top, top + 0.02,
              (138, 150, 176), top_shader=seams(fr, SHEET, pitch=0.07,
                                                across=True))


def warehouse(model, fr: Frame):
    """A wide hall and a narrower one on its back with a row of glass
    under each eave; roller gates in every side."""
    s0, s1, d = -0.59, 0.615, 0.58
    eave, inner, w = 0.545, 0.7, 0.31
    terrace(model, fr, (-H, H, -H, H), 0.004)
    body(model, fr, s0, s1, -d, d, 0.0, eave)
    band(model, fr, s0, s1, -d, d, FIRST)
    up, ridge = 0.91, 1.08
    body(model, fr, s0, s1, -w, w, 0.5, up)
    ribs = seams(fr, SHEET, pitch=0.045, across=True)
    for s in (s0, s1):              # the gables
        out = fr.world((s0 + s1) / 2, 0, 0.5)
        for pts, colour in (
                (((-d, eave), (d, eave), (w, inner), (-w, inner)), CREAM),
                (((-w, up), (w, up), (0.0, ridge)), NAVY)):
            add_face(model, [fr.world(s, p, z) for p, z in pts], colour,
                     outward=out)
        for sign in (-1, 1):
            e = 0.006 if s > 0 else -0.006
            add_face(model, [fr.world(s + e, sign * p, z) for p, z in (
                (d, eave - 0.03), (w, inner - 0.05), (w, inner),
                (d, eave + 0.01))], NAVY, outward=out)
    for sign in (-1, 1):
        for (p, z), (q, y) in ((((d + 0.05), eave - 0.02), (w, inner)),
                               ((w + 0.05, up - 0.02), (0.0, ridge))):
            for dz, colour, sh in ((0.0, NAVY, None), (0.018, SHEET, ribs)):
                add_face(model, [
                    fr.world(s0 - 0.04, sign * p, z + dz),
                    fr.world(s1 + 0.03, sign * p, z + dz),
                    fr.world(s1 + 0.03, sign * q, y + dz),
                    fr.world(s0 - 0.04, sign * q, y + dz)], colour,
                    outward=fr.world(0, 0, 0), shader=sh)
    for side, wall in (("p", -w), ("back p", w)):
        n, a = 16, (s1 - s0) / 16
        on_wall(model, fr, side, wall, ((s0 + s1) / 2,), s1 - s0, inner,
                up - 0.01, (24, 34, 40))
        for k in range(0, n, 2):
            pane(model, fr, side, wall, s0 + a * (k + 0.5), 0.018, inner,
                 up - 0.01, SHUTTER)
    for side, wall in (("p", -d), ("back p", d)):
        for t in (-0.32, 0.31):
            gate(model, fr, side, wall, t, 0.42, SHUTTER)
        for t in (-0.45, -0.16, 0.16, 0.46):
            glazed(model, fr, side, wall, t - 0.045, t + 0.045, 0.36, 0.47, 1,
                   GREY)
    for side, wall in (("s", s1), ("back s", s0)):
        for t in (-0.12, 0.14):
            gate(model, fr, side, wall, t, 0.25, DIM)
        for t in (-0.42, 0.46):
            glazed(model, fr, side, wall, t - 0.045, t + 0.045, 0.06, 0.18, 1,
                   ASH if t < 0 else DIM)
        for t in (-0.42, -0.13, 0.15, 0.46):
            glazed(model, fr, side, wall, t - 0.045, t + 0.045, 0.37, 0.48, 1,
                   GREY)
        for t in (-0.13, 0.15):
            glazed(model, fr, side, wall, t - 0.045, t + 0.045, 0.71, 0.82, 1,
                   GREY)


def gate(model, fr: Frame, side, wall, t, w, colour):
    """A roller gate with rows of orange slats."""
    on_wall(model, fr, side, wall, (t,), w, 0.0, 0.225, NAVY)
    on_wall(model, fr, side, wall, (t,), w - 0.03, 0.012, 0.21, colour, 0.01)
    for z in (0.05, 0.1, 0.15):
        on_wall(model, fr, side, wall, (t,), w - 0.05, z, z + 0.012,
                (188, 128, 40), 0.013)


# --- The tower ----------------------------------------------------------------

def tower(model, fr: Frame, turn=0):
    """A shaft of eight sides on a building of two storeys; on top a
    glazed ring of two decks and a dome with the aerial."""
    forecourt(model, fr)
    base(model, fr)
    s, p = -0.15, -0.06
    shaft(model, fr, s, p)
    head(model, fr, s, p)
    limb(model, fr, [(s, p, 2.7), (s, p, 3.2)], 0.012, (240, 24, 24))
    dish(model, fr, s, p, 2.8, -90 - 45 * turn, (176, 160, 146))


def base(model, fr: Frame):
    wings = ((-H, 0.23, -H, H), (0.23, H, -0.235, 0.235))
    floor, top = 0.68, 0.745
    for q in wings:
        body(model, fr, *q, 0.0, floor - BAND)
        for z in (0.35, floor):
            band(model, fr, *q, z)
        s0, s1, p0, p1 = q
        ring = walls_of(s0, s1, p0, p1, 0.025)
        for r in ring[:3] if s0 < 0 else ring[:2] + ring[3:]:
            add_block(model, fr, *r, floor, top, CREAM,
                      side_shader=wash(fr, CREAM))
        terrace(model, fr, q, floor + 0.004)
    for p0, p1 in ((-H, -0.235), (0.235, H)):       # beside the wing
        add_block(model, fr, 0.205, 0.23, p0, p1, floor, top, CREAM,
                  side_shader=wash(fr, CREAM))
    for z in (0.08, 0.41):
        for side, wall, at, glass in (
                ("p", -H, (-0.45, -0.19, 0.06), LILAC),
                ("back p", H, (-0.45, -0.19, 0.06), LILAC),
                ("back s", -H, (-0.4, 0.0, 0.4), SLATE),
                ("s", 0.23, (-0.42, 0.42), SLATE),
                ("p", -0.235, (0.35,), LILAC), ("back p", 0.235, (0.35,),
                                                LILAC)):
            for t in at:
                glazed(model, fr, side, wall, t - 0.1, t + 0.1, z, z + 0.14,
                       4, glass)
        # The entrance and the balcony over it.
        on_wall(model, fr, "s", H, (0.02,), 0.25, z - 0.08, z + 0.15,
                (122, 110, 86))
        pane(model, fr, "s", H, -0.06, 0.07, z - 0.08, z + 0.13, SLATE)
    guard(model, fr, [(H, -0.1), (H, 0.15)], 0.35, 0.07, CREAM, closed=False)


def shaft(model, fr: Frame, s, p):
    r, low, top = 0.385, 0.68, 1.9
    turn = math.pi / 8
    add_prism(model, fr, ngon(s, p, r, 8, turn), low, top, CREAM,
              side_shader=wash(fr, CREAM))
    for z in (1.0, 1.32, 1.65):
        add_prism(model, fr, ngon(s, p, r + 0.005, 8, turn), z - BAND, z,
                  NAVY)
    flat = r * math.cos(turn)
    for k in range(8):
        f = along(fr, s, p, 45 * k)
        glass = (SLATE, SLATE, LILAC, SLATE, SLATE, LILAC, LILAC, LILAC)[k]
        for z in (0.77, 1.1, 1.42, 1.73):
            glazed(model, f, "s", flat, -0.046, 0.046, z, z + 0.095, 1, glass)


def head(model, fr: Frame, s, p):
    green, rim, n = (52, 186, 44), (70, 112, 176), 24
    r = 0.575

    def ring(a, b, z0, z1, colour, **kw):
        add_frustum(model, fr, s, p, a, b, z0, z1, colour, n=n, **kw)

    def deck(a, z0, z1, every):
        ring(a, a, z0, z1, green)
        for k in range(n):
            f = along(fr, s, p, 360 / n * (k + 0.5))
            at = a * math.cos(math.pi / n)
            half = a * math.sin(math.pi / n)
            for t in (-0.33, 0.33):
                on_wall(model, f, "s", at, (t * half * 1.5,), 0.014,
                        z0 + 0.01, z1 - 0.01, (150, 206, 134), 0.003)
            if k % every == 0:
                on_wall(model, f, "s", at, (half,), 0.018, z0, z1,
                        (222, 206, 176), 0.008)
    ring(0.37, r, 1.87, 1.93, (96, 112, 120))
    deck(r, 1.93, 2.06, 2)
    ring(r + 0.012, r + 0.012, 2.06, 2.1, rim)
    deck(r, 2.1, 2.24, 2)
    ring(r + 0.01, r + 0.01, 2.24, 2.26, rim)
    ring(r, 0.43, 2.26, 2.32, ROOF)
    ring(0.44, 0.44, 2.32, 2.36, (222, 206, 176))
    deck(0.42, 2.36, 2.47, 3)
    ring(0.45, 0.45, 2.47, 2.49, rim)
    for k in range(5):              # the dome
        a, b = (math.pi / 2 * q / 5 for q in (k, k + 1))
        ring(0.45 * math.cos(a), 0.45 * math.cos(b),
             2.49 + 0.17 * math.sin(a), 2.49 + 0.17 * math.sin(b), ROOF)
