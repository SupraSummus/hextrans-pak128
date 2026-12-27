"""The furniture store: a grey hall with a glazed bow towards its car
park, a poster the height of the wall on one side, and the stores and
the loading gates behind."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import ground
from tools.threed.laid import concrete
from tools.threed.plot import box, gateway, limb, plate
from tools.threed.props import motorcar, plot_of, text_width, truck
from tools.threed.render import GLASS as GLAZED
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import (
    add_block, add_face, add_prism, add_solid)
from tools.threed.textures import lettering, sheeting, yard

DIMS = (3, 4)
# As the original's plot, 4.96 by 3.72, the car park along a short side.
PLOT = plot_of(DIMS, (90, 2.48, 1.86))
FR = PLOT[0]

CONCRETE = (228, 228, 240)
ROOF = (178, 178, 186)
SLAB = (255, 236, 190)
TARMAC = (46, 56, 56)
PANE, BAR, SILL = (92, 92, 166), (254, 247, 294), (214, 208, 320)
LETTER = (110, 116, 255)
FRAME = (92, 96, 226)
NAVY = (18, 18, 130)
RED, WHITE = (258, 26, 28), (322, 322, 324)

BACK, SIDE, MID = -1.72, 1.595, -0.165      # the hall's walls about `p = MID`
BOW, TOP = 0.74, 0.83


def paved_in_hexes(base, tarmac, size=0.1):
    """Hexagonal slabs, each of its own shade; the car park over them."""
    n = 1.732

    def shader(wx, wy, sx, sy):
        rgb, keep = base(wx, wy, sx, sy)
        s, p = FR.local(wx, wy)
        x, y = p / size, s / (size * n)
        # The nearest centre of either of two rectangular lattices.
        ax, ay = np.round(x), np.round(y)
        bx, by = np.floor(x) + 0.5, np.floor(y) + 0.5
        near = np.hypot(x - ax, (y - ay) * n) < np.hypot(x - bx, (y - by) * n)
        cx, cy = np.where(near, ax, bx), np.where(near, ay, by)
        dx, dy = np.abs(x - cx), np.abs(y - cy) * n
        k = np.where(np.maximum(dx, dx / 2 + dy * n / 2) > 0.43, 0.8, 1.02)
        k = k * (0.95 + 0.1 * ((cx * 7.3 + cy * 4.1) % 1.0))
        s0, s1, p0, p1 = tarmac
        off = ~((s > s0) & (s < s1) & (p > p0) & (p < p1))
        rgb[off] *= k[off, None]
        return rgb, keep
    return shader


def grounds():
    park = (1.24, 2.4, -1.74, 1.72)
    pale = (196, 206, 206)
    lines = []
    for k in range(17):
        p = -1.55 + 0.19 * k
        lines.append((1.27, p, 1.58, p, 0.02, pale))
        lines.append((2.08, p, 2.38, p, 0.02, pale))
    # Arrows for the way out, at the one end, and the way in, at the other.
    for d in (-1, 1):
        way = [(1.71, 1.32 * d), (1.71, 1.5 * d), (1.74, 1.57 * d),
               (1.82, 1.6 * d), (1.98, 1.6 * d)][::-d]
        (s0, p0), (s, p) = way[-2:]
        k = 0.09 / math.hypot(s - s0, p - p0)
        ds, dp = k * (s - s0), k * (p - p0)
        lines += [(*a, *b, 0.05, WHITE) for a, b in zip(way, way[1:])]
        lines += [(s - ds + q * dp, p - dp - q * ds, s, p, 0.045, WHITE)
                  for q in (-1, 1)]
    return paved_in_hexes(
        yard(FR, SLAB, blotch=0.1, grain=0.06, zones=((*park, TARMAC),),
             lines=lines), park)


def bow(n=40):
    """The curved front as plan points, from `+p` to `-p`."""
    return [(BOW * math.sin(math.pi * k / n),
             MID + SIDE * math.cos(math.pi * k / n)) for k in range(n + 1)]


def along_bow(d):
    """The point of the front at `d`, the way along it from its `-p` end
    as a share of the whole."""
    pts = bow(120)[::-1]
    steps = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    left = d * sum(steps)
    for (a, b), w in zip(zip(pts, pts[1:]), steps):
        if left <= w:
            t = left / w
            return tuple(u + (v - u) * t for u, v in zip(a, b))
        left -= w
    return pts[-1]


def hall(model):
    plan = [(BACK, MID - SIDE), (BACK, MID + SIDE), *bow()]
    coat = concrete(FR, CONCRETE)
    add_prism(model, FR, plan, 0.0, TOP - 0.05, CONCRETE, side_shader=coat,
              top_shader=concrete(FR, ROOF))
    # The parapet, a kerb round the roof.
    for a, b in zip(plan, plan[1:] + plan[:1]):
        if math.dist(a, b) < 1e-6:
            continue
        c = (-0.5, MID)
        inner = [tuple(m + (q - m) * 0.975 for q, m in zip(e, c))
                 for e in (a, b)]
        ring = [a, b, inner[1], inner[0]]
        add_solid(model, [FR.world(*q, TOP - 0.05) for q in ring],
                  [FR.world(*q, TOP) for q in ring], ROOF,
                  top_shader=concrete(FR, (200, 200, 208)))
    # Three storeys of glass in the bow, all on one skin.
    n = 40
    skin = [((BOW + 0.008) * math.sin(math.pi * k / n),
             MID + (SIDE + 0.008) * math.cos(math.pi * k / n))
            for k in range(n + 1)]
    storey = 0.243
    for a, b in zip(skin, skin[1:]):
        for k in range(3):
            z0 = 0.012 + k * storey
            z1 = z0 + storey
            m = 0.88
            cut = tuple(u + (v - u) * m for u, v in zip(a, b))
            inside = FR.world(-0.5, MID, 0.3)
            for (u, v), (za, zb), colour in (
                    ((a, cut), (z0, z1 - 0.03), PANE),
                    ((cut, b), (z0, z1 - 0.03), BAR),
                    ((a, b), (z1 - 0.03, z1), SILL)):
                add_face(model, [FR.world(*u, za), FR.world(*v, za),
                                 FR.world(*v, zb), FR.world(*u, zb)], colour,
                         outward=inside,
                         material=GLAZED if colour == PANE else None)
    letters(model)


# Outlines of the letters on the roof's edge, strokes on a 1 by 1 square.
STROKES = {
    "H": (((0, 0), (0, 1)), ((0.8, 0), (0.8, 1)), ((0, 0.5), (0.8, 0.5))),
    "o": (((0.1, 0), (0.7, 0)), ((0.7, 0), (0.7, 0.6)),
          ((0.7, 0.6), (0.1, 0.6)), ((0.1, 0.6), (0.1, 0))),
    "m": (((0, 0), (0, 0.6)), ((0, 0.6), (0.9, 0.6)), ((0.45, 0), (0.45, 0.6)),
          ((0.9, 0), (0.9, 0.6))),
    "e": (((0.75, 0), (0.1, 0)), ((0.1, 0), (0.1, 0.6)),
          ((0.1, 0.6), (0.7, 0.6)), ((0.7, 0.6), (0.7, 0.3)),
          ((0.7, 0.3), (0.1, 0.3))),
    "M": (((0, 0), (0, 1)), ((0, 1), (0.5, 0.4)), ((0.5, 0.4), (1, 1)),
          ((1, 1), (1, 0))),
    "a": (((0.1, 0.6), (0.7, 0.6)), ((0.7, 0.6), (0.7, 0)),
          ((0.7, 0), (0.1, 0)), ((0.1, 0), (0.1, 0.32)),
          ((0.1, 0.32), (0.7, 0.32))),
    "r": (((0.1, 0), (0.1, 0.6)), ((0.1, 0.6), (0.6, 0.6))),
    "k": (((0.1, 0), (0.1, 1)), ((0.1, 0.3), (0.7, 0.6)),
          ((0.3, 0.38), (0.7, 0))),
    "t": (((0.3, 0.9), (0.3, 0)), ((0.3, 0), (0.7, 0)),
          ((0.0, 0.6), (0.7, 0.6))),
}


def letters(model):
    """"Home Market" standing on the edge of the roof round the bow, read
    from the car park."""
    text, a, b = "Home Market", 0.17, 0.81
    h = 0.15
    pitch = (b - a) / len(text)
    for k, c in enumerate(text):
        for u, v in STROKES.get(c, ()):
            ends = []
            for x, z in (u, v):
                s, p = along_bow(a + pitch * (k + 0.85 * x))
                out = 1.02
                ends.append((-0.5 + (s + 0.5) * out, MID + (p - MID) * out,
                             TOP - 0.09 + h * z))
            limb(model, FR, ends, 0.032, LETTER)


def sale(model, side, wall, a, b, z0, z1, *, off=0.012):
    """The poster: a red sofa on blue under the words; read from `a`."""
    w, h = b - a, z1 - z0
    way = 1 if w > 0 else -1

    def put(pts, colour, d):
        plate(model, FR, side, wall, [(a + w * x, z0 + h * z) for x, z in pts],
              colour, off=off + d)
    put(((0, 0), (1, 0), (1, 1), (0, 1)), WHITE, 0.0)
    put(((0, 0), (1, 0), (1, 0.28), (0.62, 0.42), (0, 0.4)), (54, 54, 214),
        0.003)
    dark, deep = (134, 16, 18), (24, 12, 14)
    put(((0.16, 0.58), (0.16, 0.44), (0.56, 0.08), (0.66, 0.1), (0.78, 0.36),
         (0.36, 0.6)), dark, 0.006)
    put(((0.32, 0.5), (0.74, 0.26), (0.76, 0.5), (0.38, 0.72)), RED, 0.009)
    put(((0.16, 0.58), (0.34, 0.5), (0.36, 0.6), (0.22, 0.64)), deep, 0.012)
    put(((0.6, 0.08), (0.78, 0.18), (0.78, 0.36), (0.6, 0.28)), deep, 0.012)
    text = "On Sale!"
    dot = 0.92 * abs(w) / text_width(text, 1.0)
    facing = {"s": 1, "back p": 1, "p": -1, "back s": -1}[side]
    axis = "p" if side.endswith("s") else "s"
    q = wall + facing * (off + 0.003)
    ink = lettering(FR, text, (16, 16, 226), WHITE, along=axis,
                    start=a + way * 0.05 * abs(w), z0=z0 + 0.66 * h,
                    dot=way * dot, bold=True, tall=1.5)
    top, foot = z0 + 0.98 * h, z0 + 0.64 * h
    pts = [(a + 0.02 * w, foot), (b - 0.02 * w, foot), (b - 0.02 * w, top),
           (a + 0.02 * w, top)]
    face = [FR.world(q, t, z) if axis == "p" else FR.world(t, q, z)
            for t, z in pts]
    inside = FR.world(q - facing, a, z0) if axis == "p" \
        else FR.world(a, q - facing, z0)
    add_face(model, face, WHITE, outward=inside, shader=ink)


def door(model, side, wall, at):
    gateway(model, FR, side, wall, at, 0.2, 0.2, leaf=(110, 196, 252),
            frame=(236, 240, 250))


def ducts(model):
    ribbed = sheeting(FR, (270, 272, 268), pitch=0.05, depth=0.15)
    h0, h1 = TOP - 0.05, TOP + 0.05
    for r in ((-1.31, 0.1, -1.17, -1.11), (-1.31, 0.1, 0.92, 0.98),
              (-0.68, -0.62, -1.11, 0.92)):
        add_block(model, FR, *r, h0, h1, (270, 272, 268), side_shader=ribbed)
        s0, s1, p0, p1 = r
        n = round(max(s1 - s0, p1 - p0) / 0.055)
        for k in range(0, n, 2):
            ds, dp = (s1 - s0) / n, (p1 - p0) / n
            if s1 - s0 > p1 - p0:
                piece = (s0 + ds * k, s0 + ds * (k + 1), p0, p1)
            else:
                piece = (s0, s1, p0 + dp * k, p0 + dp * (k + 1))
            add_block(model, FR, *piece, h1, h1 + 0.008, (212, 216, 212))
    add_block(model, FR, -1.06, -0.68, -0.42, 0.2, h0, TOP + 0.11,
              (172, 172, 172), top_shader=speckle_shader((206, 192, 178)))
    z = TOP + 0.112
    for t in range(7):
        s = -1.06 + 0.0633 * t
        limb(model, FR, [(s, -0.42, z), (s, 0.2, z)], 0.012, WHITE)
    for t in range(11):
        p = -0.42 + 0.062 * t
        limb(model, FR, [(-1.06, p, z), (-0.68, p, z)],
             0.036 if t == 5 else 0.012, WHITE)


def back(model):
    """The stores and the gates."""
    coat = concrete(FR, CONCRETE)
    s0, p0, p1 = -2.38, -1.55, -0.42
    add_block(model, FR, s0, BACK, p0, p1, 0.0, 0.4, CONCRETE,
              side_shader=coat, top_shader=concrete(FR, ROOF))
    gateway(model, FR, "back p", p1, (s0 + BACK) / 2, 0.56, 0.24,
            leaf=(38, 38, 40), frame=(70, 70, 74))
    gateway(model, FR, "back s", BACK, 0.12, 0.42, 0.26, leaf=(38, 38, 40),
            frame=(70, 70, 74))
    # A sloping canopy and a dock before the gate of the stores.
    add_solid(model, [FR.world(s, p, z) for s, p, z in (
        (s0, p1, 0.26), (BACK, p1, 0.26), (BACK, p1 + 0.17, 0.2),
        (s0, p1 + 0.17, 0.2))],
        [FR.world(s, p, z) for s, p, z in (
            (s0, p1, 0.36), (BACK, p1, 0.36), (BACK, p1 + 0.17, 0.23),
            (s0, p1 + 0.17, 0.23))], (214, 214, 224), side_shader=coat)
    add_block(model, FR, s0 + 0.02, BACK, p1, p1 + 0.13, 0.0, 0.07,
              (206, 206, 212))
    for s, p in ((-2.0, 0.5), (-2.26, 0.0)):
        truck(model, FR, s, p, a=90, cab=(82, 160, 246), colour=(104, 62, 2),
              length=0.44)


def shelter(model):
    """Trolleys under glass."""
    s0, s1, p0, p1 = 0.88, 1.05, -1.66, -1.4
    for s in (s0, s1):
        for p in (p0, p1):
            limb(model, FR, [(s, p, 0.0), (s, p, 0.19)], 0.016, FRAME)
        limb(model, FR, [(s, p0, 0.19), (s, p1, 0.19)], 0.016, FRAME)
    for p in (p0, p1):
        limb(model, FR, [(s0, p, 0.19), (s1, p, 0.19)], 0.016, FRAME)
    add_block(model, FR, s0 + 0.03, s1 - 0.03, p0 + 0.03, p1 - 0.03, 0.02, 0.11,
              (30, 130, 170), top_shader=speckle_shader((40, 150, 190)))


def porch(model):
    s0, s1, p0, p1 = 0.55, 0.86, -0.56, 0.12
    add_block(model, FR, s0, s1, p0, p1, 0.0, 0.21, NAVY,
              side_shader=speckle_shader(NAVY),
              top_shader=speckle_shader((70, 70, 160)))
    for z in (0.02, 0.2):
        for a, b in (((s1, p0), (s1, p1)), ((s0, p0), (s1, p0)),
                     ((s0, p1), (s1, p1))):
            limb(model, FR, [(*a, z), (*b, z)], 0.028, FRAME)
    for k in range(5):
        p = p0 + (p1 - p0) * k / 4
        limb(model, FR, [(s1, p, 0.0), (s1, p, 0.21)], 0.026, FRAME)
        if k < 4:
            plate(model, FR, "s", s1, box(p + 0.05, p + 0.075, 0.04, 0.17),
                  (170, 176, 250))


CARS = (
    (1.46, -0.93, 180, (92, 92, 92)), (1.44, -0.3, 180, (40, 200, 40)),
    (1.44, -0.09, 180, WHITE), (1.44, 0.08, 180, (0, 236, 240)),
    (2.2, -0.5, 0, (0, 0, 230)), (2.18, -0.12, 0, (44, 214, 44)),
    (2.2, 0.3, 0, (246, 60, 84)), (1.5, 1.02, 180, (40, 84, 176)),
    (1.46, 1.3, 180, (255, 200, 0)))


def furniture_store():
    model = Model()
    ground(model, (FR, *PLOT[1:]), grounds())
    hall(model)
    sale(model, "back p", MID + SIDE, -0.2, -1.28, 0.03, 0.8)
    door(model, "back p", MID + SIDE, -1.52)
    door(model, "p", MID - SIDE, -1.52)
    ducts(model)
    back(model)
    porch(model)
    shelter(model)
    # The hoarding at the street, to be read from both sides.
    s = 2.43
    add_block(model, FR, s - 0.012, s + 0.012, 0.67, 1.38, 0.25, 0.68, NAVY)
    sale(model, "s", s + 0.012, 0.67, 1.38, 0.255, 0.675, off=0.004)
    sale(model, "back s", s - 0.012, 1.38, 0.67, 0.255, 0.675, off=0.004)
    for p in (0.8, 1.26):
        limb(model, FR, [(s, p, 0.0), (s, p, 0.26)], 0.026, WHITE)
    for s, p, a, colour in CARS:
        motorcar(model, FR, s, p, colour, a=a)
    return model
