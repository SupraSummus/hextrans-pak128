"""The sailing ships of pak128.  A sail hides what stands behind it, so no
rule reads them off a sheet; what a ship has is in the tables here, in the
frame of the sprite (`sprite_kit.Body`): lengths in tile edges, `s` counted
from the point the engine moves, `z` from the water.

A ship under sail is a hull, masts, and two kinds of sails.  Those that
stand along the ship, on a gaff, a boom or a stay, are flat, so a corner of
one is its place in the side view.  Those across it hang from yards braced
round to the wind, one over the other, and belly before them.  A ship tacks
as it turns (`Tacking`): the yards are braced to the side that shows more of
the sails as it comes and less of them as it goes, as pak128 has them."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from tools.threed.special_colours import lit
from tools.threed.sprite_kit import Body

SPAR, STAY, ROPE = 0.016, 0.013, 0.010      # how thick
LAMP = (255, 255, 83)
FULL, FOOT = 0.045, 0.012    # how far a square sail bellies before its yard


@dataclass
class Hull:
    """`water` and `deck`: from where to where it is long, there; `top`: how
    high it is at the stern, amidships and at the bow; `plan`: the share of
    the beam at shares of the length; `paint`: colours from the water up,
    each up to a share of the height."""
    beam: float
    water: tuple
    deck: tuple
    top: tuple
    plan: tuple
    paint: tuple
    floor: tuple


@dataclass
class Rig:
    """`masts` `(s, top)`; `sails`, the corners `(s, z)` of each that stands
    along the ship; `spars` and `stays` `((s, z), (s, z))`; `yards`: the mast,
    how far they are turned out of square, and for every sail `(yard, half its
    width there, foot, half its width there)`, a yard alone where the foot is
    None;
    `wood` is what the yards are of and `pole` the masts and spars;
    `flag` `(s, s, z, z, colours)`, the colours along it."""
    canvas: tuple
    wood: tuple
    pole: tuple
    masts: tuple
    sails: tuple
    spars: tuple = ()
    stays: tuple = ()
    ropes: tuple = ()
    yards: tuple = ()
    flag: tuple = ()
    lamps: bool = False
    # `(s, s, p, p, z, z, wall, roof)` on the deck, either side alike
    boxes: tuple = field(default=())


BLUFF = ((0.0, 0.80), (0.05, 0.92), (0.12, 1.0), (0.74, 1.0), (0.84, 0.82),
         (0.92, 0.50), (1.0, 0.05))
DOUBLE = ((0.0, 0.12), (0.06, 0.48), (0.14, 0.80), (0.26, 1.0), (0.72, 1.0),
          (0.86, 0.72), (0.94, 0.42), (1.0, 0.08))
CLIPPER = ((0.0, 0.45), (0.04, 0.72), (0.12, 0.94), (0.2, 1.0), (0.72, 1.0),
           (0.84, 0.76), (0.93, 0.40), (1.0, 0.04))

HATCH = (50, 50, 52)
CANVAS = (184, 183, 158)
DARK, OAK, PINE = (66, 50, 30), (96, 74, 40), (122, 98, 64)

BRIG = Hull(0.133, (-0.325, 0.18), (-0.352, 0.268), (0.078, 0.046, 0.082),
            BLUFF, (((42, 41, 41), 0.74), ((204, 202, 204), 1.0)),
            (190, 166, 112))
BRIG_BOXES = tuple((a, b, -0.018, 0.018, 0.046, 0.058, HATCH, HATCH)
                   for a, b in ((-0.23, -0.15), (-0.11, 0.01)))
BRIG_FLAG = (-0.23, -0.165, 0.585, 0.635,
             ((68, 104, 148), (184, 214, 255), (112, 150, 208)))
BRIG_MASTS = ((0.038, 0.72), (-0.165, 0.65))
SPANKER = ((-0.17, 0.065), (-0.385, 0.07), (-0.305, 0.50), (-0.17, 0.37))
TOPSAILS = ((0.535, 0.112, 0.41, 0.130), (0.645, 0.080, 0.555, 0.104))
TURNED = math.radians(76)


def barque(mast: float, top: float) -> tuple:
    """A mast of the clipper with its six square sails."""
    return mast, math.radians(52), tuple(
        (z + top, half, foot + top, wide) for z, half, foot, wide in (
            (0.255, 0.168, 0.150, 0.172), (0.365, 0.158, 0.265, 0.166),
            (0.470, 0.146, 0.375, 0.156), (0.565, 0.128, 0.480, 0.142),
            (0.645, 0.112, 0.575, 0.124), (0.710, 0.096, 0.655, 0.108)))


CLIPPER_MASTS = (-0.15, 0.0), (0.115, 0.02), (0.37, 0.0)
TEAL, BOAT, RED = (26, 58, 60), (176, 176, 182), (160, 24, 30)
LIFEBOATS = tuple(
    (s, s + 0.08, p - 0.012, p + 0.012, z, z + 0.014, paint, paint)
    for s in (-0.36, 0.165) for p in (-0.038, 0.038)
    for z, paint in ((0.112, RED), (0.126, BOAT), (0.140, TEAL)))

SHIPS = {
    "brigantin": (BRIG, Rig(
        CANVAS, DARK, DARK, BRIG_MASTS,
        (SPANKER,
         ((-0.155, 0.36), (-0.15, 0.19), (-0.12, 0.10), (0.03, 0.08)),
         ((0.05, 0.38), (0.23, 0.108), (0.42, 0.125)),
         ((0.055, 0.32), (0.075, 0.08), (0.24, 0.105))),
        spars=(((-0.17, 0.062), (-0.385, 0.062)),
               ((-0.17, 0.37), (-0.305, 0.505)),
               ((0.22, 0.085), (0.425, 0.115))),
        stays=(((-0.16, 0.37), (0.035, 0.08)), ((0.045, 0.385), (0.42, 0.13)),
               ((0.05, 0.33), (0.245, 0.105))),
        ropes=(((-0.16, 0.64), (-0.05, 0.54)), ((-0.16, 0.50), (-0.07, 0.38))),
        yards=((0.038, TURNED, ((0.2, 0.138, None, 0), (0.385, 0.140, 0.235,
                                                        0.150), *TOPSAILS)),),
        flag=BRIG_FLAG, boxes=BRIG_BOXES)),
    "brick_goelette": (BRIG, Rig(
        CANVAS, DARK, DARK, BRIG_MASTS,
        (SPANKER,
         ((0.03, 0.09), (-0.165, 0.10), (-0.095, 0.485), (0.03, 0.39)),
         ((0.09, 0.40), (0.15, 0.28), (0.24, 0.112), (0.42, 0.125)),
         ((0.075, 0.30), (0.075, 0.08), (0.24, 0.11))),
        spars=(((-0.17, 0.062), (-0.385, 0.062)),
               ((-0.17, 0.37), (-0.305, 0.505)),
               ((0.035, 0.088), (-0.17, 0.098)),
               ((0.035, 0.385), (-0.10, 0.495)),
               ((0.22, 0.085), (0.425, 0.115))),
        stays=(((0.045, 0.415), (0.42, 0.13)), ((0.05, 0.33), (0.245, 0.11))),
        yards=((0.038, TURNED, ((0.385, 0.140, None, 0), *TOPSAILS)),),
        flag=BRIG_FLAG, boxes=BRIG_BOXES)),
    "RVg-Sail_Goods_Ship_0": (
        Hull(0.133, (-0.325, 0.235), (-0.352, 0.285), (0.082, 0.050, 0.085),
             BLUFF, (((86, 95, 80), 0.8), ((96, 104, 88), 1.0)),
             (192, 170, 114)),
        Rig(CANVAS, OAK, OAK, ((0.038, 0.545), (-0.25, 0.455)),
            (((0.03, 0.09), (-0.19, 0.09), (-0.165, 0.42), (0.03, 0.345)),
             ((0.05, 0.35), (-0.20, 0.425), (-0.13, 0.55), (0.075, 0.475)),
             ((-0.255, 0.09), (-0.465, 0.09), (-0.465, 0.35), (-0.255, 0.30)),
             ((-0.265, 0.31), (-0.44, 0.345), (-0.385, 0.445),
              (-0.255, 0.415)),
             ((0.09, 0.40), (0.13, 0.30), (0.23, 0.11), (0.42, 0.135)),
             ((0.08, 0.30), (0.08, 0.09), (0.245, 0.105))),
            spars=(((0.09, 0.478), (-0.135, 0.555)),
                   ((0.08, 0.330), (-0.155, 0.42)),
                   ((-0.20, 0.40), (-0.385, 0.45)),
                   ((-0.225, 0.29), (-0.465, 0.35)),
                   ((-0.33, 0.06), (-0.52, 0.105)),
                   ((0.22, 0.08), (0.42, 0.11))),
            stays=(((0.07, 0.43), (0.42, 0.13)), ((0.05, 0.335),
                                                  (0.25, 0.10))),
            boxes=tuple((a, b, -0.018, 0.018, 0.05, 0.062, HATCH, HATCH)
                        for a, b in ((-0.23, -0.145), (-0.105, 0.01))))),
    "RVg-Sail_Passanger_Ship_0": (
        Hull(0.155, (-0.345, 0.31), (-0.398, 0.395), (0.120, 0.098, 0.118),
             DOUBLE, (((50, 48, 48), 0.5), ((70, 70, 68), 1.0)),
             (56, 54, 50)),
        Rig(CANVAS, PINE, PINE, ((-0.19, 0.68), (0.077, 0.50)),
            (((-0.205, 0.155), (-0.405, 0.19), (-0.33, 0.425), (-0.205, 0.35)),
             ((-0.205, 0.38), (-0.32, 0.445), (-0.205, 0.545)),
             ((-0.175, 0.68), (-0.145, 0.55), (-0.05, 0.44), (0.065, 0.445)),
             ((-0.175, 0.55), (-0.15, 0.42), (-0.07, 0.32), (0.065, 0.32)),
             ((-0.05, 0.45), (-0.13, 0.45), (-0.10, 0.36), (0.0, 0.38)),
             ((-0.175, 0.45), (-0.175, 0.15), (0.0, 0.165), (-0.075, 0.32)),
             ((0.085, 0.39), (0.095, 0.15), (0.33, 0.15))),
            spars=(((-0.195, 0.355), (-0.33, 0.435)),
                   ((-0.20, 0.15), (-0.43, 0.19)),
                   ((0.09, 0.132), (0.32, 0.136)),
                   ((0.33, 0.10), (0.485, 0.102))),
            boxes=((-0.145, 0.07, -0.045, 0.045, 0.09, 0.128, (40, 34, 32),
                    (108, 93, 82)),
                   *((s, s + 0.016, -0.046, 0.046, 0.098, 0.119, (82, 98, 112),
                      (108, 93, 82)) for s in (-0.13, -0.09, -0.05, -0.01,
                                               0.03))))),
    "Sail_Post_Ship_0": (
        Hull(0.133, (-0.55, 0.49), (-0.597, 0.592), (0.122, 0.100, 0.122),
             CLIPPER, (((134, 28, 32), 0.14), ((246, 246, 246), 0.36),
                       ((12, 12, 12), 0.93), ((236, 236, 236), 1.0)),
             (132, 102, 30)),
        Rig((222, 227, 219), (138, 124, 86), (176, 148, 66),
            ((0.37, 0.785), (0.115, 0.81), (-0.15, 0.785), (-0.40, 0.66)),
            (((-0.41, 0.15), (-0.52, 0.16), (-0.50, 0.34), (-0.41, 0.50)),
             ((-0.385, 0.50), (-0.33, 0.30), (-0.32, 0.15), (-0.24, 0.16)),
             *(((s + 0.02, 0.69), (s + 0.05, 0.38), (s + 0.22, 0.35))
               for s in (-0.39, -0.15, 0.115)),
             *(((s + 0.02, 0.45), (s + 0.04, 0.15), (s + 0.23, 0.15))
               for s in (-0.15, 0.115)),
             ((0.39, 0.46), (0.42, 0.20), (0.58, 0.19)),
             ((0.52, 0.50), (0.54, 0.30), (0.57, 0.21), (0.68, 0.19))),
            spars=(((0.52, 0.125), (0.685, 0.172)),
                   ((-0.41, 0.33), (-0.52, 0.325))),
            ropes=(((-0.40, 0.65), (-0.15, 0.775)), ((-0.15, 0.775),
                                                     (0.115, 0.80)),
                   ((0.115, 0.80), (0.37, 0.775)), ((0.37, 0.775),
                                                    (0.68, 0.18)),
                   ((-0.40, 0.65), (-0.58, 0.17))),
            yards=tuple(barque(*mast) for mast in CLIPPER_MASTS),
            flag=(-0.625, -0.59, 0.135, 0.185, ((58, 92, 132),)), lamps=True,
            boxes=LIFEBOATS + (
                (-0.10, 0.0, -0.025, 0.025, 0.10, 0.14, (120, 92, 26),
                 (92, 80, 78)),
                (0.48, 0.52, -0.02, 0.02, 0.11, 0.145, (120, 92, 26),
                 (140, 122, 120))))),
}


def between(table, t: float) -> float:
    for (a, u), (b, v) in zip(table, table[1:]):
        if t <= b:
            return u + (v - u) * (t - a) / (b - a)
    return table[-1][1]


def hull(m: Body, h: Hull) -> None:
    """Stations along the ship, longer at the deck than at the water by the
    rake of stem and stern, sharper there, and higher to either end."""
    n = 16
    stern, middle, bow = h.top

    def at(k, share):
        """The point of station `k` this share of the way up."""
        t = k / n
        s = (1 - share) * (h.water[0] + t * (h.water[1] - h.water[0])) \
            + share * (h.deck[0] + t * (h.deck[1] - h.deck[0]))
        end = abs(2 * t - 1) ** 2.5 * ((stern if t < 0.5 else bow) - middle)
        wide = between(h.plan, t)
        return (s, h.beam / 2 * (share * wide + (1 - share) * wide ** 1.5),
                share * (middle + end))
    for k in range(n):
        inside = ((at(k, 0.5)[0] + at(k + 1, 0.5)[0]) / 2, 0.0, middle / 2)
        low = 0.0
        for colour, high in h.paint:
            for way in (1, -1):
                m.face([(s, way * p, z) for s, p, z in
                        (at(k, low), at(k + 1, low), at(k + 1, high),
                         at(k, high))], colour, inside)
            low = high
        (a, p, y), (b, q, z) = at(k, 1.0), at(k + 1, 1.0)
        m.face([(a, p, y), (b, q, z), (b, -q, z), (a, -p, y)], h.floor,
               (a, 0.0, 0.0))
    low = 0.0
    for colour, high in h.paint:
        for k, ahead in ((0, 1.0), (n, -1.0)):
            (a, p, y), (b, q, z) = at(k, low), at(k, high)
            m.face([(a, p, y), (a, -p, y), (b, -q, z), (b, q, z)], colour,
                   (a + ahead, 0.0, 0.0))
        low = high


def sheet(m: Body, pts, colour) -> None:
    """A sail, seen from both sides."""
    for k in range(1, len(pts) - 1, 2):
        part = [pts[0], *pts[k:k + 3]]
        m.face(part, colour)
        m.face(part[::-1], colour)


def square(m: Body, s, turn, sails, canvas, wood) -> None:
    """The sails across the ship on the mast at `s`."""
    def on(u, half, belly):
        """Where a sail `half` to either side is at the share `u` of it."""
        out, fore = half * u, 0.012 + belly * (1 - u * u)
        return (s + fore * math.cos(turn) - out * math.sin(turn),
                out * math.cos(turn) + fore * math.sin(turn))
    edges = (-1.0, -0.5, 0.0, 0.5, 1.0)
    for yard, half, foot, wide in sails:
        m.bar((*on(-1.04, half, 0.0), yard), (*on(1.04, half, 0.0), yard),
              STAY, wood)
        if foot is None:
            continue
        # full under the yard, its foot in its own shade
        fold = foot + 0.35 * (yard - foot)
        middle = half + 0.65 * (wide - half)
        for u, v in zip(edges, edges[1:]):
            sheet(m, [(*on(u, half, 0.0), yard),
                      (*on(v, half, 0.0), yard),
                      (*on(v, middle, FULL), fold),
                      (*on(u, middle, FULL), fold)], canvas)
            sheet(m, [(*on(u, middle, FULL), fold),
                      (*on(v, middle, FULL), fold),
                      (*on(v, wide, FOOT), foot), (*on(u, wide, FOOT), foot)],
                  lit(canvas, 0.9))


class Tacking(Body):
    """A ship with its yards `turn`ed to one side or to the other."""

    def __init__(self, turn: float, tacks):
        super().__init__()
        self.turn, self.tacks = turn, tacks

    def posed(self, angle, view, sun):
        x, y, _ = view.to_camera()
        port, starboard = (
            abs(math.cos(angle + way * self.turn - math.atan2(y, x)))
            for way in (1, -1))
        goes = math.cos(angle - math.atan2(y, x)) < -1e-6
        return self.tacks[(starboard > port + 1e-6) != goes].posed(
            angle, view, sun)


def model(name: str) -> Body:
    shape, rig = SHIPS[name]
    if not rig.yards:
        return rigged(shape, rig, 1)
    return Tacking(rig.yards[0][1],
                   [rigged(shape, rig, way) for way in (1, -1)])


def rigged(shape: Hull, rig: Rig, way: int) -> Body:
    """The ship, the port ends of its yards aft for `way` 1."""
    m = Body()
    hull(m, shape)
    for a, b, p, q, y, z, wall, roof in rig.boxes:
        m.box(a, b, p, q, y, z, wall, roof)
    for s, top in rig.masts:
        m.bar((s, 0.0, 0.5 * shape.top[1]), (s, 0.0, top), SPAR, rig.pole)
        if rig.lamps:
            m.box(s - 0.006, s + 0.006, -0.006, 0.006, top, top + 0.012, LAMP)
    for corners in rig.sails:
        sheet(m, [(s, 0.0, z) for s, z in corners], rig.canvas)
    for lines, thick, colour in ((rig.spars, SPAR, rig.pole),
                                 (rig.stays, STAY, lit(rig.wood, 1.25)),
                                 (rig.ropes, ROPE, (170, 164, 146))):
        for (a, y), (b, z) in lines:
            m.bar((a, 0.0, y), (b, 0.0, z), thick, colour)
    for mast, turn, sails in rig.yards:
        square(m, mast, way * turn, sails, rig.canvas, rig.wood)
    if rig.flag:
        a, b, y, z, colours = rig.flag
        for k, colour in enumerate(colours):
            c, d = (a + (b - a) * i / len(colours) for i in (k, k + 1))
            m.box(c, d, -0.003, 0.003, y, z, colour)
    return m
