"""The heads and tails of trains whose nose sections cannot draw, written
as the private cars are (`cars.py`).  Each has a `body`, whose width and
height change along its length, on two bogies, and coats of paint that
follow the body, each a little over the one before.

A body is a list of cross-sections, `(s, width, bottom, top)`.  A coat is a
stretch of its sides, on both alike, or of its top: `long` pixels from each
of `at`, both counted from the tail, `low` to `high` pixels up, as in
pak128's side view.  A pair of heights is that at the two ends of the
stretch.  Windows are a coat too, and a windscreen is one on the top.
`fit.py` keeps the numbers it finds in `specs/heads.json`."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from tools.threed.special_colours import (
    LAMP_RED as RED, LAMP_WHITE as WHITE, LAMP_YELLOW as YELLOW, PLAYER)

from .parts import box, hull
from .shapes import shape

LAYER = 0.01            # of paint, in pixels
WIDE, HIGH = 1.2, 0.3    # the bevel along the edges of a roof
STARTS = {}             # as in `kinds.py`


# --- The vehicle -------------------------------------------------------------

def bogies(m):
    return [box("bogie", m.rear + s, m.rear + s + 3, m.wide - 0.2, 0, 2,
                row=(2, m.front - m.rear)) for s in (-4, 1)]


STARTS[bogies] = ({"tail": 0.0, "nose": 1.0, "rear": 0.2, "front": 0.8},
                  {}, 3.0)


def body(paint, sections, *coats):
    along, *across = np.transpose(sections)

    def section(s):
        return [float(np.interp(s, along, v)) for v in across]

    def stretch(s0, s1):
        """The sections from `s0` to `s1`, by twos."""
        cuts = [s0, *(float(s) for s in along if s0 < s < s1), s1]
        return list(zip(cuts, cuts[1:]))

    def parts(m):
        m = SimpleNamespace(tail=m.tail, end=float(along[-1]),
                            section=section, stretch=stretch)
        whole = float(max(across[0]))
        return [part for layer in (side(paint, 0, whole), roof(paint, whole))
                for part in layer(m, 0.0)] + [
            part for i, coat in enumerate(coats, 1)
            for part in coat(m, LAYER * i)]
    return parts


def turned(parts):
    """The same at the other end of the train."""
    def other(m):
        ends = m.tail + m.nose
        return [[paint, [ends - s1, *front], [ends - s0, *back], more]
                for paint, (s0, *back), (s1, *front), more in parts(m)]
    return other


# --- Its coats ---------------------------------------------------------------

def coat(across):
    """What gives the width, bottom and top of a coat at `s`, and what a part
    has besides (`parts.py`), made one."""
    def painter(paint, *how, long=None, at=(0,)):
        def parts(m, out):
            found = []
            for s0 in at:
                s1 = min(s0 + long, m.end) if long else m.end
                ends = [across(m, s, (s - s0) / (s1 - s0), out, *how)
                        for pair in m.stretch(s0, s1) for s in pair]
                cuts = [m.tail + s + out * (s == m.end) - out * (s == 0)
                        for pair in m.stretch(s0, s1) for s in pair]
                found += [hull(paint, (a, *back), (b, *front), **more)
                          for a, b, (*back, more), (*front, _) in zip(
                              cuts[::2], cuts[1::2], ends[::2], ends[1::2])
                          if back[2] > back[1] or front[2] > front[1]]
            return found
        return parts
    return painter


def bevel(bottom, top):
    return min(HIGH, (top - bottom) / 2)


def between(v, share):
    """A number, or a pair of them that it goes from and to."""
    a, b = v if isinstance(v, tuple) else (v, v)
    return a + (b - a) * share


@coat
def side(m, s, share, out, low, high):
    wide, bottom, top = m.section(s)
    high = min(between(high, share), top - bevel(bottom, top))
    return wide + 2 * out, min(max(between(low, share), bottom), high), high, \
        {}


@coat
def roof(m, s, share, out, wide, up=0.0):
    """As `wide` as the body it goes down over the edges too."""
    most, bottom, top = m.section(s)
    wide, edge = between(wide, share), bevel(bottom, top)
    low = min(wide, most + 2 * out)
    return low, top - edge, top + up + out, {
        "top": min(low, most - 2 * WIDE + 2 * out) / low}


def back(paint, wide, low, high):
    return lambda m, out: [
        box(paint, m.tail - out, m.tail + 1, wide, low, high)]


def gangway(wall, frame, door, top=11):
    """The end that is coupled."""
    return (back(wall, 12, 1, top), back(frame, 7, 1, 9.4),
            back(door, 4, 2, 8.4))


def lamps(s, p, low=None):
    """One on either side, where the body is highest or `low` up."""
    def parts(m, out):
        z = m.section(s)[2] - 0.6 if low is None else low
        return [box("head", m.tail + s - 0.6, m.tail + s + 0.7, 1.2,
                    z, z + 1.2, p=p)]
    return parts


def pantograph(s, z, high=6):
    """A bent arm with a bow across it on a roof `z` up, low if folded."""
    def parts(m, out=0):
        a = m.tail + s
        return [hull("arm", (a - 3, 1, z + high / 2 - 1, z + high / 2),
                     (a + 2, 1, z, z + 1)),
                hull("arm", (a - 3, 1, z + high / 2 - 1, z + high / 2),
                     (a + 2, 1, z + high - 1, z + high)),
                box("arm", a + 1, a + 2, 8, z + high - 1, z + high)]
    return parts


# --- The trains there are ----------------------------------------------------

# The steps of a player's ramp, from the darkest.
FIRST, SECOND = PLAYER


def train(heads: str, tails: str, livery, head=WHITE, first=(), **known):
    """A head, with what only the `first` car has, and the tail, which is
    the head turned, with red lamps."""
    return [shape(bogies, heads, livery, *first, head=head, **known),
            shape(bogies, tails, turned(livery), head=RED, **known)]


ROUND = ((0, 12, 1, 11), (36, 12, 1, 11), (41, 11.4, 1, 6.3),
         (44, 9.5, 1, 3), (45, 7, 1.5, 2.5))


def ace3(*windows):
    return body(
        "white", ROUND, side("dark", 1, 2), side("grey", 2, 3),
        side("sky", 3, 4, long=36), side("blue", 4, 5, long=36),
        side("sky", (3, 2), (4, 3), at=(36,)),
        side("blue", (4, 3), (5, 4), at=(36,)), *windows,
        side("glass", 5, 9, long=3, at=(34,)), side("rim", 1, 11, long=1),
        roof("crown", 8, long=36), roof("glass", 9, long=5.5, at=(37,)),
        lamps(42.5, 1.5), lamps(44, 3.5), *gangway("rim", "grey", "door"))


ACE3 = {"head": YELLOW, "glass": (77, 77, 77), "crown": (242, 242, 242),
        "rim": (45, 45, 45), "door": (20, 20, 20)}


SHAPES = [
    *train("Haru-X2000", "Haru-X2000_rear", body(
        "white", ROUND,
        side("dark", 1, 3), side("frame", 3, 4), side("grey", 4, 5, long=32),
        side("sky", 5, 6, long=42), side("glass", 6, 8, long=35, at=(1,)),
        side("blue", 8, 10, long=36, at=(1,)),
        side("blue", (6, 5), (10, 7), long=6, at=(36,)),
        side("rim", 1, 11, long=1),
        roof("light", 12, long=32), roof("roof", 8, long=31),
        roof("hatch", 6, long=4, at=(4, 11, 15)),
        roof("glass", 9, long=5, at=(37,)), lamps(41, 1.5),
        *gangway("rim", "light", "door")),
           head=YELLOW, first=[pantograph(7, 11)], arm=(136, 40, 40),
           glass=(53, 53, 53), door=(20, 20, 20), rim=(73, 73, 73)),
    *train("Eurostar-E320", "Eurostar-E320.15", body(
        "grey", ROUND,
        side("dark", 1, 2), side("blue", 5, 10), side("yellow", 4, 5),
        side("yellow", 6, 7, long=7, at=(1,)),
        side("pale", 4, 6, long=7, at=(1,)), side("white", 10, 11),
        side("glass", 7, 9, long=3, at=range(5, 27, 4)),
        side("pale", 2, 11, long=3, at=(28,)),
        side("glass", 6, 9, long=1, at=(29,)),
        side("glass", (7, 6), (9, 8), long=4, at=(33,)),
        side("yellow", (4, 3), (6, 5), at=(38,)), side("rim", 1, 11, long=1),
        roof("roof", 12, long=37), roof("middle", 8, long=37),
        roof("ridge", 4, long=37), roof("yellow", 12, long=7, at=(37,)),
        roof("glass", 8, long=5, at=(37.5,)), lamps(42.5, 0.5),
        *gangway("rim", "grey", "door")),
           head=YELLOW, roof=FIRST[0], middle=FIRST[1], ridge=FIRST[2],
           yellow=SECOND[4], glass=(77, 77, 77), white=(213, 213, 213),
           rim=(66, 67, 69), door=(20, 20, 20)),
    *train("ACE3-407", "ACE3-407.5", ace3(
        side("glass", 6, 9, long=24, at=(4,)),
        side("rim", 6, 9, long=1, at=range(3, 29, 4))), **ACE3),
    *train("IPE3-407", "IPE3-407.5", ace3(
        side("glass", 6, 9, long=4, at=(2, 8, 23)),
        side("glass", 6, 9, long=1, at=(28,)),
        side("door", 2, 10, long=7, at=(14,)),
        side("glass", 3, 10, long=5, at=(15,))), **ACE3),
    *train("Thunder_(front_engine)", "Thunder_(rear_engine)", body(
        "navy", ((0, 11, 0, 12.3), (20, 11, 0, 12.3), (28, 10.8, 0, 10),
                 (34, 10.5, 0, 7), (40, 9.5, 0, 4), (44, 8, 0, 2),
                 (46, 5, 0, 1.2)),
        side("steel", (11, 10), 12, long=20),
        side("pale", (9, 8.5), (11, 10), long=14),
        side("pale", (8.5, 6), (10, 7.5), long=14, at=(14,)),
        side("violet", 4, (9, 8.5), long=14),
        side("violet", (4, 3), (8.5, 6), long=14, at=(14,)),
        side("violet", 3, (6, 3), long=13, at=(28,)),
        side("pale", 3, (4.5, 3.5), long=28),
        roof("steel", 9, long=20), roof("mist", (3, 6), long=12, at=(16,)),
        roof("mist", (6, 1), long=14, at=(28,)),
        roof("pale", (1, 3), long=10, at=(18,)),
        roof("pale", (3, 1), long=10, at=(28,)),
        back("mist", 5, 1, 9), side("head", 1.5, 4, long=3, at=(41.5,)),
        roof("navy", 5, at=(41,)), pantograph(11, 12.3, 4)),
           head=YELLOW, arm=(66, 199, 255), navy=(45, 53, 80),
           steel=(85, 93, 120), pale=(215, 230, 240), mist=(150, 160, 178),
           violet=(82, 85, 178)),
    *train("TGV_4400", "TGV_4400_Back", body(
        "white", ((0, 11, 1, 13), (32, 11, 1, 13), (40, 10.6, 1, 8),
                  (44, 10, 1, 5), (48, 8, 2, 3)),
        side("dark", 1, 3), side("blue", 3, 7), side("line", 7, 8, long=34),
        side("gold", 8, 10, long=6, at=(2, 12, 23)),
        side("dark", 11, 12, long=13, at=(15,)),
        side("dark", 10, 12, long=2, at=(35,)),
        roof("roof", 6, long=19, at=(4,)),
        roof("roof", 7, long=2, at=(25, 28, 31)),
        roof("glass", 8.5, long=8, at=(34,)), back("back", 8, 1, 10),
        lamps(46, 3), pantograph(13, 13, 2)), arm=(77, 77, 77),
           white=(180, 184, 184), glass=(77, 77, 77)),
    *train("RVg_Spike_Duplex", "RVg_Spike_Duplex_tail", body(
        "white", ((0, 12.5, 0, 13), (46, 12.5, 0, 13), (54, 12, 0, 8),
                  (59, 10.5, 0, 3.5), (60, 9, 0.5, 2.5)),
        side("frame", 0, 2), side("navy", 2, 9, long=46),
        side("navy", 1, (9, 3), long=13, at=(46,)),
        side("line", 8, 9, long=46), side("line", 3, 4, long=46),
        side("pale", 9, 11, long=46), side("dark", 11, 12, long=46),
        side("dark", 12, 13, long=16, at=(23,)),
        roof("dark", 7, long=8, at=(4,)),
        roof("grille", 7, long=4, at=(24, 30, 36, 41)),
        roof("white", 3, long=24, at=(22,)),
        roof("rim", 8.5, long=8, at=(48.5,)),
        roof("glass", 5, long=5, at=(50.5,)), back("back", 12.5, 0, 11),
        pantograph(11, 13, 8)), arm=(80, 80, 80), glass=(205, 222, 222),
           white=(218, 221, 221), grille=(140, 141, 139), rim=(72, 77, 77),
           dark=(60, 60, 60), back=(25, 25, 25)),
    *train("RVg_Thunder_2", "RVg_Thunder_2_Back", body(
        "navy", ((0, 11, 1, 11.5), (20, 11, 1, 11.5), (32, 11, 1, 9.7),
                 (40, 10.8, 1, 7), (45, 10, 1, 4.2), (48, 8, 1, 2)),
        side("light", 10, 12, long=22),
        side("silver", 9, 10, long=25, at=(1,)),
        side("silver", (9, 7), (10, 8), long=10, at=(26,)),
        side("dark", 6, 9, long=19, at=(2,)),
        side("glass", 6, 9, long=3, at=(4, 9, 15)),
        side("steel", 3, 4, long=13, at=(2,)),
        roof("dark", 7, long=7, at=(1,)), roof("silver", 6, long=21, at=(8,)),
        roof("steel", 5, long=5, at=(29,)), roof("dark", 7, long=8, at=(34,)),
        roof("pale", 4, long=3, at=(42,)), back("dark", 6, 1, 9),
        lamps(46.6, 2, 1.6), pantograph(6, 11.5)),
           head=YELLOW, arm=(204, 204, 194), pale=(229, 229, 219),
           silver=(188, 189, 180), light=(71, 83, 126), dark=(44, 45, 48),
           glass=(87, 101, 111)),
    *train("Haru_E3_KOMACHI", "Haru_E3_KOMACHI_(rear)", body(
        "white", ((0, 12, 1, 11), (32, 12, 1, 11), (38, 11.8, 1, 8.2),
                  (43, 11, 1, 4.2), (46, 9, 1, 2.2), (47, 7, 1.5, 2)),
        side("dark", 1, 2), side("grey", 2, 3), side("blue", 3, 4),
        side("glass", 5, 8, long=2, at=(7, 14)),
        side("glass", 5, 8, long=3, at=(18, 22, 26)),
        side("pink", 5, 8, long=2, at=(3,)),
        roof("roof", 7, long=26, at=(2,)), roof("black", 9, long=12, at=(33,)),
        back("dark", 5, 1, 8), lamps(41.5, 2)),
           head=YELLOW, black=(39, 39, 39), pink=(190, 160, 180),
           glass=(77, 77, 77), dark=(30, 30, 30), white=(212, 212, 212)),
    *train("RVg_R-100_(front_engine)", "RVg_R-100_(rear_engine)", body(
        "white", ((0, 11.5, 1, 11), (46, 11.5, 1, 11), (51, 11, 1, 8),
                  (54, 10.5, 1, 5), (55.5, 9, 1, 3)),
        side("frame", 1, 2), side("grey", 2, 4), side("brown", 5, 9, long=43),
        side("glass", 6, 8, long=43), side("orange", 2, 10, long=3, at=(15,)),
        side("orange", (5, 4), (10, 8), at=(43,)),
        roof("vent", 7, long=2, at=(6, 11, 34, 39)),
        roof("white", 3, long=40),
        roof("dark", 11, long=5.5, at=(47,)),
        roof("glass", 6, long=5, at=(48,)), back("dark", 11.5, 1, 11),
        lamps(55, 3)), dark=(43, 43, 42), glass=(120, 128, 128),
           white=(236, 234, 227), vent=(62, 62, 62), brown=(115, 79, 65)),
    *train("RVg_M1", "RVg_M1_tail", body(
        "scarlet", ((0, 11.5, 1, 10.7), (28, 11.5, 1, 11),
                    (37, 11.5, 1, 10.6), (43, 11.5, 1, 8.5),
                    (47, 11, 1, 5.5), (49, 10, 1, 2.5)),
        side("dark", 1, 2), side("grey", 2, 10, long=30),
        side("grey", 2, (10, 3), long=12, at=(30,)),
        side("frame", 5, 9, long=30),
        side("window", 6, 8, long=4, at=range(2, 28, 6)),
        roof("rib", 7, long=1, at=(10, 12, 14)),
        roof("yellow", 12, long=10, at=(22,)),
        side("yellow", (9.5, 7), 11, long=8, at=(34,)),
        roof("yellow", 9.5, long=16, at=(32,)),
        roof("black", 6, long=8, at=(33,)),
        roof("glass", 7, long=5.5, at=(41.5,)), back("grey", 11.5, 1, 9),
        back("dark", 6, 1, 8), pantograph(6, 10.7, 9)),
           arm=(80, 85, 85), glass=(204, 208, 207), black=(14, 14, 14),
           yellow=(241, 212, 75), scarlet=(175, 64, 38), frame=(50, 55, 55),
           window=(104, 118, 118), rib=(89, 40, 28)),
    *train("RVg_Tigress", "RVg_Tigress_Back", body(
        "orange", ((0, 11, 1, 13.3), (30, 11, 1, 13.3), (35, 11, 1, 12.3),
                   (40, 10.6, 1, 10.4), (44, 10, 1, 8.6), (47, 9, 1, 6.5),
                   (49, 8.6, 1, 4)),
        side("navy", 2, 11, long=30), side("navy", 1, (11, 4), at=(30,)),
        side("dark", 1, 2, long=45), side("brown", 4, 5, long=40),
        side("band", 6, 9, long=30), side("glass", 6, 8, long=3,
                                          at=(4, 10, 16)),
        side("orange", 5, (8, 6), long=9, at=(31,)),
        side("amber", 11, 12.2, long=30),
        side("amber", (11, 9.5), (12.2, 11.2), long=5, at=(30,)),
        side("amber", (9.5, 5), (11.2, 6.2), long=12, at=(35,)),
        roof("shine", 9.4, long=42), roof("orange", 7.4),
        roof("navy", 4, long=40), roof("screen", 6, long=5, at=(39,)),
        back("orange", 11, 1, 12), back("dark", 6, 2, 11),
        lamps(48.5, 2.5, 2), pantograph(5, 13.3)),
           head=YELLOW, orange=(173, 82, 8), amber=(246, 126, 34),
           shine=(254, 160, 70), band=(41, 40, 38), glass=(87, 101, 111),
           screen=(75, 77, 79), arm=(190, 190, 180)),
    *train("BR-373_Eurostar", "BR-373_Back", body(
        "white", ((0, 12, 1, 11), (32, 12, 1, 11), (37, 12, 1, 10),
                  (41, 11.5, 1, 7.6), (44, 10.5, 1, 5.6), (48, 8, 1, 3.4)),
        side("dark", 1, 3, long=42), side("gold", 3, 4, long=42),
        side("blue", 1, 2, at=(42,)),
        side("panel", 5, 10, long=25, at=(1,)),
        side("glass", 5, 9, long=1, at=(29,)),
        side("blue", 6, 8, long=3, at=(33,)), side("light", 10, 11, long=33),
        side("yellow", (6, 4), (10, 6), long=9, at=(37,)),
        roof("blue", 12, long=37), roof("rail", 3, long=9, at=(3, 15)),
        roof("yellow", 12, long=8, at=(37,)), roof("blue", 7, long=3,
                                                   at=(37,)),
        roof("screen", 7, long=5, at=(38,)), back("panel", 7, 1, 9),
        lamps(46.8, 2.5, 3), pantograph(7, 11, 4)),
           blue=FIRST[0], yellow=SECOND[4], light=(215, 215, 215),
           rail=(48, 52, 56), screen=(46, 54, 60), arm=(60, 64, 66),
           gold=SECOND[1], dark=(60, 60, 60), white=(186, 188, 186),
           glass=(42, 42, 42)),
]
