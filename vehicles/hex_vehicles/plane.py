"""The model of an aircraft from the numbers read off its sheets
(`specs/airplanes.json`): a round fuselage with pointed ends in the bands of its
paint, wing and tailplane as thin tapered plates, the fin, and the
engines, whose number and place no view shows clearly, from a table."""
from __future__ import annotations

import math
import re
from functools import partial

import numpy as np

from tools.threed.render import dot
from tools.threed.special_colours import LAMP_GREEN, LAMP_RED, lit
from tools.threed.sprite_kit import Body, Shades

# What the name says -> (kind, distances from the axis as a fraction of
# the half span).  The first match counts; most are twin jets.
ENGINES = (
    ("Concorde", "slab", (0.28, 0.42)),
    ("IL-76", "jet", (0.22, 0.38)),
    ("747|A340|A380|707|DC-8", "jet", (0.34, 0.62)),
    ("Comet", "root", (0.13, 0.20)),
    ("DC-6|C-130|Constellation|B-377", "prop", (0.27, 0.52)),
    ("DC-10|MD-11", "tri", (0.34,)),
    ("727", "rear3", ()),
    ("BAC_1-11|DC-9|MD-80|MD-90|CRJ", "rear", ()),
    ("Ju-52", "prop3", (0.30,)),
    ("Rohrbach", "over", (0.19,)),
    ("DC-3|DC-5|F-27|W8B", "prop", (0.28,)),
    ("", "jet", (0.34,)),
)
HIGH_WING = "F-27|C-130|IL-76|DC-5|Rohrbach"
FINS = "Constellation"  # a fin at either tip of the tailplane, and tip tanks
T_TAIL = "727|BAC_1-11|DC-9|MD-80|MD-90|CRJ|IL-76"
# Wings whose paint flows from one shade to the next: `(share of the span,
# paint)`, in place of the measured steps.
WINGS = {
    "F-27_Mail": ((0.2, (247, 247, 242)), (1.0, (246, 238, 0))),
    "F-27_128": ((0.2, (247, 247, 247)), (0.45, (200, 22, 36))),
}
FLOW = 12               # steps in such a wing
SQUARE_ELEV = math.radians(29.5)
BELLY = 0.035           # height over the runway, on its wheels
GREY, DARK = (150, 152, 156), (52, 54, 58)
METAL, SOOT = (208, 210, 212), (34, 34, 36)
GLASS, WHITE, RED = (46, 50, 58), (236, 236, 236), (222, 62, 40)

# Along the fuselage from the tail: (fraction of the length, radius,
# how far the axis rises), the last two in fuselage radii: the tail, and
# the nose, whose `VISOR`th ring begins the windows of the cockpit.
TAILS = {
    "full": ((0.0, 0.12, 0.55), (0.10, 0.45, 0.38), (0.24, 0.90, 0.08),
             (0.32, 1.0, 0.0), (0.44, 1.0, 0.0)),
    "slim": ((0.0, 0.10, 0.75), (0.12, 0.42, 0.50), (0.28, 0.80, 0.18),
             (0.42, 1.0, 0.0), (0.44, 1.0, 0.0)),
}
NOSES = {
    "blunt": ((0.88, 1.0, 0.0), (0.94, 0.80, -0.08), (0.965, 0.62, -0.14),
              (0.985, 0.40, -0.20), (1.0, 0.12, -0.24)),
    "long": ((0.84, 1.0, 0.0), (0.90, 0.86, -0.10), (0.94, 0.66, -0.24),
             (0.975, 0.42, -0.40), (1.0, 0.14, -0.55)),
    "low": ((0.86, 1.0, 0.0), (0.91, 0.80, -0.20), (0.95, 0.50, -0.46),
            (0.98, 0.30, -0.62), (1.0, 0.12, -0.70)),
}
# What is written on them in the place of smeared marks of about the same
# paint: `(word, its middle, its foot over the axis, paint)`.
WORDS = {**{name: ("COOLED", s, up, ink) for name, s, up, ink in (
    ("A300-600C", 0.16, -0.02, (250, 250, 250)),
    ("A310-200C", 0.2, -0.03, (250, 250, 250)),
    ("A330-200f_cooled", 0.18, -0.045, (250, 250, 250)),
    ("A350-900f_cooled", 0.35, -0.035, (211, 213, 249)),
    ("A380-800C", 0.26, -0.035, (236, 234, 255)))},
    "A300-600ST": ("AIRBUS", 0.33, -0.015, (57, 94, 124))}
VISOR = 6
THICK = 0.022           # of a wing at its root, twice that of its tip
KNEE = 0.38             # of the span: the back edge of a wing bends there
LEE = 0.80              # the wing in the shadow of the fuselage

# pak128 drew its aircraft in a light of their own: it comes from the left of
# the picture, low and a little from behind, and is strong.  So many radians
# right of where it comes from is the eye, and so high it stands.
AROUND, HEIGHT = math.radians(109), 0.27
# How light a face is, from one turned away from it to one towards it.
SHEEN = 0.74, 0.74, 0.76, 0.78, 0.86, 0.94, 1.08, 1.18, 1.28, 1.30


def lamp(eye):
    """The direction the light comes from, for a camera that looks from
    `eye`."""
    angle = math.atan2(eye[1], eye[0]) - AROUND
    flat = math.sqrt(1 - HEIGHT * HEIGHT)
    return flat * math.cos(angle), flat * math.sin(angle), HEIGHT


class Sheen(Shades):
    """A paint in that light."""

    def of(self, normal, eye, sun):
        share = (1 + dot(normal, lamp(eye))) / 2
        return self[min(int(round(share, 6) * len(self)), len(self) - 1)]


def polished(colour, shine):
    """`colour` in as much of that light: some aircraft have less."""
    return Sheen(lit(colour, 1 + shine * (f - 1)) for f in SHEEN)


def facing(up: float) -> float:
    """The angle round a fuselage of what the camera that looks down on its
    side sees `up` of the way up."""
    return math.asin(min(max(2 * up - 1, -1.0), 1.0)) + SQUARE_ELEV


def sheen(up: float) -> float:
    """How light such a place is in a view of the side."""
    turn = facing(up)
    towards = math.cos(turn) * math.cos(AROUND) * math.sqrt(1 - HEIGHT ** 2) \
        + math.sin(turn) * HEIGHT
    return SHEEN[min(int((1 + towards) / 2 * len(SHEEN)), len(SHEEN) - 1)]


class Plane(Body):
    """An aircraft, the wing on the side away from the light in the shadow
    of its fuselage: `lee` has what lies there to port and to starboard."""

    def __init__(self):
        super().__init__()
        self.lee = Body(), Body()

    def posed(self, angle, view, sun):
        x, y, _ = lamp(view.to_camera())
        to_port = x * math.sin(angle) - y * math.cos(angle)
        out = Body()
        out.add(self)
        if abs(to_port) > 0.3:
            out.add(self.lee[int(to_port < 0)])
        return out.posed(angle, view, sun)


def plate(m: Body, root, tip, thick, colour) -> None:
    """A wing between two chords, each a `(leading point, trailing
    point)`, as thick as the two of `thick` there."""
    def ring(chord, t):
        (a, b) = chord
        return [(*p[:2], p[2] + dz) for p, dz in
                ((a, -t / 2), (b, -t / 2), (b, t / 2), (a, t / 2))]
    m.solid(*map(ring, (root, tip), thick), colour)


def wing_paint(name: str, spec) -> list:
    """The paints of a wing: `(from this share of the span, paint)`."""
    ends = next((ends for part, ends in WINGS.items() if part in name), None)
    if ends is None:
        return spec["wing"]
    at, paints = zip(*ends)
    return [(k / FLOW, tuple(int(np.interp((k + 0.5) / FLOW, at, c))
                             for c in zip(*paints))) for k in range(FLOW)]


def nacelle(m: Body, s0, s1, p, z, r, polish, colour) -> None:
    """An engine: the hot end, the cowling, a lip of bare metal round the
    dark intake."""
    long = s1 - s0
    rings = [(s0 - 0.25 * long, p, z, 0.35 * r, 0.35 * r),
             (s0 + 0.25 * long, p, z, 0.62 * r, 0.62 * r),
             (s0 + 0.25 * long, p, z, 0.90 * r, 0.90 * r),
             (s0 + 0.55 * long, p, z, r, r),
             (s1 - 0.12 * long, p, z, r, r),
             (s1, p, z, 0.92 * r, 0.92 * r)]
    paint = (SOOT, SOOT, polish(colour), polish(colour), polish(METAL))
    m.tube(rings, lambda i, a: paint[i])
    turn = [math.tau * k / 8 for k in range(8)]
    face = [(s1, p + 0.92 * r * math.cos(a), z + 0.92 * r * math.sin(a))
            for a in turn]
    for a, b in zip(face[1:], face[2:]):
        m.face([face[0], a, b], SOOT, (s0, p, z))


def propeller(m: Body, s, p, z, radius, colour) -> None:
    """The disc a turning one is seen as."""
    disc = [(p + radius * math.cos(math.tau * (k + 0.5) / 8),
             z + radius * math.sin(math.tau * (k + 0.5) / 8))
            for k in range(8)]
    for ahead in (-1.0, 1.0):
        for q, q_ in zip(disc[1:], disc[2:]):
            m.face([(s, *disc[0]), (s, *q), (s, *q_)], tuple(colour),
                   (s - ahead, p, z))
    m.box(s, s + 0.02, p - 0.012, p + 0.012, z - 0.012, z + 0.012, DARK)


def oval_fin(m: Body, s, p, z, polish) -> None:
    """One of the three of the Constellation, white with red lines."""
    n, half, high = 8, 0.05, 0.06
    edge = [(half * math.sqrt(1 - t * t), z + 0.01 + high * t) for t in
            (0.98 * (2 * k / n - 1) for k in range(n + 1))]
    for k, ((a, y), (b, h)) in enumerate(zip(edge, edge[1:])):
        paint = polish(RED if k in (2, 4, 6) else WHITE)
        for q in (p + 0.008, p - 0.008):
            m.face([(s - a, q, y), (s + a, q, y), (s + b, q, h),
                    (s - b, q, h)], paint, (s, p, z))
        for way in (1, -1):
            m.face([(s + way * a, p - 0.008, y), (s + way * a, p + 0.008, y),
                    (s + way * b, p + 0.008, h), (s + way * b, p - 0.008, h)],
                   paint, (s, p, z))


class Skin:
    """Where the paint of a fuselage of `tubes`, rings as `Body.tube` has
    them, about the height `z` lies in the view of its side."""

    def __init__(self, z, tubes):
        self.z, self.tubes = z, tubes

    def at(self, side, s, up, out=0.002):
        """The point the camera sees `up` over the axis on the screen, a
        little `out` of the paint; None beside the fuselage."""
        seen = []
        for rings in self.tubes:
            for (a, _, za, wa, ha), (b, _, zb, wb, hb) in zip(rings,
                                                              rings[1:]):
                if a <= s <= b:
                    t = (s - a) / (b - a)
                    z, wide, high = (u + t * (v - u) for u, v in
                                     ((za, zb), (wa, wb), (ha, hb)))
                    lift = (up - (z - self.z) * math.cos(SQUARE_ELEV)) / high
                    if abs(lift) <= 1:
                        turn = math.asin(lift) + SQUARE_ELEV
                        p = (wide + out) * math.cos(turn)
                        y = z + (high + out) * math.sin(turn)
                        seen.append((p * math.cos(SQUARE_ELEV)
                                     + y * math.sin(SQUARE_ELEV), p, y))
        if not seen:
            return None
        _, p, y = max(seen)
        return s, side * p, y

    def patch(self, m: Body, side, a, b, low, high, colour) -> None:
        """Paint from `a` to `b` along it, `low` to `high` on the screen."""
        pts = [self.at(side, *q) for q in
               ((a, low), (b, low), (b, high), (a, high))]
        if all(pts):
            m.face(pts, colour, ((a + b) / 2, 0.0, self.z))


def bright(colour, ink) -> bool:
    """Whether they are both light or both dark."""
    return (sum(colour) > 420) == (sum(ink) > 420)


def engines(name: str) -> tuple:
    """Their kind and places."""
    return next((kind, places) for pattern, kind, places in ENGINES
                if re.search(pattern, name))


def mounted(name: str, r: float) -> tuple[float, float]:
    """How high over the axis of the fuselage, of the radius `r`, the wing
    is, and how far over it a second one."""
    return (0.85 if re.search(HIGH_WING, name) else -0.45) * r, \
        0.13 if "W8B" in name else 0.0


def build(name: str, spec) -> Body:
    m = Plane()
    s0, s1 = spec["s"]
    length, r = s1 - s0, spec["r"]
    wide = spec["wide"] * r
    polish = partial(polished, shine=spec["shine"])
    z = BELLY + r
    fin_colour = polish(spec["fin_colour"])

    def shade(i, angle):
        """The band a face of the fuselage is in: the camera of the
        measured view looks down on the side it sees."""
        up = 0.5 + 0.5 * math.sin(
            math.atan2(math.sin(angle), abs(math.cos(angle))) - SQUARE_ELEV)
        rings, stern = spec["stern"] or (0, None)
        paint = stern if i < rings else spec["paint"]
        return next((colour for _, q1, colour, _ in paint
                     if colour and up <= q1 + 1e-9), GREY)

    def painted(i, angle):
        if i == VISOR and 0.3 < math.sin(angle) < 0.9:
            return GLASS
        return polish(shade(i, angle))
    tail, nose = spec["shape"]
    tubes = [[(s0 + length * t, 0.0, z + r * rise, wide * f, r * f)
              for t, f, rise in TAILS[tail] + NOSES[nose]]]
    m.tube(tubes[0], painted)
    if spec["hump"]:
        a, b, rise = spec["hump"]
        tubes.append([(s, 0.0, z + up, 0.8 * wide * f, r * f) for s, up, f in
                      ((a - 0.14, 0.0, 0.9), (a + 0.02, rise, 1.0),
                       (b, rise, 1.0),
                       (b + 0.03, 0.4 * rise, 0.9),
                       (b + 0.05, -0.1 * r, 0.7))])
        m.tube(tubes[1], lambda i, angle: polish(shade(VISOR, math.pi / 2)))
    skin = Skin(z, tubes)
    for up, a, b, pitch, long, high, colour in spec["windows"]:
        for k in range(int((b - a) / pitch + 1e-6) + 1):
            for side in (1, -1):
                skin.patch(m, side, a + k * pitch, a + k * pitch + long,
                           (2 * up - 1) * r - high / 2,
                           (2 * up - 1) * r + high / 2, tuple(colour))
    marks = spec["marks"]
    word, middle, foot, ink = next((v for k, v in WORDS.items() if k in name),
                                   (None, 0, 0, None))
    for side, seen in ((1, "port"), (-1, "starboard")):
        for a, b, low, high, colour in marks[seen]:
            if not (word and abs(a - middle) < 0.23 and high < 0.05
                    and bright(colour, ink)):
                skin.patch(m, side, a, b, low, high, polish(colour))
        if word:
            m.write(word, *skin.at(side, middle, foot, 0.006), ink)

    # The wing, its measured edges carried on to the axis.
    span = spec["span"]
    (la, lb), (ta, tb) = spec["lead"], spec["trail"]
    up, gap = mounted(name, r)
    knee, deeper = KNEE, spec["root"]

    def chord(p, lift=0.0):
        lead, trail = lb + la * p, tb + ta * p
        if p < knee * span:         # the inner part has a longer chord
            trail -= deeper * (1 - p / (knee * span))
        h = z + up + spec["rise"] * p / span + lift
        return (lead, p, h), (min(trail, lead - 0.035), p, h)
    for side, lee in zip((1, -1), m.lee):
        def on(c):
            return [(s, side * p, h) for s, p, h in c]
        for lift in (0.0, gap) if gap else (0.0,):
            stops = [*wing_paint(name, spec), (1.0, None)]
            if deeper and all(abs(a - knee) > 0.01 for a, _ in stops):
                i = sum(a < knee for a, _ in stops)
                stops.insert(i, (knee, stops[i - 1][1]))
            for (a, colour), (b, _) in zip(stops, stops[1:]):
                plate(m, on(chord(a * span, lift)), on(chord(b * span, lift)),
                      [THICK * (1 - q / 2) for q in (a, b)], polish(colour))
        stops = [(a, b, c) for (a, c), (b, _) in zip(stops, stops[1:])]
        # nothing shades a wing on top of the fuselage
        reach = 0.0 if gap or re.search(HIGH_WING, name) \
            else min(2.5 * wide / span, 0.5)
        for a, b, colour in stops:
            if a < reach:       # just over the plate, which thins to its tip
                panel = [(s, p, h + 0.012) for q in (a, min(b, reach))
                         for s, p, h in on(chord(q * span))]
                lee.face([panel[i] for i in (0, 1, 3, 2)],
                         polish(lit(colour, LEE)), (0.0, 0.0, -1.0))
        for a, b, low, high, colour in marks["wing"]:
            if low * side > 0:
                def over(s, p):
                    _, _, h = chord(abs(p), gap)[0]
                    return s, p, h + THICK / 2 + 0.002
                m.face([over(a, low), over(b, low), over(b, high),
                        over(a, high)], polish(colour), (a, low, 0.0))
        if gap:
            for f in (0.45, 0.85):
                for s, p, h in on(chord(f * span)):
                    m.bar((s, p, h), (s, p, h + gap), 0.01, DARK)

    # Fin and tailplane, their edges measured as the wing's are.
    top, *fin_edges = spec["fin"]
    foot = 0.75 * r
    tail, tail_lead, tail_trail = spec["tail"]
    if re.search(FINS, name):
        for p in (0.0, tail, -tail):
            oval_fin(m, s0 + 0.045 * length, p, z + spec["tail_up"], polish)
        (a, p, h), (b, _, _) = chord(0.99 * span)
        for side in (1, -1):
            m.tube([(s, side * p, h, q, q) for s, q in
                    ((b - 0.04, 0.004), (b, 0.014), (a, 0.018),
                     (a + 0.04, 0.012), (a + 0.05, 0.004))],
                   lambda i, a: (DARK, polish(WHITE), polish(WHITE), DARK)[i])
    else:
        ends = [(a * h + b, z + h) for (a, b), hs in
                zip(fin_edges, ((foot, top), (top, foot))) for h in hs]
        middle = (s0 + 0.05 * length, 0.0, z + foot)
        for q in (0.01, -0.01):
            m.face([(s, q, h) for s, h in ends], fin_colour, middle)
        for (a, ha), (b, hb) in zip(ends, ends[1:] + ends[:1]):
            m.face([(a, -0.01, ha), (a, 0.01, ha), (b, 0.01, hb),
                    (b, -0.01, hb)], fin_colour, middle)
        for q, seen in ((0.012, "fin_port"), (-0.012, "fin_starboard")):
            for a, b, low, high, colour in marks[seen]:
                m.face([(s, q, z + h) for s, h in
                        ((a, low), (b, low), (b, high), (a, high))],
                       polish(colour), middle)
    if "Concorde" not in name:
        tz = z + spec["tail_up"]
        for side in (1, -1):
            plate(m, *([(edge[0] * p + edge[1], side * p, tz + 0.1 * p)
                        for edge in (tail_lead, tail_trail)]
                       for p in (0.0, tail)),
                  (0.014, 0.007), polish(spec["tail_colour"]))

    # Engines.
    kind, _ = engines(name)
    pod = tuple(spec["pod_colour"])
    size, ahead, under, long = spec["pods"]
    er = size * r
    for f in spec["places"]:
        p = f * span
        lead, h = chord(p)[0][0], chord(p)[0][2]
        for side in (1, -1):
            if kind in ("jet", "tri"):
                nacelle(m, lead + ahead - long, lead + ahead + 0.02, side * p,
                        h - under * er, er, polish, pod)
            elif kind in ("prop", "prop3"):
                nacelle(m, lead + ahead - long, lead + ahead + 0.01, side * p,
                        h - under * er, er, polish, pod)
                propeller(m, lead + ahead + 0.02, side * p, h - under * er,
                          *spec["propeller"])
            elif kind == "over":        # on struts, and floats below
                middle = lead - 0.45 * (lead - chord(p)[1][0])
                high = h + 0.065
                m.box(middle - 0.10, middle + 0.05, side * p - 0.014,
                      side * p + 0.014, high - 0.014, high + 0.014, DARK)
                for s in (middle - 0.05, middle + 0.02):
                    m.bar((s, side * p, h), (s, side * p, high), 0.016, DARK)
                propeller(m, middle + 0.055, side * p, high, 0.04, WHITE)
                q = side * 0.33 * span
                m.box(middle - 0.10, middle + 0.07, q - 0.013, q + 0.013,
                      BELLY, BELLY + 0.03, DARK)
                m.bar((middle, q, BELLY), (middle, q, h), 0.014, DARK)
            elif kind == "slab":
                trail = chord(p)[1][0]
                m.box(trail, trail + 0.2, side * p - 0.02, side * p + 0.02,
                      h - 0.04, h, GREY)
            elif kind == "root":
                m.box(lead - 0.01, lead + 0.005, side * p - 0.016,
                      side * p + 0.016, h - 0.012, h + 0.014, DARK)
            if kind == "prop3":     # its cowling goes on over the wing
                own = spec["tail_colour"]
                m.box(chord(p)[1][0], lead, side * p - 0.03, side * p + 0.03,
                      h, h + 0.02,
                      own if max(own) - min(own) > 60 else SOOT)
    if kind == "prop3":
        propeller(m, s1, 0.0, z - 0.2 * r, *spec["propeller"])
    if kind.startswith("rear"):
        for side in (1, -1):
            front = s0 + 0.27 * length + ahead
            nacelle(m, front - long, front, side * (r + 0.8 * er),
                    z + r - under * er, 0.8 * er, polish, pod)
    if kind == "tri":
        nacelle(m, s0 - 0.01, s0 + 0.13 * length, 0.0,
                z + r + 0.35 * (top - r), 0.9 * er, polish, pod)
    if kind == "rear3":
        nacelle(m, s0 + 0.08 * length, s0 + 0.24 * length, 0.0, z + 1.35 * r,
                0.75 * er, polish, pod)
    # Lights at the tips of the wing, green to starboard.
    for side, colour in ((1, LAMP_RED), (-1, LAMP_GREEN)):
        (s, _, h), _ = chord(span)
        m.box(s - 0.016, s, side * (span - 0.004), side * (span + 0.008),
              h - 0.006, h + 0.006, colour)
    return m
