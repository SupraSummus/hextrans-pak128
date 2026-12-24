"""The model of an aircraft from its measured spec (`measure.py`,
`measure_plane`): a round fuselage with pointed ends in the bands of its
paint, wing and tailplane as thin tapered plates, the fin, and the
engines, whose number and place no view shows clearly, from a table."""
from __future__ import annotations

import math
import re

from tools.threed.special_colours import lit
from tools.threed.sprite_kit import Body, Shades

# What the name says -> (kind, distances from the axis as a fraction of
# the half span).  The first match counts; most are twin jets.
ENGINES = (
    ("Concorde", "slab", (0.28, 0.42)),
    ("747|A340|A380|707|DC-8|IL-76", "jet", (0.34, 0.62)),
    ("Comet", "root", (0.13, 0.20)),
    ("DC-6|C-130|Constellation|B-377", "prop", (0.27, 0.52)),
    ("DC-10|MD-11", "tri", (0.34,)),
    ("727", "rear3", ()),
    ("BAC_1-11|DC-9|MD-80|MD-90|CRJ", "rear", ()),
    ("Ju-52", "prop3", (0.30,)),
    ("DC-3|DC-5|F-27|W8B|Rohrbach", "prop", (0.28,)),
    ("", "jet", (0.34,)),
)
HIGH_WING = "F-27|C-130|IL-76|DC-5|Rohrbach"
FINS = "Constellation"  # a fin at either tip of the tailplane too
T_TAIL = "727|BAC_1-11|DC-9|MD-80|MD-90|CRJ|IL-76"
SQUARE_ELEV = math.radians(29.5)
BELLY = 0.035           # height over the runway, on its wheels
GREY, DARK = (150, 152, 156), (52, 54, 58)
METAL, SOOT = (208, 210, 212), (34, 34, 36)
GLASS = (46, 50, 58)

# Along the fuselage from the tail: (fraction of the length, radius,
# how far the axis rises), the last two in fuselage radii.
SHAPE = ((0.0, 0.12, 0.55), (0.10, 0.45, 0.38), (0.24, 0.90, 0.08),
         (0.32, 1.0, 0.0), (0.44, 1.0, 0.0), (0.88, 1.0, 0.0),
         (0.94, 0.80, -0.08), (0.965, 0.62, -0.14), (0.985, 0.40, -0.20),
         (1.0, 0.12, -0.24))
VISOR = 6               # the ring of `SHAPE` with the windows of the cockpit


def rounded(colour):
    """The paint of a round thing in the light that falls on it, darker in
    the shade by as much as it is lighter towards the sun."""
    return Shades(lit(colour, 1 + f) for f in
                  (-0.14, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12))


def plate(m: Body, root, tip, thick, colour) -> None:
    """A wing between two chords, each a `(leading point, trailing
    point)`, as thick as `thick` at the root."""
    def ring(chord, t):
        (a, b) = chord
        return [(*p[:2], p[2] + dz) for p, dz in
                ((a, -t / 2), (b, -t / 2), (b, t / 2), (a, t / 2))]
    m.solid(ring(root, thick), ring(tip, thick / 2), colour)


def nacelle(m: Body, s0, s1, p, z, r, colour) -> None:
    """An engine: the hot end, the cowling, a lip of bare metal round the
    dark intake."""
    long = s1 - s0
    rings = [(s0 - 0.25 * long, p, z, 0.35 * r, 0.35 * r),
             (s0 + 0.05 * long, p, z, 0.62 * r, 0.62 * r),
             (s0 + 0.05 * long, p, z, 0.85 * r, 0.85 * r),
             (s0 + 0.45 * long, p, z, r, r),
             (s1 - 0.12 * long, p, z, r, r),
             (s1, p, z, 0.92 * r, 0.92 * r)]
    paint = (SOOT, SOOT, rounded(colour), rounded(colour), rounded(METAL))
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
    m.solid([(s, *q) for q in disc], [(s + 0.008, *q) for q in disc],
            tuple(colour))
    m.box(s, s + 0.02, p - 0.012, p + 0.012, z - 0.012, z + 0.012, DARK)


def cabin(m: Body, z, r, up, a, b, pitch, long, high, colour) -> None:
    """A row of windows from `a` to `b` along both sides of a fuselage of
    the radius `r` about `z`, `up` of the way up what the camera sees of
    the side, each `long` and `high`."""
    turn = math.asin(min(max(2 * up - 1, -1.0), 1.0)) + SQUARE_ELEV
    low, top = (turn + way * high / r / 2 for way in (-1, 1))
    for k in range(int((b - a) / pitch + 1e-6) + 1):
        s = a + k * pitch
        for side in (1, -1):
            m.face([(t, side * 1.02 * r * math.cos(angle),
                     z + 1.02 * r * math.sin(angle)) for t, angle in
                    ((s, low), (s + long, low), (s + long, top), (s, top))],
                   tuple(colour), (s, 0.0, z))


def mounted(name: str, r: float) -> tuple[float, float]:
    """How high over the axis of the fuselage, of the radius `r`, the wing
    is, and how far over it a second one."""
    return (0.85 if re.search(HIGH_WING, name) else -0.45) * r, \
        0.13 if "W8B" in name else 0.0


def build(name: str, spec) -> Body:
    m = Body()
    s0, s1 = spec["s"]
    length, r = s1 - s0, min(spec["r"], 0.085)
    z = BELLY + r
    fin_colour = tuple(spec["fin_colour"])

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
        if i == VISOR and 0.3 < math.sin(angle) < 0.99:
            return GLASS
        return rounded(shade(i, angle))
    m.tube([(s0 + length * t, 0.0, z + r * rise, r * f, r * f)
            for t, f, rise in SHAPE], painted)
    for row in spec["windows"]:
        cabin(m, z, r, *row)

    # The wing, its measured edges carried on to the axis.
    span = spec["span"]
    (la, lb), (ta, tb) = spec["lead"], spec["trail"]
    up, gap = mounted(name, r)

    def chord(p, lift=0.0):
        lead, trail = lb + la * p, tb + ta * p
        h = z + up + spec["rise"] * p / span + lift
        return (lead, p, h), (min(trail, lead - 0.035), p, h)
    for side in (1, -1):
        def on(c):
            return [(s, side * p, h) for s, p, h in c]
        for lift in (0.0, gap) if gap else (0.0,):
            stops = [*spec["wing"], (1.0, None)]
            for (a, colour), (b, _) in zip(stops, stops[1:]):
                plate(m, on(chord(a * span, lift)), on(chord(b * span, lift)),
                      0.022, tuple(colour))
        if gap:
            for f in (0.45, 0.85):
                for s, p, h in on(chord(f * span)):
                    m.bar((s, p, h), (s, p, h + gap), 0.01, DARK)

    # Fin and tailplane, their edges measured as the wing's are.
    top, *fin_edges = spec["fin"]
    foot = 0.75 * r
    tail, tail_lead, tail_trail = spec["tail"]
    high_tail = re.search(T_TAIL, name)
    ends = [(a * h + b, z + h) for (a, b), hs in
            zip(fin_edges, ((foot, top), (top, foot))) for h in hs]
    for p in (0.0, tail, -tail) if re.search(FINS, name) else (0.0,):
        middle = (s0 + 0.05 * length, p, z + foot)
        for q in (p + 0.01, p - 0.01):
            m.face([(s, q, h) for s, h in ends], fin_colour, middle)
        for (a, ha), (b, hb) in zip(ends, ends[1:] + ends[:1]):
            m.face([(a, p - 0.01, ha), (a, p + 0.01, ha), (b, p + 0.01, hb),
                    (b, p - 0.01, hb)], fin_colour, middle)
    if "Concorde" not in name:
        tz = z + (top - 0.01 if high_tail else 0.5 * r)
        for side in (1, -1):
            plate(m, *([(edge[0] * p + edge[1], side * p, tz + 0.1 * p)
                        for edge in (tail_lead, tail_trail)]
                       for p in (0.0, tail)),
                  0.014, tuple(spec["tail_colour"]))

    # Engines.
    kind, places = next((k, q) for pattern, k, q in ENGINES
                        if re.search(pattern, name))
    pod = tuple(spec["pod_colour"])
    size, ahead, under = spec["pods"]
    er = min(size * r, 0.05)
    for f in places:
        p = f * span
        lead, h = chord(p)[0][0], chord(p)[0][2]
        for side in (1, -1):
            if kind in ("jet", "tri"):
                nacelle(m, lead + ahead - 0.12, lead + ahead + 0.02, side * p,
                        h - under * er, er, pod)
            elif kind in ("prop", "prop3"):
                nacelle(m, lead + ahead - 0.15, lead + ahead + 0.01, side * p,
                        h - under * er, er, pod)
                propeller(m, lead + ahead + 0.02, side * p, h - under * er,
                          *spec["propeller"])
            elif kind == "slab":
                trail = chord(p)[1][0]
                m.box(trail, trail + 0.2, side * p - 0.02, side * p + 0.02,
                      h - 0.04, h, GREY)
            elif kind == "root":
                m.box(lead - 0.01, lead + 0.005, side * p - 0.016,
                      side * p + 0.016, h - 0.012, h + 0.014, DARK)
    if kind == "prop3":
        propeller(m, s1, 0.0, z - 0.2 * r, *spec["propeller"])
    if kind.startswith("rear"):
        for side in (1, -1):
            nacelle(m, s0 + 0.17 * length, s0 + 0.32 * length,
                    side * (r + 0.8 * er), z + 0.45 * r, 0.8 * er, pod)
    if kind == "tri":
        nacelle(m, s0 - 0.01, s0 + 0.13 * length, 0.0, z + r + 0.35 * (top - r),
                0.9 * er, pod)
    if kind == "rear3":
        nacelle(m, s0 + 0.08 * length, s0 + 0.24 * length, 0.0, z + 1.35 * r,
                0.75 * er, pod)
    # Lights at the tips of the wing, green to starboard.
    for side, colour in ((1, (255, 1, 127)), (-1, (1, 221, 1))):
        (s, _, h), _ = chord(span)
        m.box(s - 0.016, s, side * (span - 0.004), side * (span + 0.008),
              h - 0.006, h + 0.006, colour)
    return m
