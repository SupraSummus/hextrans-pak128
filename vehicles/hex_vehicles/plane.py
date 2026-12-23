"""The model of an aircraft from its measured spec (`measure.py`,
`measure_plane`): a round fuselage with pointed ends in the bands of its
paint, wing and tailplane as thin tapered plates, the fin, and the
engines, whose number and place no view shows clearly, from a table."""
from __future__ import annotations

import math
import re

from tools.threed.sprite_kit import Body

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
DISC = 0.065            # radius of a turning propeller
BELLY = 0.035           # height over the runway, on its wheels
GREY, DARK = (150, 152, 156), (52, 54, 58)

# Along the fuselage from the tail: (fraction of the length, radius,
# how far the axis rises), the last two in fuselage radii.
SHAPE = ((0.0, 0.12, 0.55), (0.10, 0.45, 0.38), (0.24, 0.90, 0.08),
         (0.32, 1.0, 0.0), (0.44, 1.0, 0.0), (0.88, 1.0, 0.0),
         (0.94, 0.80, -0.08), (0.98, 0.45, -0.18), (1.0, 0.12, -0.22))


def plate(m: Body, root, tip, thick, colour) -> None:
    """A wing between two chords, each a `(leading point, trailing
    point)`, as thick as `thick` at the root."""
    def ring(chord, t):
        (a, b) = chord
        return [(*p[:2], p[2] + dz) for p, dz in
                ((a, -t / 2), (b, -t / 2), (b, t / 2), (a, t / 2))]
    m.solid(ring(root, thick), ring(tip, thick / 2), colour)


def nacelle(m: Body, s0, s1, p, z, r, colour) -> None:
    rings = [(s0, p, z, 0.45 * r, 0.45 * r),
             (s0 + 0.4 * (s1 - s0), p, z, r, r),
             (s1, p, z, 0.92 * r, 0.92 * r)]
    m.tube(rings, lambda i, a: colour)
    turn = [math.radians(60 * k) for k in range(6)]
    face = [(s1, p + 0.92 * r * math.cos(a), z + 0.92 * r * math.sin(a))
            for a in turn]
    for a, b in zip(face[1:], face[2:]):
        m.face([face[0], a, b], DARK, (s0, p, z))


def propeller(m: Body, s, p, z, colour) -> None:
    """The disc a turning one is seen as; pak128 left many out."""
    if colour:
        disc = [(p + DISC * math.cos(math.tau * (k + 0.5) / 8),
                 z + DISC * math.sin(math.tau * (k + 0.5) / 8))
                for k in range(8)]
        m.solid([(s, *q) for q in disc], [(s + 0.008, *q) for q in disc],
                tuple(colour))
        m.box(s, s + 0.02, p - 0.012, p + 0.012, z - 0.012, z + 0.012, DARK)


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
    m.tube([(s0 + length * t, 0.0, z + r * rise, r * f, r * f)
            for t, f, rise in SHAPE], shade)
    # Cabin windows and the cockpit, where the round side is steepest.
    for side in (1, -1):
        n = int(length * 0.56 / 0.045) if spec["windows"] else 0
        for k in range(n):
            s = s0 + length * 0.31 + 0.045 * k
            p = side * r * 1.01
            m.face([(s, p, z + 0.08 * r), (s + 0.02, p, z + 0.08 * r),
                    (s + 0.02, p, z + 0.34 * r), (s, p, z + 0.34 * r)],
                   (70, 78, 88), (s, 0.0, z))
        a, b = s0 + 0.935 * length, s0 + 0.965 * length
        m.face([(a, side * 0.72 * r, z + 0.42 * r), (b, side * 0.5 * r, z
                + 0.30 * r), (b, side * 0.2 * r, z + 0.52 * r),
                (a, side * 0.3 * r, z + 0.80 * r)], (40, 46, 56),
               (a, 0.0, z - r))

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

    # Fin and tailplane.
    fin, root, point, lean = spec["fin"]
    fin = min(max(fin, 0.06), 0.17 * length)
    foot, top = z + 0.75 * r, z + r + fin
    tail, chord_, sweep = spec["tail"]
    tail = max(tail, 0.12)
    high_tail = re.search(T_TAIL, name)
    # How far the tailplane reaches behind the front of its root.  Nothing
    # stands behind `s0`, where the drawing ends.
    reach = max(1.2 * chord_ * length, sweep * tail + 0.6 * chord_ * length)
    heel = s0 + max(0.02 * length, lean * fin)
    if high_tail:
        heel = max(heel, s0 + reach + lean * fin - (point + 0.02) * length)
    ends = [(heel + root * length, foot), (heel, foot),
            (heel - lean * fin, top),
            (heel - lean * fin + point * length, top)]
    for p in (0.0, tail, -tail) if re.search(FINS, name) else (0.0,):
        middle = (s0 + 0.05 * length, p, foot)
        for q in (p + 0.01, p - 0.01):
            m.face([(s, q, h) for s, h in ends], fin_colour, middle)
        for (a, ha), (b, hb) in zip(ends[1:], ends[2:] + ends[:1]):
            m.face([(a, p - 0.01, ha), (a, p + 0.01, ha), (b, p + 0.01, hb),
                    (b, p - 0.01, hb)], fin_colour, middle)
    if "Concorde" not in name:
        tz = top - 0.01 if high_tail else z + 0.5 * r
        a = heel - lean * fin + (point + 0.02) * length if high_tail \
            else s0 + max(0.13 * length, reach)
        for side in (1, -1):
            plate(m, [(a, 0.0, tz), (a - 1.2 * chord_ * length, 0.0, tz)],
                  [(a - sweep * tail, side * tail, tz + 0.01),
                   (a - sweep * tail - 0.6 * chord_ * length, side * tail,
                    tz + 0.01)], 0.014, tuple(spec["tail_colour"]))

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
                nacelle(m, lead - 0.10, lead + 0.06, side * p, h, er, pod)
                propeller(m, lead + 0.07, side * p, h, spec["propeller"])
            elif kind == "slab":
                trail = chord(p)[1][0]
                m.box(trail, trail + 0.2, side * p - 0.02, side * p + 0.02,
                      h - 0.04, h, GREY)
            elif kind == "root":
                m.box(lead - 0.01, lead + 0.005, side * p - 0.016,
                      side * p + 0.016, h - 0.012, h + 0.014, DARK)
    if kind == "prop3":
        propeller(m, s1, 0.0, z - 0.2 * r, spec["propeller"])
    if kind.startswith("rear"):
        for side in (1, -1):
            nacelle(m, s0 + 0.17 * length, s0 + 0.32 * length,
                    side * (r + 0.8 * er), z + 0.45 * r, 0.8 * er, pod)
    if kind == "tri":
        nacelle(m, s0 - 0.01, s0 + 0.13 * length, 0.0, z + r + 0.35 * fin,
                0.9 * er, pod)
    if kind == "rear3":
        nacelle(m, s0 + 0.08 * length, s0 + 0.24 * length, 0.0, z + 1.35 * r,
                0.75 * er, pod)
    # Lights at the tips of the wing, green to starboard.
    for side, colour in ((1, (255, 1, 127)), (-1, (1, 221, 1))):
        (s, _, h), _ = chord(span)
        m.box(s - 0.03, s, side * span, side * (span + 0.012), h - 0.01,
              h + 0.01, colour)
    return m
