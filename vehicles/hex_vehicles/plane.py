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
T_TAIL = "727|BAC_1-11|DC-9|MD-80|MD-90|CRJ|IL-76"
SQUARE_ELEV = math.radians(29.5)
BELLY = 0.035           # height over the runway, on its wheels
GREY, DARK = (150, 152, 156), (52, 54, 58)

# Along the fuselage from the tail: (fraction of the length, radius,
# how far the axis rises), the last two in fuselage radii.
SHAPE = ((0.0, 0.12, 0.55), (0.10, 0.45, 0.38), (0.24, 0.90, 0.08),
         (0.32, 1.0, 0.0), (0.88, 1.0, 0.0), (0.94, 0.80, -0.08),
         (0.98, 0.45, -0.18), (1.0, 0.12, -0.22))


def plate(m: Body, root, tip, thick, colour) -> None:
    """A wing between two chords, each a `(leading point, trailing
    point)`, as thick as `thick` at the root."""
    def ring(chord, t):
        (a, b) = chord
        return [(*p[:2], p[2] + dz) for p, dz in
                ((a, -t / 2), (b, -t / 2), (b, t / 2), (a, t / 2))]
    m.solid(ring(root, thick), ring(tip, thick / 2), colour)


def nacelle(m: Body, s0, s1, p, z, r, colour) -> None:
    rings = [(s0, p, z, 0.45 * r, 0.45 * r), (s0 + 0.4 * (s1 - s0), p, z, r, r),
             (s1, p, z, 0.92 * r, 0.92 * r)]
    m.tube(rings, lambda i, a: colour)
    turn = [math.radians(60 * k) for k in range(6)]
    face = [(s1, p + 0.92 * r * math.cos(a), z + 0.92 * r * math.sin(a))
            for a in turn]
    for a, b in zip(face[1:], face[2:]):
        m.face([face[0], a, b], DARK, (s0, p, z))


def propeller(m: Body, s, p, z, r) -> None:
    for k in range(3):
        a = math.radians(90 + 120 * k)
        m.bar((s, p, z), (s, p + r * math.cos(a), z + r * math.sin(a)),
              0.012, DARK)


def build(name: str, spec) -> Body:
    m = Body()
    s0, s1 = spec["s"]
    length, r = s1 - s0, min(spec["r"], 0.085)
    z = BELLY + r
    paint = spec["paint"]
    wing, fin_colour = tuple(spec["wing_colour"]), tuple(spec["fin_colour"])

    def shade(i, angle):
        """The band a face of the fuselage is in: the camera of the
        measured view looks down on the side it sees."""
        up = 0.5 + 0.5 * math.sin(
            math.atan2(math.sin(angle), abs(math.cos(angle))) - SQUARE_ELEV)
        for q0, q1, colour, other, runs in paint:
            if up <= q1 + 1e-9:
                break
        return colour or wing
    biplane = "W8B" in name
    m.tube([(s0 + length * t, 0.0, z + r * rise, r * f, r * f)
            for t, f, rise in SHAPE], shade)
    # Cabin windows and the cockpit, where the round side is steepest.
    for side in (1, -1):
        n = int(length * 0.56 / 0.045)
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
    if "W8B" in name:       # its struts hide the edges
        la, lb, ta, tb = 0.0, 0.17, 0.0, -0.05
    back = max(lb - (s1 - 0.2 * length), 0.0)
    lb, tb = lb - back, tb - back
    high = re.search(HIGH_WING, name)
    wz = z + 0.85 * r if high else z - 0.45 * r
    rise = 0.0 if high else 0.07 * span

    def chord(p, lift=0.0):
        lead, trail = lb + la * p, tb + ta * p
        if trail > lead - 0.035:
            trail = lead - 0.035
        h = wz + rise * p / span + lift
        return (lead, p, h), (trail, p, h)
    for side in (1, -1):
        def on(c):
            return [(s, side * p, h) for s, p, h in c]
        for lift in (0.0, 0.17) if biplane else (0.0,):
            plate(m, on(chord(0.0, lift)), on(chord(span, lift)), 0.022, wing)
        if biplane:
            for f in (0.45, 0.85):
                (a, p, h), (b, _, _) = on(chord(f * span))
                for s in (a - 0.02, b + 0.02):
                    m.bar((s, p, h), (s, p, h + 0.17), 0.01, DARK)

    # Fin and tailplane.
    fin = min(max(spec["fin"], 0.10), 0.17 * length)
    foot, top = z + 0.75 * r, z + r + fin
    lean = 0.35 * fin
    plate(m, [(s0 + 0.19 * length, 0.0, foot), (s0 + 0.015 * length, 0.0,
              foot)], [(s0 + 0.075 * length, 0.0, top), (s0 - 0.25 * lean, 0.0,
                                                        top)], 0.0, fin_colour)
    for side in (1, -1):
        p = side * 0.010
        m.face([(s0 + 0.19 * length, p, foot), (s0 + 0.015 * length, p, foot),
                (s0 - 0.25 * lean, p, top), (s0 + 0.075 * length, p, top)],
               fin_colour, (s0 + 0.05 * length, 0.0, foot))
    m.face([(s0 + 0.19 * length, -0.01, foot), (s0 + 0.19 * length, 0.01,
            foot), (s0 + 0.075 * length, 0.01, top),
            (s0 + 0.075 * length, -0.01, top)], fin_colour, (s0, 0.0, foot))
    m.face([(s0 - 0.25 * lean, -0.01, top), (s0 - 0.25 * lean, 0.01, top),
            (s0 + 0.075 * length, 0.01, top),
            (s0 + 0.075 * length, -0.01, top)], fin_colour, (s0, 0.0, foot))
    if "Concorde" not in name:
        tail = max(spec["tail"], 0.12)
        tz = top - 0.01 if re.search(T_TAIL, name) else z + 0.5 * r
        a = s0 + (0.08 if tz > foot else 0.13) * length
        sweep = 0.55 * tail if la < -0.4 else 0.1 * tail
        for side in (1, -1):
            plate(m, [(a, 0.0, tz), (a - 0.11 * length, 0.0, tz)],
                  [(a - sweep, side * tail, tz + 0.01),
                   (a - sweep - 0.05 * length, side * tail, tz + 0.01)],
                  0.014, wing)

    # Engines.
    kind, places = next((k, q) for pattern, k, q in ENGINES
                        if re.search(pattern, name))
    pod = fin_colour if sum(map(abs, (fin_colour[0] - fin_colour[2],
                                      fin_colour[0] - fin_colour[1]))) > 30 \
        else GREY
    er = min(0.55 * r, 0.042)
    for f in places:
        p = f * span
        lead, h = chord(p)[0][0], chord(p)[0][2]
        for side in (1, -1):
            if kind in ("jet", "tri"):
                nacelle(m, lead - 0.07, lead + 0.07, side * p, h - 1.1 * er,
                        er, pod)
            elif kind in ("prop", "prop3"):
                nacelle(m, lead - 0.10, lead + 0.06, side * p, h, 0.03, GREY)
                propeller(m, lead + 0.07, side * p, h, 0.075)
            elif kind == "slab":
                trail = chord(p)[1][0]
                m.box(trail, trail + 0.2, side * p - 0.02, side * p + 0.02,
                      h - 0.04, h, GREY)
            elif kind == "root":
                m.box(lead - 0.01, lead + 0.005, side * p - 0.016,
                      side * p + 0.016, h - 0.012, h + 0.014, DARK)
    if kind == "prop3":
        propeller(m, s1 + 0.01, 0.0, z - 0.2 * r, 0.075)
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
        a, b = chord(span)
        m.bar((b[0], side * span, b[2]), (a[0], side * (span + 0.012), a[2]),
              0.014, colour)
    return m
