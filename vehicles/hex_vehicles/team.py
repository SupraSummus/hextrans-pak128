"""Draught animals, two abreast with the pole between them, and the open
and the closed carriage on spoked wheels.  Their parts are too thin to
be measured, so they are modelled by hand; only where they stand comes
from the measurements."""
from __future__ import annotations

import math

from tools.threed.riders import head
from tools.threed.special_colours import lit
from tools.threed.sprite_kit import Body, Shades

HARNESS, POLE = (46, 40, 36), (84, 74, 66)

# Name -> coat, mane and tail, legs below, horns, how high the head is.
TEAMS = {
    "Pure-bred_Horses": ((184, 182, 176), (222, 222, 216), (150, 148, 142),
                         False, 0.055),
    "Horse_team": ((116, 70, 40), (190, 184, 172), (206, 200, 190), False,
                   0.045),
    "Mule_team": ((128, 86, 58), (50, 40, 34), (150, 118, 90), False, 0.035),
    "Ox_team": ((134, 96, 68), (110, 76, 52), (110, 78, 56), True, 0.01),
}


def hide(colour) -> Shades:
    """A coat, dark along the belly and glossy on the back."""
    return Shades(lit(colour, f) for f in (0.45, 0.62, 0.80, 1.0, 1.12))


def animal(m: Body, s, p, coat, mane, legs, horns, head) -> None:
    """One of them, its middle at `(s, p)`: a round croup and chest, the
    belly drawn in between them."""
    coat, dark = hide(coat), lit(coat, 0.62)
    b, low, top = 0.032, 0.080, 0.145
    m.tube([(s - 0.115, p, 0.120, 0.014, 0.016),
            (s - 0.100, p, 0.116, 0.028, 0.028),
            (s - 0.065, p, 0.114, b, 0.032),
            (s - 0.010, p, 0.114, 0.029, 0.026),
            (s + 0.050, p, 0.113, b, 0.031),
            (s + 0.085, p, 0.116, 0.027, 0.028),
            (s + 0.100, p, 0.120, 0.014, 0.016)],
           lambda i, a: coat)
    for at in (-0.045, 0.04):       # straps
        m.box(s + at, s + at + 0.012, p - b - 0.002, p + b + 0.002, 0.10,
              top + 0.003, HARNESS)
    for k, (ds, dp) in enumerate(((-0.09, -1), (-0.09, 1), (0.07, -1),
                                  (0.07, 1))):
        step = 0.026 if k in (0, 3) else -0.016
        hip = (s + ds, p + 0.018 * dp, low + 0.015)
        knee = (s + ds + step, p + 0.018 * dp, 0.04)
        m.bar(hip, knee, 0.020, dark)
        m.bar(knee, (s + ds + 0.4 * step, p + 0.018 * dp, 0.0), 0.015, legs)
    neck = (s + 0.085, p, 0.125)
    poll = (s + 0.13, p, top + head + 0.02)
    m.bar(neck, poll, 0.040, coat)
    m.bar((neck[0] - 0.014, p, neck[2] + 0.018),
          (poll[0] - 0.014, p, poll[2] + 0.012), 0.014, mane)
    m.bar((poll[0] - 0.012, p, poll[2] + 0.004),
          (poll[0] + 0.05, p, poll[2] - 0.028), 0.030, coat)
    m.bar((s - 0.115, p, 0.125), (s - 0.135, p, 0.06), 0.014, mane)
    if horns:
        for d in (-1, 1):
            m.bar((poll[0], p + 0.008 * d, poll[2] + 0.012),
                  (poll[0] + 0.025, p + 0.032 * d, poll[2] + 0.03), 0.009,
                  (226, 218, 200))


def team(name: str, spec) -> Body:
    m = Body()
    s0 = spec["sections"][0]["s"][0]
    s1 = spec["sections"][-1]["s"][1]
    m.bar((s0, 0.0, 0.085), (s1 - 0.02, 0.0, 0.085), 0.012, POLE)
    for p in (-0.055, 0.055):
        animal(m, s1 - 0.27, p, *TEAMS[name])
    m.bar((s1 - 0.42, -0.08, 0.085), (s1 - 0.42, 0.08, 0.085), 0.012, POLE)
    return m


def wheel(m: Body, s, p, r, colour) -> None:
    """A spoked wheel, a tyre round a disc one takes for spokes."""
    n = 10
    ring = [(math.cos(math.tau * k / n), math.sin(math.tau * k / n))
            for k in range(n)]
    for way in (1, -1):
        q = p + way * 0.007
        for k in range(n):
            (a, b), (c, d) = ring[k], ring[(k + 1) % n]
            for f, g, paint in ((1.0, 0.78, (178, 172, 164)),
                                (0.78, 0.2, colour if k % 2 else
                                 tuple(v * 2 // 3 for v in colour)),
                                (0.2, 0.0, HARNESS)):
                m.face([(s + r * f * a, q, r + r * f * b),
                        (s + r * f * c, q, r + r * f * d),
                        (s + r * g * c, q, r + r * g * d),
                        (s + r * g * a, q, r + r * g * b)][:4 if g else 3],
                       paint, (s, p - way, r))
    for k in range(n):
        (a, b), (c, d) = ring[k], ring[(k + 1) % n]
        m.face([(s + r * a, p - 0.007, r + r * b), (s + r * c, p - 0.007,
                                                    r + r * d),
                (s + r * c, p + 0.007, r + r * d), (s + r * a, p + 0.007,
                                                    r + r * b)],
               (120, 116, 110), (s, p, r))


def carriage(spec, closed: bool, wheels) -> Body:
    m = Body()
    s1 = spec["sections"][-1]["s"][1]
    # The wheels were too thin to be measured: room for both pairs.
    s0 = min(spec["sections"][0]["s"][0], s1 - 0.34)
    body, seat = (62, 60, 62), (112, 76, 50)
    back, front = s0 + 0.08, s1 - 0.08
    for s, r in ((back, 0.075), (front, 0.055)):
        for p in (-0.095, 0.095):
            wheel(m, s, p, r, wheels)
        m.bar((s, -0.09, r), (s, 0.09, r), 0.014, HARNESS)
    m.bar((back, 0.0, 0.07), (front, 0.0, 0.07), 0.02, HARNESS)
    if closed:
        a, b = back - 0.03, back + 0.14
        m.box(a, b, -0.075, 0.075, 0.075, 0.23, body, (78, 76, 78))
        for side in (1, -1):
            q = side * 0.0765
            m.face([(a + 0.035, q, 0.15), (b - 0.035, q, 0.15),
                    (b - 0.035, q, 0.205), (a + 0.035, q, 0.205)], (24, 26, 30),
                   (a, 0.0, 0.15))
        m.face([(b + 0.001, -0.05, 0.15), (b + 0.001, 0.05, 0.15),
                (b + 0.001, 0.05, 0.205), (b + 0.001, -0.05, 0.205)],
               (24, 26, 30), (a, 0.0, 0.15))
    else:
        a, b = back - 0.04, front - 0.04
        m.box(a, b, -0.075, 0.075, 0.075, 0.11, body, (40, 38, 38))
        for s, h in ((a, 0.17), (a + 0.09, 0.145)):
            m.box(s, s + 0.02, -0.075, 0.075, 0.11, h, body)
            m.box(s + 0.02, s + 0.055, -0.065, 0.065, 0.11, 0.128, seat)
    m.box(front - 0.03, front + 0.03, -0.06, 0.06, 0.09, 0.13, body)
    m.bar((front + 0.03, 0.0, 0.09), (s1, 0.0, 0.085), 0.02, body)
    # as low and narrow as pak128 drew them
    m.faces = [(pts * (1.0, 0.8, 0.9), n, c) for pts, n, c in m.faces]
    return m


def fiacre(spec) -> Body:
    """The small carriage among the private cars: a pair of horses, a
    driver and a passenger with a white hat in the deep seat behind."""
    m, pair = Body(), Body()
    s0, s1 = spec["sections"][0]["s"][0], spec["sections"][-1]["s"][1]
    for p in (-0.04, 0.04):
        animal(pair, 0.0, p, (156, 112, 94), (96, 66, 54), (128, 98, 86),
               False, 0.0)
    m.faces = [(0.72 * pts + (s1 - 0.13, 0.0, 0.0), n, c)
               for pts, n, c in pair.faces]
    body, rim, spokes = (62, 62, 56), (116, 118, 100), (92, 92, 92)
    for s, r in ((s0 + 0.045, 0.038), (s0 + 0.135, 0.027)):
        for p in (-0.045, 0.045):
            wheel(m, s, p, r, spokes)
    m.box(s0, s0 + 0.16, -0.036, 0.036, 0.040, 0.062, body, (40, 40, 40))
    m.box(s0, s0 + 0.012, -0.036, 0.036, 0.062, 0.104, body, rim)
    for p in (-0.036, 0.030):
        m.box(s0, s0 + 0.05, p, p + 0.006, 0.062, 0.088, body, rim)
    m.box(s0 + 0.02, s0 + 0.05, -0.02, 0.02, 0.062, 0.104, (226, 226, 150))
    head(m, s0 + 0.03, 0.0, 0.104, (240, 240, 240))
    m.box(s0 + 0.115, s0 + 0.14, -0.018, 0.018, 0.062, 0.098, (48, 74, 104))
    head(m, s0 + 0.125, 0.0, 0.098, (150, 150, 150))
    for p in (-0.012, 0.012):
        m.bar((s0 + 0.16, p, 0.05), (s1 - 0.12, p, 0.066), 0.007, HARNESS)
    return m


def model(name: str, spec) -> Body | None:
    if name == "Horse_Carriage_For_2_public":
        return fiacre(spec)
    if name in TEAMS:
        return team(name, spec)
    if name in ("Horse_Carriage_1", "Horse_Carriage_2"):
        closed = name.endswith("1")
        return carriage(spec, closed, (150, 62, 40) if closed
                        else (196, 138, 34))
    return None
