"""People on two wheels: a wheel, a head, a rider and a motorcycle, for the
pedestrians and the private cars alike."""
from __future__ import annotations

import math

from .sprite_kit import Body
from .special_colours import LAMP_YELLOW

SKIN, STEEL, TYRE = (240, 180, 144), (150, 150, 154), (24, 24, 26)


def head(m: Body, s, p, z, hair) -> None:
    m.box(s - 0.004, s + 0.013, p - 0.012, p + 0.012, z, z + 0.022, SKIN)
    m.box(s - 0.014, s - 0.004, p - 0.013, p + 0.013, z - 0.004, z + 0.022,
          hair)
    m.box(s - 0.014, s + 0.010, p - 0.013, p + 0.013, z + 0.022, z + 0.032,
          hair)


def ring(m: Body, s, r, thick, w, colour) -> None:
    """A wheel standing along the heading."""
    n = 12
    at = [(math.cos(math.tau * k / n), math.sin(math.tau * k / n))
          for k in range(n)]
    for (a, b), (c, d) in zip(at, at[1:] + at[:1]):
        for side in (-w, w):
            m.face([(s + r * a, side, r + r * b), (s + r * c, side, r + r * d),
                    (s + (r - thick) * c, side, r + (r - thick) * d),
                    (s + (r - thick) * a, side, r + (r - thick) * b)],
                   colour, (s, 0.0, r))
        m.face([(s + r * a, -w, r + r * b), (s + r * c, -w, r + r * d),
                (s + r * c, w, r + r * d), (s + r * a, w, r + r * b)],
               colour, (s, 0.0, r))


def rider(m: Body, hair, top, legs, seat, bar, foot, back=0.048,
          arm=0.013) -> None:
    """Someone on a saddle at `seat`, the hands on the `bar`, the `back`
    as long as that."""
    s, z = seat
    m.bar((s, 0.0, z), (s + 0.015, 0.0, z + back), 0.030, top)
    head(m, s + 0.020, 0.0, z + back, hair)
    for side in (-1, 1):
        q = 0.016 * side
        m.bar((s + 0.015, q, z + back - 0.003), (bar[0], q, bar[1]), arm,
              top)
        knee = (s + 0.045, q, z - 0.008)
        m.bar((s, q, z), knee, 0.018, legs)
        m.bar(knee, (foot, q, 0.03), 0.015, legs)


def motorcycle(paint, top, legs, hair=(142, 104, 8), **build) -> Body:
    """`build` is how the `rider` is built."""
    m = Body()
    for s in (-0.075, 0.085):
        ring(m, s, 0.036, 0.020, 0.011, TYRE)
    m.box(-0.045, 0.04, -0.018, 0.018, 0.022, 0.056, STEEL)
    m.box(-0.01, 0.055, -0.018, 0.018, 0.056, 0.082, paint)
    m.box(-0.105, -0.01, -0.017, 0.017, 0.062, 0.076, TYRE)
    m.box(0.06, 0.11, -0.013, 0.013, 0.07, 0.078, paint)
    m.bar((0.085, 0.0, 0.036), (0.055, 0.0, 0.108), 0.014, STEEL)
    m.bar((0.052, -0.044, 0.108), (0.052, 0.044, 0.108), 0.011, STEEL)
    for p in (-0.04, 0.04):         # the mirrors
        m.box(0.046, 0.058, p - 0.007, p + 0.007, 0.113, 0.127, STEEL)
    m.box(0.066, 0.074, -0.01, 0.01, 0.084, 0.10, LAMP_YELLOW)
    m.bar((-0.10, -0.022, 0.03), (0.0, -0.022, 0.03), 0.012, STEEL)
    rider(m, hair, top, legs, (-0.03, 0.08), (0.048, 0.112), 0.01,
          **build)
    return m
