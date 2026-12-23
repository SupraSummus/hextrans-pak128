"""Bakes the people on the pavements, on foot, with a dog or in a group,
on a bicycle and on a motorcycle, in the twelve headings of the engine.
They are a dozen pixels high, so a figure is a few boxes in the colours
of its clothes.

    python3 -m base.pedestrians.hex_pedestrians.scene
"""
from __future__ import annotations

import math
from functools import partial
from pathlib import Path

from tools.threed.sprite_diff import Sprite
from tools.threed.sprite_kit import Body, bake_headings

HERE = Path(__file__).resolve().parent
DAT = HERE.parent / "Pedestrians.dat"

SKIN, STEEL, TYRE = (240, 180, 144), (150, 150, 154), (24, 24, 26)

# Hair, top, trousers or skirt, shoes; whether it is a skirt.
PEOPLE = {
    "green": ((70, 44, 30), (6, 190, 6), (8, 14, 62), (100, 6, 20), False),
    "pink": ((14, 10, 16), (232, 120, 176), (168, 144, 144), (166, 0, 124),
             True),
    "olive": ((150, 134, 122), (146, 134, 22), (62, 62, 60), (146, 54, 16),
              False),
    "summer": ((236, 220, 0), (232, 224, 180), (134, 142, 180),
               (160, 104, 98), True),
    "orange": ((82, 84, 120), (252, 124, 44), (10, 26, 82), (100, 6, 28),
               False),
    "blond": ((160, 110, 10), (222, 222, 112), (134, 144, 110), (164, 114, 0),
              True),
    "amber": ((152, 120, 110), (226, 134, 26), (66, 66, 68), (158, 56, 14),
              False),
    "cream": ((160, 116, 14), (218, 218, 180), (134, 150, 186),
              (146, 98, 92), True),
    "yellow": ((14, 10, 16), (216, 216, 0), (10, 16, 62), (100, 6, 20),
               False),
    "teal": ((14, 10, 16), (0, 140, 140), (168, 140, 142), (166, 0, 124),
             True),
    "red": ((14, 10, 16), (160, 0, 26), (168, 144, 144), (166, 0, 124), True),
}


def person(m: Body, who: str, s=0.0, p=0.0) -> None:
    hair, top, legs, shoes, skirt = PEOPLE[who]
    if skirt:
        m.box(s - 0.013, s + 0.013, p - 0.015, p + 0.015, 0.012, 0.056, legs)
        m.box(s - 0.012, s + 0.016, p - 0.013, p + 0.013, 0.0, 0.012, shoes)
    else:
        for side, step in ((-1, 0.009), (1, -0.009)):
            q = p + 0.009 * side
            m.box(s + step - 0.009, s + step + 0.009, q - 0.008, q + 0.008,
                  0.012, 0.056, legs)
            m.box(s + step - 0.009, s + step + 0.014, q - 0.008, q + 0.008,
                  0.0, 0.012, shoes)
    m.box(s - 0.012, s + 0.012, p - 0.017, p + 0.017, 0.056, 0.102, top)
    for side in (-1, 1):        # the arms, the hands bare
        q = p + 0.020 * side
        m.box(s - 0.007, s + 0.009, q - 0.005, q + 0.005, 0.070, 0.099, top)
        m.box(s - 0.004, s + 0.012, q - 0.005, q + 0.005, 0.057, 0.070, SKIN)
    head(m, s, p, 0.102, hair)


def head(m: Body, s, p, z, hair) -> None:
    m.box(s - 0.004, s + 0.013, p - 0.012, p + 0.012, z, z + 0.022, SKIN)
    m.box(s - 0.014, s - 0.004, p - 0.013, p + 0.013, z - 0.004, z + 0.022,
          hair)
    m.box(s - 0.014, s + 0.010, p - 0.013, p + 0.013, z + 0.022, z + 0.032,
          hair)


def dog(m: Body, coat, ears, s, p, z) -> None:
    m.box(s - 0.024, s + 0.024, p - 0.009, p + 0.009, z, z + 0.018, coat)
    m.box(s + 0.020, s + 0.040, p - 0.008, p + 0.008, z + 0.010, z + 0.032,
          coat, ears)
    for a in (-0.022, 0.014):
        m.box(s + a, s + a + 0.008, p - 0.009, p + 0.009, 0.0, z, ears)
    m.bar((s - 0.024, p, z + 0.014), (s - 0.036, p, z + 0.032), 0.008, ears)
    m.bar((s + 0.02, p, z + 0.02), (0.01, -0.02, 0.07), 0.006, STEEL)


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


def rider(m: Body, hair, top, legs, seat, bar, foot) -> None:
    """Someone on a saddle at `seat`, the hands on the `bar`."""
    s, z = seat
    m.bar((s, 0.0, z), (s + 0.015, 0.0, z + 0.048), 0.030, top)
    head(m, s + 0.020, 0.0, z + 0.048, hair)
    for side in (-1, 1):
        q = 0.016 * side
        m.bar((s + 0.015, q, z + 0.045), (bar[0], q, bar[1]), 0.013, top)
        knee = (s + 0.045, q, z - 0.008)
        m.bar((s, q, z), knee, 0.018, legs)
        m.bar(knee, (foot, q, 0.03), 0.015, legs)


def bicycle(top, legs) -> Body:
    m = Body()
    for s in (-0.05, 0.05):
        ring(m, s, 0.031, 0.011, 0.005, (176, 176, 176))
    frame = (112, 112, 116)
    for a, b in (((-0.05, 0.031), (-0.018, 0.07)), ((-0.018, 0.07),
                 (0.0, 0.03)), ((0.0, 0.03), (0.038, 0.072)),
                 ((-0.018, 0.068), (0.038, 0.072)), ((0.05, 0.031),
                                                     (0.036, 0.085))):
        m.bar((a[0], 0.0, a[1]), (b[0], 0.0, b[1]), 0.009, frame)
    m.bar((0.036, -0.018, 0.085), (0.036, 0.018, 0.085), 0.009, frame)
    rider(m, (166, 144, 6), top, legs, (-0.018, 0.078), (0.036, 0.09), 0.0)
    return m


def motorcycle(paint, top, legs) -> Body:
    m = Body()
    for s in (-0.075, 0.085):
        ring(m, s, 0.036, 0.020, 0.011, TYRE)
    m.box(-0.045, 0.04, -0.018, 0.018, 0.022, 0.056, STEEL)
    m.box(-0.01, 0.055, -0.018, 0.018, 0.056, 0.082, paint)
    m.box(-0.105, -0.01, -0.017, 0.017, 0.062, 0.076, TYRE)
    m.box(0.06, 0.11, -0.013, 0.013, 0.07, 0.078, paint)
    m.bar((0.085, 0.0, 0.036), (0.055, 0.0, 0.108), 0.014, STEEL)
    m.bar((0.052, -0.036, 0.108), (0.052, 0.036, 0.108), 0.009, STEEL)
    m.box(0.066, 0.074, -0.01, 0.01, 0.084, 0.10, (255, 255, 83))
    m.bar((-0.10, -0.022, 0.03), (0.0, -0.022, 0.03), 0.012, STEEL)
    rider(m, (142, 104, 8), top, legs, (-0.03, 0.08), (0.048, 0.112), 0.01)
    return m


def walk(*people, pet=None) -> Body:
    """`people` as `(who, s, p)`."""
    m = Body()
    for who, s, p in people:
        person(m, who, s, p)
    if pet:
        dog(m, *pet)
    return m


def models() -> dict[str, Body]:
    out = {f"pedestrian {i + 1}": walk((who, 0.0, 0.0)) for i, who in
           enumerate(("green", "pink", "olive", "summer", "orange", "blond",
                      "amber", "cream"))}
    out |= {
        "BICYCLE_RIDER_0": bicycle((60, 100, 240), (236, 0, 10)),
        "BICYCLE_RIDER_1": bicycle((34, 164, 98), (206, 206, 40)),
        "DOG_WALKER_0": walk(("yellow", 0.0, 0.0), pet=(
            (216, 214, 214), (20, 20, 20), 0.055, -0.026, 0.012)),
        "DOG_WALKER_1": walk(("teal", 0.0, 0.0), pet=(
            (134, 84, 22), (60, 34, 14), 0.055, -0.03, 0.022)),
        "MOTOBIKER_0": motorcycle((0, 110, 40), (140, 0, 4), (110, 10, 10)),
        "MOTOBIKER_1": motorcycle((250, 200, 10), (92, 92, 48),
                                  (82, 82, 46)),
        "MOTOBIKER_2": motorcycle((10, 10, 220), (144, 188, 48),
                                  (116, 128, 104)),
        "GROUP_0": walk(("green", 0.0, 0.021), ("red", 0.0, -0.021)),
        "GROUP_1": walk(("pink", 0.015, 0.034), ("summer", -0.015, 0.0),
                        ("orange", 0.015, -0.034)),
        "GROUP_2": walk(("olive", 0.09, 0.0), ("olive", -0.09, 0.0)),
    }
    # Two workmen with a beam on their shoulders.
    out["GROUP_2"].bar((-0.15, 0.021, 0.107), (0.15, 0.021, 0.107), 0.012,
                       (6, 74, 80))
    return out


def originals() -> list[Sprite]:
    return [Sprite("people", "base/pedestrians", 128, name, "image[%s]",
                   partial(models().get, name)) for name in models()]


if __name__ == "__main__":
    bake_headings(DAT, {name: {"image": m} for name, m in models().items()})
