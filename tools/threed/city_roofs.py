"""Pitched roofs of the measured city buildings (`city.py`).

A roof is its profile, from the eaves of one side to the ridge, carried
along the ridge.  Straight up it is a gable, bent a mansard, an arc a
vault.  At an end that is hipped the same profile turns the corner, at the
others a wall closes it.
"""
from __future__ import annotations

import math

import numpy as np

from .shaders import plaster
from .solids import Frame, add_face
from .textures import roofing

OVER = 0.02         # how far the eaves of a gabled roof stand out
ARC = 7             # pieces of half a vault
GLASS = (66, 76, 92)


def pitched(model, fr: Frame, b: dict, plan, z: float, top: float, wall,
            colour, tile: float) -> None:
    """The roof of the block `b` on walls up to `z`, its ridge at `top`.

    `bend`, `(in, up)`, is where a mansard breaks, in shares of half the
    span and of the rise; `vault` makes it an arc; `hipped` names the ends,
    of `SNEW`, where a gable is hipped, a `hip` being so at both, and
    `clip` from what share of the rise up, with a gable wall below.
    `dormers` stand on a `side`, `at` places along the ridge, in the
    measures of the spec, `tile` of the model each."""
    s0, s1, p0, p1 = plan
    hip = b["roof"] == "hip"
    along_s = b["roof"] == "gable_s" or hip and s1 - s0 > p1 - p0
    # The ridge runs along `a` of the frame that has it for its axis.
    if along_s:
        rf, a0, a1, w = Frame(fr.u, fr.world(0, (p0 + p1) / 2, 0)[:2]), \
            s0, s1, (p1 - p0) / 2
        ends, sides = "NS", {"E": 1, "W": -1}
    else:
        rf, a0, a1, w = Frame(fr.v, fr.world((s0 + s1) / 2, 0, 0)[:2]), \
            p0, p1, (s1 - s0) / 2
        ends, sides = "WE", {"S": -1, "N": 1}
    hipped = [hip or e in b.get("hipped", "") for e in ends]
    line = profile(b, w, top - z)
    # The hips begin where the slope is `turn` from the middle.
    clip = b.get("clip", 0.0) * (top - z)
    qs, hs = zip(*line)
    turn = float(np.interp(clip, hs, qs))
    if clip not in hs:
        line = sorted([*line, (turn, clip)], key=lambda c: c[1])
    middle = rf.world((a0 + a1) / 2, 0, z)
    out = 0.0 if hip or "bend" in b or "hipped" in b else OVER
    if not b.get("vault"):
        (q0, h0), (q1, h1) = line[:2]
        line[0] = q0 + out, h0 - out * (h1 - h0) / (q0 - q1)
    paint = roofing(rf, colour)
    across = roofing(Frame(rf.v, rf.world(a0, 0, 0)[:2]), colour)

    def corners(q, h):
        """The two ends of the line round the roof `h` up, `q` out."""
        i = turn - min(q, turn)
        return a0 + i * hipped[0], a1 - i * hipped[1], z + h
    for (q0, h0), (q1, h1) in zip(line, line[1:]):
        (a, d, low), (e, f, high) = corners(q0, h0), corners(q1, h1)
        for k in (-1, 1):
            add_face(model, [rf.world(a, k * q0, low),
                             rf.world(d, k * q0, low),
                             rf.world(f, k * q1, high),
                             rf.world(e, k * q1, high)],
                     colour, outward=middle, shader=paint)
        for on, u, v in ((hipped[0], a, e), (hipped[1], d, f)):
            if on and h0 >= clip:
                add_face(model, [rf.world(u, -q0, low), rf.world(u, q0, low),
                                 rf.world(v, q1, high),
                                 rf.world(v, -q1, high)], colour,
                         outward=middle, shader=across)
    for on, a in zip(hipped, (a0, a1)):
        for (q0, h0), (q1, h1) in zip([(w, 0.0), *line[1:]], line[1:]):
            if not on or h0 < clip:
                add_face(model, [rf.world(a, -q0, z + h0),
                                 rf.world(a, q0, z + h0),
                                 rf.world(a, q1, z + h1),
                                 rf.world(a, -q1, z + h1)], wall,
                         outward=middle, shader=plaster(wall))
    for d in b.get("dormers", ()):
        if d["side"] in sides:
            for at in d["at"]:
                dormer(model, rf, d, sides[d["side"]], tile * at, tile, line,
                       z, wall, colour)


def profile(b: dict, w: float, rise: float) -> list[tuple[float, float]]:
    """`(out, up)` from the eaves to the ridge of a roof `2w` wide."""
    if b.get("vault"):
        turn = [math.pi / 2 * k / ARC for k in range(ARC + 1)]
        return [(w * math.cos(t) if k < ARC else 0.0, rise * math.sin(t))
                for k, t in enumerate(turn)]
    if "bend" in b:
        inn, up = b["bend"]
        return [(w, 0.0), (w * (1 - inn), rise * up), (0.0, rise)]
    return [(w, 0.0), (0.0, rise)]


def dormer(model, rf: Frame, d: dict, side: int, at, tile, line, z, wall,
           colour) -> None:
    """A window in the roof: a wall `w` wide and `h` high, `in` from the
    eaves, under a gable of its own, `pitch` steep, that runs back into the
    slope; or a row of `panes` windows under a flatter slope."""
    half, up = tile * d["w"] / 2, tile * d["h"]
    front = line[0][0] - tile * d.get("in", 0.03)
    qs, hs = zip(*line[::-1])
    foot = z + float(np.interp(front, qs, hs))
    n = d.get("panes", 0)
    ridge = min(foot + up + (0.08 * tile if n else d.get("pitch", 0.8) * half),
                z + line[-1][1])
    eave = min(foot + up, ridge - 0.01)
    # Where the slope is as high as the ridge.
    back = float(np.interp(ridge - z, hs[::-1], qs[::-1]))

    def pt(a, q, h):
        return rf.world(at + a, side * q, h)
    inside = pt(0, (front + back) / 2, foot)
    ring = [(-half, foot - 0.01), (half, foot - 0.01), (half, eave),
            (0, eave if n else ridge), (-half, eave)]
    add_face(model, [pt(a, front, h) for a, h in ring], wall, outward=inside)
    for k in (-1, 1):
        add_face(model, [pt(k * half, front, foot - 0.01),
                         pt(k * half, back, foot - 0.01),
                         pt(k * half, back, ridge if n else eave), pt(k * half, front, eave)],
                 wall, outward=inside)
        if n:
            continue
        add_face(model, [pt(k * (half + 0.012), front + 0.015, eave - 0.01),
                         pt(k * (half + 0.012), back, eave - 0.01),
                         pt(0, back, ridge), pt(0, front + 0.015, ridge)],
                 colour, outward=inside,
                 shader=roofing(Frame(rf.v, rf.world(at, 0, 0)[:2]), colour))
    if n:
        wide = half + 0.012
        add_face(model, [pt(-wide, front + 0.015, eave),
                         pt(wide, front + 0.015, eave),
                         pt(wide, back, ridge), pt(-wide, back, ridge)],
                 colour, outward=inside, shader=roofing(rf, colour))
    part = half / max(n, 1)
    pane = (0.3 if n else d.get("pane", 0.55)) * part
    for k in range(max(n, 1)):
        a = (2 * k + 1) * part - half
        add_face(model, [pt(a + u, front + 0.004, h) for u, h in (
            (-pane, foot + 0.2 * up), (pane, foot + 0.2 * up),
            (pane, eave - 0.05 * up), (-pane, eave - 0.05 * up))],
            d.get("glass", GLASS), outward=inside)
