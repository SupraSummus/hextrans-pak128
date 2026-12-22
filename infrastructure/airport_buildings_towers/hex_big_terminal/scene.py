"""3D model of pak128's Very_Big_Terminal for the hex grid: an arena of
a terminal, stone piers round eight glazed sides under a blue rim, and a
ribbed blue roof swept up to two long lanterns.

It stands on its paved plot (`props.PLOTS`), `s` towards the entrance.

    python3 -m infrastructure.airport_buildings_towers.hex_big_terminal.scene \
        [NAME...] [--preview out.png]
"""
from __future__ import annotations

import math
from pathlib import Path

from tools.threed.building_kit import (
    add_beam, ground, plot_corners, wall_quad)
from tools.threed.factory_kit import fence
from tools.threed.props import (
    along, bench, flag, lantern, motorcar, person, plot_of, rect, ring_solid,
    shade, shrub, street_lamp, wall_sign)
from tools.threed.render import METAL, Model
from tools.threed.sites import Site, main
from tools.threed.solids import add_block, add_face, add_solid
from tools.threed.textures import curtain, masonry, seams, yard

AIRPORT_DIR = Path(__file__).resolve().parent.parent

STONE = (178, 166, 138)
RIM = (24, 66, 140)
ROOF = (74, 112, 156)
WHITE = (236, 236, 232)
D33 = (3, 3)
P33 = plot_of(D33)


def octagon(hs, hp, cut):
    return [(hs, -hp + cut), (hs, hp - cut), (hs - cut, hp), (-hs + cut, hp),
            (-hs, hp - cut), (-hs, -hp + cut), (-hs + cut, -hp), (hs - cut, -hp)]


def ring(model, fr, a, b, z0, z1, colour, **kw):
    """The wall between two octagons `(hs, hp, cut)`, open above."""
    lo, hi = octagon(*a), octagon(*b)
    n = len(lo)
    for i in range(n):
        j = (i + 1) % n
        add_face(model, [fr.world(*lo[i], z0), fr.world(*lo[j], z0),
                         fr.world(*hi[j], z1), fr.world(*hi[i], z1)], colour,
                 outward=fr.world(0, 0, z0 - 2.0 if a != b else (z0 + z1) / 2),
                 **kw)


def terminal():
    model = Model()
    fr, hs, hp = P33
    ground(model, yard(fr, (190, 186, 174), setts=0.12, lines=(
        (1.86, -1.7, 1.86, 1.7, 0.03, (150, 146, 136)),)), D33,
        plot_corners(fr, hs, hp))
    body = (1.4, 1.38, 0.42)
    glass = curtain(fr, (112, 118, 172), (206, 204, 214), t=0.085, z=0.13,
                    bar=0.16, lit=0.25)
    ring(model, fr, body, body, 0.0, 0.86, (112, 118, 172), shader=glass)
    stone = masonry(fr, STONE, h=0.05, w=0.1)
    grown = (1.46, 1.44, 0.44)
    for z in (0.0, 0.3, 0.58):
        ring(model, fr, grown, grown, z, z + 0.055, STONE, shader=stone)
        ring(model, fr, grown, body, z + 0.055, z + 0.056, shade(STONE, 1.1))
    # Leaning piers, a doubled one at each corner.
    pts = octagon(*body)
    for i in range(8):
        a, b = pts[i], pts[(i + 1) % 8]
        length = math.dist(a, b)
        deg = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        f = along(fr, *a, deg - 90)
        n = max(2, round(length / 0.25))
        for k in range(n + 1):
            q = length * k / n
            w = 0.05 if k in (0, n) else 0.028
            d = 0.17 if k in (0, n) else 0.12
            if i == 0 and abs(q - length / 2) < 0.4:
                continue
            add_solid(model, [f.world(s, p, 0) for s, p in
                              rect(-0.02, d, q - w, q + w)],
                      [f.world(s, p, 0.86) for s, p in
                       rect(-0.02, d * 0.5, q - w * 0.8, q + w * 0.8)], STONE,
                      side_shader=stone)
    # The rim: white line, blue band, white line.
    rim = (1.56, 1.54, 0.47)
    ring(model, fr, body, rim, 0.86, 0.9, shade(STONE, 0.8))
    for z0, z1, c in ((0.9, 0.93, WHITE), (0.93, 1.06, RIM), (1.06, 1.08, WHITE),
                      (1.08, 1.16, RIM)):
        ring(model, fr, rim, rim, z0, z1, c, material=METAL)
    inner = (1.48, 1.46, 0.45)
    ring(model, fr, rim, inner, 1.16, 1.161, shade(RIM, 1.2))
    # The roof sweeps up concave from the rim to the lantern base.
    prof = ((1.48, 1.46, 0.45, 1.13), (1.22, 1.24, 0.34, 1.21),
            (0.98, 1.1, 0.2, 1.31), (0.8, 1.02, 0.06, 1.43))
    for (a, b, c, z0), (d, e, g, z1) in zip(prof, prof[1:]):
        ring(model, fr, (a, b, c), (d, e, g), z0, z1, ROOF,
             shader=seams(fr, ROOF))
    top = [fr.world(s, p, 1.43) for s, p in rect(-0.8, 0.8, -1.02, 1.02)]
    add_face(model, top, ROOF, outward=fr.world(0, 0, 0), shader=seams(fr, ROOF))
    # Ribs running down the sweep.
    rows = [octagon(*q[:3]) for q in prof]
    for i in range(8):
        m = 4 if i % 2 == 0 else 1
        for k in range(m + 1):
            t = k / m
            line = [fr.world(r[i][0] + (r[(i + 1) % 8][0] - r[i][0]) * t,
                             r[i][1] + (r[(i + 1) % 8][1] - r[i][1]) * t,
                             z + 0.012)
                    for r, z in zip(rows, (q[3] for q in prof))]
            for a, b in zip(line, line[1:]):
                add_beam(model, a, b, 0.024, (52, 86, 130), material=METAL)
    # Two long lanterns, louvred, each under humped shells.
    for c in (-0.4, 0.4):
        add_block(model, fr, c - 0.27, c + 0.27, -0.96, 0.96, 1.43, 1.55,
                  (206, 212, 220), side_shader=curtain(
                      fr, (60, 74, 100), (216, 222, 230), t=0.05, z=0.12,
                      z0=1.43, bar=0.3))
        n = 4
        for k in range(n):
            p0, p1 = -1.0 + 2.0 * k / n, -1.0 + 2.0 * (k + 1) / n
            m = 8
            arc = [(c + 0.31 * math.cos(math.pi * j / m),
                    1.55 + 0.17 * math.sin(math.pi * j / m)) for j in range(m + 1)]
            for (s0, z0), (s1, z1) in zip(arc, arc[1:]):
                add_face(model, [fr.world(s0, p0, z0), fr.world(s0, p1, z0),
                                 fr.world(s1, p1, z1), fr.world(s1, p0, z1)],
                         ROOF, outward=fr.world(c, (p0 + p1) / 2, 1.4),
                         shader=seams(fr, ROOF, across=True))
            for (s0, z0), (s1, z1) in zip(arc, arc[1:]):
                add_beam(model, fr.world(s0, p1, z0 + 0.012),
                         fr.world(s1, p1, z1 + 0.012), 0.03, (52, 86, 130))
        for p, inside in ((-1.0, 0.0), (1.0, 0.0)):
            for (s0, z0), (s1, z1) in zip(arc, arc[1:]):
                add_face(model, [fr.world(s0, p, 1.55), fr.world(s0, p, z0),
                                 fr.world(s1, p, z1), fr.world(s1, p, 1.55)],
                         (120, 150, 186), outward=fr.world(c, inside, 1.6))
    add_block(model, fr, -0.09, 0.09, -1.0, 1.0, 1.43, 1.47, (52, 86, 130))
    # The entrance: a glass prow under a blue canopy.
    for z0, z1, colour, kw in (
            (0.0, 0.4, (150, 176, 206), dict(
                side_shader=curtain(fr, (150, 176, 206), WHITE, t=0.08, z=0.13,
                                    bar=0.18, lit=0.4))),
            (0.4, 0.46, RIM, {}), (0.46, 0.475, WHITE, {})):
        grow = 0.05 if z0 >= 0.4 else 0.0
        poly = [(1.3, -0.42 - grow), (1.62 + grow, -0.34 - grow),
                (1.76 + grow, 0.0), (1.62 + grow, 0.34 + grow),
                (1.3, 0.42 + grow)]
        ring_solid(model, fr, poly, z0, poly, z1, colour, **kw)
    for p in (-0.12, 0.12):
        f = along(fr, 1.69, p, -22 if p < 0 else 22)
        wall_quad(model, f, (0.02, -0.08), (0.02, 0.08), 0.0, 0.24, 0.012,
                  (64, 80, 110), (-1, 0))
    wall_sign(model, fr, "TERMINAL", (0.0, 1.57), "p", 1, 0.945, dot=0.0165,
              ink=WHITE, board=RIM, pad=0)
    # The forecourt: planted islands behind red rails, taxis, flags.
    for p in (-1.32, 1.32):
        poly = [(1.7 + 0.13 * math.cos(math.pi * k / 6),
                 p + 0.26 * math.sin(math.pi * k / 6)) for k in range(12)]
        ring_solid(model, fr, poly, 0.0, poly, 0.03, (176, 170, 156))
        for q in (-0.12, 0.0, 0.12):
            shrub(model, fr, 1.7, p + q, 0.05)
        c = [fr.world(1.86, p - 0.24, 0)[:2], fr.world(1.86, p + 0.24, 0)[:2]]
        fence(model, [(c[0], c[1])], (206, 90, 50), h=0.09)
        street_lamp(model, fr, 1.72, p, 0.62)
    for k, p in enumerate((-0.8, 0.8)):
        flag(model, fr, 1.85, p, 0.62, ((40, 80, 170), WHITE, (200, 44, 40)))
    motorcar(model, fr, 1.92, -0.45, (240, 206, 40), a=90)
    motorcar(model, fr, 1.92, 0.42, (240, 206, 40), a=90)
    for p in (-0.6, 0.6):
        bench(model, fr, 1.66, p)
        lantern(model, fr, 1.8, p)
    for s, p in ((-1.85, -1.55), (-1.85, 1.55), (0.0, 1.62), (0.0, -1.62)):
        street_lamp(model, fr, s, p, 0.5, a=0 if s < 0 else math.copysign(90, -p))
    for k, (s, p) in enumerate(((1.86, 0.05), (1.84, -0.15), (1.86, 0.2),
                                (1.9, 0.95), (1.88, -1.0), (1.75, 0.55))):
        person(model, fr, s, p, k=k)
    return model


SITES = {"Very_Big_Terminal": Site("very_big_terminal", D33, terminal, P33)}


if __name__ == "__main__":
    main(SITES, AIRPORT_DIR)
