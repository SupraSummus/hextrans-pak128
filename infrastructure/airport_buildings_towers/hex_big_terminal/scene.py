"""3D model of pak128's Very_Big_Terminal for the hex grid: a hall as
large as a stadium, galleries of stone behind buttresses under a blue rim,
and a blue roof hung like a tent from the raised hall along its middle.

It stands on its paved plot of the original's size, `s` towards the
entrance, and `Site.shrink` brings that inside the hexes.

    python3 -m infrastructure.airport_buildings_towers.hex_big_terminal.scene \
        [NAME...] [--preview out.png]
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.building_kit import add_beam, ground
from tools.threed.laid import blocks, slabs, smooth
from tools.threed.plot import limb
from tools.threed.props import along, rect, ring_solid, shade, turned_frame
from tools.threed.render import Model, hash_noise01
from tools.threed.shaders import everywhere
from tools.threed.sites import Site, main
from tools.threed.solids import add_block, add_face, add_solid
from tools.threed.special_colours import GREYS, LAMP_YELLOW
from tools.threed.textures import curtain, yard

AIRPORT_DIR = Path(__file__).resolve().parent.parent

STONE = (196, 184, 148)
TRIM = (236, 226, 204)
GLASS = (160, 156, 208)
RIM = (10, 72, 144)
ROOF = (78, 118, 160)
CREASE = (20, 34, 52)
FRAME = (188, 118, 90)
D33 = (3, 3)
# The original's square of three tiles.
P33 = (turned_frame(D33, 60), 1.86, 1.86)

# Half the hall across and along, and its cut corners.
WALL = (1.33, 1.71, 0.5)
EAVES = 0.9
LANTERN = (0.54, 1.07, 1.47)    # half the raised hall, and its foot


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


def draped(fr, across):
    """The hung roof: folds from the ridge to the rim, `across` them the
    `s` or the `p` of the frame."""
    base = np.array(ROOF, float)

    def shader(wx, wy, sx, sy, wz):
        t = fr.local(wx, wy)[0 if across == "s" else 1] / 0.3
        fold = t - np.floor(t)
        k = 0.88 + 0.24 * np.abs(2 * fold - 1)
        k *= 0.97 + 0.06 * hash_noise01(sx, sy)
        tint = np.array((0.96, 0.96, 1.06))
        return everywhere(base * k[:, None]
                          * np.where(fold[:, None] < 0.3, tint, 1.0))
    return shader


def galleries(model, fr):
    """Three floors of glass behind stone parapets and thin columns, a
    buttress at each corner and two to a side."""
    ring(model, fr, WALL, WALL, 0.0, EAVES, GLASS, shader=curtain(
        fr, GLASS, (206, 196, 168), t=0.13, z=0.28, bar=0.1, sky=0.2))
    stone = blocks(fr, STONE)
    grown = tuple(q + d for q, d in zip(WALL, (0.05, 0.05, 0.02)))
    for z0, z1 in ((0.0, 0.05), (0.2, 0.31), (0.47, 0.58), (0.74, 0.8)):
        ring(model, fr, grown, grown, z0, z1, STONE, shader=stone)
        ring(model, fr, grown, WALL, z1, z1 + 0.001, shade(STONE, 1.08))
        ring(model, fr, WALL, grown, z0 - 0.001, z0, shade(STONE, 0.6))
    pts = octagon(*WALL)
    for i in range(8):
        a, b = pts[i], pts[(i + 1) % 8]
        length = math.dist(a, b)
        f = along(fr, *a, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                  - 90)
        mid = (length / 2,) if i % 2 else (
            length / 2 - 0.36 * length, length / 2 + 0.36 * length)
        n = round(length / 0.13)
        for k in range(n + 1):
            q = length * k / n
            add_block(model, f, 0.03, 0.065, q - 0.009, q + 0.009, 0.0, EAVES,
                      STONE)
        for q in mid:
            add_solid(model, [f.world(s, p, 0.0) for s, p in
                              rect(0.0, 0.2, q - 0.062, q + 0.062)],
                      [f.world(s, p, 0.52) for s, p in
                       rect(0.0, 0.16, q - 0.054, q + 0.054)], STONE,
                      side_shader=stone)
            add_solid(model, [f.world(s, p, 0.52) for s, p in
                              rect(0.0, 0.18, q - 0.068, q + 0.068)],
                      [f.world(s, p, z) for (s, p), z in zip(
                          rect(0.0, 0.1, q - 0.068, q + 0.068),
                          (0.66, 0.62, 0.62, 0.66))], TRIM)
            add_block(model, f, 0.18, 0.205, q - 0.04, q + 0.04, 0.24, 0.36,
                      GREYS[1])


def rim(model, fr):
    """The blue rim leans out over the galleries, a pale line along its
    foot and one along its head."""
    foot, head = (1.38, 1.76, 0.51), (1.43, 1.81, 0.53)
    ring(model, fr, WALL, foot, EAVES - 0.06, EAVES, (204, 198, 200))
    for z0, z1, c in ((0.0, 0.02, TRIM), (0.02, 0.2, RIM), (0.2, 0.22, TRIM),
                      (0.22, 0.27, RIM)):
        ring(model, fr, *(foot if z < 0.02 else head for z in (z0, z1)),
             EAVES + z0, EAVES + z1, c)
    inner = (1.34, 1.72, 0.5)
    ring(model, fr, head, inner, EAVES + 0.27, EAVES + 0.271, shade(RIM, 0.9))
    lo, z = octagon(*inner), EAVES + 0.27
    for a, b in zip(lo, lo[1:] + lo[:1]):
        limb(model, fr, [(*a, z), (*b, z)], 0.018, TRIM)


def roof(model, fr):
    """The tent from the rim up to the raised hall, sagging between."""
    hs, hp, top = LANTERN
    prof = ((1.35, 1.73, 0.5, EAVES + 0.22), (1.02, 1.46, 0.3, 1.19),
            (0.76, 1.25, 0.12, 1.31), (hs, hp, 0.02, top))
    rows = [octagon(*q[:3]) for q in prof]
    for r0, r1, q0, q1 in zip(rows, rows[1:], prof, prof[1:]):
        for i in range(8):
            j = (i + 1) % 8
            add_face(model, [fr.world(*r0[i], q0[3]), fr.world(*r0[j], q0[3]),
                             fr.world(*r1[j], q1[3]), fr.world(*r1[i], q1[3])],
                     ROOF, outward=fr.world(0, 0, -1.0),
                     shader=draped(fr, "s" if i in (2, 6) else "p"))
    for i in range(8):
        line = [fr.world(*r[i], q[3] + 0.008) for r, q in zip(rows, prof)]
        for a, b in zip(line, line[1:]):
            add_beam(model, a, b, 0.018, shade(ROOF, 0.72))
    # Gaping folds towards the ends.
    for side in (-1, 1):
        for p, s0, s1 in ((-0.86, 0.72, 1.06), (-0.5, 0.8, 1.1),
                          (0.66, 0.62, 0.8), (0.9, 0.62, 0.8)):
            z = [1.25 + (0.9 - s) * 0.42 for s in (s0, s1)]
            add_face(model, [fr.world(side * s0, side * (p - 0.04), z[0]),
                             fr.world(side * s1, side * p, z[1]),
                             fr.world(side * s1, side * p, z[1]),
                             fr.world(side * s0, side * (p + 0.04), z[0] + .02)],
                     CREASE, outward=fr.world(0, 0, -1.0))


def lantern_hall(model, fr):
    """The raised hall: louvres under a roof bent down at its edges,
    slits in it between the bays, and the tube it all hangs from."""
    hs, hp, z = LANTERN
    add_block(model, fr, -hs, hs, -hp, hp, z, z + 0.1, TRIM,
              side_shader=curtain(fr, (44, 60, 84), TRIM, t=0.06, z=0.3,
                                  bar=0.5, sky=0.1))
    prof = ((hs + 0.05, hp + 0.05, z + 0.09), (hs + 0.03, hp + 0.03, z + 0.16),
            (hs - 0.08, hp - 0.08, z + 0.21), (0.0, hp - 0.16, z + 0.24))
    for (a, b, z0), (c, d, z1) in zip(prof, prof[1:]):
        lo, hi = (rect(-u, u, -v, v) for u, v in ((a, b), (c, d)))
        for i in range(4):
            j = (i + 1) % 4
            add_face(model, [fr.world(*lo[i], z0), fr.world(*lo[j], z0),
                             fr.world(*hi[j], z1), fr.world(*hi[i], z1)],
                     ROOF if z0 > z + 0.1 else shade(ROOF, 0.55),
                     outward=fr.world(0, 0, 0),
                     shader=smooth(fr, ROOF) if z0 > z + 0.1 else None)
    for k in range(5):
        p = -0.8 + 0.4 * k
        for side in (-1, 1):
            s0, s1 = 0.16, hs - 0.06
            q = p + 0.05 * side
            add_face(model, [fr.world(side * s, y, z + 0.247 - 0.05 * abs(s))
                             for s, y in ((s0, q), (s1, q - 0.045),
                                          (s1, q + 0.02), (s0, q))],
                     CREASE, outward=fr.world(0, 0, 0))
    top = z + 0.3
    limb(model, fr, [(0.0, -hp - 0.05, z - 0.06), (0.0, -hp - 0.05, top),
                     (0.0, hp + 0.05, top), (0.0, hp + 0.05, z - 0.06)], 0.06,
         shade(ROOF, 1.02))
    for s, p in ((-0.4, -0.98), (0.5, -0.9), (-0.46, 0.86), (0.4, 0.92)):
        limb(model, fr, [(s, p, z + 0.18), (s, p, z + 0.36)], 0.014,
             (24, 34, 60))


def entrance(model, fr):
    """A glazed wedge, a blue terrace on it behind a stone parapet."""
    def plan(g):
        return [(WALL[0], 0.42 + g), (WALL[0], -0.42 - g), (1.74 + g, 0.0)]
    ring_solid(model, fr, plan(0.0), 0.0, plan(0.0), 0.37, (206, 206, 210),
               side_shader=curtain(fr, GREYS[2], (140, 140, 142), t=0.045,
                                   z=0.092, bar=0.25, sky=0.05))
    ring_solid(model, fr, plan(0.05), 0.37, plan(0.06), 0.45, STONE)
    ring_solid(model, fr, plan(0.0), 0.45, plan(0.0), 0.58, (96, 144, 190))
    ring_solid(model, fr, plan(-0.03), 0.58, plan(-0.03), 0.581, RIM)


def bus_stop(model, fr, s, p):
    """A shelter of orange bars on an island, a lamp at either end."""
    f = along(fr, s, p)
    island = [(0.17 * math.cos(a), 0.37 * math.sin(a))
              for a in (math.pi * k / 8 for k in range(16))]
    ring_solid(model, f, island, 0.0, island, 0.025, (150, 148, 148))
    for q in (-0.28, 0.0, 0.28):
        limb(model, f, [(-0.08, q, 0.02), (-0.08, q, 0.2)], 0.02, FRAME)
        limb(model, f, [(0.08, q, 0.02), (0.08, q, 0.17)], 0.02, FRAME)
    for k in range(5):
        a = -0.1 + 0.05 * k
        limb(model, f, [(a, -0.32, 0.2 - 0.008 * k), (a, 0.32, 0.2 - 0.008 * k)],
             0.02, FRAME)
    for k in range(9):
        q = -0.32 + 0.08 * k
        limb(model, f, [(-0.11, q, 0.202), (0.11, q, 0.17)], 0.014,
             shade(FRAME, 1.15))
    limb(model, f, [(-0.08, -0.28, 0.08), (-0.08, 0.28, 0.08)], 0.03,
         shade(FRAME, 0.8))
    for q in (-0.3, 0.3):
        limb(model, f, [(-0.1, q, 0.2), (-0.1, q, 0.32), (0.0, q, 0.33)], 0.014,
             (176, 160, 130))
        add_block(model, f, 0.0, 0.04, q - 0.01, q + 0.01, 0.31, 0.325,
                  LAMP_YELLOW)


def terminal():
    model = Model()
    fr, hs, hp = P33
    ground(model, P33, yard(fr, (222, 216, 206), laid=slabs, blotch=0.08))
    galleries(model, fr)
    rim(model, fr)
    roof(model, fr)
    lantern_hall(model, fr)
    entrance(model, fr)
    for p in (-1.42, 1.36):
        bus_stop(model, fr, 1.56, p)
    return model


SITES = {"Very_Big_Terminal": Site("very_big_terminal", D33, terminal, P33)}


if __name__ == "__main__":
    main(SITES, AIRPORT_DIR)
