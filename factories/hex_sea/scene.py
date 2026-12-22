"""3D models of pak128's oil rig and fish swarm for the hex grid.  Both
stand in open water, so neither has any ground: the engine's sea shows
between the rig's legs and the fish.

    python3 -m factories.hex_sea.scene
    python3 -m factories.hex_sea.scene --preview sheet.png
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from tools.threed.building_kit import add_beam
from tools.threed.props import (
    along, flat_block, lying_tank, pipe, plot_of, shade, steel_tank,
    turned_frame)
from tools.threed.render import METAL, Model
from tools.threed.sites import Site, main
from tools.threed.solids import add_block, add_face, add_frustum
from tools.threed.textures import sheeting, weathered, windows, yard

FACTORIES_DIR = Path(__file__).resolve().parent.parent

RED = (186, 52, 38)
ORANGE = (232, 122, 34)
RUST = (150, 86, 56)
GREY = (140, 142, 142)
YELLOW = (236, 196, 50)
WHITE = (234, 234, 230)
GLASS = (62, 80, 108)
FOAM = (226, 238, 244)


# --- Oil rig ------------------------------------------------------------------

RIG_DIMS = (3, 3)
RIG = plot_of(RIG_DIMS)


def railing(model, fr, s0, s1, p0, p1, z, colour=YELLOW, h=0.07):
    ring = [(s0, p0), (s1, p0), (s1, p1), (s0, p1)]
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        for y in (h * 0.55, h):
            add_beam(model, fr.world(a, b, z + y), fr.world(c, d, z + y), 0.009,
                     colour)
        n = max(2, round(math.dist((a, b), (c, d)) / 0.13))
        for k in range(n):
            q = (a + (c - a) * k / n, b + (d - b) * k / n)
            add_beam(model, fr.world(*q, z), fr.world(*q, z + h), 0.009, colour)


def deck(model, fr, s0, s1, p0, p1, z, *, t=0.07, colour=GREY, edge=RUST,
         zones=(), discs=()):
    add_block(model, fr, s0, s1, p0, p1, z - t, z, edge,
              side_shader=weathered(edge, shade(edge, 0.7), share=0.3),
              top_shader=yard(fr, colour, zones=zones, discs=discs, grain=0.1))
    n = round((s1 - s0) / 0.2)
    for k in range(n + 1):
        s = s0 + (s1 - s0) * k / n
        add_beam(model, fr.world(s, p0 - 0.006, z - t), fr.world(s, p0 - 0.006,
                                                                 z), 0.014,
                 shade(edge, 0.75))


def foam_ring(model, fr, s, p, r0, r1, z=0.006, n=14, seed=0):
    """Broken water round a pile."""
    rng = random.Random(f"{seed} {s} {p}")
    for k in range(n):
        if rng.random() < 0.22:
            continue
        a, b = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        ro = r1 * rng.uniform(0.8, 1.1)
        add_face(model, [fr.world(s + r * math.cos(t), p + r * math.sin(t), z)
                         for r, t in ((r0, a), (ro, a), (ro, b), (r0, b))],
                 FOAM, outward=fr.world(s, p, -1.0))


def legs(model, fr, places, z, r=0.075, colour=RED):
    """Red piles out of the sea, a band of growth at the waterline."""
    for s, p in places:
        add_frustum(model, fr, s, p, r, r, 0.0, 0.07, (74, 78, 62), n=12)
        add_frustum(model, fr, s, p, r, r, 0.07, z, colour, n=12,
                    side_shader=weathered(colour, shade(colour, 0.65),
                                          share=0.25))
        foam_ring(model, fr, s, p, r, r + 0.06)


def braces(model, fr, places, z0, z1, colour=RED, w=0.035):
    """Cross bracing between consecutive `places` round a platform."""
    for a, b in zip(places, places[1:] + places[:1]):
        add_beam(model, fr.world(*a, z0), fr.world(*b, z1), w, colour)
        add_beam(model, fr.world(*b, z0), fr.world(*a, z1), w, colour)
        add_beam(model, fr.world(*a, z0), fr.world(*b, z0), w, colour)


def helipad(model, fr, s, p, z, r=0.36):
    """An octagonal pad on struts: green, a yellow ring and the H."""
    n = 16
    add_frustum(model, fr, s, p, r, r, z - 0.03, z, (110, 114, 112), n=n)
    for k, (q, c) in enumerate(((0.97, WHITE), (0.92, (72, 104, 84)),
                                (0.66, YELLOW), (0.56, (72, 104, 84)))):
        add_frustum(model, fr, s, p, r * q, r * q, z, z + 0.004 * (k + 1), c,
                    n=24)
    f = along(fr, s, p, 0)
    y = z + 0.016
    for a in ((-0.1, 0.1, -0.075, -0.04), (-0.1, 0.1, 0.04, 0.075),
              (-0.018, 0.018, -0.04, 0.04)):
        add_block(model, f, *a, y, y + 0.004, WHITE)
    for k in range(8):
        t = math.pi * (k + 0.5) / 4
        a = (s + r * math.cos(t), p + r * math.sin(t))
        c = (s + r * 0.5 * math.cos(t), p + r * 0.5 * math.sin(t))
        add_beam(model, fr.world(*a, z - 0.02), fr.world(*c, z - 0.24), 0.016,
                 (120, 122, 122))


def deck_crane(model, fr, s, p, z, a, reach=1.0, lift=0.75):
    """A pedestal crane, orange, its lattice boom raised."""
    add_frustum(model, fr, s, p, 0.07, 0.06, z, z + 0.32, WHITE, n=12)
    f = along(fr, s, p, a)
    y = z + 0.32
    add_block(model, f, -0.16, 0.1, -0.09, 0.09, y, y + 0.16, ORANGE)
    add_block(model, f, 0.02, 0.12, -0.085, -0.02, y + 0.03, y + 0.15,
              (90, 116, 136))
    tip = (reach, 0.0, y + lift)
    n = 9
    for q in (-0.045, 0.045):
        for dz in (0.0, 0.07):
            add_beam(model, f.world(0.1, q, y + 0.04 + dz), f.world(
                tip[0], q * 0.3, tip[2] + dz * 0.2), 0.02, ORANGE)
        for k in range(n):
            t, u = k / n, (k + 0.5) / n
            for (g, e0), (h, e1) in ((((t), 0.0), ((u), 0.07)),
                                     (((u), 0.07), (((k + 1) / n), 0.0))):
                def at(v, e):
                    c = 1 - 0.8 * v
                    return f.world(0.1 + (tip[0] - 0.1) * v, q * (1 - 0.7 * v),
                                   y + 0.04 + (tip[2] - y - 0.04) * v + e * c)
                add_beam(model, at(g, e0), at(h, e1), 0.011, ORANGE)
    mast = f.world(-0.1, 0, y + 0.42)
    for q in (-0.06, 0.06):
        add_beam(model, f.world(-0.14, q, y + 0.16), mast, 0.018, ORANGE)
        add_beam(model, f.world(0.06, q, y + 0.16), mast, 0.018, ORANGE)
    add_beam(model, mast, f.world(*tip), 0.009, (50, 48, 48))
    add_beam(model, f.world(*tip), f.world(tip[0], 0, y - 0.02), 0.008,
             (50, 48, 48))
    add_block(model, f, tip[0] - 0.02, tip[0] + 0.02, -0.02, 0.02, y - 0.06,
              y - 0.02, YELLOW)


def stores(model, fr, z, s0, s1, p0, p1, h, colour, up=0.0):
    """A container on the deck at height `z`."""
    add_block(model, fr, s0, s1, p0, p1, z + up, z + up + h, colour,
              side_shader=sheeting(fr, colour, pitch=0.03, depth=0.2))


def oil_rig():
    model = Model()
    fr, _, _ = RIG
    # The drilling platform.
    z = 0.62
    s0, s1, p0, p1 = -1.55, 0.35, -0.55, 1.45
    main_legs = [(s0 + 0.18, p0 + 0.18), (s1 - 0.18, p0 + 0.18),
                 (s1 - 0.18, p1 - 0.18), (s0 + 0.18, p1 - 0.18)]
    legs(model, fr, main_legs, z, r=0.1)
    braces(model, fr, main_legs, 0.12, 0.5)
    deck(model, fr, s0 + 0.12, s1 - 0.12, p0 + 0.12, p1 - 0.12, 0.42,
         colour=(120, 112, 104))
    lying_tank(model, fr, 0.05, 0.0, 0.5, 0.4, 0.07, (196, 198, 196))
    pipe(model, fr, ((0.14, -0.35, 0.47), (0.14, 1.25, 0.47)), 0.045, RUST)
    pipe(model, fr, ((0.19, -0.35, 0.53), (0.19, 1.25, 0.53)), 0.035, YELLOW)
    deck(model, fr, s0, s1, p0, p1, z, t=0.08)
    railing(model, fr, s0, s1, p0, p1, z)
    # Derrick on its raised drill floor, the well casings below.
    ds, dp = -0.75, 0.45
    add_block(model, fr, ds - 0.4, ds + 0.4, dp - 0.4, dp + 0.4, z, z + 0.2,
              (156, 92, 62), side_shader=windows(
                  fr, sheeting(fr, (156, 92, 62), pitch=0.05), (40, 36, 36),
                  (110, 66, 48), t=0.2, z=0.2, z0=z, w=0.55, h=0.6, sill=0.1),
              top_shader=yard(fr, (120, 112, 104)))
    tower = 2.0
    f = along(fr, ds, dp)

    def girder(i, y):
        r = 0.3 + (0.09 - 0.3) * y / tower
        return f.world((-1 if i in (0, 3) else 1) * r,
                       (-1 if i in (0, 1) else 1) * r, z + 0.2 + y)
    steel = (134, 86, 64)
    n = 9
    for i in range(4):
        add_beam(model, girder(i, 0), girder(i, tower), 0.036, steel)
    for k in range(n):
        y0, y1 = tower * k / n, tower * (k + 1) / n
        for i in range(4):
            j = (i + 1) % 4
            add_beam(model, girder(i, y1), girder(j, y1), 0.024, steel)
            add_beam(model, girder(i, y0), girder(j, y1), 0.018, steel)
            add_beam(model, girder(j, y0), girder(i, y1), 0.018, steel)
    top = z + 0.2 + tower
    add_block(model, f, -0.13, 0.13, -0.13, 0.13, top, top + 0.03, steel)
    railing(model, f, -0.13, 0.13, -0.13, 0.13, top + 0.03, steel)
    add_beam(model, f.world(0, 0, z + 0.2), f.world(0, 0, top), 0.03,
             (70, 66, 64))
    add_block(model, f, -0.04, 0.04, -0.04, 0.04, z + 1.1, z + 1.3, YELLOW)
    for a, b in ((-0.09, -0.09), (-0.09, 0.09), (0.09, -0.09), (0.09, 0.09)):
        add_frustum(model, f, a, b, 0.03, 0.03, 0.0, 0.42, (96, 92, 88), n=8)
    # Pipe rack, mud tanks, stores round the derrick.
    for k in range(9):
        add_beam(model, fr.world(-0.22, 0.12 + 0.045 * k, z + 0.05),
                 fr.world(0.25, 0.12 + 0.045 * k, z + 0.05), 0.035,
                 (112, 84, 70))
    for k in range(3):
        steel_tank(model, fr, -1.35, -0.32 + 0.27 * k, 0.11, 0.3, WHITE, z0=z,
                   ladder=False)
    for s, p, c in ((-0.05, 0.85, (60, 100, 160)), (-0.05, 1.0, (196, 60, 46)),
                    (-0.05, 1.15, (70, 130, 80))):
        stores(model, fr, z, s - 0.2, s + 0.2, p - 0.06, p + 0.06, 0.13, c)
    stores(model, fr, z, -0.25, 0.15, 0.85, 1.05, 0.13, (222, 150, 50), up=0.13)
    flat_block(model, fr, -0.2, 0.2, -0.4, -0.05, z + 0.3, windows(
        fr, sheeting(fr, ORANGE, pitch=0.05, depth=0.08), GLASS, WHITE, t=0.16,
        z=0.3, z0=z, w=0.5, h=0.35, sill=0.42), z0=z, wall_colour=ORANGE,
        roof=(120, 120, 118))
    # The quarters in front left, its pads over the sea, a flying bridge.
    z2 = 0.55
    a0, a1, b0, b1 = 0.7, 1.75, -1.45, -0.45
    side_legs = [(a0 + 0.14, b0 + 0.14), (a1 - 0.14, b0 + 0.14),
                 (a1 - 0.14, b1 - 0.14), (a0 + 0.14, b1 - 0.14)]
    legs(model, fr, side_legs, z2, r=0.08)
    braces(model, fr, side_legs, 0.12, 0.44, w=0.03)
    deck(model, fr, a0, a1, b0, b1, z2)
    railing(model, fr, a0, a1, b0, b1, z2)
    cabins = windows(fr, sheeting(fr, WHITE, pitch=0.12, depth=0.06), GLASS,
                     (150, 60, 44), t=0.13, z=0.18, z0=z2, w=0.5, h=0.42,
                     sill=0.34)
    flat_block(model, fr, a0 + 0.08, a0 + 0.55, b0 + 0.1, b1 - 0.1, z2 + 0.54,
               cabins, z0=z2, wall_colour=WHITE, roof=(130, 134, 134))
    add_block(model, fr, a0 + 0.072, a0 + 0.558, b0 + 0.092, b1 - 0.092,
              z2 + 0.5, z2 + 0.54, ORANGE)
    helipad(model, fr, a0 + 0.36, b0 + 0.45, z2 + 0.86, r=0.42)
    for s, p in ((a0 + 0.2, b0 + 0.25), (a0 + 0.2, b0 + 0.7),
                 (a0 + 0.5, b0 + 0.25), (a0 + 0.5, b0 + 0.7)):
        add_beam(model, fr.world(s, p, z2 + 0.54), fr.world(s, p, z2 + 0.84),
                 0.03, (120, 122, 122))
    for k in range(2):
        g = along(fr, a1 - 0.22, b0 + 0.28 + 0.42 * k, 90)
        add_block(model, g, -0.13, 0.13, -0.06, 0.06, z2 + 0.03, z2 + 0.12,
                  ORANGE)
        add_block(model, g, -0.07, 0.03, -0.045, 0.045, z2 + 0.12, z2 + 0.16,
                  shade(ORANGE, 1.1))
    # The second pad, over the production platform at the right.
    z3 = 0.5
    c0, c1, d0, d1 = 0.75, 1.6, 0.55, 1.45
    prod = [(c0 + 0.12, d0 + 0.12), (c1 - 0.12, d0 + 0.12),
            (c1 - 0.12, d1 - 0.12), (c0 + 0.12, d1 - 0.12)]
    legs(model, fr, prod, z3, r=0.075)
    braces(model, fr, prod, 0.12, 0.4, w=0.028)
    deck(model, fr, c0, c1, d0, d1, z3, colour=(126, 122, 116))
    railing(model, fr, c0, c1, d0, d1, z3)
    for k in range(3):
        steel_tank(model, fr, c0 + 0.17, d0 + 0.18 + 0.26 * k, 0.1,
                   0.42 - 0.05 * k, (206, 196, 170), z0=z3, ladder=False)
    lying_tank(model, fr, c1 - 0.3, d0 + 0.45, z3 + 0.08, 0.36, 0.08,
               (204, 206, 204))
    pipe(model, fr, ((c0 + 0.17, d0 + 0.2, z3 + 0.4), (c0 + 0.4, d0 + 0.2,
                                                     z3 + 0.4),
                     (c0 + 0.4, d1 - 0.2, z3 + 0.4), (c0 + 0.4, d1 - 0.2, z3)),
         0.035, YELLOW)
    # Flare boom out over the sea, burning.
    foot, tip = (c1 - 0.1, d1 - 0.1, z3), (1.82, 1.66, 1.2)
    for dq in (-0.04, 0.04):
        add_beam(model, fr.world(foot[0] + dq, foot[1] - dq, foot[2]),
                 fr.world(*tip), 0.024, RED)
    add_beam(model, fr.world(foot[0] - 0.05, foot[1] - 0.05, foot[2] + 0.14),
             fr.world(*tip), 0.02, RED)
    ff = along(fr, tip[0], tip[1])
    add_frustum(model, ff, 0, 0, 0.03, 0.055, tip[2], tip[2] + 0.07,
                (255, 226, 120), n=8)
    add_frustum(model, ff, 0, 0, 0.055, 0.0, tip[2] + 0.07, tip[2] + 0.24,
                (255, 158, 44), n=8)
    # Bridges between the three.
    for a, b in (((s1, -0.5, z), (a0, -0.62, z2)), ((s1, 0.9, z), (c0, 0.9, z3))):
        for q in (-0.06, 0.06):
            add_beam(model, fr.world(a[0], a[1] + q, a[2]),
                     fr.world(b[0], b[1] + q, b[2]), 0.022, YELLOW)
            add_beam(model, fr.world(a[0], a[1] + q, a[2] + 0.09),
                     fr.world(b[0], b[1] + q, b[2] + 0.09), 0.012, YELLOW)
        add_face(model, [fr.world(a[0], a[1] - 0.06, a[2]),
                         fr.world(a[0], a[1] + 0.06, a[2]),
                         fr.world(b[0], b[1] + 0.06, b[2]),
                         fr.world(b[0], b[1] - 0.06, b[2])], (150, 150, 148),
                 outward=fr.world(a[0], a[1], -9))
    deck_crane(model, fr, s0 + 0.16, p1 - 0.2, z, -60, reach=0.95, lift=0.85)
    deck_crane(model, fr, s1 - 0.12, p0 + 0.06, z, 150, reach=0.9, lift=0.9)
    # A boat landing at the foot of the quarters.
    add_block(model, fr, a1 - 0.05, a1 + 0.1, -1.1, -0.8, 0.05, 0.08, YELLOW)
    add_beam(model, fr.world(a1 + 0.05, -0.95, 0.08), fr.world(
        a1 + 0.01, -0.62, z2), 0.03, YELLOW)
    return model


# --- Fish swarm ---------------------------------------------------------------

SWARM_DIMS = (2, 3)
SWARM = turned_frame(SWARM_DIMS, 0)
SWARM_PHASES = 4
SCALES = ((150, 112, 74), (124, 128, 132), (164, 126, 82), (112, 104, 96))


def splash(model, fr, s, p, t, r):
    """Water thrown up at `(s, p)`, `t` from 0 to 1 after the fish."""
    foam_ring(model, fr, s, p, r * (0.35 + 0.7 * t), r * (0.7 + 0.9 * t),
              n=10, seed=int(t * 8))
    if t > 0.8:
        return
    rng = random.Random(f"{s} {p}")
    for k in range(7):
        a = 2 * math.pi * k / 7 + rng.random()
        d = r * (0.3 + 0.7 * t) * rng.uniform(0.6, 1.2)
        z = 0.11 * rng.uniform(0.5, 1.1) * 4 * (t + 0.15) * (0.95 - t)
        q = 0.017 * (1.2 - t)
        add_block(model, along(fr, s + d * math.cos(a), p + d * math.sin(a), a),
                  -q, q, -q, q, max(z, 0.004), max(z, 0.004) + 2 * q, FOAM)


def fish(model, fr, s, p, a, t, size, colour, reach=0.5, high=0.19):
    """A fish `t` of the way (0 to 1) through its leap along `a`."""
    f = along(fr, s, p, a)
    x = reach * (t - 0.5)
    z = high * 4 * t * (1 - t) - 0.02
    slope = high * 4 * (1 - 2 * t) / reach
    n = math.hypot(1, slope)
    ux, uz = 1 / n, slope / n

    def at(d, q, h):
        """`d` along the body, `q` across it, `h` up from its axis."""
        bend = -0.9 * d * d / size
        return f.world(x + d * ux - (h + bend) * uz, q,
                       z + d * uz + (h + bend) * ux)
    prof = ((0.5, 0.0), (0.36, 0.11), (0.1, 0.16), (-0.2, 0.1), (-0.38, 0.035))
    belly = (222, 216, 200)
    n = 8
    for (d0, r0), (d1, r1) in zip(prof, prof[1:]):
        for k in range(n):
            g, h = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
            pts = [at(d * size, 0.6 * r * size * math.cos(b),
                      r * size * math.sin(b))
                   for d, r, b in ((d0, r0, g), (d0, r0, h), (d1, r1, h),
                                   (d1, r1, g))]
            if r0 == 0:
                pts = pts[1:]
            if max(v[2] for v in pts) < 0.0:
                continue
            c = colour if math.sin((g + h) / 2) > -0.2 else belly
            add_face(model, pts, c, outward=at((d0 + d1) / 2 * size, 0, 0),
                     material=METAL)
    tail = [at(-0.36 * size, 0, 0), at(-0.6 * size, 0, 0.17 * size),
            at(-0.52 * size, 0, 0), at(-0.6 * size, 0, -0.17 * size)]
    fin = [at(0.12 * size, 0, 0.15 * size), at(-0.12 * size, 0, 0.27 * size),
           at(-0.16 * size, 0, 0.1 * size)]
    for ring in (tail, fin):
        for side in (-1, 1):
            if max(v[2] for v in ring) > 0:
                add_face(model, ring, shade(colour, 0.75),
                         outward=f.world(x, side, z))


def fish_swarm(phase):
    model = Model()
    fr = SWARM
    rng = random.Random(12)
    places = []
    while len(places) < 24:
        s, p = rng.uniform(-1.1, 1.1), rng.uniform(-2.0, 2.0)
        if all(math.dist((s, p), q) > 0.34 for q in places):
            places.append((s, p))
    for k, (s, p) in enumerate(places):
        a = 20 + rng.uniform(-28, 28)
        size = rng.uniform(0.27, 0.36)
        t = ((phase + 0.5) / SWARM_PHASES + (k % 4) / 4 + 0.03) % 1.0
        colour = SCALES[k % len(SCALES)]
        if k % 3 == 2:
            # Only a back and its wake this time.
            splash(model, fr, s, p, t, 0.09)
            continue
        fish(model, fr, s, p, a, t, size, colour)
        f = along(fr, s, p, a)
        for x, since in ((-0.25, t), (0.25, (t + 0.5) % 1.0)):
            at = f.world(x, 0, 0)
            splash(model, fr, *fr.local(at[0], at[1]), since, 0.075)
    return model


SITES = {
    "Oelbohrinsel": Site("oelbohrinsel", RIG_DIMS, oil_rig),
    "fish_swarm": Site("fish_swarm", SWARM_DIMS, fish_swarm,
                       phases=SWARM_PHASES, frame_ms=100),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
