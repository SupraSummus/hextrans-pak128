"""3D models of pak128's country sights for the hex grid: castles and
ruins, a manor, the western fort, the rocket pad, a mountain hotel, the
ski trails, an oasis, a Maya temple, a tower of rock and a field radar.

Each stands on its plot (`props.PLOTS`), `s` towards its front; the
radar covers its whole tile.  Where the `.dat` has `needs_ground=1`, the
engine's ground shows between the paths and buildings.

    python3 -m special_buildings.hex_country_sights.scene [NAME...]
    python3 -m special_buildings.hex_country_sights.scene --preview out.png
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np

from tools.threed.building_kit import (
    add_beam, ground, wall_quad)
from tools.threed.factory_kit import fence, lattice_tower, palm
from tools.threed.props import (
    along, bench, fir, lantern, leafy, motorcar, person, pitched, plot_ground,
    plot_of, poplar, rect, ring_solid, shade, shrub, street_lamp, truck,
    turned_frame, vaulted, wall_sign, wood)
from tools.threed.render import GLASS, METAL, Model
from tools.threed.shaders import speckle_shader
from tools.threed.sights import (
    arch_door, bed, colonnade, crenels, dormer, netting, picnic, rock,
    round_tower, slits, stack, steps)
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_spheroid, ngon)
from tools.threed.textures import (
    foliage, masonry, render_coat, sheeting, timbered, water, weathered,
    windows, yard)

SPECIAL_DIR = Path(__file__).resolve().parent.parent

GRASS = (100, 134, 58)
DIRT = (150, 122, 84)
SAND = (212, 194, 140)
PAVING = (164, 160, 150)
PANES = (56, 70, 96)
WHITE = (234, 232, 226)
STONE = (136, 136, 134)
TILES = (168, 84, 60)

D11, D22, D33, D44, D45 = (1, 1), (2, 2), (3, 3), (4, 4), (4, 5)
P22, P33, P44, P45 = map(plot_of, (D22, D33, D44, D45))


def patches(fr, base, *, lines=(), discs=(), zones=()):
    """Ground drawn only along `lines` `(s, p, s, p, width)`, in `discs`
    `(s, p, r)` and `zones` `(s0, s1, p0, p1)`; the engine's shows
    elsewhere."""
    grain = yard(fr, base, blotch=0.12)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        on = np.zeros(len(s), bool)
        for a, b, c, d, w in lines:
            n = (c - a) ** 2 + (d - b) ** 2
            t = np.clip(((s - a) * (c - a) + (p - b) * (d - b)) / n, 0, 1)
            on |= ((s - a - t * (c - a)) ** 2 + (p - b - t * (d - b)) ** 2
                   < (w / 2) ** 2)
        for a, b, r in discs:
            on |= (s - a) ** 2 + (p - b) ** 2 < r * r
        for a, b, c, d in zones:
            on |= (s > a) & (s < b) & (p > c) & (p < d)
        rgb, keep = grain(wx, wy, sx, sy)
        return rgb, keep & on
    return shader


def off_line(s, p, line):
    """Distance from `(s, p)` to a segment `(s, p, s, p, ...)`."""
    a, b, c, d = line[:4]
    n = (c - a) ** 2 + (d - b) ** 2
    t = min(1, max(0, ((s - a) * (c - a) + (p - b) * (d - b)) / n))
    return math.dist((s, p), (a + t * (c - a), b + t * (d - b)))


def broken_wall(model, fr, a, b, t, heights, colour, shader):
    """A ruined wall from plan point `a` to `b`, its top stepping through
    `heights`."""
    n = len(heights)
    length = math.dist(a, b)
    deg = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    f = along(fr, *a, deg)
    for k, h in enumerate(heights):
        s0, s1 = length * k / n, length * (k + 1) / n
        if h <= 0:
            continue
        nxt = heights[min(k + 1, n - 1)]
        low = h if nxt <= 0 else min(h, nxt) + abs(h - nxt) * 0.4
        ring = rect(s0, s1, -t / 2, t / 2)
        # The top falls or climbs halfway to the next piece.
        lo = [f.world(s, p, 0) for s, p in ring]
        zs = [h, low, low, h]
        hi = [f.world(s, p, z) for (s, p), z in zip(ring, zs)]
        mid = f.world((s0 + s1) / 2, 0, h / 2)
        add_face(model, hi, shade(colour, 1.1), outward=(*mid[:2], -9),
                 shader=speckle_shader(shade(colour, 1.1)))
        for i in range(4):
            j = (i + 1) % 4
            add_face(model, [lo[i], lo[j], hi[j], hi[i]], colour, outward=mid,
                     shader=shader)


def holes(model, fr, a, b, inward, z, n, *, w=0.07, h=0.12,
          colour=(42, 40, 40), sill=None):
    """`n` empty windows along a wall face from `a` to `b`."""
    for k in range(n):
        t = (k + 0.5) / n
        length = math.dist(a, b)
        d = w / 2 / length
        q = [(a[0] + (b[0] - a[0]) * x, a[1] + (b[1] - a[1]) * x)
             for x in (t - d, t + d)]
        if sill:
            q2 = [(a[0] + (b[0] - a[0]) * x, a[1] + (b[1] - a[1]) * x)
                  for x in (t - d * 1.45, t + d * 1.45)]
            wall_quad(model, fr, *q2, z - 0.018, z + h + 0.018, 0.005, sill,
                      inward)
        wall_quad(model, fr, *q, z, z + h, 0.009, colour, inward)


# --- Ski trails ---------------------------------------------------------------

def ski_resort():
    model = Model()
    fr, hs, hp = P45
    loop = [(1.7, -2.2), (0.9, -2.45), (-0.3, -2.35), (-1.6, -1.6),
            (-2.4, -0.4), (-2.3, 0.9), (-1.3, 1.9), (-0.2, 2.4), (0.9, 2.3),
            (1.5, 1.5), (1.2, 0.5), (1.3, -0.3), (2.0, -1.0), (2.1, -1.8)]
    # Rounded by cutting every corner twice.
    for _ in range(2):
        loop = [q for a, b in zip(loop, loop[1:] + loop[:1]) for q in (
            (a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25),
            (a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75))]
    trail = [(*a, *b, 0.3) for a, b in zip(loop, loop[1:] + loop[:1])]
    trail += [(1.3, 0.1, 0.1, -0.5, 0.24), (0.1, -0.5, -1.0, 0.3, 0.24),
              (-1.0, 0.3, -2.2, 0.8, 0.24), (1.75, -0.7, 2.3, -0.2, 0.26)]
    snow = patches(fr, (232, 228, 208), lines=trail)
    lot = patches(fr, (92, 92, 96), zones=((2.05, 2.95, -0.05, 1.35),))
    for z, shader in ((0.0, lot), (0.0005, snow)):
        pts = [fr.world(s, p, z) for s, p in rect(-hs, hs, -hp, hp)]
        add_face(model, pts, WHITE, outward=fr.world(0, 0, -9), shader=shader)
    # The log cabin and its car park.
    f = along(fr, 2.5, -0.55)
    logs = windows(f, sheeting(f, (150, 96, 56), pitch=0.05), PANES,
                   (190, 50, 40), t=0.2, z=0.24, w=0.4, h=0.42, sill=0.34)
    pitched(model, along(f, 0, 0, 90), -0.36, 0.36, -0.24, 0.24, 0.24, 0.42,
            logs, (72, 70, 74), wall_colour=(150, 96, 56), over=0.05)
    wall_quad(model, f, (0.24, -0.04), (0.24, 0.06), 0.0, 0.18, 0.01,
              (96, 56, 34), (-1, 0))
    stack(model, f, -0.08, 0.2, 0.3, 0.54, pots=1)
    for k in range(6):
        add_beam(model, f.world(0.27, -0.3 + 0.02 * k, 0),
                 f.world(0.245, -0.3 + 0.02 * k, 0.17), 0.008,
                 ((200, 50, 44), (60, 110, 190), (236, 200, 60))[k % 3])
    c = [fr.world(s, p, 0)[:2] for s, p in rect(2.07, 2.93, -0.03, 1.33)]
    fence(model, [(c[1], c[2]), (c[2], c[3]), (c[3], c[0])], (176, 110, 56),
          h=0.08, post_every=0.16)
    for k, (s, p, kind, colour) in enumerate((
            (2.3, 0.75, "estate", (196, 198, 202)), (2.3, 1.05, "saloon",
                                                    (186, 44, 38)),
            (2.72, 0.95, "van", (60, 110, 180)))):
        motorcar(model, fr, s, p, colour, kind=kind)
    motorcar(model, fr, 2.72, 0.4, (236, 206, 60), kind="van", a=90)
    rng = random.Random(12)
    clear = [(2.5, 0.2, 1.0), (2.5, -0.55, 0.62)]
    huts = [(0.55, -1.2), (-0.6, -1.0), (0.4, 1.3), (-1.2, 1.0), (-1.3, -0.5)]

    def keep(s, p):
        return (all(off_line(s, p, w) > 0.27 for w in trail)
                and all(math.dist((s, p), (a, b)) > r for a, b, r in clear)
                and all(math.dist((s, p), q) > 0.3 for q in huts)
                and not (s > 1.9 and 0.0 < p < 1.45))

    def spruce(model, fr, s, p, h):
        fir(model, fr, s, p, h, colour=rng.choice((
            (38, 82, 48), (48, 92, 44), (62, 84, 40), (84, 84, 44),
            (44, 74, 56))))
    wood(model, fr, rng, 74, (-2.85, 2.85, -2.6, 2.6), keep,
         kinds=(spruce,), h=(0.55, 1.25), gap=0.33)
    for k, (s, p) in enumerate(huts):
        picnic(model, fr, s, p, a=30 * k)
    # Skiers on the loop, two sticks each.
    for k in range(0, len(loop), 6):
        s, p = loop[k]
        person(model, fr, s, p, k=k)
        a = math.degrees(math.atan2(loop[(k + 1) % len(loop)][1] - p,
                                    loop[(k + 1) % len(loop)][0] - s))
        g = along(fr, s, p, a)
        for q in (-0.018, 0.018):
            add_block(model, g, -0.07, 0.08, q - 0.006, q + 0.006, 0.0, 0.006,
                      (200, 60, 44))
        add_beam(model, g.world(-0.02, 0.035, 0), g.world(0.03, 0.03, 0.07),
                 0.006, (60, 60, 64))
    for k, (s, p) in enumerate(((2.1, -0.15), (2.45, 0.05), (2.85, -0.25))):
        person(model, fr, s, p, k=k + 1)
    return model


# --- Maya temple --------------------------------------------------------------

def maya_temple():
    model = Model()
    fr, hs, hp = P33
    earth = (134, 104, 68)
    plan = patches(fr, earth, zones=(
        (-1.35, 1.42, -1.4, 1.4), (1.42, 1.85, -1.6, 1.6)),
        lines=((1.62, 0.0, 1.98, 0.0, 0.3),))
    pts = [fr.world(s, p, 0) for s, p in rect(-hs, hs, -hp, hp)]
    add_face(model, pts, earth, outward=fr.world(0, 0, -9), shader=plan)
    sand = (190, 158, 108)
    blocks = masonry(fr, sand, h=0.05, w=0.1, vary=0.34)
    n, r0, r1, hh = 9, 1.12, 0.36, 0.125
    c = -0.12
    for k in range(n):
        r = r0 + (r1 - r0) * k / (n - 1)
        z0, z1 = hh * k, hh * (k + 1)
        ring_solid(model, fr, rect(c - r, c + r, -r, r), z0,
                   rect(c - r + 0.02, c + r - 0.02, -r + 0.02, r - 0.02), z1,
                   sand, side_shader=blocks,
                   top_shader=speckle_shader(shade(sand, 1.05)))
        # Niches along each step, as on the Pyramid of the Niches.
        if k < n - 1:
            for d in range(4):
                g = along(fr, c, 0, 90 * d)
                m = max(2, round(r / 0.17))
                for j in range(m):
                    for side in (-1, 1):
                        q = side * (0.24 + (r - 0.3) * (j + 0.5) / m)
                        if abs(q) < r - 0.05:
                            wall_quad(model, g, (r - 0.012, q - 0.022),
                                      (r - 0.012, q + 0.022), z0 + 0.03,
                                      z1 - 0.025, 0.012, (96, 72, 46), (-1, 0))
    # A stair with balustrades up every side.
    top = hh * n
    for d in range(4):
        g = along(fr, c, 0, 90 * d)
        m = 26
        for k in range(m):
            z0, z1 = top * k / m, top * (k + 1) / m
            s1 = r0 + 0.12 - (r0 - r1 + 0.1) * k / m
            add_block(model, g, r1 - 0.06, s1, -0.13, 0.13, z0, z1,
                      (206, 176, 124) if k % 2 else (170, 138, 92))
        for side in (-1, 1):
            q0, q1 = sorted((side * 0.13, side * 0.18))
            a = [g.world(s, q, z) for s, q, z in (
                (r0 + 0.17, q0, 0), (r0 + 0.17, q1, 0),
                (r1 + 0.02, q1, top + 0.03), (r1 + 0.02, q0, top + 0.03))]
            inside = g.world(0.2, side * 0.155, 0)
            add_face(model, a, (214, 184, 132), outward=inside)
            for q in (q0, q1):
                add_face(model, [g.world(r0 + 0.17, q, 0),
                                 g.world(r1 + 0.02, q, top + 0.03),
                                 g.world(r1, q, 0)], sand,
                         outward=g.world(r1 + 0.1, side * 0.155, 0.05),
                         shader=blocks)
    # The shrine.
    for r, z0, z1 in ((0.3, top, top + 0.2), (0.33, top + 0.2, top + 0.24),
                      (0.24, top + 0.24, top + 0.32)):
        add_block(model, fr, c - r, c + r, -r, r, z0, z1, shade(sand, 1.05),
                  side_shader=blocks, top_shader=speckle_shader(sand))
    for d in range(4):
        g = along(fr, c, 0, 90 * d)
        wall_quad(model, g, (0.3, -0.07), (0.3, 0.07), top, top + 0.15, 0.01,
                  (52, 38, 28), (-1, 0))
    # A dry stone wall round the court, open at the road.
    rubble = (128, 114, 98)
    rng = random.Random(4)
    runs = [((-1.9, -1.64), (-1.9, 1.64)), ((-1.9, 1.64), (1.9, 1.64)),
            ((-1.9, -1.64), (1.9, -1.64)), ((1.9, -1.64), (1.9, -0.25)),
            ((1.9, 0.25), (1.9, 1.64))]
    tone = masonry(fr, rubble, h=0.03, w=0.05, vary=0.6)
    for a, b in runs:
        m = round(math.dist(a, b) / 0.18)
        broken_wall(model, fr, a, b, 0.07,
                    [rng.uniform(0.07, 0.11) for _ in range(m)], rubble, tone)
    # Tour buses and visitors.
    for k in range(5):
        p = -1.35 + 0.23 * k if k < 2 else 0.35 + 0.23 * (k - 1)
        bus(model, fr, 1.64, p, ((226, 226, 224), (190, 50, 44),
                                 (60, 100, 170))[(k * 2) % 3])
    for k, (s, p) in enumerate(((1.3, 0.1), (1.35, -0.15), (1.25, 0.5),
                                (1.4, -0.6), (1.3, 0.9), (1.75, 0.1))):
        person(model, fr, s, p, k=k)
    for s, p, h in ((-1.65, -1.3, 0.75), (-1.65, 1.35, 0.8), (1.25, 1.42, 0.65),
                    (-1.7, 0.2, 0.7)):
        palm(model, fr, s, p, h)
    return model


def bus(model, fr, s, p, colour):
    add_block(model, fr, s - 0.17, s + 0.17, p - 0.055, p + 0.055, 0.025, 0.14,
              colour, side_shader=windows(
                  fr, render_coat(fr, colour, stain=0.08), PANES,
                  shade(colour, 0.7), t=0.06, z=0.115, z0=0.025, w=0.7, h=0.36,
                  sill=0.48))
    for d in (-0.1, 0.1):
        add_block(model, fr, s + d - 0.024, s + d + 0.024, p - 0.058, p + 0.058,
                  0.0, 0.045, (36, 36, 38))


# --- Mountain hotel -----------------------------------------------------------

def hotel():
    model = Model()
    fr, hs, hp = P22
    pts = [fr.world(s, p, 0) for s, p in rect(-hs, hs, -hp, hp)]
    add_face(model, pts, PAVING, outward=fr.world(0, 0, -9), shader=patches(
        fr, PAVING, lines=((0.4, -0.1, 1.2, -0.1, 0.32),),
        zones=((0.75, 1.15, -0.75, 0.55),)))
    log, roof = (176, 112, 58), (126, 130, 138)
    lit = windows(fr, sheeting(fr, log, pitch=0.045, depth=0.3), PANES,
                  (240, 226, 190), t=0.17, z=0.26, z0=0.07, w=0.46, h=0.46,
                  sill=0.32)
    side = along(fr, 0, 0, 90)
    stone = (150, 146, 138)
    base = masonry(fr, stone)

    def wing(f, s0, s1, p0, p1, eave, ridge, z0=0.07, **kw):
        add_block(model, f, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01, 0.0, z0,
                  stone, side_shader=base)
        pitched(model, f, s0, s1, p0, p1, eave, ridge, lit, roof, z0=z0,
                wall_colour=log, over=0.07, **kw)
    wing(side, -0.95, 0.95, -0.35, 0.45, 0.36, 0.78, hip=0.24)
    wing(fr, -0.5, 0.72, 0.18, 0.8, 0.36, 0.72)
    wing(fr, -0.9, 0.62, -0.72, -0.2, 0.36, 0.68)
    for p in (-0.12, 0.08):
        dormer(model, fr, 0.27, p, 0.45, 0, log, roof, w=0.14, h=0.12)
    dormer(model, fr, -0.05, 0.85, 0.42, 90, log, roof, w=0.14, h=0.12)
    # Verandas under both gables.
    for s1, p0, p1 in ((0.72, 0.18, 0.8), (0.62, -0.72, -0.2)):
        add_block(model, fr, s1, s1 + 0.16, p0, p1, 0.24, 0.265, (150, 92, 50))
        for k in range(6):
            q = p0 + 0.02 + (p1 - p0 - 0.04) * k / 5
            add_beam(model, fr.world(s1 + 0.15, q, 0.265),
                     fr.world(s1 + 0.15, q, 0.33), 0.012, (120, 70, 40))
            if k % 5 == 0:
                add_beam(model, fr.world(s1 + 0.15, q, 0),
                         fr.world(s1 + 0.15, q, 0.25), 0.025, (120, 70, 40))
        add_beam(model, fr.world(s1 + 0.15, p0, 0.33),
                 fr.world(s1 + 0.15, p1, 0.33), 0.016, (200, 130, 70))
    # The look-out: a shingled shaft, its gallery and white spire.
    s, p = -0.35, -0.42
    n = 12
    shaft = (222, 166, 92)
    add_frustum(model, fr, s, p, 0.18, 0.15, 0.0, 1.05, shaft, n=n,
                side_shader=windows(fr, sheeting(fr, shaft, pitch=0.04), PANES,
                                    WHITE, t=0.13, z=0.24, w=0.3, h=0.4,
                                    sill=0.3))
    add_frustum(model, fr, s, p, 0.15, 0.24, 1.05, 1.12, (196, 134, 70), n=n)
    add_frustum(model, fr, s, p, 0.24, 0.24, 1.12, 1.17, (244, 236, 214), n=n)
    for a, b in ngon(s, p, 0.22, n):
        add_beam(model, fr.world(a, b, 1.17), fr.world(a, b, 1.33), 0.014,
                 (120, 78, 46))
    add_frustum(model, fr, s, p, 0.14, 0.14, 1.17, 1.33, (120, 140, 160), n=n,
                material=GLASS)
    add_frustum(model, fr, s, p, 0.27, 0.12, 1.33, 1.42, roof, n=n)
    add_frustum(model, fr, s, p, 0.1, 0.09, 1.42, 1.56, WHITE, n=n)
    add_frustum(model, fr, s, p, 0.12, 0.012, 1.56, 1.84, (206, 212, 220), n=n)
    add_beam(model, fr.world(s, p, 1.82), fr.world(s, p, 2.12), 0.013,
             (196, 60, 50))
    stack(model, fr, 0.0, 0.62, 0.55, 0.88, colour=stone)
    for k, (a, b, h) in enumerate((
            (1.0, -1.0, 0.7), (1.05, 0.95, 0.75), (-0.95, 1.05, 0.95),
            (-1.05, -1.05, 0.85), (0.55, -1.1, 0.5), (-1.1, 0.3, 0.8),
            (0.4, 1.12, 0.6))):
        fir(model, fr, a, b, h, seed=k)
    for s, p in ((1.05, -0.4), (1.05, 0.3)):
        picnic(model, fr, s, p, colour=(176, 120, 66))
    for s, p in ((1.18, -0.3), (1.18, 0.1)):
        lantern(model, fr, s, p)
    for k, (s, p) in enumerate(((0.95, -0.1), (0.9, 0.12), (1.1, -0.15))):
        person(model, fr, s, p, k=k)
    return model


# --- Oasis --------------------------------------------------------------------

OASIS_PHASES = 6


def oasis(phase):
    model = Model()
    fr, hs, hp = P22
    shape = [(0.0, -0.45, 0.5), (0.02, 0.1, 0.56), (-0.15, 0.55, 0.42),
             (0.25, 0.35, 0.4)]
    pts = [fr.world(s, p, 0) for s, p in rect(-hs, hs, -hp, hp)]
    add_face(model, pts, SAND, outward=fr.world(0, 0, -9), shader=patches(
        fr, SAND, discs=tuple((s, p, r + 0.24) for s, p, r in shape)
        + ((0.75, -0.55, 0.2), (0.8, 0.75, 0.24), (-0.85, 0.1, 0.22))))
    # Banks of wet sand and grass, then the water in one plane.
    for grow, z, colour in ((0.12, 0.012, (186, 160, 104)),
                            (0.05, 0.02, (120, 128, 66)),
                            (0.0, 0.026, (52, 112, 150))):
        for k, (s, p, r) in enumerate(shape):
            add_frustum(model, fr, s, p, r + grow, r + grow - 0.01, 0.0,
                        z + 0.0001 * k, colour, n=22,
                        top_shader=water(fr, colour) if grow == 0 else
                        speckle_shader(colour))
    # Ripples spreading from a spring in the middle.
    for k in range(3):
        r = 0.06 + 0.1 * (k + phase / OASIS_PHASES)
        fade = 1 - r / 0.4
        colour = tuple(int(a + (b - a) * fade * 0.8) for a, b in
                       zip((52, 112, 150), (196, 226, 236)))
        inner, outer = ngon(0.1, 0.05, r, 18), ngon(0.1, 0.05, r + 0.022, 18)
        for i in range(18):
            j = (i + 1) % 18
            add_face(model, [fr.world(*q, 0.0275) for q in (
                inner[i], inner[j], outer[j], outer[i])], colour,
                outward=fr.world(0.1, 0.05, -9))
    rng = random.Random(3)
    sway = 0.02 * math.sin(2 * math.pi * phase / OASIS_PHASES)
    for s, p, h, a, b in ((-0.75, -0.35, 0.95, -0.08, 0.05),
                          (-0.8, 0.0, 0.75, 0.04, -0.1),
                          (-0.6, -0.85, 0.7, -0.05, -0.1),
                          (0.35, -0.98, 0.6, 0.02, -0.12),
                          (-0.45, 1.02, 0.85, -0.04, 0.12),
                          (0.75, 0.5, 0.6, 0.1, 0.05)):
        palm(model, fr, s, p, h, lean=(a, b + sway))
    for s, p, r, h in ((0.62, -0.45, 0.13, 0.09), (0.75, -0.3, 0.08, 0.06),
                       (0.78, 0.25, 0.1, 0.07), (0.2, 0.95, 0.12, 0.08),
                       (0.35, 1.05, 0.08, 0.05), (-0.62, 0.35, 0.12, 0.1),
                       (0.85, 0.8, 0.13, 0.1), (0.7, -0.78, 0.1, 0.07)):
        rock(model, fr, s, p, r, h, (178, 150, 100), a=rng.uniform(0, 360))
    for _ in range(26):
        k = rng.randrange(4)
        a = rng.uniform(0, 2 * math.pi)
        s = shape[k][0] + (shape[k][2] + 0.05) * math.cos(a)
        p = shape[k][1] + (shape[k][2] + 0.05) * math.sin(a)
        if all(math.dist((s, p), (x, y)) > r for x, y, r in shape):
            for d in range(4):
                add_beam(model, fr.world(s, p, 0.01),
                         fr.world(s + 0.03 * math.cos(d * 1.6),
                                  p + 0.03 * math.sin(d * 1.6), 0.1), 0.009,
                         (98, 128, 54) if d % 2 else (140, 150, 70))
    return model


# --- Field radar --------------------------------------------------------------

def dish(model, fr, s, p, z, r, azimuth, tilt, colour=WHITE):
    """A parabolic dish of radius `r` centred at height `z`, looking
    `azimuth` degrees from `s` and `tilt` above the horizon."""
    f = along(fr, s, p, azimuth)
    c, d = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))

    def at(x, y, depth):
        # x across, y up the dish, depth along its axis
        return f.world(depth * c - y * d, x, z + depth * d + y * c)
    n, rings = 16, (0.0, 0.4, 0.72, 1.0)

    def shell(off):
        return [[at(r * k * math.cos(2 * math.pi * i / n),
                    r * k * math.sin(2 * math.pi * i / n),
                    0.42 * r * k * k + off) for i in range(n)] for k in rings]
    front, back = at(0, 0, 9), at(0, 0, -9)
    pts = shell(0.0)
    for skin, tone, behind in ((pts, colour, back),
                            (shell(-0.02), shade(colour, 0.72), front)):
        for k, (a, b) in enumerate(zip(skin, skin[1:])):
            for i in range(n):
                j = (i + 1) % n
                face = [a[i], a[j], b[j], b[i]] if k else [a[i], b[j], b[i]]
                add_face(model, face, tone, outward=behind)
    focus = at(0, 0, r * 0.95)
    for i in (1, 6, 11):
        add_beam(model, pts[-1][i], focus, 0.01, (150, 152, 156))
    add_beam(model, focus, at(0, 0, r * 0.8), 0.035, (120, 124, 130))


def radar():
    model = Model()
    fr = turned_frame(D11, 60)
    ground(model, yard(fr, (120, 118, 78), blotch=0.35, zones=(
        (-0.1, 0.55, -0.5, 0.5, (140, 124, 92)),)), D11)
    camo = weathered((94, 104, 62), (62, 66, 42), size=0.06, share=0.45)
    for s, p, l, w in ((-0.42, 0.2, 0.24, 0.14), (0.12, 0.52, 0.2, 0.13)):
        f = along(fr, s, p, 90 if s < 0 else 0)
        vaulted(model, f, -l, l, -w, w, 0.1, 0.13, camo, (92, 102, 60),
                wall_colour=(92, 102, 60), n=8,
                tiles=lambda *_: weathered((104, 112, 66), (62, 66, 42),
                                           size=0.06, share=0.45))
        wall_quad(model, f, (l, -0.045), (l, 0.045), 0.0, 0.13, 0.01,
                  (44, 44, 36), (-1, 0))
    # The dish on its turntable.
    s, p = 0.05, -0.1
    add_frustum(model, fr, s, p, 0.17, 0.15, 0.0, 0.05, (150, 148, 142), n=12)
    add_frustum(model, fr, s, p, 0.05, 0.04, 0.05, 0.36, (120, 126, 118), n=10)
    add_block(model, fr, s - 0.05, s + 0.05, p - 0.05, p + 0.05, 0.3, 0.42,
              (98, 104, 96))
    dish(model, fr, s, p, 0.44, 0.29, -20, 50)
    # Solar panels.
    for a, b, deg in ((0.5, -0.4, 0), (0.42, 0.18, 0), (-0.2, -0.62, 0)):
        f = along(fr, a, b, deg)
        for q in (-0.09, 0.09):
            add_beam(model, f.world(-0.06, q, 0), f.world(-0.06, q, 0.15), 0.012,
                     (120, 122, 126))
        quad = [f.world(0.09, -0.15, 0.03), f.world(0.09, 0.15, 0.03),
                f.world(-0.09, 0.15, 0.18), f.world(-0.09, -0.15, 0.18)]
        add_face(model, quad, (40, 96, 170), outward=f.world(0, 0, -1),
                 shader=windows_grid(f))
        add_face(model, quad, (90, 92, 96), outward=f.world(0, 0, 5))
    # Mast, generator, sandbags, sentry.
    lattice_tower(model, fr, -0.55, -0.32, 0.05, 0.025, 1.15, (150, 60, 50),
                  w=0.012)
    add_beam(model, fr.world(-0.55, -0.32, 1.15), fr.world(-0.55, -0.32, 1.4),
             0.01, (210, 60, 50))
    add_block(model, fr, -0.18, 0.02, 0.18, 0.3, 0.0, 0.11, (88, 98, 58))
    truck(model, fr, 0.58, 0.07, a=90, cab=(82, 92, 54),
          colour=(96, 104, 60), length=0.4)
    for k in range(7):
        add_block(model, fr, 0.68, 0.73, -0.45 + 0.08 * k - 0.036,
                  -0.45 + 0.08 * k + 0.036, 0.0, 0.05 + 0.02 * (k % 2),
                  (170, 150, 108))
    person(model, fr, 0.3, -0.35, k=2)
    person(model, fr, 0.25, 0.32, k=2)
    shrub(model, fr, -0.7, 0.1, 0.09)
    shrub(model, fr, 0.0, 0.78, 0.08)
    fir(model, fr, -0.72, -0.12, 0.32)
    return model


def windows_grid(fr):
    """Solar cells in a silver grid."""
    blue, line = np.array((36, 84, 160), float), np.array((150, 170, 200), float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        rgb = np.repeat(blue[None], len(s), 0)
        rgb[((s / 0.06) % 1.0 < 0.2) | ((p / 0.075) % 1.0 < 0.16)] = line
        return rgb, np.ones(len(s), bool)
    return shader


# --- Castles and ruins --------------------------------------------------------

def castle_ruin_small():
    """RUIN_0: a small castle, still roofed."""
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, GRASS, blotch=0.32, zones=(
        (-0.75, 0.75, -0.75, 0.75, (150, 140, 116)),),
        lines=((0.7, 0.0, 1.25, 0.0, 0.24, (150, 96, 70)),)))
    wall = masonry(fr, STONE, h=0.045, w=0.09, vary=0.4)
    o, t, h = 0.88, 0.1, 0.36
    for a in ((-o, -o + t, -o, o), (-o, o, -o, -o + t), (-o, o, o - t, o),
              (o - t, o, -o, -0.12), (o - t, o, 0.12, o)):
        add_block(model, fr, *a, 0.0, h, STONE, side_shader=wall)
    crenels(model, fr, -o, o, -o, o, h, STONE, h=0.055, t=0.04, pitch=0.12)
    # Gatehouse with two slim towers.
    add_block(model, fr, o - 0.22, o + 0.04, -0.17, 0.17, 0.0, 0.5, STONE,
              side_shader=wall)
    crenels(model, fr, o - 0.22, o + 0.04, -0.17, 0.17, 0.5, STONE, pitch=0.09)
    arch_door(model, fr, (o + 0.04, -0.09), (o + 0.04, 0.09), (-1, 0), 0.27,
              (72, 46, 32), (104, 102, 100))
    for p in (-0.2, 0.2):
        round_tower(model, fr, o + 0.02, p, 0.07, 0.56, STONE, wall=wall,
                    roof=TILES, roof_h=0.2, windows_at=(0.4,), n=12)
    steps(model, fr, o + 0.06, o + 0.3, -0.1, 0.1, 0.04, (170, 92, 70), n=3)
    for s, p, r, hh, crown in ((o, -o, 0.15, 0.6, False),
                               (o, o, 0.18, 0.62, True),
                               (-o, -o, 0.17, 0.85, True),
                               (-o, o, 0.14, 0.7, False)):
        round_tower(model, fr, s, p, r, hh, STONE, wall=wall, crown=crown,
                    roof=None if crown else TILES,
                    windows_at=(hh * 0.4, hh * 0.72))
    # Great hall and the square keep.
    side = along(fr, 0, 0, 90)
    lit = windows(fr, wall, (50, 54, 66), (188, 184, 176), t=0.17, z=0.3,
                  z0=0.1, w=0.24, h=0.5, sill=0.3)
    pitched(model, side, -0.45, 0.35, -0.22, 0.25, 0.62, 1.0, lit, TILES,
            wall_colour=STONE)
    add_block(model, fr, -0.72, -0.3, -0.2, 0.2, 0.0, 1.35, STONE,
              side_shader=lit)
    cor = 0.03
    add_block(model, fr, -0.72 - cor, -0.3 + cor, -0.2 - cor, 0.2 + cor, 1.35,
              1.42, shade(STONE, 0.9))
    pitched(model, side, -0.2, 0.2, 0.3, 0.72, 1.56, 1.88, lit, TILES, z0=1.42,
            wall_colour=STONE, over=0.05)
    round_tower(model, fr, -0.28, 0.24, 0.085, 1.4, STONE, wall=wall, roof=TILES,
                roof_h=0.3, windows_at=(0.8, 1.2), n=12)
    for k, (s, p, hh) in enumerate(((1.12, -0.55, 0.42), (1.12, -0.75, 0.5),
                                    (1.12, 0.55, 0.45), (0.5, 1.14, 0.45),
                                    (0.0, 1.13, 0.5), (0.4, -1.13, 0.42),
                                    (-0.4, -1.13, 0.5))):
        poplar(model, fr, s, p, hh)
    for s, p in ((0.55, 0.55), (0.5, -0.6), (-0.6, 0.6), (-0.6, -0.55)):
        leafy(model, fr, s, p, 0.45, seed=2)
    for p in (-0.24, 0.24):
        lantern(model, fr, 1.2, p)
    person(model, fr, 1.15, 0.05, k=1)
    return model


def castle_ruin_large():
    """RUIN_1: the shell of a large castle above its park."""
    model = Model()
    fr, hs, hp = P44
    plot_ground(model, P44, D44, yard(fr, GRASS, blotch=0.34, lines=(
        (2.7, 0.3, 1.9, -0.1, 0.26, DIRT), (1.9, -0.1, 0.9, -0.2, 0.26, DIRT)),
        zones=((-1.4, 0.9, -1.3, 1.2, (140, 132, 112)),)))
    grey, pale = (142, 136, 126), (206, 192, 180)
    rough = masonry(fr, grey, h=0.055, w=0.11, vary=0.5)
    plaster = weathered(pale, (150, 136, 122), size=0.14, share=0.4)
    rng = random.Random(21)

    def ragged(n, lo, hi):
        return [rng.uniform(lo, hi) for _ in range(n)]
    front, back = 0.85, -1.45
    # Outer shell: three storeys behind, broken down towards the front.
    walls = (((back, -1.35), (back, 1.0), 0.14, ragged(9, 1.0, 1.4)),
             ((back, -1.35), (front, -1.35), 0.14, ragged(9, 0.75, 1.4)),
             ((-0.35, -1.3), (-0.35, 0.9), 0.12, ragged(8, 0.7, 1.25)),
             ((back, 0.05), (-0.35, 0.05), 0.12, ragged(5, 0.8, 1.2)),
             ((back, 1.0), (-0.1, 1.0), 0.12, ragged(5, 0.6, 1.0)),
             ((front, -1.35), (front, -0.62), 0.14, [1.35, 0.95, 0.62]),
             ((-0.35, -0.65), (front, -0.65), 0.12, [0.9, 0.62, 0.42, 0.55]))
    for a, b, t, heights in walls:
        broken_wall(model, fr, a, b, t, heights, grey, rough)
    holes(model, fr, (back + 0.07, -1.25), (back + 0.07, 0.0), (-1, 0), 0.68, 4,
          sill=pale)
    holes(model, fr, (back + 0.07, 0.15), (back + 0.07, 0.95), (-1, 0), 0.68, 3,
          sill=pale)
    holes(model, fr, (-0.29, -1.2), (-0.29, 0.9), (-1, 0), 0.4, 6, sill=pale)
    for z, n in ((0.24, 3), (0.62, 3)):
        holes(model, fr, (front + 0.07, -1.3), (front + 0.07, -0.7), (-1, 0), z,
              2, sill=pale)
        holes(model, fr, (-1.3, -1.42), (0.7, -1.42), (0, 1), z, 6, sill=pale)
    # Fallen roof timbers inside.
    for s, p in ((-0.9, -0.9), (-0.8, -0.4), (-0.95, 0.5)):
        for k in range(3):
            add_beam(model, fr.world(s - 0.35, p + 0.12 * k, 0.75),
                     fr.world(s + 0.3, p + 0.12 * k + 0.05, 0.45 - 0.1 * k),
                     0.03, (112, 82, 58))
    # Gate wall in pale plaster between shell and bastion.
    broken_wall(model, fr, (front, -0.62), (front, 0.02), 0.12,
                [0.5, 0.56, 0.62, 0.52], pale, plaster)
    crenels(model, fr, front - 0.05, front + 0.06, -0.52, -0.08, 0.5, pale,
            pitch=0.1, h=0.09)
    arch_door(model, fr, (front + 0.06, -0.42), (front + 0.06, -0.18), (-1, 0),
              0.36, (44, 40, 40), (128, 116, 106), off=0.016)
    # The bastion, its curtain wall running back to the round tower.
    f = along(fr, 0.95, 0.35, 12)
    add_block(model, f, -0.42, 0.42, -0.3, 0.3, 0.0, 0.82, grey,
              side_shader=masonry(f, grey, h=0.055, w=0.11, vary=0.5),
              top_shader=speckle_shader((120, 112, 100)))
    for a, h in (((-0.42, 0.42, -0.3, -0.22), 1.02), ((0.34, 0.42, -0.3, 0.3),
                                                      0.96),
                 ((-0.42, -0.34, -0.3, 0.3), 1.15), ((-0.2, 0.42, 0.22, 0.3),
                                                     0.92)):
        add_block(model, f, *a, 0.82, h, grey, side_shader=rough)
    for z in (0.3, 0.62):
        holes(model, f, (0.42, -0.25), (0.42, 0.25), (-1, 0), z, 3, w=0.05,
              h=0.09, sill=pale)
    broken_wall(model, fr, (0.62, 0.62), (-0.25, 1.35), 0.14,
                [0.66, 0.7, 0.6, 0.72, 0.68], grey, rough)
    crenels(model, along(fr, 0.62, 0.62, 140), 0.05, 1.1, -0.07, 0.07, 0.62,
            grey, h=0.12, pitch=0.13)
    round_tower(model, fr, -0.45, 1.45, 0.3, 1.55, (186, 176, 160),
                wall=weathered((190, 180, 164), (132, 122, 108), size=0.1,
                               share=0.42), roof=(112, 106, 100), roof_h=0.5,
                windows_at=(0.6, 1.15), n=20)
    ring = ngon(-0.45, 1.45, 0.42, 14)
    for k, (s, p) in enumerate(ring):
        rock(model, fr, s, p, 0.1 + 0.03 * (k % 3), 0.12 + 0.05 * (k % 2),
             (110, 104, 100), a=50 * k)
    for s, p, r, h in ((1.42, 0.75, 0.16, 0.2), (1.3, 1.0, 0.2, 0.26),
                       (1.0, 1.15, 0.18, 0.2), (0.65, 1.3, 0.2, 0.24),
                       (1.15, -0.8, 0.1, 0.08), (1.3, -1.1, 0.08, 0.06),
                       (1.05, 0.0, 0.1, 0.08), (0.35, 0.2, 0.12, 0.1),
                       (0.2, -1.0, 0.13, 0.1), (0.1, 0.5, 0.1, 0.08)):
        rock(model, fr, s, p, r, h, (118, 112, 106), a=70 * s)
    # Ivy, trees, a few hikers.
    for s, p in ((0.93, -1.3), (0.93, -0.72), (0.3, -1.44), (-0.6, -1.44)):
        shrub(model, fr, s, p, 0.1, colour=(74, 116, 48))
    for k, (s, p, h) in enumerate((
            (1.75, -0.55, 0.85), (1.95, -0.2, 0.75), (2.25, 0.35, 0.8),
            (1.7, 0.55, 0.8), (-2.0, -0.6, 1.2), (-1.9, 0.3, 1.25),
            (-1.85, 1.35, 1.1), (0.55, 1.85, 1.1), (2.4, 1.0, 0.7))):
        poplar(model, fr, s, p, h, colour=(68, 128, 46))
    for k, (s, p, h) in enumerate((
            (0.4, -1.85, 0.85), (1.4, -1.8, 0.75), (-0.6, -1.85, 0.9),
            (1.4, 1.75, 0.9), (2.35, -1.6, 0.7), (-2.3, -1.6, 0.9),
            (2.3, 1.85, 0.6))):
        leafy(model, fr, s, p, h, seed=k,
              colour=(110, 146, 66) if k % 3 == 1 else (64, 104, 52))
    for s, p, h in ((-1.95, 0.85, 0.9), (0.95, 1.55, 0.55), (-1.5, -1.85, 0.9),
                    (-2.3, 1.7, 1.0), (-2.4, 0.0, 0.8)):
        fir(model, fr, s, p, h)
    for k, (s, p) in enumerate(((1.6, -0.1), (2.2, 0.0), (1.2, -0.35))):
        person(model, fr, s, p, k=k)
    bench(model, fr, 2.1, -0.75, a=0)
    return model


def castle_wings():
    """CASTLE_0: half-timbered wings and a chapel round a court."""
    model = Model()
    fr, hs, hp = P33
    plot_ground(model, P33, D33, yard(fr, GRASS, blotch=0.32, lines=(
        (1.95, 0.15, 0.9, 0.15, 0.24, DIRT),), zones=(
            (-0.6, 0.9, -0.35, 0.6, (156, 148, 130)),)))
    cream, red = (222, 190, 140), (190, 62, 62)
    lower = windows(fr, weathered(cream, (184, 146, 100), size=0.13, share=0.3),
                    (60, 64, 80), (246, 226, 190), t=0.24, z=0.34, z0=0.06,
                    w=0.26, h=0.42, sill=0.32)
    upper = windows(fr, timbered(fr, (238, 220, 184), (98, 54, 40), t=0.1,
                                 z=0.27, z0=0.74), (60, 64, 80),
                    (246, 226, 190), t=0.2, z=0.27, z0=0.74, w=0.34, h=0.46,
                    sill=0.3)

    def wing(f, s0, s1, p0, p1, ridge, *, hip=0.3):
        add_block(model, f, s0, s1, p0, p1, 0.0, 0.74, cream, side_shader=lower)
        pitched(model, f, s0 - 0.03, s1 + 0.03, p0 - 0.03, p1 + 0.03, 1.02,
                ridge, upper, red, z0=0.74, wall_colour=(238, 220, 184),
                hip=hip, over=0.05)
    side = along(fr, 0, 0, 90)

    def turret(s, p):
        add_frustum(model, fr, s, p, 0.02, 0.085, 0.66, 0.8, shade(cream, 0.8),
                    n=10)
        add_frustum(model, fr, s, p, 0.085, 0.085, 0.8, 1.16, cream, n=10,
                    side_shader=render_coat(fr, cream))
        slits(model, fr, s, p, 0.087, 0.95, n=5, w=0.028)
        add_frustum(model, fr, s, p, 0.12, 0.0, 1.16, 1.46, (96, 92, 100), n=10)
        add_spheroid(model, fr, s, p, 1.47, 0.016, (222, 190, 90), rings=3, n=6)
    # West and north wings meet in an L, a lower gallery closes the court.
    wing(fr, -1.25, 0.95, -1.15, -0.4, 1.62)
    wing(side, -0.5, 1.2, 0.5, 1.25, 1.7)
    for s, p in ((0.97, -1.17), (0.97, -0.38), (-1.27, -1.17), (-1.27, 1.22),
                 (-0.48, 1.22)):
        turret(s, p)
    pitched(model, side, -0.4, 0.75, -0.95, -0.65, 0.42, 0.6,
            windows(fr, render_coat(fr, (232, 206, 180)), (60, 64, 80), WHITE,
                    t=0.17, z=0.36, z0=0.03, w=0.42, h=0.5, sill=0.3), red,
            wall_colour=(232, 206, 180))
    arch_door(model, fr, (0.95, 0.05), (0.95, 0.27), (-1, 0), 0.34,
              (66, 42, 34), (196, 160, 130))
    # The chapel: a tall polygonal tower with a steep cap.
    pink = (226, 188, 176)
    s, p = 0.75, 0.95
    add_frustum(model, fr, s, p, 0.33, 0.32, 0.0, 1.0, pink, n=8,
                side_shader=windows(fr, weathered(pink, (190, 146, 136),
                                                  size=0.12, share=0.3),
                                    (58, 62, 84), WHITE, t=0.25, z=0.94,
                                    z0=0.05, w=0.3, h=0.5, sill=0.28))
    add_frustum(model, fr, s, p, 0.35, 0.35, 0.98, 1.02, WHITE, n=8)
    add_frustum(model, fr, s, p, 0.39, 0.06, 1.02, 1.55, red, n=8,
                side_shader=speckle_shader(red))
    add_frustum(model, fr, s, p, 0.065, 0.065, 1.53, 1.68, (110, 100, 104), n=8)
    add_frustum(model, fr, s, p, 0.09, 0.0, 1.68, 1.88, (96, 92, 100), n=8)
    for q in (-0.75, 0.55):
        stack(model, fr, -0.75, q, 1.4, 1.82, colour=cream)
    for q in (-0.05, -0.65):
        dormer(model, fr, q + 0.1, -0.37, 1.1, 90, (238, 220, 184), red, w=0.12,
               h=0.13)
    # Birches: white stems under loose crowns.
    rng = random.Random(6)
    for k, (a, b, h) in enumerate((
            (1.4, -1.25, 0.8), (1.6, -0.85, 0.75), (1.35, -0.55, 0.7),
            (1.7, 0.6, 0.75), (1.45, 0.95, 0.7), (1.3, 1.5, 0.8),
            (0.3, 1.5, 0.9), (-0.9, 1.52, 1.0), (-1.75, 0.6, 1.0),
            (-1.75, -0.6, 1.0), (-0.3, -1.52, 0.9), (0.6, -1.5, 0.85),
            (1.8, 1.35, 0.7), (1.8, -1.5, 0.75))):
        add_beam(model, fr.world(a, b, 0), fr.world(a, b, h * 0.6), 0.03,
                 (226, 224, 216))
        for d in range(5):
            t = 2 * math.pi * d / 5 + k
            c = rng.choice(((112, 160, 66), (96, 146, 60), (130, 172, 80)))
            add_spheroid(model, fr, a + 0.09 * math.cos(t), b + 0.09 *
                         math.sin(t), h * rng.uniform(0.5, 0.85), h * 0.17, c,
                         rise=1.25, rings=5, n=8, shader=foliage(c))
    for k, (a, b) in enumerate(((1.2, 0.12), (1.5, 0.2), (0.2, 0.1))):
        person(model, fr, a, b, k=k)
    lantern(model, fr, 1.1, 0.33)
    return model


# --- Manor --------------------------------------------------------------------

def manor():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, GRASS, blotch=0.26, lines=(
        (1.25, 0.0, 0.5, 0.0, 0.2, PAVING), (0.62, -0.85, 0.62, 0.9, 0.13,
                                             PAVING))))
    brick, red = (206, 142, 118), (176, 72, 64)
    lit = windows(fr, masonry(fr, brick, vary=0.2), PANES, (244, 236, 220),
                  t=0.18, z=0.27, z0=0.03, w=0.42, h=0.5, sill=0.3)
    side = along(fr, 0, 0, 90)
    kw = dict(wall_colour=brick, over=0.05)
    pitched(model, side, -0.95, 0.95, -0.4, 0.25, 0.6, 1.0, lit, red, **kw)
    pitched(model, fr, -0.95, 0.52, -0.95, -0.42, 0.6, 0.94, lit, red, **kw)
    pitched(model, fr, -0.75, 0.5, 0.45, 0.95, 0.6, 0.94, lit, red, **kw)
    for p in (-0.2, 0.0, 0.2):
        dormer(model, fr, 0.38, p * 1.05, 0.62, 0, brick, red, w=0.1, h=0.12)
    for s in (-0.7, -0.35, 0.1):
        dormer(model, fr, s, -0.91, 0.62, -90, brick, red, w=0.1, h=0.12)
        dormer(model, fr, s, 0.91, 0.62, 90, brick, red, w=0.1, h=0.12)
    for s, p, h in ((0.0, -0.32, 1.22), (-0.15, 0.32, 1.26), (-0.7, -0.68, 1.14),
                    (0.25, 0.7, 1.12), (-0.6, 0.7, 1.12)):
        stack(model, fr, s, p, 0.75, h, w=0.07, colour=(178, 96, 78), pots=3)
    # A round bay with a balcony, the porch, a terrace.
    add_frustum(model, fr, 0.54, -0.68, 0.17, 0.17, 0.0, 0.32, brick, n=14,
                side_shader=windows(fr, masonry(fr, brick), PANES,
                                    (244, 236, 220), t=0.1, z=0.3, w=0.5,
                                    h=0.5, sill=0.3))
    add_frustum(model, fr, 0.54, -0.68, 0.19, 0.19, 0.32, 0.36, WHITE, n=14)
    colonnade(model, fr, 0.62, -0.14, 0.14, 3, 0.03, 0.27, r=0.016)
    add_block(model, fr, 0.38, 0.65, -0.18, 0.18, 0.0, 0.03, WHITE)
    add_block(model, fr, 0.38, 0.66, -0.19, 0.19, 0.27, 0.31, WHITE)
    arch_door(model, fr, (0.4, -0.05), (0.4, 0.05), (-1, 0), 0.22, (78, 48, 34),
              WHITE)
    for k, p in enumerate((-0.42, 0.42)):
        bed(model, fr, 0.8, 1.05, p - 0.2, p + 0.2, (214, 70, 80),
            (240, 220, 230))
    for k, (s, p, h) in enumerate((
            (1.08, -0.98, 0.5), (1.0, -0.78, 0.36), (-0.4, -1.13, 0.6),
            (0.0, -1.14, 0.55), (0.35, -1.13, 0.5), (1.1, 0.85, 0.42),
            (1.1, 0.15, 0.24), (1.1, -0.15, 0.24))):
        poplar(model, fr, s, p, h, colour=(64, 112, 52))
    leafy(model, fr, -1.05, 1.1, 0.6, seed=3)
    leafy(model, fr, -1.1, -1.1, 0.62, seed=4)
    for s, p in ((0.6, 0.65), (0.6, 0.82), (0.62, -0.42), (0.8, 1.1)):
        shrub(model, fr, s, p, 0.07)
    for p in (-0.15, 0.15):
        lantern(model, fr, 1.2, p)
    person(model, fr, 0.95, 0.02, k=3)
    return model


# --- Western fort -------------------------------------------------------------

def palisade(model, fr, a, b, h, rng, *, w=0.042):
    n = max(1, round(math.dist(a, b) / w))
    deg = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    f = along(fr, *a, deg)
    step = math.dist(a, b) / n
    for k in range(n):
        q = h * rng.uniform(0.92, 1.06)
        c = shade((124, 86, 62), rng.uniform(0.78, 1.15))
        box = rect(step * k, step * (k + 0.94), -0.02, 0.02)
        mid = step * (k + 0.47)
        ring_solid(model, f, box, 0.0, box, q, c)
        ring_solid(model, f, box, q, rect(mid - 0.004, mid + 0.004, -0.004,
                                          0.004), q + 0.035, shade(c, 1.15))
    for z in (h * 0.3, h * 0.75):
        add_beam(model, f.world(0, -0.028, z), f.world(step * n, -0.028, z),
                 0.018, (92, 62, 44))


def horse(model, fr, s, p, a, colour):
    f = along(fr, s, p, a)
    add_block(model, f, -0.05, 0.045, -0.017, 0.017, 0.05, 0.088, colour)
    for d in (-0.042, 0.036):
        for q in (-0.011, 0.011):
            add_block(model, f, d - 0.006, d + 0.006, q - 0.005, q + 0.005, 0.0,
                      0.05, shade(colour, 0.75))
    add_beam(model, f.world(0.038, 0, 0.08), f.world(0.07, 0, 0.13), 0.022,
             colour)
    add_beam(model, f.world(0.066, 0, 0.128), f.world(0.095, 0, 0.115), 0.016,
             colour)
    add_beam(model, f.world(-0.05, 0, 0.08), f.world(-0.065, 0, 0.035), 0.009,
             shade(colour, 0.5))


def fort():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, (168, 146, 104), blotch=0.3, discs=(
        (0.95, 0.95, 0.35, (122, 134, 66)), (-1.0, -0.9, 0.35, (122, 134, 66)))))
    rng = random.Random(2)
    o, h = 1.17, 0.34
    gate = 0.2
    for a, b in (((-o, -o), (-o, o)), ((-o, o), (o, o)), ((o, -o), (-o, -o)),
                 ((o, o), (o, gate)), ((o, -gate), (o, -o))):
        palisade(model, fr, a, b, h, rng)
    # Gate posts with the sign, look-outs in two corners.
    for q in (-gate, gate):
        add_beam(model, fr.world(o, q, 0), fr.world(o, q, 0.56), 0.05,
                 (110, 76, 52))
    wall_sign(model, fr, "FORT FUN", (0.0, o), "p", 1, 0.42, dot=0.0088,
              ink=(250, 220, 130), board=(120, 50, 36), pad=1)
    add_beam(model, fr.world(o, -gate, 0.55), fr.world(o, gate, 0.55), 0.035,
             (110, 76, 52))
    for s, p in ((0.98, -0.98), (-0.98, 0.98)):
        for a in (-0.12, 0.12):
            for b in (-0.12, 0.12):
                add_beam(model, fr.world(s + a, p + b, 0),
                         fr.world(s + a, p + b, 0.72), 0.026, (116, 80, 56))
        add_block(model, fr, s - 0.15, s + 0.15, p - 0.15, p + 0.15, 0.42, 0.45,
                  (140, 100, 70))
        for a, b, c, d in ((-0.15, -0.15, -0.15, 0.15), (-0.15, 0.15, 0.15, 0.15),
                           (0.15, 0.15, 0.15, -0.15), (0.15, -0.15, -0.15, -0.15)):
            add_beam(model, fr.world(s + a, p + b, 0.54),
                     fr.world(s + c, p + d, 0.54), 0.016, (140, 100, 70))
        add_frustum(model, fr, s, p, 0.24, 0.02, 0.72, 0.86, (98, 78, 66), n=4,
                    side_shader=speckle_shader((98, 78, 66)))
    side = along(fr, 0, 0, 90)

    def house(f, s0, s1, p0, p1, eave, ridge, colour, roof, *, front=0.0):
        """A plank house whose false front, `front` higher than the
        ridge, stands at `s1`."""
        wall = windows(f, sheeting(f, colour, pitch=0.035, depth=0.2), PANES,
                       WHITE, t=0.17, z=0.27, z0=0.02, w=0.4, h=0.46, sill=0.32)
        pitched(model, f, s0, s1, p0, p1, eave, ridge, wall, roof,
                wall_colour=colour)
        if front:
            add_block(model, f, s1, s1 + 0.025, p0 - 0.03, p1 + 0.03, 0.0,
                      ridge + front, colour, side_shader=wall)
            add_block(model, f, s1 - 0.01, s1 + 0.045, p0 - 0.045, p1 + 0.045,
                      ridge + front, ridge + front + 0.03, shade(colour, 1.2))
        add_block(model, f, s1 + 0.02, s1 + 0.2, p0, p1, 0.0, 0.03,
                  (138, 100, 70))
        add_block(model, f, s1 + 0.02, s1 + 0.2, p0, p1, 0.24, 0.26, roof)
        for q in (p0 + 0.015, (p0 + p1) / 2, p1 - 0.015):
            add_beam(model, f.world(s1 + 0.185, q, 0.03),
                     f.world(s1 + 0.185, q, 0.24), 0.016, (110, 78, 56))
        wall_quad(model, f, (s1 + 0.025, (p0 + p1) / 2 - 0.045),
                  (s1 + 0.025, (p0 + p1) / 2 + 0.045), 0.03, 0.2, 0.012,
                  (92, 54, 36), (-1, 0))
    slate, wood_ = (104, 106, 114), (190, 146, 96)
    house(fr, -1.05, -0.5, -0.95, -0.45, 0.34, 0.48, wood_, slate, front=0.06)
    house(fr, -1.05, -0.45, -0.32, 0.12, 0.5, 0.64, (206, 160, 104),
          (150, 104, 78), front=0.08)
    house(fr, -1.05, -0.42, 0.24, 0.72, 0.5, 0.72, (96, 188, 178), (142, 72, 52),
          front=0.05)
    back = along(fr, 0, 0, -90)
    house(back, -1.02, -0.55, 0.05, 0.42, 0.3, 0.46, (150, 128, 108), slate)
    house(back, -1.02, -0.55, -0.42, -0.02, 0.3, 0.46, (150, 128, 108), slate)
    house(side, -1.02, -0.62, -0.62, -0.2, 0.3, 0.44, (170, 120, 80),
          (120, 84, 66), front=0.05)
    wall_sign(model, fr, "SALOON", (0.48, -0.395), "p", 1, 0.6, dot=0.0088,
              ink=(140, 40, 32), board=(244, 226, 180), pad=1)
    # Stage coach, horses, trough, corral.
    f = along(fr, 0.35, 0.02, 75)
    add_block(model, f, -0.08, 0.08, -0.045, 0.045, 0.05, 0.15, (170, 50, 40),
              side_shader=windows(f, render_coat(f, (170, 50, 40)), PANES,
                                  (240, 200, 90), t=0.08, z=0.1, z0=0.05,
                                  w=0.5, h=0.4, sill=0.42))
    for d in (-0.07, 0.07):
        for q in (-0.052, 0.052):
            add_block(model, f, d - 0.028, d + 0.028, q - 0.005, q + 0.005, 0.0,
                      0.056, (220, 180, 90))
    for k, (s, p, a, c) in enumerate((
            (0.4, 0.23, 75, (120, 78, 50)), (0.34, 0.24, 75, (90, 60, 44)),
            (-0.1, -0.7, 10, (150, 104, 66)), (-0.12, -0.6, 10, (80, 58, 46)),
            (0.7, -0.45, 60, (226, 218, 204)))):
        horse(model, fr, s, p, a, c)
    add_block(model, fr, 0.0, 0.04, -0.78, -0.5, 0.0, 0.05, (80, 120, 150),
              side_color=(120, 84, 58))
    for k, (s, p) in enumerate(((0.1, 0.45), (0.6, 0.1), (-0.25, -0.1),
                                (-0.22, 0.5), (0.8, -0.1), (0.98, -0.98))):
        person(model, fr, s, p, k=k, z=0.45 if k == 5 else 0.0)
    for s, p, r in ((0.95, 0.45, 0.05), (0.88, -0.6, 0.05)):
        add_frustum(model, fr, s, p, r * 0.85, r, 0.0, 0.05, (140, 94, 58), n=10)
        add_frustum(model, fr, s, p, r, r * 0.85, 0.05, 0.1, (140, 94, 58), n=10)
    shrub(model, fr, 1.02, 0.98, 0.08)
    shrub(model, fr, 0.85, 1.06, 0.06)
    return model


# --- Rocket pad ---------------------------------------------------------------

def rocket_pad():
    model = Model()
    fr, hs, hp = P33
    concrete = (142, 106, 84)
    plot_ground(model, P33, D33, yard(fr, (120, 130, 74), blotch=0.3, zones=(
        (-0.8, 0.75, -0.8, 0.75, (168, 160, 144)),), lines=(
            (1.95, 0.6, 1.1, 0.9, 0.2, DIRT), (1.1, 0.9, 0.2, 1.2, 0.2, DIRT),
            (0.2, 1.2, -1.1, 1.1, 0.2, DIRT), (-1.1, 1.1, -1.4, 0.0, 0.2, DIRT),
            (-1.4, 0.0, -1.1, -1.2, 0.2, DIRT),
            (-1.1, -1.2, 0.6, -1.25, 0.2, DIRT),
            (0.6, -1.25, 1.95, 0.6, 0.2, DIRT))))
    ring_solid(model, fr, rect(-0.7, 0.65, -0.7, 0.65), 0.0,
               rect(-0.6, 0.55, -0.6, 0.55), 0.1, concrete,
               side_shader=masonry(fr, concrete),
               top_shader=weathered(concrete, (78, 56, 46), size=0.18, share=0.4))
    for a in (-0.55, 0.0, 0.5):
        for b in (-0.55, 0.5):
            add_spheroid(model, fr, a, b, 0.12, 0.02, (250, 226, 150), rings=3,
                         n=6)
    # The rocket: finned grey booster, blue stage, red bands, white nose.
    s, p, z = 0.1, -0.15, 0.2
    blue, grey = (34, 70, 200), (176, 182, 190)
    for k in range(4):
        a = math.pi / 4 + math.pi / 2 * k
        add_beam(model, fr.world(s + 0.2 * math.cos(a), p + 0.2 * math.sin(a),
                                 0.1),
                 fr.world(s + 0.11 * math.cos(a), p + 0.11 * math.sin(a), 0.32),
                 0.035, (90, 94, 100))
        b = (s + 0.12 * math.cos(a), p + 0.12 * math.sin(a))
        add_frustum(model, fr, *b, 0.075, 0.055, z, z + 0.5, grey, n=10,
                    material=METAL)
        add_frustum(model, fr, *b, 0.055, 0.0, z + 0.5, z + 0.68, WHITE, n=10)
    prof = ((0.13, 0.0, grey), (0.13, 0.42, (206, 210, 216)), (0.13, 0.5, blue),
            (0.13, 1.6, (200, 40, 40)), (0.13, 1.68, WHITE), (0.13, 1.74, blue),
            (0.13, 1.86, WHITE), (0.1, 1.98, WHITE), (0.1, 2.1, (196, 200, 206)),
            (0.055, 2.3, (196, 200, 206)), (0.02, 2.4, (200, 40, 40)),
            (0.008, 2.62, None))
    for (r0, a, c), (r1, b, _) in zip(prof, prof[1:]):
        add_frustum(model, fr, s, p, r0, r1, z + a, z + b, c, n=16,
                    material=METAL)
    for k, ch in enumerate("ICARUS"):
        f = along(fr, s, p, 0)
        wall_sign(model, f, ch, (0.0, 0.128), "p", 1, z + 1.42 - 0.12 * k,
                  dot=0.0125, ink=WHITE, board=blue, pad=0)
    # The gantry: a red lattice mast with a raking brace behind it.
    red = (190, 30, 34)
    gs, gp, w, top = -0.02, 0.28, 0.13, 3.0
    leg = [(-w, -w), (w, -w), (w, w), (-w, w)]
    n = 15
    for a, b in leg:
        add_beam(model, fr.world(gs + a, gp + b, 0.1),
                 fr.world(gs + a, gp + b, top), 0.026, red)
    for k in range(n):
        z0, z1 = 0.1 + (top - 0.1) * k / n, 0.1 + (top - 0.1) * (k + 1) / n
        for i in range(4):
            a, b = leg[i], leg[(i + 1) % 4]
            add_beam(model, fr.world(gs + a[0], gp + a[1], z1),
                     fr.world(gs + b[0], gp + b[1], z1), 0.015, red)
            x, y = (a, b) if (k + i) % 2 else (b, a)
            add_beam(model, fr.world(gs + x[0], gp + x[1], z0),
                     fr.world(gs + y[0], gp + y[1], z1), 0.012, red)
        if k % 3 == 2:
            add_block(model, fr, gs - w, gs + w, gp - w, gp + w, z1 - 0.012, z1,
                      (150, 26, 30))
    for a in (-w, w):
        prev = None
        for k in range(9):
            t = k / 8
            zz = 0.1 + 1.75 * t
            q = gp + w + 0.62 * (1 - t) ** 1.7
            pt = fr.world(gs + a, q, zz)
            if k < 8:
                add_beam(model, pt, fr.world(gs + a, gp + w, zz), 0.013, red)
            if prev:
                add_beam(model, prev, pt, 0.026, red)
                add_beam(model, prev, fr.world(gs + a, gp + w, zz), 0.011, red)
            prev = pt
    for k in range(0, 9, 2):
        t = k / 8
        q = gp + w + 0.62 * (1 - t) ** 1.7
        add_beam(model, fr.world(gs - w, q, 0.1 + 1.75 * t),
                 fr.world(gs + w, q, 0.1 + 1.75 * t), 0.014, red)
    for zz in (0.95, 1.75, 2.35):
        add_block(model, fr, gs - 0.04, gs + 0.04, p + 0.12, gp - w, zz,
                  zz + 0.035, (206, 60, 56))
    add_beam(model, fr.world(gs, gp, top), fr.world(gs, gp, top + 0.3), 0.016,
             (210, 180, 80))
    for k in range(4):
        a = math.pi / 2 * k
        add_beam(model, fr.world(gs, gp, top + 0.2),
                 fr.world(gs + 0.08 * math.cos(a), gp + 0.08 * math.sin(a),
                          top + 0.2), 0.014, (210, 180, 80))
    # Fuel tanks, transporter, tankers, police, the white fence.
    add_block(model, fr, 0.62, 0.85, 0.62, 0.9, 0.0, 0.18, (70, 120, 130))
    truck(model, fr, -1.1, 0.75, a=60, cab=(90, 120, 170), load="tank",
          colour=(130, 160, 200))
    truck(model, fr, -0.2, 1.25, a=95, cab=(90, 120, 170), load="tank",
          colour=(130, 160, 200))
    truck(model, fr, -0.8, -1.2, a=20, cab=(206, 140, 50), load="flat",
          colour=(206, 140, 50), length=0.7)
    for a, b, d in ((1.4, -0.9, 60), (1.55, 0.35, 70)):
        motorcar(model, fr, a, b, WHITE, a=d)
        f = along(fr, a, b, d)
        add_block(model, f, -0.01, 0.01, -0.03, 0.03, 0.085, 0.1, (60, 90, 230))
    e, g = 0.05, 0.3
    c = [(hs - e, 0.6 - g), (hs - e, -hp + e), (-hs + e, -hp + e),
         (-hs + e, hp - e), (hs - e, hp - e), (hs - e, 0.6 + g)]
    c = [fr.world(a, b, 0)[:2] for a, b in c]
    for a, b in zip(c, c[1:]):
        netting(model, a, b, 0.24, (222, 224, 226), posts=0.2)
    for a, b in ((0.3, -1), (0.9, 1)):
        add_frustum(model, fr, hs - 0.06, a, 0.02, 0.02, 0.0, 0.2, WHITE, n=6)
        wall_quad(model, fr, (hs - 0.04, a - 0.045), (hs - 0.04, a + 0.045),
                  0.14, 0.23, 0.01, (206, 40, 40), (-1, 0))
        wall_quad(model, fr, (hs - 0.04, a - 0.03), (hs - 0.04, a + 0.03),
                  0.176, 0.194, 0.014, WHITE, (-1, 0))
    for k, (a, b) in enumerate(((0.7, -0.3), (0.75, 0.1), (1.2, 0.6))):
        person(model, fr, a, b, k=k)
    for a, b in ((0.9, -0.95), (0.9, 1.3), (-0.95, -0.9)):
        street_lamp(model, fr, a, b, 0.6, a=180 if a > 0 else 0)
    return model


# --- Tower of rock ------------------------------------------------------------

def rock_tower():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, (112, 122, 58), blotch=0.35, discs=(
        (-0.1, 0.0, 0.95, (150, 104, 62)),)))
    rng = random.Random(17)
    n = 56
    # Each column of basalt keeps its own depth and tone all the way up.
    depth = [rng.uniform(-0.035, 0.035) + (0.02 if k % 2 else -0.02)
             for k in range(n)]
    tone = [rng.uniform(0.78, 1.12) for _ in range(n)]
    ragged = [rng.uniform(-0.05, 0.05) for _ in range(n)]
    prof = [(0.0, 0.98, 0.3), (0.16, 0.8, 0.5), (0.34, 0.64, 0.9),
            (0.6, 0.53, 1.0), (1.0, 0.46, 1.0), (1.42, 0.4, 0.9),
            (1.5, 0.36, 0.6)]
    cs, cp = -0.12, 0.0

    def at(k, z, r, m):
        a = 2 * math.pi * k / n
        q = r * (1 + 0.07 * math.sin(3 * a + 1)) + depth[k % n] * m
        zz = z + (ragged[k % n] if 0 < z < 0.5 else ragged[k % n] * 0.4
                  if z else 0)
        return fr.world(cs + q * math.cos(a), cp + 0.94 * q * math.sin(a), zz)
    for i, ((z0, r0, m0), (z1, r1, m1)) in enumerate(zip(prof, prof[1:])):
        for k in range(n):
            a = [at(k, z0, r0, m0), at(k + 1, z0, r0, m0),
                 at(k + 1, z1, r1, m1), at(k, z1, r1, m1)]
            base = (148, 104, 66) if i < 2 else (196, 122, 66)
            c = shade(base, tone[k] * (0.92 + 0.05 * i))
            add_face(model, a, c, outward=fr.world(cs, cp, z0 + 0.05),
                     shader=speckle_shader(c))
    top = [at(k, 1.5, 0.36, 0.6) for k in range(n)]
    mid = fr.world(cs, cp, 1.55)
    for k in range(n):
        add_face(model, [top[k], top[(k + 1) % n], mid], (172, 132, 78),
                 outward=fr.world(cs, cp, 0), shader=speckle_shader(
                     (172, 132, 78)))
    for k in range(30):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.92, 1.1)
        s, p = cs + r * math.cos(a), cp + r * math.sin(a)
        if abs(s) < 1.15 and abs(p) < 1.15:
            rock(model, fr, s, p, rng.uniform(0.04, 0.09),
                 rng.uniform(0.04, 0.09), (160, 112, 70), a=rng.uniform(0, 90))
    wood(model, fr, rng, 34, (-1.17, 1.17, -1.17, 1.17),
         lambda s, p: math.dist((s, p), (cs, cp)) > 0.93, h=(0.32, 0.62),
         gap=0.15)
    # Pines on the scree.
    for a in (0.4, 1.3, 5.3, 6.0, 2.6, 4.0):
        fir(model, fr, cs + 0.82 * math.cos(a), cp + 0.78 * math.sin(a), 0.46)
    return model


SITES = {
    "Cross_Country_skiing_resort": Site(
        "landscape/cross_country_skiing_resort", D45, ski_resort, P45,
        winter=True),
    "Percival_Maya_Temple": Site("landscape/percival_maya_temple", D33,
                                 maya_temple, P33),
    "MT_HOTEL_0": Site("landscape/mt_hotel_0", D22, hotel, P22),
    "sh_oasis_seasons": Site("landscape/sh_oasis_seasons", D22, oasis, P22,
                             winter=True, phases=OASIS_PHASES, frame_ms=160),
    "MILITARY_RADAR": Site("landscape/no-winter/military_radar", D11, radar),
    "RUIN_0": Site("landscape/no-winter/ruin_0", D22, castle_ruin_small, P22),
    "RUIN_1": Site("landscape/no-winter/ruin_1", D44, castle_ruin_large, P44),
    "MANOR_0": Site("landscape/no-winter/manor_0", D22, manor, P22),
    "FORT_FUN": Site("landscape/no-winter/fort_fun", D22, fort, P22),
    "rmax_icarus": Site("landscape/no-winter/rmax_icarus", D33, rocket_pad, P33),
    "CASTLE_0": Site("landscape/no-winter/castle_0", D33, castle_wings, P33),
    "ROCK_0": Site("landscape/no-winter/rock_0", D22, rock_tower, P22),
}


if __name__ == "__main__":
    main(SITES, SPECIAL_DIR)
