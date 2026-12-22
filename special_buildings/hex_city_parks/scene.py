"""3D models of pak128's parks, sports grounds and fairs for the hex
grid: the French garden, Little Central Park, the pond park, the tennis
courts, two stadiums, the market place, the circus, the big wheel and
the greenhouse.

Each stands on its plot (`props.PLOTS`), `s` towards its front; the
greenhouse and the wheel cover their whole tiles.

    python3 -m special_buildings.hex_city_parks.scene [NAME...]
    python3 -m special_buildings.hex_city_parks.scene --preview out.png
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from tools.threed.building_kit import (
    add_beam, ground, plot_corners, wall_quad)
from tools.threed.factory_kit import fence_round
from tools.threed.props import (
    along, bench, fir, flag, hedge, lantern, leafy, motorcar, person, pitched,
    plot_ground, plot_of, poplar, rect, shade, shrub, street_lamp, truck,
    turned_frame, wall_sign)
from tools.threed.render import GLASS, METAL, Model
from tools.threed.sights import (
    bed, dormer, fountain, glass_house, netting, parasol, picnic, rock,
    round_tower, stack, stall)
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_spheroid, ngon)
from tools.threed.textures import (
    masonry, render_coat, stripes, timbered, water, windows, yard)

SPECIAL_DIR = Path(__file__).resolve().parent.parent

GRASS = (92, 134, 56)
GRAVEL = (212, 198, 158)
COBBLE = (160, 156, 146)
ASPHALT = (90, 90, 94)
PANES = (62, 80, 108)
WHITE = (234, 232, 226)
POND = (70, 112, 152)
STONE = (190, 184, 170)
BLOOMS = (((206, 54, 60), (236, 120, 130)), ((240, 206, 70), (246, 240, 210)),
          ((236, 232, 240), (180, 120, 200)), ((220, 110, 50), (240, 200, 80)))


def box_wall(model, fr, hs, hp, h, colour, shader, *, t=0.045, gates=()):
    """A wall just inside the plot; `gates` are `(side, centre, width)`
    openings, `side` one of `+s -s +p -p`."""
    for side in ("+s", "-s", "+p", "-p"):
        on_s = side[1] == "p"
        half = hs if on_s else hp
        cuts = sorted((c - w / 2, c + w / 2) for sd, c, w in gates
                      if sd == side)
        edges = [-half] + [x for c in cuts for x in c] + [half]
        q = (hp if on_s else hs) - 0.02
        q0, q1 = (q - t, q) if side[0] == "+" else (-q, -q + t)
        for a, b in zip(edges[::2], edges[1::2]):
            r = (a, b, q0, q1) if on_s else (q0, q1, a, b)
            add_block(model, fr, *r, 0.0, h, colour, side_shader=shader)


def pool(model, fr, discs, colour=POND, rim=(150, 140, 112)):
    """Water in overlapping discs `(s, p, r)` inside one bank."""
    for k, (s, p, r) in enumerate(discs):
        add_frustum(model, fr, s, p, r + 0.05, r + 0.05, 0.0,
                    0.006 + 0.0002 * k, rim, n=18)
    for k, (s, p, r) in enumerate(discs):
        add_frustum(model, fr, s, p, r, r, 0.004, 0.012 + 0.0002 * k, colour,
                    n=18, top_shader=water(fr, colour))


# --- French garden ------------------------------------------------------------

D22 = (2, 2)
P22 = plot_of(D22)


def french_garden():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, GRAVEL, blotch=0.1))
    # Four corner quarters of an L round a round square, a rosette of
    # four beds in the middle.
    for a in (1, -1):
        for b in (1, -1):
            k = (a > 0) * 2 + (b > 0)

            def q(x0, x1, y0, y1, bloom):
                bed(model, fr, min(a * x0, a * x1), max(a * x0, a * x1),
                    min(b * y0, b * y1), max(b * y0, b * y1), *bloom)
            q(0.78, 1.2, 0.78, 1.2, BLOOMS[k])
            q(0.78, 1.2, 0.3, 0.7, BLOOMS[2])
            q(0.3, 0.7, 0.78, 1.2, BLOOMS[2])
            q(0.07, 0.42, 0.07, 0.42, BLOOMS[0 if a * b > 0 else 1])
            for x, y in ((0.99, 0.5), (0.5, 0.99)):
                poplar(model, fr, a * x, b * y, 0.42, colour=(54, 100, 48))
            bench(model, fr, a * 0.6, b * 0.6, a=45 if a * b > 0 else -45,
                  colour=(96, 70, 48))
            lantern(model, fr, a * 0.5, b * 0.7)
    for s, p in ((0.95, 0), (-0.95, 0), (0, 0.95), (0, -0.95)):
        fountain(model, fr, s, p, 0.15)
    for k, (s, p) in enumerate(((0.55, 0.1), (0.62, -0.12), (-0.55, 0.1),
                                (0.1, 0.6), (-0.1, -0.62), (0.03, 0.02))):
        person(model, fr, s, p, k=k)
    return model


# --- Little Central Park ------------------------------------------------------

D26 = (2, 6)
P26 = plot_of(D26)


def central_park():
    model = Model()
    fr, hs, hp = P26
    path = (214, 200, 160)
    walks = [(0.95, -4.7, 0.95, -3.6), (0.95, -3.6, -0.2, -2.9),
             (-0.2, -2.9, -0.95, -1.9), (-0.95, -1.9, -0.95, 1.8),
             (-0.95, 1.8, -0.1, 2.6), (-0.1, 2.6, 0.9, 3.3),
             (0.9, 3.3, 0.9, 4.7), (-0.2, -2.9, 0.95, -2.2),
             (0.95, -2.2, 0.95, 1.7), (0.95, 1.7, -0.1, 2.6),
             (-0.95, -4.0, 0.95, -3.6), (-0.95, -4.7, -0.95, -4.0),
             (-0.1, 2.6, -0.95, 3.6), (-0.95, 3.6, -0.95, 4.7),
             (-1.2, 0.1, -0.95, 0.1), (0.95, -0.9, 1.2, -0.9),
             (-0.95, 3.6, 0.9, 3.9)]
    lines = [(a, b, c, d, 0.17, path) for a, b, c, d in walks]
    plot_ground(model, P26, D26, yard(fr, GRASS, lines=lines, blotch=0.24))
    box_wall(model, fr, hs, hp, 0.1, STONE,
             masonry(fr, STONE, h=0.035, w=0.08),
             gates=(("+s", -0.9, 0.25), ("+s", 3.0, 0.25),
                    ("-s", 0.1, 0.25), ("+p", 0.9, 0.22), ("-p", 0.95, 0.22),
                    ("-p", -0.95, 0.22), ("+p", -0.95, 0.22)))
    lake = [(-0.1, 0.1, 0.52), (0.1, 0.75, 0.46), (-0.2, 1.2, 0.36),
            (0.1, -0.55, 0.36), (0.0, -1.15, 0.28)]
    pool(model, fr, lake)
    small = [(0.0, -4.3, 0.2), (0.12, 4.35, 0.2)]
    pool(model, fr, small)
    # A footbridge over the neck of the lake.
    for k in range(9):
        t = (k - 4) / 4
        add_block(model, fr, t * 0.4 - 0.05, t * 0.4 + 0.05, -0.92, -0.78,
                  0.02 + 0.09 * (1 - t * t), 0.05 + 0.09 * (1 - t * t),
                  (150, 104, 66))
    for q in (-0.92, -0.78):
        for k in range(8):
            a, b = (k - 4) / 4, (k - 3) / 4
            add_beam(model, fr.world(a * 0.44, q, 0.11 + 0.09 * (1 - a * a)),
                     fr.world(b * 0.44, q, 0.11 + 0.09 * (1 - b * b)), 0.014,
                     (110, 74, 48))
    # Boathouse and pavilion.
    pitched(model, fr, -0.85, -0.55, -3.55, -3.2, 0.16, 0.28,
            render_coat(fr, (206, 170, 150)), (150, 84, 70),
            wall_colour=(206, 170, 150))
    add_frustum(model, fr, 0.4, 3.0, 0.2, 0.2, 0.0, 0.03, STONE, n=8)
    for s, p in ngon(0.4, 3.0, 0.17, 8):
        add_beam(model, fr.world(s, p, 0.03), fr.world(s, p, 0.2), 0.018, WHITE)
    add_frustum(model, fr, 0.4, 3.0, 0.24, 0.02, 0.2, 0.34, (86, 140, 118), n=8)
    for s, p, a in ((0.45, -1.8, 20), (-0.6, 1.9, 70), (0.55, 2.4, 0),
                    (-0.5, -4.35, 40), (0.6, 4.35, 90)):
        picnic(model, fr, s, p, a=a)

    def seg(s, p, w):
        a, b, c, d = w
        n = (c - a) ** 2 + (d - b) ** 2
        t = min(1, max(0, ((s - a) * (c - a) + (p - b) * (d - b)) / n))
        return math.dist((s, p), (a + t * (c - a), b + t * (d - b)))
    taken = [(-0.7, -3.38), (0.4, 3.0), (0.45, -1.8), (-0.6, 1.9), (0.55, 2.4),
             (-0.5, -4.35), (0.6, 4.35)]

    def keep(s, p):
        return (all(math.dist((s, p), (a, b)) > r + 0.14
                    for a, b, r in lake + small)
                and all(seg(s, p, w) > 0.17 for w in walks)
                and all(math.dist((s, p), q) > 0.32 for q in taken))
    rng = random.Random(7)
    put = []
    for _ in range(4000):
        if len(put) == 58:
            break
        s, p = rng.uniform(-1.1, 1.1), rng.uniform(-4.6, 4.6)
        if keep(s, p) and all(math.dist((s, p), q) > 0.27 for q in put):
            put.append((s, p))
            k = rng.random()
            if k < 0.55:
                leafy(model, fr, s, p, rng.uniform(0.45, 0.72), seed=len(put))
            elif k < 0.75:
                poplar(model, fr, s, p, rng.uniform(0.6, 0.8))
            elif k < 0.9:
                fir(model, fr, s, p, rng.uniform(0.55, 0.8))
            else:
                shrub(model, fr, s, p, 0.1)
    for k, (s, p) in enumerate(((0.95, -1.5), (-0.95, -0.6), (-0.95, 1.0),
                                (0.95, 0.6), (0.2, -3.2), (0.5, 3.1),
                                (-0.1, 2.6), (0.9, 4.0))):
        person(model, fr, s, p, k=k)
    for s, p in ((0.8, -0.2), (-0.8, 0.5), (0.8, 1.3), (-0.8, -1.4)):
        bench(model, fr, s, p, a=0 if s < 0 else 180)
        lantern(model, fr, s, p + 0.14)
    return model


# --- Pond park ----------------------------------------------------------------

def pond_park():
    model = Model()
    fr, hs, hp = P22
    paving = (150, 148, 142)
    plot_ground(model, P22, D22, yard(fr, GRASS, setts=None, zones=(
        (-1.25, 1.25, 1.02, 1.25, paving), (-1.25, 1.25, -1.25, -1.02, paving),
        (1.02, 1.25, -1.25, 1.25, paving), (-1.25, -1.02, -1.25, 1.25, paving)),
        discs=((0.0, 0.0, 0.86, (132, 126, 96)),)))
    pool(model, fr, ((0.0, -0.3, 0.44), (0.1, 0.25, 0.46), (-0.3, 0.05, 0.42),
                     (0.35, -0.05, 0.36)), colour=(66, 98, 124))
    rng = random.Random(5)
    for k in range(26):
        a = 2 * math.pi * k / 26
        r = 0.8 + 0.09 * rng.random()
        rock(model, fr, r * math.cos(a), r * math.sin(a) * 0.98,
             rng.uniform(0.05, 0.1), rng.uniform(0.04, 0.11),
             rng.choice(((158, 154, 142), (136, 128, 112), (178, 172, 154))),
             a=rng.uniform(0, 360))
    # Waterfall over stacked rocks at the back, a stone bridge in front.
    for s, p, r, h in ((-0.78, -0.12, 0.2, 0.2), (-0.82, 0.2, 0.18, 0.26),
                       (-0.66, 0.05, 0.13, 0.12)):
        rock(model, fr, s, p, r, h, (150, 144, 130), a=30)
    add_face(model, [fr.world(-0.62, 0.0, 0.2), fr.world(-0.62, 0.11, 0.2),
                     fr.world(-0.45, 0.13, 0.013), fr.world(-0.45, -0.02, 0.013)],
             (210, 228, 240), outward=fr.world(-1.5, 0, -0.5))
    for k in range(7):
        t = (k - 3) / 3
        add_block(model, fr, 0.44, 0.6, t * 0.36 - 0.062, t * 0.36 + 0.062,
                  0.01, 0.05 + 0.08 * (1 - t * t), (200, 190, 164),
                  side_shader=masonry(fr, (188, 178, 154)))
    for s, p, h in ((-0.9, -0.85, 0.85), (-0.85, 0.88, 0.7)):
        fir(model, fr, s, p, h)
    leafy(model, fr, 0.8, -0.85, 0.5, seed=1)
    poplar(model, fr, 0.88, 0.85, 0.6)
    for s, p in ((0.7, -0.6), (0.62, 0.72), (-0.6, -0.75), (-0.62, 0.72),
                 (0.05, 0.93), (0.0, -0.92)):
        shrub(model, fr, s, p, 0.1)
    for s, p, a in ((1.1, 0.0, 180), (0.0, -1.12, 90), (0.0, 1.12, -90)):
        bench(model, fr, s, p, a=a)
    for s, p in ((1.12, 1.12), (1.12, -1.12), (-1.12, 1.12), (-1.12, -1.12)):
        lantern(model, fr, s, p)
    for k, (s, p) in enumerate(((1.12, 0.4), (0.52, 0.05), (0.6, 1.12))):
        person(model, fr, s, p, k=k, z=0.13 if k == 1 else 0.0)
    return model


# --- Sports -------------------------------------------------------------------

LINE = (240, 240, 232)


def box_lines(s0, s1, p0, p1, w=0.018, colour=LINE):
    return [(s0, p0, s1, p0, w, colour), (s1, p0, s1, p1, w, colour),
            (s1, p1, s0, p1, w, colour), (s0, p1, s0, p0, w, colour)]


def circle_lines(cs, cp, r, n=20, a0=0.0, a1=2 * math.pi, w=0.018):
    pts = [(cs + r * math.cos(a0 + (a1 - a0) * k / n),
            cp + r * math.sin(a0 + (a1 - a0) * k / n)) for k in range(n + 1)]
    return [(*a, *b, w, LINE) for a, b in zip(pts, pts[1:])]


def turf(model, fr, s0, s1, p0, p1, lines, *, pitch=0.2, along_="p",
         a=(96, 140, 58), b=(76, 120, 48), z=0.006):
    """A mown pitch with lines painted on it."""
    mown = stripes(fr, a, b, pitch=pitch, along=along_)
    painted = yard(fr, (0, 0, 0), lines=lines, blotch=0, grain=0)

    def shader(wx, wy, sx, sy):
        rgb, keep = mown(wx, wy, sx, sy)
        over, _ = painted(wx, wy, sx, sy)
        on = over.sum(1) > 1
        rgb[on] = over[on]
        return rgb, keep
    pts = [fr.world(s, p, z) for s, p in rect(s0, s1, p0, p1)]
    add_face(model, pts, a, outward=fr.world(0, 0, -5), shader=shader)


def player(model, fr, s, p, shirt, k=0):
    add_block(model, fr, s - 0.009, s + 0.009, p - 0.012, p + 0.012, 0.006,
              0.045, (236, 236, 232))
    add_block(model, fr, s - 0.011, s + 0.011, p - 0.017, p + 0.017, 0.045,
              0.088, shirt)
    add_spheroid(model, fr, s, p, 0.102, 0.014, (216, 176, 140), rings=4, n=6)


def tennis():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, (190, 172, 146), blotch=0.1))
    courts = ((-1.18, -0.05, -1.18, -0.05, (170, 172, 176), (150, 154, 160)),
              (-1.18, -0.05, 0.05, 1.18, (196, 104, 66), (188, 96, 60)),
              (0.05, 1.18, 0.05, 1.18, (102, 146, 62), (84, 128, 52)))
    for s0, s1, p0, p1, a, b in courts:
        cs, cp = (s0 + s1) / 2, (p0 + p1) / 2
        ls = box_lines(cs - 0.44, cs + 0.44, cp - 0.24, cp + 0.24, 0.016)
        ls += [(cs - 0.44, cp - 0.18, cs + 0.44, cp - 0.18, 0.014, LINE),
               (cs - 0.44, cp + 0.18, cs + 0.44, cp + 0.18, 0.014, LINE),
               (cs - 0.24, cp - 0.18, cs - 0.24, cp + 0.18, 0.014, LINE),
               (cs + 0.24, cp - 0.18, cs + 0.24, cp + 0.18, 0.014, LINE),
               (cs - 0.24, cp, cs + 0.24, cp, 0.014, LINE)]
        turf(model, fr, s0, s1, p0, p1, ls, a=a, b=b)
        for q in (-0.28, 0.28):
            add_beam(model, fr.world(cs, cp + q, 0), fr.world(cs, cp + q, 0.075),
                     0.014, (60, 80, 70))
        netting(model, fr.world(cs, cp - 0.28, 0)[:2],
                fr.world(cs, cp + 0.28, 0)[:2], 0.062, (236, 236, 230), posts=9,
                z0=0.012)
        g = 0.02
        c = [fr.world(s, p, 0)[:2] for s, p in
             rect(s0 + g, s1 - g, p0 + g, p1 - g)]
        for a_, b_ in zip(c, c[1:] + c[:1]):
            netting(model, a_, b_, 0.22, (74, 116, 100), posts=0.28)
        player(model, fr, cs - 0.4, cp - 0.08, (236, 236, 232))
        player(model, fr, cs + 0.38, cp + 0.1, (90, 130, 200))
        street_lamp(model, fr, cs, cp + 0.5, 0.5, a=-90)
    wall = windows(fr, render_coat(fr, (238, 236, 230)), PANES, (120, 90, 70),
                   t=0.16, z=0.22, w=0.5, h=0.42, sill=0.34)
    pitched(model, along(fr, 0, 0, 90), -1.05, -0.35, -0.95, -0.5, 0.2, 0.31,
            wall, (52, 52, 58), wall_colour=(238, 236, 230))
    wall_quad(model, fr, (0.95, -0.76), (0.95, -0.66), 0.0, 0.15, 0.01,
              (120, 70, 46), (-1, 0))
    for s, p in ((0.2, -1.1), (0.25, -0.35), (1.12, -0.25), (1.12, -1.1)):
        leafy(model, fr, s, p, 0.36, seed=2)
    parasol(model, fr, 0.22, -0.72, ((236, 206, 60), WHITE))
    for k, (s, p) in enumerate(((0.3, -0.6), (1.1, -0.5))):
        person(model, fr, s, p, k=k + 2)
    return model


D32 = (3, 2)
P32 = plot_of(D32)


def rugby():
    model = Model()
    fr, hs, hp = P32
    plot_ground(model, P32, D32, yard(fr, GRASS, zones=(
        (0.75, 1.25, -2.16, -0.45, (126, 124, 120)),
        (0.62, 0.8, -1.5, 1.9, (136, 82, 60)))))
    s0, s1, p0, p1 = -1.0, 0.55, -1.75, 1.75
    ls = box_lines(s0 + 0.08, s1 - 0.08, p0 + 0.08, p1 - 0.08)
    for q in (-1.4, -0.75, 0.0, 0.75, 1.4):
        ls.append((s0 + 0.08, q, s1 - 0.08, q, 0.018, LINE))
    turf(model, fr, s0, s1, p0, p1, ls, pitch=0.175)
    for p in (-1.4, 1.4):
        for ds in (-0.12, 0.12):
            c = -0.225 + ds
            for k, col in enumerate(((190, 50, 44), WHITE)):
                add_beam(model, fr.world(c, p, 0.14 * k),
                         fr.world(c, p, 0.14 if k == 0 else 0.55), 0.018, col)
        add_beam(model, fr.world(-0.345, p, 0.2), fr.world(-0.105, p, 0.2),
                 0.016, WHITE)
    fence_round(model, plot_corners(fr, hs, hp, 0.05), (48, 84, 170), h=0.09,
                post_every=0.12)
    # Club house, covered stand on the far side.
    wall = windows(fr, render_coat(fr, (236, 234, 228)), PANES, (110, 80, 60),
                   t=0.17, z=0.22, w=0.46, h=0.42, sill=0.34)
    pitched(model, along(fr, 0, 0, 90), 0.1, 0.95, -1.16, -0.82, 0.2, 0.3,
            wall, (54, 54, 60), wall_colour=(236, 234, 228))
    wall_sign(model, fr, "RFC", (0.52, 1.16), "p", 1, 0.02, dot=0.0145,
              board=(48, 84, 170))
    for k in range(3):
        add_block(model, fr, -1.17 + 0.05 * k, -1.12 + 0.05 * k, -0.8, 0.8, 0.0,
                  0.13 - 0.04 * k, (150, 152, 156))
        for q in range(15):
            if (q * 7 + k * 5) % 3:
                person(model, fr, -1.145 + 0.05 * k, -0.74 + 0.105 * q,
                       k=q + k, z=0.1 - 0.04 * k)
    for p in (-1.95, -1.2, 1.2, 1.95):
        poplar(model, fr, -1.12, p, 0.62)
    for p in (1.3, 1.62, 1.95):
        poplar(model, fr, 1.05, p, 0.55)
    red, blue = (186, 40, 40), (50, 84, 170)
    rng = random.Random(3)
    for k in range(16):
        player(model, fr, rng.uniform(-0.85, 0.4), rng.uniform(-1.1, 1.1),
               red if k % 2 else blue)
    motorcar(model, fr, 1.0, -1.7, (196, 198, 202), a=90)
    motorcar(model, fr, 1.0, -1.2, (170, 44, 38), a=90, kind="estate")
    for p in (-0.9, 0.9):
        for s in (-1.05, 0.68):
            street_lamp(model, fr, s, p, 0.72, a=0 if s < 0 else 180, arm=0.12)
    return model


def football():
    model = Model()
    fr, hs, hp = P22
    s0, s1, p0, p1 = -0.92, 0.92, -1.2, 1.2
    plot_ground(model, P22, D22, yard(fr, GRASS))
    ls = box_lines(s0 + 0.08, s1 - 0.08, p0 + 0.07, p1 - 0.07)
    ls.append((s0 + 0.08, 0, s1 - 0.08, 0, 0.018, LINE))
    ls += circle_lines(0, 0, 0.24)
    for b in (-1, 1):
        for w, d in ((0.42, 0.34), (0.2, 0.13)):
            e = b * (p1 - 0.07)
            ls += [(-w, e, -w, e - b * d, 0.018, LINE),
                   (w, e, w, e - b * d, 0.018, LINE),
                   (-w, e - b * d, w, e - b * d, 0.018, LINE)]
    turf(model, fr, s0, s1, p0, p1, ls, pitch=0.2)
    for b in (-1, 1):
        e, back = b * (p1 - 0.07), b * (p1)
        for s in (-0.13, 0.13):
            add_beam(model, fr.world(s, e, 0), fr.world(s, e, 0.13), 0.016, WHITE)
            add_beam(model, fr.world(s, e, 0.13), fr.world(s, back, 0), 0.008,
                     WHITE)
        add_beam(model, fr.world(-0.13, e, 0.13), fr.world(0.13, e, 0.13), 0.016,
                 WHITE)
        netting(model, fr.world(-0.6, b * 1.225, 0)[:2],
                fr.world(0.6, b * 1.225, 0)[:2], 0.3, (84, 128, 104), posts=0.3)
    fence_round(model, plot_corners(fr, hs, hp, 0.03), WHITE)
    # Tiers of blue seats along both sides.
    for side in (-1, 1):
        for c in (-0.6, 0.6):
            for k in range(3):
                a, b = sorted((side * (0.98 + 0.07 * k), side * (1.05 + 0.07 * k)))
                add_block(model, fr, a, b, c - 0.4, c + 0.4, 0.0,
                          0.03 + 0.04 * k, (150, 154, 160))
                for q in range(9):
                    y = c - 0.36 + 0.09 * q
                    m = (a + b) / 2
                    z = 0.03 + 0.04 * k
                    if (q * 5 + k * 3 + side) % 4:
                        person(model, fr, m, y, k=q + k, z=z - 0.03)
                    else:
                        add_block(model, fr, m - 0.018, m + 0.018, y - 0.03,
                                  y + 0.03, z, z + 0.03, (50, 92, 180))
        add_block(model, fr, side * 1.03 - 0.045, side * 1.03 + 0.045, -0.12,
                  0.12, 0.0, 0.09, (60, 100, 180), material=GLASS)
    rng = random.Random(9)
    for k in range(14):
        player(model, fr, rng.uniform(-0.75, 0.75), rng.uniform(-1.0, 1.0),
               (206, 50, 44) if k % 2 else (240, 214, 70))
    add_spheroid(model, fr, 0.1, 0.12, 0.02, 0.014, WHITE, rings=4, n=6)
    return model


# --- Market place -------------------------------------------------------------

def market():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, COBBLE, setts=0.075, blotch=0.22))
    brick = (164, 92, 66)
    # Town wall round the back, a tower at its left end.
    for a in ((-1.2, -1.13, -1.1, 0.4), (-1.2, 0.3, -1.2, -1.13)):
        add_block(model, fr, *a, 0.0, 0.22, brick, side_shader=masonry(fr, brick))
        add_block(model, fr, a[0] - 0.012, a[1] + 0.012, a[2] - 0.012,
                  a[3] + 0.012, 0.22, 0.24, shade(brick, 0.75))
    round_tower(model, fr, 0.35, -1.02, 0.17, 0.42, brick, roof=(128, 66, 58),
                roof_h=0.24, flare=1.0, windows_at=(0.26,))
    # The half-timbered inn at the back right, brick below.
    f = along(fr, 0, 0, 90)
    lower = windows(fr, masonry(fr, (176, 100, 74)), PANES, WHITE, t=0.2,
                    z=0.3, w=0.4, h=0.42, sill=0.34)
    upper = windows(fr, timbered(fr, (232, 218, 190), (96, 58, 42), t=0.1,
                                 z=0.24, z0=0.3), PANES, WHITE, t=0.2, z=0.24,
                    z0=0.3, w=0.36, h=0.45, sill=0.3, top=0.54)
    s0, s1, p0, p1 = -1.12, -0.42, 0.42, 1.18
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.3, (176, 100, 74),
              side_shader=lower)
    pitched(model, f, p0 - 0.02, p1 + 0.02, -s1 - 0.02, -s0 + 0.02, 0.54, 0.92,
            upper, (150, 62, 48), z0=0.3, wall_colour=(232, 218, 190))
    for q in (0.62, 0.98):
        dormer(model, fr, s1 - 0.03, q, 0.58, 0, (232, 218, 190), (150, 62, 48),
               w=0.13, h=0.12)
        wall_quad(model, fr, (s1, q - 0.05), (s1, q + 0.05), 0.0, 0.2, 0.01,
                  (190, 40, 40), (-1, 0))
    stack(model, fr, -0.85, 0.6, 0.6, 1.02)
    stack(model, fr, -0.72, 1.02, 0.7, 1.0)
    # Stalls in two rows, a fountain between them.
    awnings = (((214, 60, 50), WHITE), ((236, 190, 60), WHITE),
               ((74, 130, 190), WHITE), ((216, 120, 150), WHITE),
               ((90, 150, 90), WHITE))
    for k, (s, p, a) in enumerate(((0.95, -0.75, 0), (0.95, -0.35, 0),
                                   (0.95, 0.05, 0), (-0.95, -0.75, 0),
                                   (-0.95, -0.3, 0),
                                   (0.15, 0.95, 90), (0.6, 0.98, 90))):
        stall(model, fr, s, p, awnings[k % 5], a=a, length=0.32)
    fountain(model, fr, 0.15, 0.1, 0.17)
    for s, p in ((0.55, 0.5), (0.72, 0.72), (-0.25, 0.8)):
        parasol(model, fr, s, p, ((214, 50, 44), WHITE))
    add_frustum(model, fr, -0.35, -0.35, 0.055, 0.055, 0.0, 0.18,
                (222, 206, 150), n=12)
    add_frustum(model, fr, -0.35, -0.35, 0.07, 0.0, 0.18, 0.24, (96, 140, 110),
                n=12)
    leafy(model, fr, -0.9, 0.12, 0.72, seed=4)
    leafy(model, fr, -0.35, -0.95, 0.5, seed=6)
    rng = random.Random(8)
    for k in range(20):
        person(model, fr, rng.uniform(-0.6, 0.8), rng.uniform(-0.8, 0.8), k=k)
    for s, p in ((0.45, -0.45), (-0.25, 0.42)):
        lantern(model, fr, s, p)
    return model


# --- Circus -------------------------------------------------------------------

TENT_RED = (204, 34, 40)


def tent(model, fr, s, p, r, eave, peak, *, n=24, wall=True):
    """A round tent in gores of red and white, sagging to its eave."""
    prof = [(1.06, eave - 0.01), (0.7, eave + (peak - eave) * 0.27),
            (0.34, eave + (peak - eave) * 0.6), (0.03, peak)]
    rings = [[fr.world(x, y, z) for x, y in ngon(s, p, r * k, n)]
             for k, z in prof]
    low = fr.world(s, p, 0)
    if wall:
        rings.insert(0, [fr.world(x, y, eave - 0.01)
                         for x, y in ngon(s, p, r, n)])
        rings.insert(0, [fr.world(x, y, 0) for x, y in ngon(s, p, r, n)])
    for a, b in zip(rings, rings[1:]):
        for k in range(n):
            j = (k + 1) % n
            c = TENT_RED if k % 2 else (240, 236, 230)
            add_face(model, [a[k], a[j], b[j], b[k]], c, outward=low)


def caravan(model, fr, s, p, colour, *, a=0.0, trim=(236, 200, 70),
            roof=(232, 230, 224)):
    f = along(fr, s, p, a)
    add_block(model, f, -0.12, 0.12, -0.055, 0.055, 0.035, 0.13, colour,
              side_shader=windows(f, render_coat(f, colour), PANES, trim,
                                  t=0.08, z=0.095, z0=0.035, w=0.5, h=0.45,
                                  sill=0.35))
    add_block(model, f, -0.125, 0.125, -0.062, 0.062, 0.13, 0.145, roof)
    for d in (-0.07, 0.07):
        add_block(model, f, d - 0.022, d + 0.022, -0.058, 0.058, 0.0, 0.04,
                  (40, 38, 40))


def elephant(model, fr, s, p, a):
    f = along(fr, s, p, a)
    c = (128, 126, 130)
    for ds in (-0.045, 0.045):
        for dp in (-0.022, 0.022):
            add_block(model, f, ds - 0.014, ds + 0.014, dp - 0.014, dp + 0.014,
                      0.0, 0.06, c)
    add_spheroid(model, f, 0.0, 0.0, 0.09, 0.07, c, rise=0.7, rings=6, n=10)
    add_spheroid(model, f, 0.085, 0.0, 0.11, 0.038, c, rings=5, n=8)
    add_beam(model, f.world(0.115, 0, 0.1), f.world(0.135, 0, 0.03), 0.016, c)
    add_block(model, f, -0.03, 0.03, -0.055, 0.055, 0.13, 0.145, TENT_RED)


def circus():
    model = Model()
    fr, hs, hp = P22
    plot_ground(model, P22, D22, yard(fr, (124, 134, 70), blotch=0.34, discs=(
        (-0.2, 0, 1.0, (186, 164, 118)), (0.8, 0.0, 0.4, (186, 164, 118)))))
    fence_round(model, plot_corners(fr, hs, hp, 0.04), (40, 74, 50), h=0.09,
                post_every=0.1)
    tent(model, fr, -0.2, 0.0, 0.76, 0.3, 0.6, n=32)
    for p in (-0.24, 0.24):
        tent(model, fr, -0.2, p, 0.42, 0.52, 1.0, n=24, wall=False)
        flag(model, fr, -0.2, p, 1.22, (TENT_RED,), w=0.12, fh=0.09, a=70)
    # The entrance booth with its sign.
    f = along(fr, 0.62, 0.0)
    for q in (-0.2, 0.2):
        tent(model, f, 0.0, q, 0.09, 0.2, 0.36, n=10)
        flag(model, f, 0.0, q, 0.44, ((236, 200, 70),), w=0.07, fh=0.05, a=70)
    add_block(model, f, -0.05, 0.05, -0.16, 0.16, 0.2, 0.3, TENT_RED)
    wall_sign(model, f, "CIRCUS", (0.0, 0.05), "p", 1, 0.205, dot=0.0105,
              ink=(250, 226, 110), board=TENT_RED, pad=1)
    for k, (s, p, a, c) in enumerate((
            (1.0, -0.95, 90, (60, 170, 180)), (0.62, -1.05, 0, (200, 70, 130)),
            (0.2, -1.1, 0, (70, 120, 190)), (-0.95, -0.95, 45, (60, 170, 180)),
            (-1.08, 0.3, 90, (190, 60, 50)), (-0.95, 0.9, -45, (230, 200, 80)))):
        caravan(model, fr, s, p, c, a=a)
    truck(model, fr, 1.02, 0.55, a=90, cab=(60, 180, 190), colour=TENT_RED)
    motorcar(model, fr, 1.05, 1.0, WHITE, a=90, kind="van")
    # Animals in a pen at the right.
    for a, b in (((0.1, 0.72), (0.1, 1.18)), ((0.1, 0.72), (0.82, 0.72)),
                 ((0.82, 0.72), (0.82, 1.18))):
        netting(model, fr.world(*a, 0)[:2], fr.world(*b, 0)[:2], 0.07,
                (150, 120, 80), posts=0.12)
    elephant(model, fr, 0.3, 0.95, 80)
    elephant(model, fr, 0.52, 1.0, 20)
    for k, (s, p) in enumerate(((0.68, 0.88), (0.7, 1.05))):
        add_block(model, fr, s - 0.04, s + 0.04, p - 0.014, p + 0.014, 0.05,
                  0.09, (190, 130, 70))
        for d in (-0.03, 0.03):
            add_block(model, fr, s + d - 0.006, s + d + 0.006, p - 0.01,
                      p + 0.01, 0.0, 0.05, (150, 100, 56))
        add_block(model, fr, s + 0.035, s + 0.055, p - 0.01, p + 0.01, 0.08,
                  0.14, (190, 130, 70))
    for k, (s, p) in enumerate(((0.85, 0.0), (0.92, 0.12), (0.95, -0.12),
                                (1.05, 0.05), (0.85, -0.35), (1.1, -0.2))):
        person(model, fr, s, p, k=k)
    return model


# --- Big wheel ----------------------------------------------------------------

WHEEL_PHASES = 6
CARS = 12


def wheel(phase):
    model = Model()
    fr = turned_frame((1, 1), 60)
    ground(model, yard(fr, (126, 120, 112), setts=0.08, discs=(
        (0.55, -0.45, 0.3, GRASS), (-0.6, 0.35, 0.32, GRASS))), (1, 1))
    red, yellow = (206, 30, 30), (240, 206, 40)
    zc, r = 0.8, 0.62
    turn = 2 * math.pi / CARS * phase / WHEEL_PHASES

    def rim(k, radius, s):
        a = turn + 2 * math.pi * k / CARS
        return fr.world(s, radius * math.cos(a), zc + radius * math.sin(a))
    for s in (-0.06, 0.06):
        for k in range(CARS):
            for q, w in ((r, 0.02), (r * 0.55, 0.012)):
                add_beam(model, rim(k, q, s), rim(k + 1, q, s), w, red)
            add_beam(model, rim(k, 0.05, s), rim(k, r, s), 0.013,
                     yellow if k % 2 else red)
            add_beam(model, rim(k, r * 0.55, s), rim(k + 1, r, s), 0.009, red)
        for side in (-1, 1):
            add_beam(model, fr.world(math.copysign(0.12, s), 0, zc),
                     fr.world(math.copysign(0.24, s), side * 0.42, 0.03), 0.034,
                     yellow)
    for k in range(CARS):
        add_beam(model, rim(k, r, -0.06), rim(k, r, 0.06), 0.012, yellow)
        a = turn + 2 * math.pi * k / CARS
        p, z = r * math.cos(a), zc + r * math.sin(a)
        add_block(model, fr, -0.04, 0.04, p - 0.05, p + 0.05, z - 0.095,
                  z - 0.055, red)
        for d in (-0.045, 0.045):
            add_beam(model, fr.world(0, p + d, z - 0.055),
                     fr.world(0, p + d, z - 0.01), 0.008, yellow)
        add_block(model, fr, -0.045, 0.045, p - 0.056, p + 0.056, z - 0.012,
                  z + 0.002, yellow)
    add_beam(model, fr.world(-0.13, 0, zc), fr.world(0.13, 0, zc), 0.06, yellow,
             material=METAL)
    add_block(model, fr, -0.3, 0.3, -0.5, 0.5, 0.0, 0.03, (134, 96, 66))
    # Ticket booth, hedges, trees and the queue.
    add_block(model, fr, 0.4, 0.6, -0.52, -0.24, 0.0, 0.15, yellow,
              side_shader=windows(fr, render_coat(fr, yellow), PANES, red,
                                  t=0.14, z=0.15, w=0.55, h=0.4, sill=0.4))
    add_block(model, fr, 0.36, 0.64, -0.56, -0.2, 0.15, 0.17, red)
    for a in ((0.66, 0.72, -0.42, 0.42), (-0.7, -0.64, -0.42, 0.42)):
        hedge(model, fr, *a)
    leafy(model, fr, -0.45, 0.62, 0.42, seed=1)
    leafy(model, fr, 0.3, 0.7, 0.36, seed=2)
    shrub(model, fr, -0.4, -0.66, 0.1)
    for k, (s, p) in enumerate(((0.42, -0.1), (0.42, 0.0), (0.44, 0.1),
                                (0.42, 0.2), (0.55, 0.3))):
        person(model, fr, s, p, k=k)
    return model


# --- Greenhouse ---------------------------------------------------------------

D12 = (1, 2)
P12 = turned_frame(D12, 90)


def green_house():
    model = Model()
    fr = P12
    beds = tuple((s, p, 0.1, (110, 84, 58)) for s in (1.25, 1.42)
                 for p in (-0.3, -0.1, 0.1))
    ground(model, yard(fr, GRASS, discs=beds, lines=(
        (1.72, 0.32, 0.9, 0.32, 0.12, GRAVEL), (0.9, 0.32, -0.1, 0.45, 0.12,
                                               GRAVEL))), D12)
    # The palm house on the back tile, ferns showing at its doors.
    for a in ((-1.55, -0.95, -0.42, 0.42), (-0.95, -0.3, -0.42, 0.42)):
        glass_house(model, fr, a[0], a[1], a[2], a[3], 0.26, 0.46)
    glass_house(model, along(fr, 0, 0, 90), -0.56, 0.56, 0.78, 1.12, 0.3, 0.52)
    # The keeper's house under a blue hipped roof, a lean-to in front.
    wall = windows(fr, masonry(fr, (178, 112, 84)), PANES, WHITE, t=0.19,
                   z=0.32, w=0.42, h=0.42, sill=0.34)
    pitched(model, along(fr, 0, 0, 90), -0.62, 0.08, -0.92, -0.38, 0.32, 0.62,
            wall, (54, 78, 128), wall_colour=(178, 112, 84), hip=0.22)
    dormer(model, fr, 0.86, -0.27, 0.37, 0, (226, 222, 210), (54, 78, 128),
           w=0.13, h=0.12)
    stack(model, fr, 0.55, -0.42, 0.45, 0.72)
    wall_quad(model, fr, (0.92, -0.04), (0.92, 0.05), 0.0, 0.18, 0.01,
              (240, 240, 236), (-1, 0))
    glass_house(model, fr, 0.95, 1.2, -0.56, -0.16, 0.12, 0.2)
    for k, c in enumerate(BLOOMS[:3]):
        bed(model, fr, 1.3, 1.46, -0.42 + 0.24 * k, -0.24 + 0.24 * k, *c,
            rim=False)
    leafy(model, fr, -0.05, -0.62, 0.72, seed=3, colour=(58, 104, 46))
    leafy(model, fr, 0.35, 0.6, 0.6, seed=4)
    leafy(model, fr, 1.05, 0.68, 0.48, seed=5)
    fir(model, fr, -1.45, -0.57, 0.55)
    for s, p in ((1.55, 0.05), (1.0, 0.5), (0.1, 0.75), (-0.2, 0.62)):
        shrub(model, fr, s, p, 0.08)
    person(model, fr, 1.3, 0.3, k=2)
    return model


SITES = {
    "french_garden_4": Site("city/french_garden_4", D22, french_garden, P22,
                            winter=True),
    "Little_Central_Park": Site("city/little_central_park", D26, central_park,
                                P26, winter=True),
    "PARK_0": Site("city/no-winter/park_0", D22, pond_park, P22),
    "tennis_court": Site("city/tennis_court", D22, tennis, P22, winter=True),
    "STADIUM_RUGBY": Site("city/stadium_rugby", D32, rugby, P32, winter=True),
    "GRASS_STADIUM": Site("city/grass_stadium", D22, football, P22,
                          winter=True),
    "MARKET_PLACE_0": Site("city/market_place_0", D22, market, P22,
                           winter=True),
    "CIRCUS_0": Site("city/no-winter/circus_0", D22, circus, P22),
    "WHEEL": Site("city/no-winter/wheel", (1, 1), wheel,
                  phases=WHEEL_PHASES, frame_ms=180),
    "GREEN_HOUSE": Site("city/no-winter/green_house", D12, green_house),
}


if __name__ == "__main__":
    main(SITES, SPECIAL_DIR)
