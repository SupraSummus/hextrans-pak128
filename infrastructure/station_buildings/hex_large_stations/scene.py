"""3D models of pak128's multi-tile station buildings for the hex grid:
two country stations, two post offices, the station hall with its shops,
the large warehouse and the container cranes.

The 2x2 ones stand on their plot (`props.PLOTS`), `s` towards the front;
the others pave their whole tiles.  `container_crane_span` leaves its
two middle rows without images, and the engine leaves such tiles free
(`hausbauer_t::build`): a way or water passes between its two quays.
No image could show a beam over them, so each quay has its own crane,
the boom raised.

    python3 -m infrastructure.station_buildings.hex_large_stations.scene \
        [NAME...] [--preview out.png]
"""
from __future__ import annotations

import math
from pathlib import Path

from tools.threed.building_kit import (
    add_beam, ground, plot_corners, wall_quad)
from tools.threed.factory_kit import crate_stack
from tools.threed.props import (
    along, bench, container, container_stack, dock_door, flat_block, forklift,
    hedge, lantern, leafy, motorcar, pallet, parked, person, pitched, plot_of,
    poplar, rect, roof_units, shade, shrub, street_lamp, truck, turned_frame,
    wall_sign)
from tools.threed.render import GLASS, METAL, Model
from tools.threed.shaders import speckle_shader
from tools.threed.sights import (
    arch_door, colonnade, dormer, stack, steps)
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_solid)
from tools.threed.building import tile_centre
from tools.threed.textures import (
    curtain, felt, masonry, render_coat, sheeting, timbered, windows,
    yard)

STATIONS_DIR = Path(__file__).resolve().parent.parent

PLATFORM = (150, 150, 152)
ASPHALT = (88, 88, 92)
CONCRETE = (168, 166, 160)
GRASS = (100, 140, 62)
PANES = (58, 74, 104)
WHITE = (236, 235, 230)
LINE = (226, 224, 214)

D13, D21, D22, D34 = (1, 3), (2, 1), (2, 2), (3, 4)
PAIR = turned_frame(D21, 120)
P22 = plot_of(D22)


# --- Country stations ---------------------------------------------------------

def victorian():
    model = Model()
    fr = PAIR
    ground(model, yard(fr, PLATFORM, setts=0.1, lines=(
        (0.56, -1.5, 0.56, 1.5, 0.035, (236, 226, 190)),)), D21)
    ochre, brown = (198, 134, 74), (150, 84, 52)
    lower = windows(fr, masonry(fr, (176, 104, 66)), PANES, (240, 222, 180),
                    t=0.17, z=0.26, z0=0.02, w=0.44, h=0.5, sill=0.3)
    upper = windows(fr, timbered(fr, (232, 196, 130), (112, 62, 38), t=0.1,
                                 z=0.2, z0=0.28), PANES, (240, 222, 180),
                    t=0.2, z=0.24, z0=0.3, w=0.36, h=0.5, sill=0.3)
    side = along(fr, 0, 0, 90)
    kw = dict(wall_colour=ochre, over=0.05)
    # The long hall, two cross gables of different height, a goods end.
    add_block(model, fr, -0.42, 0.24, -1.0, 0.72, 0.0, 0.28, ochre,
              side_shader=lower)
    pitched(model, side, -1.0, 0.72, -0.24, 0.42, 0.5, 0.88, upper, brown,
            z0=0.28, **kw)
    for p0, p1, ridge, s1 in ((0.1, 0.66, 0.98, 0.36), (-1.02, -0.62, 0.9, 0.3)):
        add_block(model, fr, -0.45, s1, p0, p1, 0.0, 0.28, ochre,
                  side_shader=lower)
        pitched(model, fr, -0.45, s1, p0, p1, 0.52, ridge, upper, brown,
                z0=0.28, **kw)
    pitched(model, side, 0.72, 1.32, -0.2, 0.3, 0.26, 0.44, lower, brown, **kw)
    wall_quad(model, fr, (0.2, 0.92), (0.2, 1.14), 0.0, 0.2, 0.01,
              (92, 56, 38), (-1, 0))
    # The square clock tower, its concave cap and iron cresting.
    s0, s1, p0, p1 = 0.06, 0.38, -0.52, -0.2
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.9, ochre, side_shader=windows(
        fr, masonry(fr, (184, 112, 70)), PANES, (240, 222, 180), t=0.16, z=0.3,
        w=0.4, h=0.55, sill=0.25, top=0.62))
    cs, cp = (s0 + s1) / 2, (p0 + p1) / 2
    for a in range(4):
        g = along(fr, cs, cp, 90 * a)
        wall_quad(model, g, (0.16, -0.055), (0.16, 0.055), 0.7, 0.81, 0.008,
                  (250, 248, 236), (-1, 0))
        for q, r in (((0.0, 0.0), (0.0, 0.04)), ((0.0, 0.0), (0.03, 0.0))):
            add_beam(model, g.world(0.17, q[0], 0.755 + q[1]),
                     g.world(0.17, r[0], 0.755 + r[1]), 0.009, (40, 38, 40))
    prof = ((0.21, 0.9), (0.15, 1.0), (0.11, 1.2), (0.08, 1.32))
    for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
        add_solid(model, [fr.world(cs + a * r0, cp + b * r0, z0) for a, b in
                          ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                  [fr.world(cs + a * r1, cp + b * r1, z1) for a, b in
                   ((-1, -1), (1, -1), (1, 1), (-1, 1))], (132, 72, 48),
                  side_shader=speckle_shader((132, 72, 48)))
    for a in (-0.075, 0.075):
        for b in (-0.075, 0.0, 0.075):
            add_beam(model, fr.world(cs + a, cp + b, 1.32),
                     fr.world(cs + a, cp + b, 1.4), 0.01, (44, 42, 46))
        add_beam(model, fr.world(cs + a, cp - 0.08, 1.38),
                 fr.world(cs + a, cp + 0.08, 1.38), 0.009, (44, 42, 46))
    add_beam(model, fr.world(cs, cp, 1.32), fr.world(cs, cp, 1.56), 0.012,
             (44, 42, 46))
    for s, p, h in ((-0.2, -0.72, 1.08), (-0.25, 0.0, 1.1), (-0.1, 0.58, 1.1)):
        stack(model, fr, s, p, 0.6, h, colour=(158, 86, 60))
    # A canopy along the platform between tower and gable.
    add_block(model, fr, 0.22, 0.46, -0.18, 0.08, 0.26, 0.28, (110, 64, 44))
    for p in (-0.16, 0.06):
        add_beam(model, fr.world(0.44, p, 0), fr.world(0.44, p, 0.26), 0.016,
                 (62, 86, 72))
    wall_quad(model, fr, (0.38, -0.41), (0.38, -0.31), 0.0, 0.19, 0.012,
              (86, 52, 36), (-1, 0))
    wall_quad(model, fr, (0.36, 0.32), (0.36, 0.44), 0.0, 0.19, 0.012,
              (86, 52, 36), (-1, 0))
    for p in (-1.15, -0.05, 0.75, 1.3):
        lantern(model, fr, 0.5, p, 0.27)
    for p in (-0.78, 0.22, 0.55, 1.05):
        bench(model, fr, 0.46, p)
    for k, (s, p) in enumerate(((0.6, -0.4), (0.62, 0.35), (0.58, 0.9),
                                (0.66, -0.95), (0.7, 0.42))):
        person(model, fr, s, p, k=k)
    for p in (-1.25, 1.42):
        add_block(model, fr, 0.3, 0.4, p - 0.12, p + 0.12, 0.0, 0.05,
                  (130, 84, 56), top_shader=speckle_shader((96, 130, 60)))
        shrub(model, fr, 0.35, p, 0.06)
    crate_stack(model, fr, 0.4, 1.18, n=2, size=0.05)
    return model


def cunnersdorf():
    model = Model()
    fr = PAIR
    ground(model, yard(fr, (142, 146, 142), setts=0.11, zones=(
        (-0.95, -0.42, -1.8, 1.8, ASPHALT),)), D21)
    slate = (92, 94, 100)
    side = along(fr, 0, 0, 90)
    cream = (190, 190, 158)
    house = windows(fr, masonry(fr, cream), PANES, (60, 110, 86), t=0.19, z=0.26,
                    z0=0.03, w=0.42, h=0.5, sill=0.3)
    pitched(model, fr, -0.42, 0.3, -1.15, -0.62, 0.52, 0.86, house, slate,
            wall_colour=cream, over=0.05)
    pitched(model, side, -0.62, -0.32, -0.12, 0.34, 0.26, 0.4, house, slate,
            wall_colour=cream)
    wall_quad(model, fr, (0.3, -0.94), (0.3, -0.83), 0.0, 0.19, 0.012,
              (52, 92, 72), (-1, 0))
    wall_sign(model, fr, "CUNNERSDORF", (-0.885, 0.3), "p", 1, 0.29,
              dot=0.0078, ink=(30, 30, 34), board=WHITE, pad=1)
    stack(model, fr, -0.2, -0.9, 0.7, 1.0)
    # The goods shed: boarded, a deep roof over its open loading side.
    boards = sheeting(fr, (126, 96, 68), pitch=0.04, depth=0.25)
    f = along(fr, 0, 0, 90)
    s0, s1 = 0.12, 1.32
    add_block(model, fr, -0.3, 0.24, s0, s1, 0.0, 0.06, (156, 152, 144))
    add_block(model, fr, -0.26, 0.02, s0 + 0.04, s1 - 0.04, 0.06, 0.34,
              (126, 96, 68), side_shader=boards)
    for k in range(5):
        p = s0 + 0.05 + (s1 - s0 - 0.1) * k / 4
        add_beam(model, fr.world(0.21, p, 0.06), fr.world(0.21, p, 0.32), 0.026,
                 (104, 76, 52))
        add_beam(model, fr.world(0.21, p, 0.22), fr.world(0.06, p, 0.33), 0.018,
                 (104, 76, 52))
    pitched(model, f, s0, s1, -0.26, 0.32, 0.34, 0.56, boards, slate, z0=0.33,
            wall_colour=(126, 96, 68), over=0.05)
    for p in (0.36, 0.84):
        wall_quad(model, fr, (0.02, p), (0.02, p + 0.22), 0.06, 0.28, 0.01,
                  (92, 66, 46), (-1, 0))
    for s, p, c in ((0.13, 0.3, (190, 160, 110)), (0.12, 0.68, (120, 140, 170)),
                    (0.14, 1.14, (170, 90, 60))):
        add_block(model, fr, s - 0.045, s + 0.045, p - 0.05, p + 0.05, 0.06, 0.14,
                  c)
    # Carts and lorries on the road behind, benches and lamps in front.
    truck(model, fr, -0.62, 0.35, a=90, cab=(196, 120, 40),
          colour=(222, 164, 70))
    truck(model, fr, -0.62, 1.0, a=90, cab=(120, 130, 120),
          colour=(226, 220, 196))
    for p in (-1.0, -0.72, -0.45):
        bench(model, fr, 0.44, p, colour=(130, 74, 44))
    for p in (-1.3, -0.2, 0.6, 1.4):
        lantern(model, fr, 0.52, p, 0.27)
    for p in (-1.42, 1.5):
        for q in (-0.08, 0.08):
            add_beam(model, fr.world(0.3, p + q, 0), fr.world(0.3, p + q, 0.2),
                     0.012, (70, 72, 76))
        wall_quad(model, fr, (0.3, p - 0.1), (0.3, p + 0.1), 0.13, 0.2, 0.01,
                  WHITE, (-1, 0))
        wall_quad(model, fr, (0.3, p - 0.1), (0.3, p + 0.1), 0.13, 0.2, 0.01,
                  WHITE, (1, 0))
    for k, (s, p) in enumerate(((0.52, -0.85), (0.6, 0.2), (0.5, 0.9),
                                (0.62, -0.35))):
        person(model, fr, s, p, k=k)
    leafy(model, fr, -0.45, -1.3, 0.42, seed=2)
    shrub(model, fr, 0.0, -1.32, 0.09)
    shrub(model, fr, 0.2, -1.28, 0.06)
    pallet(model, fr, 0.42, 1.12, (178, 140, 90), w=0.05, h=0.075, a=20)
    return model


# --- Post offices -------------------------------------------------------------

def modern_post():
    model = Model()
    fr = PAIR
    ground(model, yard(fr, (150, 150, 150), setts=0.12), D21)
    grey, yellow = (156, 158, 160), (238, 204, 40)
    hs, hp, r, top = 0.46, 1.3, 0.24, 1.55
    ring = []
    for cs, cp, a0 in ((hs - r, hp - r, 0), (-hs + r, hp - r, 90),
                       (-hs + r, -hp + r, 180), (hs - r, -hp + r, 270)):
        for k in range(6):
            a = math.radians(a0 + 18 * k)
            ring.append((cs + r * math.cos(a), cp + r * math.sin(a)))

    def slab(z0, z1, colour, grow=0.0, shader=None, top_shader=None):
        pts = [(s + math.copysign(grow, s), p + math.copysign(grow, p))
               for s, p in ring]
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            add_face(model, [fr.world(*a, z0), fr.world(*b, z0),
                             fr.world(*b, z1), fr.world(*a, z1)], colour,
                     outward=fr.world(0, (a[1] + b[1]) / 2 * 0.8, (z0 + z1) / 2),
                     shader=shader)
        mid = len(pts) // 2
        for i in range(mid - 1):
            add_face(model, [fr.world(*pts[i], z1), fr.world(*pts[i + 1], z1),
                             fr.world(*pts[-2 - i], z1),
                             fr.world(*pts[-1 - i], z1)], colour,
                     outward=fr.world(0, 0, -9), shader=top_shader)
    slab(0.0, 0.24, (72, 82, 96), -0.02,
         curtain(fr, (70, 88, 110), WHITE, t=0.1, z=0.24))
    slab(0.24, 0.3, yellow, 0.035)
    slab(0.3, top, grey, 0.0, windows(
        fr, sheeting(fr, grey, pitch=0.13, depth=0.07), PANES, (118, 120, 126),
        t=0.17, z=0.25, z0=0.31, w=0.42, h=0.42, sill=0.34), felt(
            fr, (186, 184, 178)))
    slab(top, top + 0.05, shade(grey, 1.12), 0.012, None,
         felt(fr, (186, 184, 178)))
    for z in (0.8, 1.3):
        slab(z, z + 0.012, shade(grey, 0.82), 0.004)
    # The open escape stair in its steel cage, up the middle of the front.
    w, d, c = 0.13, 0.17, 0.25
    steel = (196, 200, 206)
    corners = [(hs, c - w), (hs + d, c - w), (hs + d, c + w), (hs, c + w)]
    n = 6
    for s, p in corners[1:3]:
        add_beam(model, fr.world(s, p, 0), fr.world(s, p, top + 0.12), 0.026,
                 steel)
    for k in range(n):
        z0, z1 = top * k / n, top * (k + 1) / n
        add_block(model, fr, hs, hs + d, c - w, c + w, z1 - 0.015, z1,
                  (120, 124, 130))
        a, b = (c - w, c + w) if k % 2 else (c + w, c - w)
        add_beam(model, fr.world(hs + d * 0.55, a, z0),
                 fr.world(hs + d * 0.55, b, z1), 0.05, (206, 130, 60))
        add_beam(model, fr.world(hs + d, a, z0), fr.world(hs + d, b, z1), 0.016,
                 steel)
        add_beam(model, fr.world(hs + d, b, z0), fr.world(hs + d, a, z1), 0.016,
                 steel)
    add_block(model, fr, hs - 0.1, hs + d + 0.01, c - w - 0.01, c + w + 0.01,
              top + 0.12, top + 0.15, shade(grey, 1.1))
    wall_sign(model, fr, "POST", (-0.55, hs), "p", 1, top - 0.24, dot=0.026,
              ink=(40, 40, 44), board=yellow, pad=1)
    roof_units(model, fr, ((0.0, -0.8), (-0.1, -0.35), (0.05, 0.75),
                           (-0.15, 1.0)), top + 0.05, size=0.09)
    add_block(model, fr, -0.25, 0.05, 0.1, 0.4, top + 0.05, top + 0.22,
              (120, 122, 126))
    for p in (-0.6, 0.6):
        add_beam(model, fr.world(-0.25, p - 0.25, top + 0.09),
                 fr.world(-0.25, p + 0.25, top + 0.09), 0.03, (206, 208, 210),
                 material=METAL)
    wall_quad(model, fr, (hs - 0.02, -0.65), (hs - 0.02, -0.4), 0.0, 0.2, 0.012,
              (150, 190, 210), (-1, 0))
    for p in (-1.05, 0.85):
        add_block(model, fr, 0.56, 0.61, p - 0.025, p + 0.025, 0.0, 0.1, yellow)
    truck(model, fr, 0.62, -0.95, a=90, cab=yellow, colour=yellow, length=0.42)
    for p in (-1.35, 1.35):
        street_lamp(model, fr, 0.45, p, 0.4)
    for k, (s, p) in enumerate(((0.62, -0.5), (0.66, 0.6), (0.6, 0.95))):
        person(model, fr, s, p, k=k)
    return model


def old_post():
    model = Model()
    fr = PAIR
    ground(model, yard(fr, (156, 152, 146), setts=0.09, zones=(
        (-0.8, 0.8, -1.8, -1.12, GRASS), (-0.8, 0.8, 1.12, 1.8, GRASS))), D21)
    cream, dark = (218, 196, 126), (84, 72, 72)
    base = masonry(fr, (150, 140, 124))
    lit = windows(fr, render_coat(fr, cream), PANES, (246, 236, 204), t=0.2,
                  z=0.3, z0=0.1, w=0.4, h=0.52, sill=0.28, top=0.7)
    side = along(fr, 0, 0, 90)

    def wing(f, s0, s1, p0, p1, ridge, hip):
        add_block(model, f, s0 - 0.012, s1 + 0.012, p0 - 0.012, p1 + 0.012, 0.0,
                  0.1, (150, 140, 124), side_shader=base)
        pitched(model, f, s0, s1, p0, p1, 0.7, ridge, lit, dark, z0=0.1,
                wall_colour=cream, hip=hip, over=0.055)
    wing(side, -1.05, 1.05, -0.34, 0.42, 1.08, 0.3)
    for p0, p1 in ((-0.98, -0.52), (0.52, 0.98)):
        wing(fr, -0.45, 0.48, p0, p1, 1.04, 0.2)
    add_block(model, fr, -0.432, 0.352, -1.062, 1.062, 0.4, 0.42,
              (240, 226, 178))
    for p in (-0.24, 0.0, 0.24):
        dormer(model, fr, 0.3, p, 0.72, 0, cream, dark, w=0.12, h=0.13)
    for s, p, h in ((-0.05, -0.6, 1.24), (-0.1, 0.55, 1.24), (0.05, 0.0, 1.2)):
        stack(model, fr, s, p, 0.9, h, colour=(150, 96, 76))
    # The porch between the wings.
    add_block(model, fr, 0.34, 0.56, -0.24, 0.24, 0.0, 0.06, (190, 182, 160))
    colonnade(model, fr, 0.53, -0.2, 0.2, 4, 0.06, 0.32, r=0.018,
              colour=(244, 236, 210))
    add_block(model, fr, 0.34, 0.57, -0.25, 0.25, 0.32, 0.37, (240, 226, 178))
    steps(model, fr, 0.56, 0.68, -0.12, 0.12, 0.06, (184, 178, 164), n=3)
    arch_door(model, fr, (0.34, -0.06), (0.34, 0.06), (-1, 0), 0.28,
              (84, 54, 38), (246, 236, 204))
    wall_sign(model, fr, "POST", (0.0, 0.57), "p", 1, 0.375, dot=0.0165,
              ink=(60, 44, 20), board=(240, 204, 60), pad=1)
    for s, p, h in ((0.3, 1.35, 0.62), (-0.3, 1.4, 0.7), (-0.2, -1.4, 0.75),
                    (0.4, -1.32, 0.45)):
        leafy(model, fr, s, p, h, seed=3, colour=(92, 146, 50))
    for p in (-0.75, 0.75):
        hedge(model, fr, 0.55, 0.61, p - 0.17, p + 0.17)
    for p in (-0.34, 0.34):
        lantern(model, fr, 0.68, p)
    add_block(model, fr, 0.62, 0.67, 0.5, 0.55, 0.0, 0.1, (240, 204, 60))
    for k, (s, p) in enumerate(((0.75, 0.1), (0.72, -0.5), (0.74, 0.62))):
        person(model, fr, s, p, k=k)
    return model


# --- Station hall -------------------------------------------------------------

def station_hall():
    model = Model()
    fr, hs, hp = P22
    ground(model, yard(fr, ASPHALT, zones=(
        (-1.25, 0.05, -1.25, 1.25, (172, 170, 164)),
        (0.85, 1.25, 0.1, 1.25, GRASS)),
        lines=[(0.3, 0.2 * k, 0.62, 0.2 * k, 0.014, LINE)
               for k in range(5)] + [(0.95, -1.2, 0.95, 0.0, 0.016, LINE)]),
           D22, plot_corners(fr, hs, hp))
    white, r = WHITE, 0.5
    cs, cp, n = -0.62, 0.0, 28
    band = curtain(fr, (110, 140, 176), WHITE, t=0.11, z=0.2, z0=0.04, bar=0.18)
    add_frustum(model, fr, cs, cp, r - 0.02, r - 0.02, 0.0, 0.26, (96, 120, 150),
                n=n, side_shader=curtain(fr, (90, 116, 150), WHITE, t=0.12,
                                         z=0.26))
    for k in range(4):
        z = 0.26 + 0.22 * k
        add_frustum(model, fr, cs, cp, r, r, z, z + 0.09, white, n=n)
        add_frustum(model, fr, cs, cp, r - 0.02, r - 0.02, z + 0.09, z + 0.22,
                    (110, 140, 176), n=n, side_shader=band)
    add_frustum(model, fr, cs, cp, r + 0.015, r + 0.015, 1.14, 1.27, white, n=n)
    add_frustum(model, fr, cs, cp, r - 0.04, r - 0.04, 1.2, 1.275,
                (206, 186, 172), n=n, top_shader=felt(fr, (206, 186, 172)))
    roof_units(model, fr, ((cs - 0.1, 0.15), (cs + 0.15, -0.1)), 1.275,
               size=0.08)
    # The shop wing on the left, awnings over its windows.
    flat_block(model, fr, -1.0, 0.5, -1.18, -0.62, 0.42, windows(
        fr, render_coat(fr, white), PANES, (170, 172, 176), t=0.2, z=0.4, w=0.6,
        h=0.46, sill=0.12, top=0.4), roof=(200, 184, 172), parapet=0.05,
        wall_colour=white, trim=WHITE)
    for k, c in enumerate(((210, 70, 50), (70, 140, 80), (230, 180, 60))):
        s = -0.05 + 0.2 * k
        add_face(model, [fr.world(s - 0.085, -0.62, 0.27),
                         fr.world(s + 0.085, -0.62, 0.27),
                         fr.world(s + 0.085, -0.5, 0.2),
                         fr.world(s - 0.085, -0.5, 0.2)], c,
                 outward=fr.world(s, -0.6, 0))
    wall_sign(model, fr, "SHOP", (-0.9, 0.5), "p", 1, 0.27, dot=0.0175,
              ink=WHITE, board=(210, 90, 40), pad=1)
    wall_quad(model, fr, (0.5, -1.1), (0.5, -0.7), 0.02, 0.22, 0.01,
              (110, 140, 170), (-1, 0))
    # The rental hall in blue glass on the right.
    blue = (104, 146, 204)
    add_block(model, fr, -1.05, 0.1, 0.62, 1.2, 0.0, 0.62, blue,
              side_shader=curtain(fr, blue, (206, 222, 238), t=0.13, z=0.2,
                                  bar=0.12, lit=0.3), material=GLASS,
              top_shader=felt(fr, (206, 192, 184)))
    for a in ((-1.05, 0.1, 0.62, 0.66), (-1.05, 0.1, 1.16, 1.2),
              (-1.05, -1.01, 0.62, 1.2), (0.06, 0.1, 0.62, 1.2)):
        add_block(model, fr, *a, 0.62, 0.67, WHITE)
    for q in (0.72, 0.96):
        wall_quad(model, fr, (0.1, q), (0.1, q + 0.18), 0.0, 0.24, 0.01,
                  (52, 64, 84), (-1, 0))
    wall_sign(model, fr, "RENT", (0.91, 0.1), "p", 1, 0.42, dot=0.0185,
              ink=(224, 36, 30), board=WHITE, pad=1)
    # Taxis, rental cars, a glass bus shelter.
    parked(model, fr, [(0.46, 0.1 + 0.2 * k) for k in range(4)], seed=6)
    for p in (-0.9, -0.5):
        motorcar(model, fr, 0.8, p, (240, 206, 40), a=90)
    motorcar(model, fr, 1.1, -0.8, (240, 206, 40), a=90)
    motorcar(model, fr, 0.8, 0.35, (190, 44, 38), a=90)
    f = along(fr, 0.25, -0.25)
    add_block(model, f, -0.06, 0.08, -0.16, 0.16, 0.19, 0.205, (70, 110, 90))
    for q in (-0.15, 0.15):
        add_beam(model, f.world(-0.05, q, 0), f.world(-0.05, q, 0.19), 0.014,
                 (70, 110, 90))
    add_block(model, f, -0.055, -0.045, -0.15, 0.15, 0.03, 0.18, (170, 200, 210),
              material=GLASS)
    bench(model, f, 0.0, 0.0)
    leafy(model, fr, 1.05, 0.35, 0.55, seed=2, colour=(130, 170, 50))
    poplar(model, fr, 1.05, 0.75, 0.55, colour=(72, 160, 56))
    poplar(model, fr, 1.05, 1.0, 0.45, colour=(72, 160, 56))
    for s, p, a in ((0.95, 0.08, 180), (0.2, -0.45, 0), (1.18, -1.15, 180)):
        street_lamp(model, fr, s, p, 0.45, a=a)
    for k, (s, p) in enumerate(((0.12, 0.1), (0.05, -0.35), (0.2, 0.45),
                                (0.35, -0.4), (0.0, 0.3), (0.6, -0.55),
                                (0.18, 0.8))):
        person(model, fr, s, p, k=k)
    return model


# --- Warehouse ----------------------------------------------------------------

def arrow(model, fr, wall, along_axis, a, b, z, colour, *, off=0.02, w=0.022):
    """An arrow painted on the wall plane at `wall`, from `a` to `b`."""
    inside = -1 if along_axis == "p" else -math.copysign(1, wall)

    def at(t, zz):
        o = wall - inside * off
        return fr.world(o, t, zz) if along_axis == "p" else fr.world(t, o, zz)
    back = at((a + b) / 2, z)
    n = (fr.world(1, 0, 0) if along_axis == "p" else
         fr.world(0, -inside, 0))
    o = fr.world(0, 0, 0)
    back = tuple(c - (q - e) for c, q, e in zip(back, n, o))
    d = math.copysign(0.07, b - a)
    add_face(model, [at(a, z - w), at(b - d, z - w), at(b - d, z + w),
                     at(a, z + w)], colour, outward=back)
    add_face(model, [at(b - d, z - 3 * w), at(b, z), at(b - d, z + 3 * w)],
             colour, outward=back)


def warehouse():
    model = Model()
    fr, hs, hp = P22
    ground(model, yard(fr, (166, 164, 158), lines=[
        (0.15, -0.12 + 0.32 * k, 1.0, -0.12 + 0.32 * k, 0.018,
         (226, 200, 60)) for k in range(5)]), D22, plot_corners(fr, hs, hp))
    white, blue = (222, 224, 226), (66, 116, 176)
    lit = windows(fr, sheeting(fr, white, pitch=0.1, depth=0.08), PANES,
                  (150, 156, 166), t=0.3, z=0.3, z0=0.3, w=0.45, h=0.36,
                  sill=0.34, top=0.6)
    top = 0.72
    # An L round the yard: a long bar behind and one down the left side.
    for s0, s1, p0, p1 in ((-1.18, -0.1, -1.18, 1.18), (-0.1, 1.05, -1.18, -0.38)):
        flat_block(model, fr, s0, s1, p0, p1, top, lit, roof=(190, 182, 172),
                   parapet=0.05, wall_colour=white, trim=blue)
        for z, h in ((0.24, 0.05), (0.62, 0.08)):
            add_block(model, fr, s0 - 0.006, s1 + 0.006, p0 - 0.006, p1 + 0.006,
                      z, z + h, blue)
    add_block(model, fr, -0.6, -0.06, -0.8, -0.42, top, top + 0.012,
              (190, 182, 172), top_shader=felt(fr, (190, 182, 172)))
    for k in range(4):
        q = -0.1 + 0.32 * k
        dock_door(model, fr, (-0.1, q + 0.03), (-0.1, q + 0.25), (-1, 0), 0.22)
    for k in range(3):
        q = 0.05 + 0.33 * k
        dock_door(model, fr, (q + 0.03, -0.38), (q + 0.25, -0.38), (0, -1), 0.22)
    # Big painted signs on the gable and the left wall.
    s = 1.056
    wall_quad(model, fr, (s, -1.12), (s, -0.44), 0.3, 0.61, 0.006, WHITE,
              (-1, 0))
    wall_sign(model, fr, "GOODS", (-0.78, s), "p", 1, 0.44, dot=0.0205, ink=blue,
              board=WHITE, off=0.01, pad=0)
    arrow(model, fr, s, "p", -1.02, -0.54, 0.37, blue)
    wall_quad(model, fr, (0.1, -1.186), (0.96, -1.186), 0.3, 0.61, 0.006, WHITE,
              (0, 1))
    wall_sign(model, fr, "OFFICE", (0.53, -1.186), "s", -1, 0.44, dot=0.0205,
              ink=blue, board=WHITE, off=0.01, pad=0)
    arrow(model, fr, -1.186, "s", 0.76, 0.3, 0.37, blue)
    # On the roof: skylights, air handlers, pipes, an aerial.
    for i in range(2):
        for j in range(4):
            f = along(fr, -0.95 + 0.2 * i, 0.1 + 0.19 * j)
            add_solid(model, [f.world(a, b, top) for a, b in
                              rect(-0.07, 0.07, -0.075, 0.075)],
                      [f.world(a, b, top + 0.07) for a, b in
                       rect(-0.07, -0.03, -0.075, 0.075)], (70, 74, 82))
    roof_units(model, fr, ((-0.9, -0.85), (0.3, -0.85), (0.75, -0.7),
                           (-0.4, 0.9)), top, size=0.09)
    add_beam(model, fr.world(-0.45, 0.25, top), fr.world(-0.45, 0.25, top + 0.35),
             0.014, (70, 72, 78))
    add_beam(model, fr.world(0.45, -1.0, top + 0.03),
             fr.world(0.45, -0.55, top + 0.03), 0.03, (150, 154, 158),
             material=METAL)
    truck(model, fr, 0.22, 0.34, a=0, cab=(60, 100, 170), colour=(226, 228, 230))
    truck(model, fr, 0.95, 0.6, a=90, cab=(186, 44, 38), colour=(200, 170, 90))
    for s, p, c in ((0.0, 0.0, (180, 140, 90)), (0.08, 0.98, (150, 170, 190)),
                    (0.05, 0.72, (180, 140, 90)), (0.2, 1.05, (180, 110, 70))):
        pallet(model, fr, s, p, c, w=0.05, h=0.075)
    forklift(model, fr, 0.5, 0.95, 120)
    for k, (s, p) in enumerate(((0.55, 0.1), (0.35, 0.75), (1.12, -0.2))):
        person(model, fr, s, p, k=k)
    street_lamp(model, fr, 1.15, 1.1, 0.5, a=200)
    return model


# --- Container cranes ---------------------------------------------------------

BLUE, YELLOW = (74, 134, 200), (244, 212, 30)


def concrete(fr, *, rails=()):
    lines = []
    for a, b, c, d in rails:
        lines += [(a, b, c, d, 0.1, (134, 130, 124)), (a, b, c, d, 0.032,
                                                      (168, 78, 44))]
    return yard(fr, CONCRETE, setts=0.42, blotch=0.2, lines=lines)


def container_crane():
    model = Model()
    fr = turned_frame(D13, 90)
    ground(model, concrete(fr, rails=[(-2.6, q, 2.6, q) for q in (-0.44, 0.44)]),
           D13)
    # The portal straddles the lane between the rails.
    c, h = 0.3, 1.05
    for q in (-0.44, 0.44):
        for d in (-0.24, 0.24):
            add_block(model, fr, c + d - 0.035, c + d + 0.035, q - 0.035,
                      q + 0.035, 0.07, h, BLUE, side_color=shade(BLUE, 0.92))
            for e in (-0.05, 0.05):
                add_frustum(model, along(fr, c + d + e, q), 0, 0, 0.028, 0.028,
                            0.0, 0.06, (50, 52, 58), n=8)
        add_block(model, fr, c - 0.32, c + 0.32, q - 0.04, q + 0.04, 0.05, 0.11,
                  BLUE)
        add_block(model, fr, c - 0.28, c + 0.28, q - 0.035, q + 0.035, h - 0.08,
                  h, BLUE)
        add_beam(model, fr.world(c - 0.24, q, 0.11),
                 fr.world(c + 0.24, q, h - 0.08), 0.022, shade(BLUE, 0.85))
    for d in (-0.12, 0.12):
        add_block(model, fr, c + d - 0.045, c + d + 0.045, -0.78, 0.78, h,
                  h + 0.11, YELLOW, side_color=shade(YELLOW, 0.92))
        for q in (-0.78, 0.76):
            add_block(model, fr, c - 0.12, c + 0.12, q, q + 0.02, h + 0.02,
                      h + 0.09, shade(YELLOW, 0.85))
    # Trolley, spreader and its box, the cab under the beam.
    t = -0.1
    add_block(model, fr, c - 0.17, c + 0.17, t - 0.1, t + 0.1, h + 0.11,
              h + 0.17, (90, 94, 100))
    add_block(model, fr, c - 0.08, c + 0.06, t - 0.06, t + 0.06, h + 0.17,
              h + 0.24, (150, 154, 160))
    for d in (-0.15, 0.15):
        for q in (-0.05, 0.05):
            add_beam(model, fr.world(c + d * 0.35, t + q * 0.7, h + 0.11),
                     fr.world(c + d, t + q, 0.62), 0.007, (50, 50, 54))
    add_block(model, fr, c - 0.2, c + 0.2, t - 0.06, t + 0.06, 0.6, 0.625, YELLOW)
    container(model, fr, c, t, (186, 84, 36), z=0.45)
    add_block(model, fr, c + 0.16, c + 0.28, 0.24, 0.38, h - 0.18, h - 0.04,
              (150, 190, 214), material=GLASS)
    add_block(model, fr, c + 0.155, c + 0.285, 0.235, 0.385, h - 0.04, h - 0.02,
              WHITE)
    container_stack(model, fr, -2.45, -0.31, 4, 4, high=3, seed=5)
    container_stack(model, fr, 1.3, -0.31, 2, 2, high=2, seed=9)
    truck(model, fr, 1.45, 0.17, a=0, cab=(190, 50, 40), load="flat",
          colour=(110, 114, 120), length=0.62)
    container(model, fr, 1.38, 0.17, (70, 120, 170), z=0.085, w=0.06)
    forklift(model, fr, -0.55, 0.1, 30)
    for k, (s, p) in enumerate(((0.95, -0.2), (0.85, 0.25), (-0.4, -0.25))):
        person(model, fr, s, p, k=k)
    for s, q in ((-1.7, 0.72), (1.75, -0.72)):
        street_lamp(model, fr, s, q, 0.62, a=-90 if q > 0 else 90)
    for s, q in ((-1.75, -0.72), (1.75, 0.72)):
        add_block(model, fr, s - 0.14, s + 0.14, q - 0.09, q + 0.09, 0.0, 0.2,
                  (222, 222, 218), side_shader=windows(
                      fr, render_coat(fr, (222, 222, 218)), PANES, BLUE, t=0.14,
                      z=0.2, w=0.5, h=0.4, sill=0.35))
        add_block(model, fr, s - 0.16, s + 0.16, q - 0.11, q + 0.11, 0.2, 0.22,
                  BLUE)
    return model


def quay_crane(model, fr, p):
    """A quayside crane at `p`, rails along `p`, its boom over the water
    at `+s` raised; everything stays above the quay's own tiles."""
    g, w, h = 0.36, 0.26, 1.2
    for s in (-g, g):
        for q in (-w, w):
            add_beam(model, fr.world(s, p + q, 0.08),
                     fr.world(s, p + q * 0.72, h), 0.062, BLUE)
            for e in (-0.05, 0.05):
                add_frustum(model, fr, s, p + q + e, 0.026, 0.026, 0.0, 0.06,
                            (50, 52, 58), n=8)
        add_beam(model, fr.world(s, p - w - 0.08, 0.09),
                 fr.world(s, p + w + 0.08, 0.09), 0.07, BLUE)
        add_beam(model, fr.world(s, p - w * 0.86, 0.62),
                 fr.world(s, p + w * 0.86, 0.62), 0.045, BLUE)
        add_beam(model, fr.world(s, p - w * 0.72, h), fr.world(s, p + w * 0.72, h),
                 0.05, BLUE)
    for q in (-w, w):
        add_beam(model, fr.world(-g, p + q * 0.86, 0.62),
                 fr.world(g, p + q * 0.86, 0.62), 0.045, BLUE)
        add_beam(model, fr.world(-g, p + q * 0.86, 0.62),
                 fr.world(g, p + q * 0.72, h), 0.03, BLUE)
    # The fixed girder over the quay, the machine house, the pylon.
    for q in (-0.1, 0.1):
        add_block(model, fr, -0.62, 0.46, p + q - 0.03, p + q + 0.03, h, h + 0.09,
                  BLUE)
        add_beam(model, fr.world(0.2, p + q, h + 0.09),
                 fr.world(0.4, p + q * 0.5, h + 0.62), 0.04, BLUE)
        add_beam(model, fr.world(0.4, p + q * 0.5, h + 0.62),
                 fr.world(-0.5, p + q, h + 0.09), 0.02, BLUE)
        # The boom, folded up from its hinge.
        a, b = fr.world(0.46, p + q, h + 0.05), fr.world(0.6, p + q, h + 1.0)
        add_beam(model, a, b, 0.055, BLUE)
        add_beam(model, fr.world(0.4, p + q * 0.5, h + 0.62),
                 fr.world(0.57, p + q, h + 0.78), 0.012, (60, 62, 68))
    for k in range(6):
        t = k / 5
        add_beam(model, fr.world(0.46 + 0.14 * t, p - 0.1, h + 0.05 + 0.95 * t),
                 fr.world(0.46 + 0.14 * t, p + 0.1, h + 0.05 + 0.95 * t), 0.02,
                 BLUE)
    add_beam(model, fr.world(0.4, p - 0.05, h + 0.62),
             fr.world(0.4, p + 0.05, h + 0.62), 0.03, BLUE)
    add_block(model, fr, -0.6, -0.3, p - 0.13, p + 0.13, h + 0.09, h + 0.25,
              WHITE, side_shader=sheeting(fr, WHITE))
    # The trolley with a box on its way to the stack.
    add_block(model, fr, -0.12, 0.12, p - 0.14, p + 0.14, h - 0.05, h, YELLOW)
    for a in (-0.06, 0.06):
        for q in (-0.15, 0.15):
            add_beam(model, fr.world(a * 0.7, p + q * 0.5, h - 0.05),
                     fr.world(a, p + q, 0.55), 0.007, (50, 50, 54))
    add_block(model, fr, -0.07, 0.07, p - 0.2, p + 0.2, 0.53, 0.555, YELLOW)
    container(model, along(fr, 0.0, p, 90), 0, 0, (190, 60, 44), z=0.38)
    add_block(model, fr, 0.14, 0.26, p + 0.14, p + 0.26, h - 0.17, h - 0.03,
              (150, 190, 214), material=GLASS)


def crane_span():
    model = Model()
    middle = turned_frame(D34, 120)
    # Each quay is one row of three tiles.
    for y, turn in ((0, 0), (3, 180)):
        centre = tile_centre(1, y)
        s, p = middle.local(*centre)
        fr = along(middle, s, p, turn)
        paint = concrete(fr, rails=((-0.36, -2.4, -0.36, 2.4),
                                    (0.36, -2.4, 0.36, 2.4)))
        for x in range(3):
            cx, cy = tile_centre(x, y)
            # A hair narrower than the row: a pixel of it on a middle tile
            # would keep that tile from being free.
            hexagon = []
            for k in range(6):
                a = k * math.pi / 3
                qs, qp = fr.local(cx + math.cos(a), cy + math.sin(a))
                hexagon.append(fr.world(qs * 0.96, qp, 0.0))
            for i in (0, 2):
                add_face(model, [hexagon[0], hexagon[i + 1], hexagon[i + 2],
                                 hexagon[(i + 3) % 6]], CONCRETE,
                         outward=(cx, cy, -9), shader=paint)
        quay_crane(model, fr, 0.0)
        stacked = along(fr, 0, 0, 90)
        if y == 0:
            container_stack(model, stacked, 0.85, -0.17, 4, 2, high=3, seed=3)
            add_block(model, fr, -0.45, 0.2, -2.1, -1.35, 0.0, 0.42,
                      (220, 222, 224), side_shader=windows(
                          fr, render_coat(fr, (220, 222, 224)), PANES, BLUE,
                          t=0.19, z=0.21, w=0.5, h=0.42, sill=0.34),
                      top_shader=felt(fr, (190, 186, 180)))
            add_block(model, fr, -0.47, 0.22, -2.12, -1.33, 0.42, 0.46, BLUE,
                      top_shader=felt(fr, (190, 186, 180)))
            roof_units(model, fr, ((-0.25, -1.9), (0.0, -1.55)), 0.46, size=0.07)
            add_beam(model, fr.world(0.1, -2.0, 0.46), fr.world(0.1, -2.0, 0.8),
                     0.012, (80, 82, 88))
        else:
            container_stack(model, stacked, -2.5, -0.17, 4, 2, high=3, seed=8)
            container_stack(model, stacked, 1.45, -0.17, 2, 2, high=2, seed=4)
            forklift(model, fr, 0.0, 1.0, 100)
            truck(model, fr, 0.62, 1.7, a=90, cab=(190, 50, 40), load="flat",
                  colour=(110, 114, 120), length=0.5)
        for k, (s, q) in enumerate(((0.1, 0.6), (-0.1, -0.6), (0.2, 0.75))):
            person(model, fr, s, q, k=k)
        for q in (-1.732, 1.732):
            street_lamp(model, fr, -0.75, q, 0.6)
        for k in range(6):
            add_frustum(model, fr, 0.47, -2.1 + 0.84 * k, 0.022, 0.028, 0.0, 0.05,
                        (60, 60, 64), n=8)
    return model


SITES = {
    "VictorianStation": Site("victorianstation", D21, victorian),
    "CunnersdorfStopBlg": Site("cunnersdorfstopblg", D21, cunnersdorf),
    "ModernPostOfficeLarge": Site("modernpostofficelarge", D21, modern_post,
                                  winter=True),
    "PostOfficeOldLarge": Site("postofficeoldlarge", D21, old_post,
                               winter=True),
    "hall_extended_station": Site("hall_extended_station", D22, station_hall,
                                  P22, winter=True),
    "modern_warehouse_big": Site("modern_warehouse_big", D22, warehouse, P22),
    "containercrane": Site("containercrane", D13, container_crane),
    "container_crane_span": Site("container_crane_span", D34, crane_span),
}


if __name__ == "__main__":
    main(SITES, STATIONS_DIR)
