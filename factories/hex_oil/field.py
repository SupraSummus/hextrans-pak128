"""The oil field: two green tanks, two beam pumps and two well masts within
a low wall; `s` runs towards the lower left of the picture, `p` towards the
lower right."""
from __future__ import annotations

import math

from tools.threed.building_kit import add_beam, wall_quad
from tools.threed.factory_kit import log
from tools.threed.plot import pipe
from tools.threed.props import along, lying_tank, plot_of, shade, street_lamp
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import add_block, add_face, add_frustum, add_solid
from tools.threed.special_colours import LAMP_WHITE, LAMP_YELLOW
from tools.threed.textures import masonry, weathered, yard

DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR = PLOT[0]
CURB = 0.16                 # height of the wall round the field
FLOOR = 0.09
TANK, TANK_ROOF = (18, 128, 80), (22, 160, 106)
WALKWAY = (104, 70, 60)
IRON = (66, 66, 70)
PAINT = (240, 226, 20)
VALVE = (206, 30, 34)


def oil_tank(model, s, p, r=0.59, h=1.08):
    """A green tank under a ribbed dome, a stair winding round its front."""
    add_frustum(model, FR, s, p, r, r, 0.0, h, TANK, n=32,
                side_shader=weathered(TANK, shade(TANK, 0.86), size=0.3))
    rings = ((1.01, 0.0), (0.8, 0.1), (0.46, 0.18), (0.0, 0.21))
    for (k0, z0), (k1, z1) in zip(rings, rings[1:]):
        add_frustum(model, FR, s, p, r * k0, r * k1, h + z0, h + z1, TANK_ROOF,
                    n=32, side_shader=speckle_shader(TANK_ROOF))

    def rim(k, a, z):
        return FR.world(s + r * k * math.cos(a), p + r * k * math.sin(a), h + z)
    for i in range(16):
        a = math.pi * i / 8
        add_beam(model, rim(1.0, a, 0.008), rim(0.8, a, 0.104), 0.014,
                 shade(TANK_ROOF, 0.8))
        add_beam(model, rim(0.8, a, 0.104), rim(0.46, a, 0.184), 0.014,
                 shade(TANK_ROOF, 0.8))
        add_beam(model, rim(0.44, a, 0.186), rim(0.44, a + math.pi / 8, 0.186),
                 0.016, (90, 200, 150))
    add_frustum(model, FR, s, p, 0.02, 0.02, h + 0.2, h + 0.23, IRON, n=6)
    # The stair, from the left of the front up to the eaves at its right.
    n = 26

    def step(k, i, z=0.0):
        a = math.radians(-60 + 210 * i / n)
        return rim(k, a, -0.42 + 0.2 * i / n + z)
    for i in range(n):
        for z, outward in ((0.0, -9.0), (-0.05, 9.0)):
            add_face(model, [step(1.0, i, z), step(1.15, i, z),
                             step(1.15, i + 1, z), step(1.0, i + 1, z)],
                     WALKWAY, outward=(*FR.world(s, p, 0)[:2], outward),
                     shader=speckle_shader(WALKWAY))
        add_face(model, [step(1.15, i, -0.05), step(1.15, i + 1, -0.05),
                         step(1.15, i + 1), step(1.15, i)], shade(WALKWAY, 0.8),
                 outward=FR.world(s, p, h - 0.4))
        add_beam(model, step(1.15, i, 0.07), step(1.15, i + 1, 0.07), 0.009,
                 WALKWAY)
        if i % 3 == 0:
            add_beam(model, step(1.15, i), step(1.15, i, 0.07), 0.009, WALKWAY)


def beam_pump(model, s, p):
    """A beam pump along `p`, larger than its yellow engine: the post at
    its back, the horse head over the well at its front."""
    f = along(FR, s, p, 90)

    def beam(a, b, w, colour=IRON):
        add_beam(model, f.world(*a), f.world(*b), w, colour)
    add_block(model, f, -0.45, 0.42, -0.2, 0.2, 0.0, FLOOR + 0.05, IRON)
    top = 0.95
    for q in (-0.07, 0.07):
        beam((-0.34, 2 * q, FLOOR), (-0.24, q * 0.5, top), 0.035)
        beam((0.02, 2 * q, FLOOR), (-0.24, q * 0.5, top), 0.035)
        beam((-0.36, q, 0.72), (-0.16, q, 0.72), 0.02)
        for x in (0.0, 0.26):
            beam((0.0 + x, 3 * q, FLOOR), (0.0 + x, 3 * q, 0.3), 0.014, PAINT)
    beam((-0.36, 0, top + 0.03), (0.52, 0, top - 0.05), 0.075)
    for q in (-0.05, 0.05):
        beam((0.12, q, 0.4), (0.05, q, top - 0.02), 0.022)
    # The horse head: a plate bent round the pivot.
    arc = [(0.5, 0.18), (0.56, 0.08), (0.585, -0.04), (0.57, -0.17),
           (0.51, -0.29), (0.46, -0.32)]
    for (x0, z0), (x1, z1) in zip(arc, arc[1:]):
        add_solid(model,
                  [f.world(x, q, top - 0.05 + z) for x, z, q in
                   ((0.44, z1, -0.03), (x1, z1, -0.03), (x1, z1, 0.03),
                    (0.44, z1, 0.03))],
                  [f.world(x, q, top - 0.05 + z) for x, z, q in
                   ((0.44, z0, -0.03), (x0, z0, -0.03), (x0, z0, 0.03),
                    (0.44, z0, 0.03))], IRON)
    beam((0.56, 0, 0.62), (0.56, 0, FLOOR), 0.012, (170, 170, 174))
    # The engine, its upright cylinder and the rails round it.
    add_block(model, f, -0.2, 0.12, -0.09, 0.09, 0.14, 0.24, PAINT)
    add_block(model, f, -0.18, -0.06, -0.07, 0.07, 0.24, 0.34, PAINT)
    lying_tank(model, along(f, 0.02, 0.0, 90), 0, 0, 0.26, 0.16, 0.085, PAINT,
               material=None)
    add_frustum(model, f, 0.18, 0.05, 0.06, 0.06, 0.12, 0.62, PAINT, n=14)
    for q in (-0.21, 0.21):
        for z in (0.23, 0.3):
            beam((-0.3, q, z), (0.42, q, z), 0.014, PAINT)
        for x in (-0.3, 0.42):
            beam((x, q, FLOOR), (x, q, 0.3), 0.018, PAINT)


def well_mast(model, p):
    """A yellow mast on the edge of the field, two raking legs behind it
    and a winch drum at its head."""
    s, z, top = 0.27, FLOOR, 2.04
    add_block(model, FR, s - 0.025, s + 0.025, p - 0.025, p + 0.025, z, top,
              PAINT)
    add_block(model, FR, s - 0.025, s + 0.025, p - 0.045, p - 0.025, z, top,
              (130, 130, 124))
    head = (s - 0.02, p, top - 0.04)
    for foot in ((-0.12, p - 0.75, z), (-0.16, p, z)):
        add_beam(model, FR.world(*head), FR.world(*foot), 0.03, PAINT)
    for t in (0.4, 0.66):
        a = [(h + (g - h) * t) for h, g in zip(head, (-0.12, p - 0.75, z))]
        b = [(h + (g - h) * t) for h, g in zip(head, (-0.16, p, z))]
        add_beam(model, FR.world(*a), FR.world(*b), 0.022, PAINT)
    for q in (-0.04, 0.0):
        add_beam(model, FR.world(s + q, p - 0.5, z + 0.02),
                 FR.world(s + q, p, z + 0.02), 0.025, PAINT)
    log(model, FR, s, p, top + 0.02, 0.13, 0.05, n=10, bark=(20, 130, 140),
        end=(16, 96, 104))
    add_beam(model, FR.world(s - 0.05, p, top + 0.08),
             FR.world(s + 0.05, p, top + 0.08), 0.03, (150, 30, 30))
    add_block(model, FR, s + 0.03, s + 0.055, p + 0.02, p + 0.05, top,
              top + 0.025, LAMP_YELLOW)
    # The blowout preventer at its foot.
    vs, vp = -0.12, p - 0.3
    add_block(model, FR, vs - 0.08, vs + 0.08, vp - 0.07, vp + 0.07, 0.0, 0.17,
              (62, 52, 86))
    for z0, z1, r in ((0.17, 0.4, 0.045), (0.24, 0.28, 0.065), (0.34, 0.37, 0.06)):
        add_frustum(model, FR, vs, vp, r, r, z0, z1, VALVE, n=10)
    pipe(model, FR, ((vs, vp, 0.26), (vs + 0.2, vp - 0.12, 0.26),
                     (vs + 0.3, vp - 0.12, 0.1)), 0.025, (170, 128, 60),
         material=None)


def oelfeld():
    model = Model()
    curb = (124, 120, 112)
    hs, hp = PLOT[1] - 0.01, PLOT[2] - 0.01
    w = 0.09
    stone = masonry(FR, curb, h=0.04, w=0.07, vary=0.5, joint=0.7)
    for plan in ((hs - w, hs, -hp, hp), (-hs, -hs + w, -hp, hp),
                 (-hs, hs, hp - w, hp), (-hs, hs, -hp, -hp + w)):
        add_block(model, FR, *plan, 0.0, CURB, curb, side_shader=stone,
                  top_shader=yard(FR, (96, 98, 100), grain=0.6))
    add_face(model, [FR.world(a, b, FLOOR) for a, b in
                     ((-hs, -hp), (hs, -hp), (hs, hp), (-hs, hp))], curb,
             outward=FR.world(0, 0, -1), shader=yard(
                 FR, (134, 136, 136), grain=0.8, blotch=0.3, zones=[
                     (-hs, hs, 0.0, hp, (88, 88, 108))], lines=[
                     (-hs, 0.05 + 0.11 * k, hs, 0.05 + 0.11 * k, 0.04,
                      (52, 52, 72)) for k in range(11)]))
    oil_tank(model, 0.62, -0.58)
    oil_tank(model, -0.52, -0.5)
    wall_quad(model, along(FR, 0.62, -0.58, -10), (0.595, -0.1), (0.595, 0.1),
              0.4, 0.58, 0.0, (178, 196, 206), (-1, 0))
    wall_quad(model, along(FR, 0.62, -0.58, -10), (0.595, -0.08), (0.595, 0.08),
              0.42, 0.56, 0.006, (30, 74, 118), (-1, 0))
    beam_pump(model, 0.9, 0.66)
    beam_pump(model, -0.94, 0.61)
    for p in (0.59, 1.13):
        well_mast(model, p)
    street_lamp(model, FR, 0.51, 0.87, 0.3, colour=(40, 30, 28),
                light=LAMP_WHITE)
    return model


