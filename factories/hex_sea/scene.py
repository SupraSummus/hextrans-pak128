"""3D models of pak128's oil rig and fish swarm for the hex grid.  Both
stand in open water, so neither has any ground: the engine's sea shows
between the rig's legs and round the fish.

`s` of the rig runs towards the side its original turned to the lower
right of the screen, `p` towards the upper right.

    python3 -m factories.hex_sea.scene
    python3 -m factories.hex_sea.scene --preview sheet.png
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from tools.threed.building_kit import add_beam, wall_quad
from tools.threed.factory_kit import lattice_tower
from tools.threed.props import (
    along, lying_tank, plot_of, ring_solid, shade, turned_frame)
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_spheroid, ngon)
from tools.threed.special_colours import WINDOW
from tools.threed.textures import seams, sheeting, weathered, yard

FACTORIES_DIR = Path(__file__).resolve().parent.parent


# --- Oil rig ------------------------------------------------------------------

RIG_DIMS = (3, 3)
RIG = plot_of(RIG_DIMS)[0]

STEEL = (152, 142, 142)     # the grey hull
RUST = (176, 118, 36)
DARK = (56, 48, 50)
GRATING = (92, 90, 112)
TIN = (182, 184, 190)
RED = (206, 88, 76)
ORANGE = (244, 126, 96)
TIMBER = (142, 88, 34)      # the cladding of the quarters
TIMBER_VEIN = (176, 72, 8)
TIMBER_EDGE = (222, 122, 30)
GIRDER = (128, 80, 48)
CONCRETE = (150, 150, 142)
YELLOW = (255, 252, 120)
CABLE = (108, 104, 104)

HULL = weathered(STEEL, RUST, size=0.11, share=0.33)
CLADDING = weathered(TIMBER, TIMBER_VEIN, size=0.16, share=0.5)
WEATHER_EDGE = weathered(TIMBER_EDGE, (232, 196, 150), size=0.05, share=0.42)


def block(model, plan, z0, z1, side, top=None, colour=STEEL):
    """A block of the rig on `plan`, `(s0, s1, p0, p1)`, `side` and `top`
    its paint."""
    add_block(model, RIG, *plan, z0, z1, colour, side_shader=side,
              top_shader=top)


def beams(model, points, w, colour, fr=RIG):
    """Beams end to end through `(s, p, z)` points."""
    for a, b in zip(points, points[1:]):
        add_beam(model, fr.world(*a), fr.world(*b), w, colour)


def outline(points, w, colour):
    """The lines of `textures.yard` that close `points` into a ring."""
    return [(*a, *b, w, colour) for a, b in zip(points, points[1:] + points[:1])]


def railing(model, s0, s1, p0, p1, z, h=0.05):
    for q in (h * 0.5, h):
        beams(model, [(s0, p0, z + q), (s1, p0, z + q), (s1, p1, z + q),
                      (s0, p1, z + q), (s0, p0, z + q)], 0.008, CABLE)


def floor(model, plan, z, top, edge=(136, 132, 130), *, t=0.07, rail=True):
    """A deck `t` thick with its upper side on `z`, its edge slatted."""
    block(model, plan, z - t, z, sheeting(RIG, edge, pitch=0.04, depth=0.45),
          top, edge)
    if rail:
        railing(model, *plan, z)


def container(model, s, p, z, colour):
    """A container along `p`, its near corner at `(s, p)`."""
    add_block(model, RIG, s, s + 0.13, p, p + 0.29, z, z + 0.125, colour,
              side_shader=sheeting(RIG, colour, pitch=0.03, depth=0.1))


def leg(model, foot, top, z, r=0.085):
    """A raking red leg out of the sea, a grey collar where it meets the
    deck."""
    def at(q):
        return tuple(a + (b - a) * q for a, b in zip(foot, top))
    for q0, q1, k, colour in ((0.0, 0.75, 1.0, RED), (0.75, 1.0, 1.12, STEEL)):
        ring_solid(model, RIG, ngon(*at(q0), r * k, 12), z * q0,
                   ngon(*at(q1), r * k, 12), z * q1, colour,
                   side_shader=weathered(colour, shade(colour, 0.7), share=0.3),
                   smooth=True)


def crane(model, s, p, z, turn, reach, boom):
    """A pedestal crane, its lattice boom, `boom` high, nearly upright:
    the tip is `reach` away, `turn` degrees from `s`."""
    f = along(RIG, s, p, turn)
    add_frustum(model, f, 0, 0, 0.055, 0.05, z, z + 0.15, (96, 90, 84), n=12)
    add_block(model, f, -0.1, 0.1, -0.08, 0.08, z + 0.15, z + 0.18,
              (104, 104, 108))
    y = z + 0.18
    add_block(model, f, -0.18, 0.08, -0.05, 0.05, y, y + 0.09, ORANGE)

    def at(q, k):
        """Point `q` of the way up corner `k` of the boom."""
        r = 0.036 * (1 - 0.7 * q)
        ds, dp = ((-r, -r), (r, -r), (r, r), (-r, r))[k % 4]
        return f.world(0.06 + (reach - 0.06) * q + ds, dp, y + 0.05 + boom * q)
    n = 15
    for k in range(4):
        add_beam(model, at(0, k), at(1, k), 0.017, ORANGE)
        for i in range(n):
            add_beam(model, at(i / n, k + i), at((i + 1) / n, k + i + 1), 0.012,
                     ORANGE)
    tip = (reach, 0.0, y + 0.05 + boom)
    beams(model, [(-0.16, 0, y + 0.09), (-0.14, 0, y + 0.3), tip], 0.008, CABLE,
          f)
    beams(model, [tip, (reach + 0.02, 0, y + 0.3)], 0.009, CABLE, f)
    add_block(model, f, reach, reach + 0.04, -0.02, 0.02, y + 0.27, y + 0.3, RED)


def upper_deck(model):
    """The crane deck: two landing squares, containers, the tower of
    machinery under it."""
    z = 1.9
    a, b = (-1.6, -1.0, -1.28, -0.67), (-1.6, -1.0, -0.53, 0.1)
    lines = [(-1.62, -0.6, -0.26, -0.6, 0.02, DARK)]
    for s0, s1, p0, p1 in (a, b):
        for ring in ([(s0, p0), (s1, p0), (s1, p1), (s0, p1)],
                     ngon((s0 + s1) / 2, (p0 + p1) / 2, 0.18, 16)):
            lines += outline(ring, 0.026, YELLOW)
    floor(model, (-1.63, -0.25, -1.33, 0.16), z, yard(
        RIG, CONCRETE, lines=lines, blotch=0.2), t=0.1)
    for s, p, colour in (
            (-0.57, -1.3, (206, 146, 20)), (-0.49, -0.95, (24, 178, 112)),
            (-0.66, -0.82, (164, 84, 86)), (-0.5, -0.28, (24, 178, 112)),
            (-0.65, -0.26, (164, 84, 86))):
        container(model, s, p, z, colour)
    crane(model, -1.02, -1.1, z, 180, 0.48, 1.7)
    crane(model, -0.98, 0.0, z, 90, 0.28, 1.87)
    block(model, (-1.0, -0.38, -1.1, 0.1), 1.0, z - 0.1, HULL)
    # The balcony on the outer side, a frame of girders under it, struts.
    floor(model, (-1.22, -0.4, -1.35, -1.0), 1.08, yard(
        RIG, (146, 122, 110), blotch=0.4), t=0.05)
    for q in range(4):
        p = -1.35 + 0.1 * q
        beams(model, [(-1.22, p, 0.8), (-0.4, p, 0.8)], 0.016, DARK)
    for q in range(8):
        s = -1.22 + 0.11 * q
        beams(model, [(s, -1.36, 0.8), (s, -1.02, 0.8)], 0.016, DARK)
    for s in (-1.5, -1.15):
        beams(model, [(s, -1.25, 1.8), (s + 0.38, -1.25, 1.08)], 0.022,
              (130, 92, 74))
    jib(model, [(-0.95, 1.83), (-0.76, 1.42), (-0.9, 1.14)], -1.35, arms=(1,))


def jib(model, points, p, arms=()):
    """A small orange derrick folded against the side at `p`: `points`
    `(s, z)` of its lattice, an arm along `p` at those of `arms`."""
    for q in (-0.018, 0.018):
        beams(model, [(s, p + q, z) for s, z in points], 0.016, ORANGE)
    for (s0, z0), (s1, z1) in zip(points, points[1:]):
        n = 6
        for k in range(n):
            t0, t1, q = k / n, (k + 1) / n, 0.018 * (-1) ** k
            beams(model, [(s0 + (s1 - s0) * t0, p + q, z0 + (z1 - z0) * t0),
                          (s0 + (s1 - s0) * t1, p - q, z0 + (z1 - z0) * t1)],
                  0.012, ORANGE)
    for k in arms:
        s, z = points[k]
        beams(model, [(s, p - 0.04, z), (s, p + 0.36, z)], 0.045, ORANGE)


def works(model):
    """The grey hulls and gratings between the decks."""
    grating = seams(RIG, GRATING, pitch=0.045)
    tin = seams(RIG, TIN, pitch=0.045)
    # The big tank house at the front left, with ribs and a hatch.
    s0, s1, p0, z0, z1 = -0.1, 0.92, -1.46, 0.5, 0.94
    block(model, (s0, s1, p0, -0.86), z0, z1, HULL,
          weathered(shade(STEEL, 1.1), RUST, size=0.12, share=0.3))
    for s in (0.24, 0.58):
        wall_quad(model, RIG, (s, p0), (s + 0.012, p0), z0, z1, 0.004,
                  shade(STEEL, 0.75), (0, 1))
    wall_quad(model, RIG, (0.4, p0), (0.48, p0), z0 + 0.08, z0 + 0.16, 0.006,
              (170, 200, 204), (0, 1))
    for s, p in ((0.0, -1.3), (0.25, -1.0), (0.7, -1.02), (0.8, -1.35)):
        add_block(model, RIG, s - 0.06, s + 0.06, p - 0.02, p + 0.02, z1,
                  z1 + 0.025, shade(STEEL, 0.75))
    # Decks behind it, and the dark works under the tower.
    floor(model, (-0.42, 0.75, -0.86, 0.3), 0.95, grating, rail=False)
    floor(model, (-0.85, -0.1, -1.35, -0.4), 0.52, grating)
    block(model, (-0.75, -0.1, -1.1, 0.2), 0.52, 1.0, sheeting(
        RIG, (62, 50, 44), pitch=0.05, depth=0.5), colour=DARK)
    # The tall tank house, handles up its flank, pipes over its roof.
    block(model, (-0.42, -0.12, -1.0, 0.22), 0.95, 1.67, HULL, grating)
    for z in (1.08, 1.3, 1.56):
        add_block(model, RIG, -0.12, -0.09, -0.92, -0.76, z, z + 0.035,
                  (170, 164, 170))
    for k, colour in enumerate((STEEL, (92, 132, 170), GIRDER, STEEL)):
        p = -0.4 + 0.17 * k
        beams(model, [(-0.44, p, 1.71), (-0.1, p, 1.71), (-0.1, p, 1.5)], 0.035,
              colour)
    # Tin-roofed sheds up to the derrick, louvres in the first.
    block(model, (-0.12, 0.16, -0.3, 0.05), 0.95, 1.46, HULL, tin)
    block(model, (-0.43, 0.2, 0.3, 1.14), 0.6, 1.47, HULL, tin)
    block(model, (0.2, 0.59, 0.92, 1.14), 0.6, 1.47, HULL, tin)
    for k in range(9):
        s = -0.36 + 0.055 * k
        for p, inward in ((0.3, 1), (1.14, -1)):
            wall_quad(model, RIG, (s, p), (s + 0.025, p), 1.33, 1.43, 0.006,
                      (206, 204, 202), (0, inward))
    floor(model, (-0.5, 0.59, 1.14, 1.26), 0.95, grating)


def derrick(model):
    """The drilling derrick: a lattice of two storeys with a cabin between
    them, drawn in to the crown block."""
    s, p, z = -0.14, 0.74, 1.47
    f = along(RIG, s, p)
    for a in (-0.25, 0.25):
        for b in (-0.25, 0.25):
            add_block(model, f, a - 0.045, a + 0.045, b - 0.045, b + 0.045, z,
                      z + 0.1, GIRDER)
    kw = dict(w=0.02, color=GIRDER)
    lattice_tower(model, f, 0, 0, 0.25, 0.217, 1.13, levels=6, z0=z, **kw)
    lattice_tower(model, f, 0, 0, 0.2, 0.145, 1.6, levels=9, z0=z + 1.33, **kw)
    lattice_tower(model, f, 0, 0, 0.145, 0.02, 0.26, levels=1, z0=z + 2.93, **kw)
    beams(model, [(0, 0, z), (0, 0, z + 3.2)], 0.035, shade(GIRDER, 0.8), f)
    coat = weathered(GIRDER, shade(GIRDER, 0.75), size=0.07)
    add_block(model, f, -0.24, 0.24, -0.24, 0.24, z + 1.1, z + 1.15, GIRDER,
              side_shader=coat)
    add_block(model, f, -0.255, 0.255, -0.255, 0.255, z + 1.15, z + 1.35,
              GIRDER, side_shader=coat, top_shader=speckle_shader(GIRDER))
    for turn in range(4):
        g = along(f, 0, 0, 90 * turn)
        for q in (-0.13, -0.07):
            wall_quad(model, g, (0.255, q), (0.255, q + 0.035), z + 1.2, z + 1.3,
                      0.006, (188, 188, 188), (-1, 0))
        add_block(model, g, 0.235, 0.26, 0.235, 0.26, z + 1.35, z + 1.365,
                  YELLOW)
    add_block(model, f, -0.035, 0.035, -0.035, 0.035, z + 3.15, z + 3.26,
              GIRDER)
    beams(model, [(0, 0, z + 3.26), (0, 0, z + 3.38)], 0.02, GIRDER, f)
    add_block(model, f, -0.014, 0.014, -0.014, 0.014, z + 3.36, z + 3.4, RED)


def helicopter(model, s, p, z):
    """A grey helicopter with red fins, its nose towards `-p`."""
    f = along(RIG, s, p, -90)
    grey, red = (196, 196, 210), (184, 30, 30)
    lying_tank(model, f, -0.02, 0, z + 0.1, 0.36, 0.06, grey, material=None)
    add_spheroid(model, f, 0.2, 0, z + 0.085, 0.066, grey, rings=5, n=10)
    add_block(model, f, 0.19, 0.25, -0.045, 0.045, z + 0.1, z + 0.14,
              (240, 246, 150))
    for q in (-0.05, 0.05):
        beams(model, [(-0.12, q, z + 0.015), (0.14, q, z + 0.015)], 0.014, DARK,
              f)
    beams(model, [(-0.2, 0, z + 0.12), (-0.32, 0, z + 0.17)], 0.04, grey, f)
    for x in (-0.3, 0.17):
        add_block(model, f, x - 0.035, x + 0.035, -0.02, 0.02, z + 0.14,
                  z + 0.23, red)
        beams(model, [(x - 0.24, -0.1, z + 0.24), (x + 0.24, 0.1, z + 0.24)],
              0.01, DARK, f)
        beams(model, [(x - 0.1, 0.24, z + 0.24), (x + 0.1, -0.24, z + 0.24)],
              0.01, DARK, f)


def quarters(model):
    """The clad block at the right: galleries stepping back up its near
    side, the landing pad over all of it."""
    dark = yard(RIG, DARK, blotch=0.5, grain=0.5)

    def gallery(plan, z, t=0.035):
        block(model, plan, z - t, z, WEATHER_EDGE, dark, TIMBER_EDGE)
    gallery((0.72, 1.7, -0.76, 0.92), 0.58, t=0.1)
    railing(model, 1.5, 1.7, 0.6, 0.92, 0.58)
    block(model, (0.3, 1.5, -0.6, 0.82), 0.58, 1.1, CLADDING, colour=TIMBER)
    block(model, (1.1, 1.5, -0.7, -0.6), 0.58, 1.1, CLADDING, colour=TIMBER)
    gallery((0.28, 1.52, -0.72, 0.84), 1.12)
    block(model, (0.3, 1.48, -0.55, 0.8), 1.12, 1.24, CLADDING, colour=TIMBER)
    gallery((0.28, 1.54, -0.58, 0.86), 1.27)
    block(model, (0.3, 1.46, -0.42, 0.78), 1.27, 1.42, CLADDING, colour=TIMBER)
    for s, wall, z in ((0.75, -0.55, 1.14), (0.75, -0.42, 1.3),
                       (0.98, -0.6, 0.64), (1.42, -0.7, 0.62)):
        wall_quad(model, RIG, (s - 0.05, wall), (s + 0.05, wall), z, z + 0.1,
                  0.006, (170, 180, 40), (0, 1))
        wall_quad(model, RIG, (s - 0.025, wall), (s + 0.05, wall), z, z + 0.1,
                  0.01, (190, 190, 190), (0, 1))
    for p in (-0.08, 0.1):
        wall_quad(model, RIG, (1.5, p), (1.5, p + 0.08), 0.64, 0.74, 0.006,
                  WINDOW, (-1, 0))
    for z in (0.76, 0.86, 0.96, 1.05):
        wall_quad(model, RIG, (1.5, 0.68), (1.5, 0.75), z, z + 0.04, 0.006,
                  (230, 246, 90), (-1, 0))
    # The landing pad.
    z, s0, s1, p0, p1 = 1.48, 0.22, 1.71, -0.51, 0.9
    cs, cp = 0.8, 0.33
    lines = outline([(s0, p0), (s1, p0), (s1, p1), (s0, p1)], 0.12,
                    (200, 128, 56))
    lines += outline(ngon(cs, cp, 0.37, 28), 0.045, YELLOW)
    block(model, (s0, s1, p0, p1), z - 0.055, z, WEATHER_EDGE, yard(
        RIG, (142, 150, 140), blotch=0.2, lines=lines), TIMBER_EDGE)
    helicopter(model, cs, cp - 0.04, z)
    for s, p in ((1.55, -0.4), (0.36, 0.76)):
        add_block(model, RIG, s - 0.045, s + 0.045, p - 0.035, p + 0.035, z,
                  z + 0.075, (228, 120, 30))
    jib(model, [(1.72, 0.62), (1.43, 0.885), (1.17, 1.11)], -1.0,
        arms=(0, 1, 2))


def substructure(model):
    """The red pontoon deck on its legs and the columns up to the hulls."""
    block(model, (-0.06, 1.5, -1.45, -0.36), 0.08, 0.15, weathered(
        RED, shade(RED, 0.7)), yard(RIG, (152, 76, 92), blotch=0.3, zones=[
            (-0.06, 1.5, -1.45, -1.3, (112, 104, 138)),
            (1.3, 1.5, -1.45, -0.36, (112, 104, 138))]), RED)
    columns = sheeting(RIG, (108, 100, 144), pitch=0.075, depth=0.85)
    block(model, (0.05, 0.92, -1.28, -0.45), 0.15, 0.5, columns, colour=DARK)
    block(model, (0.92, 1.42, -1.28, -0.45), 0.15, 0.38, columns, colour=DARK)
    floor(model, (0.93, 1.6, -1.42, -0.78), 0.45, weathered(
        shade(STEEL, 1.05), RUST, share=0.25))
    # The four legs of the pontoon, and three under the works behind.
    for foot, top, z in (
            ((1.57, -1.47), (1.5, -1.4), 0.4),
            ((-0.08, -1.45), (0.03, -1.36), 0.5),
            ((1.43, -0.37), (1.52, -0.5), 0.5),
            ((-0.08, -0.3), (0.0, -0.36), 0.5),
            ((0.88, 0.78), (0.8, 0.7), 0.56),
            ((-0.45, 1.0), (-0.35, 0.95), 0.62),
            ((-0.68, -0.2), (-0.62, -0.25), 0.54)):
        leg(model, foot, top, z)
    for p in (-1.08, -0.74):
        leg(model, (1.5, p), (1.5, p), 0.45, r=0.05)
    beams(model, [(1.5, -0.33, 0.12), (0.88, 0.76, 0.12), (-0.45, 0.98, 0.12),
                  (-0.68, -0.2, 0.12), (0.0, -0.36, 0.12)], 0.05, RED)
    add_block(model, RIG, 0.72, 1.12, -1.56, -1.45, 0.1, 0.13, STEEL)
    for k in range(5):
        s = 0.74 + 0.08 * k
        beams(model, [(s, -1.54, 0.1), (s, -1.54, 0.0)], 0.012, DARK)
    # Hoses from the crane deck down to the pontoon.
    for q in (-0.04, 0.0, 0.05):
        beams(model, [(-1.52 + q, -1.3, 1.8), (-1.32 + q, -1.36, 1.3),
                      (-1.12 + q, -1.4, 0.9), (-0.97 + q, -1.42, 0.55),
                      (-0.81 + q, -1.42, 0.31 + q), (-0.6, -1.42, 0.18 + q),
                      (-0.42, -1.42, 0.17 + q), (0.0, -1.4, 0.29 + q)], 0.009,
              CABLE)


def oil_rig():
    model = Model()
    for part in (substructure, works, upper_deck, derrick, quarters):
        part(model)
    return model


# --- Fish swarm ---------------------------------------------------------------

SWARM_DIMS = (2, 3)
SWARM = turned_frame(SWARM_DIMS, 0)
SWARM_PHASES = 4
FISH = 0.19                 # nose to tail
BACK, FLANK, BELLY = (96, 48, 26), (236, 180, 76), (222, 208, 176)
SPRAY = (222, 230, 244)


def fish(model, fr, s, p, a, rise, tilt):
    """A fish curved in its leap along `a`: its middle `rise` up, its nose
    `tilt` degrees over the water.  What is under water is not drawn."""
    f = along(fr, s, p, a)
    ux, uz = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))

    def at(d, q, h):
        """`d` along the body, `q` across it, `h` up from its axis."""
        h -= 0.7 * d * d / FISH
        return f.world(d * ux - h * uz, q, max(0.0, rise + d * uz + h * ux))
    # Distance from the middle and thickness, in shares of the length.
    prof = ((0.5, 0.02), (0.36, 0.11), (0.08, 0.15), (-0.24, 0.09),
            (-0.4, 0.035), (-0.55, 0.11))
    n = 8
    for k, ((d0, r0), (d1, r1)) in enumerate(zip(prof, prof[1:])):
        for i in range(n):
            g, h = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            pts = [at(d * FISH, 0.6 * r * FISH * math.cos(b),
                      r * FISH * math.sin(b))
                   for d, r, b in ((d0, r0, g), (d0, r0, h), (d1, r1, h),
                                   (d1, r1, g))]
            if max(v[2] for v in pts) == 0.0:
                continue
            up = math.sin((g + h) / 2)
            add_face(model, pts, BACK if up > 0.5 or k == 4 else
                     BELLY if up < -0.5 or k == 0 else FLANK,
                     outward=at((d0 + d1) / 2 * FISH, 0, 0))


def spray(model, fr, s, p, flecks, size):
    """Broken water: a few flecks, longer than wide."""
    for ds, dp in flecks:
        add_block(model, fr, s + ds - size, s + ds + size, p + dp - 0.014,
                  p + dp + 0.014, 0.0, 0.012, SPRAY)


def fish_swarm(phase):
    """Fish leap one after another: up, down, in with a splash, gone but
    for some drops."""
    model = Model()
    rng = random.Random(12)
    places = []
    while len(places) < 21:
        s, p = rng.uniform(-1.05, 1.05), rng.uniform(-1.9, 1.9)
        if all(math.dist((s, p), q) > 0.42 for q in places):
            places.append((s, p))
    for k, (s, p) in enumerate(places):
        a = rng.uniform(-28, 28)
        f = along(SWARM, s, p, a)
        step = (phase + k) % 4
        if step == 0:
            fish(model, f, -0.12, 0, 0, 0.11, 48)
        elif step == 1:
            fish(model, f, 0.0, 0, 0, 0.11, -42)
        elif step == 2:
            fish(model, f, 0.1, 0, 0, -0.03, -80)
            spray(model, f, 0.1, 0, ((-0.06, -0.03), (0.04, -0.045),
                                     (0.09, 0.02)), 0.018)
        else:
            spray(model, f, 0.1, 0, ((-0.1, 0.02), (-0.05, -0.05), (0.02, 0.05),
                                     (0.07, 0.0), (0.08, -0.06)), 0.009)
    return model


SITES = {
    "Oelbohrinsel": Site("oelbohrinsel", RIG_DIMS, oil_rig),
    "fish_swarm": Site("fish_swarm", SWARM_DIMS, fish_swarm,
                       phases=SWARM_PHASES, frame_ms=100),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
