"""3D models of pak128's multi-tile town sights for the hex grid: the
fire station, four schools, the library of Sainte-Genevieve, the Unite
d'habitation, two churches, the walled museum and the court house; the
court house, the Unite and the schools in modules of their own.

Each stands on its plot (`props.PLOTS`, `FIRE_PLOT`, the `PLOT` of its
module), `s` towards its front, and is read off its original, `x` px to
the right of the middle of the footprint and `y` px below it:

    x = 51.6 (p - s)    y = 25.4 (p + s) - 63.5 z    front on the S side
    x = 51.6 (s + p)    y = 25.4 (s - p) - 63.5 z    on the E: Unite, museum

`tools/threed/square_diff.py` lays the two over each other.

    python3 -m special_buildings.hex_city_sights.scene [NAME...]
    python3 -m special_buildings.hex_city_sights.scene --preview out.png
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from special_buildings.hex_city_sights import (
    court, elementary, high_school, high_school_2, radiant)
from tools.threed.building_kit import add_beam, ground, wall_quad
from tools.threed.laid import gravel, hipped, slates, smooth, tiles
from tools.threed.panes import SomeLit
from tools.threed.plot import COBBLE, SETTS, on_wall
from tools.threed.props import (
    along, fir, flat_block, hedge, lantern, leafy, motorcar, person, pitched,
    plot_of, poplar, rect, ring_solid, shade, shrub, turned_frame, vaulted,
    wheels)
from tools.threed.render import GLASS, Model
from tools.threed.shaders import speckle_shader
from tools.threed.sights import (
    arch_door, colonnade, cross, ring_crenels, steps)
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_roof, add_solid, add_spheroid)
from tools.threed.special_colours import (
    LAMP_YELLOW, WINDOW, WINDOW_LILAC)
from tools.threed.square_diff import sides
from tools.threed.textures import (
    curtain, glazing, masonry, render_coat, seams, sheeting, windows,
    yard)

SPECIAL_DIR = Path(__file__).resolve().parent.parent

GRASS = (94, 134, 58)
PANES = (58, 74, 104)
WHITE = (234, 232, 226)
SLATE = (82, 90, 96)

D22, D32, D33 = (2, 2), (3, 2), (3, 3)
P22 = plot_of(D22)


def low_wall(model, fr, s0, s1, p0, p1, h, colour, shader):
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, colour, side_shader=shader)
    add_block(model, fr, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01, h,
              h + 0.018, shade(colour, 1.12))


def cornice(model, fr, s0, s1, p0, p1, z, colour, *, out=0.02, h=0.03):
    add_block(model, fr, s0 - out, s1 + out, p0 - out, p1 + out, z, z + h,
              colour)


# --- Fire station -------------------------------------------------------------

D12 = (1, 2)
FIRE = turned_frame(D12, 90)
FIRE_PLOT = (FIRE, 1.24, 0.6)


def fire_engine(model, fr, s, p, a=0.0):
    """Red all over, a cab before and a ladder on a rack above its back."""
    f = along(fr, s, p, a)
    red = (255, 26, 44)
    add_block(model, f, -0.17, 0.17, -0.058, 0.058, 0.03, 0.12, red,
              side_color=shade(red, 0.85))
    add_block(model, f, -0.171, 0.171, -0.0595, 0.0595, 0.062, 0.07, WHITE)
    add_block(model, f, 0.09, 0.165, -0.055, 0.055, 0.12, 0.155, PANES,
              material=GLASS)
    add_block(model, f, 0.085, 0.17, -0.058, 0.058, 0.155, 0.165, red)
    add_block(model, f, 0.11, 0.13, -0.03, 0.03, 0.165, 0.18, (70, 130, 230))
    steel = (226, 228, 232)

    def rung(a, b):
        add_beam(model, f.world(*a), f.world(*b), 0.014, steel)
    for q in (-0.03, 0.03):
        rung((-0.19, q, 0.15), (0.09, q, 0.185))
    for k in range(6):
        t = -0.17 + 0.048 * k
        rung((t, -0.03, 0.153 + 0.006 * k), (t, 0.03, 0.153 + 0.006 * k))
    wheels(model, f, (-0.11, 0.1), 0.058, 0.03)


def casements(model, f, at, w, z0, z1, *, frame=WHITE, glass=WINDOW, n=2):
    """Windows of `n` lights at `at` along the wall whose foot is the `p`
    axis of `f`, `s` pointing out of it."""
    rim = 0.012
    lights = np.linspace(-w / 2, w / 2, n + 1)
    for t in at:
        wall_quad(model, f, (0, t - w / 2), (0, t + w / 2), z0, z1, 0.005, frame,
                  (-1, 0))
        for a, b in zip(lights, lights[1:]):
            wall_quad(model, f, (0, t + a + rim), (0, t + b - rim), z0 + rim,
                      z1 - rim, 0.009, glass, (-1, 0))


def lean_to(model, fr, s0, s1, p0, p1, za, zb, wall, roof, *, over=0.07):
    """A block whose roof rises from `za` at `s0` to `zb` at `s1`."""
    ring_low = rect(s0, s1, p0, p1)
    add_solid(model, [fr.world(s, p, 0) for s, p in ring_low],
              [fr.world(s, p, za if s == s0 else zb) for s, p in ring_low],
              roof, side_shader=wall)
    slope = over * (zb - za) / (s1 - s0)
    side = along(fr, 0, 0, 90)
    add_roof(model, side, p0 - over, p1 + over, -s1 - over, -s0 + over,
             zb + slope, za - slope, 0.025, roof, shader=gravel(fr, roof))


def firestation():
    model = Model()
    fr = FIRE
    ground(model, FIRE_PLOT, yard(fr, COBBLE, **SETTS, zones=(
        (0.15, 1.24, 0.19, 0.6, (152, 142, 118)),
        (0.15, 1.24, 0.19, 0.4, (136, 102, 106)),
        (-0.42, -0.16, -0.6, 0.3, (172, 140, 124)),
        (-1.18, -0.8, 0.2, 0.56, (44, 72, 28))),
        lines=[(s, q, s, q + 0.03, 0.016, (240, 220, 40))
               for s in (0.54, 0.91) for q in np.arange(0.22, 0.6, 0.05)]))
    boards, green, blue = (158, 86, 66), (194, 200, 150), (56, 92, 136)
    timber = sheeting(fr, boards, pitch=0.035, depth=0.2)
    side = along(fr, 0, 0, 90)

    def walls(wx, wy, sx, sy, wz):
        rgb, keep = timber(wx, wy, sx, sy, wz)
        up, _ = plaster(wx, wy, sx, sy, wz)
        return np.where((wz > 0.27)[:, None], up, rgb), keep
    walls.wants_z = True
    plaster = render_coat(fr, green)

    # The engine hall, its roof rising to the three doors.
    lean_to(model, side, -0.43, 0.19, -1.22, -0.17, 0.24, 0.39, walls, blue)
    door = along(fr, 0, 0.19, 90)
    for s, open_ in ((1.03, True), (0.7, True), (0.37, False)):
        wall_quad(model, door, (0, -s - 0.14), (0, -s + 0.14), 0.0, 0.27,
                  0.005, (170, 176, 176), (-1, 0))
        wall_quad(model, door, (0, -s - 0.12), (0, -s + 0.12), 0.0, 0.25,
                  0.009, (64, 58, 66) if open_ else (226, 218, 200), (-1, 0))
        casements(model, door, (-s,), 0.1, 0.29, 0.34)
    casements(model, along(fr, 1.22, 0, 0), (-0.24, -0.03), 0.15, 0.09, 0.26)
    casements(model, along(fr, 0, -0.43, -90), (0.4, 0.7, 1.0), 0.15, 0.09,
              0.2)
    fire_engine(model, fr, 1.0, 0.25, 90)
    fire_engine(model, fr, 0.68, 0.22, 90)
    motorcar(model, fr, 0.34, 0.42, (236, 236, 232), a=90, kind="van")
    # The siren on the roof: a ring of horns.
    for k in range(8):
        a = k * math.pi / 4
        s, q = 0.51 + 0.09 * math.cos(a), -0.02 + 0.09 * math.sin(a)
        add_beam(model, fr.world(0.51, -0.02, 0.44), fr.world(s, q, 0.44),
                 0.016, (40, 42, 46))
        add_spheroid(model, fr, s, q, 0.44, 0.026, WHITE, rings=4, n=8)
    add_beam(model, fr.world(0.51, -0.02, 0.33), fr.world(0.51, -0.02, 0.47),
             0.03, (40, 42, 46))
    # The quarters behind, their roof falling to the back.
    lean_to(model, fr, -1.05, -0.42, -0.54, 0.47, 0.28, 0.44, walls, blue)
    for deg, s, q, at in ((0, -0.42, 0, (-0.4, -0.04)),
                          (180, -1.05, 0, (-0.3, 0.1, 0.4)),
                          (-90, 0, -0.54, (-0.85, -0.6)),
                          (90, 0, 0.47, (0.95,))):
        f = along(fr, s, q, deg)
        casements(model, f, at, 0.13, 0.09, 0.21)
        if deg == 0:
            casements(model, f, at, 0.13, 0.31, 0.38)
    top = (-0.66, -0.4, 0.38)
    add_beam(model, fr.world(*top), fr.world(-0.66, -0.4, 0.83), 0.014,
             (54, 56, 60))
    for k in range(3):
        a = 2 * math.pi * k / 3
        add_beam(model, fr.world(-0.66 + 0.11 * math.cos(a),
                                 -0.4 + 0.11 * math.sin(a), 0.36),
                 fr.world(-0.66, -0.4, 0.72), 0.01, (170, 172, 170))
    # The hose tower: a storey of boards, four of plaster.
    s0, s1, q0, q1 = -0.8, -0.42, 0.18, 0.55
    add_block(model, fr, s0, s1, q0, q1, 0.0, 0.25, boards, side_shader=timber)
    add_block(model, fr, s0, s1, q0, q1, 0.25, 1.3, green, side_shader=plaster)
    for k in range(1, 5):
        cornice(model, fr, s0, s1, q0, q1, 0.25 * k - 0.007, (206, 142, 60),
                out=0.004, h=0.014)
    ms, mq = (s0 + s1) / 2, (q0 + q1) / 2
    for deg in (0, 90, 180, -90):
        f = along(fr, ms, mq, deg)
        f = along(f, 0.19 if deg in (0, 180) else 0.185, 0)
        for k in range(5):
            if deg or k == 4:
                casements(model, f, (0.0,), 0.1, 0.25 * k + 0.1, 0.25 * k + 0.18)
    hose = along(fr, s1, mq, 0)
    wall_quad(model, hose, (0, -0.03), (0, 0.03), 0.62, 1.2, 0.008,
              (126, 122, 124), (-1, 0))
    wall_quad(model, hose, (0, -0.03), (0, 0.0), 1.02, 1.2, 0.012,
              (190, 50, 46), (-1, 0))
    wall_quad(model, hose, (0, -0.05), (0, 0.06), 0.0, 0.24, 0.008,
              (30, 110, 66), (-1, 0))
    steps(model, fr, s1, s1 + 0.12, 0.26, 0.46, 0.05, (120, 84, 78), n=3)
    ring_solid(model, fr, rect(s0 - 0.07, s1 + 0.07, q0 - 0.07, q1 + 0.07), 1.3,
               [(ms, mq)] * 4, 1.47, blue, side_shader=smooth(fr, blue))
    add_block(model, fr, s0 - 0.07, s1 + 0.07, q0 - 0.07, q1 + 0.07, 1.28, 1.3,
              shade(blue, 0.8))
    person(model, fr, -0.25, -0.2, k=0)
    person(model, fr, 0.85, 0.5, k=4)
    return model


# --- Library ------------------------------------------------------------------

def library():
    model = Model()
    fr, hs, hp = P22
    lane = (104, 114, 110)
    ground(model, P22, yard(fr, (112, 104, 40), blotch=0.3, zones=(
        (1.21, 1.25, -1.25, 1.25, lane), (0.2, 0.55, -0.25, 1.2, lane),
        (-1.1, 0.5, -0.12, 0.22, lane), (-0.75, -0.45, -0.7, 0.0, lane))))
    cream, white = (312, 270, 238), (312, 288, 271)
    s0, s1, w = 0.51, 1.21, 1.21
    # Slits below, the arcade of the reading room above, a low hipped roof.
    add_block(model, fr, s0, s1, -w, w, 0.0, 0.26, white,
              side_shader=render_coat(fr, white, stain=0.04))
    add_block(model, fr, s0, s1, -w, w, 0.26, 0.54, cream,
              side_shader=render_coat(fr, cream, stain=0.04))
    cornice(model, fr, s0, s1, -w, w, 0.25, WHITE, out=0.012, h=0.02)
    cornice(model, fr, s0, s1, -w, w, 0.53, (226, 230, 232), out=0.03, h=0.025)
    hipped(model, [fr.world(*q, 0.55) for q in rect(s0, s1, -w, w)],
           [fr.world(*q, 0.73) for q in rect(s0 + 0.35, s1 - 0.35, -w + 0.35,
                                             w - 0.35)], SLATE, slates)
    mid = (s0 + s1) / 2
    for deg, s, p, n, length in ((0, s1, 0, 14, 2 * w), (180, s0, 0, 14, 2 * w),
                                 (90, mid, w, 4, s1 - s0),
                                 (-90, mid, -w, 4, s1 - s0)):
        f = along(fr, s, p, deg)
        bay = length / n
        for k in range(n):
            c = (k + 0.5) * bay - length / 2
            raised_arch(model, f, (0, c - 0.054), (0, c + 0.054), (-1, 0), 0.33,
                        0.48, (66, 84, 88), WHITE)
            # The lamps of the reading room show in the head of the arch.
            wall_quad(model, f, (0, c - 0.024), (0, c + 0.024), 0.42, 0.45,
                      0.014, WINDOW, (-1, 0))
            wall_quad(model, f, (0, c - bay / 2 - 0.012),
                      (0, c - bay / 2 + 0.012), 0.27, 0.53, 0.008,
                      (226, 214, 204), (-1, 0))
            if deg != 0 or abs(c) > 0.1:
                wall_quad(model, f, (0, c - 0.02), (0, c + 0.02), 0.08, 0.18,
                          0.006, (52, 70, 76), (-1, 0))
    arch_door(model, fr, (s1, -0.055), (s1, 0.055), (-1, 0), 0.22,
              (30, 28, 30), WHITE)
    for p in (-0.11, 0.11):
        add_beam(model, fr.world(s1, p, 0.2), fr.world(s1 + 0.03, p, 0.2), 0.012,
                 (30, 28, 30))
        add_spheroid(model, fr, s1 + 0.03, p, 0.175, 0.02, LAMP_YELLOW,
                     rings=4, n=8)
    # The wing into the garden.
    pitched(model, fr, -0.47, 0.5, -0.64, -0.19, 0.18, 0.3,
            windows(fr, render_coat(fr, cream), WINDOW, WHITE, t=0.19,
                    z=0.18, w=0.24, h=0.5, sill=0.3), (112, 120, 120),
            wall_colour=cream)
    # The garden wall; railings on it along the back.
    for a in ((-1.24, -1.2, -1.24, 1.24), (-1.2, 0.08, 1.2, 1.24),
              (0.24, s0, 1.2, 1.24), (-1.2, s0, -1.24, -1.2)):
        low_wall(model, fr, *a, 0.12, WHITE, render_coat(fr, WHITE))
    for a, b in (((-1.22, -1.22), (-1.22, 1.22)), ((-1.22, 1.22), (-0.75, 1.22)),
                 ((-1.22, -1.22), (0.5, -1.22))):
        n = round(math.dist(a, b) / 0.06)
        for k in range(n + 1):
            s, p = (a[i] + (b[i] - a[i]) * k / n for i in (0, 1))
            add_beam(model, fr.world(s, p, 0.12), fr.world(s, p, 0.22), 0.014,
                     (58, 42, 36))
        add_beam(model, fr.world(*a, 0.19), fr.world(*b, 0.19), 0.012,
                 (58, 42, 36))
    dark, olive = (46, 92, 40), (62, 96, 38)
    for k, (s, p, h, colour) in enumerate((
            (-0.26, 0.82, 0.98, dark), (-0.75, 1.0, 0.58, dark),
            (-0.95, -0.54, 0.62, olive), (-0.7, -0.92, 0.6, olive),
            (-0.15, -0.95, 0.52, olive), (-1.0, 0.6, 0.55, dark))):
        leafy(model, fr, s, p, h, seed=k, colour=colour)
    for s, p in ((-0.75, -0.3), (-0.74, 0.32), (-0.35, -0.8)):
        poplar(model, fr, s, p, 0.36, colour=(92, 160, 24))
    for s, p in ((0.02, 1.08), (-0.1, 0.3), (-0.5, 0.3), (-0.9, 0.3)):
        lantern(model, fr, s, p, 0.24)
    for k, (s, p) in enumerate(((0.35, 0.3), (-0.3, 0.05))):
        person(model, fr, s, p, k=k)
    return model


def raised_arch(model, fr, a, b, inward, z0, z1, colour, surround):
    """A round-headed window in the wall from `a` to `b`."""
    length = math.dist(a, b)
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
    n = (-inward[0], -inward[1])
    for grow, c, off in ((0.016, surround, 0.006), (0.0, colour, 0.011)):
        r = length / 2 + grow
        z = z1 - length / 2
        pts = [(-r, z0 - grow), (r, z0 - grow)] + [
            (r * math.cos(math.pi * k / 6), z + r * math.sin(math.pi * k / 6))
            for k in range(7)]
        world = [fr.world(mid[0] + d[0] * t + n[0] * off,
                          mid[1] + d[1] * t + n[1] * off, zz) for t, zz in pts]
        inside = fr.world(mid[0] - n[0], mid[1] - n[1], z0)
        for k in range(1, len(world) - 1, 2):
            add_face(model, [world[0], world[k], world[k + 1],
                             world[min(k + 2, len(world) - 1)]], c,
                     outward=inside)


# --- Churches -----------------------------------------------------------------

def church_05():
    model = Model()
    fr, hs, hp = P22
    pink = (150, 116, 110)
    lawn = (108, 138, 58)
    zebra = [(1.02, q, 1.24, q, 0.045, (190, 188, 176))
             for q in np.arange(-1.0, -0.3, 0.13)]
    ground(model, P22, yard(fr, COBBLE, **SETTS, zones=(
        (-1.25, 1.12, 0.17, 0.42, pink), (-1.25, 1.12, 0.42, 1.25, lawn),
        (-0.25, 0.0, 0.42, 1.25, pink), (0.2, 0.62, 0.53, 0.97, (166, 166, 156))),
        discs=[(-0.7, q, 0.24, (54, 104, 214)) for q in (0.55, 0.8, 1.02)],
        lines=zebra))
    stone, edge = (222, 180, 126), (190, 122, 52)
    red, brown, iron = (178, 78, 80), (150, 126, 104), (44, 36, 36)
    mid = -0.63
    wall = masonry(fr, stone, h=0.03, w=0.06, vary=0.26)

    def barrel(f, s0, s1, p, r, eave, rise):
        """A vault of half width `r` about `p`, ochre round its front."""
        vaulted(model, f, s0, s1, p - r, p + r, eave, rise, wall, red,
                wall_colour=stone, n=16, tiles=seams)
        vaulted(model, f, s1 - 0.01, s1 + 0.005, p - r - 0.012, p + r + 0.012,
                eave, rise + 0.012, wall, edge, wall_colour=stone, n=16)

    # Three vaults step down to the door, two half vaults lean on them.
    barrel(fr, 0.08, 0.64, mid, 0.54, 0.5, 0.55)
    barrel(fr, 0.6, 0.86, mid, 0.42, 0.56, 0.44)
    barrel(fr, 0.8, 1.02, mid, 0.18, 0.68, 0.18)
    side = along(fr, 0, 0, 90)
    for a, b in ((-0.42, -0.1), (-1.16, -0.84)):
        vaulted(model, side, a, b, -0.98, -0.32, 0.24, 0.3, wall, red,
                wall_colour=stone, n=14, tiles=seams)
        casements(model, along(fr, 0.98, (a + b) / 2, 0), (-0.07, 0.07), 0.06,
                  0.08, 0.2, frame=edge, glass=(120, 104, 90), n=1)
    front = along(fr, 1.02, mid, 0)
    arch_door(model, front, (0, -0.13), (0, 0.13), (-1, 0), 0.8, (64, 58, 62),
              edge)
    raised_arch(model, front, (0.012, -0.06), (0.012, 0.06), (-1, 0), 0.42, 0.72,
                (120, 140, 168), (92, 76, 70))
    wall_quad(model, front, (0, -0.06), (0, 0.06), 0.0, 0.2, 0.02,
              (128, 74, 56), (-1, 0))
    vaulted(model, front, 0.0, 0.14, -0.14, 0.14, 0.26, 0.1, wall, red,
            z0=0.24, wall_colour=edge, n=8)
    for q in (-0.13, 0.13):
        add_beam(model, front.world(0.12, q, 0), front.world(0.12, q, 0.26),
                 0.024, iron)
    # A window of blue glass on each side under an arch of its own.
    for q, deg in ((-0.09, 90), (-1.13, -90)):
        g = along(fr, 0.39, q, deg)
        barrel(g, -0.2, 0.09, 0.0, 0.19, 0.56, 0.18)
        arch_door(model, g, (0.1, -0.14), (0.1, 0.14), (-1, 0), 0.69,
                  (110, 190, 214), (84, 66, 48))
        for a in (-0.05, 0.05):
            wall_quad(model, g, (0.1, a - 0.007), (0.1, a + 0.007), 0.0, 0.62,
                      0.018, (60, 84, 104), (-1, 0))
        for a in (-0.17, 0.17):
            add_beam(model, g.world(0.11, a, 0), g.world(0.11, a, 0.55), 0.026,
                     iron)
    # The drum, its lantern and the onion.
    ds = 0.42
    for r0, r1, z0, z1, c in ((0.18, 0.19, 0.98, 1.09, (200, 136, 62)),
                              (0.2, 0.2, 1.09, 1.16, stone)):
        add_frustum(model, fr, ds, mid, r0, r1, z0, z1, c, n=20,
                    side_shader=masonry(fr, c, h=0.03, w=0.06))
    add_frustum(model, fr, ds, mid, 0.165, 0.165, 1.16, 1.28, (228, 226, 220),
                n=20)
    for k in range(8):
        g = along(fr, ds, mid, 45 * k + 22.5)
        wall_quad(model, g, (0.165, -0.04), (0.165, 0.04), 1.175, 1.265, 0.004,
                  (64, 70, 80), (-1, 0))
    prof = [(0.17, 1.28), (0.185, 1.34), (0.188, 1.42), (0.165, 1.52),
            (0.11, 1.62), (0.055, 1.7), (0.02, 1.77), (0.004, 1.82)]
    for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
        add_frustum(model, fr, ds, mid, r0, r1, z0, z1, (176, 66, 72), n=20)
    cross(model, fr, ds, mid, 1.8, 0.28, w=0.024)
    # The parish hall behind, a veranda along the garden.
    hall = windows(fr, masonry(fr, brown, h=0.03, w=0.06), WINDOW_LILAC,
                   (92, 70, 60), t=0.13, z=0.24, z0=0.5, w=0.42, h=0.72,
                   sill=0.14)
    flat_block(model, fr, -0.8, 0.12, -0.85, -0.17, 0.74, hall, roof=(178, 70, 72),
               parapet=0.0, wall_colour=brown)
    for a in ((-0.83, 0.12, -0.88, -0.82), (-0.83, 0.12, -0.2, -0.14),
              (-0.83, -0.77, -0.82, -0.2)):
        add_block(model, fr, *a, 0.73, 0.8, (172, 64, 68))
    grey = (120, 110, 114)
    add_roof(model, fr, -0.88, 0.1, -0.18, 0.17, 0.5, 0.42, 0.018, grey,
             shader=gravel(fr, grey))
    for s in np.linspace(-0.86, 0.06, 6):
        add_beam(model, fr.world(s, 0.15, 0), fr.world(s, 0.15, 0.42), 0.02, iron)
    # The garden: a kiosk between hedges, a red bridge over the pond.
    ivory = (244, 226, 160)
    add_frustum(model, fr, 0.41, 0.75, 0.1, 0.1, 0.0, 0.05, stone, n=8)
    add_frustum(model, fr, 0.41, 0.75, 0.04, 0.04, 0.05, 0.13, (214, 40, 36),
                n=8)
    for k in range(6):
        a = k * math.pi / 3
        s, q = 0.41 + 0.075 * math.cos(a), 0.75 + 0.075 * math.sin(a)
        add_beam(model, fr.world(s, q, 0.05), fr.world(s, q, 0.16), 0.02, ivory)
    add_frustum(model, fr, 0.41, 0.75, 0.115, 0.115, 0.16, 0.19, ivory, n=12)
    add_spheroid(model, fr, 0.41, 0.75, 0.19, 0.075, (92, 90, 112), dome=True,
                 rings=4, n=12)
    for s in (0.86, 0.08):
        hedge(model, fr, s - 0.045, s + 0.045, 0.48, 1.05, h=0.1,
              colour=(66, 92, 42))
    for a in ((0.15, 0.2, 0.48, 1.02), (0.62, 0.67, 0.48, 1.02),
              (0.2, 0.62, 0.48, 0.53), (0.2, 0.62, 0.97, 1.02)):
        hedge(model, fr, *a, h=0.04, colour=(22, 74, 26))
    garden_bridge(model, along(fr, -0.69, 0.79), 0.33, 0.11)
    for s, q in ((-0.42, 1.05), (-0.98, 1.08), (-0.95, 0.52), (-1.12, 1.12)):
        shrub(model, fr, s, q, 0.06, colour=(70, 98, 48))
    motorcar(model, fr, -0.33, 0.3, (24, 104, 232))
    motorcar(model, fr, -0.82, 0.3, (34, 34, 40), kind="estate")
    motorcar(model, fr, 0.34, 0.28, (240, 236, 176), kind="old")
    for s, q in ((1.17, -0.95), (1.17, -0.3), (0.86, 0.07), (-0.2, 0.2),
                 (-0.7, 0.2)):
        lantern(model, fr, s, q, 0.2, light=WINDOW_LILAC)
        for k in range(4):
            a = k * math.pi / 2
            add_spheroid(model, fr, s + 0.045 * math.cos(a),
                         q + 0.045 * math.sin(a), 0.18, 0.026, WINDOW_LILAC,
                         rings=4, n=8)
    for s in (0.92, 0.52, 0.12, -0.28, -0.68, -1.1):
        lantern(model, fr, s, 1.16, 0.14, light=WINDOW_LILAC)
    for k, (s, p) in enumerate(((1.12, -0.6), (0.5, 0.42), (-0.1, 0.6))):
        person(model, fr, s, p, k=k)
    fir(model, fr, -1.05, -0.9, 0.5)
    leafy(model, fr, -1.05, -0.4, 0.45, seed=3)
    return model


def garden_bridge(model, f, half_s, half_p, *, rise=0.13, n=8):
    """An arched footbridge along `s` of `f`, ochre rails between posts."""
    ochre, post = (240, 186, 50), (170, 82, 40)

    def deck(s):
        return 0.02 + rise * math.cos(math.pi * s / (2 * half_s))
    at = np.linspace(-half_s, half_s, n + 1)
    for a, b in zip(at, at[1:]):
        add_face(model, [f.world(s, p, deck(s)) for s, p in rect(
            a, b, -half_p, half_p)], (214, 140, 44), outward=f.world(0, 0, -1))
        for p in (-half_p, half_p):
            for up in (0.02, 0.085):
                add_beam(model, f.world(a, p, deck(a) + up),
                         f.world(b, p, deck(b) + up), 0.02, ochre)
    for s in (-half_s, 0.0, half_s):
        for p in (-half_p, half_p):
            add_beam(model, f.world(s, p, 0), f.world(s, p, deck(s) + 0.13), 0.04,
                     post)


def sacred_heart():
    model = Model()
    fr, hs, hp = P22
    asphalt, soil = (106, 110, 112), (70, 52, 42)
    ground(model, P22, yard(fr, (142, 144, 140), zones=(
        (-1.25, 1.25, 0.95, 1.25, asphalt),
        (0.06, 0.74, 0.7, 0.96, WHITE), (0.08, 0.72, 0.72, 0.94, soil),
        (-1.22, -0.08, 0.7, 0.96, WHITE), (-1.2, -0.1, 0.72, 0.94, soil),
        (-1.25, 0.5, -1.25, -0.62, GRASS), (-1.25, -1.05, -0.62, 0.66, GRASS)),
        lines=[(s, 0.97, s, 1.24, 0.02, WHITE)
               for s in (0.62, 0.03, -0.1, -0.72)]))
    # The glass box: a pale outer skin of small panes, the roof sunk in it.
    glass, bar, rim, buff = ((138, 156, 212), (96, 108, 166), (176, 180, 206),
                             (190, 172, 156))
    s0, s1, p0, p1, top = -0.98, 0.69, -0.33, 0.45, 0.66
    add_block(model, fr, s0, s1, p0, p1, 0.0, top, glass, material=GLASS,
              side_shader=curtain(fr, SomeLit(0.03, glass), bar, t=0.075,
                                  z=0.075, bar=0.16, sky=0.3))
    inner = rect(s0 + 0.13, s1 - 0.13, p0 + 0.13, p1 - 0.13)
    ring_solid(model, fr, rect(s0, s1, p0, p1), top, inner, top + 0.02, rim,
               side_shader=glazing(fr, rim, (108, 108, 136), s=0.15, p=0.15,
                                   w=0.1), material=GLASS)
    ring_solid(model, fr, inner, top, inner, top + 0.024, buff,
               top_shader=gravel(fr, buff))
    # The two tall doors fill the front, a wicket at their foot.
    face = along(fr, s1, (p0 + p1) / 2, 0)
    for a, b, z0, z1 in ((-0.35, -0.335, 0.0, 0.6), (0.335, 0.35, 0.0, 0.6),
                         (-0.35, 0.35, 0.585, 0.6), (-0.006, 0.006, 0.0, 0.6)):
        wall_quad(model, face, (0, a), (0, b), z0, z1, 0.006, (196, 208, 236),
                  (-1, 0))
    casements(model, face, (0.0,), 0.34, 0.0, 0.13, frame=(170, 184, 222),
              glass=(70, 92, 168), n=4)
    # The bell tower: an open steel frame, a white cross on its chamber.
    ts, tp, w, h = 1.03, -0.51, 0.122, 1.38
    steel = (112, 92, 90)
    square = ((-w, -w), (-w, w), (w, w), (w, -w))
    for a, b in square:
        add_beam(model, fr.world(ts + a, tp + b, 0),
                 fr.world(ts + a, tp + b, h), 0.034, (84, 74, 80))
    for k in range(8):
        z0, z1 = h * k / 8, h * (k + 1) / 8
        for (a, b), (c, e) in zip(square, square[1:] + square[:1]):
            add_beam(model, fr.world(ts + a, tp + b, z1),
                     fr.world(ts + c, tp + e, z1), 0.022, steel)
            q = (a, b, c, e) if k % 2 else (c, e, a, b)
            add_beam(model, fr.world(ts + q[0], tp + q[1], z0),
                     fr.world(ts + q[2], tp + q[3], z1), 0.014, steel)
    for a, b in square[:2]:
        add_beam(model, fr.world(ts + a, tp + b, h), fr.world(ts - a, tp - b, h),
                 0.02, steel)
    add_block(model, fr, ts - 0.075, ts + 0.075, tp - 0.075, tp + 0.075, 0.92,
              1.24, (72, 58, 58))
    for k in range(4):
        g = along(fr, ts, tp, 90 * k)
        for a, b, z0, z1 in ((-0.018, 0.018, 0.94, 1.24),
                             (-0.07, 0.07, 1.09, 1.125)):
            wall_quad(model, g, (w, a), (w, b), z0, z1, 0.022, (250, 250, 250),
                      (-1, 0))
    lime, green = (150, 184, 42), (104, 150, 34)
    for k, (s, p, hh) in enumerate((
            (0.52, 0.82, 0.42), (0.2, 0.84, 0.38), (-0.28, 0.82, 0.55),
            (-0.62, 0.8, 0.4), (-0.98, 0.82, 0.5), (0.4, -0.78, 0.48),
            (0.05, -0.75, 0.4), (-0.42, -0.8, 0.5), (-0.75, -0.78, 0.42),
            (-1.05, -0.72, 0.5), (-1.12, 0.1, 0.4))):
        leafy(model, fr, s, p, hh, seed=k, colour=(green, lime)[k % 2])
    motorcar(model, fr, 0.29, 1.09, (30, 110, 140), a=180)
    motorcar(model, fr, -0.42, 1.09, (190, 90, 74), a=180)
    for s, p in ((0.77, 0.97), (0.08, 0.95), (-0.55, 0.93), (-1.12, 0.96)):
        add_beam(model, fr.world(s, p, 0), fr.world(s, p, 0.4), 0.016,
                 (226, 226, 230))
        add_beam(model, fr.world(s, p, 0.4), fr.world(s, p + 0.08, 0.41), 0.022,
                 (170, 172, 182))
    for s in (1.17, 1.03, 0.88):
        add_beam(model, fr.world(s, 0.6, 0), fr.world(s, 0.6, 0.5), 0.014, WHITE)
    # Low walls to sit on, a bronze in the square.
    for a in ((0.5, 1.2, 0.665, 0.69), (1.18, 1.205, -0.17, 0.32),
              (0.78, 1.2, -0.87, -0.845)):
        add_block(model, fr, *a, 0.0, 0.035, (226, 214, 198))
    add_frustum(model, fr, 0.95, 0.16, 0.05, 0.035, 0.0, 0.05, (70, 70, 74), n=8)
    add_spheroid(model, fr, 0.95, 0.16, 0.08, 0.04, (54, 62, 92), rings=4, n=8)
    for k, (s, p) in enumerate(((0.85, -0.15), (1.12, 0.1), (0.8, 0.52))):
        person(model, fr, s, p, k=k)
    return model


# --- Museum -------------------------------------------------------------------

def round_tower(model, fr, s, p, r, h, colour):
    """A round tower with two rows of slits, flared at its top."""
    wall = masonry(fr, colour, h=0.045, w=0.09, vary=0.3)
    for z0, z1, r0, r1, c, shader in (
            (0.0, h, r * 1.04, r, colour, wall),
            (h, h + 0.04, r, r * 1.06, shade(colour, 0.9), None),
            (h + 0.04, h + 0.09, r * 1.06, r * 1.06, colour, wall)):
        add_frustum(model, fr, s, p, r0, r1, z0, z1, c, n=16,
                    side_shader=shader)
    for k in range(6):
        f = along(fr, s, p, 60 * k + 15)
        for z in (0.3, 0.55):
            on_wall(model, f, "s", r * 1.02, (0.0,), 0.03, z, z + 0.07,
                    (44, 42, 44), 0.004)


def museum():
    model = Model()
    fr, hs, hp = P22
    slate, dirt = (104, 96, 104), (132, 122, 108)
    ground(model, P22, yard(
        fr, COBBLE, **SETTS, zones=(
            (-0.85, 0.3, -0.95, 0.8, (106, 126, 48)),
            (0.3, 1.0, -1.0, -0.8, dirt), (1.0, 1.12, -0.95, 0.95, slate),
            (0.3, 1.0, 0.67, 1.0, (52, 76, 34)))))
    stone, coping = (150, 152, 122), (168, 162, 154)
    red, trim, joint = (190, 116, 96), (150, 62, 46), (104, 104, 88)
    # Courtyard walls between two round towers.
    slabs = windows(fr, masonry(fr, stone, h=0.045, w=0.09, vary=0.3), joint,
                    joint, t=0.2, z=2.0, w=0.03, h=1.0, sill=0.0)
    for a in ((-0.93, -0.85, -1.0, 0.86), (-0.9, 0.05, -1.0, -0.92),
              (-0.9, 0.62, 0.78, 0.86), (-0.03, 0.05, -1.0, -0.6),
              (0.05, 0.3, -0.68, -0.6)):
        add_block(model, fr, *a, 0.0, 0.29, stone, side_shader=slabs)
        cornice(model, fr, *a, 0.29, coping, out=0.012, h=0.02)
    tile = (172, 92, 78)
    for s, p, h in ((-0.87, -1.0, 0.74), (-0.87, 0.83, 0.72)):
        round_tower(model, fr, s, p, 0.128, h, (146, 142, 120))
        ring_crenels(model, fr, s, p, 0.14, h + 0.09, coping, n=12, h=0.03)
        add_frustum(model, fr, s, p, 0.12, 0.0, h + 0.07, h + 0.34, tile, n=16,
                    side_shader=speckle_shader(tile))
        add_beam(model, fr.world(s, p, h + 0.3), fr.world(s, p, h + 0.45), 0.012,
                 coping)
    # Two pavilions, on each a railed platform with a cupola.
    for q in (-0.435, 0.295):
        pavilion(model, along(fr, 0.64, q), 0.36, 0.365, red, trim)
    # The yard: bright shrubs, a kiosk under an orange dome, a covered cart.
    for k, (s, p, h) in enumerate((
            (-0.62, -0.72, 0.32), (-0.4, -0.72, 0.3), (-0.18, -0.74, 0.28),
            (-0.68, -0.42, 0.34), (-0.7, 0.05, 0.34), (-0.7, 0.32, 0.36),
            (-0.72, 0.58, 0.36), (-0.45, 0.62, 0.32), (-0.2, 0.62, 0.3))):
        leafy(model, fr, s, p, h, seed=k,
              colour=((28, 180, 26), (32, 160, 24))[k % 2])
    crimson, canvas = (178, 34, 34), (220, 188, 120)
    add_frustum(model, fr, -0.33, -0.2, 0.085, 0.085, 0.0, 0.03, crimson, n=12)
    for k in range(6):
        a = k * math.pi / 3
        s, p = -0.33 + 0.08 * math.cos(a), -0.2 + 0.08 * math.sin(a)
        add_beam(model, fr.world(s, p, 0), fr.world(s, p, 0.1), 0.016, crimson)
    add_spheroid(model, fr, -0.33, -0.2, 0.1, 0.1, (246, 170, 92), dome=True,
                 rings=4, n=12, rise=0.9)
    cart = along(fr, -0.45, 0.2, 70)
    vaulted(model, cart, -0.09, 0.09, -0.05, 0.05, 0.08, 0.06,
            render_coat(cart, canvas), canvas, z0=0.04, wall_colour=canvas, n=8)
    wheels(model, cart, (-0.06, 0.06), 0.052, 0.03)
    leafy(model, fr, 0.3, 0.98, 0.8, colour=(146, 172, 8), seed=9)
    leafy(model, fr, 0.7, 1.02, 0.6, colour=(152, 148, 14), seed=11)
    for k, (s, p) in enumerate(((1.17, 0.1), (1.12, -0.2), (-0.1, 0.1))):
        person(model, fr, s, p, k=k)
    return model


def pavilion(model, fr, half_s, half_p, red, trim):
    """Two storeys under a hipped roof cut off by a railed platform, a
    porch on `+s` and a cupola on top."""
    eave, deck = 0.34, 0.52
    walls = (-half_s, half_s, -half_p, half_p)
    buff = (160, 146, 126)
    plaster = render_coat(fr, buff)
    add_block(model, fr, *walls, 0.0, eave, buff, side_shader=plaster)
    cornice(model, fr, *walls, 0.165, trim, out=0.008, h=0.014)
    cornice(model, fr, *walls, eave - 0.02, trim, out=0.03, h=0.02)
    for s in walls[:2]:
        for p in walls[2:]:
            add_block(model, fr, s - 0.015, s + 0.015, p - 0.015, p + 0.015, 0.0,
                      eave, trim)
    hipped(model, *([fr.world(s, p, z) for s, p in rect(*q)] for z, q in (
        (eave, (-half_s - 0.04, half_s + 0.04, -half_p - 0.035,
                half_p + 0.035)),
        (deck, (-0.15, 0.15, -0.15, 0.15)))), red, tiles)
    add_face(model, [fr.world(s, p, deck) for s, p in
                     rect(-0.15, 0.15, -0.15, 0.15)], red,
             outward=fr.world(0, 0, -1))
    for deg in (0, 90, 180, -90):
        f = along(along(fr, 0, 0, deg), half_p if deg % 180 else half_s, 0)
        for z in (0.04, 0.2):
            casements(model, f, (-0.27, -0.09, 0.0, 0.09, 0.27), 0.055, z,
                      z + 0.1, frame=trim, glass=WINDOW_LILAC, n=1)
    # The porch: a pediment on two pale columns.
    pitched(model, fr, half_s - 0.2, half_s + 0.05, -0.2, 0.2, 0.33, 0.44,
            plaster, red, z0=0.3, wall_colour=buff, over=0.03)
    colonnade(model, fr, half_s + 0.045, -0.09, 0.09, 2, 0.0, 0.31, r=0.018,
              colour=(236, 230, 214))
    arch_door(model, fr, (half_s + 0.012, -0.045), (half_s + 0.012, 0.045),
              (-1, 0), 0.18, (92, 54, 44), trim)
    for a in ((-0.17, 0.17, -0.17, -0.14), (-0.17, 0.17, 0.14, 0.17),
              (-0.17, -0.14, -0.14, 0.14), (0.14, 0.17, -0.14, 0.14)):
        add_block(model, fr, *a, deck, deck + 0.045, (134, 114, 112))
    dark = (150, 84, 76)
    add_frustum(model, fr, 0, 0, 0.055, 0.05, deck, deck + 0.11, (118, 84, 76),
                n=12)
    add_frustum(model, fr, 0, 0, 0.075, 0.07, deck + 0.11, deck + 0.13, dark,
                n=12)
    add_spheroid(model, fr, 0, 0, deck + 0.17, 0.062, dark, rings=6, n=12,
                 rise=0.9)
    add_beam(model, fr.world(0, 0, deck + 0.2), fr.world(0, 0, deck + 0.38),
             0.014, dark)


SITES = {
    "Firestation": Site("city/firestation", D12, firestation, FIRE_PLOT,
                        winter=True, shrink=False),
    "library_holy_genevieve": Site("city/library_holy_genevieve", D22, library,
                                   P22, winter=True),
    "ELEMENTARY_SCHOOL_1": Site("city/elementary_school_1", D32,
                                elementary.elementary_1, elementary.PLOTS[1],
                                winter=True),
    "ELEMENTARY_SCHOOL_2": Site("city/elementary_school_2", D22,
                                elementary.elementary_2, elementary.PLOTS[2],
                                winter=True),
    "HIGH_SCHOOL_1": Site("city/high_school_1", D33, high_school.high_school,
                          high_school.PLOT, winter=True),
    "HIGH_SCHOOL_2": Site("city/high_school_2", D22,
                          high_school_2.high_school_2, high_school_2.PLOT,
                          winter=True),
    "radiant_house": Site("city/radiant_house", D33, radiant.radiant_house,
                          radiant.PLOT, winter=True),
    "CHURCH_05": Site("city/church_05", D22, church_05, P22, winter=True),
    "Sacred_heart_church": Site("city/sacred_heart_munchen", D22, sacred_heart,
                                P22, winter=True),
    "MUSEUM_0": Site("city/no-winter/museum_0", D22, museum, P22),
    "rmax_courthouse": Site("city/no-winter/rmax_courthouse", D33,
                            court.court_house, court.PLOT),
}


def square_views():
    """Those of which pak128 drew more than one side."""
    return [v for name, turn, n in (("radiant_house", 60, 4),
                                    ("HIGH_SCHOOL_1", 30, 2),
                                    ("HIGH_SCHOOL_2", 30, 2),
                                    ("ELEMENTARY_SCHOOL_2", 30, 2))
            for v in sides(__name__, name, turn, range(n))]


if __name__ == "__main__":
    main(SITES, SPECIAL_DIR)
