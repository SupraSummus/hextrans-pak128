"""3D models of pak128's cement mill, glass works and textile mill for
the hex grid.

All three are `Dims=2,2`, each on the square plot of its original: `s`
runs towards the side the original turned to the lower left of the
screen, `p` towards the lower right.  The glass works and the textile
mill stand on gravel in a rim of grass, the cement mill in a yard behind
a fence of iron sheets.  Each build returns its model and the mouth of
the chimney its smoke leaves from.

    python3 -m factories.hex_industry.scene
    python3 -m factories.hex_industry.scene --preview sheet.png
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.factory_kit import SOOT, brick_stack, warning_lights
from tools.threed.plot import INWARD, gateway, lathe, on_wall, sashes
from tools.threed.props import (
    along, fir, pitched, plot_ground, plot_of, rect, shade, shrub, terrain,
    truck)
from tools.threed.render import METAL, Model
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_prism, add_solid,
    add_spheroid)
from tools.threed.textures import (
    cloud, felt, gravelled, masonry, seams, sheeting, streaked, weathered,
    yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent
DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR, HS, HP = PLOT

BUSH = (92, 160, 42)
TIMBER = (138, 120, 94)
DOOR_FRAME = (166, 96, 24)
IRON = (28, 28, 34)


# --- Parts --------------------------------------------------------------------

def pile(model, fr: Frame, s, p, r, h, colour):
    """A tipped heap, its foot and its slopes uneven."""
    def height(a, b):
        x, y = np.array([a]), np.array([b])
        k = 0.8 + 0.4 * float(cloud(x, y, r * 0.6)[0])
        d = math.dist((a, b), (s, p)) / (r * k)
        return h * max(0.0, 1.0 - d) ** 0.85
    q = r * 1.2
    n = round(q / 0.035)
    terrain(model, fr, height, s - q, s + q, p - q, p + q, n, n,
            speckle_shader(colour))


def bushes(model, fr: Frame, side, wall, t0, t1, *, r=0.05, seed=0):
    """A ragged row of low bushes against a wall."""
    n = max(2, round((t1 - t0) / r / 1.3))
    out = -(r * 0.8) * np.array(INWARD[side])
    for k in range(n):
        t = t0 + (t1 - t0) * (k + 0.5) / n
        s, p = ((t, wall) if side.endswith("p") else (wall, t)) + out
        size = r * (0.8 + 0.5 * ((k * 5 + seed) % 7) / 6)
        shrub(model, fr, s, p, size, colour=shade(BUSH, 0.85 + 0.1 * (k % 3)))


def lean_to(model, s0, s1, p0, p1, z0, z1, colour, *, falls="-s", tiles=None):
    """A roof slab between the walls `s0..s1` by `p0..p1`, `z0` high along
    its eave and `z1` where it meets the house: it falls towards `-s` or
    towards `p`."""
    def height(s, p):
        return z0 if (s == s0 if falls == "-s" else p == p1) else z1
    top = [(s, p, height(s, p)) for s, p in rect(s0, s1, p0, p1)]
    add_solid(model, [FR.world(s, p, z) for s, p, z in top],
              [FR.world(s, p, z + 0.02) for s, p, z in top], shade(colour, 0.7),
              top_shader=tiles or seams(FR, colour, pitch=0.07,
                                        across=falls == "-s"))


# --- Glass works --------------------------------------------------------------

MINT = (186, 212, 207)
VERDIGRIS = (92, 118, 116)
BRICK = (216, 154, 124)
SHED_STONE = (168, 148, 116)


def pale_sheets(fr, colour):
    return weathered(colour, shade(colour, 0.92), size=0.2, share=0.5)


def glass_factory():
    model = Model()
    plot_ground(model, PLOT, DIMS, gravelled(PLOT, 0.13, [
        (0.3, HS, 0.08, 0.41), (0.3, HS, 0.46, 0.8),
        (-1.12, -0.72, 0.85, HP)]))
    # The hall: three storeys of sooty brick under a low roof along `p`.
    s0, s1, p0, p1, eave, ridge = -0.505, 0.32, -0.826, 0.89, 0.91, 1.05
    across = along(FR, 0, 0, 90)
    wall = streaked(FR, masonry(FR, BRICK, h=0.026, w=0.07, vary=0.2),
                    (48, 26, 20), share=0.62)
    pitched(model, across, p0, p1, -s1, -s0, eave, ridge, wall, MINT,
            wall_colour=BRICK, over=0.012, tiles=pale_sheets)
    mid = (s0 + s1) / 2
    for p, out in ((p1, 1), (p0, -1)):
        add_face(model, [FR.world(s, p + out * 0.005, z) for s, z in
                         ((s0, eave), (s1, eave), (mid, ridge))], VERDIGRIS,
                 outward=FR.world(mid, 0, eave))
        add_beam(model, FR.world(s1, p, 0), FR.world(s1, p, eave), 0.02,
                 (216, 214, 220))
    front = (-0.71, -0.395, -0.085, 0.225, 0.535)
    for z, at in ((0.69, front), (0.385, front), (0.085, front[:2])):
        sashes(model, FR, "s", s1, at, 0.105, z, 0.155)
        sashes(model, FR, "back p", p1, (0.02, -0.29), 0.105, z, 0.155)
        sashes(model, FR, "back s", s0, front, 0.105, z, 0.155)
        sashes(model, FR, "p", p0, (0.12, -0.3), 0.105, z, 0.155)
    gateway(model, FR, "s", s1, -0.125, 0.13, 0.25, leaf=(150, 86, 24))
    for p in (0.24, 0.62):
        gateway(model, FR, "s", s1, p, 0.3, 0.26)
    bushes(model, FR, "s", s1, -0.8, -0.24)
    bushes(model, FR, "back p", p1, -0.25, 0.14)

    # The batch house leans on its back, stone under a sheet roof.
    a0, a1, b0, b1, low, high = -1.18, s0, 0.36, 0.87, 0.27, 0.53
    stone = masonry(FR, SHED_STONE, h=0.04, w=0.08, vary=0.35)
    add_block(model, FR, a0, a1, b0, b1, 0.0, low, SHED_STONE,
              side_shader=stone)
    inside = FR.world((a0 + a1) / 2, (b0 + b1) / 2, low)
    for p, out in ((b1, 1), (b0, -1)):
        add_face(model, [FR.world(a0, p, low), FR.world(a1, p, low),
                         FR.world(a1, p, high)], VERDIGRIS, outward=inside,
                 shader=weathered(VERDIGRIS, shade(VERDIGRIS, 0.7), size=0.14))
    lean_to(model, a0 - 0.03, a1, b0 - 0.02, b1 + 0.02, low - 0.012, high,
            (86, 84, 86))
    gateway(model, FR, "back p", b1, -0.925, 0.35, 0.235, leaf=TIMBER,
            frame=DOOR_FRAME, leaves=2)
    add_beam(model, FR.world(-0.85, 0.4, 0.35), FR.world(-0.85, 0.4, 0.88),
             0.05, (120, 120, 126), material=METAL)
    add_beam(model, FR.world(-0.85, 0.4, 0.88), FR.world(-0.85, 0.4, 0.9),
             0.06, SOOT)

    brick_stack(model, FR, -0.76, -0.17, ((1.13, 0.082), (1.58, 0.066),
                                      (1.83, 0.054)))
    mouth = brick_stack(model, FR, -0.76, -0.44, ((1.28, 0.082), (1.76, 0.066),
                                              (2.01, 0.054)))
    pile(model, FR, 0.92, -0.66, 0.27, 0.3, (192, 154, 102))
    pile(model, FR, 0.95, -0.24, 0.22, 0.22, (30, 30, 30))
    fir(model, FR, 0.36, -1.12, 0.34, r=0.09, colour=(64, 72, 28))
    return model, mouth


# --- Textile mill -------------------------------------------------------------

STONE = (206, 186, 162)
RED_FELT = (64, 18, 11)
COPING = (128, 114, 94)


def cowl(model, s, p, z, r=0.1):
    """A round ventilator, slit open towards `p`."""
    lathe(model, FR, s, p, [(z, r, (150, 150, 150)),
                            (z + 0.05, r * 0.86, (176, 176, 176)),
                            (z + 0.1, r * 0.55, (196, 196, 196)),
                            (z + 0.12, r * 0.2, (196, 196, 196))], n=12)
    add_block(model, FR, s - r * 0.9, s + r * 0.2, p + r * 0.3, p + r * 0.6, z,
              z + 0.15, (44, 46, 48))


def textile_factory():
    model = Model()
    plot_ground(model, PLOT, DIMS, gravelled(PLOT, 0.2, [
        (-0.5, 0.4, 0.94, HP)]))
    # Five storeys on an L: the mill along `p`, a wing behind its far end.
    s0, s1, p0, p1, z = -0.52, 0.66, -0.97, 0.96, 1.54
    back, end = -1.12, -0.15
    wall = streaked(FR, masonry(FR, STONE, h=0.034, w=0.07, vary=0.6),
                    (66, 54, 42), length=0.12, h=0.05, share=0.44)
    plan = [(back, p0), (s1, p0), (s1, p1), (s0, p1), (s0, end), (back, end)]
    for r in (rect(s0, s1, p0, p1), rect(back, s0, p0, end)):
        add_prism(model, FR, r, 0.0, z, STONE, side_shader=wall,
                  top_shader=felt(FR, RED_FELT, patch=0.1))
    for (a, b), (c, d) in zip(plan, plan[1:] + plan[:1]):
        add_beam(model, FR.world(a, b, z + 0.012), FR.world(c, d, z + 0.012),
                 0.03, COPING)

    storeys = (0.36, 0.64, 0.93, 1.22)
    pairs, fours = (-0.865, -0.715), (0.33, 0.485, 0.64, 0.79)
    slim = dict(w=0.09, h=0.21, rows=3)
    for k, sill in enumerate(storeys):
        between = (-0.56, -0.405, -0.25, -0.09, 0.175) if k == 0 else ()
        sashes(model, FR, "s", s1, pairs + between + fours, z0=sill, **slim)
        sashes(model, FR, "back s", s0, (0.0, 0.2, 0.4, 0.6, 0.8), z0=sill,
               **slim)
        sashes(model, FR, "back s", back, (-0.85, -0.65, -0.45, -0.27), z0=sill,
               **slim)
        sashes(model, FR, "p", p0, np.linspace(-0.95, 0.5, 9), z0=sill,
               **slim)
        sashes(model, FR, "back p", end, (-1.0, -0.82, -0.64), z0=sill, **slim)
        sashes(model, FR, "back p", p1, (0.09,), 1.0, sill + 0.08, 0.15,
               cols=11)
        if k % 2:
            on_wall(model, FR, "s", s1, (-0.44, 0.01), 0.2, sill + 0.01,
                    sill + 0.19, (178, 176, 173))
    sashes(model, FR, "s", s1, (0.06,), 1.26, 0.09, 0.14, cols=16)
    sashes(model, FR, "back p", p1, (0.54,), 0.1, 0.08, 0.16)
    gateway(model, FR, "s", s1, -0.79, 0.34, 0.24, leaf=TIMBER,
            frame=DOOR_FRAME, leaves=2)
    gateway(model, FR, "s", s1, 0.82, 0.1, 0.24, leaf=(74, 64, 56))
    for s in (0.22, -0.32):
        gateway(model, FR, "back p", p1, s, 0.31, 0.23)
    bushes(model, FR, "s", s1, -0.55, 0.26, r=0.07)

    for s, p in ((0.0, -0.635), (-0.21, -0.08), (-0.76, -0.4), (0.18, 0.72)):
        cowl(model, s, p, z)
    for s, p in ((-0.585, -0.655), (0.34, -0.45), (0.34, 0.01), (0.34, 0.47)):
        add_block(model, FR, s - 0.07, s + 0.07, p - 0.075, p + 0.075, z,
                  z + 0.02, (150, 138, 116))
        for k in range(3):
            q = p - 0.05 + 0.05 * k
            add_block(model, FR, s - 0.055, s + 0.055, q - 0.014, q + 0.014,
                      z + 0.02, z + 0.024, (90, 100, 104))
    brick_stack(model, FR, -0.8, 0.45, ((1.53, 0.068), (1.95, 0.052)))
    mouth = brick_stack(model, FR, -0.8, 0.03, ((1.75, 0.076), (2.2, 0.066),
                                            (2.65, 0.052)))
    return model, mouth


# --- Cement mill --------------------------------------------------------------

SHEET = (222, 223, 220)
DUST = (188, 184, 172)
LIMESTONE = (228, 226, 206)
OFF_WHITE = (250, 244, 244)
YELLOW = (255, 240, 40)
BLUE = (52, 152, 206)
FENCE = (156, 92, 90)
CAB = (166, 208, 255)


def streaked_roof(base, rust):
    """Sheets falling towards `p`, rust run down them."""
    base, rust = np.array(base, float), np.array(rust, float)

    def shader(wx, wy, sx, sy):
        s, p = FR.local(wx, wy)
        t = s / 0.1
        k = np.where(t % 1.0 < 0.14, 0.74, np.where(t % 1.0 < 0.3, 1.1, 1.0))
        m = np.clip(cloud(s / 0.045, p / 0.3, 1.0) * 2.4 - 1.75, 0, 0.7)
        rgb = (base * (1 - m[:, None]) + rust * m[:, None]) * k[:, None]
        return np.clip(rgb, 0, 255), np.ones(len(wx), bool)
    return shader


def rust_runs(fr: Frame, base, seams):
    """The side of a tank: rust runs down it from under each of the
    `seams`, heights from the ground up."""
    base, rust = np.array(base, float), np.array((140, 62, 50), float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        # The seam above, and how far below it.
        k = np.minimum(np.searchsorted(seams, wz - 0.004), len(seams) - 1)
        below = np.array(seams)[k] - wz
        run = 0.2 * np.clip(cloud(s + k, p, 0.035) - 0.45, 0, 1)
        m = np.clip(1.0 - below / np.maximum(run, 1e-6), 0, 0.85)[:, None]
        return base * (1 - m) + rust * m, np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def tube(model, points, r, colour=(240, 237, 237), *, n=10):
    """A round pipe of radius `r` through `(s, p, z)` points of the plot,
    a ball in each bend."""
    pts = [np.array(FR.world(*q)) for q in points]
    paint = weathered(colour, (176, 130, 120), size=0.12, share=0.24)
    for a, b in zip(pts, pts[1:]):
        d = (b - a) / math.dist(a, b)
        up = np.array((0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0))
        u = np.cross(d, up)
        u = u / math.hypot(*u)
        v = np.cross(d, u)
        ring = [r * (math.cos(t) * u + math.sin(t) * v) for t in
                (2 * math.pi * k / n for k in range(n))]
        for e, f in zip(ring, ring[1:] + ring[:1]):
            add_face(model, [a + e, b + e, b + f, a + f], colour,
                     outward=(a + b) / 2, material=METAL, shader=paint)
    for q in points[1:-1]:
        add_spheroid(model, FR, *q, r * 1.02, colour, rings=6, n=n,
                     material=METAL)


def cement_silo(model, p, s=0.0, r=0.257, z0=0.43, z1=1.12):
    """A steel silo with its hopper on a yellow trestle, and the pipe that
    carries the dust from its crown over to the ground behind it."""
    seams = [z0 + (z1 - z0) * k / 3 for k in range(4)]
    crown = weathered(OFF_WHITE, (166, 110, 96), size=0.1, share=0.2)
    add_frustum(model, FR, s, p, 0.05, r, 0.2, z0, (150, 148, 148), n=20)
    add_frustum(model, FR, s, p, r, r, z0, z1, OFF_WHITE, n=24,
                side_shader=rust_runs(FR, OFF_WHITE, seams),
                top_shader=crown)
    for z in seams:
        add_frustum(model, FR, s, p, r * 1.015, r * 1.015, z - 0.007, z + 0.007,
                    IRON, n=24, top_shader=crown)
    for k in range(6):
        t = k * math.pi / 3 + 0.2
        add_beam(model, FR.world(s, p, z1 + 0.008),
                 FR.world(s + r * math.cos(t), p + r * math.sin(t), z1 + 0.008),
                 0.01, IRON)
    d = 0.185
    ring = rect(s - d, s + d, p - d, p + d)
    for (a, b), (c, e) in zip(ring, ring[1:] + ring[:1]):
        add_beam(model, FR.world(a, b, 0), FR.world(a, b, z0), 0.028, YELLOW)
        add_beam(model, FR.world(a, b, z0 - 0.01), FR.world(c, e, z0 - 0.01),
                 0.028, YELLOW)
        for u, v in ((0.05, z0 - 0.06), (z0 - 0.06, 0.05)):
            add_beam(model, FR.world(a, b, u), FR.world(c, e, v), 0.014, YELLOW)
    top, far = z1 + 0.2, s - 0.47
    q = p + 0.08
    tube(model, [(s, q, z1), (s, q, top), (far, q, top), (far, q, 0.06),
                 (-1.16, q, 0.06)], 0.058)


def cementmill():
    model = Model()
    tracks = [(0.95, 0.35, 0.4, 0.55), (0.4, 0.55, 0.5, 1.15),
              (0.5, -0.4, 0.7, 0.2), (0.7, 0.2, 1.25, 0.5)]
    spilt = [(-0.2, -0.6, 0.42, (214, 213, 192)),
             (0.3, -0.75, 0.36, (208, 207, 184)),
             (0.75, -0.45, 0.34, (202, 200, 180))]
    plot_ground(model, PLOT, DIMS, yard(
        FR, DUST, blotch=0.3, grain=0.16, discs=spilt,
        lines=[(a, b + q, c, d + q, 0.02, (170, 164, 150))
               for a, b, c, d in tracks for q in (-0.06, 0.06)]))
    # The fence of iron sheets, a yellow rail on top, open at the gate.
    iron, m = sheeting(FR, FENCE, pitch=0.045, depth=0.42), 0.012
    e = HS - 0.016
    for (a, b), (c, d) in (((e, -e), (e, 0.09)), ((e, 0.86), (e, e)),
                           ((e, e), (-e, e)), ((-e, e), (-e, -e)),
                           ((-e, -e), (e, -e))):
        run = (min(a, c) - m, max(a, c) + m, min(b, d) - m, max(b, d) + m)
        add_block(model, FR, *run, 0.0, 0.12, FENCE, side_shader=iron)
        add_block(model, FR, *run, 0.12, 0.14, YELLOW)

    # The kiln house: a tower with a lean-to down to the silos, in sheets.
    sheets = sheeting(FR, SHEET, pitch=0.06, depth=0.14)
    s0, s1, p0, p1, far = -1.2, -0.617, -1.2, -0.74, 0.1
    pitched(model, FR, s0, s1, p0, p1, 0.95, 1.06, sheets, (172, 168, 168),
            wall_colour=(88, 102, 112), over=0.06, tiles=seams)
    for s, out in ((s1, 1), (s0, -1)):
        x = s + out * 0.005
        add_face(model, [FR.world(x, p, z) for p, z in (
            (p0, 0.8), (p1, 0.8), (p1, 0.95), (p0, 0.95))], (88, 102, 112),
            outward=FR.world(s - out, p0, 0.8))
        add_face(model, [FR.world(x, p, z) for p, z in (
            (p0, 0.95), (p1, 0.95), ((p0 + p1) / 2, 1.06))], (88, 102, 112),
            outward=FR.world(s - out, p0, 0.8))
    on_wall(model, FR, "back p", p1, ((s0 + s1) / 2,), s1 - s0, 0.8, 0.95,
            (88, 102, 112))
    add_solid(model, [FR.world(s, p, 0) for s, p in rect(s0, s1, p1, far)],
              [FR.world(s, p, 0.85 if p == p1 else 0.47)
               for s, p in rect(s0, s1, p1, far)], SHEET, side_shader=sheets)
    lean_to(model, s0 - 0.02, s1 + 0.02, p1, far + 0.03, 0.46, 0.85, SHEET,
            falls="p", tiles=streaked_roof((214, 213, 213), (130, 74, 70)))
    add_block(model, FR, s1, s1 + 0.03, p0 + 0.04, p0 + 0.07, 0.0, 0.8,
              (206, 142, 36))
    stack = weathered((250, 246, 246), (150, 104, 98), size=0.16, share=0.24)
    add_frustum(model, FR, -1.17, -1.03, 0.062, 0.062, 0.0, 2.1, SHEET, n=14,
                side_shader=stack)
    lathe(model, FR, -1.17, -1.03, [(2.06, 0.075, (120, 118, 118)),
                                   (2.14, 0.075, SOOT)], n=14)
    mouth = FR.world(-1.17, -1.03, 2.14)
    warning_lights(model, FR, -1.17, -1.03, 0.08, 2.04)
    for p in (-0.44, 0.0):
        add_frustum(model, FR, -1.12, p, 0.045, 0.045, 0.3, 0.98,
                    (236, 233, 233), n=10)
        lathe(model, FR, -1.12, p, [(0.94, 0.05, (206, 206, 206)),
                                    (0.98, 0.085, (206, 206, 206)),
                                    (1.02, 0.085, (176, 176, 178)),
                                    (1.07, 0.03, SOOT), (1.09, 0.02, SOOT)],
              n=12)

    # The bin of raw stone, belted up to an opening in the tower.
    b0, b1, q0, q1 = 0.46, 1.2, -1.2, -0.88
    paint = weathered(BLUE, shade(BLUE, 0.7), size=0.07)
    add_block(model, FR, b0, b1, q0, q1, 0.1, 0.27, BLUE, side_shader=paint,
              top_shader=speckle_shader(LIMESTONE))
    for run in ((b0, b0 + 0.015, q0, q1), (b1 - 0.015, b1, q0, q1),
                (b0, b1, q0, q0 + 0.015), (b0, b1, q1 - 0.015, q1)):
        add_block(model, FR, *run, 0.27, 0.36, BLUE, side_shader=paint)
    ridge = [(b0 + 0.18, -1.04, 0.36), (b1 - 0.18, -1.04, 0.36)]
    lo = [(s, p, 0.27) for s, p in rect(b0 + 0.02, b1 - 0.02, q0 + 0.02,
                                       q1 - 0.02)]
    for pts in ((lo[0], lo[1], ridge[1], ridge[0]),
                (lo[2], lo[3], ridge[0], ridge[1]),
                (lo[3], lo[0], ridge[0]), (lo[1], lo[2], ridge[1])):
        add_face(model, [FR.world(*q) for q in pts], LIMESTONE,
                 outward=FR.world(0.83, -1.04, 0.1),
                 shader=speckle_shader(LIMESTONE))
    ring = rect(b0 - 0.01, b1 + 0.01, q0 - 0.01, q1 + 0.01)
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        add_beam(model, FR.world(a, b, 0), FR.world(a, b, 0.26), 0.026, YELLOW)
        for z in (0.12, 0.24):
            add_beam(model, FR.world(a, b, z), FR.world(c, d, z), 0.022, YELLOW)
    a, b = np.array((0.5, -0.87, 0.2)), np.array((-0.6, -0.96, 0.68))
    add_solid(model, *[[FR.world(*(e + (0, w, dz))) for e, w in
                        ((a, -0.075), (b, -0.075), (b, 0.075), (a, 0.075))]
                       for dz in (0.0, 0.03)], shade(LIMESTONE, 0.7),
              top_shader=speckle_shader(LIMESTONE))
    for t in (0.14, 0.78):
        for dt in (0.0, 0.05):
            c = a + (b - a) * (t + dt)
            add_beam(model, FR.world(*(c + (0, -0.085, 0.035))),
                     FR.world(*(c + (0, 0.085, 0.035))), 0.022, IRON)
        for w in (-0.06, 0.06):
            add_beam(model, FR.world(c[0], c[1] + w, 0),
                     FR.world(c[0], c[1] + w, c[2]), 0.02, IRON)
    on_wall(model, FR, "s", s1, (-0.965,), 0.21, 0.63, 0.8, YELLOW)
    on_wall(model, FR, "s", s1, (-0.965,), 0.17, 0.65, 0.78, BLUE, 0.01)

    pile(model, FR, -0.36, -0.66, 0.33, 0.36, LIMESTONE)
    truck(model, FR, 0.42, -0.5, cab=CAB, load="tipper", length=0.56,
          colour=(132, 160, 190))
    stone = speckle_shader((222, 214, 178))
    for s in (0.25, 0.34, 0.43):
        add_spheroid(model, FR, s, -0.5, 0.1, 0.064, LIMESTONE, rise=1.1,
                     dome=True, rings=4, n=10, shader=stone)
    for p in (0.315, 0.855):
        cement_silo(model, p)
    # The cross main behind the silos, back into the kiln house.
    tube(model, [(-1.16, 0.95, 0.06), (-1.16, far, 0.06)], 0.058)
    truck(model, FR, 0.2, 0.86, cab=CAB, load="tank", length=0.6,
          colour=(214, 208, 212))
    # The gatehouse and its barrier, raised.
    add_block(model, FR, 1.08, 1.23, 0.09, 0.25, 0.0, 0.2, (112, 150, 172))
    add_block(model, FR, 1.06, 1.25, 0.07, 0.27, 0.2, 0.235, (100, 96, 78))
    on_wall(model, FR, "s", 1.23, (0.14,), 0.055, 0.0, 0.16, (110, 62, 50))
    on_wall(model, FR, "s", 1.23, (0.21,), 0.05, 0.08, 0.16, (222, 222, 246))
    on_wall(model, FR, "back p", 0.25, (1.155,), 0.11, 0.07, 0.17,
            (222, 222, 246))
    for k in range(6):
        add_beam(model, FR.world(1.2, 0.32, 0.06 * k),
                 FR.world(1.2, 0.32, 0.06 * (k + 1)), 0.022,
                 (236, 232, 228) if k % 2 else (200, 24, 24))
    return model, mouth


SITES = {
    "Cementmill": Site("cementmill", DIMS, cementmill, PLOT),
    "Glass_factory": Site("glass_factory", DIMS, glass_factory, PLOT),
    "textile_factory": Site("textile_factory", DIMS, textile_factory, PLOT),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
