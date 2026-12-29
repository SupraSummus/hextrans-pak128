"""The railway depot: a brick shed between two stepped gables, a wide
arch in each, and an open canopy on one side."""
from __future__ import annotations

from tools.threed.building_kit import vault
from tools.threed.laid import bricks
from tools.threed.plot import limb, on_wall, plate
from tools.threed.props import shade
from tools.threed.render import LIT
from tools.threed.solids import Frame, add_block, add_face, ngon
from tools.threed.special_colours import (
    LAMP_YELLOW, PLAYER, WINDOW, WINDOW_LILAC)
from tools.threed.textures import cloud, seams

from .shell import (
    BACK, EXIT, LEFT, RIGHT, filled, shade_floor, side, wall)

BRICK, FRAME = (212, 100, 92), (112, 26, 24)
PANEL = (172, 50, 46)
SHEET = (130, 122, 104)
LAMP = LAMP_YELLOW
IRON, EDGE = (22, 26, 26), PLAYER[0][2]
W, P0, P1 = 0.455, -0.6, 0.46
EAVE, RIDGE = 0.45, 0.67
# Half of the outline of a gable, from the middle out.
STEPS = ((0.07, 0.72), (0.14, 0.68), (0.2, 0.62), (0.26, 0.55), (0.34, 0.5),
         (0.46, 0.47))
DOOR = vault(0.2, 0.31, 0.1)
NIGHT = (30, 34, 20)


def glass(f: Frame):
    """The panes of the wall that faces `-p`: they mirror the sky on the
    left of the screen, as pak128 has it."""
    return WINDOW_LILAC if f.world(0, -1, 0)[0] < f.world(0, 0, 0)[0] + 1e-6 \
        else WINDOW


def depot(model, fr: Frame):
    shade_floor(model, fr, -W, W, P0, P1, -0.35)
    f = {k: side(fr, k) for k in (EXIT, RIGHT, BACK, LEFT)}
    gable(model, f[EXIT], P0, DOOR)
    gable(model, f[BACK], -P1, None)
    for k in (RIGHT, LEFT):
        a, b = (P0, P1) if k == RIGHT else (-P1, -P0)
        flank(model, f[k], a, b)
    roof(model, fr)
    canopy(model, fr)


def gable(model, f: Frame, p, door):
    """An end wall; the arch in it is `door`, or has its leaves shut."""
    coat = bricks(f, BRICK)
    edge = 0.0
    top = []
    for s, z in STEPS:
        top += [(edge + 1e-4, z), (s, z)]
        edge = s
    line = [(-s, z) for s, z in reversed(top)] + top
    wall(model, f, -edge, edge, p, line, BRICK, door=door, t=0.04,
         top_shader=coat, inside=NIGHT, side_color=FRAME)
    edge = 0.0
    for k, (s, z) in enumerate(STEPS):        # the coping
        up = STEPS[k - 1][1] if k else z
        for sign in (-1, 1):
            a, b = sorted((sign * edge, sign * s))
            add_block(model, f, a, b, p - 0.012, p + 0.05, z, z + 0.028,
                      FRAME)
            a, b = sorted((sign * edge, sign * (edge + 0.024)))
            add_block(model, f, a, b, p - 0.012, p + 0.05, z, up + 0.028,
                      FRAME)
        edge = s
    for sign in (-1, 1):
        s = sign * 0.44
        add_block(model, f, s - 0.022, s + 0.022, p - 0.02, p + 0.03, 0.0,
                  0.52, FRAME)
    if not door:
        filled(model, f, p, DOOR, (24, 26, 14))
        for s in (-0.1, 0.1):           # the lights over the leaves
            pts = [q for q in DOOR if abs(q[0] - s) < 0.09 and q[1] > 0.33]
            a, b = min(q[0] for q in pts), max(q[0] for q in pts)
            plate(model, f, "p", p, [(a, 0.31), (b, 0.31),
                                     *sorted(pts, reverse=True)], glass(f),
                  off=0.01, material=LIT)
        on_wall(model, f, "p", p, (0.0,), 0.012, 0.0, 0.4, (52, 48, 30),
                0.012)
    rim = [(s * 1.1, z + 0.02) for s, z in DOOR]
    for (a, y0), (b, y1), (c, x1), (d, x0) in zip(
            DOOR, DOOR[1:], rim[1:], rim):
        plate(model, f, "p", p, [(a, y0), (b, y1), (c, x1), (d, x0)], FRAME,
              off=0.009)
    for s in (-0.13, 0.0, 0.13):
        low = 0.48
        arches_at(model, f, p, s, 0.055, low, 0.12 if not s else 0.09)
    for s in (-0.32, 0.32):
        plate(model, f, "p", p, ngon(s, 0.4, 0.033, 8), FRAME)
        plate(model, f, "p", p, ngon(s, 0.4, 0.024, 8), glass(f),
              off=0.01, material=LIT)
        arches_at(model, f, p, s, 0.065, 0.14, 0.14)
        add_block(model, f, s * 1.24 - 0.016, s * 1.24 + 0.016, p - 0.04, p,
                  0.27, 0.285, LAMP, material=LIT)
    on_wall(model, f, "p", p, (-0.32, 0.32), 0.24, 0.1, 0.115, PANEL)


def arches_at(model, f: Frame, p, s, w, z, h):
    """A window with an arched head in a red frame."""
    for grow, off, colour, stuff in ((0.016, 0.006, PANEL, None),
                                     (0.0, 0.01, glass(f), LIT)):
        a, top = w / 2 + grow, z + h + grow
        plate(model, f, "p", p, [(s - a, z - grow), (s + a, z - grow),
                                 (s + a, top - a * 0.6), (s + a * 0.4, top),
                                 (s - a * 0.4, top), (s - a, top - a * 0.6)],
              colour, off=off, material=stuff)


def flank(model, f: Frame, a, b):
    """A long wall in five bays of paired windows between iron posts."""
    coat = bricks(f, PANEL)
    wall(model, f, a, b, -W, EAVE, PANEL, top_shader=coat, inside=NIGHT)
    bay = (b - a) / 5
    on_wall(model, f, "p", -W, ((a + b) / 2,), b - a, 0.0, 0.1, BRICK)
    for k in range(5):
        t = a + bay * (k + 0.5)
        plate(model, f, "p", -W, [
            (t - 0.08, 0.1), (t + 0.08, 0.1), (t + 0.08, 0.33),
            (t + 0.05, 0.38), (t - 0.05, 0.38), (t - 0.08, 0.33)],
            shade(PANEL, 1.18))
        for q in (t - 0.034, t + 0.034):
            arches_at(model, f, -W, q, 0.04, 0.14, 0.18)
    for k in range(6):
        t = a + bay * k
        add_block(model, f, t - 0.014, t + 0.014, -W - 0.015, -W, 0.0,
                  EAVE - 0.05,
                  (58, 14, 16))


def slope(s):
    """Height of the roof."""
    return RIDGE - (RIDGE - EAVE) * abs(s) / W


def sheet(model, fr: Frame, s0, z0, s1, z1, p0, p1, colour, **kw):
    """Roofing from `s0` up to `s1`."""
    add_face(model, [fr.world(s0, p0, z0), fr.world(s0, p1, z0),
                     fr.world(s1, p1, z1), fr.world(s1, p0, z1)], colour,
             outward=fr.world((s0 + s1) / 2, (p0 + p1) / 2, 0.0), **kw)


def ribbed(fr: Frame):
    """Old sheets, ribbed down the slope from a ridge along `p`, no two
    of one shade."""
    sheets = seams(side(fr, RIGHT), SHEET, pitch=0.052)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = sheets(wx, wy, sx, sy, wz)
        s, p = fr.local(wx, wy)
        return rgb * (0.72 + 0.5 * cloud(p * 2, s, 0.12))[:, None], keep
    return shader


def roof(model, fr: Frame):
    ribs = ribbed(fr)
    for sign in (-1, 1):
        out = 0.52 * sign
        a, b = P0 + 0.03, P1 - 0.03
        sheet(model, fr, out, slope(out), 0.0, RIDGE, a, b, SHEET,
              shader=ribs)
        sheet(model, fr, out, slope(out) - 0.02, 0.0, RIDGE - 0.02, a, b,
              shade(SHEET, 0.5))
        for k in range(5):              # rooflights
            p = -0.49 + 0.215 * k
            sheet(model, fr, sign * 0.4, slope(0.4) + 0.006, sign * 0.13,
                  slope(0.13) + 0.006, p - 0.028, p + 0.028,
                  WINDOW_LILAC)
        # The raised ridge, open under its edges.
        lift, edge, c, d = 0.06, 0.18 * sign, -0.42, 0.33
        sheet(model, fr, edge, slope(edge) + lift, 0.0, RIDGE + lift, c, d,
              shade(SHEET, 1.05), shader=ribs)
        q0, q1 = sorted((edge, edge + 0.02 * sign))
        add_block(model, fr, q0, q1, c, d, slope(edge), slope(edge) + lift,
                  IRON)
        add_block(model, fr, *sorted((edge, edge + 0.024 * sign)), c, d,
                  slope(edge) + lift * 0.45, slope(edge) + lift * 0.75, EDGE)
        for p, out in ((c, -0.01), (d, 0.01)):
            for lo, hi, off, colour in ((0.0, 1.0, 0.0, IRON),
                                        (0.45, 0.75, out, EDGE)):
                add_face(model, [fr.world(s, p + off, slope(s) + lift * z)
                                 for s, z in ((edge, lo), (0.0, lo),
                                              (0.0, hi), (edge, hi))],
                         colour, outward=fr.world(0, 0, 0.4))
    add_block(model, fr, -0.125, -0.095, 0.115, 0.145, 0.6, 0.77, FRAME)


def canopy(model, fr: Frame):
    """The sheet roof on posts beside the shed."""
    ribs = ribbed(fr)
    s1, z1 = 0.76, 0.36
    for dz, colour, shader in ((0.0, shade(SHEET, 0.5), None),
                               (0.015, SHEET, ribs)):
        sheet(model, fr, s1, z1 + dz, 0.48, slope(0.48) + 0.01 + dz, -0.04,
              0.36, colour, shader=shader)
    for p in (-0.02, 0.34):
        limb(model, fr, [(s1 - 0.02, p, 0.0), (s1 - 0.02, p, z1)], 0.028,
             FRAME)
