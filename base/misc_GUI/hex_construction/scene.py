"""The construction sites: what the game shows on every tile of a building
that is rising, and in place of the hidden ones.

    python3 -m base.misc_GUI.hex_construction.scene
    python3 -m base.misc_GUI.hex_construction.scene --preview out.png
    python3 -m tools.threed.square_diff \\
        base.misc_GUI.hex_construction.scene -o diff.png

`construction.dat` names one image a kind of building, cell `n` of the
sheet for kind `n`: a building of any size and layout repeats it on each
of its tiles, summer and winter (`gebaeude_t::get_image` in the engine).
Several kinds share a site, as in pak128 (`KINDS`).

The pits reach below z = 0 (`HexCamera.dug`).  The sites stand on the square plot of `tools/threed/plot.py`.  Cobbles
round a site are the pavement of a town and go on to the edges of the
hex; the ones out in the open keep the plot with its rim of grass.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from factories.hex_quarries.ground import around, place
from tools.threed.bespoke import bake_atlas
from tools.threed.building_kit import AMBIENT, CAMERA, preview
from tools.threed.factory_kit import log
from tools.threed.plot import PLOT, Look, edges, limb, paved, plate
from tools.threed.props import (
    TYRE, along, chamfered, lifted, motorcar, pile, rect, ring_solid, shade,
    terrain, wheel)
from tools.threed.render import Model, render
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_prism, add_spheroid, steady)
from tools.threed.square_diff import View
from tools.threed.textures import cloud, masonry, mesh, sheeting, yard
from tools.threed.way import edge_frame

SHEET = Path(__file__).resolve().parents[1] / "construction_hex.png"

COBBLE = (112, 121, 106)
EARTH = (118, 94, 78)
CLAY = (122, 88, 36)
DARK = (74, 58, 50)
SAND = (192, 166, 150)
LILAC = (190, 178, 202)
GRASS = (98, 124, 40)
BRICK = (240, 116, 86)
BOARD = (228, 140, 90)
SHEET_IRON = (156, 156, 158)
OCHRE = (184, 145, 34)
STEEL = (238, 230, 40)
ROPE = (112, 72, 58)
SLATE = (74, 80, 92)
TIMBER = (196, 160, 74)
BLUE = (28, 30, 220)
HELMET = (250, 240, 20)
RUST = (236, 72, 34)


# --- Ground -------------------------------------------------------------------

def rubble(fr: Frame, base, *, discs=(), lines=(), zones=(), grain=0.55):
    return yard(fr, base, grain=grain, blotch=0.2, discs=discs, lines=lines,
                zones=zones)


def pit(model, fr: Frame, hole, depth, wall, kerb, floor, margin):
    """A square `hole` `(s0, s1, p0, p1)`, `depth` deep, its walls lined
    with `wall`, a shader, and a `kerb` round it; the floor has the shader
    `floor`, the ground out to the edge of the plot `margin`."""
    s0, s1, p0, p1 = hole
    q = PLOT
    add_face(model, [fr.world(s, p, -depth) for s, p in rect(*hole)], EARTH,
             outward=fr.world(0, 0, -9), shader=floor)
    for r in ((-q, s0, -q, q), (s1, q, -q, q), (s0, s1, -q, p0),
              (s0, s1, p1, q)):
        add_face(model, [fr.world(s, p, 0.003) for s, p in rect(*r)], EARTH,
                 outward=fr.world(0, 0, -9), shader=margin)
    # Only the two far walls are seen, from inside.
    for a, b in (((s0, p0), (s0, p1)), ((s0, p1), (s1, p1))):
        add_face(model, [fr.world(*a, -depth), fr.world(*b, -depth),
                         fr.world(*b, 0.0), fr.world(*a, 0.0)], EARTH,
                 outward=fr.world(2 * s0, 2 * p1, -depth), shader=wall)
    around(model, fr, rect(-q, q, -q, q))
    k = 0.016
    for r in ((s0 - k, s0, p0 - k, p1 + k), (s1, s1 + k, p0 - k, p1 + k),
              (s0, s1, p0 - k, p0), (s0, s1, p1, p1 + k)):
        add_block(model, fr, *r, 0.0, 0.014, kerb)


def fence(model, fr: Frame, a, b, h, colour, shader, *, t=0.022, z=0.0):
    """A hoarding along an axis of the frame from `a` to `b`, `t` thick."""
    (s0, p0), (s1, p1) = a, b
    along_p = s0 == s1
    r = (s0, s0 + t, *sorted((p0, p1))) if along_p else \
        (*sorted((s0, s1)), p0, p0 + t)
    add_block(model, fr, *r, z, h, shade(colour, 1.08), side_color=colour,
              side_shader=shader)


# --- What lies about ----------------------------------------------------------

def barrels(model, fr, spots, colour, *, z=0.0, r=0.052, h=0.1, lid=None):
    for s, p in spots:
        add_frustum(model, fr, s, p, r, r, z, z + h, lid or shade(colour, 1.2),
                    n=10, side_color=colour)


def crates(model, fr, spots, colour, size, *, z=0.0):
    """Pallets of bricks, `size` `(along s, along p, high)`."""
    ds, dp, h = (v / 2 for v in size)
    wall = masonry(fr, colour, h=0.034, w=0.05, vary=0.5, joint=0.6)
    for s, p in spots:
        add_block(model, fr, s - ds, s + ds, p - dp, p + dp, z, z + 2 * h,
                  shade(colour, 0.95), side_color=colour, side_shader=wall)


def boulders(model, fr, spots, colour=(150, 160, 150)):
    """Big stones, light on top."""
    def paint(wx, wy, sx, sy, wz):
        k = 0.2 + 0.95 * np.clip(wz / 0.12, 0, 1) \
            + 0.8 * (cloud(wx + wz, wy, 0.03) - 0.5)
        return np.clip(np.array(colour, float) * k[:, None], 0, 255), \
            np.ones(len(wx), bool)
    paint.wants_z = True
    for s, p in spots:
        add_spheroid(model, fr, s, p, 0.05, 0.075, colour, rise=0.95, n=9,
                     rings=6, shader=paint)


def workman(model, fr, s, p, *, z=0.0, coat=BLUE, a=0.0):
    """A man in overalls and a helmet, a little larger than life, as pak128
    drew them."""
    f = along(fr, s, p, a)
    for q in (-0.013, 0.013):
        add_block(model, f, -0.014, 0.014, q - 0.01, q + 0.01, z, z + 0.08,
                  shade(coat, 0.75))
    add_block(model, f, -0.015, 0.015, -0.024, 0.024, z + 0.075, z + 0.14,
              coat)
    limb(model, f, [(0.0, 0.026, z + 0.125), (0.05, 0.03, z + 0.105)], 0.016,
         coat)
    add_spheroid(model, f, 0.0, 0.0, z + 0.155, 0.022, HELMET, rings=4, n=8)


def lattice(model, fr: Frame, a, b, w, colour, *, step=None):
    """An open girder of `w` square between two points of the frame, one
    axis of it apart: a beam in each corner and braces on each side."""
    a, b = np.array(a, float), np.array(b, float)
    axis = int(np.argmax(np.abs(b - a)))
    u, v = (np.eye(3)[k] * w / 2 for k in range(3) if k != axis)
    corners = [-u - v, u - v, u + v, v - u]
    length = abs((b - a)[axis])
    n = max(2, round(length / (step or 1.1 * w)))
    for i, c in enumerate(corners):
        d = corners[(i + 1) % 4]
        limb(model, fr, [a + c, b + c], 0.018, colour)
        for k in range(n):
            q0, q1 = (a + (b - a) * (k + j) / n for j in (0, 1))
            if (k + i) % 2:
                q0, q1 = q1, q0
            limb(model, fr, [q0 + c, q1 + d], 0.013, shade(colour, 0.72))


def crane(model, fr: Frame, s, p, w, *, foot, jib_z, top, jib, back, drop, load):
    """A tower crane on `(s, p)`, its mast `w` square: its jib reaches `jib` along `p`, the short
    end `back` the other way, both with their sign; the `load`, a colour,
    hangs `drop` below the tip."""
    lattice(model, fr, (s, p, foot), (s, p, jib_z), w, STEEL)
    lattice(model, fr, (s, p, jib_z), (s, p, top), 0.04, STEEL)
    lattice(model, fr, (s, p + back, jib_z + 0.03), (s, p + jib, jib_z + 0.03),
            0.04, STEEL)
    for q in (0.96 * back, 0.98 * jib):
        limb(model, fr, [(s, p, top), (s, p + q, jib_z + 0.06)], 0.014, ROPE)
    tip, low = p + 0.98 * jib, jib_z - drop
    limb(model, fr, [(s, tip, jib_z), (s, tip, low)], 0.017, ROPE)
    crates(model, fr, [(s, tip)], load, (0.075, 0.075, 0.12), z=low - 0.12)


# --- Machines -----------------------------------------------------------------

def bulldozer(model, f: Frame):
    """The yellow one, its blade towards `+s`: grey tracks, a cab at the
    back, a long bonnet with a dark end."""
    body, dark = (255, 190, 60), (226, 164, 10)
    for q in (-0.07, 0.07):
        ring_solid(model, f, rect(-0.17, 0.12, q - 0.028, q + 0.028), 0.0,
                   rect(-0.155, 0.105, q - 0.028, q + 0.028), 0.075,
                   (150, 150, 156))
        for at in (-0.165, 0.09):
            add_block(model, f, at, at + 0.03, q - 0.031, q + 0.031, 0.01,
                      0.055, (250, 206, 20))
        for k in range(5):
            at = -0.115 + 0.045 * k
            plate(model, f, "p", q - 0.028, [
                (at, 0.028), (at + 0.018, 0.028), (at + 0.018, 0.046),
                (at, 0.046)], (255, 220, 20))
    add_block(model, f, -0.15, 0.1, -0.055, 0.055, 0.05, 0.1, dark)
    add_block(model, f, -0.03, 0.11, -0.042, 0.042, 0.1, 0.135, body,
              side_color=dark)
    add_block(model, f, 0.11, 0.118, -0.036, 0.036, 0.075, 0.125, (120, 40, 10))
    add_block(model, f, -0.15, -0.035, -0.055, 0.055, 0.1, 0.205, dark)
    add_block(model, f, -0.158, -0.027, -0.062, 0.062, 0.205, 0.218, body)
    for side, wall in (("p", -0.055), ("s", -0.035)):
        a, b = (-0.135, -0.05) if side == "p" else (-0.04, 0.04)
        plate(model, f, side, wall, [(a, 0.145), (b, 0.145), (b, 0.18),
                                     (a, 0.18)], (128, 132, 140))
    limb(model, f, [(0.05, 0.0, 0.13), (0.05, 0.0, 0.185)], 0.016, SLATE)
    for q in (-0.07, 0.07):
        limb(model, f, [(0.0, q * 1.35, 0.04), (0.17, q * 1.35, 0.03)], 0.02,
             dark)
    ring_solid(model, f, rect(0.17, 0.2, -0.13, 0.13), 0.0,
               rect(0.16, 0.178, -0.13, 0.13), 0.085, (240, 206, 40))


def small_dozer(model, fr: Frame, s, p, z):
    """The red and yellow one down in the pit, its orange blade towards
    `+p`, a green jerrycan on the back of it."""
    f = along(fr, s, p, 90)
    for q in (-0.06, 0.06):
        ring_solid(model, f, rect(-0.12, 0.12, q - 0.024, q + 0.024), z,
                   rect(-0.105, 0.105, q - 0.024, q + 0.024), z + 0.06,
                   (250, 24, 16))
    add_block(model, f, -0.17, -0.09, -0.07, 0.07, z + 0.02, z + 0.095,
              (250, 70, 34))
    add_block(model, f, -0.09, 0.12, -0.075, 0.075, z + 0.06, z + 0.08, SLATE)
    ring_solid(model, f, rect(-0.085, 0.1, -0.06, 0.06), z + 0.08,
               rect(-0.05, 0.08, -0.045, 0.045), z + 0.18, (255, 250, 20),
               side_color=(255, 224, 10))
    add_block(model, f, 0.1, 0.12, -0.05, 0.05, z + 0.06, z + 0.17, SLATE)
    add_block(model, f, -0.14, -0.1, -0.02, 0.02, z + 0.095, z + 0.15,
              (20, 170, 60))
    ring_solid(model, f, rect(0.15, 0.18, -0.13, 0.13), z,
               rect(0.13, 0.155, -0.13, 0.13), z + 0.13, (255, 134, 24))


def wheel_loader(model, f: Frame):
    """The green one on four large wheels, its slate bucket to `+s`."""
    green, dark = (166, 250, 22), (128, 196, 20)
    for at in (-0.14, 0.13):
        for q in (-0.1, 0.1):
            wheel(model, f, at, q, 0.077, TYRE, w=0.05)
            log(model, along(f, at, q, 90), 0, 0, 0.077, 0.066, 0.032, 10,
                bark=(206, 216, 30), end=(206, 216, 30))
    ring_solid(model, f, rect(-0.24, -0.02, -0.075, 0.075), 0.07,
               rect(-0.225, -0.03, -0.065, 0.065), 0.19, green,
               side_color=dark)
    add_block(model, f, -0.03, 0.2, -0.07, 0.07, 0.07, 0.125, green,
              side_color=dark)
    # The cab: panes between posts, under a roof.
    add_block(model, f, -0.02, 0.09, -0.055, 0.055, 0.125, 0.215, (48, 66, 72))
    for a in (-0.02, 0.078):
        for q in (-0.057, 0.045):
            add_block(model, f, a, a + 0.014, q, q + 0.014, 0.125, 0.22, green)
    add_block(model, f, -0.03, 0.1, -0.062, 0.062, 0.215, 0.232, green)
    for at in (-0.14, 0.13):
        for q in (-0.1, 0.1):
            add_prism(model, along(f, at, q), chamfered(-0.07, 0.07, 0.03,
                                                        0.012),
                      0.135, 0.15, green)
    iron = (72, 84, 98)
    for q in (-0.05, 0.05):
        limb(model, f, [(0.15, q, 0.12), (0.27, q, 0.06)], 0.026, iron)
    ring_solid(model, f, rect(0.24, 0.33, -0.15, 0.15), 0.01,
               rect(0.23, 0.36, -0.15, 0.15), 0.1, (60, 70, 84),
               side_color=iron)


# --- The sites ----------------------------------------------------------------

def yard_site(model, fr: Frame, look: Look):
    """A walled yard in town: earth heaved up in it, a bulldozer."""
    clods = [(s, p, 0.05, (96, 74, 24)) for s, p in (
        (-0.2, 0.36), (-0.1, 0.24), (-0.24, 0.12), (0.02, 0.3), (0.0, 0.02),
        (0.24, -0.16), (0.16, -0.3), (-0.02, -0.12))]
    r = 0.5
    paved(model, fr, look, COBBLE, setts=0.055, grain=0.85)
    add_face(model, [fr.world(s, p, 0.005) for s, p in
                     rect(-0.46, r, -r, 0.46)], EARTH,
             outward=fr.world(0, 0, -9),
             shader=rubble(fr, CLAY, discs=[
                 (-0.2, 0.16, 0.36, EARTH), (0.06, 0.14, 0.28, EARTH),
                 (0.16, -0.18, 0.26, EARTH), (-0.06, -0.1, 0.24, EARTH),
                 (0.28, -0.3, 0.14, DARK), *clods],
                 zones=[(-0.46, -0.44, -r, 0.46, (30, 20, 12)),
                        (-0.46, r, 0.44, 0.46, (60, 40, 24)),
                        (-0.46, r, -r, 0.012 - r, (30, 26, 16)),
                        (r - 0.012, r, -r, 0.46, (30, 26, 16))]))
    wall = masonry(fr, BRICK, h=0.028, w=0.07, vary=0.3, joint=0.8)
    fence(model, fr, (-0.482, -r), (-0.482, 0.482), 0.125, BRICK, wall)
    fence(model, fr, (-0.482, 0.46), (0.5, 0.46), 0.125, BRICK, wall)
    barrels(model, fr, [(-0.39, -0.26), (-0.395, -0.13), (-0.4, 0.01)],
            (226, 40, 16), lid=(236, 104, 62))
    pile(model, fr, 0.2, 0.05, 0.13, 0.075, (116, 86, 14))
    add_block(model, fr, 0.27, 0.43, 0.24, 0.35, 0.0, 0.17, (214, 116, 16),
              side_color=(226, 112, 10))
    for q, z in ((0.32, 0.12), (0.38, 0.1), (0.32, 0.04), (0.38, 0.03)):
        plate(model, fr, "p", 0.24, [(q, z), (q + 0.022, z),
                                     (q + 0.022, z + 0.016),
                                     (q, z + 0.016)], (110, 96, 84))
    add_block(model, fr, 0.37, 0.48, 0.36, 0.45, 0.0, 0.14, (126, 134, 160),
              side_shader=sheeting(fr, (74, 78, 72), pitch=0.04, depth=0.5))
    place(model, fr, -0.17, -0.36, 0.0, bulldozer, size=0.86)


def hoarding(model, fr: Frame, look: Look):
    """The yard with the hoarding of what is to come: a burger."""
    yard_site(model, fr, look)
    post = (138, 178, 220)
    for p in (-0.47, -0.1):
        add_block(model, fr, 0.5, 0.52, p - 0.025, p + 0.025, 0.0, 0.2, post)
    p0, p1, z0, z1 = -0.57, 0.03, 0.12, 0.445
    add_block(model, fr, 0.5, 0.522, p0, p1, z0, z1, post,
              side_shader=burger(fr, p0, p1, z0, z1))


def burger(fr: Frame, p0, p1, z0, z1):
    """The poster: a yellow W and a burger on red, a line of print below."""
    red, yellow, bun = (505, 10, 4), (505, 445, 0), (430, 335, 195)

    def shader(wx, wy, sx, sy, wz):
        t = (fr.local(wx, wy)[1] - p0) / (p1 - p0)
        z = (wz - z0) / (z1 - z0)
        rgb = np.repeat(np.array([red], float), len(wx), 0)
        # The W: two strokes round the bottom, red between them.
        for at in (0.16, 0.36):
            d = np.sqrt(((t - at) / 0.13) ** 2
                        + (np.minimum(z - 0.5, 0) / 0.24) ** 2)
            hole = np.sqrt(((t - at) / 0.075) ** 2
                           + (np.minimum(z - 0.5, 0) / 0.17) ** 2)
            rgb[(d < 1) & (hole > 1)] = yellow
        on = (t > 0.54) & (z > 0.34)
        rgb[on & (z - 0.55 < 1.4 * (t - 0.5))] = bun
        rgb[on & (z > 0.44) & (z < 0.62)] = (320, 110, 118)
        leaf = on & (np.abs(z - 0.5 - 0.05 * np.sign(
            (t / 0.08) % 1 - 0.5)) < 0.05)
        rgb[leaf] = (90, 380, 60)
        rgb[on & (np.abs(z - 0.56) < 0.03) & (t < 0.72)] = (400, 390, 360)
        rgb[(np.abs(z - 0.17) < 0.055) & (t > 0.06) & (t < 0.9)
            & ((t / 0.055) % 1 < 0.7)] = (390, 170, 10)
        return rgb, np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def in_the_pit(model, fr: Frame, z, loam):
    """What both pits hold: posts, bricks, drums, workmen, sand."""
    add_block(model, fr, -0.47, -0.42, -0.47, -0.4, z, 0.18, TIMBER)
    limb(model, fr, [(-0.29, -0.27, z), (-0.47, -0.25, 0.2)], 0.035, TIMBER)
    add_block(model, fr, 0.33, 0.47, 0.43, 0.48, z, z + 0.03, TIMBER)
    crates(model, fr, [(-0.24, -0.16)], (142, 88, 80), (0.12, 0.28, 0.09),
           z=z)
    barrels(model, fr, [(-0.4, 0.31), (-0.29, 0.36), (-0.41, 0.43)], SLATE,
            z=z, r=0.058, h=0.12)
    for s, p, a in ((-0.4, -0.09, 0), (-0.38, 0.11, -60), (-0.43, 0.26, 30)):
        workman(model, fr, s, p, z=z, a=a)

    def height(s, p):
        d = math.hypot((s - 0.13) / 0.42, (p - 0.28) / 0.31)
        x, y = np.array([s]), np.array([p])
        return 0.085 * (1.0 - d * (
            0.85 + 0.3 * float(cloud(x, y, 0.12)[0]))) - 0.01
    lifted(model, z, lambda m: terrain(
        m, fr, height, -0.23, 0.49, 0.03, 0.55, 18, 18,
        rubble(fr, loam, grain=0.22)))


def open_pit(model, fr: Frame, clad, colour, floor, margin, kerb):
    """The pit, a hoarding behind it and at the near corner; both are of
    `clad`, a shader of a colour, in the shade down in the pit."""
    wall, lining = clad(colour), clad(shade(colour, 0.78))
    hole, depth = (-0.55, 0.5, -0.5, 0.56), 0.14
    earth = yard(fr, margin, grain=0.4, blotch=0.25, lines=[
        (*a, *b, 0.03, GRASS) for a, b in edges(
            [(-PLOT, -PLOT), (PLOT, -PLOT), (PLOT, PLOT), (-PLOT, PLOT)])])
    pit(model, fr, hole, depth, lining, kerb, floor, earth)
    fence(model, fr, (-0.585, -0.03), (-0.585, 0.6), 0.145, colour, wall)
    fence(model, fr, (-0.585, 0.578), (0.49, 0.578), 0.14, colour, wall)
    fence(model, fr, (0.18, -0.52), (0.52, -0.52), 0.115, colour, wall)
    fence(model, fr, (0.498, -0.52), (0.498, -0.2), 0.115, colour, wall)
    return -depth


def boarded_pit(model, fr: Frame, look: Look):
    """A pit lined with boards, a small bulldozer at work in it."""
    z = open_pit(model, fr, partial(masonry, fr, h=0.034, w=0.22, vary=0.16,
                                    joint=0.86), BOARD,
                 rubble(fr, (142, 106, 74), grain=0.2, discs=[
                     (0.1, -0.28, 0.2, (122, 98, 48))]),
                 (152, 118, 94), (228, 176, 128))
    in_the_pit(model, fr, z, SAND)
    # The auger: a dark shaft, the earth it brought up at its head.
    limb(model, fr, [(-0.33, -0.32, z), (-0.42, -0.36, 0.25)], 0.032,
         (48, 58, 64))
    add_spheroid(model, fr, -0.46, -0.4, 0.25, 0.05, (110, 66, 46), rise=0.6,
                 n=7, rings=5)
    add_spheroid(model, fr, -0.41, -0.33, 0.17, 0.035, (60, 72, 80), n=7,
                 rings=5)
    limb(model, fr, [(-0.42, -0.36, 0.25), (-0.43, -0.34, 0.34)], 0.018,
         (70, 40, 34))
    small_dozer(model, fr, 0.09, 0.0, z)


def crane_pit(model, fr: Frame, look: Look):
    """The same pit behind sheet iron, a crane over it."""
    z = open_pit(model, fr, partial(sheeting, fr, pitch=0.05, depth=0.2),
                 SHEET_IRON,
                 rubble(fr, (122, 106, 118), grain=0.35, discs=[
                     (-0.02, -0.22, 0.14, (150, 122, 66))]),
                 (150, 114, 96), (142, 172, 156))
    in_the_pit(model, fr, z, LILAC)
    for h in (-0.09, 0.0):
        limb(model, fr, [(-0.5, -0.12, h), (-0.5, 0.3, h)], 0.022,
             (190, 92, 66))
    crane(model, fr, 0.28, -0.27, 0.072, foot=z, jib_z=0.86, top=1.16, jib=0.63,
          back=-0.43, drop=0.36, load=(150, 88, 66))
    # What the hook holds behind the mast.
    limb(model, fr, [(-0.3, 0.42, z), (-0.3, 0.42, 0.2)], 0.02, (90, 60, 40))
    limb(model, fr, [(-0.3, 0.42, 0.2), (-0.36, 0.34, 0.2)], 0.028,
         (200, 12, 14))


def rubble_site(model, fr: Frame, look: Look):
    """An open site under a crane: heaved earth, stones, a wheel loader;
    the pit of the boards is filled in but for a corner."""
    def height(s, p):
        hollow = min(1.0, max(0.0, (s + 0.12) / 0.2),
                     max(0.0, (p - 0.2) / 0.14)) if s < 0.485 else 0.0
        x, y = np.array([s]), np.array([p])
        return -0.1 * hollow + 0.03 * float(cloud(x, y, 0.13)[0]) \
            * (s < 0.44) * (abs(p) < 0.55)
    lilac = (150, 142, 158)
    paint = rubble(fr, EARTH, discs=[
        (0.32, 0.42, 0.18, SAND), (0.2, 0.4, 0.12, SAND),
        (-0.4, -0.38, 0.14, lilac), (-0.02, -0.1, 0.16, lilac),
        (0.0, 0.12, 0.05, CLAY), (0.2, -0.05, 0.05, CLAY),
        (-0.3, 0.28, 0.07, (92, 82, 90)), (0.0, 0.42, 0.06, (92, 82, 90)),
        (0.1, 0.42, 0.05, (92, 82, 90)), (0.5, 0.0, 0.05, (92, 82, 90)),
        (0.5, -0.32, 0.12, DARK), (0.54, -0.2, 0.08, (92, 82, 90))],
        zones=[(-0.1, PLOT, -PLOT, -0.52, (174, 154, 136)),
               (0.55, PLOT, -PLOT, -0.2, (174, 154, 136))],
        lines=[(0.61, -0.18, 0.61, 0.62, 0.03, GRASS)])
    n = 28
    q = PLOT
    terrain(model, fr, height, -0.6, q, -q, 0.578, n, n, paint, whole=True)
    boards = masonry(fr, BOARD, h=0.034, w=0.22, vary=0.16, joint=0.86)
    planks = masonry(fr, OCHRE, h=0.03, w=0.3, vary=0.12, joint=0.94)
    fence(model, fr, (-q, -q), (-q, 0.6), 0.1, OCHRE, planks, t=0.03)
    fence(model, fr, (-q, -q), (-0.05, -q), 0.1, OCHRE, planks, t=0.03)
    fence(model, fr, (-0.46, 0.578), (0.49, 0.578), 0.14, BOARD, boards,
          z=-0.11)
    add_block(model, fr, 0.485, 0.505, 0.06, 0.6, 0.0, 0.03, (222, 164, 118),
              side_shader=boards)
    add_block(model, fr, 0.33, 0.47, 0.47, 0.52, -0.1, -0.06, TIMBER)
    boulders(model, fr, [(-0.52, -0.33), (-0.45, -0.45), (-0.35, -0.42),
                         (-0.19, 0.06), (-0.12, -0.05), (-0.05, 0.03),
                         (0.04, -0.1)])
    crates(model, fr, [(-0.52, 0.17), (-0.42, 0.26), (-0.55, 0.32)], RUST,
           (0.11, 0.11, 0.075))
    # A shaft of concrete rings, tarred, its lid not yet on.
    add_frustum(model, fr, -0.42, 0.53, 0.09, 0.09, 0.0, 0.41, (216, 172, 130),
                n=16, side_shader=sheeting(fr, (92, 86, 96), pitch=0.09,
                                           depth=0.3))
    crane(model, fr, -0.375, 0.42, 0.056, foot=0.0, jib_z=0.61, top=0.83, jib=-0.55,
          back=0.27, drop=0.17, load=RUST)
    add_block(model, fr, -0.335, -0.3, 0.33, 0.38, 0.36, 0.4, (214, 10, 12))
    add_block(model, fr, -0.335, -0.31, 0.36, 0.39, 0.26, 0.31, (250, 210, 90))
    place(model, fr, 0.2, -0.44, 0.0, wheel_loader, size=0.94)


def works_site(model, fr: Frame, look: Look):
    """A walled builder's yard: heaps of gravel, a hut by the gate, the
    boss's car on the cobbles."""
    paved(model, fr, look, (128, 119, 97), setts=0.05, grain=0.65)
    s0, s1, p0, p1, h = -0.35, 0.585, -0.375, 0.455, 0.185
    t = 0.022
    gate_s, gate_p = 0.35, -0.16
    add_face(model, [fr.world(s, p, 0.005) for s, p in
                     ((s0, p0), (gate_s, p0), (s1, gate_p), (s1, p1))], EARTH,
             outward=fr.world(0, 0, -9), shader=rubble(fr, (124, 94, 80)))
    add_face(model, [fr.world(s, p, 0.005) for s, p in
                     ((s0, p0), (s1, p1), (s0, p1))], EARTH,
             outward=fr.world(0, 0, -9),
             shader=rubble(fr, (124, 94, 80), discs=[
                 (0.02, 0.42, 0.05, CLAY), (0.0, 0.18, 0.05, CLAY)]))
    red = (222, 100, 74)
    wall = masonry(fr, red, h=0.05, w=0.3, vary=0.14, joint=0.94)
    fence(model, fr, (s0, p0), (s0, p1), h, red, wall, t=t)
    fence(model, fr, (s0, p1), (s1 + t, p1), h, red, wall, t=t)
    fence(model, fr, (s0, p0), (gate_s, p0), h, red, wall, t=t)
    fence(model, fr, (s1, gate_p), (s1, p1), h, red, wall, t=t)
    # The gate of netting, across the corner.
    face = [fr.world(gate_s, p0, 0), fr.world(s1, gate_p, 0),
            fr.world(s1, gate_p, h * 0.9), fr.world(gate_s, p0, h * 0.9)]
    add_face(model, face, (176, 176, 180), shader=mesh((190, 188, 190)),
             outward=fr.world(0, 0, h / 2))
    # The hut: white, a blue window, a tarred roof.
    add_block(model, fr, 0.4, 0.57, -0.13, 0.2, 0.0, 0.2, (44, 40, 32),
              side_color=(250, 252, 255),
              side_shader=sheeting(fr, (250, 250, 255), pitch=0.05,
                                   depth=0.08))
    plate(model, fr, "p", -0.13, [(0.43, 0.09), (0.52, 0.09), (0.52, 0.16),
                                  (0.43, 0.16)], (150, 200, 232))
    pile(model, fr, -0.18, 0.08, 0.2, 0.17, (214, 208, 184))
    pile(model, fr, -0.13, 0.36, 0.21, 0.2, (156, 154, 152))
    fence(model, fr, (-0.34, 0.225), (0.0, 0.225), 0.13, (190, 136, 40),
          sheeting(fr, (190, 136, 40), pitch=0.05, depth=0.25), t=0.02)
    for k in range(3):
        q = -0.31 + 0.05 * k
        add_block(model, fr, -0.3, 0.04, q - 0.016, q + 0.016, 0.0, 0.165,
                  (238, 238, 240))
    motorcar(model, fr, 0.27, -0.49, (178, 134, 34), a=180)


# What `construction.dat` says of its images, in order.
KINDS = (yard_site,       # a city building, and any while it is rising
         boarded_pit,     # attraction in a town
         boarded_pit,     # attraction in the country
         rubble_site,     # monument
         crane_pit,       # factory
         rubble_site,     # town hall
         boarded_pit,     # other
         yard_site,       # houses
         hoarding,        # shops
         works_site)      # industry of a town
TO_HEX = (yard_site, hoarding, works_site)


def model_of(site, square=False) -> Model:
    """`square` leaves the ground as pak128 has it."""
    model = Model()
    site(model, edge_frame("SE"), Look(to_hex=site in TO_HEX and not square))
    return steady(model)


def square_views():
    """What `tools.threed.square_diff` compares, each site once."""
    for site in dict.fromkeys(KINDS):
        yield View("base/misc_GUI/construction.dat/Construction",
                   partial(model_of, site, True), 30.0, 2 * PLOT,
                   key=f"image[{KINDS.index(site)}]", ambient=AMBIENT)


def bake_pakset() -> None:
    camera = replace(CAMERA, dug=True)
    cells = {site: render(model_of(site), camera, ground=True)
             for site in dict.fromkeys(KINDS)}
    bake_atlas(out_png=SHEET, entries=[
        (f"Image[{k}]", partial(cells.get, site))
        for k, site in enumerate(KINDS)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preview", type=Path,
                    help="write the sites on grass here instead of baking")
    a = ap.parse_args()
    if a.preview:
        preview([model_of(site) for site in dict.fromkeys(KINDS)], (1, 1),
                a.preview, cols=3, dug=True)
    else:
        bake_pakset()
