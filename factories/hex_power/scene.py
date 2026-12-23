"""3D models of pak128's power plants for the hex grid: the old coal
plant, the waste incinerator, the geothermal plant, the wind turbine,
the solar plants and the fields of mirrors that feed them.

Each stands where the original has it, on the square plot of that one:
the plan coordinates `s` and `p` are read off its sheet.  In the plants
of `Dims=3,3` the walls that show there face `+s` and `-p`, in the
smaller ones `+s` and `+p`.  Only the incinerator has ground of its own;
round the others lies the engine's, but for a few patches.

The oil and the shaft-mine plants are elsewhere (`factories/hex_oil`).
A field is a single image on one tile, `power_fields_hex.png` beside the
`.dat` files, a column each.

    python3 -m factories.hex_power.scene
    python3 -m factories.hex_power.scene --preview sheet.png
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.bespoke import bake_atlas
from tools.threed.building_kit import (
    AMBIENT, add_beam, rewrite_images)
from tools.threed.factory_kit import lattice_tower, warning_lights
from tools.threed.plot import (
    dome, gabled, gateway, lathe, limb, on_wall, sashes)
from tools.threed.props import (
    along, flat_block, lying_tank, motorcar, pipe, plot_of, rect, ring_solid,
    shade, turned_frame, vaulted, wall_sign)
from tools.threed.render import (
    GLASS, LIT, METAL, HexCamera, Model, render, unit)
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_prism, add_solid,
    add_spheroid)
from tools.threed.special_colours import LAMPS
from tools.threed.textures import (
    cloud, curtain, felt, glazing, masonry, render_coat, seams, sheeting,
    water, weathered, yard)

POWER_DIR = Path(__file__).resolve().parent.parent / "powerplants"

CONCRETE = (190, 188, 180)
STEEL = (178, 182, 188)
DARK = (58, 60, 66)
PANE = (62, 78, 104)
COPPER = (236, 178, 146)
MIRROR = (96, 146, 206)


# --- Parts --------------------------------------------------------------------

def world_dir(fr, a, rise):
    """Unit vector `a` degrees from the frame's `s`, `rise` degrees up."""
    c, r = math.radians(a), math.radians(rise)
    s, p = math.cos(c) * math.cos(r), math.sin(c) * math.cos(r)
    return np.array((s * fr.u[0] + p * fr.v[0], s * fr.u[1] + p * fr.v[1],
                     math.sin(r)))


def patch(model, fr: Frame, r, colour, shader=None):
    """Ground on the plan rectangle `r`, `(s0, s1, p0, p1)`, alone,
    swept in winter."""
    shader = shader or yard(fr, colour, blotch=0.1)
    shader.winter = shader
    add_face(model, [fr.world(s, p, 0.003) for s, p in rect(*r)], colour,
             outward=fr.world(0, 0, -1), shader=shader)


def lamp(model, fr: Frame, s, p, h, a=90.0):
    """A thin mast, its light `a` degrees from `s`, lit at night."""
    f = along(fr, s, p, a)
    limb(model, f, [(0, 0, 0), (0, 0, h)], 0.016, (150, 152, 152))
    add_block(model, f, 0.0, 0.035, -0.01, 0.01, h - 0.025, h - 0.008, LAMPS[2],
              material=LIT)
    add_block(model, f, 0.0, 0.035, -0.01, 0.01, h - 0.008, h, DARK)


def hollow(model, fr: Frame, poly, inner, floor, top, colour, inside,
           **kw):
    """The upper end of a wall round `poly`, open above a roof at
    `floor`: its outside, the rim as far as `inner` and the inside."""
    mid = tuple(np.mean(poly, axis=0))
    n = len(poly)
    for k in range(n):
        a, b, c, d = poly[k], poly[(k + 1) % n], inner[(k + 1) % n], inner[k]
        add_face(model, [fr.world(*a, floor), fr.world(*b, floor),
                         fr.world(*b, top), fr.world(*a, top)], colour,
                 outward=fr.world(*mid, floor), **kw)
        add_face(model, [fr.world(*q, top) for q in (a, b, c, d)],
                 shade(colour, 0.9), outward=fr.world(*mid, floor - 9))
        away = [2 * q - m for q, m in zip(d, mid)]
        add_face(model, [fr.world(*d, floor), fr.world(*c, floor),
                         fr.world(*c, top), fr.world(*d, top)], inside,
                 outward=fr.world(*away, floor))


def rounded(s0, s1, p0, p1, r, n=4):
    """The plan of a block with round corners."""
    return [(s + r * math.cos(a), p + r * math.sin(a))
            for q, (s, p) in enumerate(((s1 - r, p1 - r), (s0 + r, p1 - r),
                                        (s0 + r, p0 + r), (s1 - r, p0 + r)))
            for a in ((q + k / n) * math.pi / 2 for k in range(n + 1))]


def aerial(model, fr: Frame, s, p, z, r, a, colour=(214, 214, 214)):
    """A small aerial at `z`, facing `a` degrees from `s`."""
    f = along(fr, s, p, a)
    ring = [(r * math.cos(k * math.pi / 5), r * math.sin(k * math.pi / 5))
            for k in range(10)]
    for (a0, b0), (a1, b1) in zip(ring, ring[1:] + ring[:1]):
        tri = [(0.0, 0.0, z), (r * 0.4, a0, z + b0), (r * 0.4, a1, z + b1)]
        for side, tone in ((-1, colour), (1, shade(colour, 0.7))):
            add_face(model, [f.world(*q) for q in tri], tone,
                     outward=f.world(side, 0, z))
    limb(model, f, [(0, 0, z), (r * 0.7, 0, z)], 0.012, DARK)


# --- Old power plant ----------------------------------------------------------

BIG = plot_of((3, 3))
FR = BIG[0]
STUCCO = (290, 294, 274)
TAR = (76, 75, 68)
LEAD = (112, 112, 103)
BARS = (74, 84, 88)


def barred(model, side, wall, at, z0, h, w=0.23):
    """Tall windows of two leaves in fine bars."""
    for p in at:
        sashes(model, FR, side, wall, (p - w / 4, p + w / 4), w / 2 - 0.012, z0,
               h, cols=2, rows=4, glass=(44, 54, 56), frame=(122, 136, 138))


def leaded(model, s0, s1, p0, p1, z, *, rim=0.07, z0=0.0, side=None):
    """A stuccoed block under a leaded roof with a broad dark coping."""
    add_block(model, FR, s0, s1, p0, p1, z0, z - 0.03, STUCCO,
              side_shader=side or render_coat(FR, STUCCO))
    # The leads lie on a level grid, deep enough under the coping to see.
    add_face(model, [FR.world(s, p, z - 0.029) for s, p in
                     rect(s0, s1, p0, p1)], LEAD, outward=FR.world(0, 0, -9),
             shader=glazing(FR, LEAD, BARS, s=0.2, p=0.13, w=0.12))
    for r in ((s0, s1, p0, p0 + rim), (s0, s1, p1 - rim, p1),
              (s0, s0 + rim, p0, p1), (s1 - rim, s1, p0, p1)):
        add_block(model, FR, *r, z - 0.03, z, TAR)


def vent(model, s, p, z):
    """A ribbed air box on a roof, along `s`."""
    for k in range(4):
        add_block(model, FR, s - 0.13 + 0.065 * k, s - 0.075 + 0.065 * k,
                  p - 0.06, p + 0.06, z, z + 0.065 + 0.01 * (k % 2),
                  (226, 216, 204))


def grey_stack(model, s, p, striped):
    """A chimney of two drums under a steel collar."""
    low, mid, neck, top = 0.0, 2.09, 2.64, 2.87
    lathe(model, FR, s, p, [(low, 0.093, STUCCO), (mid, 0.093, STUCCO)], n=20,
          side_shader=render_coat(FR, STUCCO))
    bands = [(mid + 0.11 * k, 0.082,
              (206, 62, 34) if striped and k % 2 == 0 else STUCCO)
             for k in range(5)]
    lathe(model, FR, s, p, [*bands, (neck, 0.082, STUCCO)], n=20)
    lathe(model, FR, s, p, [(neck, 0.084, (146, 156, 162)),
                            (top, 0.084, DARK)], n=20)
    add_frustum(model, FR, s, p, 0.064, 0.064, top, top + 0.004, (24, 24, 22),
                n=16)
    warning_lights(model, FR, s, p, 0.088, neck - 0.04)
    return FR.world(s, p, top)


def old_powerplant():
    model = Model()
    # The yard runs along the front, a drive leaves it at the portal.
    paving = (150, 150, 138)
    for r in ((-0.89, 0.92, -1.84, -1.1), (0.4, 1.0, -1.1, 1.25),
              (1.0, 1.865, -0.41, 0.135), (1.0, 1.2, 0.135, 1.25)):
        patch(model, FR, r, paving)
    patch(model, FR, (-1.86, -0.8, -1.43, 0.75), (104, 98, 70),
          yard(FR, (104, 98, 70), blotch=0.3, grain=0.9))
    coal = (66, 66, 70)
    ring_solid(model, FR, rect(-1.42, -0.9, -1.33, 0.68), 0.0,
               rect(-1.18, -1.02, -1.1, 0.45), 0.26, coal,
               side_shader=speckle_shader(coal),
               top_shader=speckle_shader(coal))

    # The boiler house, a storey higher than the hall before it, and the
    # flue house at its back.
    leaded(model, -0.47, 0.59, -1.2, 0.845, 1.17)
    leaded(model, 0.55, 0.855, -1.11, 0.825, 0.76, rim=0.04)
    leaded(model, -0.82, -0.47, -1.2, 0.8, 0.84, rim=0.03)
    add_block(model, FR, 0.6, 0.84, -1.08, 0.79, 0.735, 0.75, TAR)
    pipe(model, FR, ((0.63, -1.08, 0.79), (0.63, 0.8, 0.79)), 0.05, LEAD)
    for r in ((0.84, 0.875, -1.13, 0.845), (0.55, 0.875, -1.13, -1.1),
              (0.55, 0.875, 0.815, 0.845), (-0.84, 0.0, -1.22, -1.19),
              (-0.84, -0.81, -1.22, 0.82), (-0.84, 0.57, 0.835, 0.865)):
        add_block(model, FR, *r, 0.0, 0.05, TAR)
    for k, z in enumerate((0.09, 0.385)):
        barred(model, "s", 0.855, (-0.85, 0.614), z, 0.26)
        barred(model, "s", 0.855, (-0.45, 0.235), z, 0.26, w=0.2)
        barred(model, "back p", 0.825, (0.705,), z, 0.26, w=0.2)
    at = (-0.93, -0.525, -0.105, 0.295)
    barred(model, "s", 0.59, at, 0.83, 0.22)
    barred(model, "back s", -0.82, (-0.98, -0.53, 0.18, 0.6), 0.45, 0.26)
    barred(model, "back p", 0.845, (-0.27, 0.06, 0.39), 0.83, 0.22)
    barred(model, "back p", 0.845, (-0.27, 0.06, 0.39), 0.2, 0.26)
    add_block(model, FR, 0.59, 0.63, 0.45, 0.5, 0.76, 1.15, (74, 84, 88))
    pipe(model, FR, ((0.57, -1.225, 0.1), (0.57, -1.225, 0.75)), 0.035,
         (74, 84, 88))

    # The portal, stepped, a tall light over the balcony and the door.
    for out, half, z in ((0.05, 0.225, 0.78), (0.08, 0.18, 0.72)):
        add_block(model, FR, 0.8, 0.855 + out, -0.13 - half, -0.13 + half, 0.0,
                  z, (176, 180, 168), side_shader=render_coat(
                      FR, (196, 200, 186)), top_shader=felt(FR, TAR))
    sashes(model, FR, "s", 0.935, (-0.13,), 0.17, 0.36, 0.3, cols=4, rows=6,
           glass=(44, 54, 56), frame=(150, 158, 156))
    sashes(model, FR, "s", 0.935, (-0.13,), 0.17, 0.0, 0.22, cols=2, rows=3,
           glass=(44, 54, 56), frame=(150, 158, 156))
    add_block(model, FR, 0.935, 1.0, -0.29, 0.03, 0.26, 0.29, (206, 208, 196))
    for p in (-0.28, 0.02):
        add_block(model, FR, 0.93, 0.99, p - 0.03, p + 0.03, 0.0, 0.26,
                  (206, 208, 196))
    for k in range(7):
        add_beam(model, FR.world(0.99, -0.28 + 0.05 * k, 0.29),
                 FR.world(0.99, -0.28 + 0.05 * k, 0.325), 0.018, (150, 72, 60))

    # The firm's name and the lights of the stair.
    red = (176, 44, 26)
    for text, s, z in (("POWER PLANT", 0.055, 0.82), ("RUG", -0.31, 0.98),
                       ("CORP", 0.34, 0.98)):
        wall_sign(model, FR, text, (s, -1.2), "s", -1, z, dot=0.0172,
                  ink=red, board=None, bold=True)
    on_wall(model, FR, "p", -1.2, (0.29,), 0.33, 0.45, 0.66, (58, 64, 66))
    on_wall(model, FR, "p", -1.2, (0.17, 0.25, 0.33, 0.41), 0.055, 0.47, 0.64,
            (206, 216, 220), 0.012)

    # The boiler house's roof: air boxes, their pipes, the clutter of
    # the flues along the back and the aerial on its guys.
    z = 1.145
    for s, p in ((-0.13, -1.0), (-0.11, -0.79), (-0.14, -0.49)):
        vent(model, s, p, z)
    rust = (124, 64, 50)
    for run in (((0.03, -1.0), (0.48, -1.0)),
                ((0.05, -0.79), (0.45, -0.79), (0.45, -0.02)),
                ((0.03, -0.49), (0.37, -0.49), (0.37, -0.05))):
        pipe(model, FR, [(s, p, z + 0.02) for s, p in run], 0.035, rust,
             material=None)
    scrap = (150, 146, 134)
    add_block(model, FR, -0.76, -0.5, -1.14, 0.84, 0.8, 1.12, scrap,
              side_shader=sheeting(FR, scrap, pitch=0.07, depth=0.4))
    for k in range(9):
        p, high = -1.05 + 0.225 * k, 0.03 * (k * 5 % 4)
        add_block(model, FR, -0.64, -0.49, p - 0.09, p + 0.09, 1.1,
                  1.26 + high, scrap, side_shader=sheeting(
                      FR, scrap, pitch=0.045, depth=0.5))
        add_block(model, FR, -0.6, -0.51, p - 0.07, p + 0.05, 1.26 + high,
                  1.265 + high, (36, 36, 34) if k % 2 else (186, 182, 170))
    s, p = 0.2, 0.15
    mast = (112, 122, 128)
    lattice_tower(model, FR, s, p, 0.03, 0.024, 1.5, mast, levels=14, w=0.013,
                  z0=z)
    limb(model, FR, [(s, p, 2.64), (s, p, 3.2)], 0.022, (150, 152, 150))
    add_spheroid(model, FR, s, p, 3.21, 0.016, LAMPS[3], rings=3, n=6,
                 material=LIT)
    for a, b in ((0.0, 0.8), (-0.4, 0.05), (0.45, -0.4)):
        limb(model, FR, [(s, p, 2.62), (a, b, 1.17)], 0.014, (74, 80, 82))

    mouth = None
    for k, p in enumerate((-0.87, -0.18, 0.51)):
        m = grey_stack(model, -0.7, p, striped=k == 0)
        mouth = mouth or m

    # The low wing in front, its entrance in the corner.
    leaded(model, -0.85, 0.44, -1.76, -1.2, 0.39)
    for r in ((-0.87, 0.46, -1.78, -1.75), (0.43, 0.46, -1.78, -1.62),
              (-0.87, -0.84, -1.78, -1.22)):
        add_block(model, FR, *r, 0.0, 0.045, TAR)
    for s in (-0.54, -0.29, -0.03):
        add_block(model, FR, s - 0.08, s + 0.08, -1.36, -1.24, 0.37, 0.45,
                  (190, 184, 170), top_shader=felt(FR, (206, 200, 186)))
    for s in (-0.71, -0.55, -0.1, 0.13):
        pipe(model, FR, ((s, -1.77, 0.1), (s, -1.77, 0.34)), 0.018,
             (110, 118, 120))
    for s in (-0.64, -0.02, 0.22):
        add_spheroid(model, FR, s, -1.77, 0.29, 0.024, (56, 58, 58), rings=4,
                     n=8)
    on_wall(model, FR, "back s", -0.85, (-1.6, -1.4), 0.1, 0.12, 0.28, DARK)
    on_wall(model, FR, "s", 0.44, (-1.42,), 0.26, 0.05, 0.25, (166, 186, 194))
    on_wall(model, FR, "s", 0.44, (-1.42,), 0.014, 0.05, 0.25, DARK, 0.012)
    add_block(model, FR, 0.44, 0.6, -1.6, -1.24, 0.26, 0.3, (206, 208, 192))
    for k in range(4):
        add_block(model, FR, 0.44, 0.78 - 0.05 * k, -1.56, -1.26, 0.0,
                  0.015 * (k + 1), (142, 144, 132))
    limb(model, FR, [(0.46, -1.6, 0.04), (0.74, -1.6, 0.03)], 0.05,
         (120, 122, 114))
    return model, mouth


# --- Waste incinerator --------------------------------------------------------

WASTE = plot_of((2, 2))
BLOCKS = (150, 152, 152)
FLUE = (178, 166, 126)


def tipping_hall(model):
    """The hall the lorries tip in, its flat roof behind a railing."""
    fr = WASTE[0]
    s0, s1, p0, p1, z = -0.02, 1.02, -0.98, 1.15, 0.58
    wall = (212, 202, 208)
    flat_block(model, fr, s0, s1, p0, p1, z, render_coat(fr, wall, stain=0.2),
               wall_colour=(206, 192, 190), parapet=0.025)
    add_block(model, fr, s0 + 0.02, s1 - 0.02, p0 + 0.02, p1 - 0.02, z,
              z + 0.004, (176, 160, 156), top_shader=weathered(
                  (176, 160, 156), (146, 116, 90), size=0.3, share=0.4))
    rail = (58, 80, 84)
    ring = [(s0, p0), (s1, p0), (s1, p1), (s0, p1), (s0, p0)]
    for a, b in zip(ring, ring[1:]):
        n = round(math.dist(a, b) / 0.34)
        for k in range(n):
            s, p = np.array(a) + (np.array(b) - a) * k / n
            limb(model, fr, [(s, p, z), (s, p, z + 0.085)], 0.022, (32, 46, 48))
        limb(model, fr, [(*a, z + 0.075), (*b, z + 0.075)], 0.015, rail)
    for s, p in ((0.62, 0.0), (0.3, 0.03)):
        add_block(model, fr, s - 0.05, s + 0.05, p - 0.06, p + 0.06, z,
                  z + 0.07, (48, 72, 74))

    # Glazed bands and small windows, alike on opposite walls.
    green = (22, 74, 30)
    glass = curtain(fr, (216, 204, 236), green, t=0.088, z=0.165, z0=0.025,
                    bar=0.18, lit=0.1)
    for r in ((s0 - 0.008, s1 + 0.008, 0.025, 0.995),
              (-0.015, 0.355, p0 - 0.008, p1 + 0.008),
              (0.78, 0.88, p0 - 0.008, p1 + 0.008)):
        add_block(model, fr, *r, 0.02, 0.53, green, side_shader=glass)
    for sides, at, z in (
            ((("s", s1), ("back s", s0)),
             [-0.83 + 0.145 * k for k in range(6)], 0.29),
            ((("back p", p1), ("p", p0)), (0.55,), 0.26)):
        for side, wall in sides:
            sashes(model, fr, side, wall, at, 0.09, z, 0.13, cols=1, rows=1,
                   glass=(150, 144, 148), frame=green)


def boiler_house(model):
    """The grey tower, pipes up its walls, two vents through its roof."""
    fr = WASTE[0]
    s0, s1, p0, p1, z = -1.07, -0.49, -0.08, 0.73, 0.8
    add_block(model, fr, s0, s1, p0, p1, 0.0, z, BLOCKS,
              side_shader=masonry(fr, BLOCKS, h=0.05, w=0.2, vary=0.12),
              top_shader=felt(fr, (206, 208, 222)))
    for r in ((s0, s1, p0, p0 + 0.02), (s0, s1, p1 - 0.02, p1),
              (s0, s0 + 0.02, p0, p1), (s1 - 0.02, s1, p0, p1)):
        add_block(model, fr, *r, z, z + 0.02, (150, 150, 164))
    for r in ((-1.03, -0.68, 0.18, 0.32), (-1.03, -0.76, 0.43, 0.53)):
        add_block(model, fr, *r, z, z + 0.05, (28, 30, 38),
                  top_shader=sheeting(fr, (14, 74, 172), pitch=0.09, depth=0.3))
    for p in (0.07, 0.31, 0.55):
        for s in (s1, s0):
            limb(model, fr, [(s, p, 0.0), (s, p, z + 0.07)], 0.045,
                 (128, 126, 124))
    for h in (0.27, 0.32, 0.37):
        limb(model, fr, [(s1 + 0.02, 0.28, h), (s1 + 0.02, 0.53, h)], 0.018,
             (214, 214, 220))
    for side, at in (("back p", p1), ("p", p0)):
        on_wall(model, fr, side, at, ((s0 + s1) / 2,), s1 - s0, 0.32, 0.34,
                (108, 110, 118))
        on_wall(model, fr, side, at, (s1 - 0.12,), 0.1, 0.0, 0.2, DARK)
    for p in (0.11, 0.38):
        lathe(model, fr, -0.84, p, [(z, 0.03, FLUE), (1.36, 0.03, (74, 74, 84)),
                                    (1.38, 0.055, (74, 74, 84)),
                                    (1.4, 0.055, FLUE), (1.4, 0.03, FLUE),
                                    (1.46, 0.0, FLUE)], n=10)
        ladder(model, -0.84, p + 0.045, z, 1.36)


def ladder(model, s, p, z0, z1):
    """Up a chimney of the incinerator, lit at night."""
    fr = WASTE[0]
    limb(model, fr, [(s, p, z0), (s, p, z1)], 0.014, (70, 70, 80))
    for z in np.arange(z0 + 0.06, z1, 0.12):
        add_spheroid(model, fr, s, p + 0.008, z, 0.01, LAMPS[2], rings=3, n=6,
                     material=LIT)


def twin_flue(model):
    """Two flues through one filter, on a plinth of their own."""
    fr = WASTE[0]
    s0, s1, p0, p1 = -0.96, -0.46, 0.78, 1.09
    stone = (138, 148, 148)
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.19, stone,
              side_shader=render_coat(fr, stone, stain=0.3),
              top_shader=render_coat(fr, (214, 66, 78), stain=0.1))
    low, high = rect(-0.95, -0.45, 0.86, 1.05), rect(-0.9, -0.55, 0.88, 1.01)
    slats = sheeting(fr, FLUE, pitch=0.12, depth=0.25)
    ring_solid(model, fr, rect(-0.9, -0.55, 0.88, 1.03), 0.42, low, 0.5, FLUE)
    ring_solid(model, fr, low, 0.5, low, 0.7, FLUE, side_shader=slats)
    ring_solid(model, fr, low, 0.7, high, 0.86, FLUE)
    for k in range(5):
        z = 0.52 + 0.035 * k
        limb(model, fr, [(-0.94, 1.052, z), (-0.46, 1.052, z)], 0.01,
             (146, 138, 112))
    top = 2.5
    for s in (-0.66, -0.825):
        lathe(model, fr, s, 0.945, [(0.15, 0.063, FLUE), (1.18, 0.067, FLUE),
                                    (1.21, 0.063, FLUE), (1.6, 0.067, FLUE),
                                    (1.63, 0.063, FLUE), (top, 0.063, FLUE)],
              n=20,
              side_shader=weathered(FLUE, (158, 146, 108), size=0.2))
        add_frustum(model, fr, s, 0.945, 0.052, 0.052, top, top + 0.004,
                    (24, 22, 16), n=16)
        warning_lights(model, fr, s, 0.945, 0.066, top - 0.03)
    grate = (74, 74, 84)
    for s, p, a, b in ((-0.59, 0.945, 1.24, 2.38), (-0.9, 0.945, 1.24, 2.0)):
        ladder(model, s, p, a, b)
        for z in (1.18, 1.68):
            add_block(model, fr, s - 0.03, s + 0.03, p - 0.05, p + 0.05, z,
                      z + 0.03, grate)
    return fr.world(-0.74, 0.945, top)


def waste_incinerator():
    model = Model()
    fr = WASTE[0]
    grey, e, i = (124, 134, 136), 1.22, 1.18
    patch(model, fr, (-e, e, -e, e), (124, 126, 146))
    coat = render_coat(fr, grey, stain=0.45)
    for r in ((i, e, -e, e), (-e, e, -e, -i), (-e, -i, -i, e),
              (-0.1, i, i, e), (-i, -0.97, i, e)):
        add_block(model, fr, *r, 0.0, 0.18, grey, side_shader=coat)
    add_block(model, fr, -0.97, -0.88, i, e, 0.0, 0.18, (214, 212, 220))

    tipping_hall(model)
    slate = (74, 78, 88)
    gabled(model, fr, -1.12, -0.26, -1.1, -0.15, 0.36, 0.575, slate,
           (104, 154, 194), ridge_on="p", coat=sheeting(fr, slate), over=0.03,
           tiles=seams)
    boiler_house(model)
    return model, twin_flue(model)


# --- Geothermal plant ---------------------------------------------------------

def ruts(points, colour, *, gauge=0.055, w=0.09):
    """Two ragged wheel tracks along the plan `points` of `FR`; between
    their crumbs the ground shows."""
    base = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = FR.local(wx, wy)
        off = np.full(len(wx), 9.0)
        for (s0, p0), (s1, p1) in zip(points, points[1:]):
            ds, dp = s1 - s0, p1 - p0
            t = np.clip(((s - s0) * ds + (p - p0) * dp) / (ds * ds + dp * dp),
                        0, 1)
            off = np.minimum(off, np.hypot(s - s0 - t * ds, p - p0 - t * dp))
        worn = np.abs(off - gauge) / w + 1.1 * cloud(s, p, 0.03)
        k = 0.85 + 0.3 * cloud(s, p, 0.06, 1)
        return base * k[:, None], worn < 0.95
    return shader


def mains(points, *, gauge):
    """The paths of two pipes `gauge` apart along `points`, whose legs
    follow `s` and `p` by turns."""
    for off in (-gauge / 2, gauge / 2):
        out = []
        for k, (s, p) in enumerate(points):
            legs = [q for q in (points[k - 1] if k else None,
                                points[k + 1] if k + 1 < len(points) else None)
                    if q]
            # Aside of a leg along `p` moves `s`, along `s` moves `p`.
            out.append((s + off * any(q[0] == s for q in legs),
                        p + off * any(q[1] == p for q in legs), 0.03))
        yield out


def geothermal():
    model = Model()
    tar = (62, 66, 76)
    for r in ((-1.33, 0.72, 0.52, 1.72), (-1.9, -1.33, 0.52, 0.74)):
        patch(model, FR, r, tar)
    patch(model, FR, (-0.4, 1.7, -1.2, 1.2), (128, 90, 24), ruts(
        ((0.05, -0.38), (0.0, -0.72), (0.18, -0.9), (1.2, -0.9), (1.38, -0.7),
         (1.38, 1.05)), (128, 90, 24)))
    patch(model, FR, (0.7, 1.36, 0.45, 0.8), (128, 90, 24), ruts(
        ((0.72, 0.62), (1.36, 0.62)), (128, 90, 24)))

    # The turbine hall: a steel vault, the ends glazed.
    steel, s0, s1, p0, p1 = (240, 230, 220), -1.18, 0.69, 1.1, 1.68
    vaulted(model, FR, s0, s1, p0, p1, 0.45, 0.135,
            sheeting(FR, steel, pitch=0.045, depth=0.03), steel, n=16,
            wall_colour=steel)
    mid, half = (p0 + p1) / 2, (p1 - p0) / 2 - 0.025
    for s, out in ((s1, 1), (s0, -1)):
        for k in range(8):
            a, b = -half + half * k / 4, -half + half * (k + 1) / 4
            za, zb = (0.44 + 0.12 * math.sqrt(max(0.0, 1 - (q / half) ** 2))
                      for q in (a, b))
            q = s + 0.006 * out
            add_face(model, [FR.world(q, mid + y, z) for y, z in
                             ((a, 0.0), (b, 0.0), (b, zb), (a, za))],
                     (60, 74, 70), outward=FR.world(0, mid, 0.2),
                     shader=curtain(FR, (62, 78, 74), (42, 52, 50), t=0.06,
                                    z=0.055, bar=0.2))
    for k in range(5):
        lathe(model, FR, 0.58 - 0.39 * k, 1.44, [
            (0.56, 0.026, (96, 106, 112)), (0.66, 0.032, (112, 122, 128)),
            (0.695, 0.026, (40, 44, 46)), (0.7, 0.0, DARK)], n=10)
    copper = (190, 168, 146)
    vaulted(model, FR, -0.84, 0.64, 0.92, 1.28, 0.04, 0.18, None, copper,
            n=12, wall_colour=(120, 116, 112), material=METAL)
    for q in (0.3, 0.82):
        gateway(model, FR, "back p", p1, -1.0 + q, 0.26, 0.24,
                leaf=(168, 166, 160))
    lathe(model, FR, -0.9, 1.05, [(0.0, 0.028, (176, 190, 190)),
                                  (0.82, 0.036, (128, 140, 142)),
                                  (0.86, 0.03, DARK)], n=10)
    # The store behind it, a hopper before that.
    box = (166, 160, 156)
    gabled(model, FR, -1.9, -1.51, 1.22, 1.48, 0.26, 0.29, box, (128, 124, 120),
           tiles=seams, over=0.0)
    on_wall(model, FR, "back s", -1.9, (1.35,), 0.16, 0.0, 0.18, DARK)
    lathe(model, FR, -1.3, 1.32, [(0.0, 0.026, DARK), (0.6, 0.03, DARK),
                                  (0.64, 0.03, DARK)], n=10)
    add_frustum(model, FR, -1.6, 1.0, 0.19, 0.06, 0.0, 0.11, (150, 152, 156),
                n=4)
    lathe(model, FR, -1.6, 1.0, [(0.1, 0.026, DARK), (0.36, 0.032, DARK),
                                  (0.38, 0.03, DARK)], n=10)

    # The brine tank on its mound.
    slag = (58, 62, 60)
    lathe(model, FR, -1.66, -0.12, [(0.0, 0.32, slag), (0.06, 0.24, slag),
                                    (0.09, 0.0, slag)], n=20,
          side_shader=speckle_shader(slag))
    cream = (246, 236, 200)
    add_frustum(model, FR, -1.7, 0.03, 0.165, 0.165, 0.0, 0.42, cream, n=24,
                side_shader=sheeting(FR, cream, pitch=0.11, depth=0.25))
    lathe(model, FR, -1.7, 0.03, [(0.42, 0.165, cream), (0.455, 0.13, cream),
                                  (0.475, 0.0, cream)], n=24)

    # Three stacks before the pump house, each with its box of valves.
    pump = (92, 90, 88)
    gabled(model, FR, -0.43, -0.19, -0.32, 0.4, 0.13, 0.19, pump,
           (214, 210, 200), ridge_on="p", over=0.02,
           coat=sheeting(FR, pump, pitch=0.09, depth=0.3),
           tiles=felt)
    for side, wall in (("p", -0.32), ("back p", 0.4)):
        on_wall(model, FR, side, wall, (-0.31,), 0.15, 0.0, 0.11,
                (140, 138, 104))
    mouth, shaft = None, (118, 122, 122)
    for k in range(3):
        p = -0.26 + 0.31 * k
        lathe(model, FR, 0.25, p, [(0.0, 0.054, (176, 180, 184)),
                                   (0.19, 0.04, shaft)], n=14, material=METAL)
        add_frustum(model, FR, 0.25, p, 0.039, 0.039, 0.19, 0.83, shaft, n=14,
                    side_shader=masonry(FR, shaft, h=0.04, w=0.04, vary=0.5))
        lathe(model, FR, 0.25, p, [(0.82, 0.045, (170, 172, 178)),
                                   (0.86, 0.064, (170, 172, 178)),
                                   (0.97, 0.064, (170, 172, 178))], n=14)
        add_frustum(model, FR, 0.25, p, 0.05, 0.05, 0.97, 0.973, (52, 40, 34),
                    n=12)
        # The smoke leaves the middle one.
        mouth = FR.world(0.25, p, 0.97) if k == 1 else mouth
        for z in (0.05, 0.09):
            pipe(model, FR, ((-0.19, p + 0.04, z), (0.25, p + 0.04, z)), 0.022,
                 (186, 188, 184))
        if k == 2:
            continue
        s, q, w = 0.4, p + 0.12, 0.075
        add_block(model, FR, s - w, s + w, q - w, q + w, 0.0, 0.13,
                  (196, 200, 200), top_shader=felt(FR, (170, 172, 166)))
        on_wall(model, FR, "s", s + w, (q,), 0.09, 0.03, 0.1, (96, 100, 102))
        pipe(model, FR, ((s + w, q, 0.08), (0.66, q, 0.08), (0.66, q, 0.0)),
             0.03, (200, 202, 198))

    # Four mains come from the wells, bend twice as they stretch and end
    # in the valves.
    tube = (172, 174, 168)
    for a, b in ((-1.65, -1.1), (0.4, 0.95)):
        patch(model, FR, (a, b, -1.52, -1.36), (138, 138, 130))
    wells = (((-1.6, -1.44), (-0.67, -1.44), (-0.67, -0.47), (-1.22, -0.47),
              (-1.22, 0.16), (-0.85, 0.16)),
             ((0.86, -1.44), (-0.5, -1.44), (-0.5, -0.38), (-0.94, -0.38),
              (-0.94, -0.14), (-0.7, -0.14)))
    for path in wells:
        for run in mains(path, gauge=0.09):
            pipe(model, FR, run, 0.034, tube)
    pipe(model, FR, ((-1.55, 0.06, 0.14), (-1.05, 0.2, 0.14),
                     (-0.8, 0.2, 0.1)), 0.034, tube)
    frame = (120, 124, 126)
    for s, q in ((-0.7, -0.14), (-0.78, 0.2)):
        add_block(model, FR, s - 0.05, s + 0.05, q - 0.12, q + 0.12, 0.0, 0.035,
                  (70, 74, 74))
        for k in range(4):
            p = q - 0.1 + 0.067 * k
            limb(model, FR, [(s - 0.06, p, 0.02), (s - 0.06, p, 0.17),
                             (s + 0.1, p, 0.17), (s + 0.1, p, 0.02)], 0.018,
                 tube if k % 2 else frame)
    for k in range(3):
        p = 0.16 + 0.09 * k
        limb(model, FR, [(-0.68, p, 0.0), (-0.68, p, 0.2), (-0.38, p, 0.2),
                         (-0.38, p, 0.0)], 0.02, tube)

    # The cooler at the right, joined to the hall, and two huts.
    grey = (206, 208, 202)
    add_block(model, FR, 1.48, 1.72, 0.93, 1.72, 0.07, 0.23, grey,
              side_shader=render_coat(FR, grey))
    add_block(model, FR, 1.5, 1.7, 0.95, 1.7, 0.0, 0.07, DARK,
              side_shader=sheeting(FR, (110, 114, 114), pitch=0.05, depth=0.7))
    for k in range(4):
        p = 1.05 + 0.187 * k
        lathe(model, FR, 1.605, p, [(0.23, 0.05, (90, 92, 92)),
                                    (0.27, 0.078, (106, 108, 108)),
                                    (0.3, 0.078, DARK)], n=14)
        add_frustum(model, FR, 1.605, p, 0.06, 0.06, 0.3, 0.303, (30, 32, 32),
                    n=12)
    for k in range(3):
        p, bend = 1.18 + 0.07 * k, 0.95 + 0.07 * k
        pipe(model, FR, [(s, q, 0.06) for s, q in (
            (0.69, p), (bend, p), (bend, p + 0.16), (1.52, p + 0.16))],
             0.028, tube)
    hut = (226, 228, 222)
    for p in (-0.18, 0.13):
        gabled(model, FR, 1.49, 1.8, p, p + 0.19, 0.15, 0.17, hut,
               (188, 190, 184), over=0.012, tiles=felt)
        on_wall(model, FR, "s", 1.8, (p + 0.095,), 0.06, 0.05, 0.1, DARK)
        on_wall(model, FR, "p", p, (1.56,), 0.08, 0.01, 0.11, (120, 124, 122))
    for k in range(9):
        lamp(model, FR, -1.88 + 0.302 * k, 0.51, 0.17)
    return model, mouth


# --- Solar plants -------------------------------------------------------------

TROUGH, TROUGH_BACK = (112, 180, 255), (120, 160, 206)


def trough(model, p, modules, *, z=0.175, w=0.125, lean=0.8):
    """Parabolic mirrors along `s` tipped towards `-p`, one on each span
    `(s0, s1)` of `modules`, posts between them."""
    n = 6
    c, sn = math.cos(lean), math.sin(lean)

    def at(t):
        q, h = w * t, 0.075 * t * t - 0.03
        return p + q * c - h * sn, z + q * sn + h * c
    joint = (58, 100, 148)
    panes, shell = (curtain(FR, colour, joint, t=0.1367, z=9.0, z0=-1.0,
                            bar=0.07, lit=0.22)
                    for colour in (TROUGH, TROUGH_BACK))
    pts = [at(-1 + 2 * k / n) for k in range(n + 1)]
    for s0, s1 in modules:
        for (pa, za), (pb, zb) in zip(pts, pts[1:]):
            quad = [FR.world(s0, pa, za), FR.world(s1, pa, za),
                    FR.world(s1, pb, zb), FR.world(s0, pb, zb)]
            mid = (s0 + s1) / 2
            add_face(model, quad, TROUGH, shader=panes, material=GLASS,
                     outward=FR.world(mid, p + 5 * sn, z - 5))
            back = [FR.world(s, q + 0.02 * sn, h - 0.02 * c) for s, q, h in
                    ((s0, pa, za), (s1, pa, za), (s1, pb, zb), (s0, pb, zb))]
            add_face(model, back, TROUGH_BACK, shader=shell,
                     outward=FR.world(mid, p - 5 * sn, z + 5))
        for q, h in (pts[1], pts[-2]):
            limb(model, FR, [(s0, q, h), (s1, q, h)], 0.007, joint)
        for s in (s0 + 0.01, s1 - 0.01):
            limb(model, FR, [(s, p, 0.0), (s, p, z - 0.03)], 0.016,
                 (112, 116, 110))


def solar_thermal_one():
    """Twelve rows of nine mirrors.  Those of the original are 6 % further
    apart, more than the hexes have room for."""
    model = Model()
    pitch = 0.41
    spans = [(-1.845 + pitch * k, -1.845 + pitch * k + pitch - 0.022)
             for k in range(9)]
    for k in range(12):
        trough(model, -1.615 + 0.297 * k, spans)
    return model


TOWER = (0.25, -1.85)       # where the mirrors of PS10 look


def heliostat(model, s, p, *, size=0.165):
    """Four mirrors on a post, turned to the tower, the upper ones a
    little further back."""
    z = 0.175
    to = np.subtract(FR.world(*TOWER, 0.0), FR.world(s, p, 0.0))
    side = unit(np.cross((0, 0, 1), to))
    c = np.array(FR.world(s, p, z))
    limb(model, FR, [(s, p, 0.0), (s, p, z)], 0.022, (28, 30, 32))
    add_beam(model, tuple(c - side * size), tuple(c + side * size), 0.014,
             (28, 30, 32))
    for j, rise, colour in ((-1, 0.2, (200, 226, 236)),
                            (1, 0.42, (160, 186, 204))):
        n = unit(unit(to) + np.array((0.0, 0.0, rise)))
        up = np.cross(n, side)
        for i in (-1, 1):
            m = c + side * i * size * 0.52 + up * j * size * 0.52 + n * 0.012
            quad = [tuple(m + size * 0.47 * (side * a + up * b))
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            add_face(model, quad, colour, outward=tuple(m - n), material=GLASS)
            add_face(model, [tuple(np.array(q) - n * 0.012) for q in quad],
                     (128, 140, 146), outward=tuple(m + n))


def brick_house(model, s0, s1, p0, p1, z, floors):
    """A block of pale brick with round corners, its roof sunk behind the
    walls."""
    brick, lip = (196, 160, 144), 0.035
    plan = rounded(s0, s1, p0, p1, 0.05)
    inner = rounded(s0 + lip, s1 - lip, p0 + lip, p1 - lip, 0.03)
    coat = masonry(FR, brick, h=0.03, w=0.06, vary=0.24)
    add_prism(model, FR, plan, 0.0, z - 0.05, brick, side_shader=coat,
              top_shader=felt(FR, (76, 20, 28)))
    hollow(model, FR, plan, inner, z - 0.049, z, brick, (120, 92, 80),
           shader=coat)
    step = z / floors
    for k in range(1, floors):
        ring_solid(model, FR, rounded(s0 - 0.015, s1 + 0.015, p0 - 0.015,
                                      p1 + 0.015, 0.06), k * step - 0.015,
                   rounded(s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015,
                           0.06), k * step + 0.01, shade(brick, 0.8))
    for side, wall, a, b in (("s", s1, p0, p1), ("back s", s0, p0, p1),
                             ("p", p0, s0, s1), ("back p", p1, s0, s1)):
        n = round((b - a) / 0.13)
        at = [a + (b - a) * (k + 0.5) / n for k in range(n)]
        for k in range(floors):
            low = k * step
            on_wall(model, FR, side, wall, at, 0.06, low + 0.04, low + 0.145,
                    (118, 62, 56))
            for z0 in (0.05, 0.1):
                on_wall(model, FR, side, wall, at, 0.036, low + z0,
                        low + z0 + 0.036, (92, 100, 100), 0.01)


def solar_tower():
    model = Model()
    # The tower, hollow at the top; the receiver sits in the slot that
    # looks at the mirrors, another opens to the back.
    cream, s0, s1, p0, p1 = (250, 242, 222), -0.17, 0.35, -1.78, -1.42
    plan = rounded(s0, s1, p0, p1, 0.09)
    inner = rounded(s0 + 0.035, s1 - 0.035, p0 + 0.035, p1 - 0.035, 0.06)
    coat = render_coat(FR, cream, stain=0.07)
    add_prism(model, FR, plan, 0.0, 2.05, cream, side_shader=coat,
              top_shader=felt(FR, (146, 122, 74)))
    hollow(model, FR, plan, inner, 2.05, 2.23, cream, (196, 160, 96),
           shader=coat)
    mid = (s0 + s1) / 2
    slot = [(-0.1, 0.76), (0.04, 0.57), (0.2, 0.72), (0.2, 1.47),
            (0.04, 1.64), (-0.1, 1.475)]
    for wall, out, flip in ((p0, -1, 1), (p1, 1, -1)):
        def face(points, colour, off):
            pts = [FR.world(mid + flip * (s - 0.09), wall + out * off, z)
                   for s, z in points]
            mean = tuple(np.mean(points, axis=0))
            for a, b, c in zip(pts[1:], pts[2:], pts[3:] + pts[:1]):
                add_face(model, [pts[0], a, b], colour,
                         outward=FR.world(mean[0], wall - out, mean[1]))
        face(slot, (96, 86, 70), 0.004)
        face([(-0.1, 0.77), (0.04, 0.57), (0.2, 0.72), (0.2, 1.02)],
             (18, 16, 14), 0.008)
        wall_sign(model, FR, "PS10", (mid - 0.02 * flip, wall), "s", out, 1.93,
                  dot=0.0145, ink=(244, 146, 112), board=(255, 240, 226))
    add_block(model, FR, 0.03, 0.24, -1.68, -1.52, 2.05, 2.17, (216, 216, 212))
    add_block(model, FR, 0.08, 0.2, -1.64, -1.56, 2.17, 2.175, DARK)
    s, p = -0.05, -1.62
    limb(model, FR, [(s, p, 2.05), (s, p, 2.88)], 0.02, (250, 250, 250))
    for z in (2.38, 2.65, 2.87):
        add_spheroid(model, FR, s, p, z, 0.014, LAMPS[3], rings=3, n=6,
                     material=LIT)
    for a in (-100, 0, -50, 130):
        aerial(model, along(FR, s, p, a), 0.045, 0.0, 2.52, 0.045, 0)

    # The mirrors in seven arcs of six.  The hexes end at the last one,
    # so the arcs lie 5 % closer than in the original.  The first has no
    # room for one behind the workshop.
    for row in range(7):
        for s in (-1.62, -1.06, -0.37, 0.25, 0.84, 1.42)[row == 0:]:
            heliostat(model, s, -0.45 + 0.36 * row
                      - (0.05 + 0.015 * (6 - row)) * (s - 0.1) ** 2)

    # The workshop, steam drums and offices along the front.
    blue = (44, 104, 164)
    a0, a1, b0, b1 = -1.86, -1.34, -1.7, -1.1
    gabled(model, FR, a0, a1, b0, b1, 0.22, 0.36, blue, (216, 216, 216),
           over=0.03, coat=sheeting(FR, blue, pitch=0.09, depth=0.08),
           tiles=lambda f, c: seams(f, c, pitch=0.075))
    on_wall(model, FR, "s", a1, ((b0 + b1) / 2 - 0.03,), 0.2, 0.13, 0.18,
            (140, 150, 156))
    for side, wall in (("p", b0), ("back p", b1)):
        on_wall(model, FR, side, wall, (-1.75, -1.45), 0.014, 0.0, 0.2,
                (24, 60, 100))
        on_wall(model, FR, side, wall, (-1.6,), 0.2, 0.1, 0.16, (120, 134, 142))
        on_wall(model, FR, side, wall, (-1.8, -1.395), 0.05, 0.1, 0.15,
                (120, 134, 142))
    for s, p, r, h, top in ((-0.6, -1.5, 0.21, 0.41, 0.72),
                            (-1.09, -1.61, 0.12, 0.17, 0.75),
                            (-1.1, -1.36, 0.1, 0.18, 0.75)):
        white = (250, 250, 248)
        lathe(model, FR, s, p, [(0.0, r, white), (h, r, white)], n=22)
        dome(model, FR, s, p, h, r, white, rise=top)
        f = along(FR, s, p, -55)
        for d in (-0.018, 0.018):
            limb(model, f, [(r + 0.006, d, 0.0), (r + 0.006, d, h)], 0.01,
                 (96, 98, 104))
        for k in range(int(h / 0.035)):
            z = 0.035 * (k + 0.5)
            limb(model, f, [(r + 0.006, -0.018, z), (r + 0.006, 0.018, z)],
                 0.01, (96, 98, 104))
    brick_house(model, 0.5, 1.0, -1.73, -1.3, 0.4, 2)
    brick_house(model, 1.0, 1.37, -1.72, -1.37, 0.21, 1)
    add_block(model, FR, 0.66, 0.79, -1.63, -1.4, 0.35, 0.46, (150, 148, 142),
              side_shader=sheeting(FR, (150, 148, 142), pitch=0.03, depth=0.3))
    limb(model, FR, [(0.6, -1.62, 0.35), (0.6, -1.62, 0.47)], 0.035,
         (226, 226, 224))
    limb(model, FR, [(1.18, -1.55, 0.16), (1.18, -1.55, 0.25)], 0.014, DARK)
    aerial(model, FR, 1.18, -1.55, 0.26, 0.055, -45)
    motorcar(model, FR, 1.56, -1.52, (186, 92, 78), a=90)
    lamp(model, FR, 1.4, -1.3, 0.2)
    return model


POND = plot_of((2, 2))
POND_FR = POND[0]


def jetty(model, z=0.1):
    """Planks from the shore over the pool, a head at either end and a
    canopy on the landward one."""
    fr, plank, peg = POND_FR, (128, 118, 110), (196, 134, 110)
    deck = [(-0.22, 0.02, 0.02, 0.62), (0.02, 0.6, 0.22, 0.38),
            (0.6, 0.76, 0.13, 0.48)]
    for r in deck:
        add_block(model, fr, *r, z - 0.02, z, plank, side_color=(70, 62, 56),
                  top_shader=seams(fr, plank, pitch=0.035, across=True))
    edge = [((0.02, 0.62), (0.02, 0.38), (0.6, 0.38), (0.6, 0.48),
             (0.76, 0.48), (0.76, 0.13), (0.6, 0.13), (0.6, 0.22),
             (0.02, 0.22), (0.02, 0.02), (-0.22, 0.02))]
    for a, b in zip(edge[0], edge[0][1:]):
        n = max(1, round(math.dist(a, b) / 0.045))
        for k in range(n):
            s, p = (a[i] + (b[i] - a[i]) * k / n for i in (0, 1))
            limb(model, fr, [(s, p, z - 0.02), (s, p, z + 0.035)], 0.022, peg)
    for s, p in ((-0.18, 0.56), (0.0, 0.58), (0.7, 0.3), (0.35, 0.24),
                 (-0.18, 0.06)):
        limb(model, fr, [(s, p, 0.0), (s, p, z)], 0.028, DARK)
    for s in (-0.19, -0.04):
        for p in (0.05, 0.2):
            limb(model, fr, [(s, p, z), (s, p, 0.32)], 0.014, (92, 98, 104))
    add_block(model, fr, -0.21, -0.02, 0.03, 0.22, 0.32, 0.335, (206, 206, 206),
              side_color=(120, 122, 126))


def pond_house(model):
    """The plant itself: pale sheets between green and cream bands."""
    fr, (s0, s1, p0, p1), z = POND_FR, (-1.15, -0.6, 0.27, 1.09), 0.39
    pale, green = (266, 312, 314), (66, 138, 124)
    flat_block(model, fr, s0, s1, p0, p1, z - 0.03,
               sheeting(fr, pale, pitch=0.045, depth=0.07),
               roof=(176, 142, 128), parapet=0.03, trim=(36, 90, 80),
               wall_colour=pale)
    lines = [(0.29, z, green), (0.2, 0.25, (312, 316, 302)),
             (0.075, 0.09, (76, 146, 132))]
    for side, wall, a, b in (("s", s1, p0, p1), ("back s", s0, p0, p1),
                             ("p", p0, s0, s1), ("back p", p1, s0, s1)):
        for low, high, colour in lines:
            on_wall(model, fr, side, wall, ((a + b) / 2,), b - a, low, high,
                    colour, 0.005)
    for side, wall in (("back p", p1), ("p", p0)):
        for s in (-0.71, -1.03):
            sashes(model, fr, side, wall, (s,), 0.09, 0.05, 0.13,
                   glass=(70, 74, 74), frame=(124, 128, 126))
    for side, wall, out in (("s", s1, 1), ("back s", s0, -1)):
        for p in (0.46, 0.78, 1.02):
            add_block(model, fr, *sorted((wall, wall + 0.035 * out)), p - 0.02,
                      p + 0.02, 0.135, 0.15, LAMPS[2], material=LIT)
            limb(model, fr, [(wall, p, 0.17), (wall + 0.04 * out, p, 0.155)],
                 0.014, (90, 96, 96))
    unit_grey = (128, 130, 118)
    add_block(model, fr, -0.92, -0.8, 0.58, 0.82, z - 0.03, z + 0.05,
              unit_grey, side_shader=sheeting(fr, unit_grey, pitch=0.03,
                                              depth=0.3))
    for p in (0.62, 0.7, 0.78):
        lathe(model, fr, -0.86, p, [(z + 0.05, 0.028, (214, 214, 208)),
                                    (z + 0.07, 0.02, DARK)], n=10)
    limb(model, fr, [(-0.86, 0.88, z - 0.03), (-0.86, 0.88, z + 0.06)], 0.03,
         (226, 226, 224))


def solar_pond():
    """The pool of the original is a tenth of a tile longer than the
    hexes have room for."""
    model = Model()
    fr = POND_FR
    bank, end = (70, 74, 98), 1.25
    add_prism(model, fr, rounded(0.0, 1.2, -end, 0.93, 0.05), 0.0, 0.02, bank,
              top_shader=speckle_shader(bank))
    brine = weathered((58, 128, 96), (72, 84, 124), size=0.1, share=0.7)
    add_face(model, [fr.world(s, p, 0.021) for s, p in
                     rect(0.13, 1.08, -end + 0.12, 0.8)], (58, 110, 100),
             outward=fr.world(0, 0, -9), shader=brine)
    jetty(model)

    def shed(s0, s1, p0, p1, back, front, roof):
        # The roof falls to the front.
        wall, plan = (124, 130, 156), rect(s0, s1, p0, p1)
        coat = sheeting(fr, wall, pitch=0.045, depth=0.08)

        def at(over, lift):
            return [fr.world(s + (over if s == s1 else -over),
                             p + (over if p == p1 else -over),
                             (front if s == s1 else back) + lift)
                    for s, p in plan]
        add_solid(model, [fr.world(s, p, 0) for s, p in plan], at(0, 0), wall,
                  side_shader=coat)
        add_solid(model, at(0.018, 0), at(0.018, 0.015), roof,
                  side_color=shade(roof, 0.7), top_shader=seams(
                      fr, roof, pitch=0.06, across=True))
    shed(0.38, 0.95, 0.83, 1.13, 0.205, 0.195, (240, 240, 236))
    sashes(model, fr, "back p", 1.13, (0.52, 0.6), 0.055, 0.09, 0.06,
           glass=(196, 180, 200), frame=(140, 140, 156))
    gateway(model, fr, "back p", 1.13, 0.8, 0.12, 0.13, leaf=(140, 142, 136),
            frame=(116, 118, 114))
    shed(-0.32, -0.06, -0.67, -0.2, 0.31, 0.17, (206, 206, 206))
    for side, wall in (("back p", -0.2), ("p", -0.67)):
        gateway(model, fr, side, wall, -0.195, 0.1, 0.12, leaf=(156, 158, 152),
                frame=(130, 132, 128))

    # The cooling tower with its fan, the brine tanks, the heat
    # exchangers between them.
    rust = (176, 158, 140)
    add_block(model, fr, -0.29, -0.06, -1.24, -0.84, 0.0, 0.25, rust,
              side_shader=weathered(rust, (122, 100, 86), size=0.1),
              top_shader=felt(fr, (146, 136, 124)))
    lathe(model, fr, -0.17, -1.04, [(0.25, 0.1, (196, 104, 74)),
                                    (0.31, 0.1, (196, 104, 74))], n=18)
    add_frustum(model, fr, -0.17, -1.04, 0.082, 0.082, 0.31, 0.313,
                (40, 26, 22), n=16)
    limb(model, fr, [(-0.28, -1.22, 0.25), (-0.28, -1.22, 0.3),
                     (-0.28, -0.86, 0.3), (-0.07, -0.86, 0.3),
                     (-0.07, -0.86, 0.25)], 0.012, (170, 176, 176))
    gold = (240, 184, 66)
    for s, p, h in ((-0.9, -0.9, 0.34), (-0.99, -0.51, 0.29)):
        coat = weathered(gold, (206, 146, 44), size=0.1, share=0.4)
        add_frustum(model, fr, s, p, 0.13, 0.13, 0.0, h, gold, n=22,
                    side_shader=coat)
        dome(model, fr, s, p, h, 0.13, gold, rise=0.42, n=22)
        for z in (0.12, 0.17):
            add_frustum(model, fr, s, p, 0.133, 0.133, z, z + 0.012,
                        (136, 92, 30), n=22)
        pipe(model, fr, ((s, p + 0.02, h + 0.05), (s, p + 0.14, h + 0.03),
                         (s, p + 0.14, 0.06), (-0.66, p + 0.14, 0.06)), 0.018,
             (206, 208, 204))
    clay = (190, 140, 122)
    for s, p, z in ((-0.72, -0.75, 0.11), (-0.62, -0.72, 0.06),
                    (-0.56, -0.62, 0.11)):
        lying_tank(model, along(fr, s, p, 90), 0.0, 0.0, z, 0.36, 0.038, clay,
                   n=10, material=None)
    patch(model, fr, (-0.62, -0.34, -1.0, -0.5), (206, 228, 228))

    # The gate house and a table to rest at.
    pale = (190, 226, 230)
    add_block(model, fr, -0.88, -0.66, -0.29, -0.02, 0.0, 0.18, pale,
              side_shader=render_coat(fr, pale))
    add_block(model, fr, -0.89, -0.65, -0.3, -0.01, 0.18, 0.2, (174, 154, 138))
    for side, wall in (("s", -0.66), ("back s", -0.88)):
        sashes(model, fr, side, wall, (-0.22, -0.11), 0.07, 0.08, 0.07,
               glass=(110, 118, 128), frame=(150, 170, 176))
    gateway(model, fr, "back p", -0.02, -0.77, 0.1, 0.12, leaf=(110, 92, 78),
            frame=(140, 156, 156))
    limb(model, fr, [(-0.7, -0.12, 0.2), (-0.7, -0.12, 0.25)], 0.014, DARK)
    aerial(model, fr, -0.7, -0.12, 0.27, 0.05, 45)
    wood = (196, 168, 156)
    for p, w, z in ((0.96, 0.035, 0.075), (0.89, 0.017, 0.045),
                    (1.03, 0.017, 0.045)):
        add_block(model, fr, -0.38, -0.2, p - w, p + w, z - 0.012, z, wood)
    for s in (-0.34, -0.24):
        limb(model, fr, [(s, 0.88, 0.0), (s, 0.93, 0.065), (s, 0.99, 0.065),
                         (s, 1.04, 0.0)], 0.014, (34, 34, 36))
    pond_house(model)
    return model


ONE = plot_of((1, 1), (120, 0.62, 0.62))


def barrel(z, r, base):
    """The paint of a lying drum: pale along its crown, dark underneath."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        up = np.clip((wz - z) / r, -1, 1)
        k = 0.82 + 0.3 * up + 0.12 * (cloud(wx, wy, 0.07) - 0.5)
        return base * k[:, None], np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def stirling_depot():
    """Two copper pressure tanks in a railed frame: the station the
    dish and tracker farms share, and the field of the trough plant."""
    model, fr = Model(), ONE[0]
    slab = (128, 128, 126)
    s0, s1, p0, p1 = -0.53, 0.28, -0.5, 0.6
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.035, slab,
              top_shader=felt(fr, (30, 28, 28)))
    patch(model, fr, (0.29, 0.45, -0.53, -0.36), (146, 146, 146))
    for s in (0.06, -0.34):
        for p in (-0.12, 0.36):
            add_block(model, fr, s - 0.12, s + 0.12, p - 0.03, p + 0.03, 0.035,
                      0.12, (40, 38, 38))
        lying_tank(model, along(fr, s, 0.13, 90), 0.0, 0.0, 0.195, 0.68, 0.163,
                   COPPER, n=20, material=None, shader=barrel(
                       0.195, 0.163, COPPER))
        ring = [(s + 0.167 * math.cos(a), 0.1, 0.195 + 0.167 * math.sin(a))
                for a in (math.pi * k / 10 for k in range(11))]
        limb(model, fr, ring, 0.016, (150, 108, 88))
    pipe(model, fr, ((-0.14, -0.1, 0.24), (-0.14, 0.5, 0.24)), 0.04,
         (120, 88, 74), material=None)
    # Water runs over the tanks in a main and two branches.
    rail, z = (146, 150, 150), 0.372
    pipe(model, fr, ((0.25, -0.13, 0.03), (0.25, -0.13, z), (-0.47, -0.13, z),
                     (-0.47, 0.56, z), (-0.47, 0.56, 0.03)), 0.024, rail)
    pipe(model, fr, ((-0.14, -0.13, z), (-0.14, 0.56, z), (-0.14, 0.56, 0.03)),
         0.024, rail)

    # The railing leaves a gate at the left of the front.
    run = [(s1, -0.32), (s1, p1), (s0, p1), (s0, p0), (s1, p0)]
    for (a, b), (c, d) in zip(run, run[1:]):
        for h in (0.08, 0.2):
            limb(model, fr, [(a, b, h), (c, d, h)], 0.012, (186, 188, 188))
        n = round(math.dist((a, b), (c, d)) / 0.045)
        for k in range(n):
            t = k / n
            s, p = a + (c - a) * t, b + (d - b) * t
            limb(model, fr, [(s, p, 0.03), (s, p, 0.22)], 0.015,
                 (186, 188, 188))
    for s, p in run:
        lamp(model, fr, s, p, 0.35)

    # The pump at the front and its drain.
    cream = (250, 238, 214)
    lathe(model, fr, 0.5, 0.03, [(0.0, 0.062, cream), (0.2, 0.066, cream),
                                 (0.215, 0.05, cream), (0.23, 0.0, cream)],
          n=16)
    pipe(model, fr, ((0.5, -0.11, 0.16), (0.5, 0.17, 0.1)), 0.055, cream,
         material=None)
    pipe(model, fr, ((0.5, 0.17, 0.05), (0.5, 0.56, 0.05), (0.5, 0.56, 0.0)),
         0.025, (150, 152, 146))
    pipe(model, fr, ((0.5, -0.12, 0.15), (0.5, -0.16, 0.12),
                     (0.5, -0.16, 0.0)), 0.025, (150, 152, 146))
    return model


# --- Wind turbine -------------------------------------------------------------

WIND_PHASES = 12
WIND_MS = 100       # the original turns by 5 degrees in 50
PITCH = math.radians(-20)        # of a blade against the wind


def wind_turbine(phase):
    """The rotor turns a third of a turn in `WIND_PHASES` steps."""
    model = Model()
    fr = turned_frame((1, 1), 120)
    white, hub = (300, 300, 300), 2.39
    lathe(model, fr, 0, 0, [(0.0, 0.1, white), (1.18, 0.083, (246, 248, 248)),
                            (1.19, 0.083, white), (2.3, 0.066, white)], n=20)
    on_wall(model, fr, "back s", -0.098, (0.0,), 0.05, 0.03, 0.17,
            (150, 154, 156))
    # The nacelle, a drum with cooling ribs on a cradle.
    add_block(model, fr, -0.22, 0.1, -0.06, 0.06, 2.27, 2.37, (196, 198, 198))
    lying_tank(model, fr, -0.07, 0.0, hub, 0.3, 0.068, white, n=16,
               material=None)
    for s in (-0.15, -0.19, -0.23):
        lying_tank(model, fr, s, 0.0, hub, 0.012, 0.077, (206, 208, 208), n=16,
                   material=None, cap=0.05)
    lying_tank(model, fr, 0.16, 0.0, hub, 0.03, 0.06, (214, 216, 216), n=14,
               material=None, cap=0.8)
    c = np.array(fr.world(0.175, 0.0, hub))
    axis = np.array((*fr.u, 0.0))
    across, up = np.array((*fr.v, 0.0)), np.array((0.0, 0.0, 1.0))
    # A blade: how far out, half its chord there and half its thickness.
    prof = ((0.03, 0.03, 0.022), (0.16, 0.052, 0.02), (0.55, 0.04, 0.014),
            (0.975, 0.016, 0.008))
    for k in range(3):
        a = 2 * math.pi / 3 * (k + phase / WIND_PHASES) - 0.03
        d = across * math.sin(a) + up * math.cos(a)
        q = across * math.cos(a) - up * math.sin(a)
        chord = q * math.cos(PITCH) + axis * math.sin(PITCH)
        thick = np.cross(d, chord)
        rings = [[tuple(c + d * r + v) for v in (chord * w, thick * t,
                                                 -chord * w, -thick * t)]
                 for r, w, t in prof]
        for low, high in zip(rings, rings[1:]):
            add_solid(model, low, high, white)
    return model


# --- Fields -------------------------------------------------------------------

def dish(model, fr, s, p, r, *, a=-25, rise=42, z=None, colour=MIRROR,
         facets=False, n=16):
    """A round dish `r` across its half on a post, facing `a` degrees
    from `s` and `rise` up, a receiver on three struts at its focus."""
    z = z or r * 1.15
    c = np.array(fr.world(s, p, z))
    d = world_dir(fr, a, rise)
    side = unit(np.cross((0, 0, 1), d))
    up = np.cross(d, side)
    add_beam(model, fr.world(s, p, 0), tuple(c - d * 0.03), 0.03,
             (120, 124, 130))
    add_frustum(model, fr, s, p, 0.06, 0.05, 0.0, 0.02, CONCRETE, n=10)

    def at(k, i):
        q, t = r * k / 4, 2 * math.pi * i / n
        return tuple(c + side * q * math.cos(t) + up * q * math.sin(t)
                     + d * (0.32 * q * q / r))
    for k in range(4):
        for i in range(n):
            ring = [at(k, i), at(k + 1, i), at(k + 1, i + 1), at(k, i + 1)]
            if k == 0:
                ring = [ring[0], ring[1], ring[2]]
            tone = 1.0 + (0.16 if facets and (i + k) % 2 else 0.0) \
                - 0.05 * (k % 2)
            m = np.mean(ring, axis=0)
            col = tuple(int(v * tone) for v in colour)
            add_face(model, ring, col, outward=tuple(m - d), material=GLASS)
            add_face(model, [tuple(np.array(q) - d * 0.014) for q in ring],
                     (120, 124, 132), outward=tuple(m + d))
    f = c + d * r * 0.85
    for i in (1, 6, 11):
        add_beam(model, at(4, i), tuple(f), 0.01, (92, 96, 102))
    add_beam(model, tuple(f), tuple(f + d * 0.05), 0.04, (190, 150, 60))


def tracker(model, fr, s, p, *, a=-25, rise=45, z=0.3):
    """A panel of photovoltaic cells on a post, its corners cut."""
    c = np.array(fr.world(s, p, z))
    d = world_dir(fr, a, rise)
    side = unit(np.cross((0, 0, 1), d))
    up = np.cross(d, side)
    add_beam(model, fr.world(s, p, 0), tuple(c), 0.03, (120, 124, 130))
    add_frustum(model, fr, s, p, 0.06, 0.05, 0.0, 0.02, CONCRETE, n=10)
    e = 0.072
    for i in range(-3, 4):
        for j in range(-2, 3):
            if abs(i) == 3 and abs(j) == 2:
                continue
            m = c + side * i * e + up * j * e
            quad = [tuple(m + side * x * e * 0.44 + up * y * e * 0.44)
                    for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            col = (66, 96, 170) if (i + j) % 2 else (86, 120, 196)
            add_face(model, quad, col, outward=tuple(m - d))
    back = [tuple(c - d * 0.008 + side * x * e * 3.5 + up * y * e * 2.5)
            for x, y in ((-0.86, -1), (0.86, -1), (0.86, 1), (-0.86, 1))]
    add_face(model, back, (222, 226, 232), outward=tuple(c - d))
    add_face(model, [tuple(np.array(q) - d * 0.012) for q in back],
             (112, 116, 124), outward=tuple(c + d))


FOUR = ((-0.36, 0.0), (0.0, -0.42), (0.0, 0.42), (0.42, 0.0))


def field(kind):
    fr = turned_frame((1, 1), 90)
    model = Model()
    if kind == "SolarDepot":
        return stirling_depot()
    if kind == "spondf":
        pts = [(0.86 * math.cos(a), 0.86 * math.sin(a))
               for a in (k * math.pi / 3 for k in range(6))]
        ring_solid(model, fr, pts, 0.0, pts, 0.03, (92, 98, 116))
        inner = [(s * 0.92, p * 0.92) for s, p in pts]
        ring_solid(model, fr, inner, 0.02, inner, 0.034, (44, 98, 92),
                   top_shader=water(fr, (44, 98, 92)))
        return model
    for s, p in FOUR if kind != "ParabolicDishField" else (
            (-0.3, -0.36), (-0.1, 0.38), (0.36, -0.1)):
        if kind == "SolarTrackerField":
            tracker(model, fr, s, p)
        elif kind == "ParabolicDishField":
            dish(model, fr, s, p, 0.29, colour=(206, 206, 216))
        else:
            dish(model, fr, s, p, 0.24, facets=kind == "ThermalTrackerField",
                 colour=(94, 108, 168) if kind == "ThermalCollectorField"
                 else MIRROR)
    return model


# object: its .dat
FIELDS = {
    "SolarTrackerField": "solartrackerfield",
    "ThermalCollectorField": "thermalcollectorfield",
    "ThermalTrackerField": "thermaltrackerfield",
    "ParabolicDishField": "parabolicdishfield",
    "SolarDepot": "solardepot",
    "spondf": "solar_pond_kraftwerk",
}


def bake_fields() -> None:
    out = POWER_DIR / "power_fields_hex.png"
    camera = HexCamera(ambient=AMBIENT)
    bake_atlas(out_png=out, entries=[
        (name, lambda n=name: render(field(n), camera, ground=True))
        for name in FIELDS], cols_per_row=len(FIELDS))
    for col, (name, stem) in enumerate(FIELDS.items()):
        rewrite_images(POWER_DIR / f"{stem}.dat",
                       {name: [f"Image[0]={out.stem}.0.{col}"]})


SITES = {
    "old_powerplant_kraftwerk": Site(
        "powerplants/old_powerplant_kraftwerk", (3, 3), old_powerplant, BIG),
    "waste_incinerator_kraftwerk": Site(
        "powerplants/waste_incinerator_kraftwerk", (2, 2), waste_incinerator,
        WASTE),
    "Geothermal powerplant_kraftwerk": Site(
        "powerplants/geothermal_powerplant_kraftwerk", (3, 3), geothermal, BIG,
        True),
    "SolarThermalOne_kraftwerk": Site(
        "powerplants/solarthermalone", (3, 3), solar_thermal_one, BIG),
    "SolarPowerTowerPS10_kraftwerk": Site(
        "powerplants/solarpowertowerps10", (3, 3), solar_tower, BIG),
    "Solar Pond_kraftwerk": Site(
        "powerplants/solar_pond_kraftwerk", (2, 2), solar_pond, POND),
    "wind_kraftwerk": Site("powerplants/wind_kraftwerk", (1, 1), wind_turbine,
                           phases=WIND_PHASES, frame_ms=WIND_MS),
} | {
    name: Site(f"powerplants/{stem}", (1, 1), stirling_depot)
    for name, stem in (
        ("StirlingParabolicCollectorsFarm_kraftwerk",
         "stirlingparaboliccollectorsfarm"),
        ("StirlingThermalCollectorsFarm_kraftwerk",
         "stirlingthermalcollectorsfarm"),
        ("StirlingSolarTrackersFarm_kraftwerk", "stirlingsolartrackersfarm"),
        ("StirlingSolarThermalTrackerFarm_kraftwerk",
         "stirlingsolarthermaltrackerfarm"))
}


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        bake_fields()
    main(SITES, POWER_DIR.parent)
