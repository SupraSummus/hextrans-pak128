"""3D models of pak128's power plants for the hex grid: the old coal
plant, the waste incinerator, the geothermal plant, the wind turbine,
the solar plants and the fields of mirrors that feed them.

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
    AMBIENT, add_beam, ground, plot_corners, rewrite_images, wall_quad)
from tools.threed.factory_kit import fence_round, lattice_tower
from tools.threed.props import (
    along, dock_door, flat_block, leafy, lying_tank, motorcar, parked, pipe,
    pitched, plot_of, ring_solid, rect, roof_units, steel_tank,
    street_lamp, truck, turned_frame, vaulted, wall_sign)
from tools.threed.render import GLASS, METAL, HexCamera, Model, render, unit
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_spheroid)
from tools.threed.textures import (
    curtain, felt, masonry, render_coat, seams, sheeting, water,
    weathered, windows, yard)

POWER_DIR = Path(__file__).resolve().parent.parent / "powerplants"

ASPHALT = (92, 92, 96)
GRAVEL = (150, 146, 136)
CONCRETE = (190, 188, 180)
GRASS = (92, 128, 58)
STEEL = (178, 182, 188)
DARK = (58, 60, 66)
PANE = (62, 78, 104)
COPPER = (200, 142, 108)
MIRROR = (96, 146, 206)


def world_dir(fr, a, rise):
    """Unit vector `a` degrees from the frame's `s`, `rise` degrees up."""
    c, r = math.radians(a), math.radians(rise)
    s, p = math.cos(c) * math.cos(r), math.sin(c) * math.cos(r)
    return np.array((s * fr.u[0] + p * fr.v[0], s * fr.u[1] + p * fr.v[1],
                     math.sin(r)))


# --- Old power plant ----------------------------------------------------------

OLD = plot_of((3, 3))
STUCCO = (214, 212, 198)


def banded_stack(model, fr, s, p, h, red=False):
    add_block(model, fr, s - 0.13, s + 0.13, p - 0.13, p + 0.13, 0.0, 0.3,
              STUCCO, side_shader=render_coat(fr, STUCCO))
    add_frustum(model, fr, s, p, 0.095, 0.065, 0.3, h, (216, 214, 206), n=16,
                side_shader=render_coat(fr, (216, 214, 206), stain=0.2))
    if red:
        for k in range(3):
            z = h * (0.66 + 0.1 * k)
            r = 0.095 - 0.03 * (z - 0.3) / (h - 0.3)
            add_frustum(model, fr, s, p, r + 0.003, r, z, z + 0.1,
                        (184, 52, 40), n=16)
    add_frustum(model, fr, s, p, 0.074, 0.074, h - 0.12, h, (70, 66, 64), n=16)
    return fr.world(s, p, h)


def old_powerplant():
    model = Model()
    fr, hs, hp = OLD
    ground(model, yard(fr, (138, 134, 124), zones=(
        (0.95, 1.95, -0.2, 0.35, CONCRETE), (-1.9, -0.9, 0.95, 1.7,
                                             (70, 66, 62)))),
        (3, 3), plot_corners(fr, hs, hp))
    coat = render_coat(fr, STUCCO)
    tall = windows(fr, coat, (52, 64, 72), (120, 122, 116), t=0.2, z=0.46,
                   z0=0.12, w=0.5, h=0.62, sill=0.2, top=1.04, vary=0.5)
    # Boiler house at the back, stepping down to the turbine hall and
    # the low wing beside it.
    for (s0, s1, p0, p1, top, z0) in ((-1.05, 0.1, -1.3, 0.85, 1.3, 0.0),
                                      (0.1, 0.95, -0.75, 1.1, 0.92, 0.0),
                                      (0.1, 0.85, -1.6, -0.75, 0.42, 0.0)):
        flat_block(model, fr, s0, s1, p0, p1, top, tall if top > 0.5 else coat,
                   roof=(78, 80, 78), parapet=0.05, wall_colour=STUCCO)
        add_block(model, fr, s0 - 0.02, s1 + 0.02, p0 - 0.02, p1 + 0.02,
                  top - 0.09, top - 0.06, (104, 106, 100))
        add_block(model, fr, s0 - 0.012, s1 + 0.012, p0 - 0.012, p1 + 0.012,
                  0.0, 0.07, (122, 118, 110))
    windows_low = ((0.12, 0.8, -1.6), )
    for s0, s1, p in windows_low:
        for k in range(4):
            c = s0 + (s1 - s0) * (k + 0.5) / 4
            wall_quad(model, fr, (c - 0.05, p), (c + 0.05, p), 0.14, 0.3,
                      0.008, (52, 64, 72), (0, 1))
    # The portal, its steps and canopy.
    add_block(model, fr, 0.93, 1.02, -0.1, 0.26, 0.0, 0.8, (198, 196, 184),
              side_shader=coat)
    wall_quad(model, fr, (1.02, 0.0), (1.02, 0.16), 0.0, 0.26, 0.008,
              (52, 46, 44), (-1, 0))
    wall_quad(model, fr, (1.02, 0.0), (1.02, 0.16), 0.32, 0.72, 0.008,
              (52, 64, 72), (-1, 0))
    for k in range(3):
        add_block(model, fr, 1.02, 1.2 - 0.05 * k, -0.08, 0.24, 0.02 * k,
                  0.02 * (k + 1), CONCRETE)
    wall_sign(model, fr, "POWER PLANT", (-0.3, 0.1), "p", 1, 1.02, dot=0.024,
              ink=(170, 44, 36), board=None)
    # Roof lights and pipes on the boiler house, the aerial mast.
    for s in (-0.8, -0.45, -0.1):
        add_block(model, fr, s - 0.1, s + 0.1, -1.1, 0.6, 1.3, 1.36, DARK,
                  top_shader=curtain(fr, (90, 104, 108), (60, 62, 62), t=0.1,
                                     z=9))
    pipe(model, fr, ((-0.62, -1.2, 1.33), (-0.62, 0.7, 1.33)), 0.035,
         (140, 60, 48))
    pipe(model, fr, ((-0.28, -1.2, 1.33), (-0.28, 0.7, 1.33)), 0.035,
         (140, 60, 48))
    lattice_tower(model, along(fr, -0.75, 0.62), 0.0, 0.0, 0.07, 0.012, 2.15,
                  (92, 94, 98), levels=9, w=0.016)
    roof_units(model, fr, ((0.35, 0.8), (0.7, 0.85)), 0.92, size=0.07)
    # Three stacks behind it, flues into them.
    mouth = None
    for k, p in enumerate((-1.05, -0.3, 0.45)):
        m = banded_stack(model, fr, -1.5, p, 2.15 + 0.12 * k, red=k == 0)
        pipe(model, fr, ((-1.05, p, 0.75), (-1.44, p, 0.75)), 0.1,
             (150, 148, 140), material=None)
        mouth = m if k == 1 else mouth
    # Coal in its bunker.
    for a in ((-1.9, -1.84, 0.95, 1.7), (-1.9, -0.85, 1.64, 1.7),
              (-1.9, -0.85, 0.92, 0.98)):
        add_block(model, fr, *a, 0.0, 0.16, CONCRETE)
    for s, p, r in ((-1.55, 1.3, 0.28), (-1.15, 1.32, 0.24)):
        add_frustum(model, fr, s, p, r, 0.05, 0.0, 0.24, (48, 46, 46), n=14,
                    side_shader=speckle_shader((48, 46, 46)))
    parked(model, fr, ((1.6, 0.75), (1.6, 0.95), (1.6, 1.35)), seed=2)
    truck(model, fr, 1.25, -1.2, a=90, cab=(60, 90, 60), load="tipper",
          colour=(78, 104, 74))
    for p in (-0.32, 0.47):
        street_lamp(model, fr, 1.75, p)
    for k, (s, p) in enumerate(((1.7, -1.5), (1.7, 1.6), (0.4, 1.55))):
        leafy(model, fr, s, p, 0.55, seed=k)
    return model, mouth


# --- Waste incinerator --------------------------------------------------------

WASTE = plot_of((2, 2))


def waste_incinerator():
    model = Model()
    fr, hs, hp = WASTE
    ground(model, yard(fr, (112, 112, 112), zones=(
        (0.35, 1.15, 0.45, 1.15, (150, 62, 52)),)), (2, 2),
        plot_corners(fr, hs, hp))
    grey = render_coat(fr, (142, 144, 142), stain=0.3)
    for a in ((-1.25, 1.25, -1.25, -1.2), (-1.25, 1.25, 1.2, 1.25),
              (-1.25, -1.2, -1.2, 1.2), (1.2, 1.25, 0.1, 1.2)):
        add_block(model, fr, *a, 0.0, 0.13, (142, 144, 142), side_shader=grey)
    # The tipping hall with its glass front, the blue bunker behind.
    flat_block(model, fr, -0.15, 0.95, -1.1, 0.1, 0.52, grey,
               roof=(136, 118, 112), wall_colour=(142, 144, 142), parapet=0.05)
    glazing = curtain(fr, (110, 142, 138), (84, 92, 90), t=0.09, z=0.1, z0=0.05)
    for a, b, inward in (((0.95, -1.0), (0.95, 0.0), (-1, 0)),):
        pts = [fr.world(a[0] + 0.012, q, z) for q, z in
               ((a[1], 0.05), (b[1], 0.05), (b[1], 0.44), (a[1], 0.44))]
        add_face(model, pts, PANE, outward=fr.world(0, 0, 0.2), shader=glazing,
                 material=GLASS)
    for k in range(6):
        wall_quad(model, fr, (-0.08 + 0.17 * k, -1.1), (0.03 + 0.17 * k, -1.1),
                  0.3, 0.4, 0.01, (126, 150, 140), (0, 1))
    roof_units(model, fr, ((0.2, -0.6), (0.45, -0.25)), 0.52, size=0.06)
    pitched(model, along(fr, 0, 0, 90), -1.0, 0.0, 0.2, 1.0, 0.7, 0.98,
            sheeting(fr, (70, 116, 176)), (74, 124, 186),
            wall_colour=(70, 116, 176), tiles=seams)
    # Boilers and filters, three thin vents, the twin stack.
    works = sheeting(fr, (118, 120, 122), pitch=0.07, rust=(120, 92, 74))
    add_block(model, fr, -0.95, -0.2, 0.15, 0.85, 0.0, 0.95, (118, 120, 122),
              side_shader=works, top_shader=felt(fr, (90, 92, 96)))
    add_block(model, fr, -0.85, -0.3, 0.25, 0.75, 0.95, 1.05, (52, 88, 156))
    for q in (0.3, 0.5, 0.7):
        add_block(model, fr, -0.2, -0.08, q - 0.06, q + 0.06, 0.2, 0.8,
                  (150, 152, 150), side_shader=works)
        add_frustum(model, fr, -0.6, q, 0.028, 0.028, 1.05, 1.45,
                    (150, 152, 156), n=10, material=METAL)
    tan = (148, 130, 96)
    add_block(model, fr, 0.5, 0.98, 0.55, 1.05, 0.0, 0.34, tan,
              side_shader=sheeting(fr, tan, pitch=0.06))
    ring_solid(model, fr, rect(0.5, 0.98, 0.55, 1.05), 0.34,
               rect(0.62, 0.86, 0.66, 0.94), 0.52, tan)
    for q in (0.73, 0.87):
        add_frustum(model, fr, 0.74, q, 0.062, 0.052, 0.5, 1.95, tan, n=14,
                    side_shader=weathered(tan, (120, 100, 74)))
        add_frustum(model, fr, 0.74, q, 0.06, 0.06, 1.87, 1.95, DARK, n=14)
    for z in (0.9, 1.35, 1.75):
        add_frustum(model, fr, 0.74, 0.8, 0.16, 0.16, z, z + 0.02, STEEL, n=14)
    pipe(model, fr, ((-0.25, 0.65, 0.62), (0.3, 0.8, 0.62), (0.6, 0.8, 0.45)),
         0.09, (150, 140, 120))
    truck(model, fr, 1.08, 0.3, a=90, cab=(222, 140, 40), colour=(210, 130, 40))
    street_lamp(model, fr, 1.1, 1.1, a=180)
    return model, fr.world(0.74, 0.8, 1.95)


# --- Geothermal plant ---------------------------------------------------------

GEO = plot_of((3, 3))


def geothermal():
    model = Model()
    fr, hs, hp = GEO
    earth = (166, 128, 84)
    ground(model, yard(fr, (120, 132, 74), blotch=0.3, zones=(
        (-1.75, 0.25, -0.5, 1.6, (94, 94, 98)),), discs=(
        (-1.25, -1.15, 0.36, (112, 110, 106)),), lines=(
        (0.3, 0.55, 1.45, 0.55, 0.16, earth), (1.45, 0.55, 1.45, -0.6, 0.16,
                                               earth),
        (1.45, -0.6, 0.3, -0.6, 0.16, earth), (1.0, 0.55, 1.0, 1.7, 0.16,
                                               earth))),
        (3, 3), plot_corners(fr, hs, hp))
    side = along(fr, 0, 0, 90)
    # The turbine hall, a long steel vault with ribs and roof vents.
    hall = (196, 196, 192)
    vaulted(model, side, -0.35, 1.5, 0.75, 1.6, 0.34, 0.42,
            sheeting(fr, hall, pitch=0.06), hall, wall_colour=hall,
            tiles=lambda f, c: seams(f, c, pitch=0.12), material=METAL)
    for k in range(7):
        q = -0.28 + 0.28 * k
        add_frustum(model, fr, -1.175, q, 0.035, 0.03, 0.74, 0.84, STEEL, n=8)
    dock_door(model, fr, (-0.75, 0.85), (-0.75, 1.15), (-1, 0), h=0.26)
    vaulted(model, side, -0.3, 1.45, 0.42, 0.75, 0.12, 0.14,
            sheeting(fr, (176, 178, 178)), (206, 206, 204), tiles=seams,
            material=METAL)
    # The condensers' three stacks and the pipework before them.
    mouth = None
    for k, (s, p) in enumerate(((0.05, -0.15), (0.05, 0.12), (0.28, 0.0))):
        add_frustum(model, fr, s, p, 0.1, 0.1, 0.0, 0.24, (112, 114, 118),
                    n=14, material=METAL)
        add_frustum(model, fr, s, p, 0.1, 0.055, 0.24, 0.34, (96, 98, 102),
                    n=14, material=METAL)
        add_frustum(model, fr, s, p, 0.055, 0.055, 0.34, 0.95 - 0.12 * k,
                    (112, 114, 118), n=14, material=METAL)
        mouth = mouth or fr.world(s, p, 0.95)
    for k in range(6):
        q = -0.42 - 0.075 * k
        pipe(model, fr, ((-0.7, q, 0.2), (-0.2, q, 0.2), (-0.2, q, 0.05)),
             0.026, (206, 208, 206))
    add_block(model, fr, -0.25, 0.1, -1.0, -0.4, 0.0, 0.2, (176, 178, 176),
              side_shader=sheeting(fr, (176, 178, 176)))
    pitched(model, along(fr, 0, 0, 90), -1.0, -0.4, 0.95, 1.4, 0.34, 0.44,
            sheeting(fr, (164, 166, 168)), (150, 152, 156), tiles=seams)
    steel_tank(model, fr, -1.25, -1.15, 0.25, 0.4, (226, 218, 190), roof=0.22)
    # Mains from the wells, looping as they stretch.
    for k, off in enumerate((0.0, 0.07, 0.14)):
        z = 0.06
        pipe(model, fr, ((1.85, -1.62 + off, z), (0.95 + off, -1.62 + off, z),
                         (0.95 + off, -1.25, z), (0.62 + off, -1.25, z),
                         (0.62 + off, -1.62 + off, z),
                         (-0.55 + off, -1.62 + off, z),
                         (-0.55 + off, -0.78, z)), 0.04, (212, 212, 206))
    for s in (1.6, 1.2, 0.3, -0.1):
        add_block(model, fr, s - 0.02, s + 0.02, -1.66, -1.42, 0.0, 0.04,
                  CONCRETE)
    # Cooling fans and the pump houses.
    add_block(model, fr, 0.0, 0.8, 1.25, 1.5, 0.1, 0.26, (170, 172, 172),
              side_shader=sheeting(fr, (150, 152, 152), pitch=0.05))
    for s in (0.05, 0.4, 0.75):
        for q in (1.28, 1.47):
            add_beam(model, fr.world(s, q, 0), fr.world(s, q, 0.1), 0.025, DARK)
    for k in range(4):
        add_frustum(model, fr, 0.1 + 0.2 * k, 1.375, 0.08, 0.085, 0.26, 0.3,
                    (70, 72, 78), n=12)
    pipe(model, fr, ((-0.6, 1.375, 0.14), (0.0, 1.375, 0.14)), 0.05, STEEL)
    for q in (1.0, 1.35):
        pitched(model, fr, 1.45, 1.75, q, q + 0.25, 0.14, 0.2,
                render_coat(fr, (222, 220, 212)), (200, 200, 198), tiles=seams)
    motorcar(model, fr, 0.5, 0.55, (206, 206, 200), kind="van")
    for s, p in ((-0.35, -0.35), (-0.35, 1.55), (0.7, 0.25)):
        street_lamp(model, fr, s, p)
    return model, mouth


# --- Solar plants -------------------------------------------------------------

def trough(model, fr, p, s0, s1, *, w=0.13, z=0.13, lean=0.35):
    """A parabolic trough along `s` tipped towards `-p`, on posts, its
    receiver pipe at the focus."""
    n = 6
    c, sn = math.cos(lean), math.sin(lean)

    def at(t):
        q, h = w * t, 0.09 * t * t
        return p + q * c - h * sn, z + q * sn * 1.0 + h * c

    panes = curtain(fr, MIRROR, (190, 210, 232), t=0.17, z=9.0, bar=0.09,
                    lit=0.2)
    pts = [at(-1 + 2 * k / n) for k in range(n + 1)]
    for (pa, za), (pb, zb) in zip(pts, pts[1:]):
        quad = [fr.world(s0, pa, za), fr.world(s1, pa, za),
                fr.world(s1, pb, zb), fr.world(s0, pb, zb)]
        above = fr.world((s0 + s1) / 2, p - 5 * sn, z + 5)
        below = fr.world((s0 + s1) / 2, p + 5 * sn, z - 5)
        add_face(model, quad, MIRROR, outward=below, shader=panes,
                 material=GLASS)
        add_face(model, [(x, y, h - 0.014) for x, y, h in quad],
                 (92, 98, 108), outward=above)
    fp, fz = p - 0.085 * sn, z + 0.085 * c
    add_beam(model, fr.world(s0, fp, fz), fr.world(s1, fp, fz), 0.014,
             (226, 228, 224))
    m = max(2, round((s1 - s0) / 0.45))
    for k in range(m + 1):
        s = s0 + (s1 - s0) * k / m
        add_beam(model, fr.world(s, p, 0), fr.world(s, p, z), 0.018,
                 (112, 116, 122))
        add_beam(model, fr.world(s, p, z), fr.world(s, fp, fz), 0.009,
                 (112, 116, 122))


SOLAR_ONE = plot_of((3, 3))


def solar_thermal_one():
    model = Model()
    fr, hs, hp = SOLAR_ONE
    ground(model, yard(fr, (164, 148, 108), blotch=0.22, zones=(
        (-2.0, 2.0, -0.09, 0.09, (186, 178, 158)),)), (3, 3),
        plot_corners(fr, hs, hp))
    rows = along(fr, 0, 0, 90)          # `p` runs to the back
    for k in range(12):
        q = -1.84 + 0.335 * k
        trough(model, rows, q, -1.65, -0.13)
        trough(model, rows, q, 0.13, 1.65)
    for p in (-0.05, 0.05):
        pipe(model, fr, ((-1.95, p, 0.06), (1.95, p, 0.06)), 0.03,
             (206, 170, 110))
    return model


PS10 = plot_of((3, 3))


def heliostat(model, fr, s, p, aim, *, size=0.115):
    """A flat mirror on a post, square to the bisector of the sun and
    the tower's head at world point `aim`."""
    z = 0.17
    c = np.array(fr.world(s, p, z))
    n = unit(unit(np.array(aim) - c) + world_dir(fr, 35, 50))
    side = unit(np.cross((0, 0, 1), n))
    up = np.cross(n, side)
    add_beam(model, fr.world(s, p, 0), tuple(c), 0.018, (110, 112, 118))
    for i in (-1, 1):
        for j in (-1, 1):
            m = c + side * i * size * 0.52 + up * j * size * 0.52
            quad = [tuple(m + side * a * size * 0.48 + up * b * size * 0.48)
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            add_face(model, quad, (168, 192, 206), outward=tuple(m - n),
                     material=GLASS)
            add_face(model, [tuple(np.array(q) - n * 0.012) for q in quad],
                     (104, 110, 118), outward=tuple(m + n))


def solar_tower():
    model = Model()
    fr, hs, hp = PS10
    ground(model, yard(fr, (170, 154, 112), blotch=0.26, zones=(
        (0.95, 1.95, -1.65, 1.65, (176, 172, 160)),)), (3, 3),
        plot_corners(fr, hs, hp))
    # The tower: a slab with a slot through it, the receiver in its head.
    cream = (226, 218, 198)
    coat = render_coat(fr, cream, stain=0.08)
    s, p = 1.2, -0.45
    outline = [(s - 0.13, p - 0.2), (s - 0.07, p - 0.27), (s + 0.07, p - 0.27),
               (s + 0.13, p - 0.2), (s + 0.13, p + 0.2), (s + 0.07, p + 0.27),
               (s - 0.07, p + 0.27), (s - 0.13, p + 0.2)]
    low = [(a, p - 0.27 + (b - p + 0.27) * 0.36) for a, b in outline]
    high = [(a, p + 0.27 + (b - p - 0.27) * 0.36) for a, b in outline]
    for poly, z0, z1 in ((outline, 0.0, 0.62), (low, 0.62, 1.35),
                         (high, 0.62, 1.35), (outline, 1.35, 2.05)):
        ring_solid(model, fr, poly, z0, poly, z1, cream, side_shader=coat)
    add_block(model, fr, s - 0.09, s + 0.09, p - 0.1, p + 0.1, 0.62, 1.35,
              (70, 66, 62))
    wall_quad(model, fr, (s - 0.13, p - 0.16), (s - 0.13, p + 0.16), 1.6, 1.92,
              0.01, (250, 236, 190), (1, 0))
    add_block(model, fr, s - 0.08, s + 0.08, p - 0.18, p + 0.18, 2.05, 2.1,
              (150, 124, 96))
    lattice_tower(model, fr, s, p, 0.03, 0.01, 2.45, (190, 190, 192), levels=9,
                  w=0.012)
    wall_sign(model, fr, "PS10", (p, s + 0.13), "p", 1, 1.74, dot=0.016,
              ink=(206, 120, 70), board=None)
    # Mirrors in arcs round it.
    aim = fr.world(s - 0.13, p, 1.75)
    for ring in range(7):
        r = 0.72 + 0.3 * ring
        step = 0.27 / r
        n = int(2.2 / step)
        for k in range(-n, n + 1):
            a = math.pi + (k + 0.5 * (ring % 2)) * step
            hs_, hp_ = s + r * math.cos(a), p + r * math.sin(a)
            if -1.85 < hs_ < 0.75 and abs(hp_) < 1.6:
                heliostat(model, fr, hs_, hp_, aim)
    # Workshops, steam drums and the turbine house.
    pitched(model, fr, 1.05, 1.65, -1.6, -1.15, 0.24, 0.38,
            sheeting(fr, (52, 88, 150)), (196, 200, 204),
            wall_colour=(52, 88, 150), tiles=seams)
    steel_tank(model, fr, 1.6, -0.92, 0.1, 0.24, (226, 226, 222), ladder=False)
    steel_tank(model, fr, 1.6, -0.6, 0.14, 0.38, (226, 226, 222))
    brown = windows(fr, masonry(fr, (142, 92, 76)), PANE, (214, 200, 180),
                    t=0.17, z=0.2, w=0.42, h=0.45)
    flat_block(model, fr, 1.05, 1.6, 0.15, 0.7, 0.42, brown,
               roof=(112, 80, 72), wall_colour=(142, 92, 76))
    flat_block(model, fr, 1.15, 1.6, 0.7, 1.05, 0.22, brown,
               roof=(112, 80, 72), wall_colour=(142, 92, 76))
    roof_units(model, fr, ((1.3, 0.4),), 0.42, size=0.06)
    motorcar(model, fr, 1.75, 1.3, (170, 60, 50), a=90)
    motorcar(model, fr, 1.45, 1.35, (226, 226, 222), a=90, kind="van")
    fence_round(model, plot_corners(fr, hs, hp, 0.06), (150, 154, 158))
    return model


POND = plot_of((2, 2))


def solar_pond():
    model = Model()
    fr, hs, hp = POND
    ground(model, yard(fr, (156, 148, 122), blotch=0.2), (2, 2),
           plot_corners(fr, hs, hp))
    pool = (0.02, 1.15, -1.15, 0.45)
    add_block(model, fr, pool[0], pool[1], pool[2], pool[3], 0.0, 0.045,
              (72, 78, 96), top_shader=water(fr, (44, 98, 92)))
    for a in ((pool[0], pool[1], pool[2] - 0.04, pool[2] + 0.02),
              (pool[0], pool[1], pool[3] - 0.02, pool[3] + 0.04),
              (pool[0] - 0.04, pool[0] + 0.02, pool[2], pool[3]),
              (pool[1] - 0.02, pool[1] + 0.04, pool[2], pool[3])):
        add_block(model, fr, *a, 0.0, 0.075, (92, 98, 116))
    add_block(model, fr, 0.0, 0.62, -0.42, -0.3, 0.075, 0.09, (142, 104, 70))
    add_block(model, fr, 0.5, 0.62, -0.75, -0.3, 0.075, 0.09, (142, 104, 70))
    # Brine tanks, the pump house, the plant under its green glass.
    for s, p in ((-0.95, -0.35), (-0.95, 0.05)):
        for q in (-0.09, 0.09):
            add_beam(model, fr.world(s, p + q, 0), fr.world(s, p + q, 0.2),
                     0.022, DARK)
            add_beam(model, fr.world(s + q, p, 0), fr.world(s + q, p, 0.2),
                     0.022, DARK)
        steel_tank(model, fr, s, p, 0.15, 0.62, (206, 156, 62), z0=0.18,
                   ladder=False)
    flat_block(model, fr, -1.1, -0.65, -1.15, -0.65, 0.34,
               masonry(fr, (156, 122, 104)), roof=(96, 82, 76),
               wall_colour=(156, 122, 104))
    add_frustum(model, fr, -0.88, -0.9, 0.14, 0.15, 0.34, 0.42, (82, 80, 84),
                n=14)
    pitched(model, fr, -0.6, -0.1, -0.75, -0.3, 0.26, 0.4,
            sheeting(fr, (170, 174, 182)), (150, 156, 170), tiles=seams)
    green = curtain(fr, (84, 164, 156), (222, 228, 224), t=0.14, z=0.18,
                    z0=0.02)
    flat_block(model, fr, -0.8, 0.0, 0.5, 1.15, 0.5, green, roof=(156, 128, 116),
               wall_colour=(222, 228, 224))
    roof_units(model, fr, ((-0.5, 0.8),), 0.5, size=0.06)
    flat_block(model, fr, 0.55, 1.1, 0.6, 1.05, 0.24,
               sheeting(fr, (176, 180, 186)), roof=(196, 198, 202),
               wall_colour=(190, 192, 196))
    pipe(model, fr, ((-0.95, 0.2, 0.3), (-0.95, 0.42, 0.3), (-0.4, 0.42, 0.1),
                     (0.3, 0.52, 0.1), (0.3, 0.4, 0.1)), 0.035, STEEL)
    motorcar(model, fr, 0.25, 0.85, (196, 190, 170), a=20)
    return model


def stirling_depot(model=None, fr=None):
    """Two copper pressure tanks in a railed frame: the station the
    dish and tracker farms share, and the field of the trough plant."""
    model = model or Model()
    fr = fr or turned_frame((1, 1), 120)
    add_block(model, fr, -0.5, 0.42, -0.46, 0.46, 0.0, 0.035, CONCRETE,
              side_color=(150, 148, 142))
    for q in (-0.2, 0.2):
        for s in (-0.28, 0.2):
            add_block(model, fr, s - 0.03, s + 0.03, q - 0.13, q + 0.13, 0.035,
                      0.13, (112, 114, 118))
        lying_tank(model, fr, -0.04, q, 0.24, 0.62, 0.155, COPPER)
        for s in (-0.22, 0.14):
            add_frustum(model, fr, s, q, 0.025, 0.025, 0.38, 0.43, DARK, n=8)
    for s in (-0.45, 0.37):
        for q in (-0.41, 0.41):
            add_beam(model, fr.world(s, q, 0.03), fr.world(s, q, 0.42), 0.018,
                     (150, 152, 156))
            add_spheroid(model, fr, s, q, 0.43, 0.022, (240, 230, 170),
                         rings=4, n=6)
    ring = [(-0.45, -0.41), (0.37, -0.41), (0.37, 0.41), (-0.45, 0.41)]
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        for z in (0.09, 0.15, 0.21):
            add_beam(model, fr.world(a, b, z), fr.world(c, d, z), 0.009,
                     (200, 202, 204))
        for k in range(1, 8):
            t = k / 8
            s, q = a + (c - a) * t, b + (d - b) * t
            add_beam(model, fr.world(s, q, 0.03), fr.world(s, q, 0.21), 0.009,
                     (200, 202, 204))
    pipe(model, fr, ((0.3, -0.2, 0.2), (0.33, -0.2, 0.08), (0.33, 0.2, 0.08),
                     (0.3, 0.2, 0.2)), 0.025, STEEL)
    steel_tank(model, fr, 0.52, -0.3, 0.07, 0.17, (228, 224, 212),
               ladder=False, bands=1)
    add_block(model, fr, 0.46, 0.58, 0.1, 0.3, 0.0, 0.16, (170, 174, 178))
    return model


# --- Wind turbine -------------------------------------------------------------

WIND_PHASES = 8


def wind_turbine(phase):
    """The rotor turns a third of a turn in `WIND_PHASES` steps."""
    model = Model()
    fr = turned_frame((1, 1), 120)
    white = (226, 230, 234)
    add_frustum(model, fr, 0, 0, 0.2, 0.18, 0.0, 0.03, CONCRETE, n=18)
    add_frustum(model, fr, 0, 0, 0.075, 0.042, 0.03, 2.3, white, n=18)
    wall_quad(model, fr, (0.075, -0.022), (0.075, 0.022), 0.05, 0.15, 0.004,
              (110, 114, 120), (-1, 0))
    hub = 2.35
    lying_tank(model, fr, -0.05, 0.0, hub, 0.2, 0.062, white, n=12,
               material=None)
    lying_tank(model, fr, 0.14, 0.0, hub, 0.02, 0.045, (206, 210, 216), n=12,
               material=None, cap=1.2)
    c = np.array(fr.world(0.15, 0.0, hub))
    axis = np.array((*fr.u, 0.0))
    across, up = np.array((*fr.v, 0.0)), np.array((0.0, 0.0, 1.0))
    for k in range(3):
        a = 2 * math.pi / 3 * (k + phase / WIND_PHASES) + 0.4
        d = across * math.sin(a) + up * math.cos(a)
        q = across * math.cos(a) - up * math.sin(a)
        prof = ((0.03, 0.02, 0.02), (0.2, 0.05, 0.035), (0.55, 0.036, 0.02),
                (0.95, 0.01, 0.008))
        for (r0, a0, b0), (r1, a1, b1) in zip(prof, prof[1:]):
            for thick, face in ((0.008, axis), (-0.008, -axis)):
                quad = [tuple(c + axis * thick + d * r + q * w)
                        for r, w in ((r0, -b0), (r0, a0), (r1, a1), (r1, -b1))]
                add_face(model, quad, white,
                         outward=tuple(c + d * (r0 + r1) / 2 - face))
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
            col = tuple(min(255, int(v * tone)) for v in colour)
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
        return stirling_depot(model, turned_frame((1, 1), 120))
    if kind == "spondf":
        pts = [(0.86 * math.cos(k * math.pi / 3), 0.86 * math.sin(k * math.pi / 3))
               for k in range(6)]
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
        "powerplants/old_powerplant_kraftwerk", (3, 3), old_powerplant, OLD),
    "waste_incinerator_kraftwerk": Site(
        "powerplants/waste_incinerator_kraftwerk", (2, 2), waste_incinerator,
        WASTE),
    "Geothermal powerplant_kraftwerk": Site(
        "powerplants/geothermal_powerplant_kraftwerk", (3, 3), geothermal, GEO,
        True),
    "SolarThermalOne_kraftwerk": Site(
        "powerplants/solarthermalone", (3, 3), solar_thermal_one, SOLAR_ONE),
    "SolarPowerTowerPS10_kraftwerk": Site(
        "powerplants/solarpowertowerps10", (3, 3), solar_tower, PS10),
    "Solar Pond_kraftwerk": Site(
        "powerplants/solar_pond_kraftwerk", (2, 2), solar_pond, POND),
    "wind_kraftwerk": Site("powerplants/wind_kraftwerk", (1, 1), wind_turbine,
                           phases=WIND_PHASES, frame_ms=80),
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
