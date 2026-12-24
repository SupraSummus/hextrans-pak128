"""The corn farm: a red barn with a silo, a wind pump and a water tank at
the left, the cream house at the right, inside a fence of rails.  The
parts are measured on all four views of pak128."""
from __future__ import annotations

import math

from factories.hex_farms.parts import (
    ACROSS, DIMS, FR, HP, HS, PLOT, barn_door, panes)
from tools.threed.building_kit import add_beam, plot_corners
from tools.threed.factory_kit import fence, lattice_tower, legs
from tools.threed.plot import lathe, limb, profiled
from tools.threed.props import (
    along, hedge, leafy, pitched, plot_ground, poplar, shrub, wheel)
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_solid, add_spheroid)
from tools.threed.textures import masonry, render_coat, roofing, sheeting, yard

LAWN = (80, 96, 38)
RED = (228, 26, 22)
CREAM = (236, 226, 184)
SLATE = (98, 98, 100)
CHIMNEY = (170, 92, 70)
RAILS = (84, 58, 46)


def lean_to(model, s0, s1, low, high):
    """A flat pitch over the span `s0..s1` between the `(p, z)` of its low
    and its high edge."""
    (p0, z0), (p1, z1) = low, high
    a, b = ([FR.world(s, p, z + dz) for s, p, z in (
        (s0, p0, z0), (s1, p0, z0), (s1, p1, z1), (s0, p1, z1))]
        for dz in (0.0, 0.02))
    add_solid(model, a, b, SLATE, top_shader=speckle_shader(SLATE))


def farmhouse(model):
    """The cream house: a wing along `p` with two tall gables, one along
    `s` before it with a cross gable, a porch along its outer side and a
    low scullery on the other."""
    wall = render_coat(FR, CREAM)

    def wing(fr, *plan, eave, ridge, over=0.035):
        pitched(model, fr, *plan, eave, ridge, wall, SLATE, wall_colour=CREAM,
                over=over, tiles=roofing)
    s0, s1, p0, p1 = -0.91, -0.53, 0.42, 1.05
    out, inn, end = 0.91, 0.62, 0.01
    wing(ACROSS, p0, p1, -s1, -s0, eave=0.38, ridge=0.56)
    wing(FR, s1, end, inn, out, eave=0.35, ridge=0.55)
    wing(ACROSS, 0.8, out, 0.1, 0.4, eave=0.37, ridge=0.53, over=0.02)
    for z in (0.1, 0.28):
        panes(model, FR, (s0, p1), (s1, p1), (0, -1), 2, (z,), 0.09, w=0.06)
        panes(model, FR, (s0, p0), (s0, p1), (1, 0), 3, (z,), 0.075, w=0.06)
        panes(model, FR, (s1, 0.44), (s1, inn), (-1, 0), 1, (z,), 0.08)
        panes(model, FR, (s0, p0), (s1, p0), (0, 1), 2, (z,), 0.08)
    panes(model, FR, (end, inn), (end, out), (-1, 0), 2, (0.36,), 0.07, w=0.04)
    panes(model, FR, (-0.32, out), (-0.18, out), (0, -1), 1, (0.38,), 0.06)

    # The porch: a parapet, posts and the dark behind them.
    front, rail, eave = 1.04, 0.09, 0.22
    add_block(model, FR, s1, end - 0.02, out, front - 0.01, rail, eave,
              (40, 42, 40))
    add_block(model, FR, s1, end - 0.01, out, front, 0.0, rail, CREAM)
    for k in range(7):
        s = s1 + 0.015 + 0.083 * k
        add_block(model, FR, s - 0.012, s + 0.012, front - 0.02, front + 0.002,
                  rail, eave, CREAM)
    add_block(model, FR, end - 0.03, end - 0.008, out + 0.05, out + 0.074, rail,
              eave, CREAM)
    lean_to(model, s1, end + 0.03, (front + 0.03, 0.21), (out, 0.33))
    # The scullery, one floor under a flat pitch.
    add_block(model, FR, s1, end, 0.43, inn, 0.0, 0.27, CREAM,
              side_shader=wall)
    panes(model, FR, (s1, 0.43), (end, 0.43), (0, 1), 3, (0.1,), 0.1)
    panes(model, FR, (end, 0.43), (end, inn), (-1, 0), 2, (0.1,), 0.09, w=0.04)
    lean_to(model, s1, end + 0.03, (0.4, 0.26), (inn, 0.35))
    # The entrance under a roof of its own on the far gable.
    add_block(model, FR, s0, s1, 0.29, p0, 0.0, 0.05, (120, 84, 70))
    lean_to(model, s0 - 0.03, s1 + 0.03, (0.26, 0.21), (p0, 0.29))
    for s in (s0 + 0.01, -0.72, s1 - 0.01):
        add_block(model, FR, s - 0.012, s + 0.012, 0.28, 0.304, 0.0, 0.22,
                  CREAM)
    for s, p, z in ((-0.06, 0.74, 0.7), (-0.69, 0.75, 0.73)):
        add_block(model, FR, s - 0.036, s + 0.036, p - 0.036, p + 0.036, 0.45,
                  z, CHIMNEY, side_shader=masonry(FR, CHIMNEY))
        add_block(model, FR, s - 0.046, s + 0.046, p - 0.046, p + 0.046,
                  z - 0.03, z, CHIMNEY)
    for s, p, z in ((-0.72, p0, 0.56), (-0.72, p1 + 0.02, 0.56),
                    (end, 0.765, 0.55)):
        limb(model, FR, [(s, p, z), (s, p, z + 0.11)], 0.014, SLATE)
    hedge(model, FR, s0, s1, p1 + 0.03, p1 + 0.09, 0.1, colour=(34, 96, 14))


def wind_pump(model, fr: Frame, s, p, h=0.93):
    """A lattice wind pump on a slab: tower, a fan of blades."""
    steel = (150, 150, 154)
    add_block(model, fr, s - 0.12, s + 0.12, p - 0.12, p + 0.12, 0.0, 0.03,
              (112, 114, 110))
    lattice_tower(model, fr, s, p, 0.1, 0.03, h - 0.1, steel, levels=4, w=0.017,
                  z0=0.03)
    add_block(model, fr, s - 0.04, s + 0.04, p - 0.04, p + 0.04, h - 0.09,
              h - 0.075, steel)
    add_beam(model, fr.world(s, p, h - 0.08), fr.world(s, p, h), 0.03, steel)
    r, x = 0.165, s + 0.05
    for k in range(18):
        a = 2 * math.pi * k / 18
        c, d = math.cos(a), math.sin(a)
        add_beam(model, fr.world(x, p + 0.05 * c, h + 0.05 * d),
                 fr.world(x, p + r * c, h + r * d), 0.024, (176, 172, 170))
        add_beam(model, fr.world(x, p, h),
                 fr.world(x, p + 0.05 * c, h + 0.05 * d), 0.01, (120, 60, 54))
    add_beam(model, fr.world(x, p, h), fr.world(s - 0.08, p, h), 0.02, steel)


def barn(model):
    """The red barn, its roof longer towards the fence."""
    s0, s1, p0, p1 = -0.96, 0.165, -1.055, -0.26
    profiled(model, FR, s0, s1, [(p0, 0.31), (-0.51, 0.61), (p1, 0.39)], RED,
             (48, 40, 28), sheeting(FR, RED, pitch=0.045, depth=0.1), over=0.03)
    white = dict(glass=(150, 160, 170))
    for a, b, inward in (((s1, -0.76), (s1, -0.32), (-1, 0)),
                         ((-0.29, p0), (0.14, p0), (0, 1))):
        panes(model, FR, a, b, inward, 2, (0.19,), 0.055, **white)
    barn_door(model, ACROSS, 0.37, 0.77, 0.3, RED, (222, 214, 214), s=p1,
              open_=0.46)
    limb(model, FR, [(-0.4, -0.51, 0.6), (-0.4, -0.51, 0.7)], 0.025,
         (100, 96, 92))


def silo(model):
    """A concrete silo, a chequered band under its white dome."""
    s, p, r, band, top = 0.693, -0.86, 0.178, 0.86, 0.98
    concrete, white = (150, 152, 152), (286, 286, 272)
    add_frustum(model, FR, s, p, r, r, 0.0, band, concrete, n=20,
                side_shader=masonry(FR, concrete, h=0.09, w=0.12, vary=0.1,
                                    joint=0.94))
    n = 24
    ring = [(s + r * math.cos(2 * math.pi * k / n),
             p + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    for j in range(2):
        z0, z1 = (band + (top - band) * q / 2 for q in (j, j + 1))
        for k in range(n):
            (a, b), (c, d) = ring[k], ring[(k + 1) % n]
            add_face(model, [FR.world(a, b, z0), FR.world(c, d, z0),
                             FR.world(c, d, z1), FR.world(a, b, z1)],
                     (212, 214, 214) if (k + j) % 2 else (130, 134, 134),
                     outward=FR.world(s, p, z0))
    add_spheroid(model, FR, s, p, top, r, white, rise=1.05, dome=True, rings=6,
                 n=n)
    add_frustum(model, FR, s, p, 0.06, 0.055, top + 0.96 * r, top + 1.09 * r,
                (128, 146, 132), n=12)
    a, b = s + 0.115, p + 0.145
    limb(model, FR, [(a, b, 0.14), (a, b, top + 0.05)], 0.03, (224, 224, 224))


def corn_farm():
    model = Model()
    gravel, wheels = (104, 104, 92), (138, 132, 154)
    way = [(1.25, 0.3), (0.3, 0.34), (-0.05, 0.3), (-0.35, 0.1), (-0.56, -0.26)]
    reaches = list(zip(way, way[1:]))
    plot_ground(model, PLOT, DIMS, yard(FR, LAWN, blotch=0.4, grain=0.2, discs=[
        (0.95, 0.75, 0.5, (52, 60, 22)), (0.55, 0.4, 0.2, (108, 104, 40)),
        (0.7, -0.3, 0.3, (102, 100, 40)), (-0.1, -1.15, 0.2, (56, 68, 28))],
        lines=[(*a, *b, 0.3, gravel) for a, b in reaches] + [
            (a[0], a[1] + q, b[0], b[1] + q, 0.09, wheels)
            for a, b in reaches for q in (-0.1, 0.1)]))
    rail = plot_corners(FR, HS, HP, inset=0.02)
    gate = [FR.world(HS - 0.02, p, 0)[:2] for p in (0.12, 0.5)]
    fence(model, [(rail[0], rail[1]), (rail[1], gate[0]), (gate[1], rail[2]),
                  (rail[2], rail[3]), (rail[3], rail[0])], RAILS, h=0.09,
          post_every=0.26)
    barn(model)
    silo(model)
    farmhouse(model)
    wind_pump(model, FR, 1.045, -0.135)

    # The water tank on its legs, the cart by the barn.
    s, p = 1.08, -0.5
    legs(model, FR, s, p, 0.07, 0.3, (84, 48, 34))
    lathe(model, FR, s, p, [(0.3, 0.058, (190, 192, 194)),
                            (0.45, 0.058, (216, 216, 216)),
                            (0.47, 0.01, (216, 216, 216))], n=12)
    cart, wood = along(FR, 0.38, -0.36, 60), (92, 58, 44)
    add_block(model, cart, -0.15, 0.13, -0.065, 0.065, 0.05, 0.13, wood)
    for ds in (-0.09, 0.09):
        for q in (-0.07, 0.07):
            wheel(model, cart, ds, q, 0.04, wood, w=0.012)
    limb(model, cart, [(0.13, 0, 0.05), (0.32, 0, 0.015)], 0.016,
         (140, 112, 100))

    for p in (-0.94, -0.63, -0.31):
        poplar(model, FR, -1.1, p, 0.84, colour=(44, 96, 36))
    leafy(model, FR, 0.87, 0.87, 1.14, colour=(58, 108, 42), seed=1)
    leafy(model, FR, 0.36, 1.08, 0.66, colour=(46, 60, 36), seed=2)
    for s, p, r, colour in ((0.92, -1.05, 0.12, (52, 66, 40)),
                            (0.45, 0.58, 0.07, (150, 150, 34)),
                            (-1.05, 0.4, 0.07, (46, 64, 36)),
                            (-1.02, 1.04, 0.06, (150, 150, 34))):
        shrub(model, FR, s, p, r, colour=colour)
    return model
