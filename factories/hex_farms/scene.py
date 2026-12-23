"""3D models of the pak128 farms for the hex grid.

The corn, cotton and grain farm are `Dims=2,2`, each on the square plot
of its original: `s` runs towards the side the original turned to the
lower left of the screen, `p` towards the lower right.  The corn farm is
fenced and the grain farm stands on bare soil; the cotton farm brings no
ground but the ruts of its tractor.  The fields are their own objects,
laid round the farm by the engine.

    python3 -m factories.hex_farms.scene
    python3 -m factories.hex_farms.scene --preview sheet.png
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.building_kit import (
    add_beam, ground, plot_corners, wall_quad)
from tools.threed.factory_kit import (
    fence, lattice_tower, legs, log)
from tools.threed.hex_synth import hash_noise01
from tools.threed.props import (
    TYRE, along, fir, leafy, motorcar, pitched, plot_ground, plot_of, shade,
    shrub, truck)
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_spheroid)
from tools.threed.textures import (
    flowers, masonry, render_coat, roofing, seams, sheeting, weathered, yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent
DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR, HS, HP = PLOT
# `s` of this one is `p` of the plot, and its `p` is `-s`: for a roof
# with its ridge across.
ACROSS = along(FR, 0, 0, 90)

WHITE = (236, 234, 224)
DARK = (34, 34, 30)
PANES = (58, 72, 76)


# --- Parts --------------------------------------------------------------------

def boards(base, gap, *, h=0.09, share=0.42):
    """Weathered planks lying across a wall, `gap` in the `share` of each
    course that has lost its paint."""
    base, gap = np.array(base, float), np.array(gap, float)

    def shader(wx, wy, sx, sy, wz):
        n = hash_noise01((sx // 3).astype(np.uint32), sy.astype(np.uint32))
        t = wz / h % 1.0
        m = np.clip((share + 0.12 * (n - 0.5) - t) * 6, 0, 1)[:, None]
        rgb = base * (0.88 + 0.2 * n)[:, None] * (1 - m) + gap * m
        return rgb, np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def ruts(fr: Frame, lines, colour, *, w=0.09):
    """Wheel tracks along `lines`, `(s0, p0, s1, p1)`, crumbling at the
    sides; the ground between them stays the engine's."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        near = np.full(len(wx), np.inf)
        for s0, p0, s1, p1 in lines:
            ds, dp = s1 - s0, p1 - p0
            t = np.clip(((s - s0) * ds + (p - p0) * dp)
                        / (ds * ds + dp * dp), 0, 1)
            near = np.minimum(near, np.hypot(s - s0 - t * ds, p - p0 - t * dp))
        return colour * (0.86 + 0.28 * n)[:, None], near < w * (0.25 + 0.5 * n)
    return shader


def gable_end(model, fr: Frame, s, p0, p1, eave, ridge, shader):
    """Another skin on the gable wall that faces `+s` at `s`."""
    inside = fr.world(s - 1, (p0 + p1) / 2, eave)
    for pts in (((p0, 0), (p1, 0), (p1, eave), (p0, eave)),
                ((p0, eave), (p1, eave), ((p0 + p1) / 2, ridge))):
        add_face(model, [fr.world(s + 0.006, p, z) for p, z in pts],
                 (0, 0, 0), outward=inside, shader=shader)


def barn_door(model, fr: Frame, q0, q1, h, leaf, trim, *, s, open_=0.42):
    """A doorway from `q0` to `q1` in the wall that faces `+s` at `s`, its
    two leaves slid aside and braced with a cross."""
    wall_quad(model, fr, (s, q0), (s, q1), 0.0, h, 0.006, (48, 44, 24), (-1, 0))
    w = (q1 - q0) * (1 - open_) / 2
    for a, b in ((q0, q0 + w), (q1 - w, q1)):
        wall_quad(model, fr, (s, a), (s, b), 0.0, h, 0.012, leaf, (-1, 0))
        a, b, x = a + 0.01, b - 0.01, s + 0.014
        for (p, z), (q, y) in (((a, 0), (a, h)), ((b, 0), (b, h)),
                               ((a, 0.01), (b, 0.01)), ((a, h), (b, h)),
                               ((a, 0), (b, h)), ((b, 0), (a, h))):
            add_beam(model, fr.world(x, p, z), fr.world(x, q, y), 0.017, trim)


def wheel(model, f: Frame, s, p, r, hub, *, w=0.036):
    axle = along(f, s, p, 90)
    log(model, axle, 0, 0, r, w, r, 12, bark=TYRE, end=TYRE)
    log(model, axle, 0, 0, r, w + 0.006, r * 0.62, 10, bark=hub, end=hub)


def tractor(model, fr: Frame, s, p, colour, hub, *, a=0.0, cab=True):
    """A farm tractor as pak128 draws them, larger than its cars; the
    bonnet points `a` degrees from `s`."""
    f = along(fr, s, p, a)
    for side in (-1, 1):
        wheel(model, f, -0.1, side * 0.075, 0.06, hub)
        wheel(model, f, 0.115, side * 0.06, 0.04, hub)
    add_block(model, f, -0.045, 0.165, -0.037, 0.037, 0.05, 0.115, colour)
    add_block(model, f, -0.145, -0.035, -0.052, 0.052, 0.05, 0.1,
              shade(colour, 0.7))
    add_beam(model, f.world(0.05, 0.026, 0.11), f.world(0.05, 0.026, 0.18),
             0.014, TYRE)
    for q in (-0.022, 0.022):
        add_block(model, f, 0.165, 0.169, q - 0.01, q + 0.01, 0.085, 0.105,
                  (250, 240, 200))
    if cab:
        for ds in (-0.135, -0.04):
            for q in (-0.047, 0.047):
                add_beam(model, f.world(ds, q, 0.1), f.world(ds, q, 0.185),
                         0.012, TYRE)
        add_block(model, f, -0.15, -0.025, -0.058, 0.058, 0.185, 0.205, colour)
    else:
        add_block(model, f, -0.13, -0.08, -0.03, 0.03, 0.1, 0.14, TYRE)
        add_beam(model, f.world(-0.045, 0, 0.11), f.world(-0.065, 0, 0.15),
                 0.026, TYRE)


def panes(model, fr: Frame, a, b, inward, n, sills, h, *, w=0.05, glass=PANES,
          frame=WHITE):
    """`n` windows `w` by `h` at each of the `sills` on the wall from `a`
    to `b`, framed all round."""
    length = math.dist(a, b)
    d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)

    def at(t):
        return a[0] + d[0] * t, a[1] + d[1] * t
    for z in sills:
        for k in range(n):
            c = length * (k + 0.5) / n
            for rim, off, colour in ((0.014, 0.006, frame), (0, 0.01, glass)):
                wall_quad(model, fr, at(c - w / 2 - rim), at(c + w / 2 + rim),
                          z - rim, z + h + rim, off, colour, inward)


# --- Corn farm ----------------------------------------------------------------

LAWN = (92, 102, 42)
RED = (206, 24, 20)
CREAM = (214, 206, 174)
SLATE = (84, 84, 86)
CHIMNEY = (156, 88, 66)
RAILS = (88, 60, 48)


def farmhouse(model):
    """The cream house: a wing along `p` with the two tall gables, one
    along `s` before it with a cross gable, a porch along its outer side
    and a low scullery on the other."""
    wall = render_coat(FR, CREAM)

    def wing(fr, *plan, eave, ridge, over=0.035):
        pitched(model, fr, *plan, eave, ridge, wall, SLATE, wall_colour=CREAM,
                over=over, tiles=roofing)
    wing(ACROSS, 0.28, 0.93, 0.69, 1.05, eave=0.31, ridge=0.48)
    wing(FR, -0.75, -0.14, 0.43, 0.73, eave=0.26, ridge=0.42)
    wing(ACROSS, 0.58, 0.75, 0.3, 0.54, eave=0.25, ridge=0.38, over=0.02)
    floors = (0.06, 0.2)
    panes(model, FR, (-1.05, 0.93), (-0.69, 0.93), (0, -1), 2, floors, 0.08)
    panes(model, FR, (-1.05, 0.28), (-1.05, 0.93), (1, 0), 3, floors, 0.07)
    panes(model, FR, (-0.69, 0.28), (-0.69, 0.43), (-1, 0), 1, floors, 0.08)
    panes(model, FR, (-0.14, 0.43), (-0.14, 0.73), (-1, 0), 2, (0.22,), 0.07)
    panes(model, FR, (-0.49, 0.75), (-0.35, 0.75), (0, -1), 1, (0.26,), 0.05)

    def lean_to(p_low, p_high, z_low, z_high, s0, s1):
        side = 1 if p_low > p_high else -1
        q0, q1 = p_low + side * 0.03, p_high
        pts = [(s0, q0, z_low), (s1, q0, z_low), (s1, q1, z_high),
               (s0, q1, z_high)]
        mid = FR.world((s0 + s1) / 2, (p_low + p_high) / 2, 0)
        for dz in (0.0, 0.02):
            add_face(model, [FR.world(s, p, z + dz) for s, p, z in pts], SLATE,
                     outward=mid, shader=speckle_shader(SLATE))
    # Porch: a parapet, posts and the dark behind them.
    add_block(model, FR, -0.66, -0.08, 0.73, 0.94, 0.0, 0.065, CREAM)
    add_block(model, FR, -0.65, -0.09, 0.73, 0.93, 0.065, 0.16, (50, 52, 50))
    for k in range(7):
        s = -0.65 + 0.0933 * k
        add_block(model, FR, s - 0.012, s + 0.012, 0.92, 0.94, 0.06, 0.16,
                  CREAM)
    for p in (0.75, 0.84):
        add_block(model, FR, -0.1, -0.08, p - 0.012, p + 0.012, 0.06, 0.16,
                  CREAM)
    lean_to(0.95, 0.73, 0.16, 0.24, -0.68, -0.05)
    # Scullery, one floor under a flat pitch.
    add_block(model, FR, -0.69, -0.1, 0.24, 0.43, 0.0, 0.16, CREAM,
              side_shader=wall)
    panes(model, FR, (-0.69, 0.24), (-0.1, 0.24), (0, 1), 3, (0.06,), 0.07)
    panes(model, FR, (-0.1, 0.24), (-0.1, 0.43), (-1, 0), 1, (0.06,), 0.07)
    lean_to(0.24, 0.43, 0.165, 0.23, -0.72, -0.07)
    # The entrance under a roof of its own on the far gable.
    lean_to(0.1, 0.28, 0.15, 0.2, -1.05, -0.72)
    for s in (-1.03, -0.88, -0.74):
        add_block(model, FR, s - 0.01, s + 0.01, 0.1, 0.12, 0.0, 0.15, CREAM)
    for s, p, z in ((-0.25, 0.58, 0.55), (-0.87, 0.58, 0.6)):
        add_block(model, FR, s - 0.032, s + 0.032, p - 0.032, p + 0.032, 0.35,
                  z, CHIMNEY, side_shader=masonry(FR, CHIMNEY))
        add_block(model, FR, s - 0.042, s + 0.042, p - 0.042, p + 0.042,
                  z - 0.025, z, CHIMNEY)
    for s, p, z in ((-0.87, 0.28, 0.48), (-0.87, 0.95, 0.48),
                    (-0.12, 0.58, 0.42)):
        add_beam(model, FR.world(s, p, z), FR.world(s, p, z + 0.11), 0.012,
                 SLATE)
    for k in range(6):
        shrub(model, FR, -1.02 + 0.065 * k, 0.985, 0.045, colour=(50, 112, 26))


def wind_pump(model, fr: Frame, s, p, h=0.93):
    """A lattice wind pump on a slab: tower, a fan of blades, a vane."""
    steel = (150, 150, 154)
    add_block(model, fr, s - 0.12, s + 0.12, p - 0.12, p + 0.12, 0.0, 0.03,
              (112, 114, 110))
    lattice_tower(model, fr, s, p, 0.1, 0.03, h - 0.1, steel, levels=4, w=0.017,
                  z0=0.03)
    add_block(model, fr, s - 0.04, s + 0.04, p - 0.04, p + 0.04, h - 0.09,
              h - 0.075, steel)
    add_beam(model, fr.world(s, p, h - 0.08), fr.world(s, p, h), 0.03, steel)
    r, x = 0.135, s + 0.05
    for k in range(16):
        a = 2 * math.pi * k / 16
        c, d = math.cos(a), math.sin(a)
        add_beam(model, fr.world(x, p + 0.05 * c, h + 0.05 * d),
                 fr.world(x, p + r * c, h + r * d), 0.024, (176, 172, 170))
        add_beam(model, fr.world(x, p, h),
                 fr.world(x, p + 0.05 * c, h + 0.05 * d), 0.01, (120, 60, 54))
    add_beam(model, fr.world(x, p, h), fr.world(s - 0.2, p, h), 0.014, steel)
    add_block(model, fr, s - 0.25, s - 0.12, p - 0.004, p + 0.004, h - 0.045,
              h + 0.045, (150, 150, 152))


def corn_farm():
    model = Model()
    grey, blue = (102, 104, 92), (124, 122, 136)
    way = [(1.25, 0.2), (0.6, 0.22), (-0.1, 0.16), (-0.45, 0.0), (-0.72, -0.35)]
    reaches = list(zip(way, way[1:]))
    plot_ground(model, PLOT, DIMS, yard(FR, LAWN, blotch=0.4, grain=0.2, discs=[
        (0.8, 0.8, 0.42, (52, 62, 24)), (0.55, 0.4, 0.2, (112, 108, 46)),
        (0.5, -0.3, 0.3, (106, 106, 44)), (-0.1, -1.15, 0.2, (60, 70, 30))],
        lines=[(*a, *b, 0.3, grey) for a, b in reaches] + [
            (a[0], a[1] + q, b[0], b[1] + q, 0.09, blue)
            for a, b in reaches for q in (-0.1, 0.1)]))
    rail = plot_corners(FR, HS, HP, inset=0.02)
    gate = [FR.world(HS - 0.02, p, 0)[:2] for p in (0.03, 0.4)]
    fence(model, [(rail[0], rail[1]), (rail[1], gate[0]), (gate[1], rail[2]),
                  (rail[2], rail[3]), (rail[3], rail[0])], RAILS, h=0.09,
          post_every=0.26)

    pitched(model, FR, -1.0, 0.03, -1.02, -0.4, 0.25, 0.46,
            sheeting(FR, RED, pitch=0.045, depth=0.1), (44, 36, 24),
            wall_colour=RED)
    for a, b, inward in (((0.03, -0.98), (0.03, -0.46), (-1, 0)),
                         ((-0.4, -1.02), (0.0, -1.02), (0, 1))):
        panes(model, FR, a, b, inward, 2, (0.1,), 0.045, glass=(150, 160, 170))
    barn_door(model, ACROSS, 0.46, 0.9, 0.21, RED, (222, 214, 214), s=-0.4,
              open_=0.46)
    add_beam(model, FR.world(-0.4, -0.71, 0.44), FR.world(-0.4, -0.71, 0.55),
             0.025, (90, 90, 90))

    s, p, r = 0.62, -0.94, 0.175
    concrete = (142, 142, 142)
    add_frustum(model, FR, s, p, r, r, 0.0, 0.74, concrete, n=20,
                side_shader=masonry(FR, concrete, h=0.055, w=0.07, vary=0.14,
                                    joint=0.9))
    add_frustum(model, FR, s, p, r, r, 0.74, 0.88, WHITE, n=20,
                side_shader=sheeting(FR, (204, 206, 206), pitch=0.055,
                                     depth=0.4))
    add_spheroid(model, FR, s, p, 0.88, r, (252, 252, 246), rise=1.25,
                 dome=True, rings=6, n=20)
    add_frustum(model, FR, s, p, 0.06, 0.05, 1.08, 1.105, (124, 140, 124), n=10)
    q = r * 0.76
    add_beam(model, FR.world(s + q, p + q, 0.16), FR.world(s + q, p + q, 0.9),
             0.03, (224, 224, 224))

    legs(model, FR, 1.04, -0.53, 0.07, 0.25, (96, 58, 46))
    add_frustum(model, FR, 1.04, -0.53, 0.062, 0.062, 0.25, 0.38,
                (188, 190, 192), n=12)
    add_frustum(model, FR, 1.04, -0.53, 0.065, 0.01, 0.38, 0.4, (206, 206, 206),
                n=12)
    wind_pump(model, FR, 1.07, -0.12)
    # The hay cart by the barn.
    cart = along(FR, 0.2, -0.52, 60)
    add_block(model, cart, -0.12, 0.12, -0.055, 0.055, 0.05, 0.11, (98, 70, 52))
    for ds in (-0.08, 0.08):
        for q in (-0.06, 0.06):
            wheel(model, cart, ds, q, 0.035, (98, 70, 52), w=0.012)
    add_beam(model, cart.world(0.12, 0, 0.05), cart.world(0.3, 0, 0.015), 0.014,
             (124, 100, 84))
    farmhouse(model)

    for p in (-0.89, -0.6, -0.27):
        fir(model, FR, -1.12, p, 0.9, r=0.11, colour=(36, 84, 30))
    leafy(model, FR, 0.8, 0.77, 0.98, colour=(56, 104, 38), seed=1)
    leafy(model, FR, 0.14, 0.86, 0.52, colour=(50, 66, 40), seed=2)
    shrub(model, FR, 0.9, -1.1, 0.1, colour=(52, 66, 40))
    shrub(model, FR, 0.45, 0.62, 0.06, colour=(116, 124, 40))
    return model


# --- Cotton farm --------------------------------------------------------------

BRICK = (246, 140, 122)
TIN, TIN_STAIN = (118, 120, 120), (128, 86, 84)
DOORS = (142, 110, 92)


def tin_roof(fr, colour):
    return weathered(colour, TIN_STAIN, size=0.09, share=0.34)


def cotton_farm():
    model = Model()
    ground(model, ruts(FR, [
        (0.52, 0.02, 0.62, 0.46), (0.74, 0.02, 0.84, 0.46),
        (0.62, 0.46, 1.2, 0.5), (0.0, 0.44, 1.2, 0.44), (0.0, 0.6, 1.2, 0.6)],
        (126, 94, 26)), DIMS, plot_corners(FR, HS, HP))
    # The barn: a raised strip along the ridge leaves a row of planks bare.
    planks = boards((206, 158, 134), (62, 72, 60))
    pitched(model, ACROSS, -1.23, 0.0, -1.16, -0.08, 0.45, 0.6, planks, TIN,
            tiles=tin_roof, over=0.012)
    bare = (206, 158, 134)
    pitched(model, ACROSS, -1.23, 0.0, -0.775, -0.465, 0.605, 0.7,
            speckle_shader(bare), TIN, z0=0.5, tiles=tin_roof, over=0.004,
            wall_colour=bare)
    barn_door(model, ACROSS, -1.12, -0.24, 0.24, DOORS, (190, 184, 186), s=0.0,
              open_=0.36)
    wall_quad(model, ACROSS, (0.0, -1.16), (0.0, -0.08), 0.255, 0.275, 0.014,
              (196, 196, 196), (-1, 0))
    wall_quad(model, ACROSS, (0.0, -1.16), (0.0, -0.08), 0.275, 0.295, 0.014,
              DARK, (-1, 0))
    for fr, s in ((ACROSS, 0.0), (along(ACROSS, 0, 0, 180), 1.23)):
        q = -0.62 if s == 0.0 else 0.62
        panes(model, fr, (s, q - 0.05), (s, q + 0.05), (-1, 0), 1, (0.5,),
              0.075, glass=DARK, frame=(190, 186, 182))
    for s, p in ((1.2, -1.12), (1.2, -1.02), (1.2, -0.93), (0.05, -0.9),
                 (0.05, -0.3), (0.4, -1.23), (0.55, -1.23)):
        shrub(model, FR, s, p, 0.05, colour=(86, 164, 34))

    # The brick house: white boards in its gables, the back tiled darker.
    pitched(model, ACROSS, 0.15, 0.93, 0.455, 1.24, 0.235, 0.41,
            masonry(FR, BRICK, h=0.034, w=0.06, vary=0.5), TIN, tiles=tin_roof,
            over=0.03, wall_colour=BRICK)
    for fr, s, mid in ((ACROSS, 0.93, 0.8475), (along(ACROSS, 0, 0, 180), -0.15,
                                                -0.8475)):
        add_face(model, [fr.world(s + 0.006, mid + q, z) for q, z in
                         ((-0.36, 0.24), (0.36, 0.24), (0.0, 0.4))], WHITE,
                 outward=fr.world(s - 1, mid, 0.3),
                 shader=masonry(FR, (255, 255, 236), h=0.03, w=3.0, vary=0.05))
    glass = (72, 80, 84)
    grey = (206, 206, 206)
    for q, w in ((0.65, 0.12), (1.0, 0.05)):
        panes(model, ACROSS, (0.93, q - 0.1), (0.93, q + 0.1), (-1, 0), 1,
              (0.1,), 0.075, w=w, glass=glass, frame=grey)
    panes(model, ACROSS, (0.15, 0.5), (0.15, 1.2), (1, 0), 3, (0.1,), 0.075,
          glass=glass, frame=grey)
    # The front: door and step, a bed of flowers, a window with its cooler.
    wall_quad(model, FR, (-0.455, 0.8), (-0.455, 0.91), 0.0, 0.21, 0.006,
              (70, 68, 70), (-1, 0))
    wall_quad(model, FR, (-0.455, 0.82), (-0.455, 0.88), 0.04, 0.19, 0.01,
              (122, 122, 126), (-1, 0))
    add_block(model, FR, -0.45, -0.38, 0.79, 0.92, 0.0, 0.03, (226, 220, 230))
    add_block(model, FR, -0.45, -0.4, 0.33, 0.64, 0.0, 0.05, (90, 190, 30),
              top_shader=flowers((90, 190, 30), (250, 230, 30), (230, 30, 24),
                                 share=0.7),
              side_shader=flowers((90, 200, 30), (250, 230, 30), share=0.3))
    panes(model, FR, (-0.455, 0.14), (-0.455, 0.3), (-1, 0), 1, (0.11,), 0.08,
          w=0.08, glass=glass, frame=grey)
    add_block(model, FR, -0.45, -0.4, 0.17, 0.27, 0.07, 0.12, (110, 106, 108))
    add_block(model, FR, -1.19, -1.1, 0.8, 0.89, 0.25, 0.39, BRICK,
              side_shader=masonry(FR, BRICK, h=0.034, w=0.06, vary=0.5),
              top_shader=speckle_shader((120, 60, 52)))
    tractor(model, FR, 0.1, 0.5, (216, 10, 14), (200, 200, 200))
    return model


# --- Grain farm ---------------------------------------------------------------

SOIL = (92, 76, 40)
STAVES = (106, 104, 96)
ZINC = (222, 217, 202)
IRON_ROOF = (76, 76, 72)
CONCRETE = (146, 146, 138)
STRAW = (164, 146, 62)
SLAT = (158, 130, 66)


def manor(model):
    """The white house round the back corner, a gabled bay on each
    wing."""
    wall = render_coat(FR, WHITE, stain=0.3)
    roof = (80, 80, 76)

    def wing(fr, *plan, eave=0.28, ridge=0.42, **kw):
        pitched(model, fr, *plan, eave, ridge, wall, roof, wall_colour=WHITE,
                over=0.02, tiles=roofing, **kw)
    glass, floors = (62, 66, 62), (0.05, 0.18)
    wing(FR, -1.22, -0.6, -1.22, -0.88, hip=0.17)     # the corner
    # Each wing in a frame of its own whose `s` runs along the ridge away
    # from the corner; `yard` is the sign of `p` on the courtyard's side.
    for fr, end, yard_side, bay in ((FR, -0.2, 1, -0.6),
                                    (ACROSS, -0.02, -1, -0.62)):
        lo, hi = sorted((yard_side * -1.22, yard_side * -0.88))
        wing(fr, -1.05, end, lo, hi)
        face = along(fr, 0, 0, 90 * yard_side)      # its `s` faces the yard
        q0, q1 = sorted((-yard_side * (bay - 0.13), -yard_side * (bay + 0.13)))
        wing(face, -1.05, -0.78, q0, q1, eave=0.27, ridge=0.38)
        panes(model, face, (-0.78, q0), (-0.78, q1), (-1, 0), 1, floors, 0.07,
              w=0.08, glass=glass)
        for a, b in ((bay + 0.16, end - 0.03), (-0.86, bay - 0.13)):
            panes(model, face, (-0.88, -yard_side * a), (-0.88, -yard_side * b),
                  (-1, 0), 1, floors, 0.07, w=0.06, glass=glass)
        back = along(face, 0, 0, 180)
        panes(model, back, (1.22, yard_side * -1.2), (1.22, yard_side * end),
              (-1, 0), 5, floors, 0.07, w=0.06, glass=glass)
        d = -yard_side * (bay + 0.17)
        wall_quad(model, face, (-0.88, d - 0.03), (-0.88, d + 0.03), 0, 0.13,
                  0.012, (78, 58, 30), (-1, 0))
        for s in (bay, end - 0.05):
            add_block(model, fr, s - 0.03, s + 0.03, yard_side * -1.05 - 0.035,
                      yard_side * -1.05 + 0.035, 0.36, 0.5, (186, 184, 172))
    add_block(model, FR, -1.02, -0.96, -1.08, -1.02, 0.36, 0.48,
              (186, 184, 172))
    add_block(model, FR, -0.2, -0.13, -1.05, -0.95, 0.0, 0.48, WHITE,
              side_shader=wall)


def stave_silo(model, s, p, h, r=0.148):
    side = sheeting(FR, STAVES, pitch=0.035, depth=0.34)
    add_frustum(model, FR, s, p, r, r, 0.0, h, STAVES, n=20, side_shader=side)
    pale = (166, 162, 148)
    add_frustum(model, FR, s, p, r * 1.015, r * 1.015, h - 0.17, h - 0.08, pale,
                n=20, side_shader=sheeting(FR, pale, pitch=0.05, depth=0.3))
    for z in (h - 0.27, h - 0.22, h - 0.31):
        add_frustum(model, FR, s, p, r * 1.02, r * 1.02, z - 0.009, z + 0.009,
                    (74, 82, 128), n=20)
    add_frustum(model, FR, s, p, r * 1.05, r * 0.12, h, h + 0.11, ZINC, n=20,
                side_shader=speckle_shader(ZINC))


def grain_shed(model, fr: Frame, s0, s1, p0, p1):
    """A block shed under a corrugated roof, slats across the end that
    faces `+s`."""
    pitched(model, fr, s0, s1, p0, p1, 0.21, 0.31,
            render_coat(fr, CONCRETE, stain=0.25), IRON_ROOF, over=0.01,
            wall_colour=CONCRETE,
            tiles=lambda f, c: seams(f, c, pitch=0.045))
    gable_end(model, fr, s1, p0 + 0.02, p1 - 0.02, 0.2, 0.29,
              sheeting(fr, SLAT, pitch=0.05, depth=0.55))
    wall_quad(model, fr, (s1, p0), (s1, p1), 0.1, 0.13, 0.012, (142, 114, 54),
              (-1, 0))


def straw_barn(model, s0, s1, p0, p1):
    """Straw stacked under a sagging roof on posts."""
    paint = weathered(STRAW, (120, 104, 40), size=0.06, share=0.55)
    add_block(model, FR, s0 + 0.03, s1 - 0.03, p0 + 0.03, p1 - 0.03, 0.0, 0.16,
              STRAW, side_shader=paint)
    post = (128, 128, 124)
    for s in (s0, s1):
        for p in (p0, (p0 + p1) / 2, p1):
            add_block(model, FR, s - 0.012, s + 0.012, p - 0.012, p + 0.012, 0,
                      0.19, post)
    pitched(model, FR, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01, 0.2, 0.225,
            render_coat(FR, post), (138, 136, 128), z0=0.18, over=0.012,
            tiles=lambda f, c: weathered(c, (84, 82, 78), size=0.1, share=0.35))


def grain_farm():
    model = Model()
    plot_ground(model, PLOT, DIMS, yard(
        FR, SOIL, blotch=0.3, grain=0.34, discs=[
            (-0.5, -0.4, 0.35, (80, 62, 30)), (0.4, 0.7, 0.4, (84, 74, 42)),
            (0.9, -0.1, 0.3, (100, 80, 44))]))
    manor(model)
    for s, p, h in ((0.22, -0.91, 0.51), (-0.79, 0.07, 0.5),
                    (-1.02, 0.22, 0.82), (-1.01, 0.87, 0.51)):
        stave_silo(model, s, p, h)
    grain_shed(model, FR, 0.43, 1.09, -1.1, -0.69)
    grain_shed(model, FR, 0.08, 0.74, -0.48, -0.08)
    grain_shed(model, ACROSS, 0.34, 0.95, 0.055, 0.47)
    straw_barn(model, 0.67, 1.07, 0.18, 0.59)
    straw_barn(model, 0.03, 0.44, 0.43, 0.83)
    blue, red = (96, 104, 150), (190, 26, 30)
    tractor(model, FR, 0.95, -0.36, blue, red, a=75, cab=False)
    tractor(model, FR, 0.82, 1.03, blue, red, cab=False)
    add_block(model, FR, 0.22, 0.62, 0.95, 1.11, 0.06, 0.12, (112, 94, 48))
    add_block(model, FR, 0.23, 0.61, 0.96, 1.1, 0.12, 0.17, (200, 176, 70),
              top_shader=speckle_shader((200, 176, 70)))
    for s in (0.3, 0.52):
        for p in (0.95, 1.11):
            wheel(model, FR, s, p, 0.04, (90, 84, 60), w=0.02)
    motorcar(model, FR, -0.24, -0.74, (216, 164, 62), a=180)
    motorcar(model, FR, -0.62, -0.24, (112, 122, 180), a=-90, kind="estate")
    truck(model, FR, -0.32, -0.3, a=-67, cab=(226, 226, 220), load="flat")
    lorry = along(FR, -0.32, -0.3, -67)
    add_beam(model, lorry.world(0.05, 0, 0.05), lorry.world(0.05, 0, 0.23),
             0.025, (60, 56, 40))
    add_beam(model, lorry.world(0.05, 0, 0.23), lorry.world(0.18, 0.0, 0.26),
             0.03, (196, 164, 40))
    return model


SITES = {
    "Corn_Farm": Site("corn_farm", DIMS, corn_farm, PLOT, winter=True),
    "cotton_farm_w_fields": Site("cotton_farm_w_fields", DIMS, cotton_farm,
                                 PLOT, winter=True),
    "grain_farm_w_fields": Site("grain_farm_w_fields", DIMS, grain_farm, PLOT),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
