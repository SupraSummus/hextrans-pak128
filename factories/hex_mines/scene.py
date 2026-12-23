"""3D models of the pak128 shaft coal mines for the hex grid.

Both are `Dims=2,2` and stand on the square plot of their original:
`s` runs towards the side the original turned to the lower left of the
screen, `p` towards the lower right.  Each is a lattice headframe over
its shaft with the sheaves on top, propped by struts, the yellow winding
house the ropes run down to, and a loading stage beside it.  The large
mine has two sheaves in a gallery, and its coal heap.  They bring a slab
of paving, not a plot: the engine's ground lies round it.

    python3 -m factories.hex_mines.scene
    python3 -m factories.hex_mines.scene --preview sheet.png
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.building_kit import add_beam, ground, wall_quad
from tools.threed.props import along, pitched, plot_of, rect, shade
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.solids import add_block, add_face, add_spheroid
from tools.threed.textures import masonry, render_coat, seams, weathered, yard

FACTORIES_DIR = Path(__file__).resolve().parent.parent
DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR = PLOT[0]

PALE = (232, 224, 206)      # sheaves and the edges of the decks
SPOKE_GAP = (58, 58, 52)
ROPE = (44, 44, 46)
PAVING = (134, 134, 132)
COAL = (54, 52, 50)
YELLOW = (240, 218, 146)
YELLOW_BRICK = masonry(FR, YELLOW, h=0.03, w=0.06, vary=0.16, joint=0.92)
TIMBER = (124, 70, 44)
STONE = (176, 180, 166)
SHEAVE_R = 0.37


# --- Ironwork -----------------------------------------------------------------

class Ironwork:
    """The lattices of one mine, painted `colour` over the darker patches
    the weather left.  Points are `(s, p, z)` of the plot."""

    def __init__(self, model: Model, colour):
        self.model, self.colour = model, colour
        self.coat = weathered(colour, shade(colour, 0.6), size=0.09, share=0.6)

    def beam(self, a, b, w=0.035, colour=None):
        """A beam between two `(s, p, z)`."""
        add_beam(self.model, FR.world(*a), FR.world(*b), w,
                 colour or self.colour,
                 side_shader=None if colour else self.coat)

    def ladder(self, foot, top, levels, *, w=0.024, cross=True):
        """Rungs and braces between two members, each `(a, b)` from the foot
        up: one face of a lattice."""
        (a0, a1), (b0, b1) = np.array(foot, float), np.array(top, float)
        for k in range(levels):
            t, u = k / levels, (k + 1) / levels
            lo0, lo1 = a0 + (b0 - a0) * t, a1 + (b1 - a1) * t
            hi0, hi1 = a0 + (b0 - a0) * u, a1 + (b1 - a1) * u
            self.beam(hi0, hi1, w)
            self.beam(lo0, hi1, w * 0.8)
            if cross:
                self.beam(lo1, hi0, w * 0.8)

    def lattice(self, s0, s1, p0, p1, z0, z1, levels, *, w=0.04):
        """An upright box of four posts, each face braced in `levels`."""
        ring = rect(s0, s1, p0, p1)
        for s, p in ring:
            self.beam((s, p, z0), (s, p, z1), w)
        for a, b in zip(ring, ring[1:] + ring[:1]):
            self.ladder(((*a, z0), (*b, z0)), ((*a, z1), (*b, z1)), levels)

    def deck_edge(self, s0, s1, p0, p1, z):
        """The pale edge of a platform round the frame, dark iron under it."""
        ring = rect(s0, s1, p0, p1)
        for a, b in zip(ring, ring[1:] + ring[:1]):
            self.beam((*a, z), (*b, z), 0.024, PALE)
            self.beam((*a, z - 0.03), (*b, z - 0.03), 0.034,
                      shade(self.colour, 0.7))

    def sheave(self, s, p, z, *, r=SHEAVE_R, half=0.1, n=28):
        """A winding wheel that turns about `s`: two spoked discs with the
        groove of the rope between them."""
        def at(ds, k, rr):
            a = 2 * math.pi * k / n
            return FR.world(s + ds, p + rr * math.cos(a), z + rr * math.sin(a))

        def worn(colour):
            return weathered(colour, shade(colour, 0.72), size=0.1, share=0.5)

        def band(ds0, r0, ds1, r1, colour, inside):
            """Facets from the circle `r0` at `ds0` to `r1` at `ds1`."""
            for k in range(n):
                add_face(self.model, [at(ds0, k, r0), at(ds0, k + 1, r0),
                                      at(ds1, k + 1, r1), at(ds1, k, r1)],
                         colour, outward=FR.world(s + inside, p, z),
                         shader=worn(colour))
        band(-half, r, -0.025, r, PALE, 0)
        band(-0.025, r * 0.93, 0.025, r * 0.93, SPOKE_GAP, 0)
        band(0.025, r, half, r, PALE, 0)
        for side in (-1, 1):
            face = side * half
            for ds, r0, r1, colour in ((face, 0.8, 1.0, PALE),
                                       (face, 0.4, 0.5, PALE),
                                       (face, 0.02, 0.12, PALE),
                                       (face * 0.7, 0.02, 0.82, SPOKE_GAP)):
                band(ds, r * r0, ds, r * r1, colour, ds - side)
            for k in range(0, n, 2):
                for r0, r1, w in ((0.48, 0.82, 0.02), (0.1, 0.42, 0.012)):
                    add_beam(self.model, at(face * 0.92, k * 0.75, r * r0),
                             at(face * 0.92, k * 0.75, r * r1), w, PALE)
        self.beam((s - 0.2, p, z), (s + 0.2, p, z), 0.05)

    def ropes(self, top, foot):
        for ds in (-0.04, 0.04):
            self.beam((top[0] + ds, *top[1:]), (foot[0] + ds, *foot[1:]), 0.013,
                      ROPE)

    def stage(self, s0, s1, p0, p1, low, high, *, slats=7):
        """A loading stage: posts and braces under an open roof of slats that
        climbs from `low` at `s1` to `high` at `s0`."""
        mid = (p0 + p1) / 2
        for p in (p0, mid, p1):
            self.beam((s1, p, 0), (s1, p, low), 0.05)
            self.beam((s0, p, 0), (s0, p, high), 0.04)
        for z in (low, low * 0.45):
            self.beam((s1, p0, z), (s1, p1, z), 0.036)
        self.beam((s1, p0, 0.02), (s1, p1, low), 0.024)
        self.beam((s1, mid, low), (s1, p1, 0.02), 0.024)
        for p in (p0, p1):
            self.beam((s1, p, low * 0.45), (s0, p, low * 0.45), 0.03)
            self.beam((s1, p, 0.02), (s0, p, low * 0.45), 0.024)
        for k in range(slats):
            p = p0 + (p1 - p0) * k / (slats - 1)
            self.beam((s1, p, low), (s0, p, high), 0.036)


# --- Houses -------------------------------------------------------------------

def sides(s0, s1, p0, p1, ns, np_):
    """The four walls of a block, each `(turn, lo, hi, at, n)`: in the
    plot's frame turned by `turn` degrees it lies at `s = at`, from `lo`
    to `hi` along `p`, `n` bays wide."""
    return ((0, p0, p1, s1, ns), (90, -s1, -s0, p1, np_),
            (180, -p1, -p0, -s0, ns), (270, s0, s1, -p0, np_))


def front(model, fr, s, p0, p1, storey, n, *, wide=(), glass=(150, 150, 158)):
    """The painted front of a winding house, two floors of `storey` each,
    on the wall that faces `+s` at `s`: brown plinth, belt and corners,
    and `n` arched windows a floor; the ones in `wide` broad on the ground
    floor."""
    def panel(q0, q1, z0, z1, off, colour):
        wall_quad(model, fr, (s, q0), (s, q1), z0, z1, off, colour, (-1, 0))
    for z0, z1 in ((0.0, 0.045), (storey - 0.035, storey + 0.005)):
        panel(p0, p1, z0, z1, 0.012, TIMBER)
    for q in (p0, p1 - 0.022):
        panel(q, q + 0.022, 0.0, 2 * storey, 0.012, TIMBER)
    pitch = (p1 - p0) / n
    for floor in (0, 1):
        z0 = floor * storey + 0.055
        z1 = z0 + 0.09
        for k in range(n):
            c = p0 + (k + 0.5) * pitch
            w = 0.05 if floor == 0 and k in wide else 0.026
            for rim, off, colour in ((0.02, 0.008, TIMBER),
                                     (0.0, 0.012, glass)):
                panel(c - w - rim, c + w + rim, z0 - rim, z1, off, colour)
                panel(c - w * 0.6 - rim, c + w * 0.6 + rim, z1, z1 + 0.02 + rim,
                      off, colour)


def winding_house(model, s0, s1, p0, p1, eave, ridge, roof, bays, **kw):
    """Two yellow floors under a hipped roof, its ridge along `s`, with
    `bays` windows across the sides that face `s` and `p`."""
    pitched(model, FR, s0, s1, p0, p1, eave, ridge, YELLOW_BRICK, roof,
            over=0.045, hip=(p1 - p0) / 2, wall_colour=YELLOW,
            tiles=lambda f, c: seams(f, c, pitch=0.1))
    for turn, lo, hi, at, n in sides(s0, s1, p0, p1, *bays):
        front(model, along(FR, 0, 0, turn), at, lo, hi, eave / 2, n, **kw)


def heap(model, s, p, r, h, colour, dark):
    add_spheroid(model, FR, s, p, 0.0, r, colour, rise=h / r, dome=True,
                 rings=6, n=20,
                 shader=weathered(colour, dark, size=0.05, share=0.5))


def paving(model, s0, s1, p0, p1, rails=()):
    ground(model, yard(FR, PAVING, blotch=0.24, grain=0.24, lines=rails), DIMS,
           [FR.world(s, p, 0)[:2] for s, p in rect(s0, s1, p0, p1)])


# --- The mines ----------------------------------------------------------------

def shaft_coal_mine():
    model = Model()
    iron = Ironwork(model, (100, 74, 62))
    paving(model, 0.52, 1.2, -1.25, 1.22, rails=[
        (s, -0.35, s, 1.2, 0.02, (112, 78, 66)) for s in (0.72, 0.82)])
    winding_house(model, 0.12, 1.05, -1.22, -0.4, 0.52, 0.76, (98, 96, 92),
                  (4, 4), glass=(206, 206, 212))
    heap(model, -0.33, 0.48, 0.6, 0.38, COAL, (28, 28, 30))

    # The stone house over the shaft, the headframe rising from its roof.
    s0, s1, p0, p1 = 0.05, 0.68, -0.03, 0.35
    add_block(model, FR, s0, s1, p0, p1, 0.0, 0.42, STONE,
              side_shader=render_coat(FR, STONE, stain=0.3),
              top_shader=speckle_shader((52, 56, 62)))
    for turn, lo, hi, at, n in sides(s0, s1, p0, p1, 2, 3):
        fr = along(FR, 0, 0, turn)
        for z in (0.03, 0.22):
            for k in range(n):
                a = lo + (hi - lo) * (k + 0.15) / n
                b = lo + (hi - lo) * (k + 0.85) / n
                for rim, off, colour in ((0.0, 0.006, (50, 54, 52)),
                                         (0.02, 0.01, STONE),
                                         (0.04, 0.014, (90, 98, 100))):
                    wall_quad(model, fr, (at, a + rim), (at, b - rim), z + rim,
                              z + 0.16 - rim, off, colour, (-1, 0))
    iron.deck_edge(s0 - 0.03, s1 + 0.03, p0 - 0.03, p1 + 0.03, 0.44)
    iron.lattice(0.08, 0.62, -0.03, 0.29, 0.42, 2.07, 5)
    for z in (1.09, 1.41, 1.73):
        iron.deck_edge(0.0, 0.68, -0.5, 0.35, z)
        for s in (0.02, 0.35, 0.66):
            iron.beam((s, -0.48, z - 0.04), (s, -0.03, z - 0.72), 0.045)
        iron.beam((0.02, -0.3, z - 0.02), (0.66, -0.3, z - 0.02), 0.03)

    # The gallery round the sheaves, its ends drawn in at the top.
    g = rect(-0.2, 0.68, -0.7, 0.55)
    top = [(s, p * 0.86 - 0.01, 2.42) for s, p in g]
    low = [(s, p * 0.9, 2.07) for s, p in g]
    waist = [(s, p, 2.24) for s, p in g]
    for ring in (top, low, waist):
        for a, b in zip(ring, ring[1:] + ring[:1]):
            iron.beam(a, b, 0.03)
    for k in range(4):
        j = (k + 1) % 4
        for a, b in ((low, waist), (waist, top)):
            a0, a1, b0, b1 = (np.array(v[i]) for v in (a, b) for i in (k, j))
            for t in np.linspace(0, 1, 5):
                q = a0 + (a1 - a0) * t
                iron.beam(q, b0 + (b1 - b0) * t, 0.026)
                if t < 1:
                    iron.beam(q, b0 + (b1 - b0) * (t + 0.25), 0.02)
    for p in (-0.4, -0.06, 0.28):
        iron.beam((-0.2, p, 2.07), (0.68, p, 2.07), 0.045)
    for s in (0.02, 0.34, 0.66):
        iron.beam((s, -0.6, 2.05), (s, 0.5, 2.05), 0.04)
        iron.beam((s, -0.45, 2.05), (s, -0.03, 1.7), 0.05)
    iron.lattice(0.0, 0.34, -0.3, 0.14, 2.07, 2.94, 4)
    for s in (0.36, 0.62):
        for p in (-0.24, 0.12):
            iron.beam((s, p, 2.07), (s, -0.06, 2.4), 0.04)
    iron.sheave(0.49, -0.06, 2.38)
    iron.sheave(0.17, -0.06, 2.96)
    iron.ropes((0.49, -0.42, 2.38), (0.62, -0.8, 0.74))
    iron.ropes((0.17, -0.42, 2.96), (0.4, -0.8, 0.74))

    # Two raking struts take the pull of the ropes.
    feet, heads = ((0.77, 1.2, 0), (-0.07, 1.2, 0)), ((0.68, 0.33, 1.73),
                                                      (0.0, 0.33, 1.73))
    for a, b in zip(feet, heads):
        iron.beam(a, b, 0.05)
    iron.beam(*feet, 0.045)
    iron.ladder(feet, heads, 6, w=0.036, cross=False)

    iron.stage(0.68, 1.13, -0.4, 0.29, 0.7, 0.96)
    # A buffer at the end of the rails.
    for s in (0.7, 0.84):
        iron.beam((s, 0.98, 0), (s, 0.98, 0.15), 0.024)
    iron.beam((0.7, 0.98, 0.15), (0.84, 0.98, 0.15), 0.024)
    return model


def shaft_coal_mine_small():
    model = Model()
    iron = Ironwork(model, (158, 108, 92))
    paving(model, -0.22, 0.87, -0.64, 1.07)
    blue = (104, 128, 164)
    winding_house(model, 0.0, 0.79, 0.57, 1.0, 0.47, 0.63, blue, (3, 4),
                  wide=(2,))
    # The lower range beside it, flat behind a blue cornice.
    add_block(model, FR, 0.38, 0.77, -0.02, 0.57, 0.0, 0.42, YELLOW,
              side_shader=YELLOW_BRICK,
              top_shader=speckle_shader((58, 58, 56)))
    front(model, FR, 0.77, -0.02, 0.57, 0.21, 3)
    front(model, along(FR, 0, 0, 270), 0.02, 0.38, 0.77, 0.21, 2)
    add_block(model, FR, 0.75, 0.8, -0.04, 0.57, 0.42, 0.45, (150, 178, 220))
    add_block(model, FR, 0.79, 0.81, -0.1, -0.02, 0.0, 0.42, TIMBER)

    # The headframe: five decks, a narrower shaft above, one sheave.
    iron.lattice(-0.27, 0.27, -0.36, 0.15, 0.0, 1.78, 5)
    for k in range(5):
        iron.deck_edge(-0.34, 0.34, -0.41, 0.21, 0.41 + 0.334 * k)
    iron.lattice(-0.17, 0.17, -0.32, 0.12, 1.6, 2.86, 6)
    iron.sheave(0.0, -0.1, 2.82)
    iron.ropes((-0.06, 0.26, 2.82), (0.3, 0.8, 0.62))
    iron.ropes((0.06, 0.26, 2.82), (0.5, 0.8, 0.62))

    for lean in (1.3, 0.98):
        k = lean / 1.3
        feet = ((0.3 + 0.61 * k, -0.41 - 0.38 * k, 0),
                (-0.12 + 0.6 * k, -0.41 - 0.43 * k, 0))
        heads = ((0.3, -0.41, lean), (-0.3, -0.41, lean))
        for a, b in zip(feet, heads):
            iron.beam(a, b, 0.055)
        iron.beam(*feet, 0.04)
        iron.ladder(feet, heads, 4, w=0.034, cross=False)
    iron.stage(0.34, 0.74, -0.58, -0.05, 0.46, 0.62, slats=5)
    heap(model, 0.44, -0.3, 0.24, 0.36, (132, 128, 120), (70, 68, 64))
    # The bank on the far side, where the tubs come out.
    for s in (-0.34, -0.05):
        iron.beam((s, 0.6, 0), (s, 0.6, 0.74), 0.045)
        iron.beam((s, 0.6, 0.4), (s, 0.2, 0.74), 0.03)
    for s in np.linspace(-0.36, -0.03, 5):
        iron.beam((s, 0.15, 0.78), (s, 0.62, 0.74), 0.045)
    iron.beam((-0.36, 0.6, 0.72), (-0.03, 0.6, 0.72), 0.04)
    return model


SITES = {
    "shaft_coal_mine": Site("shaft_coal_mine", DIMS, shaft_coal_mine, PLOT),
    "shaft_coal_mine_small": Site("shaft_coal_mine_small", DIMS,
                                  shaft_coal_mine_small, PLOT),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
