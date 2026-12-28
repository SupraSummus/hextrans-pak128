"""3D models of the pak128 one-tile townhalls for the hex grid.

`02_CITYdesert` (red brick, a clock tower with a spire) and
`01_CITYrmax` (orange brick under a green gable, a white portico).  The
engine founds a 1x1 townhall facing any of the six hex sides and seeds
its road there (`stadt_t::check_bau_townhall`), so each gets a layout
per side (`Dims=1,1,6`, layouts 0..5 facing S, SE, N, NW, NE, SW like
the terminals), the entrance towards the road.

Each follows its original on the plot of `tools/threed/plot.py`, the
entrance in the left wall of the picture, `-p`.

    python3 -m special_buildings.townhalls.hex_small.scene
    python3 -m special_buildings.townhalls.hex_small.scene --preview out.png
    python3 -m tools.threed.square_diff \\
        special_buildings.townhalls.hex_small.scene -o diff.png
"""
from __future__ import annotations

import math
from pathlib import Path

from tools.threed.laid import bricks, slates, stones
from tools.threed.plot import (
    arches, gabled, lathe, on_wall, paved)
from tools.threed.props import (
    along, bench, pitched, shade)
from tools.threed.sights import steps
from tools.threed.sites import Site, main, one_tile
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_spheroid)
from tools.threed.special_colours import WINDOW
from tools.threed.textures import sheeting
from tools.threed.words import built

TOWNHALLS_DIR = Path(__file__).resolve().parent.parent


def desert(model, fr: Frame):
    """Red brick on a sandy court: a hall under slates, its right end a
    gable, a skirt roof round it between the storeys; the entrance in the
    foot of the tower, a veranda at the right end."""
    brick = dict(brick=dict(paint="mortar", share=0.12),
                 corners=dict(wide=1.5, paint="timber"))
    slates = dict(laid="slates")
    built(
        model, fr, facing="left", ground="sand", paints=dict(
            sand=(222, 184, 150), wall=(164, 94, 68), mortar=(126, 68, 50),
            trim=(140, 104, 82), stairs=(150, 120, 100), floor=(96, 76, 66),
            roof=(152, 154, 140), cap=(158, 160, 148), skirt=(150, 124, 106),
            copper=(84, 110, 122), timber=(100, 56, 40), dark=(46, 36, 42),
            leaf=(166, 158, 84), fir=(141, 134, 71)),
        ground_floor=dict(
            at=[-2, -1], wide=48, deep=31, high=22, plinth=3, **brick,
            stripe=dict(low=-3, high=0, paint="trim"),
            windows=dict(front=[5, 16, 41], back=4, left=3, wide=4, low=3,
                         high=14, paint="dark", rim="timber"),
            windows_right=dict(right=[4], wide=4, low=3, high=14,
                               paint="dark", rim="timber"),
            door=dict(right=[17], wide=17, high=17, paint="dark"),
            roof=slates | dict(kind="hip", slope=[[6, 4]], eaves=4,
                               paint="skirt")),
        upper_floor=dict(
            at=[-2, -1], wide=48, deep=31, foot=22, high=21, **brick,
            windows=dict(front=[5, 16, 41], back=4, left=3, wide=4,
                         low=5, high=16, paint="dark", rim="timber"),
            stripe=dict(low=19, high=21, paint="trim"),
            windows_arcade=dict(right=6, wide=3.5, low=4, high=17,
                                paint="dark", rim="timber"),
            windows_attic=dict(right=1, wide=4, low=26, high=34, arch=True,
                               paint="dark", rim="timber"),
            roof=slates | dict(kind="hip", gables=["right"], high=24,
                               eaves=2)),
        tower=dict(
            at=[2.5, 17], wide=11, deep=11, high=60, **brick,
            windows=dict(front=1, wide=4, low=30, high=43, paint="dark",
                         rim="timber"),
            roof=dict(kind="hip", slope=[[4.5, 8]], eaves=1, paint="cap")),
        lantern=dict(
            at=[2.5, 17], wide=5.5, deep=5.5, foot=66, high=12,
            paint="timber",
            windows=dict(all=1, wide=3, low=2, high=9, paint="dark"),
            roof=slates | dict(kind="hip", high=16, eaves=0.5)),
        post=dict(at=[2.5, 17], wide=0.8, foot=92, high=8, paint="timber"),
        entrance=dict(
            at=[2.5, 25], wide=15, deep=5, high=15, **brick,
            door=dict(front=1, wide=9, high=14, paint="dark"),
            roof=slates | dict(along="deep", high=7, eaves=1.5)),
        steps=dict(at=[2.5, 29.5], wide=12, deep=4, high=3, paint="stairs"),
        porch=dict(
            at=[26, -6], wide=7.5, deep=18, high=19, paint="timber",
            posts=2, roof=dict(kind="shed", side="right", high=7, eaves=2,
                               paint="copper")),
        slab=dict(at=[26, -6], wide=7.5, deep=18, high=5, paint="floor"),
        steps_side=dict(at=[30.5, -6], wide=3, deep=17, high=5, side="left",
                        paint="stairs"),
        tree=dict(at=[25, -25], high=34, wide=16, paint="leaf"),
        bush=dict(at=[[-27, 25], [14, 28], [28, 17]], high=8, paint="leaf"),
        fir=dict(at=[[-15, 27], [17, 22], [26, 27], [-27, -26]], high=12,
                 paint="fir"))
    f = along(fr, 0.05, -0.33)
    for side in (-90, 0, 180):
        for r, off, colour in ((0.06, 0.004, (122, 76, 54)),
                               (0.045, 0.008, (226, 214, 190))):
            disc(model, along(f, 0, 0, side), 0.107 + off, 0.81, r, colour)


def disc(model, f: Frame, s, z, r, colour):
    """A round plate standing at `s` of `f`, a clock."""
    ring = [f.world(s, r * math.cos(k * math.pi / 5),
                    z + r * math.sin(k * math.pi / 5)) for k in range(10)]
    for a, b in zip(ring[1:], ring[2:]):
        add_face(model, [ring[0], a, b], colour, outward=f.world(s - 1, 0, z))


def rmax(model, fr: Frame):
    """Orange brick under one green gable, a white portico over the red
    door, topiary on the lawn, cobbles and a red bench down the side."""
    brick, white, green = (232, 142, 48), (244, 244, 236), (66, 104, 80)
    red = (186, 24, 24)
    paved(model, fr, (150, 152, 138), zones=[
        (-0.52, -0.14, -0.6, -0.39, (126, 158, 64)),
        (0.2, 0.5, -0.6, -0.39, (126, 158, 64))], laid=stones)
    s0, s1, p0, p1, eave, ridge = -0.43, 0.46, -0.39, 0.55, 0.72, 0.96
    add_block(model, fr, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01, 0.0,
              0.05, (176, 176, 170))
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.64, brick,
              side_shader=bricks(fr, brick))
    dentils = sheeting(fr, white, pitch=0.035, depth=0.12)
    gabled(model, fr, s0 - 0.012, s1 + 0.012, p0 - 0.012, p1 + 0.012, eave,
           ridge, white, green, ridge_on="p", coat=dentils, z0=0.64,
           over=0.012, tiles=slates)

    def lights(side, wall, at, w, rows, leaves=2):
        for z0, z1 in rows:
            on_wall(model, fr, side, wall, at, w, z0, z1, white)
            leaf = (w - 0.02) / leaves
            for z2, z3 in ((z0 + 0.02, (z0 + z1) / 2 - 0.008),
                           ((z0 + z1) / 2 + 0.008, z1 - 0.02)):
                on_wall(model, fr, side, wall,
                        [a + (k - (leaves - 1) / 2) * leaf for a in at
                         for k in range(leaves)], leaf - 0.018, z2, z3,
                        WINDOW, 0.012)
    rows, cellar = ((0.18, 0.36), (0.4, 0.58)), (0.05, 0.13)
    for side, wall, at, w in (("s", s1, (-0.22, 0.1, 0.42), 0.16),
                              ("back s", s0, (-0.22, 0.1, 0.42), 0.16),
                              ("back p", p1, (-0.28, 0.02, 0.32), 0.16),
                              ("p", p0, (-0.32, 0.35), 0.1)):
        lights(side, wall, at, w, rows, 1 if side == "p" else 2)
        on_wall(model, fr, side, wall, at, w * 0.6, *cellar, (76, 92, 113))
    lights("p", p0, (0.03,), 0.1, ((0.44, 0.58),), 1)
    arches(model, fr, "p", p0, (0.03,), 0.12, 0.39, red, white)

    # The portico: steps between two pedestals, a column on each.
    a, b = -0.13, 0.19
    steps(model, along(fr, 0.03, p0, -90), 0.0, 0.225, a, b - 0.06, 0.13,
          white, n=5)
    for s in (a, b):
        add_block(model, fr, s - 0.045, s + 0.045, -0.61, p0, 0.0, 0.13, white)
        add_frustum(model, fr, s, -0.5, 0.036, 0.032, 0.13, 0.66, white, n=10)
        add_block(model, fr, s - 0.03, s + 0.03, -0.42, p0, 0.13, 0.66, white)
    f = along(fr, (a + b) / 2, p0, -90)
    pitched(model, f, 0.0, 0.15, -0.2, 0.2, 0.73, 0.86, dentils,
            shade(white, 0.95), z0=0.65, wall_colour=white, over=0.015)

    leaf = (24, 124, 20)
    for s in (-0.31, 0.34):
        for z, r in ((0.11, 0.06), (0.21, 0.045)):
            add_spheroid(model, fr, s, -0.5, z, r, leaf)
        lathe(model, fr, s, -0.5, [(0.0, 0.012, (150, 90, 40)),
                                   (0.2, 0.012, (150, 90, 40))], n=5)
    add_block(model, fr, 0.5, 0.57, -0.24, 0.06, 0.0, 0.08, red,
              side_shader=bricks(fr, red))
    bench(model, along(fr, 0.52, 0.32), 0.0, 0.0, colour=red)


SITES = {name: Site(stem, (1, 1), one_tile(draw), winter=winter)
         for name, stem, draw, winter in (
             ("02_CITYdesert", "desert-townhall", desert, False),
             ("01_CITYrmax", "rmax-townhall", rmax, True))}


if __name__ == "__main__":
    main(SITES, TOWNHALLS_DIR)
