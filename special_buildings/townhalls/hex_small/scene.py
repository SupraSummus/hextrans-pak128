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

from tools.threed.laid import PX
from tools.threed.props import along
from tools.threed.sites import Site, main, one_tile
from tools.threed.solids import (
    Frame, add_face)
from tools.threed.words import built

TOWNHALLS_DIR = Path(__file__).resolve().parent.parent


def desert(model, fr: Frame):
    """Red brick on a sandy court: a hall under slates, its right end a
    gable, a skirt roof round it between the storeys; the entrance in the
    foot of the tower, a veranda at the right end."""
    brick = dict(brick=dict(paint="mortar", share=0.12),
                 corners=dict(wide=1.5, paint="timber"))
    sash = dict(paint="dark", rim="timber", panes=2, posts="frame")
    slates = dict(laid="slates")
    built(
        model, fr, facing="left", ground="sand", paints=dict(
            sand=(222, 184, 150), wall=(178, 108, 78), mortar=(134, 74, 54),
            trim=(140, 104, 82), stairs=(150, 120, 100), floor=(96, 76, 66),
            roof=(158, 154, 134), cap=(170, 156, 134), skirt=(166, 142, 118),
            copper=(84, 110, 122), timber=(100, 56, 40),
            frame=(186, 122, 88), dark=(46, 36, 42),
            leaf=(166, 158, 84), fir=(141, 134, 71)),
        ground_floor=dict(
            at=[-2, -1], wide=48, deep=31, high=22, plinth=3, **brick,
            stripe=dict(low=-3, high=0, paint="trim"),
            windows=sash | dict(front=[5, 16, 41], back=4, left=3, right=[4],
                                wide=4, low=3, high=14),
            door=dict(right=[17], wide=17, high=17, paint="dark"),
            roof=slates | dict(kind="hip", slope=[[6, 4]], eaves=4,
                               paint="skirt")),
        upper_floor=dict(
            at=[-2, -1], wide=48, deep=31, foot=22, high=24, **brick,
            windows=sash | dict(front=[5, 16, 41], back=4, left=3, wide=4,
                                low=5, high=16),
            stripe=dict(low=22, high=24, paint="trim"),
            windows_arcade=dict(right=6, wide=3.5, low=5, high=19,
                                paint="dark", rim="timber"),
            windows_attic=dict(right=1, wide=4, low=29, high=37, arch=True,
                               paint="dark", rim="timber"),
            roof=slates | dict(kind="hip", gables=["right"], high=24,
                               eaves=2)),
        tower=dict(
            at=[2, 17], wide=10, deep=10, high=66, **brick,
            windows=sash | dict(front=1, wide=4, low=30, high=43),
            roof=dict(kind="hip", slope=[[3, 7]], eaves=1.5,
                      paint="cap")),
        lantern=dict(
            at=[2, 17], wide=5.5, deep=5.5, foot=71, high=10,
            paint="timber",
            windows=dict(all=1, wide=3, low=2, high=9, paint="dark"),
            roof=slates | dict(kind="hip", high=15, eaves=0.5, paint="cap")),
        post=dict(at=[2, 17], wide=0.8, foot=94, high=8, paint="timber"),
        entrance=dict(
            at=[2, 25.5], wide=17, deep=7, high=16, **brick,
            door=dict(front=1, wide=12, high=15, arch=True, deep=2,
                      paint="dark"),
            roof=slates | dict(along="deep", high=9, eaves=1.5,
                               paint="skirt")),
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
    f = along(fr, 2 * PX, -17 * PX)
    for side in (-90, 0, 180):
        for r, off, colour in ((0.06, 0.004, (122, 76, 54)),
                               (0.045, 0.008, (226, 214, 190))):
            disc(model, along(f, 0, 0, side), 0.097 + off, 0.9, r, colour)


def disc(model, f: Frame, s, z, r, colour):
    """A round plate standing at `s` of `f`, a clock."""
    ring = [f.world(s, r * math.cos(k * math.pi / 5),
                    z + r * math.sin(k * math.pi / 5)) for k in range(10)]
    for a, b in zip(ring[1:], ring[2:]):
        add_face(model, [ring[0], a, b], colour, outward=f.world(s - 1, 0, z))


def rmax(model, fr: Frame):
    """Orange brick under one green gable, a white portico over the red
    door, topiary on the lawn, cobbles and a red bench down the side."""
    brick = dict(brick=dict(paint="mortar", share=0.12))
    sash = dict(wide=7, paint="glass", rim="white", panes=2)
    # The blocks under a white cornice, or under the gable of the portico.
    dentils = dict(wide=1, paint="shadow")
    built(
        model, fr, facing="left", ground="cobbles", paints=dict(
            wall=(215, 131, 44), mortar=(176, 104, 40), roof=(66, 104, 80),
            white=(198, 198, 190), shadow=(158, 158, 152), door=(150, 20, 20),
            cellar=(76, 92, 113), plinth=(150, 150, 144), leaf=(24, 124, 20),
            red=(165, 20, 20)),
        lawn=dict(at=[[-17, 25.5], [18, 25.5]], wide=17, deep=11,
                  paint=(126, 158, 64)),
        hall=brick | dict(
            at=[0.8, -4.1], wide=46, deep=48.5, high=46, storeys=2, storey=14,
            plinth=11.5, stripe=dict(low=-12, high=-9, floors="ground",
                                     paint="plinth"),
            windows=sash | dict(sides=3, back=3, low=1, high=10.5),
            windows_front=sash | dict(front=[5.7, 40.3], wide=4, panes=1,
                                      low=1, high=10.5),
            windows_door=sash | dict(front=[23.7], wide=4, panes=1, low=3,
                                     high=10.5, floors="top"),
            windows_cellar=dict(sides=3, back=3, front=[5.7, 40.3], wide=5,
                                low=-8, high=-3, floors="ground",
                                paint="cellar"),
            door=dict(front=[23.7], wide=5, low=-4, high=13, arch=True,
                      paint="door", rim="white"),
            stripe_frieze=dict(low=15.5, floors="top", paint="white"),
            windows_dentils=dentils | dict(all=20, low=16, high=18,
                                           floors="top"),
            gable=dict(paint="white"),
            roof=dict(along="deep", high=15)),
        steps=dict(at=[0, 26], wide=12, deep=11, high=8, paint="white"),
        block=dict(at=[[-6.7, 25.8], [9.8, 25.8]], wide=4.6, deep=11.4, high=8,
                   paint="white"),
        turned=dict(at=[[-6.7, 25.8], [9.8, 25.8]], foot=8,
                    profile=[[3.7, 0], [3.3, 34]], paint="white"),
        post=dict(at=[[-6.7, 21], [9.8, 21]], foot=8, wide=3, high=34,
                  paint="white"),
        portico=dict(
            at=[1.5, 24], wide=20.6, deep=8, foot=42, high=5, paint="white",
            windows=dentils | dict(front=9, low=2, high=4),
            roof=dict(along="deep", high=8, eaves=0.8, paint="white")),
        ball=dict(at=[[-16, 25.8], [17.5, 25.8]], foot=3.5, wide=6,
                  paint="leaf"),
        ball_top=dict(at=[[-16, 25.8], [17.5, 25.8]], foot=11, wide=4.6,
                      paint="leaf"),
        post_tree=dict(at=[[-16, 25.8], [17.5, 25.8]], wide=1, high=11,
                       paint="wood"),
        wall=dict(kind="block", at=[27.6, 4.6], wide=3.6, deep=15.5, high=5,
                  laid="bricks", paint="red"),
        bench=dict(at=[27, -16.5], wide=8.3, facing="right", paint="red"))


SITES = {name: Site(stem, (1, 1), one_tile(draw), winter=winter)
         for name, stem, draw, winter in (
             ("02_CITYdesert", "desert-townhall", desert, False),
             ("01_CITYrmax", "rmax-townhall", rmax, True))}


if __name__ == "__main__":
    main(SITES, TOWNHALLS_DIR)
