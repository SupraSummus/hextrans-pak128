"""3D models of the pak128 parking extensions for the hex grid.

A parking is a stop like `hex_stops`, with bays along both sides of the
road, pak128's cars of the era in some of them and a P at either end.
The three share `parking.dat`.

    python3 -m infrastructure.road_stops.hex_parking.scene
    python3 -m infrastructure.road_stops.hex_parking.scene --preview out.png
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from infrastructure.road_stops.hex_stops.parts import IN, sides
from infrastructure.road_stops.hex_terminals.scene import junction_preview
from tools.threed import through_stop
from tools.threed.plot import PLOT, box, limb, plate
from tools.threed.props import motorcar
from tools.threed.render import LIT
from tools.threed.solids import add_block
from tools.threed.special_colours import PLAYER
from tools.threed.textures import yard
from tools.threed.through_stop import Stop, slab, spaced

STOPS_DIR = Path(__file__).resolve().parent.parent
TAR, LINE = (84, 86, 88), PLAYER[0][5]
STEEL, BLUE, WHITE = (176, 176, 176), (0, 0, 246), (248, 248, 250)


def parking(under, house, over, fr, reach, look, *, near, far):
    """`near` and `far` are the cars from the P on, `(kind, way it
    faces along the road, colour, colour of the roof)`, or None for an
    empty bay."""
    for model, (f, r), cars in zip((over, under), sides(fr, reach),
                                   (near, far)):
        slab(under, f, r, IN, PLOT, 0.006, TAR,
             top_shader=yard(f, TAR, blotch=0.12, grain=0.1))
        bays = spaced(r, 0.41)
        half = (r.p1 - r.p0) / len(bays) / 2
        lines = [((IN, r.p0), (IN, r.p1)), ((PLOT, r.p0), (PLOT, r.p1))]
        lines += [((IN, p), (PLOT, p)) for p in
                  [r.p0, *(b + half for b in bays)]]
        for a, b in lines:
            limb(under, f, [(*a, 0.007), (*b, 0.007)], 0.016, LINE)
        for p, car in zip(bays, cars):
            if car:
                kind, way, *colours = car
                motorcar(model, f, (IN + PLOT) / 2, p, colours[0],
                         a=90 * way, kind=kind, hood=colours[-1])
        sign(model, f, r.p0 + 0.08)


def sign(model, f, p):
    """The P, to who comes from that end."""
    s, z = 0.6, 0.4
    add_block(model, f, s - 0.012, s + 0.012, p - 0.012, p + 0.012, 0.0, 0.53,
              STEEL)
    add_block(model, f, s - 0.06, s + 0.06, p - 0.022, p - 0.012, z, z + 0.12,
              (132, 132, 134))
    face = p - 0.022
    plate(model, f, "p", face, box(s - 0.06, s + 0.06, z, z + 0.12), BLUE,
          material=LIT)
    for t0, t1, z0, z1 in ((-0.03, -0.01, 0.02, 0.1), (-0.01, 0.03, 0.08, 0.1),
                           (0.012, 0.03, 0.06, 0.08), (-0.01, 0.03, 0.04, 0.06)):
        plate(model, f, "p", face, box(s + t0, s + t1, z + z0, z + z1), WHITE,
              off=0.009, material=LIT)


DUCK = (206, 200, 150), (214, 166, 54)
LAVENDER = (140, 138, 146), (176, 168, 194)
ERAS = [
    dict(near=(None, ("old", 1, (226, 144, 20), (52, 54, 58)), None),
         far=(("old", 1, *DUCK), None,
              ("old", 1, (42, 122, 58), (84, 86, 86)))),
    dict(near=(("saloon", -1, (48, 160, 240), (48, 50, 92)), None,
               ("old", -1, *DUCK)),
         far=(("saloon", 1, (20, 82, 214)), None, ("estate", 1, *LAVENDER))),
    dict(near=(("saloon", -1, (224, 208, 10)), ("saloon", -1, (216, 190, 158)),
               ("saloon", -1, (92, 130, 196))),
         far=(("estate", 1, (198, 212, 218)), ("saloon", 1, (204, 14, 24)),
              ("saloon", 1, (108, 146, 58)))),
]
STOPS = [Stop(f"parking_(catchemnt_area_ext){k}", "parking",
              partial(parking, **era), png=f"parking{k}")
         for k, era in enumerate(ERAS, 1)]
square_views = partial(through_stop.square_views, "infrastructure/road_stops",
                       STOPS)
bake_pakset = partial(through_stop.bake, STOPS_DIR, STOPS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write the parkings on the legs of junctions, side "
                         "by side, instead of baking")
    a = ap.parse_args()
    if a.preview:
        junction_preview([through_stop.straight(st) for st in STOPS],
                         a.preview)
    else:
        bake_pakset()
