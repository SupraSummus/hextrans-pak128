"""3D models of the pak128 one-tile townhalls for the hex grid.

`02_CITYdesert` (red brick, a clock tower with a spire) and
`01_CITYrmax` (orange brick under a green gable, a white portico).  The
engine founds a 1x1 townhall facing any of the six hex sides and seeds
its road there (`stadt_t::check_bau_townhall`), so each gets a layout
per side (`Dims=1,1,6`, layouts 0..5 facing S, SE, N, NW, NE, SW like
the terminals), the entrance towards the road.

Each follows its original on the plot and with the measures of
`special_buildings/hex_landmarks`: `s` runs towards the lower right of
the picture, `p` towards the upper right, and the entrance is in its
left wall, `-p`.

    python3 -m special_buildings.townhalls.hex_small.scene
    python3 -m special_buildings.townhalls.hex_small.scene --preview out.png
    python3 -m tools.threed.square_diff \\
        special_buildings.townhalls.hex_small.scene -o diff.png
"""
from __future__ import annotations

import argparse
import math
from functools import partial
from pathlib import Path

from special_buildings.hex_landmarks.parts import (
    CORNERS, PLOT, Look, arches, broadleaf, gabled, lathe, on_wall, paved,
    spire)
from tools.threed.blocks import FACES
from tools.threed.building_kit import bake_seasons, preview
from tools.threed.props import (
    along, bench, fir, pitched, rect, ring_solid, shade, shrub)
from tools.threed.render import Model
from tools.threed.sights import steps
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_roof, add_spheroid)
from tools.threed.square_diff import View
from tools.threed.textures import masonry, roofing, sheeting
from tools.threed.way import edge_frame

TOWNHALLS_DIR = Path(__file__).resolve().parent.parent


def desert(model, fr: Frame, look: Look):
    """Red brick on a sandy court: a hall under slates, its right end a
    gable, a skirt roof round it between the storeys; the entrance in the
    foot of the tower, a veranda at the right end."""
    def fine(f, colour):
        return roofing(f, colour, course=0.035, tab=0.045)

    brick, trim = (206, 136, 100), (214, 180, 142)
    slates, copper = look.roof((172, 165, 145)), look.roof((96, 124, 136))
    dark, timber = (64, 56, 62), (150, 98, 66)
    paved(model, fr, look, (236, 200, 164), PLOT, setts=0.05, grain=0.08)
    coat = masonry(fr, brick, vary=0.12)
    s0, s1, p0, p1, eave, ridge = -0.5, 0.42, -0.28, 0.32, 0.67, 1.06
    pitched(model, fr, s0, s1, p0, p1, eave, ridge, coat, slates,
            wall_colour=brick, hip=0.3, tiles=fine)
    pitched(model, fr, 0.0, s1, p0, p1, eave, ridge, coat, slates,
            wall_colour=brick, tiles=fine)
    add_block(model, fr, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01, 0.0,
              0.05, trim)
    add_block(model, fr, s0 - 0.012, s1 + 0.012, p0 - 0.012, p1 + 0.012,
              eave - 0.025, eave, trim)
    for side, wall, at in (("p", p0, (-0.4, -0.18, 0.3)),
                           ("back p", p1, (-0.38, -0.14, 0.1, 0.3)),
                           ("s", s1, (-0.18, -0.07, 0.02, 0.11, 0.22)),
                           ("back s", s0, (-0.16, 0.02, 0.2))):
        for z0, z1 in ((0.07, 0.29), (0.43, 0.62)):
            on_wall(model, fr, side, wall, at, 0.085, z0, z1, timber)
            on_wall(model, fr, side, wall, at, 0.055, z0, z1 - 0.02, dark,
                    0.012)
    on_wall(model, fr, "s", s1, (0.02,), 0.08, 0.74, 0.87, dark, 0.012)

    # The skirt, the same slope out of each wall.
    c, half = ((s0 + s1) / 2, (p0 + p1) / 2), ((s1 - s0) / 2, (p1 - p0) / 2)
    for turn in range(4):
        f = along(fr, *c, 90 * turn)
        out, wide = half[turn % 2], half[1 - turn % 2]
        add_face(model, [f.world(out + 0.07, -wide - 0.07, 0.34),
                         f.world(out + 0.07, wide + 0.07, 0.34),
                         f.world(out, wide, 0.4), f.world(out, -wide, 0.4)],
                 slates, outward=f.world(0, 0, 0),
                 shader=fine(along(f, 0, 0, 90), look.roof((200, 172, 140))))
        add_block(model, f, out, out + 0.07, -wide - 0.07, wide + 0.07, 0.32,
                  0.34, trim)

    # The tower.
    s, p, w, top = 0.05, -0.34, 0.125, 1.0
    add_block(model, fr, s - w, s + w, p - w, p + w, 0.0, top, brick,
              side_shader=coat)
    for a, b in CORNERS:
        add_block(model, fr, s + a * w - 0.015, s + a * w + 0.015,
                  p + b * w - 0.015, p + b * w + 0.015, 0.0, top, timber)
    for side, wall, at in (("p", p - w, s), ("s", s + w, p), ("back s", s - w,
                                                              p)):
        if side == "p":
            on_wall(model, fr, side, wall, (at,), 0.09, 0.48, 0.71, timber)
            on_wall(model, fr, side, wall, (at,), 0.05, 0.49, 0.69, dark,
                    0.012)
        f = along(fr, s, p, {"p": -90, "s": 0, "back s": 180}[side])
        for r, off, colour in ((0.06, 0.004, timber), (0.045, 0.008,
                                                       (226, 214, 190))):
            disc(model, f, w + off, 0.82, r, colour)
    a, b = w + 0.04, 0.06
    ring_solid(model, fr, rect(s - a, s + a, p - a, p + a), top,
               rect(s - b, s + b, p - b, p + b), top + 0.08, slates)
    add_block(model, fr, s - 0.055, s + 0.055, p - 0.055, p + 0.055,
              top + 0.06, top + 0.2, dark)
    for a, b in CORNERS:
        add_block(model, fr, s + a * 0.055 - 0.012, s + a * 0.055 + 0.012,
                  p + b * 0.055 - 0.012, p + b * 0.055 + 0.012, top + 0.06,
                  top + 0.2, timber)
    spire(model, along(fr, s, p, 45), 0.0, 0.0, top + 0.2, 0.075, 0.27, slates)
    add_frustum(model, fr, s, p, 0.008, 0.004, top + 0.44, top + 0.59, timber,
                n=4)

    # The porch at its foot, and the veranda.
    f = along(fr, s, p - w, -90)
    pitched(model, f, 0.0, 0.09, -0.13, 0.13, 0.25, 0.34, coat, slates,
            wall_colour=brick, over=0.02)
    on_wall(model, f, "s", 0.09, (0.0,), 0.13, 0.04, 0.24, dark)
    steps(model, f, 0.09, 0.15, -0.12, 0.12, 0.04, trim)
    for q in (-0.12, 0.12):
        add_block(model, f, 0.09, 0.12, q - 0.014, q + 0.014, 0.0, 0.25,
                  timber)
    v0, v1 = -0.05, 0.28
    add_block(model, fr, s1, 0.56, v0, v1, 0.0, 0.06, shade(trim, 0.8))
    steps(model, fr, 0.56, 0.61, v0, v1, 0.06, shade(trim, 0.7))
    on_wall(model, fr, "s", s1, ((v0 + v1) / 2,), 0.26, 0.06, 0.3, dark, 0.014)
    for q in (v0 + 0.01, v1 - 0.01):
        add_block(model, fr, 0.54, 0.56, q - 0.01, q + 0.01, 0.06, 0.31,
                  timber)
    f = along(fr, 0.0, 0.0, 90)
    add_roof(model, f, v0 - 0.03, v1 + 0.03, -0.6, -s1, 0.31, 0.42, 0.015,
             copper, shader=fine(f, copper))

    leaf = look.lawn((196, 176, 66))
    broadleaf(model, fr, 0.49, 0.5, 0.5, 0.15, look, (196, 176, 66))
    shrub(model, fr, -0.52, -0.48, 0.09, colour=leaf)
    for s, p, h in ((-0.3, -0.52, 0.19), (0.32, -0.42, 0.2),
                    (0.5, -0.53, 0.13), (-0.52, 0.5, 0.2)):
        fir(model, fr, s, p, h, r=0.4 * h, colour=shade(leaf, 0.85))
    shrub(model, fr, 0.27, -0.55, 0.05, colour=leaf)
    shrub(model, fr, 0.55, -0.33, 0.05, colour=leaf)


def disc(model, f: Frame, s, z, r, colour):
    """A round plate standing at `s` of `f`, a clock."""
    ring = [f.world(s, r * math.cos(k * math.pi / 5),
                    z + r * math.sin(k * math.pi / 5)) for k in range(10)]
    for k in range(1, 9, 2):
        add_face(model, [ring[0], ring[k], ring[k + 1],
                         ring[min(k + 2, 9)]], colour,
                 outward=f.world(s - 1, 0, z))


def rmax(model, fr: Frame, look: Look):
    """Orange brick under one green gable, a white portico over the red
    door, topiary on the lawn, cobbles and a red bench down the side."""
    brick, white, green = (232, 142, 48), (244, 244, 236), look.roof(
        (88, 130, 98))
    glass, red = (96, 116, 142), (186, 24, 24)
    paved(model, fr, look, (150, 152, 138), PLOT, zones=[
        (-0.52, -0.14, -0.6, -0.39, (126, 158, 64)),
        (0.2, 0.5, -0.6, -0.39, (126, 158, 64))], setts=0.045, grain=0.4)
    s0, s1, p0, p1, eave, ridge = -0.43, 0.46, -0.39, 0.55, 0.72, 0.96
    add_block(model, fr, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01, 0.0,
              0.05, (176, 176, 170))
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.64, brick,
              side_shader=masonry(fr, brick, vary=0.35))
    dentils = sheeting(fr, white, pitch=0.035, depth=0.12)
    gabled(model, fr, s0 - 0.012, s1 + 0.012, p0 - 0.012, p1 + 0.012, eave,
           ridge, white, green, ridge_on="p", coat=dentils, z0=0.64,
           over=0.012, tiles=lambda f, c: roofing(f, c, course=0.035,
                                                  tab=0.04))

    def lights(side, wall, at, w, rows, leaves=2):
        for z0, z1 in rows:
            on_wall(model, fr, side, wall, at, w, z0, z1, white)
            leaf = (w - 0.02) / leaves
            for z2, z3 in ((z0 + 0.02, (z0 + z1) / 2 - 0.008),
                           ((z0 + z1) / 2 + 0.008, z1 - 0.02)):
                on_wall(model, fr, side, wall,
                        [a + (k - (leaves - 1) / 2) * leaf for a in at
                         for k in range(leaves)], leaf - 0.018, z2, z3, glass,
                        0.012)
    rows, cellar = ((0.18, 0.36), (0.4, 0.58)), (0.05, 0.13)
    for side, wall, at, w in (("s", s1, (-0.22, 0.1, 0.42), 0.16),
                              ("back s", s0, (-0.22, 0.1, 0.42), 0.16),
                              ("back p", p1, (-0.28, 0.02, 0.32), 0.16),
                              ("p", p0, (-0.32, 0.35), 0.1)):
        lights(side, wall, at, w, rows, 1 if side == "p" else 2)
        on_wall(model, fr, side, wall, at, w * 0.6, *cellar, shade(glass, 0.8))
    lights("p", p0, (0.03,), 0.1, ((0.44, 0.58),), 1)
    arches(model, fr, "p", p0, (0.03,), 0.12, 0.39, red, white)

    # The portico: steps between two pedestals, a column on each.
    a, b = -0.13, 0.19
    steps(model, along(fr, 0.03, p0, -90), 0.0, 0.225, a, b - 0.06, 0.13,
          white, n=5)
    for s in (a, b):
        add_block(model, fr, s - 0.045, s + 0.045, -0.61, p0, 0.0, 0.13, white)
        add_frustum(model, fr, s, -0.5, 0.036, 0.032, 0.13, 0.6, white, n=10)
        add_block(model, fr, s - 0.03, s + 0.03, -0.42, p0, 0.13, 0.6, white)
    f = along(fr, (a + b) / 2, p0, -90)
    pitched(model, f, 0.0, 0.15, -0.2, 0.2, 0.67, 0.79, dentils,
            shade(white, 0.95), z0=0.59, wall_colour=white, over=0.015)

    leaf = look.lawn((24, 124, 20))
    for s in (-0.31, 0.34):
        for z, r in ((0.11, 0.06), (0.21, 0.045)):
            add_spheroid(model, fr, s, -0.5, z, r, leaf, rings=6, n=10)
        lathe(model, fr, s, -0.5, [(0.0, 0.012, (150, 90, 40)),
                                   (0.2, 0.012, (150, 90, 40))], n=5)
    add_block(model, fr, 0.5, 0.57, -0.24, 0.06, 0.0, 0.08, red,
              side_shader=masonry(fr, red, vary=0.4, joint=0.6))
    bench(model, along(fr, 0.52, 0.32), 0.0, 0.0, colour=red)


TOWNHALLS = {           # name: the .dat, the seasons, the model
    "02_CITYdesert": ("desert-townhall.dat", 1, desert),
    "01_CITYrmax": ("rmax-townhall.dat", 2, rmax),
}


def model_of(name, face, snow=False) -> Model:
    model = Model()
    TOWNHALLS[name][2](model, along(edge_frame(face), 0.0, 0.0, 90),
                       Look(snow))
    return model


def square_views():
    """What `tools.threed.square_diff` compares: the model's SE, turned so
    that the entrance is in the left wall."""
    for name, (dat, _, _) in TOWNHALLS.items():
        yield View(f"special_buildings/townhalls/{dat}/{name}",
                   partial(model_of, name, "SE"), -60.0, 2 * PLOT)


def bake_pakset() -> None:
    for name, (dat, seasons, _) in TOWNHALLS.items():
        bake_seasons(TOWNHALLS_DIR / dat, name,
                     [[model_of(name, face, snow) for face in FACES]
                      for snow in (False, True)[:seasons]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write every layout on grass here instead of baking")
    a = ap.parse_args()
    if a.preview:
        preview([model_of(name, face) for name in TOWNHALLS
                 for face in FACES], (1, 1), a.preview, cols=len(FACES))
    else:
        bake_pakset()
