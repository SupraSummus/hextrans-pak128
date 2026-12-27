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

from pathlib import Path

import numpy as np

from factories.hex_farms import corn
from factories.hex_farms.parts import (
    ACROSS, DARK, DIMS, FR, HP, HS, PLOT, WHITE, barn_door, panes)
from tools.threed.building_kit import add_beam, ground, wall_quad
from tools.threed.hex_synth import hash_noise01
from tools.threed.laid import tiles
from tools.threed.panes import SomeLit
from tools.threed.props import (
    along, motorcar, pitched, shrub, tractor, truck, wheel)
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.solids import Frame, add_block, add_face, add_frustum
from tools.threed.square_diff import sides
from tools.threed.textures import (
    flowers, masonry, render_coat, seams, sheeting, weathered, yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent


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
    shader.winter = shader      # the snow leaves them brown
    return shader


def gable_end(model, fr: Frame, s, p0, p1, eave, ridge, shader):
    """Another skin on the gable wall that faces `+s` at `s`."""
    inside = fr.world(s - 1, (p0 + p1) / 2, eave)
    for pts in (((p0, 0), (p1, 0), (p1, eave), (p0, eave)),
                ((p0, eave), (p1, eave), ((p0 + p1) / 2, ridge))):
        add_face(model, [fr.world(s + 0.006, p, z) for p, z in pts],
                 (0, 0, 0), outward=inside, shader=shader)


# --- Cotton farm --------------------------------------------------------------

BRICK = (246, 140, 122)
TIN, TIN_STAIN = (118, 120, 120), (128, 86, 84)
DOORS = (142, 110, 92)


def tin_roof(fr, colour):
    return weathered(colour, TIN_STAIN, size=0.09, share=0.34)


def cotton_farm():
    model = Model()
    ground(model, (FR, HS, HP), ruts(FR, [
        (0.52, 0.02, 0.62, 0.46), (0.74, 0.02, 0.84, 0.46),
        (0.62, 0.46, 1.2, 0.5), (0.0, 0.44, 1.2, 0.44), (0.0, 0.6, 1.2, 0.6)],
        (126, 94, 26)))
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
    # Tufts along its walls.
    for s, p, ds, dp in ((1.2, -1.02, 0.0, 0.055), (0.05, -0.9, 0.0, 0.055),
                         (0.05, -0.3, 0.0, 0.04), (0.47, -1.23, 0.055, 0.0)):
        for k, r in ((-1.5, 0.03), (-0.5, 0.045), (0.5, 0.035), (1.5, 0.045)):
            shrub(model, FR, s + k * ds, p + k * dp, r, colour=(70, 134, 26))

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
    glass = SomeLit(0.5, (72, 80, 84))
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
    # The chimney stands out of the wall.
    add_block(model, FR, -1.27, -1.18, 0.8, 0.89, 0.0, 0.37, BRICK,
              side_shader=masonry(FR, BRICK, h=0.034, w=0.06, vary=0.5),
              top_shader=speckle_shader((120, 60, 52)))
    tractor(model, FR, 0.1, 0.5, (216, 10, 14), (200, 200, 200))
    # A tub at the back wall.
    add_block(model, FR, -1.34, -1.25, 0.43, 0.65, 0.0, 0.09, (250, 248, 232))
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
                over=0.02, tiles=tiles, **kw)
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
    ground(model, PLOT, yard(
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
    motorcar(model, FR, -0.62, -0.28, (112, 122, 180), a=-90, kind="estate")
    truck(model, FR, -0.32, -0.3, a=-67, cab=(226, 226, 220), load="flat")
    lorry = along(FR, -0.32, -0.3, -67)
    add_beam(model, lorry.world(0.05, 0, 0.05), lorry.world(0.05, 0, 0.23),
             0.025, (60, 56, 40))
    add_beam(model, lorry.world(0.05, 0, 0.23), lorry.world(0.18, 0.0, 0.26),
             0.03, (196, 164, 40))
    return model


SITES = {
    "Corn_Farm": Site("corn_farm", DIMS, corn.corn_farm, PLOT, winter=True),
    "cotton_farm_w_fields": Site("cotton_farm_w_fields", DIMS, cotton_farm,
                                 PLOT, winter=True),
    "grain_farm_w_fields": Site("grain_farm_w_fields", DIMS, grain_farm, PLOT),
}


def square_views():
    """The two of which pak128 drew all four sides."""
    for name in ("Corn_Farm", "cotton_farm_w_fields"):
        yield from sides(__name__, name, 30)


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
