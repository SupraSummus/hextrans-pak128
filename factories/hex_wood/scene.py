"""3D models of pak128's sawmill, furniture factory, paper mill and
printing works for the hex grid.

All four are `Dims=2,2`, each on the square plot of its original: `s`
runs towards the side the original turned to the lower left of the
screen, `p` towards the lower right.

    python3 -m factories.hex_wood.scene
    python3 -m factories.hex_wood.scene --preview sheet.png
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.building_kit import add_beam, ground
from tools.threed.factory_kit import SOOT, log
from tools.threed.laid import gravel, shingles
from tools.threed.plot import (
    gabled, gateway, lathe, limb, on_wall, pipe, sashes, wall_sign)
from tools.threed.props import (
    along, fir, forklift, hedge, pile, plot_of, rect, shade, street_lamp,
    truck, walls_of)
from tools.threed.render import METAL, Model
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_prism, add_roof, add_solid)
from tools.threed.special_colours import WINDOW, WINDOW_LILAC
from tools.threed.textures import (
    glazing, gravelled, masonry, mesh, seams, sheeting, streaked, stripes,
    weathered, yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent
DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR, HS, HP = PLOT
ACROSS = along(FR, 0, 0, 90)    # its `s` is our `p`, its `p` our `-s`
EDGE = HS - 0.016               # where a fence stands

BLACK = (22, 22, 26)
PLANK = (214, 146, 84)


# --- Parts --------------------------------------------------------------------

def boarding(model, runs, h, colour, paint, *, half=0.012):
    """A close fence or a wall along `runs`, `((s, p), (s, p))` each."""
    for (a, b), (c, d) in runs:
        add_block(model, FR, min(a, c) - half, max(a, c) + half,
                  min(b, d) - half, max(b, d) + half, 0.0, h,
                  shade(colour, 0.85), side_shader=paint)


def round_log(model, s, p, z, length, r, colour, *, on="s", end=None):
    """A log or a tube along `s` or `p` of the plot."""
    fr, a, b = (FR, s, p) if on == "s" else (ACROSS, p, -s)
    log(model, fr, a, b, z, length, r, bark=colour,
        end=end or shade(colour, 1.2))


def boards(model, s0, s1, p0, p1, z0, z1, colour=PLANK, *, on="s", w=0.035):
    """Sawn timber `w` wide, stacked along `s` or `p`."""
    add_block(model, FR, s0, s1, p0, p1, z0, z1, colour,
              top_shader=stripes(FR, colour, shade(colour, 0.72), pitch=w,
                                 along="p" if on == "s" else "s"),
              side_shader=masonry(FR, shade(colour, 0.85), h=0.022, w=0.3,
                                  vary=0.3, joint=0.6))


def canopy(model, s0, s1, p0, p1, low, high, colour, post, *, falls="s",
           tiles=None):
    """A sheet roof on four posts, `low` towards `falls`, `s` or `p`."""
    def height(s, p):
        t = (s1 - s) / (s1 - s0) if falls == "s" else (p1 - p) / (p1 - p0)
        return low + (high - low) * t
    for s in (s0 + 0.03, s1 - 0.03):
        for p in (p0 + 0.03, p1 - 0.03):
            limb(model, FR, [(s, p, 0.0), (s, p, height(s, p))], 0.024, post)
    paint = (tiles or gravel)(FR, colour)
    if falls == "s":
        add_roof(model, ACROSS, p0, p1, -s1, -s0, low, high, 0.018, colour,
                 shader=paint)
    else:
        add_roof(model, FR, s0, s1, p1, p0, low, high, 0.018, colour,
                 shader=paint)


# --- Sawmill ------------------------------------------------------------------

DIRT = (124, 98, 80)
SAWDUST = (222, 180, 104)
PALING = (246, 194, 92)
BARN_RED = (166, 48, 16)
SHEET_RED = (166, 104, 74)
SHINGLE = (82, 84, 96)
HUT = (112, 104, 72)
SMALL_SASH = dict(cols=1, rows=1, glass=(206, 208, 212), frame=(236, 236, 236))


def yard_lamp(model, s, p, h=0.27):
    limb(model, FR, [(s, p, 0.0), (s, p, h - 0.05)], 0.018, (50, 32, 26))
    lathe(model, FR, s, p, [(h - 0.05, 0.022, (216, 218, 222)),
                            (h - 0.01, 0.022, (72, 48, 34)),
                            (h - 0.01, 0.045, (72, 48, 34)),
                            (h + 0.01, 0.02, (72, 48, 34))], n=8)


def hut(model, s0, s1, p0, p1, h, *, door):
    """A shed of dark boards under red tiles, with a blue `door` or
    window: `(side, wall, middle, width, sill)`."""
    gabled(model, FR, s0, s1, p0, p1, h, h + 0.05, HUT, SHEET_RED,
           coat=sheeting(FR, HUT, pitch=0.05, depth=0.3), over=0.02,
           ridge_on="p")
    side, wall, at, w, sill = door
    on_wall(model, FR, side, wall, [at], w, sill, h - 0.02, (54, 88, 150))
    on_wall(model, FR, side, wall, [at], w * 0.5, max(sill, 0.05) + 0.02,
            h - 0.04, (190, 196, 206), 0.01)


def rollers(model, s, p0, p1, bark):
    """The black bed a log rides on into the saw."""
    add_block(model, FR, s - 0.04, s + 0.04, p0, p1, 0.0, 0.06, BLACK)
    for p in np.linspace(p0 + 0.05, p1 - 0.03, 9):
        add_block(model, FR, s - 0.045, s + 0.045, p - 0.012, p + 0.012, 0.0,
                  0.068, (52, 48, 50))
    a, b = bark
    round_log(model, s, (a + b) / 2, 0.1, b - a, 0.036, (190, 128, 82),
              on="p", end=PLANK)


def saegewerk():
    model = Model()
    track = (106, 76, 58)
    ground(model, PLOT, yard(
        FR, DIRT, blotch=0.6, grain=0.26, discs=[
            (0.3, -0.12, 0.5, (138, 104, 44)),
            (0.22, -0.65, 0.2, (146, 120, 76)),
            (0.4, 1.0, 0.22, (146, 120, 76)),
            (-0.2, 0.75, 0.22, (166, 134, 86)),
            (-0.95, 0.75, 0.2, (150, 122, 84)),
            (-0.75, 0.1, 0.4, (120, 96, 44))],
        lines=[(q, -0.98, q, HP, 0.02, track) for q in (-0.03, 0.07)]))
    e = EDGE
    boarding(model, [((e, e), (0.98, e)), ((e, -e), (e, e)),
                     ((e, -e), (-e, -e)), ((-e, -e), (-e, e)),
                     ((-e, e), (-1.1, e))], 0.165, PALING,
             sheeting(FR, PALING, pitch=0.07, depth=0.1))

    # The office and engine house, red boards under red sheets.
    s0, s1, p0, p1 = -1.15, -0.5, -1.17, -0.36
    red = sheeting(FR, BARN_RED, pitch=0.045, depth=0.2)
    gabled(model, FR, s0, s1, p0, p1, 0.24, 0.4, BARN_RED, SHEET_RED, coat=red,
           ridge_on="p", over=0.05,
           tiles=lambda f, c: seams(f, c, pitch=0.045, across=True))
    on_wall(model, FR, "s", s1, [(p0 + p1) / 2], p1 - p0, 0.0, 0.025,
            (170, 150, 112), 0.004)
    gateway(model, FR, "s", s1, -1.0, 0.09, 0.17, leaf=(30, 72, 54))
    gateway(model, FR, "s", s1, -0.66, 0.16, 0.2, leaf=(30, 16, 14))
    sashes(model, FR, "s", s1, (-0.82, -0.44), 0.07, 0.08, 0.1, **SMALL_SASH)
    sashes(model, FR, "back s", s0, (-1.0, -0.77, -0.54), 0.08, 0.08, 0.1,
           **SMALL_SASH)
    sashes(model, FR, "p", p0, (-1.0, -0.82, -0.64), 0.08, 0.08, 0.1,
           **SMALL_SASH)
    canopy(model, -0.48, -0.3, -0.72, -0.54, 0.15, 0.18, SHEET_RED,
           (70, 66, 56))
    # The two cyclones on the roof, the flue and the tank they blow into.
    for p in (-0.98, -0.86):
        for a, b in rect(-0.68, -0.58, p - 0.04, p + 0.04):
            limb(model, FR, [(a, b, 0.26), (a, b, 0.4)], 0.014, BLACK)
        lathe(model, FR, -0.63, p, [(0.36, 0.02, (56, 46, 52)),
                                    (0.4, 0.045, (56, 46, 52)),
                                    (0.52, 0.045, (110, 96, 116)),
                                    (0.525, 0.03, SOOT), (0.53, 0.0, SOOT)],
              n=10)
    add_frustum(model, FR, -1.0, -1.1, 0.034, 0.034, 0.28, 0.47,
                (150, 98, 54), n=8)
    lathe(model, FR, -1.0, -0.56, [(0.3, 0.066, (44, 34, 40)),
                                   (0.45, 0.066, (150, 118, 142)),
                                   (0.5, 0.066, (178, 146, 168)),
                                   (0.505, 0.0, SOOT)], n=12)
    limb(model, FR, [(-0.63, -0.92, 0.51), (-0.85, -0.72, 0.5),
                     (-1.0, -0.56, 0.49)], 0.016, (52, 44, 54))

    # The saw shed: two storeys of posts, open but towards the house.
    s0, s1, p0, p1, eave, ridge = -1.05, -0.46, -0.29, 0.37, 0.55, 0.81
    mid = (p0 + p1) / 2
    for s in (s0, s1):
        for p in (p0, p1):
            add_block(model, FR, s - 0.025, s + 0.025, p - 0.025, p + 0.025,
                      0.0, 0.22, (176, 122, 66))
            add_block(model, FR, s - 0.035, s + 0.035, p - 0.035, p + 0.035,
                      0.22, eave - 0.01, BARN_RED)
    boarding(model, [((s0, p0), (s1, p0))], eave, BARN_RED, red)
    add_face(model, [FR.world(s0 + 0.01, *q) for q in
                     ((p0, eave), (p1, eave), (mid, ridge))], BARN_RED,
             outward=FR.world(s1, mid, eave), shader=red)
    low = eave - 0.06 * (ridge - eave) / (p1 - mid)
    for q in (p0 - 0.06, p1 + 0.06):
        add_roof(model, FR, s0 - 0.06, s1 + 0.05, q, mid, low, ridge, 0.018,
                 SHINGLE, shader=shingles(along(FR, 0, q), SHINGLE))
    q1 = p1 + 0.06
    for s in (-0.95, -0.81, -0.67, -0.53):
        add_face(model, [
            FR.world(a, q1 + (mid - q1) * f, low + (ridge - low) * f + 0.023)
            for a, f in ((s - 0.048, 0.22), (s + 0.048, 0.22),
                         (s + 0.048, 0.5), (s - 0.048, 0.5))], (14, 48, 12),
            outward=FR.world(s, mid, 0.0))
    add_block(model, FR, s0, s1 + 0.03, p0, p1, 0.17, 0.195, (150, 116, 74))
    boards(model, s0 + 0.06, s1 + 0.02, -0.26, 0.0, 0.195, 0.27, w=0.03)
    boards(model, s0 + 0.15, s1 + 0.02, 0.03, 0.14, 0.195, 0.25,
           (228, 180, 104), w=0.03)
    boards(model, s0 - 0.02, s1 - 0.14, 0.24, 0.32, 0.23, 0.27, w=0.03)
    add_block(model, FR, s0, s1 - 0.1, 0.18, 0.35, 0.195, 0.23, (92, 88, 98))
    for p in (-0.2, -0.05, 0.1):
        add_beam(model, FR.world(s0, p, 0.01), FR.world(s1 + 0.12, p, 0.01),
                 0.014, (120, 96, 130))
    limb(model, FR, [(-0.95, -0.2, 0.3), (-0.75, 0.05, 0.42)], 0.06, BLACK)

    # Two lines of rollers, the saw between them, and its table.
    rollers(model, -0.3, -0.52, 1.05, (-0.45, 0.4))
    rollers(model, -0.9, 0.14, 1.18, (0.24, 1.12))
    add_block(model, FR, -0.46, -0.24, 0.44, 0.56, 0.0, 0.1, (40, 36, 38))
    add_prism(model, FR, rect(-0.36, -0.34, 0.42, 0.58), 0.1, 0.2,
              (70, 66, 70))
    for p in (0.4, 0.46):
        limb(model, FR, [(-0.4, p + 0.06, 0.1), (-0.6, p, 0.28),
                         (-0.86, p, 0.28), (-0.9, p, 0.08)], 0.02, BLACK)
    for k in range(6):
        a = -0.4 - 0.05 * k
        z = 0.1 + 0.18 * min(1.0, k / 4)
        limb(model, FR, [(a, 0.4, z), (a, 0.5, z)], 0.016, BLACK)
    for s in (-0.74, -0.43):
        for p in (0.66, 1.08):
            limb(model, FR, [(s, p, 0.0), (s, p, 0.06)], 0.03, BLACK)
    boards(model, -0.77, -0.4, 0.63, 1.11, 0.05, 0.09, (184, 128, 76), w=0.025)

    # Timber in the yard, sawn and round.
    boards(model, -0.21, -0.08, -0.36, 0.42, 0.0, 0.045, on="p")
    for s, p, l, c in ((0.12, 0.41, 0.78, (226, 184, 94)),
                       (0.31, 0.41, 0.76, (186, 180, 160)),
                       (0.19, 0.78, 0.8, (176, 136, 122)),
                       (0.24, 0.76, 0.8, (196, 158, 142))):
        round_log(model, s, p, 0.026, l, 0.026, c, on="p", end=PLANK)
    for s, p in ((0.76, -1.22), (1.12, -1.22), (0.74, -0.62), (1.08, -0.67),
                 (0.7, -0.22), (1.08, -0.27), (0.68, 0.33), (1.08, 0.33)):
        add_block(model, FR, s - 0.022, s + 0.022, p - 0.022, p + 0.022, 0.0,
                  0.2, (150, 154, 160))
    boards(model, 0.8, 1.08, -1.22, -1.06, 0.03, 0.09, (226, 150, 82))
    boards(model, 0.8, 1.0, -1.0, -0.7, 0.03, 0.07, (226, 150, 82), on="p")
    for p in np.arange(-0.58, -0.28, 0.055):
        round_log(model, 0.78, p, 0.035, 0.52, 0.028, (178, 172, 154),
                  end=PLANK)
    for p in (-0.63, -0.25):
        round_log(model, 0.78, p, 0.05, 0.62, 0.03, (122, 66, 44), end=PLANK)
    boards(model, 0.7, 1.06, -0.18, 0.29, 0.0, 0.05, (222, 146, 80), on="p")
    for s, p, r in ((0.55, -0.82, 0.18), (-1.06, 1.0, 0.18)):
        pile(model, FR, s, p, r, 0.07, SAWDUST)

    hut(model, 0.05, 0.37, -1.23, -0.945, 0.17,
        door=("back p", -0.945, 0.25, 0.09, 0.0))
    hut(model, 0.4, 0.68, -1.23, -1.06, 0.13,
        door=("back p", -1.06, 0.54, 0.13, 0.03))
    hut(model, 0.82, 1.12, 0.48, 0.82, 0.16,
        door=("back s", 0.82, 0.65, 0.1, 0.0))
    hut(model, 0.88, 1.1, 0.84, 1.06, 0.12,
        door=("s", 1.1, 0.95, 0.12, 0.03))
    for at in ((-0.36, -1.12), (-0.11, -0.58), (-0.12, 0.68), (-1.16, 0.77),
               (0.89, 1.15), (0.76, 0.42), (0.74, -1.02)):
        yard_lamp(model, *at)
    return model


# --- Furniture factory --------------------------------------------------------

BRICK = (244, 144, 88)
COPING = (142, 80, 48)
CREAM = (318, 322, 260)
CLAY_BAR = (190, 104, 56)
SKY = (160, 192, 226)
ROOF_BLUE = (126, 126, 158)
COPPER = (255, 188, 148)
PACK = (244, 196, 112)
CRATE = (255, 186, 48)
SASH_RED = (176, 14, 30)


def panelled(model, s0, s1, p0, p1, h, bays, storeys, *, skip=()):
    """A block of brick piers and bands with cream panels between them, a
    flat roof behind its parapet: `bays` along `s` and along `p`, `storeys`
    of `(z0, z1, windows)` with `(width, sill, height)` of the pair of
    windows in a panel.  `skip` names the `(side, storey)` that get none."""
    brick = masonry(FR, BRICK, h=0.025, w=0.06, vary=0.24)
    add_block(model, FR, s0, s1, p0, p1, 0.0, h, ROOF_BLUE, side_shader=brick,
              top_shader=gravel(FR, ROOF_BLUE))
    for run in walls_of(s0, s1, p0, p1, 0.03):
        add_block(model, FR, *run, h, h + 0.04, COPING, side_shader=brick)
    for side, wall, a, b, n in (("s", s1, p0, p1, bays[1]),
                                ("back s", s0, p0, p1, bays[1]),
                                ("p", p0, s0, s1, bays[0]),
                                ("back p", p1, s0, s1, bays[0])):
        w = (b - a - 0.03) / n
        middles = [a + 0.015 + w * (k + 0.5) for k in range(n)]
        for k, (z0, z1, (ww, sill, wh)) in enumerate(storeys):
            if (side, k) in skip:
                continue
            on_wall(model, FR, side, wall, middles, w - 0.045, z0, z1, CREAM)
            at = [m + d * w for m in middles for d in (-0.2, 0.2)]
            on_wall(model, FR, side, wall, at, ww, sill, sill + wh, SASH_RED,
                    0.01)
            on_wall(model, FR, side, wall, at, ww * 0.42, sill + 0.4 * wh,
                    sill + wh, WINDOW_LILAC, 0.014)


def north_lights(model, s0, s1, p0, p1, z, n=3, rise=0.055):
    """`n` rows of roof lights, glazed towards `+p`."""
    w = (p1 - p0) / n
    panes = round((s1 - s0) / 0.115)
    for k in range(n):
        a, b = p0 + w * k, p0 + w * (k + 1) - 0.02
        inside = FR.world((s0 + s1) / 2, (a + b) / 2, z)
        add_face(model, [FR.world(s0, b, z), FR.world(s1, b, z),
                         FR.world(s1, a, z + rise), FR.world(s0, a, z + rise)],
                 SKY, outward=inside)
        add_beam(model, FR.world(s0, a, z + rise), FR.world(s1, a, z + rise),
                 0.016, CLAY_BAR)
        for i in range(panes + 1):
            s = s0 + (s1 - s0) * i / panes
            add_beam(model, FR.world(s, a, z + rise), FR.world(s, b, z), 0.016,
                     (186, 126, 94))
        add_face(model, [FR.world(s0, a, z), FR.world(s1, a, z),
                         FR.world(s1, a, z + rise), FR.world(s0, a, z + rise)],
                 CLAY_BAR, outward=inside)
        for s in (s0, s1):
            add_face(model, [FR.world(s, b, z), FR.world(s, a, z),
                             FR.world(s, a, z + rise)], CLAY_BAR,
                     outward=inside)


def pack(model, s, p, h=0.2):
    """Boards under a net, rounded on top."""
    net = masonry(FR, PACK, h=0.03, w=0.05, vary=0.3, joint=0.78)
    top = speckle_shader(shade(PACK, 1.06))
    a, b = 0.155, 0.085
    add_block(model, FR, s - a, s + a, p - b, p + b, 0.0, h - 0.03, PACK,
              side_shader=net)
    lo, hi = (rect(s - a + d, s + a - d, p - b + d, p + b - d)
              for d in (0.0, 0.03))
    add_solid(model, [FR.world(*q, h - 0.03) for q in lo],
              [FR.world(*q, h) for q in hi], PACK, top_shader=top)


def moebelfabrik():
    model = Model()
    ground(model, PLOT, gravelled(PLOT, 0.0, [
        (-1.1, 1.05, -0.12, 0.08), (-HS, -0.1, 0.98, HP),
        (-0.9, -0.6, -0.4, -0.1)], stone=(132, 139, 120),
        tarmac=(92, 90, 106)))

    # The hall: two storeys, its lights in two blocks behind a parapet.
    s0, s1, p0, p1 = -1.24, 1.0, -1.24, -0.375
    panelled(model, s0, s1, p0, p1, 0.58, (8, 2),
             [(0.31, 0.53, (0.07, 0.36, 0.09)),
              (0.05, 0.27, (0.07, 0.07, 0.18))], skip={("s", 1)})
    for a, b in ((0.0, 0.91), (-1.2, -0.2)):
        north_lights(model, a, b, p0 + 0.04, p1 - 0.05, 0.585)
    on_wall(model, FR, "s", s1, (-1.02, -0.6), 0.38, 0.03, 0.28,
            (88, 116, 148))
    wall_sign(model, FR, "MOEBEL", "s", s1, -0.81, 0.09, dot=0.02,
              ink=(196, 214, 230), board=None, bold=True)
    hedge(model, FR, 1.03, 1.1, -1.0, -0.4, 0.09, (92, 160, 44))
    # Its loading bay, under an awning on the yard side.
    awning = seams(FR, (206, 204, 206), pitch=0.05)
    add_roof(model, FR, -0.17, 0.93, p1 + 0.1, p1, 0.27, 0.31, 0.012,
             (206, 204, 206), shader=awning)
    for s in (0.65, 0.1):
        on_wall(model, FR, "back p", p1, [s], 0.17, 0.13, 0.27, BLACK, 0.014)
        on_wall(model, FR, "back p", p1, (s - 0.03, s + 0.04), 0.022, 0.13,
                0.27, (222, 140, 70), 0.017)
    add_block(model, FR, -0.05, 1.0, p1, -0.11, 0.1, 0.13, (196, 118, 78))
    for s in np.linspace(0.02, 0.9, 4):
        add_block(model, FR, s - 0.02, s + 0.02, p1, -0.13, 0.0, 0.1, BRICK)
    for s, p in ((0.87, -0.2), (0.4, -0.18)):
        add_block(model, FR, s - 0.07, s + 0.07, p - 0.07, p + 0.07, 0.13,
                  0.27, CRATE)
        for side, wall, at in (("s", s + 0.07, p), ("back p", p + 0.07, s)):
            on_wall(model, FR, side, wall, [at], 0.09, 0.17, 0.24,
                    (250, 250, 250))
            on_wall(model, FR, side, wall, [at], 0.045, 0.18, 0.225,
                    (30, 60, 200), 0.01)
    gateway(model, FR, "back p", p1, -1.1, 0.1, 0.3, leaf=SASH_RED,
            frame=BRICK)
    for k in range(4):
        add_block(model, FR, -1.2, -1.0, p1, p1 + 0.08 * (4 - k), 0.0,
                  0.032 * (k + 1), (222, 172, 118))

    # The varnish store and its two copper tanks.
    a0, a1, b0, b1, z = 0.56, 1.21, 0.52, 1.21, 0.29
    panelled(model, a0, a1, b0, b1, z, (2, 2),
             [(0.05, 0.25, (0.07, 0.1, 0.1))])
    on_wall(model, FR, "s", a1, (0.58,), 0.08, 0.04, 0.22, SASH_RED, 0.012)
    for p in (0.67, 0.98):
        lathe(model, FR, 0.72, p, [
            (z, 0.128, COPPER), (z + 0.1, 0.128, (110, 60, 40)),
            (z + 0.108, 0.128, COPPER), (z + 0.2, 0.128, (110, 60, 40)),
            (z + 0.208, 0.128, COPPER), (z + 0.3, 0.128, COPPER),
            (z + 0.32, 0.1, shade(COPPER, 0.9)), (z + 0.33, 0.0, COPPER)],
            n=18)
        pipe(model, FR, [(0.72, p, z + 0.3), (0.72, p, z + 0.43),
                         (0.45, p, z + 0.43), (0.45, p, 0.0)], 0.055, COPPER,
             material=None)
    add_block(model, FR, 0.28, a0, 0.98, 1.21, 0.0, 0.19, (184, 184, 184),
              side_shader=sheeting(FR, (210, 210, 214), pitch=0.05, depth=0.4))

    # The yard: its wall, its stock, two forklifts and a cage of offcuts.
    e = EDGE
    boarding(model, [((-e, p1), (-e, e)), ((-e, e), (0.28, e))], 0.18, BRICK,
             masonry(FR, BRICK, h=0.025, w=0.06, vary=0.3))
    boarding(model, [((1.04, -0.06), (e, -0.06))], 0.2, BRICK,
             masonry(FR, BRICK, h=0.025, w=0.06, vary=0.24), half=0.03)
    for at in ((-0.47, -0.2), (-0.83, -0.2), (-1.05, 0.33), (-1.04, 0.58),
               (-1.03, 0.83)):
        pack(model, *at)
    pack(model, -0.7, 0.74, 0.12)
    for s in (-0.61, -0.76):
        add_block(model, FR, s - 0.065, s + 0.065, 0.27, 0.45, 0.0, 0.2,
                  shade(CRATE, 0.9),
                  side_shader=sheeting(FR, shade(CRATE, 0.86), pitch=0.09,
                                       depth=0.4))
    forklift(model, FR, -0.55, 0.08, 180, CRATE)
    forklift(model, FR, -0.22, 0.62, 160, CRATE)
    c0, c1, d0, d1 = -0.6, -0.34, 0.72, 0.94
    ring = rect(c0, c1, d0, d1)
    white = (226, 228, 232)
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        limb(model, FR, [(a, b, 0.0), (a, b, 0.2), (c, d, 0.2)], 0.014, white)
        add_face(model, [FR.world(a, b, 0.02), FR.world(c, d, 0.02),
                         FR.world(c, d, 0.19), FR.world(a, b, 0.19)], white,
                 outward=FR.world((c0 + c1) / 2, (d0 + d1) / 2, 0.1),
                 shader=mesh(white, step=3))
    pile(model, FR, (c0 + c1) / 2, (d0 + d1) / 2, 0.1, 0.07, (176, 152, 120))
    for s in (-0.72, -0.88):
        limb(model, FR, [(s, 1.12, 0.0), (s, 1.12, 0.24)], 0.024,
             (104, 108, 112))
    for p in (0.29, 0.96):
        street_lamp(model, FR, -1.19, p, 0.4, a=0, arm=0.15)
    for p in (-1.12, -0.24):
        fir(model, FR, 1.14, p, 0.58, r=0.13, colour=(62, 98, 56))
    for (a, b), (c, d) in (((1.03, -1.2), (1.03, -1.02)),
                           ((1.03, -0.38), (1.03, -0.1))):
        add_face(model, [FR.world(a, b, 0.0), FR.world(c, d, 0.0),
                         FR.world(c, d, 0.12), FR.world(a, b, 0.12)], BLACK,
                 outward=FR.world(0, 0, 0), shader=mesh(BLACK))
    limb(model, FR, [(1.2, 0.4, 0.0), (1.2, 0.4, 0.2)], 0.02, (206, 206, 210))
    add_block(model, FR, 1.19, 1.21, 0.34, 0.46, 0.16, 0.24, (232, 224, 232))
    return model


# --- Paper mill ---------------------------------------------------------------

OLIVE = (188, 150, 62)
SLATE = (142, 134, 142)
CORNER = (60, 66, 62)
TIN = (182, 186, 184)
FELT = (146, 142, 136)
CRANE = (255, 255, 44)
POST_BLUE = (34, 78, 128)
PALE_SASH = dict(cols=1, rows=1, glass=(116, 116, 122), frame=(222, 212, 190))


def slates(fr, colour):
    return seams(fr, colour, pitch=0.045, across=True)


def flue(model, s, p, z0, z1, r, colour, cap=None):
    """A vent pipe, under a round `cap` when it has a colour."""
    add_frustum(model, FR, s, p, r, r, z0, z1, colour, n=8)
    if cap:
        lathe(model, FR, s, p, [(z1 - 0.01, r, cap), (z1 - 0.01, 2 * r, cap),
                                (z1 + 0.03, 2 * r, shade(cap, 1.1)),
                                (z1 + 0.09, 0.0, cap)], n=10)
    else:
        add_frustum(model, FR, s, p, r * 1.2, r * 1.2, z1, z1 + 0.015, SOOT,
                    n=8)


def ridge_cap(model, s, p, half_s, half_p, eave, ridge):
    """A louvred ventilator astride a ridge along `p`."""
    gabled(model, FR, s - half_s, s + half_s, p - half_p, p + half_p, eave,
           ridge, (76, 78, 80), (118, 116, 126), z0=eave - 0.06,
           coat=speckle_shader((76, 78, 80)), over=0.012, ridge_on="p",
           tiles=gravel)


def tubes(model, s0, s1, p0, p1, colour, r=0.022):
    """A layer of steel tubes along `s` on planks."""
    boards(model, s0, s1, p0 - 0.02, p1 + 0.02, 0.0, 0.05, (150, 128, 82))
    n = round((p1 - p0) / (2 * r))
    for k in range(n):
        round_log(model, (s0 + s1) / 2, p0 + (p1 - p0) * (k + 0.5) / n,
                  0.05 + r, s1 - s0, r, shade(colour, 0.8 + 0.4 * (k % 2)),
                  end=BLACK)


def papierfabrik():
    model = Model()
    ground(model, PLOT, yard(
        FR, (194, 184, 154), blotch=0.24, grain=0.12, discs=[
            (-0.4, 0.2, 0.36, (140, 128, 136)),
            (0.45, 0.65, 0.4, (152, 140, 140)),
            (-0.8, 0.9, 0.34, (134, 122, 130)),
            (0.85, -0.2, 0.2, (206, 198, 176))],
        lines=[(q, -HP, q, HP, 0.012, (170, 160, 132))
               for q in (0.78, 1.0, 1.12)]))
    lap = masonry(FR, OLIVE, h=0.028, w=0.7, vary=0.14, joint=0.74)
    e = EDGE
    boarding(model, [((e, -e), (e, -0.24)), ((e, -e), (-e, -e)),
                     ((-e, -e), (-e, e)), ((-e, e), (-0.64, e))], 0.18, OLIVE,
             lap)

    # The mill, two storeys and a loft under a slate roof along `p`.
    s0, s1, p0, p1, eave, ridge = -0.11, 0.66, -1.17, 0.04, 0.75, 0.92
    gabled(model, FR, s0, s1, p0, p1, eave, ridge, OLIVE, SLATE, coat=lap,
           ridge_on="p", over=0.06, tiles=slates)
    for s, at in ((s1, (p0, -0.82, -0.29, p1)), (s0, (p0, -0.56, p1))):
        for p in at:
            add_beam(model, FR.world(s, p, 0), FR.world(s, p, eave), 0.035,
                     CORNER)
    low, high = (0.31, 0.12), (0.56, 0.12)
    row = (-1.06, -0.93, -0.72, -0.575, -0.4, -0.19, -0.07)
    for z, h in (low, high):
        sashes(model, FR, "s", s1, row, 0.085, z, h, **PALE_SASH)
        sashes(model, FR, "back s", s0, row, 0.085, z, h, **PALE_SASH)
        for side, p in (("back p", p1), ("p", p0)):
            sashes(model, FR, side, p, (0.5, 0.275, 0.05), 0.085, z, h,
                   **PALE_SASH)
    for side, p in (("back p", p1), ("p", p0)):
        sashes(model, FR, side, p, (0.275,), 0.085, 0.76, 0.1, **PALE_SASH)
    gateway(model, FR, "back p", p1, 0.43, 0.24, 0.24, leaf=(52, 48, 46))
    gateway(model, FR, "back s", s0, -0.3, 0.2, 0.22, leaf=(52, 48, 46))
    # The drying loft airs through two caps on the ridge, and by its flues.
    for p in (-0.86, -0.32):
        ridge_cap(model, (s0 + s1) / 2, p, 0.17, 0.1, 0.855, 0.955)
    for p in (-0.82, -0.28):
        flue(model, 0.58, p, 0.76, 0.99, 0.026, (58, 60, 58))
    for p in (-0.68, -0.13):
        flue(model, 0.0, p, 0.78, 1.0, 0.034, (120, 62, 30), (214, 126, 60))
    # The boiler house leans on its front.
    a1, b0, b1 = 0.88, -1.15, -0.34
    add_block(model, FR, s1, a1, b0, b1, 0.0, 0.25, OLIVE, side_shader=lap)
    for p in (b0, b1):
        add_face(model, [FR.world(s1, p, 0.25), FR.world(a1, p, 0.25),
                         FR.world(s1, p, 0.4)], OLIVE, shader=lap,
                 outward=FR.world(0.75, (b0 + b1) / 2, 0.2))
    add_roof(model, ACROSS, b0 - 0.03, b1 + 0.03, -a1 - 0.05, -s1, 0.235, 0.42,
             0.02, SLATE, shader=seams(FR, SLATE, pitch=0.045))
    sashes(model, FR, "s", a1, (-0.93, -0.68, -0.5), 0.085, 0.06, 0.12,
           **PALE_SASH)
    gateway(model, FR, "s", a1, -0.8, 0.08, 0.17, leaf=(112, 80, 40),
            frame=shade(OLIVE, 0.7))
    sashes(model, FR, "back p", b1, (0.8,), 0.07, 0.08, 0.12, **PALE_SASH)
    gateway(model, FR, "back p", b1, 0.7, 0.07, 0.19, leaf=(112, 22, 24))
    sashes(model, FR, "p", b0, (0.77,), 0.085, 0.08, 0.12, **PALE_SASH)
    for p in (-1.06, -0.52):
        flue(model, 0.8, p, 0.29, 0.48, 0.022, (186, 176, 146))
    canopy(model, 0.93, 1.17, -1.21, -0.85, 0.21, 0.26, FELT, (120, 62, 34))
    for p in (-1.05, -0.95):
        round_log(model, 1.05, p, 0.05, 0.2, 0.045, (130, 74, 44))

    # Logs under a long roof against the back fence, their ends to the yard.
    canopy(model, -1.24, -0.94, -1.2, 0.0, 0.27, 0.29, FELT, (104, 110, 118))
    for p in (-0.8, -0.4):
        limb(model, FR, [(-0.96, p, 0.0), (-0.96, p, 0.27)], 0.035,
             (104, 110, 118))
    for p in (-1.0, -0.33):
        add_block(model, FR, -1.2, -1.14, p - 0.04, p + 0.04, 0.0, 0.27,
                  (176, 176, 20))
    r = 0.03
    for row in range(5):
        for k in range(18 - row):
            wood = ((255, 226, 164), (222, 150, 74), (255, 238, 190),
                    (240, 196, 124))[(k * 7 + row * 3) % 4]
            round_log(model, -0.85 - 0.05 * row + 0.03 * ((k * 3 + row) % 4),
                      -1.14 + 2 * r * (k + row / 2), r + 1.72 * r * row, 0.34,
                      r, wood, end=(255, 226, 164))

    # The chip silo on its blue trestle, a little one and the house behind.
    s, p, r, z0, z1 = -0.33, 0.745, 0.22, 0.25, 0.86
    add_frustum(model, FR, s, p, 0.05, r * 0.95, 0.1, z0, (124, 112, 116),
                n=16)
    add_frustum(model, FR, s, p, r, r, z0, z1, OLIVE, n=24,
                side_shader=masonry(FR, OLIVE, h=0.05, w=0.09, vary=0.24,
                                    joint=0.76))
    add_frustum(model, FR, s, p, r * 1.03, 0.02, z1, z1 + 0.11, TIN, n=20,
                material=METAL)
    feet = [(s + r * math.cos(a), p + r * math.sin(a)) for a in
            (math.pi / 4 * k for k in range(8))]
    for k, (a, b) in enumerate(feet):
        top = z1 - 0.02 if k % 2 else z0 + 0.12
        limb(model, FR, [(a, b, 0.0), (a, b, top)], 0.022, POST_BLUE)
        c, d = feet[(k + 1) % 8]
        limb(model, FR, [(a, b, z0 * (k % 2)), (c, d, z0 * ((k + 1) % 2))],
             0.014, POST_BLUE)
    add_frustum(model, FR, -1.13, 0.2, 0.085, 0.085, 0.0, 0.52,
                (176, 158, 116), n=16, material=METAL)
    add_frustum(model, FR, -1.13, 0.2, 0.09, 0.01, 0.52, 0.57, TIN, n=14,
                material=METAL)
    s0, s1, p0, p1 = -1.2, -0.9, 0.34, 0.84
    gabled(model, FR, s0, s1, p0, p1, 0.35, 0.45, OLIVE, SLATE, coat=lap,
           ridge_on="p", over=0.05, tiles=slates)
    sashes(model, FR, "back p", p1, (-0.97, -1.12), 0.07, 0.2, 0.13,
           **PALE_SASH)
    for side, wall in (("s", s1), ("back s", s0)):
        sashes(model, FR, side, wall, (0.45, 0.62), 0.08, 0.12, 0.12,
               **PALE_SASH)
    ridge_cap(model, (s0 + s1) / 2, 0.54, 0.09, 0.07, 0.41, 0.48)
    canopy(model, -0.5, -0.12, 0.05, 0.33, 0.21, 0.29, (62, 62, 90),
           (104, 32, 26), falls="p", tiles=seams)
    canopy(model, -1.2, -0.94, 0.88, 1.18, 0.2, 0.2, FELT, CORNER)
    canopy(model, -0.88, -0.56, 0.82, 1.18, 0.2, 0.2, FELT, CORNER)
    for s, p in ((0.98, -0.1), (-0.27, 0.42)):
        for ds, dp, h in ((0, 0, 0.25), (0.05, 0.05, 0.18),
                          (-0.04, 0.07, 0.15), (0.06, -0.05, 0.14)):
            add_frustum(model, FR, s + ds, p + dp, 0.085, 0.015, 0.0, h,
                        (190, 172, 158), n=7,
                        side_shader=weathered((190, 172, 158), (132, 116, 116),
                                              size=0.07))

    # The gantry crane on its rails, and the stock under it.
    q0, q1, c0, c1, top = 0.18, 1.15, 0.31, 0.74, 0.46
    for p in (q0, q1):
        add_beam(model, FR.world(1.12, p, 0.008), FR.world(-0.2, p, 0.008),
                 0.016, BLACK)
    legs = rect(c0, c1, q0, q1)
    for (a, b), (c, d) in zip(legs, legs[1:] + legs[:1]):
        limb(model, FR, [(a, b, 0.0), (a, b, top), (c, d, top)], 0.042, CRANE)
    for p in (q0, q1):
        limb(model, FR, [(c0, p, 0.03), (c1, p, 0.03)], 0.036, CRANE)
        add_block(model, FR, c0 + 0.12, c1 - 0.12, p - 0.022, p + 0.022, 0.03,
                  0.13, shade(CRANE, 0.8))
    add_block(model, FR, c0 + 0.03, c1 - 0.03, 0.46, 0.7, top - 0.01,
              top + 0.05, CRANE, side_color=shade(CRANE, 0.8))
    limb(model, FR, [(0.5, 0.58, top), (0.5, 0.58, 0.24)], 0.014, BLACK)
    grey, amber = (124, 126, 146), (216, 148, 34)
    tubes(model, 0.3, 1.02, 0.27, 0.48, grey)
    tubes(model, 0.0, 0.26, 0.3, 0.42, amber)
    tubes(model, 0.0, 0.26, 0.44, 0.56, grey)
    for k, s in enumerate(np.linspace(0.32, 0.96, 6)):
        for p in (0.56, 0.67):
            add_frustum(model, FR, s, p, 0.05, 0.05, 0.0,
                        0.1 + 0.02 * (k % 2), (112, 118, 116), n=10)
    round_log(model, 0.7, 0.78, 0.045, 0.56, 0.042, (226, 212, 176))
    tubes(model, 0.1, 1.02, 0.86, 1.08, grey)
    tubes(model, -0.62, -0.06, 1.0, 1.1, amber)
    tubes(model, -0.62, -0.06, 1.12, 1.22, grey)
    return model


# --- Printing works -----------------------------------------------------------

SAND = (252, 212, 168)
TAR = (32, 32, 27)


def strip(model, side, wall, at, w, z0, h, cols):
    """Steel windows, two rows of panes in a pale rim."""
    on_wall(model, FR, side, wall, at, w + 0.035, z0 - 0.018, z0 + h + 0.018,
            (166, 170, 182), 0.004)
    on_wall(model, FR, side, wall, at, w, z0, z0 + h, (30, 31, 36))
    pitch = w / cols
    panes = [m + pitch * (k - (cols - 1) / 2) for m in at for k in range(cols)]
    for z in (z0 + 0.01, z0 + h / 2 + 0.01):
        on_wall(model, FR, side, wall, panes, pitch - 0.03, z,
                z + h / 2 - 0.02, WINDOW, 0.01)


def druckerei():
    model = Model()
    ground(model, PLOT, gravelled(PLOT, 0.0, [],
                                             stone=(106, 102, 84)))
    # The press hall fills the plot but for the corner of the lorry.
    b, h, s_in, p_in = 1.22, 0.31, 0.68, -0.63
    stone = streaked(FR, masonry(FR, SAND, h=0.04, w=0.12, vary=0.07,
                                 joint=0.95), (170, 132, 100), length=0.3,
                     h=0.1, share=0.4)
    tar = weathered(TAR, (60, 60, 50), size=0.06, share=0.42)
    plan = [(-b, -b), (s_in, -b), (s_in, p_in), (b, p_in), (b, b), (-b, b)]
    add_prism(model, FR, rect(-b, s_in, -b, b), 0.0, h, SAND,
              side_shader=stone, top_shader=tar)
    add_prism(model, FR, rect(s_in, b, p_in, b), 0.0, h, SAND,
              side_shader=stone, top_shader=tar)
    m = 0.02
    for (a, c), (d, f) in zip(plan, plan[1:] + plan[:1]):
        add_block(model, FR, min(a, d) - m, max(a, d) + m, min(c, f) - m,
                  max(c, f) + m, h, h + 0.03, SAND)
    strip(model, "s", b, (-0.375,), 0.4, 0.1, 0.12, 4)
    for p, leaf in ((0.15, (152, 152, 118)), (0.84, (152, 152, 118)),
                    (0.5, (62, 62, 66))):
        gateway(model, FR, "s", b, p, 0.32, 0.25, leaf=leaf)
    for k, (p, z, r) in enumerate(((0.43, 0.05, 0.05), (0.56, 0.06, 0.055),
                                   (0.42, 0.15, 0.045), (0.52, 0.17, 0.05))):
        round_log(model, b - 0.01, p, z, 0.06, r, (196, 196, 198),
                  end=(226, 226, 226))
    on_wall(model, FR, "s", b, (0.15, 0.84), 0.28, 0.08, 0.09, (112, 112, 88),
            0.014)
    on_wall(model, FR, "s", b, (0.15, 0.84), 0.28, 0.16, 0.17, (112, 112, 88),
            0.014)
    for side, wall, at in (("back p", b, (0.8, -0.165)),
                           ("p", -b, (0.3, -0.3, -0.9)),
                           ("back s", -b, (-0.8, 0.0, 0.8))):
        strip(model, side, wall, at, 0.45 if side == "p" else 0.6, 0.1, 0.12,
              6)
    gateway(model, FR, "back p", b, -0.97, 0.12, 0.23, leaf=(64, 56, 46))
    gateway(model, FR, "s", s_in, -0.92, 0.44, 0.26, leaf=(24, 24, 26),
            frame=(150, 150, 146))
    grass = (92, 158, 44)
    for s, p, l, on in ((1.23, -0.4, 0.34, "p"), (0.93, 1.23, 0.5, "s"),
                        (-0.72, 1.23, 0.28, "s"), (-1.23, 0.4, 0.4, "p"),
                        (0.0, -1.23, 0.3, "s")):
        a, c = (l / 2, 0.018) if on == "s" else (0.018, l / 2)
        hedge(model, FR, s - a, s + a, p - c, p + c, 0.06, grass)

    # The office on the roof, the three flues behind it and the vents.
    s0, s1, p0, p1, eave = -0.81, -0.02, -0.78, -0.24, 0.59
    gabled(model, FR, s0, s1, p0, p1, eave, 0.7, SAND, (206, 206, 206), z0=h,
           coat=stone, over=0.03, tiles=seams)
    for side, wall in (("s", s1), ("back s", s0)):
        strip(model, side, wall, (-0.51,), 0.4, h + 0.09, 0.12, 4)
    for side, wall in (("back p", p1), ("p", p0)):
        strip(model, side, wall, (-0.41,), 0.5, h + 0.09, 0.12, 5)
    for p in (-0.92, -0.69, -0.46):
        add_frustum(model, FR, -1.1, p, 0.062, 0.034, h, 0.98, (164, 164, 174),
                    n=14, side_shader=weathered(
                        (164, 164, 174), (118, 118, 130), size=0.07))
        add_frustum(model, FR, -1.1, p, 0.02, 0.02, 0.98, 1.0, SOOT)
    for s in (0.95, 0.03, -0.79):
        add_block(model, FR, s - 0.13, s + 0.13, 0.27, 0.43, h, h + 0.09,
                  (112, 114, 128), top_shader=glazing(
                      FR, (30, 30, 34), (112, 114, 128), s=0.05, p=0.05,
                      w=0.3))
    truck(model, FR, 0.86, -0.93, cab=(136, 172, 212), load="box",
          colour=(150, 12, 8), length=0.56)
    return model


SITES = {
    "Saegewerk": Site("saegewerk", DIMS, saegewerk, PLOT),
    "Moebelfabrik": Site("moebelfabrik", DIMS, moebelfabrik, PLOT),
    "Papierfabrik": Site("papierfabrik", DIMS, papierfabrik, PLOT),
    "Druckerei": Site("druckerei", DIMS, druckerei, PLOT),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
