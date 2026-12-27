"""The two container cranes: the one on rails over its own quay, and the
span from quay to quay with a way or water between them.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right.
"""
from __future__ import annotations

from tools.threed.building import SQRT3, footprint
from tools.threed.laid import gravel
from tools.threed.plot import limb, on_wall
from tools.threed.props import (
    along, container, rect, ring_solid, shade, turned_frame, wheels)
from tools.threed.render import Material, Model
from tools.threed.solids import (
    Frame, add_block, add_frustum, add_solid)
from tools.threed.special_colours import WINDOW_BLUE, WINDOW_GREY
from tools.threed.textures import render_coat, yard

from .slab import TILE, slab

BOXES = {
    "k": (36, 34, 36), "y": (232, 184, 92), "t": (64, 158, 196),
    "r": (196, 46, 48), "b": (66, 120, 198), "o": (238, 118, 12),
    "p": (82, 64, 148), "g": (100, 144, 92), "w": (222, 222, 220),
    "m": (228, 96, 186), "a": (136, 134, 132), "n": (132, 88, 54)}


# --- On its own quay ----------------------------------------------------------

QUAY = (1, 3)
# The rails of the original run 0.05 of a tile off the edge of the quay.
# Hexes in a row are 1.0 wide where they meet, so the crane and its quay
# are a little smaller than the other buildings, to keep them on it.
SMALL = 1.08
RAIL = 0.47
RUST = (206, 72, 10)
BLUE, YELLOW = (122, 172, 216), (252, 240, 16)


def concrete(fr, colour, reach, rails, rust, *, joints=(), along_axis="s"):
    """Concrete with a rail of the colour `rust` at each of `rails`,
    `reach` either way along an axis, and `joints` across them."""
    lines = [(t, -1.2, t, 1.2, 0.012, tuple(int(c * 0.78) for c in colour))
             for t in joints] + [(-reach, q, reach, q, 0.032, rust)
                                 for q in rails]
    if along_axis == "p":
        lines = [(b, a, d, c, *rest) for a, b, c, d, *rest in lines]
    return yard(fr, colour, blotch=0.1, grain=0.05, lines=lines)


def container_crane(square=False):
    model = Model()
    pitch = SMALL if square else SQRT3
    z = 0.07
    fr = turned_frame(QUAY, 90)
    slab(model, fr, footprint(QUAY), z, (226, 224, 224), concrete(
        fr, (179, 177, 180), 1.5 * pitch, (-RAIL, RAIL), RUST,
        joints=(-pitch / 2, pitch / 2)),
        plot=(1.5 * SMALL, SMALL / 2) if square else None)
    leg, w, top, low = 0.27, 0.038, 0.84, 0.75
    for q in (-RAIL, RAIL):
        add_block(model, fr, -0.39, 0.39, q - w, q + w, z + 0.01, z + 0.065,
                  BLUE)
        for s in (-0.34, 0.34):
            add_frustum(model, fr, s, q, 0.03, 0.03, z, z + 0.05,
                        (60, 74, 92), n=8)
        for s in (-leg, leg):
            add_block(model, fr, s - w, s + w, q - w, q + w, z + 0.06, top,
                      BLUE)
        add_block(model, fr, -leg, leg, q - w, q + w, low + 0.02, top, BLUE)
    # The beam, as long as the hex is wide.
    add_block(model, fr, -0.062, 0.062, -0.955, 0.955, low, top + 0.004,
              YELLOW)
    # Trolley and cab under it, a box on the ropes.
    add_block(model, fr, -0.05, 0.05, -0.36, 0.05, low - 0.02, low,
              (150, 34, 34))
    add_block(model, fr, 0.02, 0.13, -0.36, -0.22, low - 0.13, low - 0.03,
              WINDOW_BLUE)
    add_block(model, fr, 0.0, 0.15, -0.38, -0.2, low - 0.03, low - 0.015,
              (186, 196, 224))
    add_block(model, fr, -0.06, 0.06, -0.15, -0.02, low - 0.06, low - 0.02,
              (204, 56, 58))
    mid = -0.094
    for s in (-0.12, 0.0, 0.12):
        limb(model, fr, [(s, mid, 0.5), (s * 0.7, mid, low - 0.02)], 0.012,
             (66, 62, 64))
    container(model, fr, 0.0, mid, (176, 64, 18), z=0.35, length=0.38,
              w=0.058, h=0.15)
    add_block(model, fr, -0.19, 0.19, mid - 0.055, mid + 0.055, 0.502, 0.517,
              (255, 216, 24))
    for s in (-0.12, 0.12):
        add_block(model, fr, s - 0.045, s + 0.045, mid - 0.025, mid + 0.025,
                  0.517, 0.525, (196, 88, 10))
    # The basket on the leg by the cab.
    b0, b1, r = 0.4, 0.54, 0.055
    f = along(fr, leg + w + r, -RAIL)
    for h in (b0, (b0 + b1) / 2, b1):
        for (a, c), (d, e) in zip(rect(-r, r, -r, r),
                                  rect(-r, r, -r, r)[1:] + [(-r, -r)]):
            limb(model, f, [(a, c, h), (d, e, h)], 0.01, BLUE)
    for a, c in rect(-r, r, -r, r):
        limb(model, f, [(a, c, b0), (a, c, b1)], 0.01, BLUE)
    # Two by three containers, two high, on the tile behind it.
    g = along(fr, -pitch, 0.0)
    for (s, column) in ((0.195, ("ky", "kg", "nb")),
                        (-0.205, ("rt", "rm", "kw"))):
        for k, pile in enumerate(column):
            for h, c in enumerate(pile):
                container(model, g, s, 0.14 * (1 - k), shade(BOXES[c], 0.8),
                          z=z + 0.142 * h, length=0.392, w=0.068, h=0.14)
    return model


# --- From quay to quay --------------------------------------------------------

SPAN_DIMS = (3, 4)
DECK = 0.09
STEEL = (86, 180, 250)
PAINT = Material(glow=0.72)     # it is bright on its dark side too
HOOK = (255, 196, 12)
SOOT = (30, 28, 28)
LONG, WIDE, HIGH = 0.446, 0.068, 0.16
# Colours of `BOXES` from the ground up, a column for each place along the
# quay and in it the rows from the edge of the quay inwards.
FRONT_STACK = (
    ("ky", "ag", "tk", "ob", "nr", "yp", "g"),
    ("rt", "ra", "gm", "bw", "op", "or", "b"),
    ("ob", "gy", "tg", "nk", "kr"),
    ("po", "bm", "kp", "k"),
    ("g", "g", "w"),
    ("t", "y"))
BACK_STACK = (
    ("ob", "nr", "yp", "gw", "wm", "ba", "rt"),
    ("g", "p", "r", "ob", "gk", "ag", "ty"),
    ("", "p", "m", "k", "a", "ya", "bm"),
    ("", "", "a", "t", "o", "ak", "gb"))


def stacked(model, fr: Frame, s, p, rows, columns):
    """Containers along `p`: the corner of the stack at `(s, p)`, its
    columns towards `-p` and its rows towards `rows * s`."""
    f = along(fr, 0, 0, 90)         # its `s` is our `p`, its `p` our `-s`
    for i, column in enumerate(columns):
        for j, pile in enumerate(column):
            for h, c in enumerate(pile):
                container(model, f, p - LONG * 1.005 * (i + 0.5),
                          -(s + rows * 0.138 * (j + 0.5)), BOXES[c],
                          z=DECK + (HIGH + 0.003) * h, length=LONG, w=WIDE,
                          h=HIGH)


def girder(model, fr, p, half):
    """A box beam along `s`, its ends cut off below, a rail on it."""
    w, z0, z1 = 0.045, 0.91, 1.13
    low = [(-half, z1 - 0.09), (-half + 0.4, z0), (half - 0.4, z0),
           (half, z1 - 0.09)]
    for (a, x), (b, y) in zip(low, low[1:]):
        plan = ((a, p - w, x), (b, p - w, y), (b, p + w, y), (a, p + w, x))
        add_solid(model, [fr.world(*q) for q in plan],
                  [fr.world(s, q, z1) for s, q, _ in plan], STEEL,
                  material=PAINT)
    for q in (p - w + 0.008, p + w - 0.008):
        add_block(model, fr, -half, half, q - 0.012, q + 0.012, z1, z1 + 0.012,
                  (124, 220, 255))
    add_block(model, fr, -half, half, p - 0.014, p + 0.014, z1, z1 + 0.014,
              (112, 92, 80))


def gantry(model, fr, rail, half):
    """The crane: its legs on the rails at `s = ±rail`, its two beams
    `half` to either side."""
    gauge = 0.25
    for p in (-gauge, gauge):
        girder(model, fr, p, half)
        for s in (-rail, rail):
            add_block(model, fr, s - 0.045, s + 0.045, p - 0.075, p + 0.075,
                      DECK, DECK + 0.05, SOOT)
            out = 0.05 if s > 0 else -0.05
            ring_solid(model, fr, rect(s - 0.022, s + 0.022, p - 0.03,
                                       p + 0.03), DECK + 0.05,
                       rect(s - 0.075 + out * 0.4, s + 0.075 + out * 0.4,
                            p - 0.043, p + 0.043), 0.95, STEEL,
                       material=PAINT)
    for s in (-half + 0.04, half - 0.04):
        add_block(model, fr, s - 0.04, s + 0.04, -gauge, gauge, 1.03, 1.125,
                  (92, 190, 255))
    # The trolley over the gap, its box hanging under it.
    s = 0.61
    add_block(model, fr, s - 0.045, s + 0.045, -0.36, 0.36, 1.145, 1.21, HOOK)
    ring_solid(model, fr, rect(s - 0.06, s + 0.06, -0.08, 0.08), 0.96,
               rect(s - 0.06, s + 0.06, -0.19, 0.19), 1.145, HOOK)
    add_block(model, fr, s - 0.17, s - 0.07, 0.0, 0.12, 0.98, 1.08,
              (214, 172, 40))
    f = along(fr, s, 0.0, 90)
    for a in (-0.1, 0.1):
        for b in (-0.04, 0.04):
            limb(model, f, [(a, b, 0.42), (a, b, 1.02)], 0.012, (84, 82, 84))
    add_block(model, f, -0.19, 0.19, -0.05, 0.05, 0.375, 0.42, HOOK)
    container(model, f, 0.0, 0.0, (170, 44, 48), z=0.215, length=0.43,
              w=WIDE, h=HIGH)


def office(model, fr):
    """Two storeys in white with blue bands, about the origin."""
    white, band = (206, 200, 194), (138, 178, 232)
    r, top = 0.32, 0.585
    add_block(model, fr, -r, r, -r, r, DECK, top, white,
              side_shader=render_coat(fr, white),
              top_shader=gravel(fr, (212, 208, 202)))
    q = r + 0.006
    for t in ((-q, q, -q, -q + 0.035), (-q, q, q - 0.035, q),
              (-q, -q + 0.035, -q, q), (q - 0.035, q, -q, q)):
        add_block(model, fr, *t, 0.565, 0.645, band)
        add_block(model, fr, *t, 0.32, 0.365, band)
    door = (40, 40, 40)
    for side, wall in (("s", r), ("p", -r), ("back s", -r), ("back p", r)):
        for z in (0.17, 0.43):
            on_wall(model, fr, side, wall, (-0.18, 0.05), 0.1, z, z + 0.085,
                    WINDOW_GREY)
        blue = side in ("s", "back p")
        on_wall(model, fr, side, wall, [0.2], 0.09 if blue else 0.11,
                DECK if blue else 0.17, 0.27, door if blue else (80, 140, 200))
    add_block(model, fr, 0.02, 0.2, -0.27, -0.13, top, top + 0.04, band)
    limb(model, fr, [(0.11, -0.2, top), (0.11, -0.2, top + 0.2)], 0.022, SOOT)
    limb(model, fr, [(0.11, -0.2, top + 0.2), (0.11, -0.2, top + 0.27)],
         0.022, (190, 188, 186))
    add_block(model, fr, -0.12, 0.08, 0.02, 0.14, top + 0.03, top + 0.1,
              (252, 252, 252))
    add_block(model, fr, 0.12, 0.2, 0.04, 0.22, top, top + 0.05, (66, 86, 92))


def stacker(model, fr):
    """A reach stacker heading for `+p` with a short box on its fork."""
    f = along(fr, 0, 0, 90)
    wheels(model, f, (-0.16, 0.1), 0.075, 0.045)
    ring_solid(model, f, rect(-0.2, 0.12, -0.065, 0.065), 0.05,
               rect(-0.19, 0.12, -0.06, 0.06), 0.1, (246, 246, 246))
    add_block(model, f, -0.19, -0.1, -0.06, 0.06, 0.1, 0.17, (250, 250, 250))
    for a in (-0.08, 0.06):
        for b in (-0.055, 0.055):
            limb(model, f, [(a, b, 0.09), (a * 0.7, b, 0.22)], 0.014, SOOT)
    add_block(model, f, -0.065, 0.05, -0.06, 0.06, 0.215, 0.23, SOOT)
    for b in (-0.055, 0.055):
        limb(model, f, [(0.16, b, 0.02), (0.16, b, 0.5)], 0.026, SOOT)
    for z in (0.3, 0.4, 0.49):
        limb(model, f, [(0.16, -0.055, z), (0.16, 0.055, z)], 0.022, SOOT)
    container(model, along(fr, 0.0, 0.25), 0, 0, (206, 100, 10), z=0.08,
              length=0.3, w=0.075, h=0.17)
    add_block(model, along(fr, 0.0, 0.25), -0.15, 0.15, -0.075, 0.075, 0.25,
              0.262, SOOT)


def crane_span(square=False):
    """The quays are rows of tiles, the front one `s > 0`; on the hexes
    the rows lie a tile and a half apart along the quay too, so the crane
    stands where both have a quay, off the middle of each."""
    model = Model()
    middle = turned_frame(SPAN_DIMS, 120)
    row = 1.5 * TILE if square else 1.5 * 1.5
    pitch = TILE if square else SQRT3
    slip = 0.0 if square else 0.75 * SQRT3      # of a row along `p`
    rail = 0.53 if square else 0.44             # from the middle of its row
    quays = []
    for y, side in ((0, -1), (SPAN_DIMS[1] - 1, 1)):
        fr = along(middle, side * row, side * slip)
        slab(model, fr, [(x, y) for x in range(SPAN_DIMS[0])], DECK,
             (214, 214, 214), concrete(
                 fr, (164, 163, 163), 1.45 * pitch, [-side * rail],
                 (84, 82, 84), along_axis="p"),
             plot=(TILE / 2, 1.5 * TILE) if square else None)
        quays.append(fr)
    back, front = quays
    gantry(model, middle, row - rail, row + (0.59 if square else 0.56))
    # The stacks keep their distance from the ends of the quays.
    far = 0.0 if square else 0.4
    stacked(model, front, 0.51 if square else 0.49, 1.79 + far, -1,
            FRONT_STACK)
    # Behind, it is as deep as the quay, which narrows between the tiles.
    at, end, gap = (0.345, 1.78, 0.0) if square else (0.4, 2.4, 0.32)
    stacked(model, back, at, end, -1, BACK_STACK[:3])
    stacked(model, back, at, end - gap - 3 * LONG, -1, BACK_STACK[3:])
    office(model, along(back, -0.3, -pitch - 0.15))
    stacker(model, along(front, 0.0, -pitch - 0.2))
    return model
