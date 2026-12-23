"""The airport of 1930: pale plaster houses with slate roofs, brown
boards and a green trim, and a tower of brown boards."""
from __future__ import annotations

from tools.threed.plot import edges, limb, on_wall
from tools.threed.props import rect
from tools.threed.solids import Frame, add_block, add_face, add_roof
from tools.threed.textures import render_coat, roofing, sheeting, weathered

from .parts import (
    BLACK, DUSK, H, SLATE, WHITE, forecourt, lamp_post, old_car, pane,
    windows)

PLASTER, GREEN = (244, 247, 250), (42, 138, 118)
BROWN = (158, 82, 42)
SLATES = (112, 110, 112)
LILAC_STONE = (196, 190, 204)
FRONT, BACK = -0.235, 0.5       # the walls of a terminal
EAVE, RIDGE = 0.53, 0.75


def ends(model, fr: Frame, s0, s1, line, colour, **kw):
    """The same outline of `(p, z)` on both ends of a house."""
    for s in (s0, s1):
        add_face(model, [fr.world(s, p, z) for p, z in line], colour,
                 outward=fr.world((s0 + s1) / 2, line[0][0], line[0][1]),
                 **kw)


# --- The terminals ------------------------------------------------------------

def terminal(model, fr: Frame):
    """Two storeys; posts, two lamps and a forecourt in front, a door with
    steps on both sides."""
    forecourt(model, fr, LILAC_STONE, setts=0.05, grain=0.16,
              zones=((-0.15, 0.15, -0.62, FRONT, (164, 166, 162)),
                     (-0.13, 0.13, BACK, 0.62, (164, 166, 162))))
    plaster = render_coat(fr, PLASTER, stain=0.1)
    add_block(model, fr, -H, H, FRONT, BACK, 0.0, EAVE - 0.025, PLASTER,
              side_shader=plaster)
    e = 0.006
    for s0, s1, p0, p1 in ((-H - e, H + e, 0.0, BACK + e), (-H - e, -H, FRONT,
                                                             0.1),
                           (H, H + e, FRONT, 0.1), (-0.62, -0.15, -0.62, -0.6),
                           (0.15, 0.62, -0.62, -0.6)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, 0.05 if p0 > -0.5 else 0.03,
                  GREEN)
    mid, e = (FRONT + BACK) / 2, 0.035
    ends(model, fr, -H, H, [(FRONT, EAVE - 0.025), (BACK, EAVE - 0.025),
                            (mid, RIDGE - 0.025)], BROWN,
         shader=sheeting(fr, BROWN, pitch=0.045, depth=0.3))
    for p in (FRONT - e, BACK + e):
        add_roof(model, fr, -H - 0.03, H + 0.03, p, mid, EAVE - 0.01, RIDGE,
                 0.02, SLATES, shader=roofing(fr, SLATES, course=0.035,
                                              tab=0.04, vary=0.2))
    for side, wall in (("p", FRONT), ("back p", BACK)):
        glass = SLATE if side == "p" else DUSK
        for z, h, top in ((0.09, 0.17, 0.13), (0.335, 0.17, 0.135)):
            windows(model, fr, side, wall, (-0.5, 0.5), 0.125, z, z + h, GREEN,
                    glass)
            at = (-0.29, 0.29) if z < 0.2 else (-0.29, -0.09, 0.075, 0.29)
            windows(model, fr, side, wall, at, 0.115, z + 0.03, z + 0.03 + top,
                    GREEN, glass)
        entrance(model, fr, side, wall)
    for s in (-0.6, -0.395, -0.2, 0.17, 0.36, 0.6):
        add_block(model, fr, s - 0.022, s + 0.022, FRONT - 0.045, FRONT, 0.0,
                  EAVE, BROWN)
    for s in (-0.235, 0.235):
        lamp_post(model, fr, s, -0.51, 0.215, (54, 84, 92), (34, 124, 190),
                  light=(84, 172, 236))


def entrance(model, fr: Frame, side, wall):
    """A wide green door under a brown canopy, two steps up."""
    on_wall(model, fr, side, wall, (0.0,), 0.27, 0.03, 0.25, GREEN)
    for t in (-0.09, 0.0, 0.09):
        on_wall(model, fr, side, wall, (t,), 0.065, 0.05, 0.235, (26, 34, 32),
                0.01)
    out = -1 if side == "p" else 1
    a, b = sorted((wall, wall + 0.09 * out))
    add_block(model, fr, -0.18, 0.18, a, b, 0.27, 0.29, (190, 116, 70))
    add_block(model, fr, -0.13, 0.13, a, b, 0.0, 0.03, (164, 166, 162))


def big_terminal(model, fr: Frame):
    """The terminal with a lookout on its roof: a white storey, a gallery
    and a green cabin in it."""
    terminal(model, fr)
    mid, h, floor = (FRONT + BACK) / 2, 0.365, 0.745
    add_block(model, fr, -h, h, mid - h, mid + h, 0.45, floor, PLASTER,
              side_shader=render_coat(fr, PLASTER, stain=0.08))
    for (s0, p0), (s1, p1) in edges(rect(-h, h, mid - h, mid + h)):
        e = 0.016
        add_block(model, fr, min(s0, s1) - e, max(s0, s1) + e,
                  min(p0, p1) - e, max(p0, p1) + e, floor - 0.02,
                  floor + 0.075, GREEN)
    c = 0.235
    add_block(model, fr, -c, c, mid - c, mid + c, floor, 0.98, GREEN)
    for side, wall in (("p", mid - c), ("back p", mid + c), ("s", c),
                       ("back s", -c)):
        at = 0.0 if side.endswith("p") else mid
        windows(model, fr, side, wall, (at - 0.14, at + 0.14), 0.13, 0.85,
                0.955, (70, 168, 142), DUSK)
    on_wall(model, fr, "p", mid - c, (0.0,), 0.075, floor, 0.94, BROWN)
    e = 0.305
    tiles = roofing(fr, (96, 95, 102), course=0.035, tab=0.04, vary=0.2)
    add_block(model, fr, -e, e, mid - e, mid + e, 0.98, 1.0, (96, 95, 102),
              top_shader=tiles)


# --- The post office ----------------------------------------------------------

def post_office(model, fr: Frame):
    """Two long sheds side by side, glazed in front, under roofs of old
    boards."""
    forecourt(model, fr, (206, 200, 196), setts=None)
    p0, p1, eave, ridge, low = -0.535, 0.59, 0.36, 0.615, 0.215
    boards = sheeting(fr, BROWN, pitch=0.045, depth=0.3)
    dark = (44, 40, 34)
    for s0, s1 in ((-0.6, -0.035), (0.035, 0.6)):
        mid = (s0 + s1) / 2
        add_block(model, fr, s0, s1, p0, p1, 0.0, low, (92, 96, 84))
        add_block(model, fr, s0, s1, p0, p1, low, eave, BROWN,
                  side_shader=boards)
        for p in (p0, p1):
            add_face(model, [fr.world(s0, p, eave), fr.world(s1, p, eave),
                             fr.world(mid, p, ridge)], BROWN,
                     outward=fr.world(mid, 0, eave), shader=boards)
        for side, wall in (("p", p0), ("back p", p1)):
            shopfront(model, fr, side, wall, s0, s1, low)
        for sign, wall in ((-1, s0), (1, s1)):
            old_roof(model, fr, wall + sign * 0.02, mid, p0 - 0.02, p1 + 0.02,
                     eave - 0.012, ridge)
    add_block(model, fr, -0.035, 0.035, p0 + 0.1, p1 - 0.1, 0.0, eave - 0.02,
              dark)
    for side, wall in (("s", 0.6), ("back s", -0.6)):
        on_wall(model, fr, side, wall, (-0.39,), 0.28, 0.0, low, dark)
        for t, w, tint in ((-0.38, 0.09, (122, 128, 110)), (-0.29, 0.03,
                                                            (70, 90, 50))):
            on_wall(model, fr, side, wall, (t,), w, 0.02, 0.15, tint, 0.01)
        for k in range(6):
            t = -0.18 + 0.137 * k
            on_wall(model, fr, side, wall, (t,), 0.115, 0.0, low - 0.01,
                    (98, 156, 72))


def shopfront(model, fr: Frame, side, wall, s0, s1, h):
    """Glass from corner to corner, two of its panes framed in yellow."""
    n = 8
    w = (s1 - s0) / n
    for k in range(n):
        t = s0 + w * (k + 0.5)
        if k in (2, 5):
            on_wall(model, fr, side, wall, (t,), w * 0.9, 0.02, h - 0.02,
                    (206, 176, 60))
            pane(model, fr, side, wall, t, w * 0.5, 0.045, h - 0.045, SLATE)
        else:
            on_wall(model, fr, side, wall, (t,), w * 0.8, 0.015, h - 0.02,
                    ((112, 118, 104), (84, 98, 88), (128, 122, 104))[k % 3])


def old_roof(model, fr: Frame, s0, s1, p0, p1, z0, z1):
    """Boards of several ages from the eave at `s0` to the ridge at `s1`,
    dark gaps between them."""
    ages = ((228, 236, 255), (184, 186, 196), (166, 156, 146), (206, 214, 238),
            (150, 136, 122), (194, 200, 216))
    n = 11
    step = (p1 - p0) / n
    slope = [(s0, z0), (s1, z1)]
    out = fr.world(s0, (p0 + p1) / 2, z0 - 1.0)
    add_face(model, [fr.world(s, p, z) for (s, z), p in
                     zip((*slope, *slope[::-1]), (p0, p0, p1, p1))], BLACK,
             outward=out)
    for k in range(n):
        a, b = p0 + step * k + 0.004, p0 + step * (k + 1) - 0.018
        tint = ages[(5 * k + (s1 > s0)) % len(ages)]
        add_face(model, [fr.world(s, p, z + 0.014) for (s, z), p in
                         zip((*slope, *slope[::-1]), (a, a, b, b))], tint,
                 outward=out, shader=weathered(tint, (104, 90, 80), size=0.07,
                                               share=0.3))


# --- The tower ----------------------------------------------------------------

def tower(model, fr: Frame):
    """A tower of boards with a teal lookout; outside stairs, a fire
    engine and two motor cars at its foot."""
    forecourt(model, fr, (222, 216, 212), setts=None)
    a, b, top = -0.175, 0.29, 0.9
    teal, wood = (48, 146, 132), (192, 108, 62)
    add_block(model, fr, a, b, a, b, 0.0, top, wood,
              side_shader=sheeting(fr, wood, pitch=0.05, depth=0.35))
    grey = (92, 86, 82)
    for side, wall in (("p", a), ("back p", b), ("s", b), ("back s", a)):
        for z in (0.2, 0.45, 0.71):
            if side == "p" and z == 0.2:
                continue
            windows(model, fr, side, wall, (0.06,), 0.12, z, z + 0.14, grey,
                    SLATE if side.endswith("p") else DUSK, rim=0.012)
    c, d = a - 0.05, b + 0.05
    add_block(model, fr, c, d, c, d, top - 0.01, 1.165, teal)
    for side, wall in (("p", c), ("back p", d), ("s", d), ("back s", c)):
        on_wall(model, fr, side, wall, (0.057,), 0.47, 0.975, 1.1, wood)
        on_wall(model, fr, side, wall, [-0.15 + 0.046 * k for k in range(10)],
                0.02, 0.985, 1.09, (112, 98, 86), 0.01)
    e = 0.03
    roof = (128, 124, 112)
    add_block(model, fr, c - e, d + e, c - e, d + e, 1.165, 1.19, roof,
              top_shader=roofing(fr, roof, course=0.03, tab=0.03, vary=0.2))
    for k in range(6):
        limb(model, fr, [(0.14, 0.02, 1.19 + 0.06 * k),
                         (0.14, 0.02, 1.25 + 0.06 * k)], 0.022,
             (222, 26, 26) if k % 2 == 0 else WHITE)
    for s, p in ((-0.02, 0.07), (0.17, 0.12)):
        limb(model, fr, [(s, p, 1.19), (s, p, 1.31)], 0.016, WHITE)
        limb(model, fr, [(s - 0.06, p, 1.3), (s + 0.06, p, 1.3)], 0.014, WHITE)
        limb(model, fr, [(s, p, 1.26), (s, p - 0.06, 1.28)], 0.012, WHITE)
    stairs(model, fr, a, teal)
    old_car(model, fr, -0.45, -0.25, -90, (226, 34, 42), length=0.5,
            roof=(150, 24, 34), fender=(110, 16, 28))
    old_car(model, fr, -0.13, -0.42, -90, (240, 226, 168), length=0.34,
            roof=(66, 66, 68), fender=(190, 146, 34))
    old_car(model, fr, 0.44, 0.05, -90, (236, 38, 34), length=0.56,
            bed=(214, 170, 104))
    limb(model, fr, [(0.44, -0.1, 0.2), (0.44, 0.42, 0.24)], 0.03,
         (206, 158, 92))


def stairs(model, fr: Frame, wall, colour):
    """A flight down along the front wall from the door on the first
    floor, and one more away from it."""
    out = wall - 0.09
    add_block(model, fr, -0.17, -0.02, out, wall, 0.37, 0.39, colour)
    n = 7
    flights = [((-0.02 + 0.035 * k, 0.015 + 0.035 * k), (out, wall),
                0.37 - 0.035 * k) for k in range(n)]
    flights += [((0.225, 0.315), (out - 0.045 * (k + 1), out - 0.045 * k),
                 0.115 - 0.03 * k) for k in range(4)]
    for (s0, s1), (p0, p1), z in flights:
        add_block(model, fr, s0, s1, p0, p1, z - 0.015, z, (96, 176, 164))
    for rail in ([(-0.17, out, 0.47), (-0.02, out, 0.47), (0.225, out, 0.22)],
                 [(0.225, out, 0.22), (0.225, out - 0.18, 0.1)],
                 [(0.315, out, 0.22), (0.315, out - 0.18, 0.1)]):
        limb(model, fr, rail, 0.03, colour)
        for s, p, z in rail:
            limb(model, fr, [(s, p, 0.0), (s, p, z)], 0.02, colour)
