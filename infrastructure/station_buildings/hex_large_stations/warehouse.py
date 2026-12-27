"""The large modern warehouse: an L round an empty yard, on a slab.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right; the yard is at the corner between them.
"""
from __future__ import annotations

from tools.threed.laid import gravel
from tools.threed.plot import limb, on_wall, wall_sign
from tools.threed.props import along, plot_of, rect, ring_solid, shade
from tools.threed.render import Model
from tools.threed.solids import add_block, add_face, add_solid
from tools.threed.special_colours import LAMP_RED, WINDOW_GREY
from tools.threed.textures import sheeting, weathered, yard

YARD_DIMS = (2, 2)
YARD_PLOT = plot_of(YARD_DIMS, (120, 1.24, 1.24))

SLAB, TOP = 0.1, 0.6
PROUD = 0.014       # of the bands before the walls
WALL, TRIM = (244, 240, 234), (146, 194, 244)
NAVY, INK = (48, 98, 134), (52, 112, 156)
ROOF, FLOOR = (192, 188, 185), (192, 189, 183)
LOUVRE = (176, 172, 168)
# The plan from the yard round the back, and the end walls of its arms.
END, INNER, OUTER = 1.22, 0.02, 1.13
PLAN = [(INNER, 0.11), (INNER, OUTER), (-1.12, OUTER), (-1.12, -1.22),
        (END, -1.22), (END, 0.11)]


def navy(side):
    """Lighter where the walls lie in the shade: the original's blue is
    the same on both."""
    return shade(NAVY, 1.5 if side.endswith("p") else 1.0)


def band(model, fr, z0, z1):
    """A blue band round the walls."""
    d = PROUD
    for (s0, p0), (s1, p1) in zip(PLAN, PLAN[1:] + PLAN[:1]):
        s0, s1 = sorted((s0, s1))
        p0, p1 = sorted((p0, p1))
        add_block(model, fr, s0 - d, s1 + d, p0 - d, p1 + d, z0, z1, TRIM)


def parapet(model, fr):
    """A band over the roof's edge, dark on the side of the roof."""
    d, top = PROUD, TOP + 0.04
    band(model, fr, TOP - 0.03, top)
    for side, wall, at, w in (
            ("s", -1.12 + d, (OUTER - 1.22) / 2, OUTER + 1.22),
            ("back p", -1.22 + d, (END - 1.12) / 2, END + 1.12),
            ("back s", INNER - d, (0.11 + OUTER) / 2, OUTER - 0.11),
            ("back s", END - d, (0.11 - 1.22) / 2, 1.33),
            ("p", OUTER - d, (INNER - 1.12) / 2, INNER + 1.12),
            ("p", 0.11 - d, (END + INNER) / 2, END - INNER)):
        on_wall(model, fr, side, wall, [at], w - 2 * d, TOP, top - 0.004,
                navy(side), 0.004)


def arrow(model, fr, wall, a, b, z, colour, *, off=0.012, h=0.055):
    """An arrow along `p` from `a` to `b` on the wall that faces `+s`."""
    neck = b - (0.13 if b > a else -0.13)
    inside = fr.world(wall - 1, a, z)
    for points in (((a, -0.5), (neck, -0.5), (neck, 0.5), (a, 0.5)),
                   ((neck, -1.0), (b, 0.0), (neck, 1.0))):
        add_face(model, [fr.world(wall + off, p, z + h * k)
                         for p, k in points], colour, outward=inside)


def roller(model, fr, side, wall, at, w, *, slats=False):
    on_wall(model, fr, side, wall, [at], w + 0.03, SLAB, SLAB + 0.215,
            (60, 60, 62), 0.006)
    on_wall(model, fr, side, wall, [at], w, SLAB, SLAB + 0.2, navy(side),
            0.01)
    if slats:
        for k in range(4):
            z = SLAB + 0.03 + 0.045 * k
            on_wall(model, fr, side, wall, [at], w - 0.04, z, z + 0.014,
                    shade(NAVY, 1.7), 0.014)


def solar(model, f):
    """A collector tilted towards `+s`, on two legs behind."""
    plan = [(a, b, TOP + (0.1 if a < 0 else 0.02))
            for a, b in rect(-0.06, 0.06, -0.07, 0.07)]
    add_solid(model, [f.world(*q) for q in plan],
              [f.world(a, b, z + 0.02) for a, b, z in plan], (46, 58, 58))
    for b in (-0.055, 0.055):
        limb(model, f, [(-0.05, b, TOP), (-0.05, b, TOP + 0.1)], 0.016,
             (30, 34, 34))


def on_roof(model, fr):
    for s in (-0.28, -0.54, -0.8):
        for p in (-0.92, -0.69, -0.46):
            solar(model, along(fr, s, p))
    white = (250, 250, 250)
    for s, p, a in ((0.95, -1.02, 0), (-0.92, 0.35, 90)):
        f = along(fr, s, p, a)
        add_block(model, f, -0.17, 0.17, -0.07, 0.07, TOP, TOP + 0.09, white)
        on_wall(model, f, "s", 0.17, [0.0], 0.09, TOP + 0.02, TOP + 0.07,
                (60, 60, 62))
    for s, p in ((0.95, -0.15), (-0.28, 0.95)):
        add_block(model, fr, s - 0.14, s + 0.14, p - 0.14, p + 0.14, TOP,
                  TOP + 0.008, (136, 119, 108))
    # Ducts across the left arm, a mast on the right one.
    for p0, p1, s in ((-1.18, -0.75, 0.3), (-1.18, -0.72, 0.52)):
        limb(model, fr, [(s, p0, TOP + 0.03), (s, p1, TOP + 0.03)], 0.018,
             (110, 106, 104))
        add_block(model, fr, s - 0.045, s + 0.045, p1 - 0.05, p1 + 0.05, TOP,
                  TOP + 0.045, (40, 40, 42))
    add_block(model, fr, 0.36, 0.44, -1.1, -1.02, TOP, TOP + 0.05,
              (150, 100, 76))
    f = along(fr, -0.19, 0.45)
    ring_solid(model, f, rect(-0.075, 0.075, -0.075, 0.075), TOP,
               rect(-0.03, 0.03, -0.03, 0.03), TOP + 0.07, TRIM)
    limb(model, f, [(0.0, 0.0, TOP), (0.0, 0.0, TOP + 0.27)], 0.03,
         (40, 40, 42))
    limb(model, f, [(0.0, 0.0, TOP + 0.27), (0.0, 0.0, TOP + 0.3)], 0.03,
         LAMP_RED)


def warehouse():
    model = Model()
    fr, hs, hp = YARD_PLOT
    add_block(model, fr, -hs, hs, -hp, hp, 0.0, SLAB, (210, 207, 200),
              top_shader=yard(fr, FLOOR, blotch=0.03, grain=0.06),
              side_shader=weathered((214, 211, 204), (196, 192, 186)))
    coat = sheeting(fr, WALL, pitch=0.3, depth=0.03)
    for s0, s1, p0, p1 in ((-1.12, END, -1.22, 0.11),
                           (-1.12, INNER, 0.11, OUTER)):
        add_block(model, fr, s0, s1, p0, p1, SLAB, TOP, WALL,
                  side_shader=coat, top_shader=gravel(fr, ROOF))
    band(model, fr, 0.34, 0.385)
    parapet(model, fr)

    # The yard's doors, the windows and louvres over them.
    for at, w in ((0.86, 0.34), (0.35, 0.34)):
        roller(model, fr, "back p", 0.11, at, w)
    for at, w, slats in ((0.38, 0.32, False), (0.85, 0.34, True)):
        roller(model, fr, "s", INNER, at, w, slats=slats)
    high = dict(w=0.09, z0=0.42, z1=0.52)
    on_wall(model, fr, "back p", 0.11, [0.98], colour=WINDOW_GREY, **high)
    for at in (0.58, 0.29):
        for z in (0.42, 0.455, 0.49):
            on_wall(model, fr, "back p", 0.11, [at], 0.14, z, z + 0.022,
                    LOUVRE)
    on_wall(model, fr, "s", INNER, (0.37, 0.83), colour=WINDOW_GREY, **high)
    # The offices, at the end of the right arm and along the left one.
    for side, wall, up, down, doors, panels in (
            ("back p", OUTER, (-0.29, -0.55, -0.82), [-0.29], [-0.67],
             [-0.94]),
            ("p", -1.22, (-0.81, -0.55, -0.28, 0.13, 0.44, 0.77, 1.02),
             (-0.28, 0.13, 0.44, 1.02), (-0.68, 0.63), (-0.92, 0.77))):
        on_wall(model, fr, side, wall, up, colour=WINDOW_GREY, **high)
        on_wall(model, fr, side, wall, down, 0.09, 0.19, 0.27, WINDOW_GREY)
        on_wall(model, fr, side, wall, doors, 0.1, SLAB, 0.29, (52, 52, 54))
        on_wall(model, fr, side, wall, panels, 0.13, 0.17, 0.27, TRIM)
    # The loading doors behind.
    for at in (-0.94, -0.5, -0.06, 0.38, 0.83):
        roller(model, fr, "back s", -1.12, at, 0.32, slats=True)
        on_wall(model, fr, "back s", -1.12, [at], colour=WINDOW_GREY, **high)

    # What the end of the left arm says.
    for text, at, z, a, b in (("GOODS", -0.77, 0.408, -0.34, 0.05),
                              ("OFFICE", -0.33, 0.15, -0.68, -1.09)):
        wall_sign(model, fr, text, "s", END, at, z, dot=0.0205, ink=INK,
                  board=None, off=0.01, bold=True)
        arrow(model, fr, END, a, b, z + 0.075, INK)
    on_roof(model, fr)
    return model
