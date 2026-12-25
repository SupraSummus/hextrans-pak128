"""FORT_FUN: a street of the Wild West behind a plank stockade: a saloon
between two sheds, a turquoise mansion and two barns with false fronts."""
from __future__ import annotations

from functools import partial

from tools.threed.building_kit import ground
from tools.threed.plot import gabled, lathe, limb, on_wall
from tools.threed.props import (
    along, flat_block, plot_of, rect, ring_solid, shade, wheel)
from tools.threed.render import Model
from tools.threed.solids import add_block, add_face, add_roof
from tools.threed.textures import masonry, roofing, sheeting, yard

DIMS = (2, 2)
PLOT = plot_of(DIMS, (120, 1.24, 1.24))
# Boards that each have their own shade.
planks = partial(masonry, h=99.0, w=0.032, vary=0.7, joint=1.0)
shingles = partial(roofing, course=0.035, tab=0.05, vary=0.18)
WOOD, RIM, WEATHERED = (134, 100, 80), (206, 160, 146), (140, 134, 124)
PINK, SLATE = (196, 144, 122), (136, 136, 162)
ORANGE, POST = (224, 160, 84), (236, 140, 82)
TURQUOISE, TAN, BRICK = (62, 206, 204), (178, 134, 82), (178, 92, 58)
GLASS, FRAME, DOOR = (226, 226, 232), (178, 100, 34), (24, 38, 78)
SIDES = ("p", "back p", "s", "back s")


def lights(model, fr, side, at, ts, z, *, h=0.12, off=0.006):
    """Tall panes in orange frames."""
    on_wall(model, fr, side, at, ts, 0.056, z - 0.015, z + h + 0.02, FRAME, off)
    on_wall(model, fr, side, at, ts, 0.032, z, z + h, GLASS, off + 0.004)


def stockade(model, fr):
    o, t, h = 1.235, 0.03, 0.25
    wall = planks(fr, WOOD)
    for a in ((-o, -0.12, -o, -o + t), (0.17, o, -o, -o + t),
              (-o, o, o - t, o), (-o, -o + t, -o, o), (o - t, o, -o, o)):
        add_block(model, fr, *a, 0.0, h, WOOD, side_shader=wall)
        add_block(model, fr, *a, h, h + 0.014, RIM)
    for s in (-0.23, 0.2):
        limb(model, fr, [(s, -o + 0.06, 0.0), (s, -o + 0.06, 0.62)], 0.045,
             (108, 80, 66))
    add_block(model, fr, -0.27, 0.24, -o + 0.04, -o + 0.075, 0.6, 0.7,
              (118, 88, 72), side_shader=planks(fr, (118, 88, 72)))
    for s in (-1.115, 1.115):
        look_out(model, fr, s, -1.115)


def look_out(model, fr, s, p):
    """A plank tower, open under its little roof."""
    w, wall = 0.12, planks(fr, WOOD)
    ring_solid(model, fr, rect(s - w, s + w, p - w, p + w), 0.0,
               rect(s - w, s + w, p - w, p + w), 0.45, (255, 226, 160),
               side_color=WOOD, side_shader=wall)
    for a in ((s - w, s + w, p - w, p - w + 0.02),
              (s - w, s + w, p + w - 0.02, p + w),
              (s - w, s - w + 0.02, p - w, p + w),
              (s + w - 0.02, s + w, p - w, p + w)):
        add_block(model, fr, *a, 0.44, 0.53, WOOD, side_shader=wall,
                  top_shader=planks(fr, RIM))
    for a in (-w + 0.012, w - 0.012):
        for b in (-w + 0.012, w - 0.012):
            limb(model, fr, [(s + a, p + b, 0.5), (s + a, p + b, 0.72)], 0.018,
                 (62, 44, 40))
    hipped(model, fr, s - 0.14, s + 0.14, p - 0.14, p + 0.14, 0.7, 0.81, 0.14,
           PINK)


def hipped(model, fr, s0, s1, p0, p1, eave, ridge, run, colour, coat=shingles):
    """A roof that rises from every side to a ridge or a point, `run`
    from the eaves."""
    ring = rect(s0, s1, p0, p1)
    top = rect(s0 + run, s1 - run, p0 + run, p1 - run)
    low = fr.world((s0 + s1) / 2, (p0 + p1) / 2, eave - 1)
    for k in range(4):
        j = (k + 1) % 4
        f = along(fr, *ring[k], 90 * k)
        add_face(model, [fr.world(*ring[k], eave), fr.world(*ring[j], eave),
                         fr.world(*top[j], ridge), fr.world(*top[k], ridge)],
                 colour, outward=low, shader=coat(f, colour))
    add_face(model, [fr.world(*q, ridge) for q in top], colour, outward=low)
    add_face(model, [fr.world(*q, eave) for q in ring], shade(colour, 0.6),
             outward=fr.world(*ring[0], ridge + 1))


def stoop(model, fr, side, p0, p1, h, *, deck=0.04, roof=(138, 142, 152),
          depth=0.2, posts=3, post=(112, 84, 62)):
    """A porch along the wall at `side` that faces the street, `side`
    `(s, 1)` or `(s, -1)`: its floor, its awning `h` high on posts."""
    s, d = side
    a, b = sorted((s, s + d * depth))
    add_block(model, fr, a, b, p0, p1, 0.0, deck, (84, 92, 118),
              top_shader=sheeting(fr, (84, 92, 118), pitch=0.05))
    turn = along(fr, s, (p0 + p1) / 2, -90 * d)
    half = (p1 - p0) / 2
    add_roof(model, along(turn, 0, 0, 180), -half, half, -depth - 0.02, 0.0,
             h, h + 0.06, 0.014, roof,
             shader=sheeting(fr, roof, pitch=0.05, depth=0.2))
    for k in range(posts):
        q = p0 + 0.02 + (p1 - p0 - 0.04) * k / (posts - 1)
        limb(model, fr, [(b if d > 0 else a, q, deck),
                         (b if d > 0 else a, q, h)], 0.018, post)


def shed(model, fr, s0, s1, p0, p1, top):
    """A weathered shed, its flat roof behind a parapet."""
    wall = planks(fr, WEATHERED)
    flat_block(model, fr, s0, s1, p0, p1, top, wall, roof=PINK, parapet=0.05,
               wall_colour=WEATHERED)
    for side, at, a, b in (("p", p0, s0, s1), ("back p", p1, s0, s1),
                           ("back s", s0, p0, p1)):
        lights(model, fr, side, at, (a + (b - a) * 0.28, a + (b - a) * 0.72),
               0.12)


def saloon(model, fr):
    s0, s1, p0, p1 = -1.1, -0.6, -0.36, 0.26
    boards = sheeting(fr, ORANGE, pitch=0.03, depth=0.1)
    gabled(model, fr, s0, s1, p0, p1, 0.55, 0.81, ORANGE, SLATE, ridge_on="p",
           coat=boards, over=0.015, tiles=shingles)
    add_block(model, fr, s1, s1 + 0.03, p0, p1, 0.0, 0.72, ORANGE,
              side_shader=boards)
    add_block(model, fr, s1 - 0.005, s1 + 0.035, p0 - 0.005, p1 + 0.005, 0.72,
              0.735, (255, 222, 170))
    front = s1 + 0.03
    for z in (0.08, 0.42):
        lights(model, fr, "s", front, (-0.27, 0.06, 0.18), z)
        on_wall(model, fr, "s", front, (-0.12,), 0.08, z - 0.04, z + 0.16, DOOR)
        lights(model, fr, "back s", s0, (-0.2, 0.1), z)
        lights(model, fr, "p", p0, (-0.72, -0.98), z + 0.02)
        lights(model, fr, "back p", p1, (-0.72, -0.98), z + 0.02)
    out = s1 + 0.24
    stoop(model, fr, (front, 1), p0, p1, 0.57, depth=0.2, posts=5, post=POST)
    # The balcony halfway up.
    add_block(model, fr, front, out, p0, p1, 0.28, 0.3, (128, 98, 100))
    for a in ((out - 0.012, out, p0, p1), (front, out, p0, p0 + 0.012),
              (front, out, p1 - 0.012, p1)):
        add_block(model, fr, *a, 0.28, 0.37, (58, 84, 104),
                  side_shader=sheeting(fr, (58, 84, 104), pitch=0.05))
    add_block(model, fr, -0.8, -0.75, 0.02, 0.07, 0.7, 0.93, FRAME)
    add_block(model, fr, -0.805, -0.745, 0.015, 0.075, 0.93, 0.96, (84, 66, 58))


def mansion(model, fr):
    """Turquoise, a mansard over its cornice, a turret at the corner."""
    s0, s1, p0, p1 = -0.6, 0.19, 0.74, 1.18
    trim, white = (150, 92, 48), (240, 240, 236)
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.24, shade(TURQUOISE, 0.86))

    def cornice(a, b, c, d, z):
        for k, colour in enumerate((trim, TAN, trim, TAN)):
            o = 0.012 + 0.008 * k
            add_block(model, fr, a - o, b + o, c - o, d + o, z + 0.012 * k,
                      z + 0.012 * (k + 1), colour)
    cornice(s0, s1, p0, p1, 0.24)
    e = 0.05
    ring_solid(model, fr, rect(s0, s1, p0, p1), 0.288,
               rect(s0 + e, s1 - e, p0 + e, p1 - e), 0.5, TURQUOISE)
    cornice(s0 + e, s1 - e, p0 + e, p1 - e, 0.48)
    smooth = partial(roofing, course=0.03, tab=0.05, vary=0.06)
    hipped(model, fr, s0, s1, p0, p1, 0.525, 0.655, 0.21, BRICK, smooth)
    for side, at, ts in (("p", p0, (-0.24, -0.02)), ("s", s1, (0.85, 1.05)),
                         ("back p", p1, (-0.45, -0.22, 0.03)),
                         ("back s", s0, (0.95,))):
        lights(model, fr, side, at, ts, 0.07)
        for t in ts:
            # A dormer stands out of the sloping mansard.
            s, p = (t, at) if side.endswith("p") else (at, t)
            on = {"p": (0, 1), "back p": (0, -1), "s": (-1, 0),
                  "back s": (1, 0)}[side]
            s, p = s + 0.035 * on[0], p + 0.035 * on[1]
            add_block(model, fr, s - 0.04, s + 0.04, p - 0.04, p + 0.04, 0.29,
                      0.44, trim)
            add_block(model, fr, s - 0.046, s + 0.046, p - 0.046, p + 0.046,
                      0.43, 0.45, shade(trim, 0.8))
            face = at - 0.005 * (on[0] + on[1])
            on_wall(model, fr, side, face, (t,), 0.036, 0.315, 0.41, white,
                    0.004)
    # The turret, its bell of a roof under a cream cap.
    s, p = -0.46, 0.7
    for a in (-0.08, 0.08):
        for b in (-0.08, 0.08):
            limb(model, fr, [(s + a, p + b, 0.0), (s + a, p + b, 0.24)], 0.022,
                 shade(TURQUOISE, 0.8))
    add_block(model, fr, s - 0.03, s + 0.03, p - 0.015, p + 0.06, 0.0, 0.2,
              (150, 66, 48))
    cornice(s - 0.1, s + 0.1, p - 0.1, p + 0.1, 0.23)

    def tier(w0, z0, w1, z1, colour):
        ring_solid(model, fr, rect(s - w0, s + w0, p - w0, p + w0), z0,
                   rect(s - w1, s + w1, p - w1, p + w1), z1, colour)
    tier(0.085, 0.278, 0.085, 0.4, (78, 180, 164))
    tier(0.125, 0.39, 0.12, 0.415, BRICK)
    tier(0.105, 0.415, 0.075, 0.5, TURQUOISE)
    tier(0.08, 0.5, 0.078, 0.51, trim)
    tier(0.07, 0.51, 0.045, 0.58, TURQUOISE)
    tier(0.055, 0.58, 0.05, 0.6, (250, 214, 150))
    for side, at, t in (("p", p - 0.085, s), ("back s", s - 0.085, p),
                        ("s", s + 0.085, p)):
        on_wall(model, fr, side, at, (t - 0.04, t + 0.04), 0.03, 0.29, 0.38,
                white)
    # The higher wing behind, and the black flues.
    a, b, c, d = -0.72, -0.34, 0.96, 1.2
    add_block(model, fr, a, b, c, d, 0.0, 0.52, shade(TURQUOISE, 0.86))
    cornice(a, b, c, d, 0.5)
    lights(model, fr, "back p", d, (-0.62, -0.44), 0.34)
    lights(model, fr, "back s", a, (1.08,), 0.34)
    lights(model, fr, "back s", a, (1.08,), 0.1)
    hipped(model, fr, a - 0.04, b + 0.04, c - 0.04, d + 0.04, 0.548, 0.65, 0.15,
           (170, 64, 46), smooth)
    for s, p, z in ((-0.36, 0.95, 0.66), (0.1, 0.9, 0.55), (-0.02, 1.12, 0.6)):
        lathe(model, fr, s, p, [
            (z, 0.028, (44, 26, 24)), (z + 0.09, 0.034, (44, 26, 24)),
            (z + 0.1, 0.014, (44, 26, 24)), (z + 0.18, 0.024, (44, 26, 24)),
            (z + 0.2, 0.012, (70, 60, 60)), (z + 0.23, 0.0, None)], n=8)


def barn(model, fr, p0, p1, roof, front):
    """A plank barn along `s`, a false front `front` high on the street."""
    s0, s1 = 0.5, 1.1
    wall = planks(fr, WEATHERED, w=0.026)
    gabled(model, fr, s0, s1, p0, p1, 0.4, 0.57, WEATHERED, roof, ridge_on="s",
           coat=wall, over=0.02, tiles=shingles)
    mid, step = (p0 + p1) / 2, (p1 - p0) / 6
    # The front steps up to its middle.
    for a, b, z in ((p0, p1, front - 0.12), (mid - 2 * step, mid + 2 * step,
                                            front)):
        add_block(model, fr, s0 - 0.035, s0, a, b, 0.0, z, WEATHERED,
                  side_shader=wall, top_shader=planks(fr, (220, 176, 150)))
    lights(model, fr, "s", s1, (p0 + step, p1 - step), 0.14)
    lights(model, fr, "back s", s0 - 0.035, (p0 + step, p1 - step), 0.1)
    on_wall(model, fr, "back s", s0 - 0.035, (mid,), 0.08, 0.04, 0.2, DOOR)
    lights(model, fr, "back s", s0 - 0.035, (mid,), 0.42)
    for side, at in (("p", p0), ("back p", p1)):
        lights(model, fr, side, at, (0.7, 0.95), 0.16)
    add_block(model, fr, 0.86, 0.91, mid + 0.02, mid + 0.07, 0.48, 0.73, FRAME)
    add_block(model, fr, 0.855, 0.915, mid + 0.015, mid + 0.075, 0.73, 0.75,
              (246, 244, 240))
    stoop(model, fr, (s0 - 0.035, -1), p0, p1 - 0.02, 0.3, depth=0.17,
          post=POST)


def horse(model, fr, s, p, a, colour):
    f = along(fr, s, p, a)
    dark = shade(colour, 0.7)
    add_block(model, f, -0.085, 0.075, -0.028, 0.028, 0.085, 0.15, colour)
    for d in (-0.072, 0.06):
        for q in (-0.018, 0.018):
            limb(model, f, [(d, q, 0.0), (d, q, 0.09)], 0.017, dark)
    limb(model, f, [(0.065, 0, 0.14), (0.12, 0, 0.22)], 0.036, colour)
    limb(model, f, [(0.11, 0, 0.215), (0.16, 0, 0.19)], 0.028, colour)
    limb(model, f, [(-0.085, 0, 0.14), (-0.11, 0, 0.06)], 0.015, dark)


def coach(model, fr):
    """The red stage coach with its cream top, two horses before it."""
    f = along(fr, -0.2, -0.36, -84)
    red = (176, 20, 14)
    for x, r in ((-0.09, 0.058), (0.13, 0.045)):
        for q in (-0.075, 0.075):
            wheel(model, f, x, q, r, (150, 130, 100), w=0.014)
    add_block(model, f, -0.13, 0.17, -0.03, 0.03, 0.055, 0.075, (60, 40, 34))
    ring_solid(model, f, rect(-0.12, 0.08, -0.05, 0.05), 0.07,
               rect(-0.15, 0.11, -0.06, 0.06), 0.22, red)
    for side in ("p", "back p"):
        on_wall(model, f, side, -0.055 if side == "p" else 0.055,
                (-0.07, 0.03), 0.055, 0.14, 0.2, (40, 60, 56), 0.004)
    add_block(model, f, 0.1, 0.17, -0.05, 0.05, 0.1, 0.13, red)
    ring_solid(model, f, rect(-0.17, 0.13, -0.075, 0.075), 0.22,
               rect(-0.15, 0.11, -0.055, 0.055), 0.25, (255, 232, 168))
    limb(model, f, [(0.17, 0, 0.07), (0.5, 0, 0.1)], 0.012, (84, 60, 44))
    horse(model, f, 0.36, 0.06, 0, (92, 50, 58))
    horse(model, f, 0.4, -0.07, 0, (66, 46, 38))


def fort():
    model = Model()
    fr = PLOT[0]
    ground(model, PLOT, yard(
        fr, (142, 158, 78), blotch=0.44, grain=0.5, zones=(
            (-0.38, 0.32, -1.24, 0.7, (152, 160, 92)),),
        discs=((0.5, 0.98, 0.09, (206, 208, 176)),)))
    stockade(model, fr)
    shed(model, fr, -1.06, -0.62, -0.95, -0.4, 0.4)
    add_block(model, fr, -0.62, -0.59, -0.95, -0.4, 0.0, 0.5, WEATHERED,
              side_shader=planks(fr, WEATHERED))
    lights(model, fr, "s", -0.59, (-0.86, -0.72), 0.08)
    on_wall(model, fr, "s", -0.59, (-0.55,), 0.09, 0.04, 0.22, (74, 40, 24))
    stoop(model, fr, (-0.59, 1), -0.95, -0.4, 0.29)
    shed(model, fr, -1.1, -0.68, 0.32, 0.92, 0.47)
    lights(model, fr, "s", -0.68, (0.46, 0.62), 0.16)
    saloon(model, fr)
    mansion(model, fr)
    barn(model, fr, -0.82, -0.29, (132, 138, 126), 0.68)
    barn(model, fr, -0.27, 0.34, (142, 138, 164), 0.74)
    coach(model, fr)
    # The yard behind the barns: a green stage, a trough, the gallows.
    green = (118, 140, 122)
    add_block(model, fr, 0.62, 1.0, 0.72, 1.02, 0.05, 0.12, green,
              side_color=(58, 70, 62))
    for s in (0.64, 0.98):
        for p in (0.74, 1.0):
            limb(model, fr, [(s, p, 0.0), (s, p, 0.06)], 0.04, (44, 50, 46))
    add_block(model, fr, 0.78, 0.86, 0.85, 0.89, 0.12, 0.126, (22, 28, 24))
    limb(model, fr, [(0.36, 1.0, 0.0), (0.36, 1.0, 0.3), (0.36, 1.12, 0.3),
                     (0.36, 1.12, 0.12)], 0.022, FRAME)
    return model
