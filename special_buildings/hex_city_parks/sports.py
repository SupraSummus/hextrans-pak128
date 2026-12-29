"""The sports grounds: tennis courts, rugby and football pitch.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right; on the football pitch they point to the lower and the
upper right.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import ground
from tools.threed.plot import gateway, netting, on_wall, wall_sign
from tools.threed.props import along, person, plot_of
from tools.threed.render import Model
from tools.threed.shaders import cell_noise
from tools.threed.sights import parasol
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_solid, limb, rect)
from tools.threed.special_colours import LAMP_WHITE, WINDOW
from tools.threed.textures import stripes, thawed, yard
from tools.threed.trees import MOUND, poplar, tree

from .lorry import pickup

WHITE, BLUE, NET = (310, 314, 308), (22, 62, 190), (104, 150, 124)
BLACK, DOOR = (52, 52, 56), (170, 108, 36)
LAWN, CHALK = (112, 136, 48), (206, 216, 178)
FOOTBALL = plot_of((2, 2), (120, 1.02, 1.25))
RUGBY = plot_of((3, 2), (120, 1.25, 1.87))
TENNIS = plot_of((2, 2))


# --- Pitches ------------------------------------------------------------------

def box_lines(s0, s1, p0, p1, w=0.02, colour=CHALK):
    return [(s0, p0, s1, p0, w, colour), (s1, p0, s1, p1, w, colour),
            (s1, p1, s0, p1, w, colour), (s0, p1, s0, p0, w, colour)]


def arc(s, p, r, a0=0.0, a1=360.0, n=16):
    pts = [(s + r * math.cos(t), p + r * math.sin(t))
           for t in np.radians(np.linspace(a0, a1, n + 1))]
    return [(*a, *b, 0.02, CHALK) for a, b in zip(pts, pts[1:])]


def turf(fr, box, lines, ground, *, pitch, worn=()):
    """`ground` with a pitch mown in bands across `p`, bare earth where it
    is `worn`, `(s, p, r_s, r_p)`, and chalk lines."""
    s0, s1, p0, p1 = box
    mown = stripes(fr, (116, 148, 48), (84, 108, 34), pitch=pitch, along="p")
    chalk = yard(fr, (0, 0, 0), lines=lines, blotch=0, grain=0)
    mud = np.array((92, 74, 36), float)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = ground(wx, wy, sx, sy, wz)
        s, p = fr.local(wx, wy)
        on = (s > s0) & (s < s1) & (p > p0) & (p < p1)
        rgb[on] = mown(wx, wy, sx, sy, wz)[0][on]
        for a, b, rs, rp in worn:
            t = np.clip(1 - ((s - a) / rs) ** 2 - ((p - b) / rp) ** 2, 0, 0.36)
            t = t[:, None]
            rgb = rgb * (1 - t) + mud * t
        over = chalk(wx, wy, sx, sy, wz)[0]
        on = over.sum(1) > 1
        rgb[on] = over[on]
        return rgb, keep

    def tufts(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        return (s > s0) & (s < s1) & (p > p0) & (p < p1) \
            & (cell_noise(sx, sy) < 0.12)
    return thawed(shader, tufts)


def corner_flag(model, fr, s, p):
    limb(model, fr, [(s, p, 0.0), (s, p, 0.07)], 0.014, (50, 46, 30))
    add_block(model, fr, s - 0.018, s + 0.018, p - 0.01, p + 0.01, 0.065, 0.095,
              (255, 220, 20))


def net(model, fr, a, b, h, colour=NET, *, posts=0.3, z0=0.0):
    netting(model, fr, [a, b], h, colour, step=posts, z0=z0)


def pale(model, fr, points, colour, h=0.1, every=0.045):
    """A fence of pales under one rail through `points`."""
    for a, b in zip(points, points[1:]):
        n = round(math.dist(a, b) / every)
        for k in range(n + 1):
            s, p = (a[i] + (b[i] - a[i]) * k / n for i in (0, 1))
            limb(model, fr, [(s, p, 0.0), (s, p, h)], 0.013, colour)
        limb(model, fr, [(*a, h * 0.85), (*b, h * 0.85)], 0.016, colour)


def floodlight(model, fr, s, p, h, colour, ds=0.06):
    limb(model, fr, [(s, p, 0.0), (s, p, h)], 0.017, colour)
    add_block(model, fr, *sorted((s, s + ds)), p - 0.018, p + 0.018, h - 0.02,
              h + 0.012, LAMP_WHITE, side_color=colour)


# --- Football -----------------------------------------------------------------

def dugout(model, s, p):
    """A bench under a curved glazed shelter that opens to the pitch."""
    fr = FOOTBALL[0]
    out = math.copysign(1, s)
    frame, glass = (52, 88, 190), (150, 178, 204)
    a, b = p - 0.18, p + 0.18
    back, front = s + 0.05 * out, s - 0.03 * out
    for q in np.linspace(a, b, 4):
        limb(model, fr, [(back, q, 0.0), (back, q, 0.1), (front, q, 0.13)],
             0.014, frame)
    for z in (0.03, 0.1):
        limb(model, fr, [(back, a, z), (back, b, z)], 0.014, frame)
    limb(model, fr, [(front, a, 0.13), (front, b, 0.13)], 0.014, frame)
    for pane in ([(back, a, 0.03), (back, b, 0.03), (back, b, 0.1),
                  (back, a, 0.1)],
                 [(back, a, 0.1), (back, b, 0.1), (front, b, 0.13),
                  (front, a, 0.13)]):
        pts = [fr.world(*q) for q in pane]
        for face in (pts, pts[::-1]):
            add_face(model, face, glass)
    add_block(model, fr, s - 0.01, s + 0.025, a + 0.02, b - 0.02, 0.025, 0.04,
              frame)


def football():
    model = Model()
    fr, hs, hp = FOOTBALL
    a, b = 0.745, 1.1
    lines = box_lines(-a, a, -b, b) + [(-a, 0, a, 0, 0.02, CHALK)]
    lines += arc(0, 0, 0.115)
    for k in (-1, 1):
        q = k * 0.83
        lines += [(-0.41, k * b, -0.41, q, 0.02, CHALK),
                  (0.41, k * b, 0.41, q, 0.02, CHALK),
                  (-0.41, q, 0.41, q, 0.02, CHALK)]
        lines += arc(0, q, 0.13, *((180, 360) if k > 0 else (0, 180)))
    ground(model, FOOTBALL, turf(
        fr, (-a, a, -b, b), lines, yard(fr, LAWN, blotch=0.3, grain=0.25),
        pitch=0.06, worn=((0.0, 0.3, 0.42, 0.75), (0, -0.55, 0.3, 0.35),
                          (0, 1.04, 0.22, 0.1), (0, -1.04, 0.4, 0.1),
                          (0, 0, 0.09, 0.09))))
    for k in (-1, 1):
        for s in (-a, a):
            corner_flag(model, fr, s, k * b)
        for s in (-0.17, 0.17):
            limb(model, fr, [(s, k * b, 0.0), (s, k * b, 0.13),
                             (s, k * 1.16, 0.12), (s, k * 1.19, 0.0)], 0.018,
                 WHITE)
        limb(model, fr, [(-0.17, k * b, 0.13), (0.17, k * b, 0.13)], 0.018,
             WHITE)
        net(model, fr, (-0.17, k * 1.17), (0.17, k * 1.17), 0.12, WHITE)
        net(model, fr, (-0.65, k * 1.225), (0.65, k * 1.225), 0.25)
        for p in (-0.24, 0.23):
            dugout(model, k * 0.87, p)
    pale(model, fr, [*rect(0.02 - hs, hs - 0.02, 0.02 - hp, hp - 0.02),
                     (0.02 - hs, 0.02 - hp)], WHITE, h=0.07, every=0.08)
    return model


# --- Rugby --------------------------------------------------------------------

def shed_roof(model, fr, box, low, high, colour):
    """A ribbed roof that falls from `high` at the back to `low` at `+s`."""
    over = 0.04
    s0, s1, p0, p1 = box
    base = rect(s0 - over, s1 + over, p0 - over, p1 + over)
    heights = (high, low, low, high) if base[0][0] != base[1][0] else (
        high, high, low, low)
    top = [fr.world(s, p, z + 0.02) for (s, p), z in zip(base, heights)]
    add_solid(model, [(*q[:2], q[2] - 0.02) for q in top], top, colour,
              top_shader=stripes(fr, colour, (86, 86, 90), pitch=0.035))


def club_house(model, box, h):
    fr = RUGBY[0]
    s0, s1, p0, p1 = box
    add_block(model, fr, *box, 0.0, h, WHITE)
    shed_roof(model, fr, box, h, h + 0.05, BLACK)
    for side, wall in (("s", s1), ("back s", s0)):
        on_wall(model, fr, side, wall, [p0 + d for d in (
            0.05, 0.11, 0.17, 0.42, 0.48, 0.54, 0.6)], 0.035, 0.08, 0.15,
                WINDOW)
        for p in (p0 + 0.25, p0 + 0.34):
            gateway(model, fr, side, wall, p, 0.06, 0.15, leaf=DOOR, frame=DOOR)
    for side, wall in (("back p", p1), ("p", p0)):
        on_wall(model, fr, side, wall, (s0 + 0.2, s0 + 0.25), 0.025, 0.07, 0.13,
                WINDOW)
        gateway(model, fr, side, wall, s0 + 0.06, 0.07, 0.15, leaf=DOOR,
                frame=DOOR)
    limb(model, fr, [(s0 + 0.1, p0 + 0.08, h), (s0 + 0.1, p0 + 0.08, h + 0.16)],
         0.016, (150, 154, 158))


def terrace(model):
    """Planks for the spectators, rising to a rail along the road."""
    fr = RUGBY[0]
    planks, edge = (150, 70, 62), (104, 62, 50)
    for k in range(5):
        s = 0.78 + 0.052 * k
        add_block(model, fr, s, s + 0.056, -0.86, 0.3, 0.0, 0.03 + 0.024 * k,
                  (104, 52, 48) if k % 2 else planks, side_color=edge)
    for k in range(11):
        p = -0.86 + 0.116 * k
        limb(model, fr, [(1.04, p, 0.0), (1.04, p, 0.17)], 0.014, BLUE)
    for z in (0.12, 0.165):
        limb(model, fr, [(1.04, -0.86, z), (1.04, 0.3, z)], 0.014, BLUE)


def rugby():
    model = Model()
    fr, hs, hp = RUGBY
    s0, s1, p0, p1 = -0.93, 0.42, -1.26, 1.12
    grid = [(s0, p, s1, p, 0.02, CHALK) for p in (-0.72, -0.08, 0.5)]
    ground(model, RUGBY, turf(
        fr, (s0, s1, p0, p1),
        box_lines(s0 - 0.14, s1 + 0.2, p0 - 0.15, p1 + 0.2)
        + box_lines(s0, s1, p0, p1) + grid,
        yard(fr, LAWN, blotch=0.3, grain=0.25, zones=(
            (0.66, hs, -hp, -1.0, (84, 86, 90)),
            (1.13, hs, -1.0, hp, (160, 162, 148)))),
        pitch=0.068))
    for s in (s0, s1):
        for p in (p0, p1):
            corner_flag(model, fr, s, p)
    mesh_, high = (112, 106, 62), (190, 176, 150)
    for p, out in ((p0, -1), (p1, 1)):
        for s in (-0.34, -0.08):
            limb(model, fr, [(s, p, 0.0), (s, p, 0.09)], 0.026, (255, 84, 84))
            limb(model, fr, [(s, p, 0.09), (s, p, 0.65)], 0.018, WHITE)
        limb(model, fr, [(-0.34, p, 0.18), (-0.08, p, 0.18)], 0.016, WHITE)
        q = p + 0.26 * out
        net(model, fr, (-0.92, q), (0.42, q), 0.22, mesh_, posts=0.7)
        net(model, fr, (-0.55, q), (0.02, q), 0.41, high, posts=0.6, z0=0.22)
        for a, b, z0, z1 in ((-0.92, 0.42, 0.0, 0.22), (-0.55, 0.02, 0.22, 0.41)):
            limb(model, fr, [(a, q, z0), (a, q, z1), (b, q, z1), (b, q, z0)],
                 0.016, BLUE)
        for s in (-0.9, -0.48, -0.05, 0.36):
            poplar(model, fr, s, p + (0.52 if out > 0 else -0.38), 0.84,
                   0.12, (74, 156, 14))
    e = hp - 0.02
    pale(model, fr, [(0.66, -1.03), (0.66, -e), (-hs, -e), (-hs, e),
                     (1.13, e), (1.13, -1.0), (0.66, -1.0)], BLUE)
    terrace(model)
    for p in (-0.76, 0.34):
        floodlight(model, fr, 0.76, p, 0.47, (30, 66, 170), -0.06)
    club_house(model, (0.82, 1.15, 0.72, 1.38), 0.18)
    pickup(model, along(fr, 0.97, -1.29), (240, 242, 250), (210, 212, 222))
    return model


# --- Tennis -------------------------------------------------------------------

def court(s, p, half=0.37):
    """Lines of a court whose net stands at `s`."""
    w, c = 0.017, (240, 226, 210)
    return [*box_lines(s - 0.57, s + 0.57, p - half, p + half, w, c),
            *((s - 0.57, p + q, s + 0.57, p + q, w, c)
              for q in (0.06 - half, half - 0.06)),
            *((s + q, p + 0.06 - half, s + q, p + half - 0.06, w, c)
              for q in (-0.3, 0.3)), (s - 0.3, p, s + 0.3, p, w, c)]


def tennis_house(model):
    fr = TENNIS[0]
    s0, s1, p0, p1, h = 0.38, 1.05, 0.25, 0.9, 0.16
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, WHITE)
    shed_roof(model, fr, (s0, s1, p0, p1), h, h + 0.03, BLACK)
    on_wall(model, fr, "s", s1, [p0 + 0.08], 0.13, 0.05, 0.13, WINDOW)
    on_wall(model, fr, "s", s1, (p0 + 0.37, p0 + 0.41), 0.025, 0.05, 0.11,
            WINDOW)
    gateway(model, fr, "s", s1, p0 + 0.24, 0.07, 0.13, leaf=DOOR, frame=DOOR)
    for s in (s0 + 0.3, s0 + 0.42):
        gateway(model, fr, "back p", p1, s, 0.09, 0.14, leaf=DOOR, frame=DOOR)
    on_wall(model, fr, "back p", p1, [s0 + d for d in (0.05, 0.12, 0.2, 0.52)],
            0.04, 0.06, 0.13, WINDOW)
    on_wall(model, fr, "p", p0, [s1 - 0.08], 0.13, 0.05, 0.13, WINDOW)
    gateway(model, fr, "p", p0, s0 + 0.3, 0.07, 0.13, leaf=DOOR, frame=DOOR)
    on_wall(model, fr, "back s", s0, (p0 + 0.35, p0 + 0.39, p0 + 0.58), 0.03,
            0.05, 0.11, WINDOW)
    gateway(model, fr, "back s", s0, p0 + 0.45, 0.07, 0.13, leaf=DOOR,
            frame=DOOR)
    limb(model, fr, [(s0 + 0.12, p0 + 0.4, h), (s0 + 0.12, p0 + 0.4, h + 0.16)],
         0.03, (176, 178, 180))


def tennis():
    model = Model()
    fr = TENNIS[0]
    e = 1.215
    clay, grass, concrete = (204, 116, 80), (104, 122, 38), (166, 166, 172)
    white = (246, 246, 250)
    lines = court(-0.5, -0.63) + court(-0.56, 0.62) + [
        *box_lines(0.29, 0.95, -1.18, -0.5, 0.017, white),
        (0.62, -1.18, 0.62, -0.5, 0.017, white),
        (0.29, -0.84, 0.62, -0.84, 0.017, white),
        (0.36, -1.18, 0.36, -0.5, 0.017, white)]
    ground(model, TENNIS, yard(
        fr, (222, 190, 176), blotch=0.1, grain=0.14, lines=lines, zones=(
            (-e, 0.18, -e, -0.05, clay), (-e, 0.2, -0.05, e, grass),
            (0.18, e, -e, e, concrete))))
    for s, p in ((-0.5, -0.63), (-0.56, 0.62)):
        a, b = (s, p - 0.4), (s, p + 0.4)
        net(model, fr, a, b, 0.06, (250, 246, 240), posts=0.8)
        limb(model, fr, [(*a, 0.06), (*b, 0.06)], 0.018, WHITE)
        limb(model, fr, [(s, p, 0.0), (s, p, 0.06)], 0.018, WHITE)
    for a, b in (((-e, -e), (-e, e)), ((-e, -e), (0.19, -e)),
                 ((-e, -0.05), (0.19, -0.05)), ((0.19, -e), (0.19, e)),
                 ((-e, e), (0.19, e))):
        net(model, fr, a, b, 0.27)
    net(model, fr, (e, -e), (e, -0.23), 0.2)
    # The wall to play against.
    add_block(model, fr, 0.2, 1.24, -1.245, -1.215, 0.0, 0.3, (214, 150, 146),
              side_color=(262, 238, 222))
    for k, word in enumerate(("TENNIS", "COURT")):
        wall_sign(model, fr, word, "p", -1.245, 0.52, 0.157 - 0.143 * k,
                  dot=0.0165, tall=1.15, board=None, ink=(345, 345, 345))
    for wide, z0, z1, colour in ((0.3, 0.04, 0.17, (250, 120, 30)),
                                 (0.2, 0.18, 0.21, (120, 120, 130)),
                                 (0.05, 0.08, 0.2, (150, 200, 230))):
        on_wall(model, fr, "p", -1.245, [1.03 if wide > 0.1 else 1.11], wide, z0,
                z1, colour, 0.02 - wide / 40)
    hedge_top, hedge_side = (150, 156, 74), (86, 96, 54)
    for box in ((e - 0.07, e, -0.2, e), (0.22, 0.72, e - 0.07, e),
                (0.84, e - 0.07, e - 0.07, e)):
        add_block(model, fr, *box, 0.0, 0.075, hedge_top, side_shader=yard(
            fr, hedge_side, grain=0.3), top_shader=yard(fr, hedge_top, grain=0.3))
    for s in (0.74, 0.82):
        limb(model, fr, [(s, e - 0.03, 0.0), (s, e - 0.03, 0.13)], 0.03,
             (196, 198, 200))
    tennis_house(model)
    for s, p, h, tub in ((0.47, -0.17, 0.36, True), (1.0, -0.13, 0.36, True),
                         (0.29, 1.05, 0.26, False), (1.05, 1.06, 0.28, False)):
        tree(model, fr, s, p, h, 0.085, (84, 190, 16), MOUND, foot=0.08,
             evergreen=True)
        if tub:
            add_frustum(model, fr, s, p, 0.05, 0.065, 0.0, 0.05, (96, 40, 30),
                        n=10)
    for s, p in ((1.02, 0.1), (0.78, -0.02), (0.62, 0.04), (0.46, 0.08)):
        parasol(model, fr, s, p, ((250, 242, 110), (90, 104, 210)), r=0.12,
                h=0.16)
    for s, p, h in ((-0.57, -e, 0.43), (0.22, -0.73, 0.43), (-0.55, -0.02, 0.43),
                    (-0.53, e, 0.42), (0.95, -0.88, 0.24)):
        floodlight(model, fr, s, p, h, (40, 44, 66))
    person(model, fr, 0.66, -0.72, k=0)
    return model
