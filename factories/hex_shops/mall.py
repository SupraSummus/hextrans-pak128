"""The shopping mall: four ranges with blue hipped roofs round a court,
its corners under witches' hats, a car park before one front, a market
before the other, and a row of autumn trees along both backs."""
from __future__ import annotations

import math

from tools.threed.building_kit import ground
from tools.threed.plot import (
    box, dome, edges, lathe, limb, on_wall, plate, sashes)
from tools.threed.props import (
    along, cypress, hedge, motorcar, person, pitched, rect, ring_solid,
    turned_frame)
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.sights import parasol
from tools.threed.solids import (
    add_block, add_face, add_solid, add_spheroid)
from tools.threed.special_colours import LAMP_WHITE, WINDOW_BLUE, WINDOW_LILAC
from tools.threed.textures import (
    flowers, masonry, render_coat, sheeting, stripes, yard)
from tools.threed.trees import tree

DIMS = (4, 4)
# The original's square.
PLOT = (turned_frame(DIMS, 120), 2.48, 2.48)
FR = PLOT[0]
E = 2.48

OCHRE = (255, 226, 132)
ROOF = (130, 162, 198)
HAT = (114, 144, 192)
RUST = (140, 70, 22)
CHIMNEY = (112, 88, 76)
FRONT = (214, 124, 26)
DARK = (56, 48, 48)
COBBLE = (128, 134, 118)
TARMAC = (124, 118, 114)
GRASS = (102, 118, 54)
KERB = (186, 186, 182)
RED, YELLOW, WHITE = (250, 10, 20), (255, 246, 20), (250, 250, 250)

# The outer eaves, the depth of a range, and the heights of a roof.
S0, S1, P0, P1, DEEP = -1.5, 0.64, -1.45, 0.66, 0.6
EAVE, RIDGE = 0.42, 0.68


def grounds():
    lines = []
    # Two rows of bays, nose to nose, the line between them broken.
    for k in range(20):
        p = -1.83 + 0.225 * k
        if k not in (6, 7, 13):
            lines.append((1.28, p, 2.22, p, 0.02, (238, 238, 234)))
    lines += [(1.75, -1.83, 1.75, 2.44, 0.02, (238, 238, 234)),
              (0.84, -1.98, 0.84, E, 0.04, (84, 88, 84)),
              (0.88, -1.97, E, -1.97, 0.04, (112, 112, 110))]
    return yard(FR, COBBLE, blotch=0.14, grain=0.16, lines=lines, zones=(
        (0.84, E, -1.98, E, TARMAC), (-2.32, 2.3, -2.34, -2.0, GRASS),
        (-2.32, -1.78, -2.34, 0.72, GRASS), (-1.78, 2.3, -2.02, -1.99, KERB),
        (-1.8, -1.76, -2.0, 0.72, KERB)))


def ring_roof(model):
    """Eight slopes about the court, mitred at the corners."""
    over = 0.03

    def ring(inset, z):
        return [FR.world(s, p, z) for s, p in
                rect(S0 + inset, S1 - inset, P0 + inset, P1 - inset)]
    tiles = speckle_shader(ROOF)
    out, top = ring(-over, EAVE), ring(DEEP / 2, RIDGE)
    inn = ring(DEEP + over, EAVE)
    below = FR.world((S0 + S1) / 2, (P0 + P1) / 2, -9.0)
    for k in range(4):
        j = (k + 1) % 4
        add_face(model, [out[k], out[j], top[j], top[k]], ROOF,
                 outward=below, shader=tiles)
        add_face(model, [top[k], top[j], inn[j], inn[k]], ROOF,
                 outward=below, shader=tiles)
    # The rusty gutters.
    for r in (rect(S0 - over, S1 + over, P0 - over, P1 + over),
              rect(S0 + DEEP + over, S1 - DEEP - over, P0 + DEEP + over,
                   P1 - DEEP - over)):
        for a, b in edges(r):
            limb(model, FR, [(*a, EAVE - 0.004), (*b, EAVE - 0.004)], 0.022,
                 RUST)


def turret(model, s, p, tip, r=0.15):
    """A round tower in the roof, its hat ending at `tip`, a window on each
    side under it."""
    z = tip - 0.44
    lathe(model, FR, s, p, [
        (0.0, r, OCHRE), (z - 0.04, r, HAT), (z - 0.03, r, OCHRE),
        (z, r, RUST), (z, r * 1.27, RUST), (z + 0.025, r * 1.27, HAT),
        (tip, 0.004, HAT)], n=12)
    for a in (0, 90, 180, 270):
        on_wall(model, along(FR, s, p, a), "s", r, (0.0,), 0.05, z - 0.14,
                z - 0.05, WINDOW_LILAC, 0.004)


def corner(model, s0, s1, p0, p1, eave, ridge):
    """The end of a range, a little higher and further out."""
    pitched(model, FR, s0, s1, p0, p1, eave, ridge,
            render_coat(FR, OCHRE, stain=0.05), ROOF, wall_colour=OCHRE,
            hip=(p1 - p0) / 2, over=0.03,
            tiles=lambda fr, c: speckle_shader(c))


def stackhead(model, s, p, z1, w=0.04):
    add_block(model, FR, s - w, s + w, p - w, p + w, 0.0, z1 - 0.03, CHIMNEY,
              side_shader=masonry(FR, (142, 112, 96), h=0.03, w=0.04))
    add_block(model, FR, s - w - 0.012, s + w + 0.012, p - w - 0.012,
              p + w + 0.012, z1 - 0.05, z1, CHIMNEY)


def awning(model, side, wall, a, b):
    """A shop front in dark bars, goods behind it, under a slate canopy."""
    out = 0.15
    n = round((b - a) / 0.08)
    sashes(model, FR, side, wall, ((a + b) / 2,), b - a, 0.02, 0.2, cols=n,
           rows=2, glass=FRONT, frame=DARK)
    sgn = 1 if side in ("s", "back p") else -1

    def at(t, d, z):
        q = wall + sgn * d
        return FR.world(q, t, z) if side.endswith("s") else FR.world(t, q, z)
    low = [at(a, 0.0, 0.33), at(b, 0.0, 0.33), at(b - 0.05, out, 0.25),
           at(a + 0.05, out, 0.25)]
    add_solid(model, low, [(x, y, z + 0.014) for x, y, z in low],
              (150, 184, 206), side_color=DARK)
    for t in (a + 0.07, b - 0.07):
        limb(model, FR, [FR.local(*at(t, out - 0.02, 0)[:2]) + (0.0,),
                         FR.local(*at(t, out - 0.02, 0)[:2]) + (0.25,)],
             0.016, DARK)


def porch(model, side, wall, a, b, out):
    """An entrance under its own hipped roof, the name in an arch."""
    sgn = 1 if side in ("s", "back p") else -1
    front = wall + sgn * out
    lo, hi = sorted((wall, front))
    r = (lo, hi, a, b) if side.endswith("s") else (a, b, lo, hi)
    coat = render_coat(FR, OCHRE, stain=0.05)
    add_block(model, FR, *r, 0.0, 0.27, OCHRE, side_shader=coat)
    foot = rect(*r)
    c = ((r[0] + r[1]) / 2, (r[2] + r[3]) / 2)
    ring_solid(model, FR, [(s + 0.02 * (1 if s > c[0] else -1),
                            p + 0.02 * (1 if p > c[1] else -1))
                           for s, p in foot], 0.27,
               [(c[0] + 0.32 * (s - c[0]), c[1] + 0.32 * (p - c[1]))
                for s, p in foot], 0.45, ROOF, side_color=ROOF)
    m = (a + b) / 2
    w = 0.7 * (b - a) / 2
    plate(model, FR, side, front, box(m - w, m + w, 0.0, 0.19), (206, 108, 22))
    plate(model, FR, side, front, box(m - w, m + w, 0.12, 0.19), (132, 70, 26),
          off=0.01)
    board = front + sgn * 0.03
    for k, colour, off in ((1.0, RED, 0.0), (0.84, YELLOW, 0.006)):
        arc = [(m + k * 1.15 * w * math.cos(t),
                0.235 + 0.5 * (1 - k) * 0.12 + k * 0.12 * math.sin(t))
               for t in (math.pi * j / 8 for j in range(9))]
        plate(model, FR, side, board, arc, colour, off=off)
    for j in range(6):
        t = m + (j - 2.5) * 0.3 * w
        plate(model, FR, side, board, box(t - 0.011, t + 0.011, 0.262, 0.3),
              RED, off=0.012)


def poster(model, side, wall, at):
    plate(model, FR, side, wall, box(at - 0.05, at + 0.05, 0.13, 0.36),
          (120, 24, 34))
    plate(model, FR, side, wall, box(at - 0.028, at + 0.028, 0.2, 0.33),
          (206, 120, 110), off=0.01)


def windows(model, side, wall, at, z0, h=0.1, w=0.036):
    on_wall(model, FR, side, wall, at, w + 0.024, z0 - 0.012, z0 + h + 0.012,
            (92, 72, 60), 0.004)
    on_wall(model, FR, side, wall, at, w, z0, z0 + h, WINDOW_LILAC, 0.008)


def ranges(model):
    coat = render_coat(FR, OCHRE, stain=0.05)
    d = DEEP
    for r in ((S0, S1, P0, P0 + d), (S0, S1, P1 - d, P1),
              (S0, S0 + d, P0 + d, P1 - d), (S1 - d, S1, P0 + d, P1 - d)):
        add_block(model, FR, *r, 0.0, EAVE, OCHRE, side_shader=coat)
    for side, wall, a, b in (("s", S1, P0, P1), ("back s", S0, P0, P1),
                             ("p", P0, S0, S1), ("back p", P1, S0, S1)):
        on_wall(model, FR, side, wall, ((a + b) / 2,), b - a, 0.0, 0.035,
                (120, 84, 60))
    ring_roof(model)
    # Lilac panes in twos and threes, two storeys, posters among them.
    for side, wall, low, high, shops, posters in (
            ("s", S1, (-0.59, 0.37, 0.44, 0.51, 0.58),
             (-0.46, -0.37, -0.28, 0.42, 0.56), ((-0.5, 0.13),), (-0.74,)),
            ("back p", P1, (0.5, 0.57, -1.3, -1.38), (-0.22, -0.28, -1.34),
             ((-1.18, -0.62),), (-0.06,)),
            ("back s", S0, (-1.35, -1.28, 0.5, 0.57), (-1.1, -0.4, 0.3),
             ((-0.98, -0.42), (-0.2, 0.36)), (-0.3,)),
            ("p", P0, (-1.38, -1.3, 0.45, 0.52), (-1.1, -0.45, 0.2),
             ((-1.1, -0.5), (-0.3, 0.3)), (-0.4,))):
        windows(model, side, wall, low, 0.06, 0.11)
        windows(model, side, wall, high, 0.28, 0.09, 0.05)
        for a, b in shops:
            awning(model, side, wall, a, b)
        for at in posters:
            poster(model, side, wall, at)
    for side, wall, at in (("s", S0 + d, (-0.55, -0.3)),
                           ("back p", P0 + d, (-0.6, -0.3)),
                           ("p", P1 - d, (-0.6, -0.3)),
                           ("back s", S1 - d, (-0.55, -0.3))):
        windows(model, side, wall, at, 0.27, 0.09, 0.05)
        on_wall(model, FR, side, wall, (-0.42,), 0.3, 0.02, 0.17, FRONT)
    # The small gables of the back ranges look into the court.
    for s, p, a in ((S0 + d - 0.1, -0.12, 0), (-0.12, P0 + d - 0.1, 90)):
        f = along(FR, s, p, a)
        add_solid(model,
                  [f.world(*q, 0.4) for q in rect(-0.3, 0.14, -0.13, 0.13)],
                  [f.world(u, v, z) for u, v, z in (
                      (-0.3, 0.0, 0.58), (0.14, 0.0, 0.58), (0.14, 0.0, 0.58),
                      (-0.3, 0.0, 0.58))], ROOF)

    porch(model, "s", S1, -1.28, -0.88, 0.19)
    porch(model, "back p", P1, 0.02, 0.44, 0.2)
    corner(model, -0.35, 0.67, -1.48, -0.7, 0.48, 0.74)
    corner(model, -1.53, -0.95, 0.0, 0.71, 0.46, 0.72)
    for s, p, tip, r in (
            (0.36, -0.77, 1.02, 0.15), (-0.65, -0.84, 1.1, 0.15),
            (-0.24, -0.6, 0.92, 0.12), (-0.93, 0.25, 1.02, 0.14),
            (-0.45, 0.05, 1.02, 0.14), (0.11, 0.34, 1.02, 0.14),
            (-0.07, 0.35, 0.92, 0.11), (0.32, -0.12, 0.92, 0.11)):
        turret(model, s, p, tip, r)
    for s, p, z in ((0.67, 0.24, 0.66), (0.25, -0.585, 0.95),
                    (-0.51, -0.36, 1.0),
                    (0.28, 0.22, 0.85), (-0.49, 0.42, 0.9), (0.44, -1.32, 0.9),
                    (-1.24, -0.76, 0.9), (-0.98, P1 + 0.08, 0.74)):
        stackhead(model, s, p, z)
    tree(model, FR, -0.36, -0.36, 0.72, 0.21, (84, 104, 30), foot=0.2,
         airy=True)
    tree(model, FR, -0.14, -0.62, 0.72, 0.12, (130, 172, 90), foot=0.3,
         airy=True)


def car_park_lamp(model, s, p):
    dark = (56, 56, 60)
    lathe(model, FR, s, p, [(0.0, 0.03, (170, 170, 170)),
                            (0.06, 0.03, (170, 170, 170)),
                            (0.06, 0.016, dark), (0.47, 0.016, dark)], n=8)
    limb(model, FR, [(s - 0.15, p, 0.47), (s + 0.15, p, 0.47)], 0.034, dark)
    for a, b in ((-0.15, -0.03), (0.03, 0.15)):
        add_block(model, FR, s + a, s + b, p - 0.02, p + 0.02, 0.445, 0.455,
                  WINDOW_BLUE)


def lamp_tree(model, s, p):
    iron = (24, 28, 56)
    limb(model, FR, [(s, p, 0.0), (s, p, 0.25)], 0.014, iron)
    lathe(model, FR, s, p, [(0.0, 0.04, iron), (0.02, 0.04, iron)], n=8)
    for a, b, z in ((0.06, 0, 0.23), (-0.06, 0, 0.23), (0, 0.06, 0.23),
                    (0, -0.06, 0.23), (0, 0, 0.29)):
        add_spheroid(model, FR, s + a, p + b, z, 0.018, LAMP_WHITE,
                     rings=5, n=8)


def booth(model, s0, p0, wood, roof, *, goods=False):
    """A market booth under a lean-to roof in stripes."""
    s1, p1 = s0 + 0.26, p0 + 0.42
    add_block(model, FR, s0, s1, p0, p1, 0.0, 0.18, wood,
              side_shader=sheeting(FR, wood, pitch=0.07, depth=0.1))
    low = [FR.world(s, p, z) for s, p, z in (
        (s0 - 0.02, p0 - 0.02, 0.31), (s0 - 0.02, p1 + 0.02, 0.31),
        (s1 + 0.03, p1 + 0.02, 0.23), (s1 + 0.03, p0 - 0.02, 0.23))]
    paint = stripes(FR, *roof, pitch=0.1 if not goods else 0.05, along="p")
    add_solid(model, low, [(x, y, z + 0.014) for x, y, z in low], roof[0],
              top_shader=paint)
    for p in (p0 + 0.015, p1 - 0.015):
        for s in (s0 + 0.015, s1 - 0.015):
            limb(model, FR, [(s, p, 0.17), (s, p, 0.27)], 0.022, wood)
    if goods:
        add_solid(model, [FR.world(s, p, 0.12) for s, p in rect(
            s1, s1 + 0.05, p0 + 0.04, p1 - 0.04)],
            [FR.world(s, p, z) for s, p, z in (
                (s1, p0 + 0.04, 0.19), (s1 + 0.05, p0 + 0.04, 0.14),
                (s1 + 0.05, p1 - 0.04, 0.14), (s1, p1 - 0.04, 0.19))],
            (30, 120, 20), top_shader=flowers((20, 130, 20), (230, 20, 20)))


def pavilion(model):
    s, p, red = -2.09, 1.9, (140, 14, 24)
    lathe(model, FR, s, p, [(0.0, 0.17, red), (0.05, 0.17, red),
                            (0.05, 0.13, (62, 18, 26)),
                            (0.19, 0.13, (62, 18, 26)), (0.19, 0.17, red),
                            (0.22, 0.17, red)], n=14)
    for k in range(10):
        a = 2 * math.pi * k / 10
        q = (s + 0.165 * math.cos(a), p + 0.165 * math.sin(a))
        limb(model, FR, [(*q, 0.0), (*q, 0.2)], 0.018, red)
    dome(model, FR, s, p, 0.22, 0.185, (250, 200, 104), rise=0.72)


def tempietto(model):
    """A lantern on columns amid a clipped hedge, hot coals within."""
    s, p = -0.94, 2.1
    a = 0.23
    add_block(model, FR, s - a, s + a, p - a, p + a, 0.0, 0.004,
              (166, 160, 150))
    green = (14, 72, 12)
    for r in ((s - a, s + a, p - a, p - a + 0.05),
              (s - a, s + a, p + a - 0.05, p + a),
              (s - a, s - a + 0.05, p - a, p + a),
              (s + a - 0.05, s + a, p - a, p + a)):
        hedge(model, FR, *r, h=0.05, colour=green)
    cream = (255, 240, 176)
    lathe(model, FR, s, p, [(0.0, 0.1, cream), (0.05, 0.1, cream),
                            (0.05, 0.07, (220, 20, 20)),
                            (0.08, 0.0, (220, 20, 20))], n=12)
    for k in range(6):
        t = math.pi * k / 3
        q = (s + 0.075 * math.cos(t), p + 0.075 * math.sin(t))
        limb(model, FR, [(*q, 0.04), (*q, 0.19)], 0.02, (222, 186, 112))
    lathe(model, FR, s, p, [(0.19, 0.12, cream), (0.215, 0.12, cream)], n=12)
    dome(model, FR, s, p, 0.215, 0.07, (108, 108, 150), rise=1.1)


def table(model, s, p):
    red = (232, 8, 22)
    for a, b, z in ((-0.045, 0.045, 0.085), (0.085, 0.12, 0.05),
                    (-0.12, -0.085, 0.05)):
        add_block(model, FR, s + a, s + b, p - 0.14, p + 0.14, z, z + 0.012,
                  red)
    for q in (p - 0.11, p + 0.11):
        limb(model, FR, [(s - 0.1, q, 0.05), (s + 0.1, q, 0.05)], 0.014, DARK)
        for a in (-0.06, 0.06):
            limb(model, FR, [(s + 1.5 * a, q, 0.0), (s + 0.3 * a, q, 0.085)],
                 0.014, DARK)


def market(model):
    wood, pine = (244, 172, 88), (255, 218, 110)
    for p, roof in ((0.93, ((70, 138, 196), (120, 178, 214))),
                    (1.44, ((222, 124, 144), (238, 166, 180))),
                    (1.98, ((160, 40, 66), (212, 118, 142)))):
        booth(model, 0.53, p, wood, roof)
    booth(model, -0.2, 1.2, pine, ((156, 88, 38), (250, 246, 236)), goods=True)
    booth(model, -0.2, 1.72, pine, ((250, 30, 230), (250, 240, 20)),
          goods=True)
    pavilion(model)
    tempietto(model)
    for p in (1.03, 1.45, 1.86, 2.27):
        table(model, -1.7, p)
    for s, p, h in ((-2.02, 1.2, 0.74), (-2.05, 1.57, 0.74),
                    (-2.13, 2.32, 0.72)):
        cypress(model, FR, s, p, h, r=0.13, colour=(70, 104, 56))
    for s, p in ((-1.12, 1.3), (-0.95, 1.46)):
        parasol(model, FR, s, p, (RED, WHITE), r=0.15, h=0.25)
        add_spheroid(model, FR, s + 0.1, p + 0.1, 0.05, 0.04, (0, 150, 150),
                     rings=4, n=8)
    # The fishmonger's trestle.
    add_block(model, FR, -0.86, -0.62, 1.13, 1.58, 0.0, 0.07, (122, 54, 34))
    add_block(model, FR, -0.9, -0.58, 1.11, 1.6, 0.07, 0.12, (232, 226, 232),
              side_color=(120, 48, 34))
    # A photograph booth.
    gold = (232, 180, 30)
    add_block(model, FR, -1.3, -1.18, 1.61, 1.73, 0.05, 0.29, gold)
    for side, wall, at in (("s", -1.18, 1.67), ("back p", 1.73, -1.24),
                           ("back s", -1.3, 1.67), ("p", 1.61, -1.24)):
        on_wall(model, FR, side, wall, (at,), 0.075, 0.1, 0.22, (60, 56, 50))
    add_spheroid(model, FR, -1.24, 1.67, 0.29, 0.075, gold, rise=0.4)
    for s, p, k in ((-0.99, 1.07, 0), (0.17, 2.19, 1), (-1.1, 1.62, 2),
                    (-0.55, 1.35, 3)):
        person(model, FR, s, p, k=k)
    for s, p in ((0.71, -0.62), (0.72, 0.76), (-0.22, 0.86), (-0.95, 0.92)):
        lamp_tree(model, s, p)


CARS = (
    (1.94, -1.71, (96, 172, 34), "estate"), (1.55, -0.83, (160, 84, 74),
                                             "saloon"),
    (1.52, -0.57, (218, 206, 146), "estate"),
    (2.03, -0.54, (70, 160, 250), "saloon"),
    (2.0, -0.16, (108, 92, 226), "saloon"), (2.0, 0.26, (238, 50, 70),
                                             "saloon"),
    (1.6, 0.67, (164, 60, 130), "saloon"), (1.97, 0.8, (34, 84, 118), "saloon"),
    (2.0, 1.38, (104, 156, 232), "van"), (2.02, 1.64, (246, 246, 250),
                                          "saloon"),
    (2.0, 1.93, (0, 62, 232), "saloon"))

# The trees behind: broad at the foot of the crown and at its top.
LIME = ((0.0, 0.6), (0.14, 1.0), (0.4, 0.96), (0.52, 0.8), (0.8, 0.84),
        (0.96, 0.55), (1.0, 0.1))
AUTUMN = ((148, 146, 24), (74, 104, 28), (126, 162, 16))


def shopping_mall():
    model = Model()
    ground(model, PLOT, grounds())
    ranges(model)
    market(model)
    # A row of thirteen, three kinds in turn.
    row = [(2.07 - 0.592 * k, -2.16) for k in range(8)] + [
        (-2.1, -1.66 + 0.565 * k) for k in range(5)]
    for (s, p), kind in zip(row, (0, 1, 0, 2, 1, 2, 0, 1, 0, 1, 2, 0, 1)):
        big = kind == 2
        tree(model, FR, s, p, 0.88 if big else 0.74, 0.25 if big else 0.22,
             AUTUMN[kind], LIME, foot=0.12 if big else 0.22, airy=True)
    for s, p, colour, kind in CARS:
        motorcar(model, FR, s, p, colour, kind=kind)
    for p in (-1.08, 0.0, 1.08, 2.4):
        car_park_lamp(model, 1.78, p)
    return model
