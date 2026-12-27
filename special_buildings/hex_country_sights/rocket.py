"""rmax_icarus: a blue rocket on a stepped mound beside its red tower, a
track round them, all behind a barred fence with two gates."""
from __future__ import annotations


import numpy as np

from tools.threed.building_kit import add_beam, ground
from tools.threed.plot import lathe, limb, viewer, wall_sign
from tools.threed.props import (
    along, forklift, motorcar, rect, ring_solid, truck, turned_frame, wheel)
from tools.threed.render import METAL, Model
from tools.threed.solids import add_block, add_face, ngon
from tools.threed.special_colours import LAMP_RED, LAMP_YELLOW
from tools.threed.textures import mesh, weathered, yard

DIMS = (3, 3)
# The original's square.
PLOT = (turned_frame(DIMS, 60), 1.86, 1.86)
FENCE_S, FENCE_P = 1.82, 1.82
RED, NAVY, TEAL = (164, 0, 0), (12, 4, 52), (44, 104, 108)
BAR, CREAM = (255, 252, 255), (255, 255, 206)
BLUE, GREY = (24, 86, 255), (178, 178, 178)
ROCKET = (-0.1, 0.1)
# The tower's plan: `s` from and to, `p` from and to.
TOWER = (0.0, 0.2, 0.36, 0.67)
TOP = 3.0


def sheer(model, pts, colour, shader):
    """A pierced sheet, seen from both sides."""
    for quad in (pts, pts[::-1]):
        model.add_quad(quad, colour, shader=shader)


def lattice(fr, colour, cell, bar):
    """Posts, rails and crosses: `bar` of every square `cell` is steel."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        u, v = ((s + p) / cell) % 1.0, (wz / cell) % 1.0
        keep = (u < bar) | (v < bar) | (abs(u - v) < bar) \
            | (abs(u + v - 1) < bar)
        return np.repeat(colour[None], len(u), 0), keep
    shader.wants_z = True
    return shader


def railings():
    """A bar on every other column of pixels and the rails between."""
    colour = np.array(BAR, float)

    def shader(wx, wy, sx, sy, wz):
        keep = (sx % 2 == 0) | ((wz / 0.075) % 1.0 < 0.22)
        return np.repeat(colour[None], len(sx), 0), keep
    shader.wants_z = True
    return shader


def grown(model, k, at, draw):
    """What `draw` puts on a model, `k` times as large about the ground
    point `at`: the lorries of this sight are larger than the kit's."""
    part, base = Model(), len(model.verts)
    draw(part)
    model.verts.extend(tuple(a + k * (v - a) for v, a in zip(vert, at))
                       for vert in part.verts)
    model.quads.extend(tuple(i + base for i in q[:4]) + q[4:]
                       for q in part.quads)


def fence(model, fr):
    """Bars under a strip of netting, a camera on each corner."""
    bars, net = railings(), mesh(CREAM, step=1)
    a, b = FENCE_S, FENCE_P
    gates = [(-a, -1.34), (-1.05, 1.03), (1.36, a)]
    runs = [((s0, -b), (s1, -b)) for s0, s1 in gates]
    runs += [((a, -b), (a, b)), ((a, b), (-a, b)), ((-a, b), (-a, -b))]
    for (s0, p0), (s1, p1) in runs:
        for z0, z1, shader, colour in ((0.0, 0.41, bars, BAR),
                                       (0.41, 0.53, net, CREAM)):
            sheer(model, [fr.world(s0, p0, z0), fr.world(s1, p1, z0),
                          fr.world(s1, p1, z1), fr.world(s0, p0, z1)],
                  colour, shader)
        for s, p in ((s0, p0), (s1, p1)):
            limb(model, fr, [(s, p, 0.0), (s, p, 0.41)], 0.018, BAR)
    for s in (-a, a):
        for p in (-b, b):
            limb(model, fr, [(s, p, 0.0), (s, p, 0.66)], 0.016, BAR)
            limb(model, fr, [(s + 0.03, p, 0.68), (s - 0.05, p, 0.71)], 0.045,
                 (14, 14, 14))
    for s0, s1 in ((-1.34, -1.05), (1.03, 1.36)):
        for s in (s0, s1):
            disc(model, along(fr, s, -b - 0.012, 0), 0.0, 0.17, 0.058,
                 (255, 44, 20))
        n = 8
        for k in range(n):
            q = [s0 + (s1 - s0) * j / n for j in (k, k + 1)]
            limb(model, fr, [(t, -b + 0.03, 0.12) for t in q], 0.016,
                 ((226, 214, 60), (20, 20, 20))[k % 2])


def disc(model, f, t, z, r, colour):
    """A round plate that faces both ways along `p`."""
    ring = [f.world(t + a, 0.0, z + b) for a, b in ngon(0, 0, r, 10)]
    for d in (-1, 1):
        for i in range(1, 9, 2):
            add_face(model, [ring[0], ring[i], ring[i + 1],
                             ring[min(i + 2, 9)]], colour,
                     outward=f.world(t, -d, z))


def mound(model, fr):
    """The pad: kerb, slope and two low steps, scorched in the middle."""
    kerb = weathered((196, 194, 172), (134, 140, 112), size=0.03, share=0.5)
    add_block(model, fr, -0.72, 0.72, -0.72, 0.72, 0.0, 0.012, (180, 178, 156),
              top_shader=kerb)
    clay, burnt = (178, 112, 70), (92, 66, 50)
    earth = weathered(clay, burnt, size=0.3, share=0.55)
    core = weathered((112, 80, 62), (62, 52, 48), size=0.3, share=0.6)
    for lo, hi, z0, z1 in ((0.62, 0.59, 0.0, 0.09), (0.55, 0.54, 0.09, 0.12),
                           (0.5, 0.49, 0.12, 0.15)):
        ring_solid(model, fr, rect(-lo, lo, -lo, lo), z0,
                   rect(-hi, hi, -hi, hi), z1, clay, side_shader=earth,
                   top_shader=core)
    for a in (-0.56, 0.0, 0.56):
        for b in (-0.56, 0.0, 0.56):
            if a or b:
                add_block(model, fr, a - 0.018, a + 0.018, b - 0.018,
                          b + 0.018, 0.1, 0.13, LAMP_YELLOW)


def rocket(model, fr):
    s, p = ROCKET
    z = 0.15
    pale = (226, 226, 226)
    lathe(model, fr, s, p, [
        (z, 0.145, GREY), (z + 0.05, 0.145, GREY), (z + 0.05, 0.125, GREY),
        (0.76, 0.12, GREY), (0.78, 0.102, BLUE), (2.22, 0.102, (222, 24, 24)),
        (2.34, 0.102, BLUE), (2.41, 0.102, pale), (2.41, 0.074, pale),
        (2.54, 0.074, pale), (2.62, 0.1, pale), (2.7, 0.1, pale),
        (2.88, 0.035, pale), (2.93, 0.0, None)], n=20)
    # The strapped boosters give the foot its flutes.
    for a, b in ngon(s, p, 0.105, 9, 0.2):
        lathe(model, fr, a, b, [(z, 0.04, GREY), (0.72, 0.036, pale),
                                (0.79, 0.0, None)], n=8, material=METAL)
    limb(model, fr, [(s, p, 2.9), (s, p, 3.22)], 0.018, (190, 190, 190))
    for side, wall in (("back s", -0.102), ("s", 0.102)):
        for k, letter in enumerate("ICARUS"):
            wall_sign(model, viewer(fr, s, p), letter, side, wall, 0.0,
                      1.98 - 0.085 * k, dot=0.0105,
                      ink=(236, 240, 250), board=None, off=0.004)
    # The green stair up the mound.
    foot, head = (-0.42, -0.12), (-0.2, 0.0)
    net = lattice(fr, (20, 54, 34), 0.05, 0.3)
    for d in (0.0, 0.06):
        a, b = (foot[0] + d, foot[1] - 2 * d), (head[0] + d, head[1] - 2 * d)
        sheer(model, [fr.world(*a, 0.15), fr.world(*b, 0.15),
                      fr.world(*b, 0.56), fr.world(*a, 0.17)],
              (20, 54, 34), net)
        limb(model, fr, [(*a, 0.17), (*b, 0.56), (*b, 0.15)], 0.022,
             (24, 110, 60))
        limb(model, fr, [(*b, 0.56), (*b, 0.68)], 0.012, (16, 40, 26))
    a, b = ((head[0] + d, head[1] - 2 * d, 0.68) for d in (0.0, 0.06))
    limb(model, fr, [a, b], 0.012, (16, 40, 26))


def flare(t):
    """How far the foot of the tower reaches out at the share `t` of the
    height where it leaves the shaft."""
    return 0.75 * (1 - t) ** 1.25


def tower(model, fr):
    s0, s1, p0, p1 = TOWER
    steel = lattice(fr, RED, 0.12, 0.13)
    ring = rect(*TOWER)
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        sheer(model, [fr.world(a, b, 0.0), fr.world(c, d, 0.0),
                      fr.world(c, d, TOP), fr.world(a, b, TOP)], RED, steel)
        limb(model, fr, [(a, b, 0.0), (a, b, TOP)], 0.03, RED)
        limb(model, fr, [(a, b, TOP), (c, d, TOP)], 0.026, NAVY)
    # Decks, and the navy landings behind the side to the rocket.
    deck = mesh(NAVY, step=1)
    for z in (0.8, 1.35, 1.9, 2.45, TOP):
        sheer(model, [fr.world(s, p, z) for s, p in ring], NAVY, deck)
    for z in (0.62, 1.4, 2.12):
        sheer(model, [fr.world(s, p0 + 0.02, z + h) for s, h in
                      ((s0, 0), (s1, 0), (s1, 0.33), (s0, 0.33))], NAVY, deck)
    n, low = 8, 1.72
    outline = [(p1 + flare(k / n), low * k / n) for k in range(n + 1)]
    for s in (s0, s1):
        for (a, z0), (b, z1) in zip(outline, outline[1:]):
            sheer(model, [fr.world(s, p1, z0), fr.world(s, a, z0),
                          fr.world(s, b, z1), fr.world(s, p1, z1)], RED, steel)
            limb(model, fr, [(s, a, z0), (s, b, z1)], 0.03, RED)
    for (a, z0), (b, z1) in zip(outline, outline[1:]):
        sheer(model, [fr.world(s0, a, z0), fr.world(s1, a, z0),
                      fr.world(s1, b, z1), fr.world(s0, b, z1)], RED, steel)
    for k in range(11):
        z = 0.22 + 0.255 * k
        for s in (s0 - 0.02, s1 + 0.02):
            limb(model, fr,
                 [(s, p0 + 0.09, z - 0.02), (s, p0 + 0.09, z + 0.02)],
                 0.035, LAMP_RED)
    # Arms: two pairs of ladders that hold the rocket, two cranes above.
    r, (a, b) = 0.125, ROCKET
    for z in (0.98, 1.86):
        for side in (-r, r):
            ends = (a + side, b - 0.05), (s0 + 0.11 + side, p0 + 0.05)
            for dz in (0.0, 0.05):
                limb(model, fr, [(*q, z + dz) for q in ends], 0.012, NAVY)
            for k in range(9):
                q = [x + (y - x) * k / 8 for x, y in zip(*ends)]
                limb(model, fr, [(*q, z), (*q, z + 0.05)], 0.012, NAVY)
            add_block(model, fr, a + side - 0.02, a + side + 0.02, b - 0.09,
                      b + 0.02, z - 0.02, z + 0.06, (226, 180, 130))
    for z, tip in ((2.62, (a, b, 2.92)), (1.42, (a + 0.05, b + 0.1, 1.62))):
        root = (s1 - 0.05, p0 + 0.05, z)
        limb(model, fr, [root, tip], 0.03, (224, 60, 84))
        limb(model, fr, [(s1 - 0.05, p0 + 0.05, z + 0.24), tip], 0.012,
             (12, 12, 12))
        limb(model, fr, [(s0 + 0.04, p0 + 0.05, z + 0.24), tip], 0.012,
             (12, 12, 12))
    # The mast: a white dish, horns and a red tip.
    tan = (196, 184, 134)
    s, p = (s0 + s1) / 2, (p0 + p1) / 2
    limb(model, fr, [(s, p, TOP), (s, p, TOP + 0.48)], 0.02, tan)
    limb(model, fr, [(s, p, TOP + 0.48), (s, p, TOP + 0.51)], 0.03,
         (240, 40, 40))
    f = viewer(fr, s, p)
    disc(model, along(f, 0.03, 0.0, 90), 0.0, TOP + 0.13, 0.055,
         (222, 222, 222))
    for q in (-0.11, 0.11):
        add_beam(model, f.world(0, 0, TOP + 0.33), f.world(0, q, TOP + 0.27),
                 0.05, tan)


def crane_lorry(model, fr, s, p):
    """The long mobile crane, its jib laid forward over the cab."""
    f = along(fr, s, p, -90)
    orange, dark = (240, 178, 92), (104, 88, 66)
    for x in (-0.3, -0.21, -0.12, -0.03, 0.17, 0.28):
        for q in (-0.085, 0.085):
            wheel(model, f, x, q, 0.035, (150, 30, 74))
    add_block(model, f, -0.37, 0.36, -0.09, 0.09, 0.05, 0.085, (190, 186, 176))
    add_block(model, f, 0.05, 0.15, -0.092, 0.092, 0.03, 0.08, (206, 50, 34))
    add_block(model, f, -0.36, 0.38, -0.085, 0.085, 0.085, 0.16, orange)
    add_block(model, f, 0.2, 0.37, -0.085, 0.0, 0.16, 0.21, orange)
    add_block(model, f, -0.36, -0.12, -0.085, 0.085, 0.16, 0.25, orange)
    limb(model, f, [(-0.3, 0.03, 0.28), (0.5, 0.03, 0.22)], 0.07,
         (226, 160, 74))
    for x0, x1, z in ((0.23, 0.29, 0.15), (0.31, 0.36, 0.15),
                      (-0.25, -0.2, 0.18), (-0.18, -0.14, 0.18)):
        for q in (-0.087, 0.087):
            add_block(model, f, x0, x1, q - 0.002, q + 0.002, z, z + 0.05, dark)


def rocket_pad():
    model = Model()
    fr, hs, hp = PLOT
    ruts = [(-1.2, -hp), (-1.2, 0.9), (-0.95, 1.3), (-0.4, 1.45), (0.5, 1.42),
            (0.98, 1.15), (1.2, 0.6), (1.2, -hp)]
    dirt = (152, 146, 92)
    lines = [(*a, *b, 0.3, (126, 140, 66)) for a, b in zip(ruts, ruts[1:])]
    for d in (-0.08, 0.08):
        k = (1.2 + d) / 1.2
        lines += [(k * a, b, k * c, e, 0.09, dirt)
                  for (a, b), (c, e) in zip(ruts, ruts[1:])]
    ground(model, PLOT, yard(
        fr, (116, 136, 56), blotch=0.4, grain=0.34, lines=lines,
        zones=((0.0, 0.4, 0.6, 1.4, (120, 122, 112)),)))
    fence(model, fr)
    mound(model, fr)
    rocket(model, fr)
    tower(model, fr)
    for s, p in ((-0.9, -1.55), (0.88, -1.55)):
        add_block(model, fr, s - 0.12, s + 0.12, p - 0.06, p + 0.06, 0.0, 0.24,
                  TEAL)
        add_block(model, fr, s - 0.05, s + 0.05, p + 0.055, p + 0.064, 0.09,
                  0.2, (150, 170, 214))
    add_block(model, fr, 0.34, 0.5, 0.77, 0.93, 0.0, 0.25, TEAL)
    add_block(model, fr, 0.39, 0.45, 0.763, 0.775, 0.13, 0.19, (140, 166, 250))
    paint, white = (104, 140, 180), (244, 246, 248)
    for s, p in ((0.34, 1.36), (-0.62, 0.96)):
        grown(model, 1.25, fr.world(s, p, 0.0), lambda m: truck(
            m, fr, s, p, a=-90, cab=paint, load="tank", colour=paint))
    for s, p, a in ((-0.84, -1.24, 0), (0.76, -1.24, 0)):
        motorcar(model, fr, s, p, white, a=a)
        f = along(fr, s, p, a)
        for q, c in ((-0.024, (240, 40, 40)), (0.024, (90, 110, 250))):
            add_block(model, f, -0.04, -0.015, q - 0.024, q + 0.024, 0.13,
                      0.145, c)
        add_block(model, f, -0.12, 0.12, -0.082, 0.082, 0.038, 0.05,
                  (24, 24, 24))
    grown(model, 1.4, fr.world(0.72, 0.46, 0.0), lambda m: forklift(
        m, fr, 0.72, 0.46, -90, (240, 234, 110)))
    crane_lorry(model, fr, -1.47, 0.5)
    return model
