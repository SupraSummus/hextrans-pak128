"""The white palace of the hot climates: a pink portal between corner
blocks with traceried walls, a roof terrace, a garden with two palms
behind a white wall.  The four sizes are one palace; what each has more
than the last is an argument of `palace`."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.drawn import area, band, drawn
from tools.threed.plot import (
    CORNERS, INWARD, dome, edges, lathe, limb, on_wall, plate, sashes)
from tools.threed.props import along, palm, plot_of, shade
from tools.threed.render import Model
from tools.threed.sights import arch_curve, archway, steps
from tools.threed.solids import add_block, add_face
from tools.threed.special_colours import WINDOW_LILAC
from tools.threed.textures import (
    cloud, masonry, render_coat, streaked, yard)

DIMS = (2, 2)
PLOT = plot_of(DIMS, (120, 1.24, 1.24))
FR = PLOT[0]
E = 1.24

STONE, TRIM = (250, 243, 214), (250, 246, 230)
PINK, ROSE = (246, 180, 164), (150, 84, 82)
COPING = (214, 212, 204)
BLUE = (98, 126, 214)
AMBER, LILAC = (206, 146, 34), (148, 130, 176)
FRAME = (118, 106, 98)
DECK = (206, 196, 188)
PATH, LAWN, KERB = (164, 158, 96), (98, 120, 40), (226, 224, 214)

# The walls of the corner blocks, those between them, and the heights of
# the roof and of the parapet round it.
S0, S1, P0, P1 = -0.99, 0.21, -0.765, 0.85
BACK, FRONT, LEFT, RIGHT = S0 + 0.1, S1 - 0.1, P0 + 0.05, P1 - 0.05
DEEP = 0.33             # a corner block, along `s`
BLOCKS = ((P0, -0.485), (0.52, P1))     # and along `p`
ROOF, TOP = 0.87, 0.91
DEPTH = 0.09            # of the portal's niche
GATE = (-0.25, 0.31)    # in the front wall
WALL = 0.18
POSTERN = -0.475        # in the right one


def tracery(coat, light, *, pitch=0.12, z0=0.0, h=0.22):
    """Stone bars crossing over a wall painted by `coat`."""
    light = np.array(light, float)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = coat(wx, wy, sx, sy, wz)
        s, p = FR.local(wx, wy)
        t, z = (s + p) / pitch, (wz - z0) / h
        on = np.zeros(len(wx), bool)
        for u in (t + 1.6 * z, t - 1.6 * z):
            on |= np.abs(u % 1.0 - 0.5) < 0.13
        rgb[on] = light * (0.94 + 0.1 * cloud(s, wz, 0.03))[on][:, None]
        return rgb, keep
    shader.wants_z = True
    return shader


def grounds():
    lawns = (
        [(1.25, -1.25), (1.25, -0.23), (1.08, -0.18), (0.84, -0.21),
         (0.66, -0.31), (0.44, -0.32), (0.39, -0.35), (0.34, -0.46),
         (0.32, -0.85), (0.59, -1.12), (0.88, -1.12)],
        [(1.25, 0.42), (1.25, 1.25), (0.44, 1.25), (0.41, 1.02),
         (0.34, 0.96), (0.35, 0.83), (0.35, 0.42), (0.73, 0.39),
         (0.9, 0.22), (1.0, 0.22)],
        [(0.44, -1.25), (0.19, -0.98), (0.06, -0.97), (-1.12, -0.97),
         (-1.12, 0.76), (-1.0, 1.06), (-1.25, 1.25), (-1.25, -1.25)])
    layers = [(area([(-E, -E), (E, -E), (E, E), (-E, E)]),
               yard(FR, PATH, setts=0.045, grain=0.3))]
    for ring in lawns:
        layers += [(area(ring), yard(FR, LAWN, blotch=0.5, grain=0.4)),
                   (band(ring, 0.028, closed=True), yard(FR, KERB))]
    for p in (-0.69, 0.75):
        hole = [(0.7 + 0.11 * math.cos(a), p + 0.11 * math.sin(a))
                for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        layers += [(area(hole), yard(FR, (124, 82, 36))),
                   (band(hole, 0.025, closed=True), yard(FR, KERB))]
    return layers


# --- The palace ---------------------------------------------------------------

def outline():
    """Its plan, corner blocks and all."""
    (a, b), (c, d) = BLOCKS
    lo, hi = S0 + DEEP, S1 - DEEP
    return [(S1, a), (S1, b), (FRONT, b), (FRONT, c), (S1, c), (S1, d),
            (hi, d), (hi, RIGHT), (lo, RIGHT), (lo, d), (S0, d), (S0, c),
            (BACK, c), (BACK, b), (S0, b), (S0, a), (lo, a), (lo, LEFT),
            (hi, LEFT), (hi, a)]


def corner_block(model, s0, s1, p0, p1):
    coat = render_coat(FR, STONE, stain=0.14)
    add_block(model, FR, s0, s1, p0, p1, 0.0, TOP - 0.01, STONE,
              side_shader=coat, top_shader=yard(FR, DECK, grain=0.05))
    base = streaked(FR, masonry(FR, (206, 204, 198), h=0.05, vary=0.4),
                    (120, 118, 112), length=0.1, h=0.05)
    cs, cp = (s0 + s1) / 2, (p0 + p1) / 2
    for side, wall, t, w in (
            ("s", s1, cp, p1 - p0), ("back s", s0, cp, p1 - p0),
            ("p", p0, cs, s1 - s0), ("back p", p1, cs, s1 - s0)):
        on = {"s": s1 > 0, "back s": s0 < -0.9, "p": p0 < -0.7,
              "back p": p1 > 0.8}[side]
        if not on:
            continue
        a, b = t - w / 2, t + w / 2
        plate(model, FR, side, wall, box4(a, b, 0.0, 0.1), STONE, off=0.012,
              shader=base)
        plate(model, FR, side, wall, box4(a + 0.02, b - 0.02, 0.6, 0.84),
              STONE, off=0.006,
              shader=tracery(render_coat(FR, shade(STONE, 0.9)), TRIM, z0=0.6))
        on_wall(model, FR, side, wall, (t,), w, 0.345, 0.365, TRIM, 0.014)
        on_wall(model, FR, side, wall, (a + 0.02, b - 0.02), 0.035, 0.1, 0.84,
                TRIM, 0.008)
        on_wall(model, FR, side, wall, (t,), 0.17, 0.365, 0.6, FRAME, 0.009)
        sashes(model, FR, side, wall - 0.006 * sum(INWARD[side]),
               (t - 0.043, t + 0.043), 0.062, 0.375, 0.21, cols=1, rows=4,
               glass=LILAC, frame=shade(ROSE, 0.8))
        pointed(model, side, wall, t, 0.1, 0.1, 0.29, AMBER, FRAME)


def box4(a, b, z0, z1):
    return [(a, z0), (b, z0), (b, z1), (a, z1)]


def pointed(model, side, wall, t, w, z0, z1, colour, rim, *, off=0.012):
    """A window or a door under a pointed arch."""
    for grow, c, o in ((0.018, rim, 0.7 * off), (0.0, colour, off)):
        a, b = t - w / 2 - grow, t + w / 2 + grow
        head = arch_curve(a, b, z1 - 0.7 * w, z1 + grow, n=6, pointed=True)
        plate(model, FR, side, wall, [(a, z0), (b, z0), *head[::-1]], c, off=o)


def long_wall(model, side, wall, at):
    """Three rows of narrow red windows between stone mullions."""
    a, b = at[0], at[-1]
    pitch = (b - a) / (len(at) - 1)
    wide = b - a + pitch
    on_wall(model, FR, side, wall, ((a + b) / 2,), wide, 0.0, 0.1,
            (160, 158, 152), 0.01)
    for k in range(3):
        z = 0.14 + 0.25 * k
        on_wall(model, FR, side, wall, ((a + b) / 2,), wide, z + 0.19,
                z + 0.215, TRIM, 0.012)
        for t in at:
            pointed(model, side, wall, t, 0.042, z, z + 0.17, (196, 122, 108),
                    shade(FRAME, 1.25))
    on_wall(model, FR, side, wall, [a + pitch * (k - 0.5)
                                    for k in range(len(at) + 1)], 0.022, 0.1,
            0.84, TRIM, 0.01)


def portal(model):
    """The front between the corner blocks: a deep niche under a pointed
    arch, a column of windows on either side of it, all in pink."""
    pink = render_coat(FR, PINK, stain=0.08)
    p0, p1 = -0.25, 0.12
    jamb0, jamb1, proud = -0.305, 0.215, FRONT + 0.03
    for a, b, s in ((LEFT, jamb0, FRONT), (jamb1, RIGHT, FRONT),
                    (jamb0, p0, proud), (p1, jamb1, proud)):
        add_block(model, FR, FRONT - DEPTH, s, a, b, 0.0, ROOF, PINK,
                  side_shader=pink)
    curve = arch_curve(p0, p1, 0.5, 0.67, pointed=True)
    archway(model, FR, FRONT - DEPTH, proud, curve, ROOF, PINK, shader=pink)
    # A rib round the opening, another along the edge of the frame.
    for w, d, c in ((0.03, 0.0, shade(PINK, 0.72)),
                    (0.024, 0.045, shade(PINK, 1.12))):
        pts = [(proud + 0.004, p + math.copysign(d, p + 0.065), z + d)
               for p, z in curve]
        limb(model, FR, [(proud + 0.004, p0 - d, 0.0), *pts,
                         (proud + 0.004, p1 + d, 0.0)], w, c)
    # Inside it, the doors and a lamp on its chain.
    back = FRONT - DEPTH
    niche = render_coat(FR, (216, 172, 152), stain=0.2)
    plate(model, FR, "s", back, box4(p0, p1, 0.0, 0.68), PINK, off=0.002,
          shader=niche)
    for p in (-0.16, 0.03):
        pointed(model, "s", back, p, 0.11, 0.09, 0.33, AMBER, ROSE)
    limb(model, FR, [(FRONT - 0.02, -0.065, 0.66), (FRONT - 0.02, -0.065,
                                                    0.47)], 0.014, (96, 98, 96))
    lathe(model, FR, FRONT - 0.02, -0.065, [
        (0.4, 0.008, (20, 170, 10)), (0.435, 0.032, (40, 220, 20)),
        (0.47, 0.008, (20, 170, 10))], n=6)
    add_block(model, FR, back, proud, p0, p1, 0.0, 0.09, (232, 214, 138))
    steps(model, FR, proud, 0.62, -0.19, 0.24, 0.09, (232, 214, 138), n=6)
    for p in (-0.35, 0.37):
        on_wall(model, FR, "s", FRONT, (p,), 0.12, 0.08, 0.86,
                (170, 172, 152), 0.006)
        for z in (0.09, 0.36, 0.64):
            on_wall(model, FR, "s", FRONT, (p,), 0.09, z, z + 0.18, ROSE,
                    0.01)
            on_wall(model, FR, "s", FRONT, (p - 0.02, p + 0.02), 0.024,
                    z + 0.02, z + 0.16, WINDOW_LILAC, 0.013)
            if z > 0.1:
                on_wall(model, FR, "s", FRONT, (p,), 0.14, z - 0.045,
                        z - 0.012, TRIM, 0.014)
    for a, b in ((LEFT, jamb0), (jamb1, RIGHT)):
        on_wall(model, FR, "s", FRONT, ((a + b) / 2,), b - a, 0.0, 0.07,
                (206, 204, 198), 0.016)


def terrace(model, flagpole):
    """What stands on the roof."""
    for p in (-0.56, 0.61):
        for s0, s1, c in ((-0.45, -0.25, (142, 86, 74)),
                          (-0.6, -0.45, (208, 186, 110))):
            add_block(model, FR, s0, s1, p - 0.04, p + 0.04, ROOF, ROOF + 0.02,
                      c)
    for p in (-0.33, 0.3):
        for s0, s1, z0, z1 in ((-0.1, -0.03, 0.03, 0.045),
                               (-0.12, -0.1, 0.03, 0.1)):
            add_block(model, FR, s0, s1, p - 0.09, p + 0.09, ROOF + z0,
                      ROOF + z1, (62, 150, 148))
    add_block(model, FR, -0.13, 0.03, -0.14, 0.02, ROOF, ROOF + 0.03,
              (178, 190, 200))
    add_block(model, FR, -0.12, 0.02, -0.13, 0.01, ROOF + 0.03, ROOF + 0.034,
              (120, 196, 255))
    add_block(model, FR, -0.88, -0.75, -0.15, -0.02, ROOF, ROOF + 0.09,
              (120, 122, 126), top_shader=masonry_top)
    if flagpole:
        z = ROOF + 0.64
        limb(model, FR, [(-0.42, 0.0, ROOF), (-0.42, 0.0, z)], 0.02,
             (232, 232, 232))
        limb(model, FR, [(-0.42, 0.01, z - 0.045), (-0.44, 0.1, z - 0.06)],
             0.06, (20, 140, 40))


def masonry_top(wx, wy, sx, sy):
    """The grating of the cooling plant."""
    s, p = FR.local(wx, wy)
    dark = ((s / 0.032) % 1.0 < 0.45) | ((p / 0.032) % 1.0 < 0.45)
    rgb = np.where(dark[:, None], (62.0, 64.0, 68.0), (150.0, 152.0, 156.0))
    return rgb, np.ones(len(wx), bool)


def kiosk(model, s, p, z, half, h, *, openings=False):
    """A square block under a blue cloister vault, `half` a side of it."""
    coat = render_coat(FR, STONE, stain=0.1)
    add_block(model, FR, s - half, s + half, p - half, p + half, z, z + h,
              STONE, side_shader=coat)
    if openings:
        for side, wall, t in (("s", s + half, p), ("back s", s - half, p),
                              ("p", p - half, s), ("back p", p + half, s)):
            on_wall(model, FR, side, wall, (t,), 1.5 * half, z + 0.17,
                    z + 0.27, (150, 144, 128), 0.004)
            on_wall(model, FR, side, wall, (t,), 1.1 * half, z + 0.175,
                    z + 0.255, (104, 100, 92), 0.007)
    on = 0.01
    add_block(model, FR, s - half - on, s + half + on, p - half - on,
              p + half + on, z + h, z + h + 0.014, TRIM)
    rise, n = 0.115, 6

    def corner(k, a, b):
        t = math.pi / 2 * k / n
        r = (half + on) * math.cos(t)
        return FR.world(s + a * r, p + b * r, z + h + 0.014
                        + rise * math.sin(t))
    centre = FR.world(s, p, z)
    for k in range(n):
        for (a, b), (c, d) in edges(CORNERS):
            out = np.subtract(FR.world((a + c) / 2, (b + d) / 2, 0),
                              FR.world(0, 0, 0))

            def normal(j):
                t = math.pi / 2 * j / n
                q = np.array((*(out[:2] * math.cos(t) / half),
                              math.sin(t) / rise))
                return tuple(q / math.hypot(*q))
            add_face(model, [corner(k, a, b), corner(k, c, d),
                             corner(k + 1, c, d), corner(k + 1, a, b)], BLUE,
                     outward=centre, normals=[normal(k)] * 2
                     + [normal(k + 1)] * 2)


def building(model, *, kiosks, big_dome):
    coat = render_coat(FR, shade(STONE, 0.96), stain=0.14)
    add_block(model, FR, BACK, FRONT - DEPTH, LEFT, RIGHT, 0.0, ROOF, STONE,
              side_shader=coat, top_shader=yard(FR, DECK, grain=0.05))
    add_block(model, FR, FRONT - DEPTH, FRONT, LEFT, RIGHT, ROOF - 0.01,
              ROOF + 0.001, STONE, top_shader=yard(FR, DECK, grain=0.05))
    for a, b in BLOCKS:
        corner_block(model, S1 - DEEP, S1, a, b)
        corner_block(model, S0, S0 + DEEP, a, b)
    portal(model)
    narrow = [-0.547 + 0.113 * k for k in range(4)]
    long_wall(model, "back p", RIGHT, narrow)
    long_wall(model, "p", LEFT, narrow)
    long_wall(model, "back s", BACK, [-0.37 + 0.13 * k for k in range(7)])
    ring = outline()
    for w, z0, z1, c in ((0.02, TOP - 0.055, TOP - 0.035, TRIM),
                         (0.024, TOP - 0.015, TOP + 0.01, COPING)):
        for (s0, p0), (s1, p1) in edges(ring):
            add_block(model, FR, min(s0, s1) - w, max(s0, s1) + w,
                      min(p0, p1) - w, max(p0, p1) + w, z0, z1, c)
    terrace(model, flagpole=not big_dome)
    if kiosks:
        for s in (S0 + 0.12, S1 - 0.12):
            for p in (P0 + 0.12, P1 - 0.12):
                kiosk(model, s, p, ROOF + 0.02, 0.105, 0.075)
    if big_dome:
        s, p = -0.49, -0.03
        lathe(model, FR, s, p, [(ROOF, 0.18, STONE), (ROOF + 0.09, 0.18, TRIM),
                                (ROOF + 0.09, 0.205, TRIM),
                                (ROOF + 0.13, 0.205, STONE),
                                (ROOF + 0.15, 0.2, STONE)], n=24)
        dome(model, FR, s, p, ROOF + 0.145, 0.2, BLUE, n=24)


# --- The garden wall ----------------------------------------------------------

def run(model, side, a, b):
    """The wall along one side of the plot from `a` to `b`."""
    t = 0.045
    r = {"s": (E - t, E, a, b), "back s": (-E, t - E, a, b),
         "p": (a, b, -E, t - E), "back p": (a, b, E - t, E)}[side]
    add_block(model, FR, *r, 0.0, WALL - 0.02, STONE,
              side_shader=masonry(FR, STONE, h=0.028, w=0.05, vary=0.22))
    add_block(model, FR, *r, WALL - 0.02, WALL, TRIM)
    n = max(1, round((b - a) / 0.24))
    on_wall(model, FR, side, {"s": E, "p": -E, "back s": -E,
                              "back p": E}[side],
            [a + (b - a) * k / n for k in range(n + 1)], 0.03, 0.0,
            WALL - 0.02, shade(TRIM, 0.95), 0.004)


def garden_wall(model, *, arch, gate, lodges):
    for side in ("p", "back s"):
        run(model, side, -E, E)
    run(model, "s", -E, GATE[0])
    run(model, "s", GATE[1], E)
    a, b = POSTERN - 0.085, POSTERN + 0.085
    run(model, "back p", -E, a - 0.05)
    run(model, "back p", b + 0.05, E)
    f = along(FR, 0.0, 0.0, 90)         # its `s` is `p`, its `p` is `-s`
    for q in (-b - 0.05, -a):
        add_block(model, f, E - 0.05, E, q, q + 0.05, 0.0, 0.15, STONE)
    archway(model, f, E - 0.05, E,
            [(-b - 0.05, 0.15), *arch_curve(-b, -a, 0.15, 0.22),
             (0.05 - a, 0.15)], 0.23, STONE)
    limb(model, f, [(E - 0.025, q, z + 0.05) for q, z in
                    arch_curve(-b - 0.05, 0.05 - a, 0.14, 0.23)], 0.05, TRIM)
    if gate:
        add_block(model, f, E - 0.03, E - 0.015, -b, -a, 0.0, 0.2,
                  (186, 122, 40))
    if arch:
        curve = [(q, z) for q, z in arch_curve(GATE[0] - 0.02, GATE[1] + 0.02,
                                               0.2, 0.46, n=12)]
        limb(model, FR, [(E - 0.03, GATE[0] - 0.02, 0.0),
                         *((E - 0.03, q, z) for q, z in curve),
                         (E - 0.03, GATE[1] + 0.02, 0.0)], 0.065, TRIM)
    else:
        for q in (GATE[0] - 0.02, GATE[1] + 0.02):
            add_block(model, FR, E - 0.05, E, q - 0.03, q + 0.03, 0.0, 0.3,
                      TRIM)
    if gate:
        # One leaf shut, the other swung in.
        mid = sum(GATE) / 2
        for n, s0, s1, q0, q1 in (
                (6, E - 0.03, E - 0.03, GATE[0], mid - 0.02),
                (4, E - 0.05, E - 0.3, GATE[1] - 0.02, GATE[1] - 0.07)):
            for k in range(n):
                u = k / (n - 1)
                s, q = s0 + u * (s1 - s0), q0 + u * (q1 - q0)
                top = 0.2 + 0.23 * math.sqrt(1 - (1 - u) ** 2)
                limb(model, FR, [(s, q, 0.01), (s, q, top)], 0.014,
                     (92, 92, 98))
    if not lodges:
        for a, b in CORNERS:
            add_block(model, FR, a * (E - 0.03) - 0.03, a * (E - 0.03) + 0.03,
                      b * (E - 0.03) - 0.03, b * (E - 0.03) + 0.03, 0.0, 0.29,
                      TRIM)
        return
    for a, b in CORNERS:
        kiosk(model, a * (E - 0.115), b * (E - 0.115), 0.0, 0.105, 0.32,
              openings=True)


def palace(*, kiosks=True, arch=True, gate=True, lodges=True,
           big_dome=False) -> Model:
    """`kiosks` stand on its corners, `lodges` on those of the garden;
    the front gate has an `arch`, or `gate` leaves in it as well."""
    model = Model()
    drawn(model, PLOT, *grounds())
    building(model, kiosks=kiosks, big_dome=big_dome)
    garden_wall(model, arch=arch, gate=gate, lodges=lodges)
    for p, turn in ((-0.69, 0.3), (0.75, 1.0)):
        palm(model, FR, 0.7, p, 0.6, 0.23, (46, 112, 34), turn=turn, fronds=9,
             trunk=(128, 90, 58))
    return model
