"""The last three headquarters: one white office block of 4, 9 and 13
storeys between a car park and a lawn with cypresses, the name on its
roof.  The largest ends in a terrace under a sloping roof of solar
panels."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.drawn import area, band, drawn
from tools.threed.panes import SomeLit, pane
from tools.threed.plot import guard, lathe, limb, on_wall, plate, wall_sign
from tools.threed.props import (
    along, bench, flag, motorcar, rect, shade, turned_frame)
from tools.threed.render import Model
from tools.threed.sights import picnic
from tools.threed.solids import add_block, add_face, add_solid
from tools.threed.special_colours import LAMP_YELLOW, WINDOW
from tools.threed.textures import cloud, yard
from tools.threed.trees import MOUND, SPINDLE, tree

DIMS = (3, 3)
E = 1.86
FR = turned_frame(DIMS, 120)
PLOT = (FR, E, E)

WALL, TRIM = (255, 252, 252), (246, 244, 244)
GLASS, SEA, MAUVE = (150, 156, 190), (112, 134, 142), (112, 94, 122)
ASPHALT, LAWN, COBBLE = (96, 94, 102), (102, 122, 36), (150, 154, 138)
SKY = (104, 136, 206)       # mirrored here and there
LATE = SomeLit(0.4, SEA)    # the rooms where they work late
TREE, TEAL, RED = (52, 140, 36), (50, 128, 122), (190, 26, 40)

S0, S1, P0, P1 = -0.88, 1.0, -0.67, 0.97
PITCH, FIRST = 0.217, 0.64      # a storey, and the sill of the second
LIFT = 0.12


def plaster(wx, wy, sx, sy, wz):
    """White with grey clouds and a joint under every row of windows."""
    s, p = FR.local(wx, wy)
    k = 0.9 + 0.2 * cloud(s + p, wz + 0.3 * (s - p), 0.16)
    k = np.where((wz - FIRST + 0.045) % PITCH < 0.012, k * 0.92, k)
    rgb = np.array(WALL, float) * k[:, None]
    return rgb, np.ones(len(wx), bool)


plaster.wants_z = True


def sheen(z0, h, colour):
    """Glass that catches the light towards its top, unless one shines
    behind it."""
    if colour == WINDOW:
        return None
    low, high = np.array(shade(colour, 0.78), float), \
        np.array(shade(colour, 1.3), float)

    def shader(wx, wy, sx, sy, wz):
        t = np.clip((wz - z0) / h, 0, 1)[:, None]
        return low + (high - low) * t, np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def window(model, side, wall, a, b, z, *, colour=GLASS, bars=1, h=0.105,
           cross=False):
    """Glass from `a` to `b` along the wall, in `bars` panes."""
    colour = pane(colour, (a, wall), z)
    on_wall(model, FR, side, wall, ((a + b) / 2,), b - a + 0.02, z - 0.012,
            z + h + 0.012, (110, 108, 116), 0.004)
    plate(model, FR, side, wall, [(a, z), (b, z), (b, z + h), (a, z + h)],
          colour, off=0.008, shader=sheen(z, h, colour))
    if bars > 1:
        on_wall(model, FR, side, wall, [a + (b - a) * k / bars
                                        for k in range(1, bars)], 0.014, z,
                z + h, (206, 204, 212), 0.011)
    if cross:
        on_wall(model, FR, side, wall, ((a + b) / 2,), b - a, z + h / 2 - 0.006,
                z + h / 2 + 0.006, (206, 204, 212), 0.011)


def ribs(model, z0, z1):
    """A ribbed band round the block."""
    for side, wall, a, b in (("s", S1, P0, P1), ("back s", S0, P0, P1),
                             ("p", P0, S0, S1), ("back p", P1, S0, S1)):
        n = round((b - a) / 0.047)
        on_wall(model, FR, side, wall, [a + (b - a) * (k + 0.5) / n
                                        for k in range(n)], 0.014, z0, z1,
                (170, 168, 170), 0.006)


def frieze(model, z):
    """The ribbed band under the cornice."""
    s0, s1, p0, p1 = S0, S1, P0, P1
    for w, a, b in ((0.008, 0.0, 0.014), (0.008, 0.15, 0.164),
                    (0.016, 0.22, 0.24)):
        add_block(model, FR, s0 - w, s1 + w, p0 - w, p1 + w, z + a, z + b,
                  TRIM)
    ribs(model, z + 0.03, z + 0.14)


def storey(model, z, *, ground=False, plain=()):
    """The windows of one storey all round; those of the entrance side at
    `plain` stay out."""
    left = [-0.6, -0.45, -0.3, -0.15]
    for side, wall, flip in (("s", S1, 1), ("back s", S0, -1)):
        for k, p in enumerate(left):
            if ground and k in (1, 3):
                continue
            if ground and k == 2:
                on_wall(model, FR, side, wall, (p + 0.06,), 0.2, z - 0.02,
                        z + 0.12, (136, 134, 138), 0.006)
                continue
            window(model, side, wall, p - 0.05, p + 0.05, z)
        window(model, side, wall, 0.34, P1 - 0.02, z, bars=3)
    for k, (a, b, colour, bars) in enumerate((
            (0.64, S1 - 0.02, GLASS, 2), (0.42, 0.56, LATE, 1),
            (0.22, 0.36, MAUVE, 2), (0.01, 0.15, MAUVE, 2),
            (-0.21, -0.07, LATE, 1), (S0 + 0.02, -0.42, GLASS, 3))):
        if k in plain:
            continue
        if ground and k in (1, 4):
            colour, bars = MAUVE, 2
        elif ground and k == 5:
            colour = WINDOW
        elif k in (1, 4) and (round(z / PITCH) + k) % 5 in (1, 3):
            colour = SKY
        window(model, "back p", P1, a, b, z, colour=colour, bars=bars,
               cross=colour == MAUVE)
    for k in range(6):
        window(model, "p", P0, -0.72 + 0.29 * k,
               -0.56 + 0.29 * k, z)


def lift(model, top, cab):
    """The glass shaft on the wall of the lawn, a blue cab in it."""
    n, r = 7, 0.1
    ring = [(S1 - 0.02 + 1.1 * r * math.sin(a), LIFT - r * math.cos(a))
            for a in np.linspace(0, math.pi, n)]
    for z0, z1, c in ((0.0, 0.06, (150, 148, 152)), (0.06, cab, GLASS),
                      (cab, cab + 0.3, (120, 178, 214)),
                      (cab + 0.3, top, GLASS),
                      (top, top + 0.05, TRIM)):
        light = tuple(int(0.5 * a + 0.5 * b)
                      for a, b in zip(c, (236, 238, 244)))
        add_solid(model, [FR.world(s, p, z0) for s, p in ring],
                  [FR.world(s, p, z1) for s, p in ring], c,
                  side_shader=None if z0 == 0 else shaft(c, light))
    for a in (1, 3, 5):
        s, p = ring[a]
        limb(model, FR, [(s, p, 0.0), (s, p, top + 0.02)], 0.012,
             (168, 170, 178))


def shaft(c, light):
    c, light = np.array(c, float), np.array(light, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = FR.local(wx, wy)
        t = np.clip((p - LIFT) / 0.2 + 0.5, 0, 1)
        k = (0.5 + 0.5 * np.cos(7.0 * t))[:, None]
        rgb = c * (1 - k) + light * k
        rgb[(wz % PITCH) < 0.01] *= 0.9
        return rgb, np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def dish(model, s, p, z, r, turn, colour, *, tilt=0.35):
    """A satellite dish on a stub, open towards `turn` degrees from `s`."""
    limb(model, FR, [(s, p, z), (s, p, z + 0.7 * r)], 0.04, (40, 40, 42))
    f = along(FR, s, p, turn)
    zc, n = z + 1.45 * r, 14
    ca, sa = math.cos(tilt), math.sin(tilt)

    def rim(d, k, back):
        a = 2 * math.pi * k / n
        q, v = d * math.cos(a), d * math.sin(a)
        deep = -0.35 * r * (1 - (d / r) ** 2) - (0.02 if back else 0.0)
        return f.world(deep * ca - v * sa, q, zc + deep * sa + v * ca)
    for back in (False, True):
        c = shade(colour, 0.7) if back else colour
        eye = f.world(-3.0 if not back else 3.0, 0.0, zc - 1.0
                      if not back else zc + 1.0)
        for d0, d1 in ((0.0, r / 2), (r / 2, r)):
            for k in range(n):
                quad = [rim(d0, k, back), rim(d1, k, back),
                        rim(d1, k + 1, back), rim(d0, k + 1, back)]
                add_face(model, quad if d0 else quad[:3], c, outward=eye)
    limb(model, f, [(0.0, 0.0, zc), (0.3 * r, 0.0, zc + 0.1 * r)], 0.03,
         (60, 60, 64))


def roof_sign(model, z):
    """The name along the edge of the roof over the entrance."""
    a, b, h = -0.8, 0.96, 0.21
    for s in (a, (a + b) / 2, b):
        limb(model, FR, [(s, P1 - 0.05, z), (s, P1 - 0.05, z + 0.07)], 0.02,
             (120, 112, 104))
    f = along(FR, (a + b) / 2, P1 - 0.05, 90)
    add_block(model, f, -0.012, 0.0, a - (a + b) / 2, b - (a + b) / 2,
              z + 0.05, z + 0.05 + h, (150, 142, 132))
    wall_sign(model, f, "SIMUTRANS WORLD", "s", 0.0, 0.0, z + 0.085,
              dot=0.0188, ink=(44, 48, 74), board=(296, 292, 297), off=0.004)


def corner(model):
    """The board over a flower bed at the corner of the lawn."""
    s = p = 1.52
    lathe(model, FR, s, p, [(0.0, 0.235, TRIM), (0.03, 0.235, TRIM),
                            (0.03, 0.215, (124, 34, 40)),
                            (0.05, 0.2, (124, 34, 40))], n=18)
    rng = np.random.default_rng(3)
    for k in range(34):
        a, d = rng.uniform(0, 2 * math.pi), 0.19 * math.sqrt(rng.uniform())
        q, r = s + d * math.cos(a), p + d * math.sin(a)
        add_block(model, FR, q - 0.012, q + 0.012, r - 0.012, r + 0.012, 0.05,
                  0.075, ((250, 246, 240), (226, 60, 70), (250, 220, 70),
                          (70, 140, 50))[k % 4])
    f = along(FR, s - 0.04, p - 0.04, 45)
    z0, z1, w0, w1 = 0.09, 0.45, 0.13, 0.25
    low = [f.world(a, q, z0) for a, q in ((-0.02, -w0), (0.02, -w0),
                                          (0.02, w0), (-0.02, w0))]
    high = [f.world(a, q, z1) for a, q in ((-0.02, -w1), (0.02, -w1),
                                           (0.02, w1), (-0.02, w1))]
    add_solid(model, low, high, TRIM)
    for q in (-0.07, 0.07):
        limb(model, f, [(0.0, q, 0.0), (0.0, q, z0)], 0.03, (190, 188, 190))
    for side, wall in (("s", 0.021), ("back s", -0.021)):
        for word, z, dot in (("SIMUTRANS", 0.35, 0.0092),
                             ("WORLD", 0.24, 0.0125),
                             ("HQ", 0.125, 0.0135)):
            wall_sign(model, f, word, side, wall, 0.0, z,
                      dot=dot, ink=(50, 60, 190), board=None, off=0.0,
                      bold=True)


def lamp(model, s, p, h=0.12):
    limb(model, FR, [(s, p, 0.0), (s, p, h)], 0.02, (120, 120, 124))
    add_block(model, FR, s - 0.018, s + 0.018, p - 0.018, p + 0.018, h,
              h + 0.022, LAMP_YELLOW)


def grounds(model, *, sign):
    cobble = yard(FR, COBBLE, setts=0.045, grain=0.55)
    edge = 0.05
    layers = [
        (area(rect(-E, E, -E, E)), yard(FR, ASPHALT, blotch=0.35)),
        (band([(1.72, -E), (-E, -E), (-E, E), (-1.0, E)], 0.03),
         yard(FR, (206, 206, 206))),
        (area([(E, -0.96), (E, E), (-0.96, E), (-0.96, P1), (S1, P1),
               (S1, -0.96)]), cobble)]
    grass = yard(FR, LAWN, blotch=0.3, grain=0.45)
    far = E - edge
    for bed in ([(1.22, -0.92), (far, -0.92), (far, far), (0.36, far),
                 (0.36, 1.24), (1.22, 1.24)],
                [(-0.12, 1.24), (-0.12, far), (-0.92, far), (-0.92, 1.24)]):
        layers += [(band(bed, 0.045, closed=True), yard(FR, (216, 216, 206))),
                   (area(bed), grass)]
    # Bays, and an arrow on the way in.
    paint = yard(FR, (222, 216, 170))
    for s in np.arange(0.35, 1.85, 0.33):
        layers.append((band([(s, -1.42), (s, -0.98)], 0.02), paint))
    for p in np.arange(0.25, 1.8, 0.33):
        layers.append((band([(-1.62, p), (-1.18, p)], 0.02), paint))
    layers.append((area([(1.24, -1.72), (1.24, -1.66), (1.12, -1.66),
                         (1.12, -1.61), (1.0, -1.69), (1.12, -1.77),
                         (1.12, -1.72)]), yard(FR, (230, 230, 230))))
    drawn(model, PLOT, *layers)

    for s, p, colour, a, kind in (
            (0.62, -1.68, (44, 112, 132), 180, "saloon"),
            (0.8, -1.2, (226, 24, 40), 90, "saloon"),
            (1.3, -1.22, (160, 20, 44), 90, "estate"),
            (1.65, -1.22, (188, 70, 170), 90, "saloon"),
            (-1.55, 0.42, (20, 140, 80), 180, "saloon"),
            (-1.45, 0.74, (120, 156, 190), 0, "van"),
            (-1.42, 1.1, (40, 90, 236), 0, "estate"),
            (-1.42, 1.6, (252, 194, 50), 0, "saloon")):
        motorcar(model, FR, s, p, colour, a=a, kind=kind)
    cypresses = [(1.7, -0.31, 0.85), (1.7, 0.27, 0.85), (0.24, 1.68, 0.85),
                 (-0.45, 1.68, 0.85)]
    cypresses += [(1.69, 1.13, 0.6), (1.33, 1.02, 0.68), (0.97, 1.33, 0.68),
                  (1.16, 1.68, 0.6)] if sign else \
        [(1.69, 1.12, 0.8), (1.44, 1.69, 0.85)]
    for s, p, h in cypresses:
        tree(model, FR, s, p, h, 0.13 * h, TREE, SPINDLE, foot=0.1,
             evergreen=True, bark=(120, 72, 40))
    for s, p in ((1.7, -0.78), (-0.8, 1.68)):
        tree(model, FR, s, p, 0.34, 0.085, (132, 150, 40), MOUND, foot=0.3)
    for s, p, a in ((1.4, -0.57, 90), (-0.74, 1.45, 0)):
        picnic(model, FR, s, p, a=a, colour=RED, size=1.5)
    bench(model, FR, 1.1, 0.48, colour=TEAL)
    bench(model, FR, 0.5, 1.09, a=90, colour=TEAL)
    for s, p in ((1.32, -0.96), (-1.0, 1.4)):
        lamp(model, s, p, 0.32)
    for s, p in ((0.4, 1.3), (0.4, 1.72), (-0.16, 1.3), (-0.16, 1.72),
                 (1.16, 1.16), (0.4, -0.9), (-0.9, 0.98)):
        lamp(model, s, p)
    for s, p in ((E - 0.03, 0.03 - E), (0.03 - E, E - 0.03)):
        limb(model, FR, [(s, p, 0.0), (s, p, 0.2)], 0.02, (200, 200, 200))
        lathe(model, FR, s, p, [(0.17, 0.022, (244, 240, 240)),
                                (0.2, 0.022, (220, 40, 40)),
                                (0.21, 0.022, (244, 240, 240)),
                                (0.24, 0.022, (244, 240, 240))], n=6)


def entrance(model):
    a, b, z = -0.05, 0.31, 0.25
    for grow, c, off in ((0.02, (150, 190, 232), 0.006),
                         (0.0, (176, 104, 30), 0.01)):
        on_wall(model, FR, "back p", P1, ((a + b) / 2,), b - a + 2 * grow, 0.0,
                z + grow, c, off)
    n = 4
    w = (b - a) / n
    on_wall(model, FR, "back p", P1, [a + w * (k + 0.5) for k in range(n)],
            w - 0.024, 0.02, z - 0.02, WINDOW, 0.014)


def gear(model, s, z):
    """The company's cogwheel, 128 in the middle of it."""
    def ring(r, teeth=0.0):
        n = 48 if teeth else 24
        return [(s + (r + (teeth if k % 4 < 2 else 0.0))
                 * math.cos(2 * math.pi * k / n),
                 z + 1.0 * (r + (teeth if k % 4 < 2 else 0.0))
                 * math.sin(2 * math.pi * k / n)) for k in range(n)]
    wheel = ring(0.27, 0.05)
    for k in range(0, 48, 4):
        plate(model, FR, "back p", P1, [(s, z), *(wheel + wheel[:1])[k:k + 5]],
              (104, 160, 206), off=0.012)
    plate(model, FR, "back p", P1, ring(0.18), (238, 238, 240), off=0.017)
    wall_sign(model, along(FR, s, P1, 90), "128", "s", 0.02, 0.0, z - 0.08,
              dot=0.021, ink=(40, 48, 90), board=None, off=0.0, bold=True)


def slanting_flags(model):
    for s in (0.29, -0.37):
        tip = (s - 0.2, P1 + 0.3, 2.04)
        limb(model, FR, [(s, P1, 1.63), (s - 0.08, P1 + 0.12, 1.76), tip],
             0.024, (232, 232, 234))
        limb(model, FR, [(s, P1, 1.6), (s - 0.08, P1 + 0.12, 1.73)], 0.014,
             (40, 40, 44))
        lathe(model, FR, tip[0], tip[1], [(2.03, 0.02, (232, 210, 40)),
                                          (2.07, 0.02, (232, 210, 40))], n=6)
        add_block(model, FR, tip[0] - 0.14, tip[0] - 0.01, tip[1] - 0.012,
                  tip[1] + 0.012, 1.78, 2.0, (118, 172, 216))


def skylights(model, z):
    for s in (0.72, 0.3, -0.13, -0.55):
        add_block(model, FR, s - 0.075, s + 0.075, 0.045, 0.195, z, z + 0.02,
                  WINDOW, side_color=TRIM)


def penthouse(model, z):
    """The rear strip of the block goes on over the terrace at `z`, under
    a roof of solar panels that rises towards it."""
    p1, low, high = 0.27, z + 0.71, z + 1.07
    corners = [(S0, P0), (S1, P0), (S1, p1), (S0, p1)]
    roof = [FR.world(s, p, low if p == P0 else high) for s, p in corners]

    def panels(wx, wy, sx, sy):
        s, p = FR.local(wx, wy)
        t = np.clip((s - S0) / (S1 - S0), 0, 1)[:, None]
        rgb = (1 - t) * np.array((10, 66, 120.0)) + t * np.array(
            (30, 142, 214.0))
        rgb = rgb * np.where((p % 0.05 < 0.018)[:, None], 0.72, 1.0)
        rgb[np.abs((p - P0) % 0.235) < 0.014] = (150, 206, 236)
        return rgb, np.ones(len(wx), bool)
    add_solid(model, [FR.world(s, p, z) for s, p in corners], roof, WALL,
              side_shader=plaster, top_shader=panels)
    for z0 in (z + 0.12, z + 0.12 + PITCH):
        for side, wall in (("s", S1), ("back s", S0)):
            for p in (-0.6, -0.45, -0.3, -0.15):
                window(model, side, wall, p - 0.05, p + 0.05, z0)
        for q in range(6):
            window(model, "p", P0, -0.72 + 0.29 * q, -0.56 + 0.29 * q, z0)
    for side, wall in (("s", S1), ("back s", S0)):
        for p, y in ((-0.52, low - 0.05), (-0.2, low + 0.03)):
            plate(model, FR, side, wall,
                  [(p + 0.035 * math.cos(a), y - 0.03 + 0.035 * math.sin(a))
                   for a in np.linspace(0, 2 * math.pi, 9)[:-1]],
                  (120, 128, 156), off=0.01)
        on_wall(model, FR, side, wall, (0.14,), 0.14, z + 0.35, z + 0.46,
                (126, 124, 130), 0.008)
    # The wall over the terrace: the name, two blue panels, a door.
    f = along(FR, (S0 + S1) / 2, p1, 90)
    wall_sign(model, f, "SIMUTRANS WORLD", "s", 0.0, 0.0, high - 0.19,
              dot=0.0195, ink=(44, 48, 74), board=None, off=0.012)
    on_wall(model, FR, "back p", p1, (0.86, -0.74), 0.17, z + 0.46, z + 0.68,
            (24, 34, 130), 0.012)
    on_wall(model, FR, "back p", p1, (0.5,), 0.09, z + 0.24, z + 0.5,
            WINDOW, 0.012)
    on_wall(model, FR, "back p", p1, (0.66, 0.4, -0.6), 0.03, z + 0.52,
            z + 0.56, LAMP_YELLOW, 0.014)
    for s, p, r, turn, c, dz in ((0.55, -0.2, 0.09, 160, (120, 120, 124), 0.18),
                                 (-0.5, 0.0, 0.15, 60, (236, 236, 236), 0.27),
                                 (-0.55, -0.35, 0.11, 160, (120, 120, 124),
                                  0.12)):
        dish(model, s, p, low + dz - 0.07, r, turn, c)
    for s in (0.35, -0.7):
        q = [FR.world(s + a, 0.05 + b, low + (0.05 + b - P0)
                      * (high - low) / (p1 - P0) + 0.012)
             for a, b in ((-0.09, -0.09), (0.09, -0.09), (0.09, 0.09),
                          (-0.09, 0.09))]
        add_solid(model, q, [(x, y, w + 0.03) for x, y, w in q],
                  (150, 190, 226))
    terrace(model, z, p1)


def terrace(model, z, p1):
    a, b, deck = -0.52, 0.64, z + 0.24
    add_block(model, FR, a, b, p1, P1, z, deck, (150, 134, 146),
              side_shader=plaster)
    for s in (0.52, 0.31, 0.1, -0.11, -0.32):
        window(model, "back p", P1, s - 0.07, s + 0.07, z + 0.03,
               colour=MAUVE, bars=3, h=0.17, cross=True)
    guard(model, FR, [(b, p1), (b, P1 - 0.02), (a, P1 - 0.02), (a, p1)], deck,
          0.085, (74, 84, 132), step=0.045, closed=False)
    # A glazed slope at either end, a white wall under its outer edge.
    top = z + 0.46
    for lo, hi, wall in ((b, S1, S1), (S0, a, S0)):
        def glazed(wx, wy, sx, sy, lo=lo):
            s, p = FR.local(wx, wy)
            t = cloud(s * 2, p, 0.12)[:, None]
            rgb = (1 - t) * np.array((132, 108, 106.0)) + t * np.array(
                (206, 190, 188.0))
            rgb[(s - lo) % 0.12 < 0.012] = (226, 224, 226)
            return rgb, np.ones(len(wx), bool)
        low = [FR.world(s, p, z) for s, p in ((lo, p1), (hi, p1), (hi, P1),
                                              (lo, P1))]
        up = [FR.world(s, p, w) for s, p, w in
              ((lo, p1, top), (hi, p1, top), (hi, P1, z + 0.14),
               (lo, P1, z + 0.14))]
        add_solid(model, low, up, WALL, side_shader=plaster,
                  top_shader=glazed)
        side = "s" if wall == S1 else "back s"
        limb(model, FR, [(wall, p1, top + 0.01), (wall, P1, z + 0.15)], 0.03,
             TRIM)
        for p, w in ((0.48, 0.2), (0.7, 0.1)):
            plate(model, FR, side, wall,
                  [(p + 0.035 * math.cos(t), z + w + 0.035 * math.sin(t))
                   for t in np.linspace(0, 2 * math.pi, 9)[:-1]],
                  (120, 128, 156), off=0.01)
    # The striped awning, plants and cooling units.
    n, s0, s1 = 12, -0.26, 0.3
    for k in range(n):
        q0, q1 = s0 + (s1 - s0) * k / n, s0 + (s1 - s0) * (k + 1) / n
        quad = [FR.world(q0, p1, z + 0.72), FR.world(q1, p1, z + 0.72),
                FR.world(q1, P1 - 0.06, z + 0.42),
                FR.world(q0, P1 - 0.06, z + 0.42)]
        c = (30, 32, 32) if k % 2 else (232, 232, 226)
        add_solid(model, quad, [(x, y, w + 0.012) for x, y, w in quad], c)
    for s in (s0 + 0.02, s1 - 0.02):
        limb(model, FR, [(s, P1 - 0.08, deck), (s, P1 - 0.08, z + 0.43)],
             0.02, (190, 190, 190))
    for s, p in ((0.44, 0.84), (-0.4, 0.82)):
        add_block(model, FR, s - 0.055, s + 0.055, p - 0.055, p + 0.055, deck,
                  deck + 0.1, (222, 222, 220), side_color=(140, 142, 146))
    for s, p in ((0.54, 0.6), (-0.38, 0.5)):
        lathe(model, FR, s, p, [(deck, 0.03, (120, 70, 40)),
                                (deck + 0.04, 0.045, (86, 82, 20)),
                                (deck + 0.1, 0.05, (86, 82, 20)),
                                (deck + 0.13, 0.01, (86, 82, 20))], n=7)
    add_block(model, FR, 0.34, 0.44, 0.4, 0.46, deck, deck + 0.05, TEAL)


def office(floors, *, terraced=False) -> Model:
    """`floors` counts the rows of windows over the ground floor."""
    model = Model()
    grounds(model, sign=floors > 2)
    entrance(model)
    storey(model, 0.13, ground=True, plain=(2, 3))
    top = FIRST + PITCH * floors - 0.06
    add_block(model, FR, S0, S1, P0, P1, 0.0, top + 0.23, WALL,
              side_shader=plaster, top_shader=yard(FR, (226, 226, 232),
                                                   blotch=0.2, grain=0.04))
    first = floors - 4
    for k in range(floors):
        hidden = (2, 3) if terraced and first <= k < first + 3 else ()
        storey(model, FIRST + PITCH * k, plain=hidden)
    frieze(model, top)
    ribs(model, 0.38, 0.5)
    roof = top + 0.23
    if terraced:
        gear(model, 0.08, FIRST + PITCH * (first + 1) + 0.1)
        penthouse(model, roof)
        lift(model, roof + 0.4, 2.3)
    else:
        lift(model, roof + 0.03, 0.6 if floors == 2 else 1.62)
        roof_sign(model, roof)
        skylights(model, roof)
        dish(model, 0.81, -0.41, roof, 0.145, 40, (228, 228, 228))
    if floors == 2:
        flag(model, FR, -0.29, 1.45, 0.52, ((116, 170, 226),), w=0.12, fh=0.12,
             a=130)
        return model
    corner(model)
    slanting_flags(model)
    if not terraced:
        dish(model, -0.5, -0.4, roof, 0.13, 200, (110, 110, 114))
    return model
