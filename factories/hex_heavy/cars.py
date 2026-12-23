"""The car assembly plant: a cream works with a blue and green band under
its roofs, a ribbed hall on top with the name and the emblem, the offices
under the flags of eight countries, and the new cars parked in lanes."""
from __future__ import annotations

from factories.hex_heavy.parts import artic, strip, windows
from tools.threed.building_kit import ground, plot_corners
from tools.threed.plot import box, limb, on_wall, palings, plate
from tools.threed.props import (
    along, fir, flat_block, motorcar, rect, turned_frame, wheels)
from tools.threed.render import Model
from tools.threed.solids import (
    add_block, add_frustum, add_solid, add_spheroid)
from tools.threed.textures import lettering, render_coat, sheeting, yard

DIMS = (5, 5)
FR = turned_frame(DIMS, 120)
PLOT = (FR, 3.1, 3.1)
E = 3.05

CREAM = (255, 253, 204)
TRIM = (255, 255, 214)
ROOF = (122, 122, 122)
BLUE, GREEN, LILAC = (34, 86, 214), (0, 92, 66), (186, 170, 204)
TARMAC = (50, 50, 51)
LAWN = (106, 132, 52)
KERB = (196, 196, 194)
LINE = (240, 240, 240)
YELLOW = (244, 222, 10)
WIRE = (180, 182, 184)
SILVER = (206, 208, 212)
DOOR = (176, 176, 176)

LOW, MAIN, HIGH = 0.43, 0.62, 1.05
PAINTS = ((14, 152, 56), (246, 232, 124), (66, 108, 190), (255, 150, 10),
          (206, 38, 16))


def grounds():
    dark, soot = (38, 38, 39), (30, 30, 31)
    zones = [(1.5, E, -0.98, E, dark),
             (0.72, 0.8, -2.1, -1.82, YELLOW),
             (-0.96, 0.7, -0.92, -0.58, LAWN), (-0.96, 0.67, 1.38, 2.12, LAWN),
             (-0.96, 0.2, 1.38, 1.5, LAWN)]
    # A strip of grass within the fence.
    zones += [(E - 0.03, 3.1, -3.1, 3.1, LAWN), (-3.1, 0.03 - E, -3.1, 3.1, LAWN),
              (-3.1, 3.1, -3.1, 0.03 - E, LAWN),
              (-1.45, 0.6, E - 0.03, 3.1, LAWN), (1.2, 3.1, E - 0.03, 3.1, LAWN)]
    lines = []
    # Tyre marks.
    for a, b, c, d in ((2.35, -2.3, 2.75, -2.1), (2.75, -2.1, 2.75, -0.5),
                       (2.35, -2.6, 2.7, -2.4), (2.7, -2.4, 2.8, -1.4),
                       (1.9, -1.4, 1.2, -1.1), (1.2, -1.1, 1.2, 1.4),
                       (1.2, 1.4, 1.0, 2.6), (1.0, 2.6, -1.4, 2.6),
                       (-1.4, 2.6, -2.2, 2.2), (0.2, -1.3, 1.9, -1.4)):
        lines.append((a, b, c, d, 0.09, soot))
    # The lanes of the new cars and the zebra before the offices.
    for k in range(7):
        lines.append((1.83 + 0.19 * k, -0.59, 1.83 + 0.19 * k, 2.95, 0.022,
                      LINE))
    lines.append((1.83, -0.59, 2.97, -0.59, 0.022, LINE))
    for k in range(36):
        p = -0.6 + 0.058 * k
        lines.append((0.24, p, 0.42, p + 0.06, 0.022, LINE))
    for k in range(8):
        p = -0.52 + 0.27 * k
        lines.append((0.46, p, 0.85, p, 0.022, LINE))
    # Yellow bays for the silos and before the loading doors.
    for k in range(22):
        lines.append((-0.9 + 0.075 * k, -2.1, -0.9 + 0.075 * k, -1.76, 0.032,
                      YELLOW))
    for s in (-1.8, -2.25, -2.57):
        for d in (-0.17, 0.17):
            lines.append((s + d, 1.5, s + d, 2.86, 0.03, YELLOW))
        lines.append((s - 0.17, 2.86, s + 0.17, 2.86, 0.03, YELLOW))
    for s0, s1, p0, p1 in ((-0.96, 0.7, -0.92, -0.58), (-0.96, 0.67, 1.38, 2.12)):
        for a, b, c, d in ((s0, p0, s1, p0), (s1, p0, s1, p1), (s0, p1, s1, p1)):
            lines.append((a, b, c, d, 0.03, KERB))
    return yard(FR, TARMAC, blotch=0.22, grain=0.16, zones=zones, lines=lines)


def band(model, side, wall, a, b, top):
    """Trim, blue, green and lilac under the edge of a roof."""
    z = top + 0.012
    for h, c in ((0.045, TRIM), (0.034, BLUE), (0.034, GREEN), (0.028, LILAC)):
        plate(model, FR, side, wall, box(a, b, z - h, z), c, off=0.012)
        z -= h


def works(model, s0, s1, p0, p1, top, sides):
    flat_block(model, FR, s0, s1, p0, p1, top, render_coat(FR, CREAM),
               roof=ROOF, trim=TRIM, wall_colour=CREAM, parapet=0.012)
    for side, a, b in sides:
        wall = {"s": s1, "back s": s0, "p": p0, "back p": p1}[side]
        band(model, side, wall, a, b, top)


def ribbed(model, s0, s1, p0, p1):
    flat_block(model, FR, s0, s1, p0, p1, HIGH,
               sheeting(FR, CREAM, pitch=0.058, depth=0.3), z0=MAIN - 0.01,
               roof=ROOF, trim=TRIM, wall_colour=TRIM, parapet=0.02)


def emblem(model, side, wall, t, way):
    """Two cats leaping over and under a green rail; `way` is where `t`
    grows to the right."""
    z = 0.62

    def put(pts, c, off):
        plate(model, FR, side, wall, [(t + way * 0.5 * x, z + 0.44 * y)
                                      for x, y in pts], c, off=off)
    blue, pale, dark = (44, 78, 200), (206, 196, 232), (26, 28, 50)
    for lift, c in ((0.0, blue), (-0.42, pale)):
        for pts in (((0.1, 0.72), (0.3, 0.68), (0.36, 0.98), (0.16, 0.92)),
                    ((0.22, 0.66), (0.7, 0.42), (0.8, 0.68), (0.36, 0.9)),
                    ((0.66, 0.44), (0.98, 0.3), (0.94, 0.5), (0.78, 0.66))):
            pts = [(x, y + lift) for x, y in pts]
            m = [sum(q[i] for q in pts) / 4 for i in (0, 1)]
            put([(m[0] + (x - m[0]) * 1.22, m[1] + (y - m[1]) * 1.22)
                 for x, y in pts], dark, 0.012)
            put(pts, c, 0.016)
    put(((0.0, 0.6), (1.0, 0.2), (1.02, 0.32), (0.02, 0.74)), GREEN, 0.02)


def name(model):
    """The name, its letters taller than wide."""
    text, dot, z0, tall = "SIMUCARS-ASSEMBLY PLANT", 0.0134, 0.73, 1.6
    ink = lettering(FR, text, (22, 22, 24), None, along="p", start=-0.98,
                    z0=z0, dot=dot, bold=True)

    def stretched(wx, wy, sx, sy, wz):
        return ink(wx, wy, sx, sy, z0 + (wz - z0) / tall)
    stretched.wants_z = True
    plate(model, FR, "s", -1.04, box(-1.0, 0.58, z0, z0 + 7.4 * dot * tall),
          (22, 22, 24), off=0.012, shader=stretched)


def buildings(model):
    works(model, -2.88, -0.95, -2.12, -1.6, LOW + 0.03,
          (("s", -2.12, -1.6), ("back s", -2.12, -1.6)))
    works(model, -2.88, 2.28, -2.75, -2.12, LOW,
          (("s", -2.75, -2.12), ("back p", -0.95, 2.28), ("p", -2.88, 2.28),
           ("back s", -2.75, -2.12)))
    works(model, -2.75, -0.95, -1.6, 1.47, MAIN,
          (("s", -1.6, -0.6), ("back p", -2.75, -0.95), ("back s", -1.6, 1.47),
           ("p", -2.75, -0.95)))
    works(model, -0.95, 0.21, -0.6, 1.47, MAIN,
          (("s", -0.6, 1.47), ("back p", -0.95, 0.21), ("p", -0.95, 0.21)))
    ribbed(model, -2.25, -1.64, -1.11, 0.8)
    ribbed(model, -1.64, -1.04, -1.56, 0.8)
    ribbed(model, -2.74, -0.85, 0.79, 1.46)
    name(model)
    emblem(model, "s", -1.04, -1.5, 1)
    emblem(model, "back p", 1.46, -2.2, -1)
    # Glass round the offices, small windows and the door below.
    glass, bar = (92, 108, 122), (214, 204, 226)
    strip(model, FR, "s", 0.21, -0.6, 1.47, 0.2, 0.41, 20, glass=glass, bar=bar)
    strip(model, FR, "back p", 1.47, -0.97, 0.21, 0.19, 0.4, 12, glass=glass,
          bar=bar)
    strip(model, FR, "p", -0.6, -0.8, 0.1, 0.2, 0.4, 9, glass=glass, bar=bar)
    for a, b in ((-0.04, 0.46), (0.89, 1.32)):
        strip(model, FR, "s", 0.21, a, b, 0.06, 0.13, 6, glass=glass, bar=bar)
    strip(model, FR, "s", 0.21, 0.54, 0.79, 0.0, 0.17, 3, glass=glass, bar=bar)
    # The doors: the workshop's, the loading bays'.
    for p in (-2.59, -2.28):
        gate(model, "s", 2.28, p, 0.26, 0.28)
    for s in (-1.8, -2.25, -2.57):
        gate(model, "back p", 1.47, s, 0.24, 0.32)
    # Behind, which pak128 never showed: windows, gates and drain pipes.
    for side, wall, spots in (
            ("p", -2.75, (-2.5, -2.05, -1.6, -1.15, -0.7, 0.2, 0.65, 1.1, 1.55,
                          2.0)),
            ("back s", -2.88, (-2.6, -2.2)),
            ("back s", -2.75, (-1.2, -0.75, -0.3, 0.55, 1.1))):
        windows(model, FR, side, wall, spots, 0.14, 0.26, w=0.26,
                glass=glass, frame=bar)
    gate(model, "p", -2.75, -0.25, 0.3, 0.27)
    for p in (-1.85, 0.12):
        gate(model, "back s", -2.88 if p < -1.6 else -2.75, p, 0.26, 0.28)
    pipe = (62, 64, 66)
    for side, wall, t, h in (("back p", -2.12, 1.93, LOW), ("s", -0.95, -1.5, 0.62),
                             ("s", -0.95, -1.75, 0.45), ("back p", 1.47, -1.6, 0.6),
                             ("back p", 1.47, -1.98, 0.6),
                             ("back s", -2.75, 0.9, 0.6), ("p", -2.75, 1.8, LOW)):
        on_wall(model, FR, side, wall, (t,), 0.022, 0.0, h, pipe, 0.014)


def gate(model, side, wall, t, w, h):
    on_wall(model, FR, side, wall, (t,), w + 0.03, 0.0, h + 0.02, (72, 72, 74),
            0.01)
    for k in range(6):
        on_wall(model, FR, side, wall, (t,), w, h * k / 6, h * (k + 0.94) / 6,
                DOOR, 0.014)
    on_wall(model, FR, side, wall, (t - w * 0.22, t + w * 0.22), w * 0.26,
            h * 0.62, h * 0.76, (44, 48, 54), 0.018)
    on_wall(model, FR, side, wall, [t + w * (k - 1) * 0.36 for k in range(3)],
            0.03, h + 0.03, h + 0.05, YELLOW, 0.018)


def roof(model):
    # Rooflights, white to the back, glass to the front.
    for k in range(5):
        s, p = 1.76 - 0.59 * k, -2.44
        add_solid(model, [FR.world(*q, LOW) for q in
                          rect(s - 0.27, s + 0.27, p - 0.13, p + 0.12)],
                  [FR.world(*q, LOW + 0.1) for q in
                   rect(s - 0.24, s + 0.22, p - 0.12, p + 0.05)],
                  (246, 246, 246), side_color=(104, 114, 120))
    olive = (78, 80, 30)
    for s, p in ((-1.44, -1.3), (-2.42, 1.3), (-2.25, 1.05), ):
        add_spheroid(model, FR, s, p, HIGH + 0.07, 0.062, olive, rise=1.0,
                     rings=5, n=10)
        add_frustum(model, FR, s, p, 0.03, 0.03, HIGH, HIGH + 0.05, olive, n=8)
    for s, p in ((-1.5, -0.8), (-2.05, 1.05), (-1.65, 1.05)):
        add_frustum(model, FR, s, p, 0.02, 0.02, HIGH, HIGH + 0.11,
                    (206, 206, 206), n=8)
    brown = (160, 118, 92)
    for s, p, z, w in ((-1.45, 0.02, HIGH, 0.13), (-1.35, 1.07, HIGH, 0.14)):
        add_block(model, FR, s - w, s + w, p - w * 0.7, p + w * 0.7, z, z + 0.1,
                  (186, 186, 186), side_color=brown)
        limb(model, FR, [(s, p - 0.04, z + 0.105), (s, p + 0.04, z + 0.105)],
             0.022, (40, 40, 40))
    # The large cooler over the offices, on its legs.
    s0, s1, p0, p1, z = -0.85, -0.55, -0.35, 0.02, MAIN
    for s in (s0 + 0.03, s1 - 0.03):
        for p in (p0 + 0.03, p1 - 0.03):
            limb(model, FR, [(s, p, z), (s, p, z + 0.12)], 0.02, (120, 120, 120))
    add_block(model, FR, s0, s1, p0, p1, z + 0.12, z + 0.2, (196, 146, 106),
              side_color=(170, 122, 88))
    for p in (-0.26, -0.08):
        limb(model, FR, [(-0.73, p - 0.04, z + 0.205), (-0.73, p + 0.04, z + 0.205)],
             0.03, (30, 30, 30))
    for p in (0.02, 0.18):
        add_block(model, FR, -0.45, -0.38, p, p + 0.1, z, z + 0.11, (62, 62, 64))
    flags(model)


def flags(model):
    r, w, g = (230, 26, 24), (246, 246, 246), (20, 122, 64)
    navy = (22, 40, 104)
    kinds = (("v", r, w, r), ("v", g, w, r), ("h", (24, 24, 24), r, YELLOW),
             ("v", w, w, w), ("h", navy, navy, navy), ("h", r, w, r, w, r),
             ("v", (30, 60, 150), w, r), ("h", navy, navy, navy))
    fw, fh, z1 = 0.23, 0.14, MAIN + 0.28
    for k, (way, *c) in enumerate(kinds):
        s, p = 0.18, -0.52 + 0.275 * k
        limb(model, FR, [(s, p, MAIN), (s, p, z1)], 0.014, (50, 50, 52))
        n = len(c)
        for i, colour in enumerate(c):
            if way == "v":
                q = (p + fw * i / n, p + fw * (i + 1) / n, z1 - fh, z1)
            else:
                q = (p, p + fw, z1 - fh * (i + 1) / n, z1 - fh * i / n)
            add_block(model, FR, s - 0.004, s + 0.004, *q, colour)
        mark = {0: (r, 0.09, 0.05), 3: (r, 0.09, 0.055), 4: (w, 0.04, 0.03),
                5: ((40, 60, 160), 0.0, 0.06), 7: (r, 0.02, 0.05)}.get(k)
        if mark:
            colour, a, d = mark
            z = z1 - fh / 2 + (0.0 if a > 0.03 else 0.03)
            for side, wall in (("s", s + 0.004), ("back s", s - 0.004)):
                plate(model, FR, side, wall,
                      box(p + a, p + a + d * 1.5, z - d / 2, z + d / 2),
                      colour, off=0.003)


def silos(model):
    cage = (62, 56, 20)
    for s in (-0.07, -0.39, -0.71):
        p = -1.95
        add_frustum(model, FR, s, p, 0.105, 0.105, 0.1, 0.62, (246, 246, 246),
                    n=18)
        add_spheroid(model, FR, s, p, 0.62, 0.105, (255, 255, 255), rise=1.1,
                     dome=True, rings=5, n=18)
        for z0 in (0.2, 0.3, 0.4):
            on_wall(model, along(FR, s, p, 45), "s", 0.105, (0.0,), 0.016, z0,
                    z0 + 0.07, (206, 20, 20))
        q = 0.14
        for a in (-q, q):
            for b in (-q, q):
                limb(model, FR, [(s + a, p + b, 0), (s + a, p + b, 0.17)],
                     0.022, cage)
        for b in (-q, q):
            limb(model, FR, [(s - q, p + b, 0.0), (s + q, p + b, 0.17)], 0.018,
                 cage)
            limb(model, FR, [(s + q, p + b, 0.0), (s - q, p + b, 0.17)], 0.018,
                 cage)
            limb(model, FR, [(s - q, p + b, 0.17), (s + q, p + b, 0.17)], 0.022,
                 (150, 130, 20))
    for s in (0.6, 0.4, 0.2):
        add_block(model, FR, s - 0.075, s + 0.075, -2.08, -1.93, 0, 0.13,
                  (20, 30, 40), side_color=(20, 92, 142))
    # Wire boxes stacked along the wall.
    for k, (s, n) in enumerate(((1.75, 1), (1.55, 1), (1.35, 2), (1.15, 3),
                                (0.95, 3))):
        for z in range(n):
            for q in ((-2.05, -1.9), (-1.85, -1.7))[:2 if k % 2 else 1]:
                palings(model, FR, rect(s - 0.075, s + 0.075, *q),
                        0.1 * z, 0.1 * z + 0.09, (150, 152, 154), pitch=0.04,
                        w=0.35, rails=(0.1, 0.9), closed=True)


def racks(model, blue=(24, 64, 170)):
    """What the open trailers carry: wire racks between blue posts."""
    def load(f, a, b, w):
        for k in range(5):
            s = a + 0.02 + (b - a - 0.04) * k / 4
            for q in (-w, w):
                limb(model, f, [(s, q, 0.09), (s, q, 0.34)], 0.018, blue)
        for q in (-w, w):
            limb(model, f, [(a, q, 0.1), (b, q, 0.1)], 0.02, blue)
        n = 5
        for k in range(n):
            s0 = a + (b - a) * (k + 0.08) / n
            s1 = a + (b - a) * (k + 0.92) / n
            palings(model, f, rect(s0, s1, -w * 0.8, w * 0.8), 0.1, 0.32,
                    (168, 170, 174), pitch=0.036, w=0.4,
                    rails=(0.05, 0.35, 0.65, 0.95), closed=True)
    return load


def carrier(model, blue=(20, 60, 200)):
    def load(f, a, b, w):
        for z in (0.1, 0.3):
            add_block(model, f, a, b, -w, w, z - 0.012, z, (120, 124, 130))
            for q in (-w, w):
                limb(model, f, [(a, q, z), (b, q, z)], 0.024, blue)
        for k in range(5):
            s = a + (b - a) * k / 4
            for q in (-w, w):
                limb(model, f, [(s, q, 0.08), (s, q, 0.32)], 0.02, blue)
        for s, z, c in ((a + 0.23, 0.1, 1), (a + 0.68, 0.1, 0),
                        (a + 0.23, 0.31, 4), (a + 0.68, 0.31, 2)):
            car(model, f, s, 0.0, PAINTS[c], z=z)
    return load


def car(model, fr, s, p, colour, *, a=0.0, z=0.0):
    """A `motorcar`, on a deck `z` high."""
    n = len(model.verts)
    motorcar(model, fr, s, p, colour, a=a)
    model.verts[n:] = [(x, y, h + z) for x, y, h in model.verts[n:]]


def van(model, s, p, a):
    """A rigid lorry with a silver box."""
    f = along(FR, s, p, a)
    w = 0.12
    wheels(model, f, (-0.2, 0.2), w * 0.95, 0.045)
    add_block(model, f, -0.32, 0.14, -w, w, 0.06, 0.32, SILVER)
    for side, q in (("p", -w), ("back p", w)):
        plate(model, f, side, q, box(-0.3, 0.12, 0.14, 0.18), (128, 156, 190))
    add_block(model, f, 0.16, 0.32, -w, w, 0.04, 0.27, (214, 214, 216))
    plate(model, f, "s", 0.32, box(-w * 0.9, w * 0.9, 0.14, 0.24), (24, 24, 28))


def lorries(model):
    cab, blue = (222, 224, 228), (60, 90, 170)
    size = 1.35
    artic(model, FR, 0.42, -1.38, cab=cab, length=1.25, size=size,
          load=racks(model))
    artic(model, FR, -1.8, 2.13, a=90, cab=cab, length=1.25, size=size,
          load=racks(model))
    for s in (-2.25, -2.57):
        artic(model, FR, s, 2.17, a=90, cab=cab, body=SILVER, stripe=blue,
              roof=(126, 126, 128), length=1.25, size=size)
    artic(model, FR, 1.26, 2.3, a=90, cab=cab, length=1.25, size=size,
          load=carrier(model))
    van(model, -1.17, 1.82, 90)
    van(model, 0.16, 2.42, 0)


def new_cars(model):
    order = "0000300", "41232200", "4132240", "13020130", "24133", "1012", ""
    first = 0.95, 0.2, 0.62, 0.2, 1.25, 1.7
    for k, row in enumerate(order):
        for i, c in enumerate(row):
            p = first[k] + 0.42 * i
            if p < 2.8:
                car(model, FR, 1.74 + 0.19 * k, p, PAINTS[int(c)], a=90)
    for k, c in enumerate(((190, 14, 36), (142, 134, 255), (142, 134, 255),
                           (190, 14, 36), (190, 14, 36))):
        car(model, FR, 2.9, 0.72 + 0.52 * k, c, a=-90)
    # The visitors.
    for p, c in ((-0.37, (206, 34, 14)), (-0.1, (130, 142, 142)),
                 (0.42, (250, 220, 20)), (0.98, (104, 150, 120))):
        car(model, FR, 0.68, p, c)


def fences(model):
    ring = [(0.62, E), (-1.45, E)]
    for pts in (ring, [(-2.88, E), (-E, E), (-E, -E), (E, -E), (E, E), (1.17, E)],
                [(1.54, E), (1.54, -0.94), (2.43, -0.94)]):
        palings(model, FR, pts, 0.0, 0.13, WIRE, pitch=0.058, w=0.34,
                rails=(0.05, 1.0))
    white = (240, 240, 240)
    for s in (1.1, 0.55):
        add_block(model, FR, s - 0.075, s + 0.075, E - 0.16, E, 0, 0.2,
                  (190, 190, 190), side_color=white)
        for side, wall in (("back p", E), ("p", E - 0.16)):
            on_wall(model, FR, side, wall, (s,), 0.09, 0.08, 0.16,
                    (128, 152, 246))
        d = 0.02 if s > 1 else -0.02
        for k in range(5):
            a, b = (s + (0.09 + 0.05 * k) * (-1 if s > 1 else 1),
                    s + (0.14 + 0.05 * k) * (-1 if s > 1 else 1))
            limb(model, FR, [(a, E - 0.05, 0.1 + abs(d) * k),
                             (b, E - 0.05, 0.1 + abs(d) * (k + 1))], 0.022,
                 (206, 20, 20) if k % 2 == 0 else white)
    for s, p, h in ((0.42, 1.75, 0.38), (0.38, 2.0, 0.34), (-0.12, 1.72, 0.38),
                    (-0.35, 1.93, 0.38), (-0.72, 1.76, 0.38), (0.42, -0.76, 0.4)):
        fir(model, FR, s, p, h, colour=(54, 120, 34))


def car_works():
    model = Model()
    ground(model, grounds(), DIMS, plot_corners(*PLOT))
    buildings(model)
    roof(model)
    silos(model)
    lorries(model)
    new_cars(model)
    fences(model)
    return model
