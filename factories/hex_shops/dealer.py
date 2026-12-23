"""The car dealer: a high glazed hall in the back corner, the workshop on
one side of it and the showroom on the other, used cars on the asphalt
between them, and a lorry on a rock at the gate."""
from __future__ import annotations

import math

from tools.threed.building_kit import ground, plot_corners
from tools.threed.plot import (
    box, gateway, lathe, limb, on_wall, plate, sashes)
from tools.threed.props import (
    flat_block, motorcar, text_width, truck, turned_frame, wall_sign)
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.sights import rock
from tools.threed.solids import add_block, add_face, add_solid
from tools.threed.textures import felt, lettering, weathered, yard

DIMS = (4, 4)
# The original's square; `Site.shrink` brings it inside the hexes.
PLOT = (turned_frame(DIMS, 120), 2.48, 2.48)
FR = PLOT[0]
E = 2.48

TARMAC = (80, 80, 80)
GRASS = (112, 132, 46)
KERB = (166, 166, 162)
PAVING = (120, 126, 108)
WALL = (134, 134, 134)
WHITE = (242, 242, 242)
ROOF = (132, 132, 132)
EDGE = (250, 176, 26)           # the line round the eaves
IRON = (28, 28, 28)
GOLD = (248, 208, 74)
GLASS = (212, 232, 250)
BAR = (164, 142, 122)
RED = (222, 18, 22)
BAY = (222, 210, 34)
EAVE, TOP, HIGH = 0.4, 0.455, 0.68


def grounds():
    def bays(lines, at, a, b, along_s=True):
        for t in at:
            lines.append((a, t, b, t, 0.022, BAY) if along_s
                         else (t, a, t, b, 0.022, BAY))
        return lines
    lines = bays([], (-0.02, 0.32), -0.7, -0.2)
    bays(lines, (1.3, 1.68, 2.05), -0.7, -0.22)
    bays(lines, (0.4, 0.72, 1.06), 1.95, 2.4)
    bays(lines, (1.12,), 2.05, 2.4)
    bays(lines, (0.45, 0.76, 1.06, 1.38), 1.96, 2.4, False)
    bays(lines, (0.86,), 0.52, 0.98)
    bays(lines, (1.0, 1.34), 0.62, 0.98)
    for k in range(9):                      # hatched, to be kept clear
        lines.append((-0.68, 0.4 + 0.1 * k, -0.2, 0.4 + 0.1 * k, 0.018, BAY))
    for a in (0.55, -0.16):
        for k in range(6):
            q = a + 0.085 * k
            lines.append((q, -1.06, q, -0.72, 0.024, (150, 142, 26)))
    # A strip of grass between kerbs round the plot, open at two gates.
    zones = []
    for r in ((E - 0.09, E, -E, -1.12), (E - 0.09, E, 0.26, E),
              (0.4, E, E - 0.09, E), (-E, -0.22, E - 0.09, E),
              (-E, E, -E, 0.09 - E), (-E, 0.09 - E, -E, E),
              (1.72, E, 1.5, E), (0.38, 0.5, 0.3, 1.34),
              (0.38, 0.98, 0.3, 0.4)):
        s0, s1, p0, p1 = r
        zones += [(*r, KERB), (s0 + 0.018, s1 - 0.018, p0 + 0.018, p1 - 0.018,
                               GRASS)]
    walks = [(-0.44, 1.7, -1.3, -1.1, PAVING),
             (-0.44, -0.28, -1.3, -0.34, PAVING),
             (-0.87, -0.28, -0.52, -0.34, PAVING), (-0.87, -0.7, -0.52, 2.1,
                                                    PAVING),
             (-2.2, -0.7, 1.9, 2.1, PAVING), (1.98, 2.24, -2.0, -1.2, PAVING)]
    return yard(FR, TARMAC, blotch=0.4, grain=0.16, lines=lines,
                zones=walks + zones)


def silhouette(model, side, wall, at, z, colour, right=1):
    """A car on show behind the glass, seen from its side."""
    body = [(-0.22, 0.0), (0.22, 0.0), (0.22, 0.05), (0.1, 0.065),
            (0.05, 0.115), (-0.1, 0.115), (-0.16, 0.06), (-0.22, 0.055)]
    plate(model, FR, side, wall,
          box(at - 0.27, at + 0.27, z - 0.035, z - 0.005),
          (196, 180, 160), off=0.014)
    plate(model, FR, side, wall, [(at + right * t, z + h) for t, h in body],
          colour, off=0.018)
    plate(model, FR, side, wall, [(at + right * t, z + h) for t, h in (
        (-0.12, 0.066), (0.07, 0.066), (0.04, 0.104), (-0.09, 0.104))],
        (120, 140, 156), off=0.022)
    for t in (-0.13, 0.13):
        ring = [(at + right * t + 0.032 * math.cos(a), z + 0.032 * math.sin(a))
                for a in (math.pi * k / 5 for k in range(10))]
        plate(model, FR, side, wall, ring, (40, 40, 44), off=0.024)


def tyres(model, side, wall, at, z=0.2, w=0.13):
    """The tyre maker's poster: red over blue on a chequered flag."""
    h = 0.2
    plate(model, FR, side, wall, box(at - w / 2, at + w / 2, z - h / 2,
                                     z + h / 2), WHITE, off=0.02)
    for z0, z1, c in ((0.05, 0.1, RED), (-0.1, -0.06, RED)):
        plate(model, FR, side, wall,
              box(at - w / 2, at + w / 2, z + z0, z + z1),
              c, off=0.024)
    plate(model, FR, side, wall, [
        (at - 0.04, z - 0.05), (at + 0.045, z), (at + 0.045, z + 0.04),
        (at - 0.04, z - 0.01)], (20, 62, 104), off=0.026)
    for k in range(3):
        plate(model, FR, side, wall, box(
            at + w / 2 - 0.02, at + w / 2, z - 0.05 + 0.034 * k,
            z - 0.033 + 0.034 * k), IRON, off=0.026)


def glazed(model, side, wall, a, b, z0, z1, *, panes):
    sashes(model, FR, side, wall, ((a + b) / 2,), abs(b - a), z0, z1 - z0,
           cols=panes, rows=2, glass=GLASS, frame=BAR)


def signboard(model, s, p0, p1, z, h, *, lean=0.0):
    """The firm's name in gold on black, on stays; the letters to `+s`."""
    text = "128 MOTORS"
    dot = 0.86 * (p1 - p0) / text_width(text, 1.0)
    ink = lettering(FR, text, GOLD, IRON, along="p",
                    start=(p0 + p1) / 2 - text_width(text, dot) / 2,
                    z0=z + (h - 7 * dot) / 2, dot=dot, bold=True)
    face = [FR.world(s, p0, z), FR.world(s, p1, z),
            FR.world(s - lean, p1, z + h), FR.world(s - lean, p0, z + h)]
    add_face(model, face, IRON, outward=FR.world(s - 1, p0, z), shader=ink)
    add_face(model, [(x - 0.02 * FR.u[0], y - 0.02 * FR.u[1], c)
                     for x, y, c in face], (74, 74, 76),
             outward=FR.world(s + 1, p0, z))
    for p in (p0 + 0.03, (p0 + p1) / 2, p1 - 0.03):
        limb(model, FR, [(s - lean, p, z + h), (s - 0.26, p, z)], 0.016, IRON)
    add_block(model, FR, s - 0.004, s + 0.012, p0, p1, z, z + 0.02,
              (170, 170, 170))


def ahu(model, s, p, z, *, w=0.1):
    tan = (162, 124, 92)
    add_block(model, FR, s - w, s + w, p - 0.08, p + 0.08, z, z + 0.12, tan,
              top_shader=speckle_shader((176, 176, 174)))
    for q in (-0.05, 0.05):
        add_block(model, FR, s + q - 0.02, s + q + 0.02, p - 0.03, p + 0.03,
                  z + 0.12, z + 0.125, IRON)


def bin_vent(model, s, p, z):
    moss = (112, 120, 48)
    lathe(model, FR, s, p, [(z, 0.045, moss), (z + 0.09, 0.045, moss),
                            (z + 0.09, 0.062, moss), (z + 0.12, 0.062, moss),
                            (z + 0.15, 0.02, moss)], n=12)


def lean(model, corners, colour=(66, 66, 66)):
    """The dark strip of roof in front of a parapet, its edge yellow."""
    add_solid(model, [FR.world(s, p, z - 0.03) for s, p, z in corners],
              [FR.world(s, p, z) for s, p, z in corners], EDGE,
              top_shader=weathered(colour, (92, 92, 92), size=0.35))


def halls(model):
    grit = felt(FR, ROOF)
    coat = weathered(WALL, (120, 120, 120), size=0.3)
    white = weathered(WHITE, (226, 226, 226), size=0.3)
    a, b = -0.42, -0.5
    for r, top, paint, plain in (
            ((-2.14, a, -2.14, b), HIGH, white, WHITE),
            ((a, 1.53, -1.9, -1.25), TOP, coat, WALL),
            ((-2.14, -1.51, b, 1.94), TOP, coat, WALL)):
        flat_block(model, FR, *r, top - 0.03, paint, roof=ROOF, parapet=0.03,
                   trim=WHITE, wall_colour=plain)
        add_block(model, FR, r[0] + 0.045, r[1] - 0.045, r[2] + 0.045,
                  r[3] - 0.045, top - 0.03, top - 0.022, ROOF, top_shader=grit)
    add_block(model, FR, -1.51, -0.85, b, 1.94, 0.0, 0.37, WALL,
              side_shader=coat)
    lean(model, [(-1.51, b, EAVE), (-0.83, b, EAVE), (-0.83, 1.96, EAVE),
                 (-1.51, 1.96, EAVE)])
    # The canopy before the workshop, on two white piers.
    lean(model, [(1.53, -1.92, EAVE), (2.08, -1.92, EAVE), (2.08, -1.23, EAVE),
                 (1.53, -1.23, EAVE)])
    for p in (-1.85, -1.3):
        add_block(model, FR, 1.98, 2.07, p - 0.045, p + 0.045, 0.0, 0.37, WHITE)
        add_block(model, FR, 1.96, 2.09, p - 0.06, p + 0.06, 0.0, 0.02,
                  (110, 40, 70))
    add_block(model, FR, 2.03, 2.055, -1.81, -1.34, 0.2, 0.36, WHITE)
    for side, q, w in (("s", 2.055, 1), ("back s", 2.03, -1)):
        wall_sign(model, FR, "SERVICE", (-1.575, q), "p", w, 0.23, dot=0.0135,
                  ink=RED, board=None, off=0.005, bold=True)
    # The yellow line, and the coloured one at the foot of the walls.
    for side, wall, p0, p1, hall in (
            ("back p", -1.25, a, 1.53, True), ("p", -1.9, a, 1.53, False),
            ("back p", 1.94, -2.14, -1.51, True),
            ("back s", -2.14, b, 1.94, False)):
        plate(model, FR, side, wall, box(p0, p1, 0.375, 0.402), EDGE, off=0.02)
        plate(model, FR, side, wall, box(p0, p1, 0.345, 0.375), IRON, off=0.02)
        for z, c in ((0.03, (112, 36, 44)), (0.045, (60, 60, 116))):
            plate(model, FR, side, wall, box(p0, p1, z, z + 0.015), c)


def hall_front(model):
    a, b = -0.42, -0.5
    glazed(model, "s", a, -1.22, b - 0.01, 0.03, 0.5, panes=4)
    glazed(model, "back p", b, a - 0.01, -0.85, 0.03, 0.5, panes=2)
    silhouette(model, "s", a, -0.86, 0.29, (198, 212, 84))
    silhouette(model, "s", a, -0.86, 0.08, (232, 238, 244))
    # Black, with a blue map behind the first letters.
    plate(model, FR, "s", a, box(-2.12, -1.18, 0.5, 0.645), IRON)
    plate(model, FR, "s", a, box(-2.12, -1.95, 0.5, 0.645), (30, 130, 200),
          off=0.01)
    wall_sign(model, FR, "SIMUTRANS", (-1.62, a), "p", 1, 0.52, dot=0.0145,
              ink=GOLD, board=None, off=0.014, bold=True)
    small = dict(cols=3, rows=1, glass=(92, 104, 116), frame=(190, 190, 190))
    # Towards the neighbours: strips of glass, a gate, a door.
    sashes(model, FR, "p", -2.14, (-1.75, -1.28, -0.8), 0.34, 0.42, 0.13,
           **small)
    gateway(model, FR, "p", -2.14, -1.28, 0.3, 0.28)
    sashes(model, FR, "back s", -2.14, (-1.75, -1.32, -0.9), 0.32, 0.42, 0.13,
           **small)
    sashes(model, FR, "back s", -2.14, (-0.1, 0.42, 1.4), 0.32, 0.17, 0.13,
           **small)
    gateway(model, FR, "back s", -2.14, 0.9, 0.26, 0.27)
    sashes(model, FR, "p", -1.9, (0.0, 0.55, 1.1), 0.34, 0.17, 0.13, **small)


def showroom(model):
    wall = -0.85
    glazed(model, "s", wall, -0.24, 1.66, 0.03, 0.34, panes=16)
    glazed(model, "back p", 1.94, -0.95, -1.5, 0.03, 0.34, panes=3)
    tyres(model, "s", wall, -0.31)
    tyres(model, "s", wall, 1.7)
    tyres(model, "back p", 1.94, -1.62)
    plate(model, FR, "s", wall, box(1.79, 1.94, 0.0, 0.36), WHITE)
    silhouette(model, "s", wall, 0.32, 0.12, (238, 146, 166), right=-1)
    silhouette(model, "s", wall, 1.25, 0.12, (112, 164, 238))
    gateway(model, FR, "s", wall, 0.8, 0.17, 0.27, leaf=GLASS, frame=BAR,
            leaves=2)
    wall_sign(model, FR, "SALE", (-1.22, 1.94), "s", 1, 0.09, dot=0.024,
              ink=(222, 36, 190), board=None, off=0.02, bold=True)
    wall_sign(model, FR, "OZ", (-1.98, 1.94), "s", 1, 0.13, dot=0.02,
              ink=(30, 160, 40), board=(214, 216, 214), bold=True)
    signboard(model, -0.95, 0.16, 1.18, EAVE, 0.23, lean=0.05)


def workshop(model):
    wall = -1.25
    glazed(model, "s", 1.53, -1.6, -1.28, 0.03, 0.3, panes=4)
    glazed(model, "back p", wall, 1.5, 1.43, 0.03, 0.3, panes=1)
    wall_sign(model, FR, "SERVICE", (1.19, wall), "s", 1, 0.26, dot=0.0115,
              ink=RED, board=None, bold=True)
    gateway(model, FR, "back p", wall, 1.35, 0.1, 0.23, leaf=(120, 118, 114),
            frame=BAR)
    for s in (0.83, 0.38):
        gateway(model, FR, "back p", wall, s, 0.24, 0.28, leaf=(58, 62, 68),
                frame=IRON)
        # Tools on the rack inside, a door leaf folded back.
        for k, c in enumerate(((190, 150, 40), (24, 84, 128), (190, 150, 40),
                               (24, 84, 128))):
            on_wall(model, FR, "back p", wall, (s + 0.09 - 0.05 * k,), 0.02,
                    0.1 + 0.03 * (k % 2), 0.2, c, 0.024)
        on_wall(model, FR, "back p", wall, (s - 0.13,), 0.035, 0.0, 0.28,
                (166, 126, 72), 0.026)
    gateway(model, FR, "back p", wall, 0.05, 0.25, 0.28, leaf=(150, 150, 150),
            frame=IRON)
    on_wall(model, FR, "back p", wall, (0.0, 0.1), 0.06, 0.19, 0.22, IRON,
            0.03)
    tyres(model, "back p", wall, -0.25)


def lamp(model, s, p):
    grey = (140, 140, 140)
    limb(model, FR, [(s, p, 0.0), (s, p, 0.32)], 0.024, grey)
    add_block(model, FR, s - 0.05, s + 0.015, p - 0.015, p + 0.02, 0.32, 0.345,
              IRON)
    add_block(model, FR, s - 0.05, s - 0.01, p - 0.012, p + 0.016, 0.31, 0.32,
              (255, 250, 90))


# (s, p, heading, colour, kind)
CARS = (
    (0.14, -0.38, -60, (232, 234, 242), "saloon"),
    (-0.38, -0.2, 0, (240, 240, 240), "saloon"),
    (-0.44, 0.15, 0, (50, 74, 72), "old"),
    (-0.48, 0.52, 0, (226, 222, 220), "saloon"),
    (-0.5, 1.14, 0, (138, 184, 200), "saloon"),
    (-0.5, 1.5, 0, (96, 48, 26), "old"), (-0.48, 1.86, 0, (216, 164, 72),
                                          "saloon"),
    (0.82, 0.58, 0, (214, 12, 32), "estate"),
    (0.8, 1.17, 0, (22, 72, 170), "saloon"),
    (2.17, 0.57, 0, (232, 200, 10), "saloon"),
    (2.19, 0.88, 0, (62, 42, 48), "saloon"), (2.17, 1.3, 0, (74, 142, 98),
                                              "old"),
    (1.54, 2.17, 90, (134, 130, 250), "estate"),
    (1.22, 2.17, 90, (30, 100, 148), "saloon"),
    (0.91, 2.17, 90, (238, 186, 116), "saloon"),
    (0.61, 2.17, 90, (176, 10, 22), "saloon"),
    (0.38, -0.88, -90, (232, 170, 10), "saloon"))


def car_dealer():
    model = Model()
    ground(model, grounds(), DIMS, plot_corners(*PLOT))
    halls(model)
    hall_front(model)
    showroom(model)
    workshop(model)
    for s, p, z in ((-0.1, -1.55, TOP), (-1.75, -1.45, HIGH),
                    (-1.75, 0.12, TOP)):
        bin_vent(model, s, p, z - 0.02)
    ahu(model, 1.2, -1.6, TOP - 0.02)
    ahu(model, -0.65, -1.85, HIGH - 0.02)
    ahu(model, -1.05, -2.0, HIGH + 0.06)
    for s in (-1.13, -0.97):
        for p in (-2.05, -1.95):
            limb(model, FR, [(s, p, HIGH - 0.02), (s, p, HIGH + 0.06)], 0.014,
                 IRON)
    ahu(model, -1.83, 1.5, TOP - 0.02, w=0.08)
    for s, p in ((0.55, -1.75), (-1.95, 0.75)):
        limb(model, FR, [(s, p, TOP - 0.03), (s, p, TOP + 0.09)], 0.018,
             (150, 150, 150))

    for s, p, a, colour, kind in CARS:
        motorcar(model, FR, s, p, colour, a=a, kind=kind)
    truck(model, FR, 1.42, -0.86, a=180, cab=(230, 230, 230),
          colour=(238, 238, 238), length=0.42)
    motorcar(model, FR, 1.3, -0.6, (120, 106, 112), kind="van")
    truck(model, FR, -1.85, 2.24, a=0, cab=(236, 128, 60),
          colour=(238, 238, 240), length=0.6)
    for p in (-2.36, -1.88, -1.3, 0.42, 1.27, 2.42):
        lamp(model, E - 0.045, p)
    for s in (1.37, 0.5, -0.36, -1.15, -1.96):
        lamp(model, s, E - 0.045)

    # An old lorry climbs the rocks at the corner, over the name.
    for s, p, r, h in ((2.05, 1.98, 0.2, 0.16), (1.95, 1.75, 0.16, 0.12),
                       (1.9, 2.22, 0.17, 0.14), (2.12, 2.24, 0.12, 0.1)):
        rock(model, FR, s, p, r, h, (238, 222, 210))
    start = len(model.verts)
    motorcar(model, FR, 1.98, 2.0, (218, 150, 50), a=90, kind="old")
    model.verts[start:] = [(x, y, z + 0.14) for x, y, z in model.verts[start:]]
    signboard(model, 2.34, 1.66, 2.28, 0.02, 0.17)
    return model
