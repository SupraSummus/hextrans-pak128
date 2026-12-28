"""T. Kubes & Co., a brick goods factory of 1909: five storeys under a
concrete parapet, the top windows open, a carved portal, loading arches at
a sunken yard, and on the roof a red penthouse, three steel tanks and three
white ones."""
from __future__ import annotations

from factories.hex_heavy.parts import artic, plated, stack
from tools.threed.building_kit import ground
from tools.threed.laid import bricks, stones, tiles
from tools.threed.panes import SomeLit
from tools.threed.plot import (
    COBBLE, INWARD, arches, box, lathe, limb, on_wall, palings, plate, sashes,
    wall_sign)
from tools.threed.props import (
    along, forklift, motorcar, rect, shade, street_lamp, turned_frame)
from tools.threed.render import Model
from tools.threed.solids import (
    add_block, add_face, add_solid, add_spheroid)
from tools.threed.special_colours import WINDOW_LILAC
from tools.threed.textures import (
    glazing, lettering, sheeting, streaked, weathered, yard)

DIMS = (3, 3)
FR = turned_frame(DIMS, 120)
PLOT = (FR, 1.86, 1.86)

BRICK = (196, 138, 100)
STONE = (170, 168, 158)
ROOF = (128, 126, 114)
KERB = (204, 204, 198)
TARMAC = (122, 118, 114)
GLASS = SomeLit(0.2, (212, 208, 226), WINDOW_LILAC)
DARK_GLASS = SomeLit(0.2, (136, 154, 168))
FRAME = (110, 108, 130)
STEEL = (132, 90, 92)
OLIVE = (96, 104, 32)
RED = (164, 46, 52)

TOP, RIM = 1.2, 1.32
S0, S1, JOG = -1.71, 1.71, 1.28
P0, P1, NOTCH, BAY = -1.73, 0.38, -1.3, 0.47
B0, B1 = 0.24, 0.99                     # the bay with the portal
FLOORS = (0.055, 0.283, 0.511, 0.739, 0.967)
H, W = 0.165, 0.19


def brick():
    return streaked(FR, bricks(FR, BRICK),
                    (120, 76, 56), length=0.5, h=0.12, share=0.35)


def windows(model, side, wall, at, floors, glass=GLASS):
    for z in floors:
        sashes(model, FR, side, wall, at, W, z, H, cols=3, rows=4, glass=glass,
               frame=FRAME)


def open_window(model, side, wall, t, z, glass=GLASS):
    """A window whose upper sash stands out over it."""
    windows(model, side, wall, (t,), (z,), glass)
    ds, dp = INWARD[side]
    out, low, high = 0.11, z + 0.09, z + H + 0.01

    def at(u, d):
        return (t + u, wall - dp * d) if dp else (wall - ds * d, t + u)

    def corner(u, d, h):
        return FR.world(*at(u, d), h)
    w = W * 0.56
    top = [corner(-w, 0.005, high), corner(w, 0.005, high),
           corner(w, out, low), corner(-w, out, low)]
    panes = glazing(along(FR, *at(-w, 0.0), 0 if dp else 90),
                    shade(glass.glass, 0.86), FRAME, s=w / 2, p=out / 3, w=0.3)
    add_solid(model, [(x, y, h - 0.014) for x, y, h in top], top, FRAME,
              top_shader=panes)
    for u in (-w, w):
        add_face(model, [corner(u, 0.004, high - 0.01), corner(u, 0.004, low),
                         corner(u, out, low - 0.01)], (150, 84, 80),
                 outward=corner(-u, 0.03, low))


def outline(grow=0.0):
    g = grow
    return [(S0 - g, P0 - g), (JOG + g, P0 - g), (JOG + g, NOTCH - g),
            (S1 + g, NOTCH - g), (S1 + g, P1 + g), (B1 + g, P1 + g),
            (B1 + g, BAY + g), (B0 - g, BAY + g), (B0 - g, P1 + g),
            (S0 - g, P1 + g)]


def body(model):
    wall = brick()
    gravel = yard(FR, ROOF, blotch=0.3, grain=0.35)
    # Two convex halves and the bay: a prism is fanned from one corner.
    for r in ((S0, JOG, P0, P1), (JOG, S1, NOTCH, P1), (B0, B1, P1, BAY)):
        add_block(model, FR, *r, 0.0, TOP, BRICK, side_shader=wall,
                  top_shader=gravel)
    concrete = weathered((196, 194, 184), (150, 148, 138), size=0.1)
    ring, inner = outline(0.02), outline(-0.05)
    for i in range(len(ring)):
        j = (i + 1) % len(ring)
        quad = [ring[i], ring[j], inner[j], inner[i]]
        add_solid(model, [FR.world(*q, TOP) for q in quad],
                  [FR.world(*q, RIM) for q in quad], STONE,
                  side_shader=concrete, top_shader=concrete)
        # A narrow lip on it.
        limb(model, FR, [(*ring[i], RIM), (*ring[j], RIM)], 0.024,
             (146, 144, 136))
    front = [P1 - 0.22 - 0.31 * k for k in range(5)]
    windows(model, "s", S1, front, FLOORS[:3])
    windows(model, "s", S1, front[::2], FLOORS[3:4])
    for k, t in enumerate(front):
        open_window(model, "s", S1, t, FLOORS[4])
        if k % 2:
            open_window(model, "s", S1, t, FLOORS[3])
    side = "back p"
    windows(model, side, P1, (1.52, 1.21), FLOORS[:4], DARK_GLASS)
    for t in (1.52, 1.21):
        open_window(model, side, P1, t, FLOORS[4], DARK_GLASS)
    windows(model, side, BAY, (0.77, 0.45), (0.5, 0.728, 0.956), DARK_GLASS)
    at = [0.0 - 0.313 * k for k in range(6)]
    for t in at:
        open_window(model, side, P1, t, FLOORS[4], DARK_GLASS)
    windows(model, side, P1, at[:2], FLOORS[1:2], DARK_GLASS)
    windows(model, side, P1, (*at[:3], at[5]), (0.5,), DARK_GLASS)
    for t in at[3:5]:
        open_window(model, side, P1, t, 0.5, DARK_GLASS)
    # Behind, which pak128 never showed.
    back = [P0 + 0.24 + 0.327 * k for k in range(6)]
    windows(model, "back s", S0, back, FLOORS[:4])
    for t in back:
        open_window(model, "back s", S0, t, FLOORS[4])
    left = [S0 + 0.24 + 0.36 * k for k in range(8)]
    windows(model, "p", P0, left, FLOORS[1:4], DARK_GLASS)
    windows(model, "p", P0, left[4:], FLOORS[:1], DARK_GLASS)
    for t in left:
        open_window(model, "p", P0, t, FLOORS[4], DARK_GLASS)
    loading(model, "p", P0, left[0] + 0.12, left[1] + 0.25, left[3] - 0.02)


def loading(model, side, wall, *at):
    """Arches of the loading bays."""
    arches(model, FR, side, wall, at, 0.3, 0.42, (106, 58, 60), STONE)
    on_wall(model, FR, side, wall, at, 0.02, 0.02, 0.38, (76, 40, 42), 0.016)


def signs(model):
    # Painted on the bricks, the letters taller than wide.
    text, dot, z0, tall = "T. KUBES & CO.", 0.0218, 0.715, 1.2
    ink = lettering(FR, text, (222, 204, 184), None, along="s", start=-0.06,
                    z0=z0, dot=-dot, bold=True)

    def stretched(wx, wy, sx, sy, wz):
        return ink(wx, wy, sx, sy, z0 + (wz - z0) / tall)
    stretched.wants_z = True
    plate(model, FR, "back p", P1, box(-1.62, -0.04, z0, z0 + 7.4 * dot * tall),
          (222, 204, 184), shader=stretched)
    plate(model, FR, "back p", P1, box(-0.2, -0.06, 0.12, 0.25), (246, 238, 226),
          off=0.01)
    plate(model, FR, "back p", P1, box(-0.17, -0.09, 0.15, 0.22),
          (226, 150, 140), off=0.014)
    plate(model, FR, "back p", P1, box(0.05, 0.17, 0.0, 0.24), (120, 142, 156),
          off=0.01)


def portal(model):
    side = "back p"
    pale = (188, 184, 172)
    plate(model, FR, side, BAY, [(0.36, 0), (0.96, 0), (0.86, 0.28), (0.86, 0.34),
                                 (0.42, 0.34), (0.42, 0.28)], pale, off=0.03)
    for s in (0.4, 0.88):
        add_block(model, FR, s - 0.05, s + 0.05, BAY, BAY + 0.05, 0, 0.3, pale)
    add_block(model, FR, 0.38, 0.9, BAY, BAY + 0.05, 0.34, 0.54, pale)
    add_block(model, FR, 0.36, 0.92, BAY, BAY + 0.065, 0.53, 0.56, STONE)
    plate(model, FR, side, BAY + 0.05, box(0.42, 0.86, 0.36, 0.52), (96, 74, 78),
          off=0.004)
    wall_sign(model, FR, "1909", "back p", BAY + 0.05, 0.64, 0.375, dot=0.02,
              ink=(236, 218, 214), board=(96, 74, 78), off=0.008)
    wood = (156, 92, 24)
    plate(model, FR, side, BAY, box(0.46, 0.82, 0.0, 0.34), wood, off=0.034)
    for s in (0.55, 0.73):
        for z in (0.03, 0.13, 0.23):
            plate(model, FR, side, BAY, box(s - 0.065, s + 0.065, z, z + 0.08),
                  (78, 72, 56), off=0.038)
    # The carved eagle under the parapet.
    for pts in (((0.62, 1.02), (0.68, 1.02), (0.68, 1.3), (0.6, 1.3)),
                ((0.66, 1.2), (0.98, 1.27), (0.94, 1.32), (0.66, 1.3)),
                ((0.62, 1.2), (0.62, 1.3), (0.34, 1.32), (0.3, 1.27)),
                ((0.68, 1.14), (0.86, 1.22), (0.68, 1.24)),
                ((0.62, 1.14), (0.62, 1.24), (0.44, 1.22))):
        plate(model, FR, side, BAY + 0.02, pts, (176, 174, 164), off=0.02)


def vent(model, s, p, z):
    lathe(model, FR, s, p, [(z, 0.026, (240, 240, 240)),
                            (z + 0.09, 0.026, (44, 44, 46)),
                            (z + 0.1, 0.036, (44, 44, 46)),
                            (z + 0.15, 0.02, (44, 44, 46))], n=8)


def penthouse(model):
    s0, s1, p0, p1 = 0.2, 1.04, -1.08, -0.05
    low, high = TOP + 0.43, TOP + 0.64
    wall = brick()
    inside = FR.world(0.6, -0.5, TOP + 0.1)
    for a, b, za, zb in (((s1, p0), (s1, p1), low, low),
                         ((s1, p1), (s0, p1), low, high),
                         ((s0, p1), (s0, p0), high, high),
                         ((s0, p0), (s1, p0), high, low)):
        add_face(model, [FR.world(*a, TOP), FR.world(*b, TOP),
                         FR.world(*b, zb), FR.world(*a, za)], BRICK,
                 outward=inside, shader=wall)
    fall = (high - low) / (s1 - s0)
    ring = [(s1 + 0.05, p0 - 0.05, low - 0.05 * fall),
            (s1 + 0.05, p1 + 0.05, low - 0.05 * fall),
            (s0 - 0.03, p1 + 0.05, high + 0.03 * fall),
            (s0 - 0.03, p0 - 0.05, high + 0.03 * fall)]
    add_solid(model, [FR.world(*q) for q in ring],
              [FR.world(s, p, z + 0.03) for s, p, z in ring], RED,
              side_color=(126, 26, 34),
              top_shader=tiles(along(FR, s1 + 0.05, 0.0, 90), RED))
    for k, t in enumerate((-0.91, -0.6, -0.27)):
        if k % 2:
            open_window(model, "s", s1, t, TOP + 0.05)
        else:
            windows(model, "s", s1, (t,), (TOP + 0.05,))
        open_window(model, "s", s1, t, TOP + 0.235)
        windows(model, "back s", s0, (t,), (TOP + 0.08, TOP + 0.35), DARK_GLASS)
    windows(model, "p", p0, (0.45, 0.8), (TOP + 0.1,), DARK_GLASS)
    # What is left of a painted wall, and a banner.
    plate(model, FR, "back p", p1, ((0.2, TOP), (1.04, TOP), (1.04, TOP + 0.1),
                                    (0.52, TOP + 0.5), (0.2, TOP + 0.56)),
          (226, 194, 150), off=0.004,
          shader=weathered((230, 200, 156), (196, 152, 116), size=0.08))
    rose = weathered((236, 176, 156), (196, 128, 110), size=0.06)
    plate(model, FR, "back p", p1, ((0.86, TOP + 0.08), (0.6, TOP + 0.05),
                                    (0.36, TOP + 0.2), (0.44, TOP + 0.4),
                                    (0.6, TOP + 0.38), (0.9, TOP + 0.2)),
          (236, 176, 156), off=0.008, shader=rose)
    plate(model, FR, "back p", p1, box(0.24, 0.44, TOP + 0.06, TOP + 0.14),
          (250, 234, 220), off=0.014)
    open_window(model, "back p", p1, 0.33, TOP + 0.31, DARK_GLASS)
    for s, p in ((0.34, -0.95), (0.62, -0.26)):
        vent(model, s, p, low + (s1 - s) * fall)


def knob(model, s, p, z, r=0.066):
    lathe(model, FR, s, p, [(z, r * 0.7, OLIVE), (z + 0.04, r, OLIVE),
                            (z + 0.09, r, OLIVE), (z + 0.13, r * 0.4, OLIVE)],
          n=9)


def tanks(model):
    for p in (-0.92, -0.385, 0.15):
        s, r, z = -1.0, 0.19, TOP
        coat = plated(FR, s, p, STEEL, stain=(84, 52, 54), share=0.5, n=9,
                      h=0.24, seam=0.84)
        lathe(model, FR, s, p, [(z, r * 0.96, STEEL), (z + 0.04, r, STEEL),
                                (z + 0.62, r, STEEL), (z + 0.8, 0.07, STEEL),
                                (z + 0.83, 0.07, STEEL)], side_shader=coat)
        knob(model, s, p, z + 0.82, 0.062)
        pipe = (168, 122, 122)
        lathe(model, FR, s + 0.42, p, [(z, 0.06, pipe), (z + 0.04, 0.06, pipe)],
              n=10)
        limb(model, FR, [(s + 0.42, p, z), (s + 0.42, p, z + 0.17),
                         (s + 0.36, p, z + 0.23), (s + 0.15, p, z + 0.23)],
             0.066, pipe)
        # The caged ladder.
        for a in (-0.03, 0.03):
            limb(model, FR, [(s + a + 0.08, p - 0.2, z),
                             (s + a + 0.08, p - 0.2, z + 0.8)], 0.012,
                 (130, 128, 128))
        for k in range(8):
            h = z + 0.12 + 0.08 * k
            limb(model, FR, [(s + 0.04, p - 0.2, h), (s + 0.12, p - 0.2, h)],
                 0.012, (150, 148, 148))
        for h in (z + 0.72, z + 0.8):
            limb(model, FR, [(s + 0.04, p - 0.2, h), (s + 0.04, p - 0.28, h),
                             (s + 0.14, p - 0.28, h), (s + 0.14, p - 0.2, h)],
                 0.012, (150, 148, 148))
        wall_sign(model, along(FR, s, p, 30), "TK", "s", r, 0.0, z + 0.46,
                  dot=0.019, ink=(206, 160, 158), board=None, off=0.004)
    for s in (0.1, -0.2, -0.5):
        lathe(model, FR, s, -1.45, [(TOP, 0.1, (232, 232, 232)),
                                    (TOP + 0.46, 0.1, (232, 232, 232))], n=16)
        add_spheroid(model, FR, s, -1.45, TOP + 0.46, 0.1, (240, 240, 240),
                     rise=0.9, dome=True)


def roof(model):
    for s, p in ((1.33, -1.03), (1.37, 0.04), (-0.47, 0.07), (-0.55, -1.05)):
        knob(model, s, p, TOP)
    louvre = sheeting(FR, (150, 148, 138), pitch=9.0, depth=0.0)
    add_block(model, FR, -0.42, -0.2, -0.5, -0.12, TOP, TOP + 0.26,
              (150, 148, 138), side_shader=louvre, top_shader=weathered(
                  (150, 148, 140), (70, 70, 68), size=0.06))
    for k in range(5):
        for side, wall, m, w in (("s", -0.2, -0.31, 0.36),
                                 ("back p", -0.12, -0.31, 0.2),
                                 ("back s", -0.42, -0.31, 0.36),
                                 ("p", -0.5, -0.31, 0.2)):
            z = TOP + 0.03 + 0.048 * k
            on_wall(model, FR, side, wall, (m,), w, z, z + 0.014, (92, 90, 82))
    pale = (226, 222, 214)
    for s, p in ((-0.42, 0.0), (-0.62, -0.72)):
        limb(model, FR, [(s, p, TOP), (s, p, TOP + 0.21), (s + 0.12, p, TOP + 0.24)],
             0.06, pale)
    # A rooflight that leans.
    limb(model, FR, [(1.33, -0.52, TOP), (1.4, -0.56, TOP + 0.16)], 0.13, pale)
    limb(model, FR, [(1.4, -0.56, TOP + 0.16), (1.405, -0.563, TOP + 0.175)],
         0.12, (40, 40, 42))


def grounds():
    yellow, line = (178, 172, 104), (160, 158, 154)
    lines = [(-0.02 - 0.09 * k, 0.5, 0.06 - 0.09 * k, 0.92, 0.04, yellow)
             for k in range(5)]
    for p in (0.55, 1.1, 1.66):
        lines.append((1.2, p, 1.66, p, 0.02, line))
    for p in (0.78, 1.2, 1.62):
        lines.append((-0.3, p, 0.18, p, 0.02, line))
    return yard(FR, COBBLE, blotch=0.12, laid=stones, zones=(
        (-1.74, 1.74, -1.76, 1.76, KERB),
        (-1.71, 1.71, -1.73, 1.73, (118, 114, 104)),
        (0.6, 0.95, 1.7, 1.86, TARMAC), (-1.55, -0.3, 1.7, 1.86, TARMAC)),
        lines=()), yard(FR, TARMAC, blotch=0.2, grain=0.1, lines=lines)


def works_yard(model):
    concrete = weathered((190, 186, 176), (150, 146, 136), size=0.12)
    for s in (-0.44, -1.71):
        ring = [(s - 0.04, P1, 0.13), (s + 0.04, P1, 0.13), (s + 0.04, 1.3, 0.1),
                (s - 0.04, 1.3, 0.1)]
        add_solid(model, [FR.world(a, b, 0) for a, b, _ in ring],
                  [FR.world(*q) for q in ring], STONE, side_shader=concrete,
                  top_shader=concrete)
        for k in range(6):
            p = 1.32 + 0.055 * k
            add_block(model, FR, s - 0.04, s + 0.04, p, p + 0.05, 0,
                      0.09 - 0.014 * k,
                      (200, 190, 110) if k % 2 else (130, 128, 120))
    loading(model, "back p", P1, -0.66, -1.04, -1.43)
    for s, p, c in ((1.45, 0.82, (200, 0, 44)), (1.45, 1.38, (0, 222, 96)),
                    (-0.06, 1.0, (120, 36, 240)), (-0.06, 1.41, (240, 26, 32))):
        motorcar(model, FR, s, p, c)

    def ribbed(f, a, b, w):
        add_block(model, f, a, b, -w, w, 0.07, 0.24, (184, 0, 0),
                  side_shader=sheeting(FR, (184, 0, 0), pitch=0.09, depth=0.3))
    blue = (30, 132, 246)
    for s in (-1.04, -1.44):
        artic(model, FR, s, 0.76, a=90, cab=blue, length=0.7, load=ribbed)
    motorcar(model, FR, -0.68, 1.24, (116, 172, 240), a=-90,
             kind="camper", hood=(24, 24, 28))
    forklift(model, FR, -0.62, 0.66, 90)
    # The board and the fence at the street.
    limb(model, FR, [(1.76, 0.48, 0), (1.76, 0.48, 0.1)], 0.02, KERB)
    plate(model, FR, "s", 1.76, box(0.42, 0.54, 0.08, 0.16), (232, 222, 206),
          off=0.012)
    palings(model, FR, [(1.7, NOTCH - 0.02), (1.7, -1.74), (1.3, -1.74)], 0.0,
            0.2, (232, 232, 232), rails=(0.2, 0.85))
    for s, p, a in ((1.43, 1.8, 180), (0.02, 1.8, 180), (-1.72, 1.16, 180),
                    (-1.72, 1.8, 180), (1.8, 1.07, 0)):
        street_lamp(model, FR, s, p, 0.34, a=a, colour=(26, 26, 28))


def goods_factory():
    model = Model()
    rim, tarmac = grounds()
    ground(model, PLOT, rim)
    add_face(model, [FR.world(s, p, 0.004) for s, p in
                     rect(-1.71, 1.71, P1, 1.73)], TARMAC,
             outward=FR.world(0, 0, -1), shader=tarmac)
    body(model)
    signs(model)
    portal(model)
    penthouse(model)
    tanks(model)
    roof(model)
    works_yard(model)
    return model, stack(model, FR, 1.5, -1.48, 0.08, 2.72)
