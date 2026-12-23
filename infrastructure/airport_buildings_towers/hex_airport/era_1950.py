"""The airport of 1950: speckled cream walls between courses of black and
white blocks, windows in orange wood."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.factory_kit import lattice_tower
from tools.threed.plot import edges, limb, on_wall
from tools.threed.props import along, chamfered, rect, ring_solid, wheel
from tools.threed.solids import Frame, add_block, add_face, add_roof
from tools.threed.textures import (
    _all, _grain, _z, felt, roofing, sheeting)

from .aerials import dish
from .parts import (
    BLACK, DUSK, H, LILAC, SLATE, WHITE, forecourt, glazed, windows)

RED = (232, 70, 66)
STONE = (255, 255, 224)
WOOD = (255, 176, 80)
FELT = (184, 178, 198)
ASPHALT, KERB = (122, 132, 144), (84, 92, 136)
GREYS = (BLACK, (112, 112, 116), (222, 222, 222), (84, 84, 88))
FIRST, STOREY = 0.24, 0.295     # top of the ground floor, one more


def chequer(fr: Frame, pitch=0.045):
    """Black, white and grey blocks by turns along a wall."""
    row = np.array(GREYS, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        return _all(row[np.floor((s + p) / pitch).astype(int) % len(row)])
    return _z(shader)


def speckled(fr: Frame):
    """Cream roughcast: grains of white, green and pink."""
    def shader(wx, wy, sx, sy, wz):
        k = np.stack([_grain(sx + d, sy + 3 * d) for d in (0, 7, 13)], 1)
        return _all(np.array(STONE, float) * (0.92 + 0.16 * k))
    return _z(shader)


def course(model, fr: Frame, ring, z0, z1, *, e):
    """Blocks along the `ring` of a house's walls, `e` thick either way."""
    paint = chequer(fr)
    for (s0, p0), (s1, p1) in edges(ring):
        add_block(model, fr, min(s0, s1) - e, max(s0, s1) + e,
                  min(p0, p1) - e, max(p0, p1) + e, z0, z1, BLACK,
                  side_shader=paint, top_shader=paint)


def street(model, fr: Frame, stripes=None):
    """The plot with a road along its front, the edges of it dashed in
    yellow; the pavement between road and house in `stripes`."""
    yellow = (250, 176, 40)
    dashes = [(s, p, s + 0.045, p, 0.022, yellow) for p in (-0.605, -0.33)
              for s in np.arange(-0.6, 0.6, 0.09)]
    zones = [(-0.62, 0.62, -0.62, -0.32, ASPHALT),
             (-0.62, 0.62, -0.42, -0.32, KERB)]
    if stripes:
        zones += [(-0.62, 0.62, q, q + 0.022, stripes)
                  for q in np.arange(-0.29, 0.0, 0.045)]
    forecourt(model, fr, (212, 204, 204), zones=zones, lines=dashes,
              setts=None)


# --- The terminals ------------------------------------------------------------

def terminal(floors, emblem=False):
    """`floors` over the ground floor, a glazed bay in front of them and a
    canopy over the pavement below it; the doors are on the back."""
    def build(model, fr: Frame):
        street(model, fr, stripes=(158, 146, 176))
        front, bay, half = 0.03, -0.155, 0.36
        top = FIRST + STOREY * floors
        coat = speckled(fr)
        for q in ((-H, H, front, H, 0.0), (-half, half, bay, front, 0.2)):
            add_block(model, fr, *q, top, STONE, side_shader=coat,
                      top_shader=felt(fr, FELT))
        ring = [(-H, front), (-half, front), (-half, bay), (half, bay),
                (half, front), (H, front), (H, H), (-H, H)]
        for k in range(floors):
            course(model, fr, ring, FIRST + STOREY * k - 0.02,
                   FIRST + STOREY * k + 0.04, e=0.004)
        course(model, fr, ring, top - 0.02, top + 0.085, e=0.022)
        add_block(model, fr, -half, half, front - 0.02, front + 0.02, top,
                  top + 0.02, WHITE)
        for s in (-0.31, 0.38):
            hatch(model, fr, s, 0.35, top)
        for k in range(floors):
            z = FIRST + STOREY * k
            glazed(model, fr, "p", bay, 0.04 - half, half - 0.04, z + 0.055,
                   z + 0.265, 4, SLATE, frame=WOOD)
            windows(model, fr, "p", front, (-0.49, 0.49), 0.1, z + 0.06,
                    z + 0.24, WOOD, SLATE, rim=0.02)
            panes(model, fr, "back p", H, (-0.436, -0.22, 0.0, 0.22, 0.436),
                  z + 0.05, z + 0.235, SLATE)
        panes(model, fr, "back p", H, (-0.22, 0.22), 0.06, 0.2, LILAC)
        for side, wall in (("back p", H), ("p", front)):
            for t in (-0.43, 0.0, 0.43):
                on_wall(model, fr, side, wall, (t,), 0.19, 0.0, 0.215, BLACK,
                        0.004)
                glazed(model, fr, side, wall, t - 0.078, t + 0.078, 0.0, 0.205,
                       3, LILAC, frame=WOOD)
        canopy(model, fr, front)
        if emblem:
            aeroplane(model, fr, 0.0, -0.06, top)
    return build


def panes(model, fr: Frame, side, wall, at, z0, z1, glass):
    """Narrow windows of two panes, the sill in the frame's colour."""
    for t in at:
        glazed(model, fr, side, wall, t - 0.05, t + 0.05, z0, z1, 2, glass,
               frame=WOOD, sill=0.05)


def canopy(model, fr: Frame, wall):
    """A sheet that hangs from the wall and swings up over the kerb, on
    six leaning posts."""
    line = [(wall, 0.2), (-0.12, 0.2), (-0.23, 0.225), (-0.34, 0.28),
            (-0.44, 0.355)]
    for (p, z), (q, y) in zip(line, line[1:]):
        for sign, tint in ((1, (250, 250, 244)), (-1, (158, 158, 176))):
            add_face(model, [fr.world(s, a, b + 0.008 * sign) for s, a, b in
                             ((-H, p, z), (H, p, z), (H, q, y), (-H, q, y))],
                     tint, outward=fr.world(0, (p + q) / 2, z - sign))
    limb(model, fr, [(-H, -0.44, 0.355), (H, -0.44, 0.355)], 0.02,
         (214, 214, 204))
    for k in range(6):
        s = -0.585 + 0.234 * k
        limb(model, fr, [(s, -0.33, 0.0), (s, -0.425, 0.345)], 0.02,
             (156, 156, 142))


def hatch(model, fr: Frame, s, p, z):
    """A roof hatch behind low rails."""
    add_block(model, fr, s - 0.07, s + 0.07, p - 0.05, p + 0.05, z, z + 0.025,
              (132, 134, 134))
    for (a, b), (c, d) in edges(rect(s - 0.09, s + 0.09, p - 0.07, p + 0.07)):
        limb(model, fr, [(a, b, z), (a, b, z + 0.06), (c, d, z + 0.06)],
             0.012, (64, 64, 66))


def aeroplane(model, fr: Frame, s, p, z):
    """The sign on the roof: an aeroplane that climbs off its pedestal."""
    teal, olive, red = (36, 140, 134), (122, 122, 34), (216, 34, 52)
    add_block(model, fr, s - 0.1, s + 0.12, p - 0.035, p + 0.035, z,
              z + 0.12, teal)
    nose, tail = (s, p - 0.08, z + 0.12), (s, p + 0.13, z + 0.25)
    limb(model, fr, [nose, tail], 0.05, olive)
    limb(model, fr, [tail, (s, p + 0.13, z + 0.33)], 0.035, (30, 52, 48))
    for sign in (-1, 1):            # the swept wings, seen from both sides
        wing = [fr.world(s, p - 0.07, z + 0.15), fr.world(s, p + 0.1,
                                                          z + 0.25),
                fr.world(s + sign * 0.26, p + 0.06, z + 0.2)]
        for d in (-1, 1):
            add_face(model, [np.add(q, (0, 0, 0.006 * d)) for q in wing], red,
                     outward=fr.world(s, p, z + 0.2 - d))


# --- The air mail -------------------------------------------------------------

def air_mail(model, fr: Frame):
    """A tall hall with two brick-red gates under a wide roof; a tug and
    its trailers in front."""
    street(model, fr)
    half, front, back, eave = 0.55, -0.31, 0.5, 0.61
    ridge, mid = 0.765, 0.1
    coat = speckled(fr)
    add_block(model, fr, -half, half, front, back, 0.0, eave, STONE,
              side_shader=coat)
    course(model, fr, rect(-half, half, front, back), eave - 0.12, eave - 0.01,
           e=0.004)
    for s in (-half, half):
        add_face(model, [fr.world(s, front, eave), fr.world(s, back, eave),
                         fr.world(s, mid, ridge - 0.01)], STONE,
                 outward=fr.world(0, mid, eave), shader=coat)
    e, tiles = 0.03, roofing(fr, (106, 104, 106), course=0.035, tab=0.04,
                             vary=0.08)
    for p, q in ((front - e, mid), (back + e, mid)):
        add_roof(model, fr, -half - e, half + e, p, q, eave - 0.005, ridge,
                 0.02, (106, 104, 106), shader=tiles)
    for t in (-0.28, 0.28):
        on_wall(model, fr, "p", front, (t - 0.01,), 0.46, 0.0, 0.385, BLACK,
                0.004)
        gate(model, fr, t, front, 0.43, 0.37)
    lights = {"p": (-0.4, -0.16, 0.16, 0.4),
              "back p": (-0.4, -0.16, 0.16, 0.4),
              "s": (-0.18, 0.09, 0.36), "back s": (-0.18, 0.09, 0.36)}
    for side, at in lights.items():
        wall = {"p": front, "back p": back, "s": half, "back s": -half}[side]
        windows(model, fr, side, wall, at, 0.17, 0.395, 0.485, (70, 70, 74),
                SLATE if side.endswith("p") else DUSK, rim=0.01)
    for side, wall, t in (("s", half, -0.21), ("back s", -half, -0.21),
                          ("back p", back, 0.0)):
        on_wall(model, fr, side, wall, (t,), 0.12, 0.0, 0.23, (56, 62, 66))
        on_wall(model, fr, side, wall, (t,), 0.09, 0.0, 0.21, (196, 132, 108),
                0.01)
    tug(model, along(fr, -0.15, -0.48, 0))
    for s in (-0.47, 0.23, 0.48):
        trailer(model, fr, s, -0.48)


def gate(model, fr: Frame, t, front, w, h):
    """A gate of brick-red slats."""
    n = 9
    for k in range(n):
        on_wall(model, fr, "p", front, (t,), w, h * k / n, h * (k + 1) / n,
                ((222, 158, 132), (196, 130, 106))[k % 2], 0.01)


def trailer(model, fr: Frame, s, p):
    """A flat trailer with crates."""
    for q in (-0.06, 0.06):
        for w in (-0.04, 0.04):
            wheel(model, fr, s + q, p + w, 0.022, (150, 40, 40), w=0.016)
    add_block(model, fr, s - 0.1, s + 0.1, p - 0.05, p + 0.05, 0.04, 0.09,
              (46, 58, 96))
    for q, h, tint in ((-0.045, 0.06, (212, 176, 124)),
                       (0.04, 0.045, (182, 148, 108))):
        add_block(model, fr, s + q - 0.038, s + q + 0.038, p - 0.035,
                  p + 0.035, 0.09, 0.09 + h, tint)


# --- The tower ----------------------------------------------------------------

def tower(model, fr: Frame):
    """A white block with chequered edges, a round control room on its
    side and two red and white masts; vehicles wait in front."""
    forecourt(model, fr)
    s0, s1, p0, p1, top = -0.42, 0.44, 0.08, 0.5, 1.25
    coat = speckled(fr)
    add_block(model, fr, s0, s1, p0, p1, 0.0, top, STONE, side_shader=coat,
              top_shader=felt(fr, (176, 172, 186)))
    ring = rect(s0, s1, p0, p1)
    course(model, fr, ring, 0.67, 0.75, e=0.012)
    course(model, fr, ring, top - 0.02, top + 0.09, e=0.03)
    wood, navy = WOOD, (40, 70, 112)
    for side, wall, spots in (
            ("p", p0, ((-0.33, 0.2, 0.1, wood), (-0.31, 0.5, 0.06, wood),
                       (0.0, 0.2, 0.12, wood), (0.32, 0.52, 0.06, wood),
                       (0.32, 0.3, 0.06, wood), (0.26, 0.86, 0.07, wood))),
            ("s", s1, ((0.29, 1.07, 0.12, navy), (0.29, 0.52, 0.12, wood),
                       (0.29, 0.3, 0.12, wood))),
            ("back p", p1, tuple((t, z, 0.11, wood) for z in (0.2, 0.5, 0.9)
                                 for t in (-0.25, 0.0, 0.26))),
            ("back s", s0, tuple((0.29, z, 0.12, wood)
                                 for z in (0.2, 0.5, 0.9)))):
        for at, z, w, frame in spots:
            windows(model, fr, side, wall, (at,), w, z, z + 0.12, frame, SLATE)
    for side, wall, at, z in (("s", s1, 0.29, 0.0), ("s", s1, 0.29, 0.77),
                              ("p", p0, 0.3, 0.0)):
        on_wall(model, fr, side, wall, (at,), 0.11, z, z + 0.2, navy)
        on_wall(model, fr, side, wall, (at,), 0.07, z + 0.01, z + 0.18,
                (72, 84, 96), 0.01)
    control_room(model, fr, -0.12, p0)
    for s, p, w, h, n in ((-0.25, 0.3, 0.1, 0.58, 6), (0.34, 0.28, 0.05,
                                                        0.36, 4)):
        lattice_tower(model, fr, s, p, w, 0.014, h, RED, z0=top, levels=n,
                      w=0.018)
        for k in range(1, n, 2):
            r = w + (0.014 - w) * k / n
            z = top + h * k / n
            for a, b in zip(rect(-r, r, -r, r), rect(-r, r, -r, r)[1:]
                            + [(-r, -r)]):
                limb(model, fr, [(s + a[0], p + a[1], z),
                                 (s + b[0], p + b[1], z)], 0.024, WHITE)
    add_block(model, fr, 0.32, 0.36, 0.26, 0.3, 1.6, 1.66, WHITE)
    limb(model, fr, [(-0.25, 0.3, 1.8), (-0.25, 0.3, 1.9)], 0.02, BLACK)
    dish(model, fr, -0.25, 0.3, 1.88, -90, (150, 148, 152))
    stair_truck(model, along(fr, -0.38, -0.38, 45))
    tug(model, along(fr, -0.02, -0.31, 45))
    van(model, along(fr, 0.42, -0.29, 90))


def half_ring(s, p, r, n=10):
    """Plan points round the `-p` side of `(s, p)`."""
    return [(s - r * math.cos(math.pi * k / n),
             p - r * math.sin(math.pi * k / n)) for k in range(n + 1)]


def control_room(model, fr: Frame, s, p):
    def layer(r0, z0, r1, z1, colour, **kw):
        ring_solid(model, fr, half_ring(s, p, r0), z0, half_ring(s, p, r1),
                   z1, colour, **kw)
    layer(0.02, 0.46, 0.2, 0.66, (196, 198, 170))
    layer(0.2, 0.66, 0.33, 0.9, (196, 198, 170))
    layer(0.33, 0.9, 0.33, 1.0, (206, 204, 216), side_shader=sheeting(
        fr, (214, 212, 224), pitch=0.06, depth=0.3))
    layer(0.335, 1.0, 0.335, 1.02, (150, 74, 40))
    layer(0.325, 1.02, 0.325, 1.12, (206, 212, 236))
    layer(0.335, 1.12, 0.335, 1.14, (150, 74, 40))
    for a, b in half_ring(s, p, 0.33, 12):
        limb(model, fr, [(a, b, 1.0), (a, b, 1.13)], 0.018, (150, 74, 40))
    layer(0.35, 1.14, 0.35, 1.19, STONE)
    layer(0.35, 1.19, 0.2, 1.27, STONE)


# --- Vehicles -----------------------------------------------------------------

def stair_truck(model, f: Frame):
    """A belt loader, its belt raised."""
    for q in (-0.09, 0.13):
        for w in (-0.05, 0.05):
            wheel(model, f, q, w, 0.032, (90, 90, 92))
    add_block(model, f, -0.12, 0.17, -0.045, 0.045, 0.04, 0.09, (56, 54, 50))
    add_block(model, f, 0.1, 0.15, -0.035, 0.035, 0.09, 0.17, (30, 150, 50))
    for side in (-0.045, 0.045):
        limb(model, f, [(-0.24, side, 0.03), (0.17, side, 0.42)], 0.016,
             BLACK)
    limb(model, f, [(-0.24, 0.0, 0.035), (0.17, 0.0, 0.425)], 0.05,
         (226, 220, 196))
    for side in (-0.04, 0.04):
        limb(model, f, [(0.12, side, 0.08), (0.12, side, 0.37)], 0.014,
             (70, 60, 90))


def tug(model, f: Frame):
    """A low tractor on four big wheels, chequered yellow and black."""
    yellow = (226, 172, 36)
    for q in (-0.12, 0.12):
        for w in (-0.075, 0.075):
            wheel(model, f, q, w, 0.055, (150, 112, 70), w=0.05)

    def shader(wx, wy, sx, sy, wz):
        s, p = f.local(wx, wy)
        odd = (np.floor(s / 0.028) + np.floor(wz / 0.03)
               + np.floor(p / 0.028)) % 2 == 0
        return _all(np.where(odd[:, None], yellow, BLACK).astype(float))
    add_block(model, f, -0.2, 0.2, -0.045, 0.045, 0.05, 0.13, yellow,
              side_shader=_z(shader), top_shader=_z(shader))
    add_block(model, f, -0.04, 0.05, -0.04, 0.04, 0.11, 0.15, (196, 92, 50))


def van(model, f: Frame):
    """The follow-me car: a white van with a red and white roof."""
    wheels_at = [(q, w) for q in (-0.11, 0.11) for w in (-0.075, 0.075)]
    for q, w in wheels_at:
        wheel(model, f, q, w, 0.03, (120, 120, 120), w=0.02)
    plan = chamfered(-0.21, 0.21, 0.088, 0.02)
    ring_solid(model, f, plan, 0.03, plan, 0.13, (250, 246, 236))
    ring_solid(model, f, plan, 0.13, chamfered(-0.18, 0.2, 0.08, 0.02),
               0.165, (72, 76, 82))

    def shader(wx, wy, sx, sy):
        s, p = f.local(wx, wy)
        odd = (np.floor(s / 0.036) + np.floor(p / 0.036)) % 2 == 0
        return _all(np.where(odd[:, None], (232, 24, 24),
                             (244, 244, 244)).astype(float))
    top = chamfered(-0.18, 0.2, 0.082, 0.02)
    ring_solid(model, f, top, 0.165, top, 0.18, (240, 234, 220),
               top_shader=shader)
