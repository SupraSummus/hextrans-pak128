"""The builders' yard: a whitewashed shed in four bays, the first of them
the shop, the others open racks of timber; pallets, sheets and boards on
bare earth inside a fence."""
from __future__ import annotations

import numpy as np

from tools.threed.building_kit import ground, plot_corners
from tools.threed.plot import box, gateway, limb, on_wall, plate, sashes
from tools.threed.props import along, forklift, turned_frame, wall_sign
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import add_block, add_face, add_solid
from tools.threed.textures import (
    cloud, masonry, seams, sheeting, thawed, weathered, yard)

DIMS = (3, 2)
# As the original's plot, 2.48 by 3.72, the gate in a long side.
PLOT = (turned_frame(DIMS, 120), 1.24, 1.86)
FR = PLOT[0]
S, P = PLOT[1:]
WALL = -0.62                # the shed's front towards the yard
EAVE, RIDGE, BAY = 0.5, 0.65, 0.62

LIME = (254, 254, 252)
ROOF = (128, 128, 128)
EARTH = (108, 99, 80)
FENCE = (240, 240, 240)
IRON = (20, 20, 20)
GLASS = (152, 152, 176)
STEEL = (176, 176, 176)
BOARD = (198, 156, 146)
PINE = (255, 200, 76)
CLAY = (206, 114, 86)
RED, WHITE = (206, 12, 16), (250, 250, 250)


def earth():
    ruts = [(0.95, 0.05, 0.3, -0.25, 0.09, (78, 72, 60)),
            (0.3, -0.25, -0.6, -0.3, 0.08, (82, 76, 62)),
            (0.1, 0.35, -0.5, 0.6, 0.08, (80, 74, 62)),
            (1.2, 0.2, 0.5, 0.35, 0.07, (84, 78, 64))]

    def trodden(wx, wy, sx, sy):
        s, p = FR.local(wx, wy)
        way = np.hypot((s - 0.35) / 1.1, (p - 0.1) / 0.62)
        return np.clip(1.4 - 1.4 * way, 0, 0.6) \
            * (0.4 + cloud(s, p, 0.14))
    return thawed(yard(FR, EARTH, blotch=0.5, grain=0.1, lines=ruts), trodden)


def ridges():
    """The four ridges, along `p` in the middle of the bays."""
    return [S - BAY * (k + 0.5) for k in range(4)]


def shed(model):
    coat = weathered(LIME, (216, 214, 200), size=0.18, share=0.3)
    # The walls, each up to the saw of the roof.
    for wall, s0 in ((-P, -S), (WALL, S - BAY)):
        for r in ridges():
            if r - BAY / 2 < s0 - 1e-6:
                continue
            for t0, t1 in ((wall, wall + 0.03),) if wall < WALL else (
                    (wall - 0.03, wall),):
                foot = [(r - BAY / 2, t0), (r + BAY / 2, t0),
                        (r + BAY / 2, t1), (r - BAY / 2, t1)]
                add_solid(model, [FR.world(*q, 0.0) for q in foot],
                          [FR.world(*q, EAVE) for q in foot], LIME,
                          side_shader=coat)
                for t in (t0, t1):
                    add_face(model, [FR.world(r - BAY / 2, t, EAVE),
                                     FR.world(r + BAY / 2, t, EAVE),
                                     FR.world(r, t, RIDGE)], LIME,
                             outward=FR.world(r, (t0 + t1) / 2, 0.5),
                             shader=coat)
    for a, b in ((S - 0.03, S), (-S, 0.03 - S), (S - BAY - 0.03, S - BAY)):
        add_block(model, FR, a, b, -P, WALL, 0.0, EAVE, LIME, side_shader=coat)
    # Ribbed sheets over the bays, a little proud of the walls.
    lie = along(FR, 0, 0, 90)
    ribs = seams(lie, ROOF, pitch=0.06)
    p0, p1, t = -P - 0.0, WALL + 0.06, 0.02
    for r in ridges():
        for d in (-1, 1):
            e = r + d * BAY / 2
            low = [FR.world(r, p0, RIDGE), FR.world(e, p0, EAVE),
                   FR.world(e, p1, EAVE), FR.world(r, p1, RIDGE)]
            add_solid(model, low, [(x, y, z + t) for x, y, z in low], ROOF,
                      top_shader=ribs)
    # Posts and trusses along the open bays.
    white = (232, 232, 232)
    for s in (S - BAY, S - 2 * BAY, S - 3 * BAY, 0.05 - S):
        for d in (-0.03, 0.03):
            limb(model, FR, [(s + d, WALL - 0.02, 0.0),
                             (s + d, WALL - 0.02, EAVE)], 0.026, white)
    for r in ridges()[1:]:
        h = BAY / 2 - 0.03
        limb(model, FR, [(r - h, WALL, EAVE - 0.01), (r, WALL, RIDGE - 0.02),
                         (r + h, WALL, EAVE - 0.01)], 0.022, white)
        limb(model, FR, [(r - h, WALL, EAVE - 0.07), (r, WALL, RIDGE - 0.09),
                         (r + h, WALL, EAVE - 0.07)], 0.018, white)


def shop(model):
    for p in (-1.6, -0.84):
        gateway(model, FR, "s", S, p, 0.29, 0.25, leaf=GLASS, frame=IRON)
        on_wall(model, FR, "s", S, (p,), 0.29, 0.0, 0.03, LIME, 0.016)
        on_wall(model, FR, "s", S, (p,), 0.29, 0.03, 0.045, IRON, 0.018)
    for side, wall, at in (("s", S, -1.22), ("back p", WALL, 0.865)):
        gateway(model, FR, side, wall, at, 0.3, 0.27, leaf=GLASS, frame=IRON,
                leaves=2)
        on_wall(model, FR, side, wall, (at,), 0.3, 0.12, 0.134, IRON, 0.02)
    wall_sign(model, FR, "FABS BUILDERS YARD", (-1.23, S), "p", 1, 0.345,
              dot=0.0128, ink=RED, board=None, off=0.008, bold=True)
    gateway(model, FR, "back s", S - BAY - 0.03, -0.95, 0.13, 0.26,
            leaf=(76, 64, 48), frame=(150, 146, 136))
    bars = dict(cols=4, rows=2, glass=(166, 160, 178), frame=(98, 90, 108))
    sashes(model, FR, "p", -P, ridges(), 0.2, 0.31, 0.12, **bars)
    # Where the plaster has come off.
    brick = masonry(FR, (176, 124, 92), h=0.03, w=0.06, vary=0.5)
    for side, wall, corner, way, w, h in (
            ("p", -P, -S, 1, 0.27, 0.27), ("back s", -S, -P, 1, 0.13, 0.27),
            ("p", -P, S, -1, 0.05, 0.15), ("s", S, -P, 1, 0.05, 0.15)):
        for k, colour, off, kw in ((1.0, WHITE, 0.004, {}),
                                   (0.84, (176, 124, 92), 0.008,
                                    {"shader": brick})):
            plate(model, FR, side, wall, [
                (corner, 0.0), (corner + way * k * w, 0.0),
                (corner + way * k * w, 0.2 * k * h),
                (corner + way * 0.45 * k * w, 0.75 * k * h),
                (corner, k * h)], colour, off=off, **kw)
    for k, colour, off, kw in ((1.0, WHITE, 0.004, {}),
                               (0.8, (176, 124, 92), 0.008, {"shader": brick})):
        plate(model, FR, "p", -P, [
            (-0.13 - 0.14 * k, 0.0), (-0.13 + 0.12 * k, 0.0),
            (-0.13 + 0.05 * k, 0.08 * k), (-0.13 - 0.1 * k, 0.09 * k)],
            colour, off=off, **kw)


def rack(model, s0, s1, p0, p1, *, bare, colour=BOARD, h=0.36, n=4,
         posts=STEEL):
    """Boards on three shelves between posts; `bare` the parts of a shelf,
    `(shelf, from, to)` as shares of its length, that are sold out."""
    for k in range(3):
        z = 0.05 + h / 3 * k
        add_block(model, FR, s0, s1, p0, p1, z, z + 0.018, (206, 206, 206))
        parts, start = [], 0.0
        for a, b in sorted((a, b) for shelf, a, b in bare if shelf == k):
            parts.append((start, a))
            start = b
        parts.append((start, 1.0))
        for a, b in parts:
            if b - a < 0.02:
                continue
            q0, q1 = p0 + (p1 - p0) * a, p0 + (p1 - p0) * b
            add_block(model, FR, s0 + 0.015, s1 - 0.015, q0 + 0.01, q1 - 0.01,
                      z + 0.018, z + 0.085, colour,
                      side_shader=sheeting(FR, colour, pitch=0.05, depth=0.22),
                      top_shader=seams(along(FR, 0, 0, 90), colour, pitch=0.045,
                                       across=True))
    for k in range(n):
        p = p0 + 0.1 + (p1 - p0 - 0.2) * k / (n - 1)
        for s in (s0 - 0.015, s1 + 0.015):
            add_block(model, FR, s - 0.018, s + 0.018, p - 0.022, p + 0.022,
                      0.0, h, posts)


def fence(model, *runs, h=0.15):
    """Upright sheets, a rail behind."""
    tin = sheeting(FR, FENCE, pitch=0.05, depth=0.3)
    for (s0, p0), (s1, p1) in runs:
        a, b = sorted((s0, s1))
        c, d = sorted((p0, p1))
        a, b = (a - 0.01, b + 0.01) if b - a < 0.01 else (a, b)
        c, d = (c - 0.01, d + 0.01) if d - c < 0.01 else (c, d)
        add_block(model, FR, a, b, c, d, 0.0, h, FENCE, side_shader=tin)


def gate(model):
    for p in (-0.32, 0.42):
        for k in range(8):
            limb(model, FR, [(1.21, p, 0.044 * k), (1.21, p, 0.044 * (k + 1))],
                 0.022, RED if k % 2 else WHITE)
    s0, s1, p0, p1 = 1.09, 1.235, 0.46, 0.61
    add_block(model, FR, s0, s1, p0, p1, 0.0, 0.21, (238, 238, 238))
    add_block(model, FR, s0 - 0.01, s1 + 0.005, p0 - 0.01, p1 + 0.01, 0.21,
              0.235, (112, 112, 114))
    for side, wall, at in (("s", s1, 0.535), ("p", p0, 1.165)):
        plate(model, FR, side, wall, box(at - 0.045, at + 0.045, 0.09, 0.18),
              GLASS)
    plate(model, FR, "back s", s0, box(0.49, 0.56, 0.0, 0.18), (112, 54, 66))


def builders_yard():
    model = Model()
    ground(model, earth(), DIMS, plot_corners(*PLOT))
    shed(model)
    shop(model)
    # Timber under the open bays.
    for r, bare in zip(ridges()[1:], (((2, 0.0, 0.4),), ((2, 0.5, 1.0),),
                                      ((2, 0.0, 0.6),))):
        rack(model, r - 0.2, r + 0.06, -1.6, -0.74, bare=bare, colour=PINE,
             h=0.33, n=3, posts=(96, 92, 84))
    edge = 0.012
    fence(model, ((S - edge, WALL), (S - edge, -0.35)),
          ((S - edge, 0.61), (S - edge, P)), ((-S, P - edge), (S, P - edge)),
          ((edge - S, WALL), (edge - S, P)))
    gate(model)
    rack(model, 0.7, 1.02, 0.7, 1.79, bare=((0, 0.0, 0.42), (2, 0.35, 0.45)))
    rack(model, -0.07, 0.25, 0.7, 1.79, bare=((2, 0.0, 0.1), (2, 0.45, 0.55)))
    # Roof tiles on pallets, two deep.
    tiles = speckle_shader(CLAY)
    for s in (-0.85, -1.095):
        for k in range(4):
            p = -0.43 + 0.265 * k + (0.06 if s < -1 else 0.0)
            add_block(model, FR, s - 0.1, s + 0.1, p - 0.12, p + 0.12, 0.0,
                      0.02, (108, 72, 38))
            add_block(model, FR, s - 0.11, s + 0.11, p - 0.125, p + 0.125,
                      0.02, 0.22, CLAY, side_shader=tiles, top_shader=tiles)
    # Folded sheets like tents, end to end.
    grey = speckle_shader((186, 186, 186))
    for k in range(5):
        p = 0.72 + 0.19 * k
        s1 = -0.62 + (0.12 if k > 2 else 0.0)
        ring = [(-1.18, p - 0.095), (s1, p - 0.095), (s1, p + 0.095),
                (-1.18, p + 0.095)]
        top = [(-1.18, p), (s1, p), (s1, p), (-1.18, p)]
        add_solid(model, [FR.world(*q, 0.0) for q in ring],
                  [FR.world(*q, 0.13) for q in top], (186, 186, 186),
                  side_shader=grey)
        plate(model, FR, "s", s1, [(p - 0.035, 0.01), (p + 0.035, 0.01),
                                   (p, 0.085)], (60, 60, 60))
    forklift(model, FR, 0.02, 0.0, 90, colour=(255, 250, 40))
    return model
