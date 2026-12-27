"""MT_HOTEL_0: a mountain hotel, a long house under a tall shingled roof
with a shed dormer on each half, a cross wing with its porch between them
and an octagonal look-out tower behind the ridge."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import wall_quad
from tools.threed.drawn import area, drawn, fine_tiles
from tools.threed.panes import SomeLit
from tools.threed.plot import lathe, limb, on_wall
from tools.threed.props import along, fir, plot_of, rect, shade, shrub
from tools.threed.render import Model
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_spheroid)
from tools.threed.textures import cloud, sheeting, yard

DIMS = (2, 2)
PLOT = plot_of(DIMS, (120, 1.24, 1.24))
TURN = -24              # of the house on its plot
DEEP, LONG = 0.56, 1.02     # half its walls
EAVE, RIDGE = 0.33, 0.96
OVER, HIP = 0.08, 0.26
SHINGLE = (250, 240, 236)
LOG, PINE, CREAM = (104, 62, 50), (236, 152, 60), (240, 206, 158)
PANES = (92, 104, 128)


def slope(a):
    """Height of the main roof `a` before or behind its ridge."""
    return RIDGE - (RIDGE - EAVE) * abs(a) / DEEP


def thawing(coat):
    """Snow-white shingles that turn bluish in broad patches."""
    def shader(wx, wy, sx, sy):
        rgb, keep = coat(wx, wy, sx, sy)
        k = np.clip(3 * cloud(wx, wy, 0.45, 5) - 1.2, 0, 1)[:, None]
        return rgb * (1 - k * np.array((0.36, 0.26, 0.12))), keep
    return shader


def slab(model, f, pts, colour, thick=0.022):
    """A roof plane through `(s, p, z)` points of the frame, with its
    edge and its underside."""
    mid = np.mean([f.world(*q) for q in pts], axis=0)
    low = mid - np.array((0, 0, 5.0))
    lean = np.subtract(f.world(*pts[1]), f.world(*pts[0]))
    course = Frame(lean[:2], origin=f.world(*pts[0])[:2])
    top = [f.world(s, p, z + thick) for s, p, z in pts]
    under = [f.world(*q) for q in pts]
    add_face(model, top, colour, outward=low,
             shader=thawing(fine_tiles(course, colour)))
    add_face(model, under, shade(colour, 0.6), outward=mid * 1.0 + (0, 0, 5.0))
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        add_face(model, [under[i], under[j], top[j], top[i]],
                 shade(colour, 0.7), outward=mid)


def main_house(model, f):
    logs = sheeting(f, LOG, pitch=0.5, depth=0.0)
    add_block(model, f, -DEEP - 0.09, DEEP + 0.09, -LONG - 0.09, LONG + 0.09,
              0.0, 0.012, (178, 180, 174), top_shader=paving(f))
    add_block(model, f, -DEEP, DEEP, -LONG, LONG, 0.0, EAVE, LOG,
              side_shader=logs)
    a, b = DEEP + OVER, LONG + OVER
    z = slope(a)
    for d in (-1, 1):
        slab(model, f, [(d * a, -b, z), (d * a, b, z), (0, b - HIP, RIDGE),
                        (0, HIP - b, RIDGE)], SHINGLE)
        slab(model, f, [(-a, d * b, z), (a, d * b, z), (0, d * (b - HIP),
                                                         RIDGE)], SHINGLE)
        # Cream boards on the gable ends, rows of windows all round.
        on_wall(model, f, "p" if d < 0 else "back p", d * LONG, [0.0],
                2 * DEEP - 0.02, 0.0, EAVE - 0.03, CREAM, 0.004)
        on_wall(model, f, "p" if d < 0 else "back p", d * LONG,
                [-0.42, -0.21, 0.0, 0.21, 0.42], 0.1, 0.08, 0.25,
                (170, 88, 56), 0.008)
        on_wall(model, f, "p" if d < 0 else "back p", d * LONG,
                [-0.42, -0.21, 0.0, 0.21, 0.42], 0.06, 0.1, 0.23, PANES, 0.011)
    for side, d in (("s", DEEP), ("back s", -DEEP)):
        at = [q for q in np.linspace(-0.88, 0.88, 9)
              if side != "s" or abs(q - 0.07) > 0.28]
        on_wall(model, f, side, d, at, 0.15, 0.06, 0.25, (62, 34, 32), 0.005)
        on_wall(model, f, side, d, at, 0.1, 0.09, 0.22, (176, 124, 74), 0.008)
        on_wall(model, f, side, d, [q + 0.02 for q in at], 0.05, 0.1, 0.21,
                PANES, 0.01)


def paving(f):
    return yard(f, (150, 152, 142), setts=0.045, grain=0.5)


def dormers(model, f):
    """A long shed dormer on each half of both slopes."""
    for d in (-1, 1):
        for mid in (-0.53, 0.56):
            low, high, w = d * 0.43, d * 0.1, 0.29
            z = 0.6
            y0, y1 = mid - w, mid + w
            # Cheeks and front under the shallower roof.
            top = [(low, y0, z), (low, y1, z), (high, y1, slope(high)),
                   (high, y0, slope(high))]
            for y in (y0, y1):
                add_face(model, [f.world(low, y, slope(low)),
                                 f.world(low, y, z),
                                 f.world(high, y, slope(high))], PINE,
                         outward=f.world(low, mid, 0.5))
            add_face(model, [f.world(low, y0, slope(low) - 0.02),
                             f.world(low, y1, slope(low) - 0.02),
                             f.world(low, y1, z), f.world(low, y0, z)],
                     (92, 74, 68), outward=f.world(0, mid, 0.5))
            on_wall(model, f, "s" if d > 0 else "back s", low,
                    [mid + q for q in (-0.18, -0.06, 0.06, 0.18)], 0.085,
                    slope(low) + 0.01, z - 0.015, SomeLit(0.4, PANES), 0.006)
            out = d * 0.035
            slab(model, f, [(low + out, y0 - 0.03, z - 0.02),
                            (low + out, y1 + 0.03, z - 0.02),
                            (high, y1 + 0.03, slope(high) + 0.01),
                            (high, y0 - 0.03, slope(high) + 0.01)], SHINGLE)
            limb(model, f, [(low + out, y0 - 0.03, z - 0.02),
                            (low + out, y1 + 0.03, z - 0.02)], 0.016, PINE)


def cross_wing(model, f):
    """The wing that comes out of the ridge over the porch."""
    mid, w, front, z = 0.07, 0.2, 0.7, 0.6
    boards = sheeting(f, PINE, pitch=0.05, depth=0.1)
    add_block(model, f, 0.0, front, mid - w, mid + w, 0.0, z, PINE,
              side_shader=boards)
    on_wall(model, f, "s", front, [mid - 0.08, mid + 0.08], 0.09, 0.46, 0.57,
            (74, 78, 84))
    o = w + 0.05
    ridge = RIDGE - 0.01
    back = front - 0.34
    for d in (-1, 1):
        slab(model, f, [(front + 0.05, mid + d * o, z - 0.02),
                        (0.0, mid + d * o, z - 0.02), (0.0, mid, ridge),
                        (back, mid, ridge - 0.02)], SHINGLE)
        # A small eye in each slope.
        limb(model, f, [(back - 0.08, mid + d * 0.13, 0.8),
                        (back - 0.02, mid + d * 0.13, 0.8)], 0.03,
             (120, 60, 50))
    slab(model, f, [(front + 0.05, mid - o, z - 0.02),
                    (front + 0.05, mid + o, z - 0.02),
                    (back, mid, ridge - 0.02)], SHINGLE)
    # Its two lean-to roofs step down to the door.
    for s0, s1, z0, z1, wall in ((front, 0.84, 0.43, 0.34, 0.8),
                                 (0.78, 1.02, 0.31, 0.21, 0.95)):
        add_block(model, f, front - 0.1, wall, mid - 0.21, mid + 0.21, 0.0,
                  z1, CREAM, side_shader=boards)
        slab(model, f, [(s1, mid - 0.25, z1), (s1, mid + 0.25, z1),
                        (s0, mid + 0.25, z0), (s0, mid - 0.25, z0)],
             (250, 206, 150))
    on_wall(model, f, "s", 0.95, [mid - 0.1], 0.13, 0.0, 0.17, (128, 92, 84),
            0.006)
    on_wall(model, f, "s", 0.95, [mid + 0.1], 0.14, 0.06, 0.17,
            (250, 214, 140), 0.006)


def tower(model, f):
    s, p, r = -0.29, 0.03, 0.235
    yellow, white = (300, 236, 136), (302, 294, 289)
    rings = [(0.0, r, yellow)]
    for z in (0.86, 1.03, 1.2):     # a flared skirt over every storey
        rings += [(z, r, white), (z, r + 0.035, white), (z + 0.05, r, yellow)]
    rings += [(1.32, r, white), (1.37, 0.33, white), (1.38, 0.33, white)]
    lathe(model, f, s, p, rings, n=8)
    for z in (0.7, 0.95, 1.12):
        for k in range(8):
            g = along(f, s, p, 45 * k + 22.5)
            wall_quad(model, g, (r * 0.924, -0.03), (r * 0.924, 0.03),
                      z, z + 0.06,
                      0.004, (150, 130, 150), (-1, 0))
    # The gallery behind its parapet, an opening in every side of it.
    add_frustum(model, f, s, p, 0.31, 0.31, 1.36, 1.385, (170, 164, 156), n=8)
    for k in range(8):
        g = along(f, s, p, 45 * k + 22.5)
        d, half = 0.33 * math.cos(math.pi / 8), 0.33 * math.sin(math.pi / 8)
        add_block(model, g, d - 0.025, d, -half, half, 1.38, 1.47, white)
        for side, inward in ((d, (-1, 0)), (d - 0.025, (1, 0))):
            wall_quad(model, g, (side, -0.05), (side, 0.05), 1.41, 1.445,
                      0.003, (120, 96, 92), inward)
    lathe(model, f, s, p, [(1.38, 0.09, white), (1.61, 0.09, white),
                           (1.7, 0.055, white), (1.82, 0.03, white),
                           (1.95, 0.025, white)], n=12)
    g = along(f, s, p, 20)
    wall_quad(model, g, (0.088, -0.022), (0.088, 0.022), 1.39, 1.52, 0.006,
              (74, 34, 38), (-1, 0))
    add_spheroid(model, f, s, p, 1.98, 0.05, white, rings=6, n=12)
    limb(model, f, [(s, p, 2.0), (s, p, 2.42)], 0.013, (176, 188, 200))
    limb(model, f, [(s, p, 2.42), (s, p, 2.47)], 0.028, (236, 30, 30))


def hotel():
    model = Model()
    fr = PLOT[0]
    f = along(fr, -0.08, -0.035, TURN)
    cobble = yard(fr, (132, 138, 122), setts=0.05, grain=0.7)
    kerb = yard(fr, (190, 192, 186))
    grass = yard(fr, (108, 130, 48), blotch=0.3, grain=0.3)

    def flag(s, p, half_s, half_p):
        g = along(f, s, p)
        return [area([fr.local(*g.world(a, b, 0)[:2])
                      for a, b in rect(-half_s - k, half_s + k,
                                       -half_p - k, half_p + k)])
                for k in (0.02, 0.0)]
    paths = [flag(1.12, 0.07, 0.17, 0.2), flag(0.98, -0.6, 0.17, 0.17)]
    drawn(model, PLOT,
          (area([(0.1, -1.2), (1.2, -1.2), (1.2, 1.15), (0.95, 1.1),
                 (0.3, 0.0)], ragged=0.09), grass),
          *((outer, kerb) for outer, _ in paths),
          *((inner, cobble) for _, inner in paths))
    main_house(model, f)
    dormers(model, f)
    cross_wing(model, f)
    tower(model, f)
    add_block(model, f, 0.1, 0.19, -0.64, -0.54, 0.7, 1.1, (238, 226, 216))
    add_block(model, f, 0.12, 0.17, -0.62, -0.56, 1.1, 1.105, (60, 56, 60))
    for s, p, h, r in ((-0.9, -1.08, 0.78, 0.18), (1.06, -1.06, 1.08, 0.24),
                       (1.03, 1.02, 0.79, 0.18), (1.12, 0.56, 0.62, 0.15)):
        fir(model, fr, s, p, h, r=r, colour=(68, 88, 46))
    for s, p in ((-0.72, -1.1), (1.1, 0.72), (0.94, 0.3), (1.12, -0.85)):
        shrub(model, fr, s, p, 0.07, colour=(66, 92, 26))
    return model
