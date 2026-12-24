"""The plants that live on the sun: the troughs of SolarThermalOne, the
tower of PS10 among its mirrors, and the Stirling station."""
from __future__ import annotations

import math

import numpy as np

from factories.hex_power.parts import DARK, FR, hollow, lamp, patch, rounded
from tools.threed.building_kit import add_beam
from tools.threed.plot import aerial, dome, gabled, lathe, limb, on_wall
from tools.threed.props import (
    along, lying_tank, motorcar, pipe, plot_of, ring_solid, shade, wall_sign)
from tools.threed.render import GLASS, LIT, Model, unit
from tools.threed.solids import add_block, add_face, add_prism, add_spheroid
from tools.threed.special_colours import LAMPS
from tools.threed.textures import (
    cloud, felt, masonry, render_coat, seams, sheeting)

COPPER = (236, 178, 146)


# The original's square; `Site.shrink` brings it inside the hexes.
PLOT = (FR, 1.86, 1.86)
MIRROR, BRIGHT, JOINT = (118, 178, 250), (142, 216, 275), (44, 58, 78)


def trough(model, s0, s1, p, colour, z=0.167):
    """A parabolic mirror along `s` on two posts, tipped towards `-p`: rows
    of three panes, the uppermost row in the shade of the rim."""
    lean, half, n = 0.988, 0.104, 6
    c, sn = math.cos(lean), math.sin(lean)

    def at(k):
        t = 2 * k / n - 1
        q, h = half * t, 0.062 * t * t - 0.03
        return p + q * c - h * sn, z + q * sn + h * c

    def panes(colour):
        colour = np.array(colour, float)

        def shader(wx, wy, sx, sy):
            s, _ = FR.local(wx, wy)
            t = ((s - s0) / (s1 - s0) * 3 + 0.5) % 1 - 0.5
            rgb = np.where((abs(t) < 0.07)[:, None], JOINT, colour)
            return rgb, np.ones(len(wx), bool)
        return shader
    for k in range(n):
        (pa, za), (pb, zb) = at(k), at(k + 1)
        for off, tone, side in (
                (0.0, shade(colour, 0.78 if k == n - 1 else
                            0.86 if k == 0 else 1.0), 1),
                (0.016, (120, 150, 190), -1)):
            ring = [(s0, pa, za), (s1, pa, za), (s1, pb, zb), (s0, pb, zb)]
            add_face(model, [FR.world(s, q + off * sn, h - off * c)
                             for s, q, h in ring], tone,
                     shader=panes(tone) if side > 0 else None,
                     outward=FR.world((s0 + s1) / 2, p + side * 5 * sn,
                                      z - side * 5 * c))
    for k in (1, n - 1):
        q, h = at(k)
        limb(model, FR, [(s0, q, h), (s1, q, h)], 0.009, JOINT)
    for s in (s0 + 0.01, s1 - 0.01):
        limb(model, FR, [(s, p, 0.0), (s, p, z - 0.02)], 0.018,
             (186, 170, 174))


def solar_thermal_one():
    """Twelve rows of nine mirrors, in threes of four, the front row of each
    four the brighter."""
    model = Model()
    pitch = 3.72 / 9
    for row in range(12):
        for k in range(9):
            s = -1.86 + pitch * k
            trough(model, s, s + pitch - 0.036,
                   -1.75 + 1.24 * (row // 4) + 0.335 * (row % 4),
                   MIRROR if row % 4 else BRIGHT)
    return model


TOWER = (0.25, -1.85)       # where the mirrors of PS10 look


def heliostat(model, s, p, *, size=0.165):
    """Four mirrors on a post, turned to the tower, the upper ones a
    little further back."""
    z = 0.175
    to = np.subtract(FR.world(*TOWER, 0.0), FR.world(s, p, 0.0))
    side = unit(np.cross((0, 0, 1), to))
    c = np.array(FR.world(s, p, z))
    limb(model, FR, [(s, p, 0.0), (s, p, z)], 0.022, (28, 30, 32))
    add_beam(model, tuple(c - side * size), tuple(c + side * size), 0.014,
             (28, 30, 32))
    for j, rise, colour in ((-1, 0.2, (200, 226, 236)),
                            (1, 0.42, (150, 176, 194))):
        n = unit(unit(to) + np.array((0.0, 0.0, rise)))
        up = np.cross(n, side)
        for i in (-1, 1):
            m = c + side * i * size * 0.52 + up * j * size * 0.52 + n * 0.012
            quad = [tuple(m + size * 0.47 * (side * a + up * b))
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            add_face(model, quad, colour, outward=tuple(m - n), material=GLASS)
            add_face(model, [tuple(np.array(q) - n * 0.012) for q in quad],
                     (128, 140, 146), outward=tuple(m + n))


def brick_house(model, s0, s1, p0, p1, z, floors):
    """A block of pale brick with round corners, its roof sunk behind the
    walls."""
    brick, lip = (196, 160, 144), 0.035
    plan = rounded(s0, s1, p0, p1, 0.05)
    inner = rounded(s0 + lip, s1 - lip, p0 + lip, p1 - lip, 0.03)
    coat = masonry(FR, brick, h=0.03, w=0.06, vary=0.24)
    add_prism(model, FR, plan, 0.0, z - 0.05, brick, side_shader=coat,
              top_shader=felt(FR, (76, 20, 28)))
    hollow(model, FR, plan, inner, z - 0.049, z, brick, (120, 92, 80),
           shader=coat)
    step = z / floors
    for k in range(1, floors):
        ring_solid(model, FR, rounded(s0 - 0.015, s1 + 0.015, p0 - 0.015,
                                      p1 + 0.015, 0.06), k * step - 0.015,
                   rounded(s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015,
                           0.06), k * step + 0.01, shade(brick, 0.8))
    for side, wall, a, b in (("s", s1, p0, p1), ("back s", s0, p0, p1),
                             ("p", p0, s0, s1), ("back p", p1, s0, s1)):
        n = round((b - a) / 0.13)
        at = [a + (b - a) * (k + 0.5) / n for k in range(n)]
        for k in range(floors):
            low = k * step
            on_wall(model, FR, side, wall, at, 0.06, low + 0.04, low + 0.145,
                    (118, 62, 56))
            for z0 in (0.05, 0.1):
                on_wall(model, FR, side, wall, at, 0.036, low + z0,
                        low + z0 + 0.036, (92, 100, 100), 0.01)


def solar_tower():
    model = Model()
    # The tower, hollow at the top; the receiver sits in the slot that
    # looks at the mirrors, another opens to the back.
    cream, s0, s1, p0, p1 = (278, 270, 248), -0.17, 0.35, -1.78, -1.42
    plan = rounded(s0, s1, p0, p1, 0.09)
    inner = rounded(s0 + 0.035, s1 - 0.035, p0 + 0.035, p1 - 0.035, 0.06)
    coat = render_coat(FR, cream, stain=0.07)
    add_prism(model, FR, plan, 0.0, 2.05, cream, side_shader=coat,
              top_shader=felt(FR, (146, 122, 74)))
    hollow(model, FR, plan, inner, 2.05, 2.23, cream, (196, 160, 96),
           shader=coat)
    mid = (s0 + s1) / 2
    slot = [(-0.1, 0.76), (0.04, 0.57), (0.2, 0.72), (0.2, 1.47),
            (0.04, 1.64), (-0.1, 1.475)]
    for wall, out, flip in ((p0, -1, 1), (p1, 1, -1)):
        def face(points, colour, off):
            pts = [FR.world(mid + flip * (s - 0.09), wall + out * off, z)
                   for s, z in points]
            mean = tuple(np.mean(points, axis=0))
            for a, b, c in zip(pts[1:], pts[2:], pts[3:] + pts[:1]):
                add_face(model, [pts[0], a, b], colour,
                         outward=FR.world(mean[0], wall - out, mean[1]))
        face(slot, (96, 86, 70), 0.004)
        face([(-0.1, 0.77), (0.04, 0.57), (0.2, 0.72), (0.2, 1.02)],
             (18, 16, 14), 0.008)
        wall_sign(model, FR, "PS10", (mid - 0.02 * flip, wall), "s", out, 1.93,
                  dot=0.0145, ink=(244, 146, 112), board=(255, 240, 226))
    add_block(model, FR, 0.03, 0.24, -1.68, -1.52, 2.05, 2.17, (216, 216, 212))
    add_block(model, FR, 0.08, 0.2, -1.64, -1.56, 2.17, 2.175, DARK)
    s, p = -0.05, -1.62
    limb(model, FR, [(s, p, 2.05), (s, p, 2.88)], 0.02, (250, 250, 250))
    for z in (2.38, 2.65, 2.87):
        add_spheroid(model, FR, s, p, z, 0.014, LAMPS[3], rings=3, n=6,
                     material=LIT)
    for a in (-100, 0, -50, 130):
        aerial(model, along(FR, s, p, a), 0.045, 0.0, 2.52, 0.045, 0)

    # The mirrors stand in seven arcs of six, closer towards the tower.
    for row in range(7):
        for s in (-1.62, -1.07, -0.43, 0.255, 0.86, 1.42):
            s *= 1 - 0.027 * row
            heliostat(model, s, 1.88 - 0.388 * row
                      - (0.09 + 0.012 * row) * (s + 0.1) ** 2)

    # The workshop, steam drums and offices along the front.
    blue = (44, 104, 164)
    a0, a1, b0, b1 = -1.83, -1.31, -1.77, -1.17
    gabled(model, FR, a0, a1, b0, b1, 0.23, 0.33, blue, (216, 216, 216),
           over=0.03, coat=sheeting(FR, blue, pitch=0.09, depth=0.08),
           tiles=lambda f, c: seams(f, c, pitch=0.075))
    on_wall(model, FR, "s", a1, ((b0 + b1) / 2 - 0.03,), 0.2, 0.13, 0.18,
            (140, 150, 156))
    for side, wall in (("p", b0), ("back p", b1)):
        on_wall(model, FR, side, wall, (-1.72, -1.42), 0.014, 0.0, 0.2,
                (24, 60, 100))
        on_wall(model, FR, side, wall, (-1.57,), 0.2, 0.1, 0.16, (120, 134, 142))
        on_wall(model, FR, side, wall, (-1.77, -1.365), 0.05, 0.1, 0.15,
                (120, 134, 142))
    for s, p, r, h, top in ((-0.61, -1.55, 0.21, 0.41, 0.72),
                            (-1.06, -1.69, 0.12, 0.17, 0.75),
                            (-1.07, -1.42, 0.1, 0.18, 0.75)):
        white = (250, 250, 248)
        lathe(model, FR, s, p, [(0.0, r, white), (h, r, white)], n=22)
        dome(model, FR, s, p, h, r, white, rise=top)
        f = along(FR, s, p, -55)
        for d in (-0.018, 0.018):
            limb(model, f, [(r + 0.006, d, 0.0), (r + 0.006, d, h)], 0.01,
                 (96, 98, 104))
        for k in range(int(h / 0.035)):
            z = 0.035 * (k + 0.5)
            limb(model, f, [(r + 0.006, -0.018, z), (r + 0.006, 0.018, z)],
                 0.01, (96, 98, 104))
    brick_house(model, 0.52, 1.02, -1.77, -1.34, 0.4, 2)
    brick_house(model, 1.02, 1.39, -1.76, -1.41, 0.21, 1)
    add_block(model, FR, 0.68, 0.81, -1.67, -1.44, 0.35, 0.46, (150, 148, 142),
              side_shader=sheeting(FR, (150, 148, 142), pitch=0.03, depth=0.3))
    limb(model, FR, [(0.62, -1.66, 0.35), (0.62, -1.66, 0.47)], 0.035,
         (226, 226, 224))
    limb(model, FR, [(1.2, -1.59, 0.16), (1.2, -1.59, 0.25)], 0.014, DARK)
    aerial(model, FR, 1.2, -1.59, 0.26, 0.055, -45)
    motorcar(model, FR, 1.56, -1.52, (186, 92, 78), a=90)
    lamp(model, FR, 1.4, -1.3, 0.2)
    return model


ONE = plot_of((1, 1), (120, 0.62, 0.62))


def barrel(z, r, base):
    """The paint of a lying drum: sooty along its crown."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        up = np.clip((wz - z) / r, -1, 1)
        k = 1.16 - 0.42 * np.clip((up - 0.3) / 0.7, 0, 1) \
            + 0.12 * (cloud(wx, wy, 0.07) - 0.5)
        return base * k[:, None], np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def stirling_depot():
    """Two copper pressure tanks in a railed frame: the station the
    dish and tracker farms share, and the field of the trough plant."""
    model, fr = Model(), ONE[0]
    slab = (128, 128, 126)
    s0, s1, p0, p1 = -0.53, 0.28, -0.5, 0.6
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.035, slab,
              top_shader=felt(fr, (30, 28, 28)))
    patch(model, fr, (0.29, 0.45, -0.53, -0.36), (146, 146, 146))
    # It is black between the tanks.
    add_block(model, fr, -0.24, -0.08, -0.3, 0.56, 0.035, 0.2, (22, 18, 18))
    for s in (0.05, -0.36):
        for p in (-0.12, 0.36):
            add_block(model, fr, s - 0.12, s + 0.12, p - 0.03, p + 0.03, 0.035,
                      0.12, (40, 38, 38))
        lying_tank(model, along(fr, s, 0.11, 90), 0.0, 0.0, 0.19, 0.8, 0.18,
                   COPPER, n=20, material=None, shader=barrel(
                       0.19, 0.18, COPPER))
        ring = [(s + 0.184 * math.cos(a), 0.0, 0.19 + 0.184 * math.sin(a))
                for a in (math.pi * k / 10 for k in range(11))]
        limb(model, fr, ring, 0.016, (150, 108, 88))
    pipe(model, fr, ((-0.14, -0.1, 0.24), (-0.14, 0.5, 0.24)), 0.04,
         (120, 88, 74), material=None)
    # Water runs over the tanks in a main and two branches.
    rail, z = (156, 158, 158), 0.36
    pipe(model, fr, ((0.25, -0.13, 0.03), (0.25, -0.13, z), (-0.47, -0.13, z),
                     (-0.47, 0.56, z), (-0.47, 0.56, 0.03)), 0.024, rail)
    pipe(model, fr, ((-0.14, -0.13, z), (-0.14, 0.56, z), (-0.14, 0.56, 0.03)),
         0.024, rail)

    # The railing leaves a gate at the left of the front.
    run = [(s1, -0.32), (s1, p1), (s0, p1), (s0, p0), (s1, p0)]
    for (a, b), (c, d) in zip(run, run[1:]):
        for h in (0.08, 0.2):
            limb(model, fr, [(a, b, h), (c, d, h)], 0.012, (186, 188, 188))
        n = round(math.dist((a, b), (c, d)) / 0.045)
        for k in range(n):
            t = k / n
            s, p = a + (c - a) * t, b + (d - b) * t
            limb(model, fr, [(s, p, 0.03), (s, p, 0.22)], 0.015,
                 (186, 188, 188))
    for s, p in run:
        lamp(model, fr, s, p, 0.35)

    # The pump at the front and its drain.
    cream = (250, 238, 214)
    lathe(model, fr, 0.5, 0.03, [(0.0, 0.062, cream), (0.2, 0.066, cream),
                                 (0.215, 0.05, cream), (0.23, 0.0, cream)],
          n=16)
    pipe(model, fr, ((0.5, -0.11, 0.16), (0.5, 0.17, 0.1)), 0.055, cream,
         material=None)
    pipe(model, fr, ((0.5, 0.17, 0.05), (0.5, 0.56, 0.05), (0.5, 0.56, 0.0)),
         0.025, (150, 152, 146))
    pipe(model, fr, ((0.5, -0.12, 0.15), (0.5, -0.16, 0.12),
                     (0.5, -0.16, 0.0)), 0.025, (150, 152, 146))
    return model
