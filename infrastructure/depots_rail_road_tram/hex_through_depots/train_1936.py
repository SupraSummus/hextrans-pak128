"""The railway depot of 1936: a timber hall over two platforms, its panes
rosy, under a wide tin roof with a raised vent along the ridge.

The way runs along `p`, open at both gables.
"""
from __future__ import annotations

import numpy as np

from infrastructure.depots_rail_road_tram.hex_depots.shell import (
    BACK, EXIT, LEFT, RIGHT, panel, side)
from tools.threed.plot import PLOT, limb, plate
from tools.threed.shaders import cell_noise, everywhere, pixel_noise
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.special_colours import PLAYER
from tools.threed.textures import cloud
from tools.threed.through_stop import TRACK

OWNER = PLAYER[0]
STONE, TIN, TIMBER = (172, 172, 158), (182, 182, 172), (40, 40, 36)
ROSE, GAP, INSIDE = (232, 134, 108), (18, 20, 18), (124, 122, 112)
DECK = 0.09                     # the platforms, `TRACK` from the middle
W, EAVE, RIDGE = 0.605, 0.44, 0.665     # half the house, square in plan
DOOR, HEAD = 0.345, 0.375       # half the way in, and its height
VENT = 0.2, 0.29                # half the raised vent


def roof_z(s, eave=EAVE, ridge=RIDGE):
    return ridge - (ridge - eave) * abs(s) / PLOT


def panes(f: Frame, *, gaps, t0=-W, pitch=0.071, z0=DECK, row=0.165):
    """Timber framing; of its fields `gaps` stand open and dark."""
    rose, gap, wood = (np.array(c, float) for c in (ROSE, GAP, TIMBER))

    def shader(wx, wy, sx, sy, wz):
        s = f.local(wx, wy)[0]
        t, r = (s - t0) / pitch, (wz - z0) / row
        k = 0.72 + 0.45 * cloud(s * 1.6, wz, 0.05, 3)
        rgb = rose * k[:, None] \
            + np.array((0, 10, 0)) * pixel_noise(sx, sy)[:, None]
        rgb[cell_noise(t, t * 0 + 3)
            + 0.25 * cell_noise(t, r + 9) < gaps] = gap
        rgb[(t % 1.0 < 0.3) | (r % 1.0 < 0.1)] = wood
        return everywhere(rgb)
    return shader


def tin(fr: Frame, *, lights=()):
    """Corrugated sheet; over the `lights`, `(s0, s1, p0, p1)`, every
    other rib is missing and one looks into the hall."""
    base = np.array(TIN, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        rib = (p / 0.058) % 1.0
        k = 0.9 + 0.14 * np.abs(rib - 0.5) * 2 + 0.07 * cloud(s, p, 0.2)
        rgb = base * (k - 0.02 + 0.04 * pixel_noise(sx, sy))[:, None]
        keep = np.ones(len(wx), bool)
        for s0, s1, p0, p1 in lights:
            here = (np.abs(s) > s0) & (np.abs(s) < s1) & (p > p0) & (p < p1)
            keep &= ~(here & ((p / 0.029) % 1.0 < 0.5))
            rgb[here] *= 1.08
        return rgb, keep
    return shader


def depot(floor, house, roof, fr: Frame):
    platforms(floor, fr)
    for which in (EXIT, BACK):
        gable(house, side(fr, which))
    for which in (RIGHT, LEFT):
        f = side(fr, which)
        panel(house, f, [(-W, 0.0), (W, 0.0), (W, EAVE), (-W, EAVE)], -W,
              TIMBER, inside=INSIDE, ends=(-W, W),
              top_shader=panes(f, gaps=0.42))
        for k in range(9):          # the posts stand proud of the wall
            s = -W + 0.012 + (2 * W - 0.024) * k / 8
            limb(house, f, [(s, -W - 0.004, DECK), (s, -W - 0.004, EAVE)],
                 0.022, TIMBER)
    cover(roof, fr)


def platforms(model, fr: Frame):
    def slabs(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.8 + 0.16 * cloud(s, p, 0.2) \
            + 0.14 * cell_noise(s / 0.04, p / 0.03)
        k -= 0.3 * np.clip((PLOT - np.abs(p)) / 0.5, 0, 1)      # in the shade
        return everywhere(np.array(STONE, float) * k[:, None])
    for sign in (-1, 1):
        s0, s1 = sorted((sign * TRACK, sign * PLOT))
        add_block(model, fr, s0, s1, -PLOT, PLOT, 0.0, DECK, STONE,
                  top_shader=slabs)
        a, b = sorted((sign * TRACK, sign * (TRACK + 0.03)))
        add_block(model, fr, a, b, -PLOT, PLOT, DECK, DECK + 0.004, OWNER[4])


def gable(model, f: Frame):
    """A glazed bay on either platform, and the sheeted gable over the
    way with the owner's sign."""
    timber = panes(f, gaps=0.1, pitch=0.118, z0=DECK, row=0.145)
    boards = panes(f, gaps=0.3, pitch=0.078, z0=HEAD, row=1.0)
    for a, b in ((-W, -DOOR), (DOOR, W)):
        panel(model, f, [(a, DECK), (b, DECK), (b, HEAD), (a, HEAD)], -W,
              TIMBER, inside=INSIDE, ends=(-W, W), top_shader=timber)
        for s in (a + 0.012, b - 0.012):
            limb(model, f, [(s, -W - 0.004, DECK), (s, -W - 0.004, HEAD)],
                 0.028, TIMBER)
    for a, b in ((-W, 0.0), (0.0, W)):
        panel(model, f, [(a, HEAD), (b, HEAD), (b, roof_z(b)), (a, roof_z(a))],
              -W, TIMBER, inside=INSIDE, ends=(-W, W), top_shader=boards)
    limb(model, f, [(-W, -W - 0.004, HEAD + 0.012), (W, -W - 0.004,
                                                     HEAD + 0.012)], 0.03,
         TIMBER)
    for a, b in ((-PLOT, 0.0), (0.0, PLOT)):
        limb(model, f, [(a, -W - 0.004, roof_z(a) - 0.02),
                        (b, -W - 0.004, roof_z(b) - 0.02)], 0.026, TIMBER)
    sign = -0.13, 0.11, 0.475, 0.56
    plate(model, f, "p", -W, [(sign[0], sign[2]), (sign[1], sign[2]),
                              (sign[1], sign[3]), (sign[0], sign[3])],
          OWNER[4], off=0.014)
    for s, z, w in ((-0.09, 0.53, 0.05), (-0.03, 0.51, 0.05), (0.035, 0.52, 0.06),
                    (0.075, 0.5, 0.03)):    # writing, too small to read
        plate(model, f, "p", -W, [(s - w / 2, z - 0.011), (s + w / 2, z - 0.011),
                                  (s + w / 2, z + 0.011),
                                  (s - w / 2, z + 0.011)], OWNER[7], off=0.018)


def cover(model, fr: Frame, *, eave=EAVE, ridge=RIDGE,
          p0=-PLOT - 0.004, p1=PLOT + 0.004):
    """The tin roof from `p0` to `p1`."""
    lights = [(0.38, 0.52, p - w, p + w)
              for p, w in ((-0.44, 0.075), (0.0, 0.12), (0.44, 0.075))]
    sheet = tin(fr, lights=lights)
    e, t = PLOT + 0.004, 0.012
    under = fr.world(0, 0, 0)

    def z_at(s):
        return roof_z(s, eave, ridge)
    for sign in (-1, 1):
        add_face(model, [fr.world(s, p, z) for s, p, z in
                         ((0.0, p0, ridge + t), (0.0, p1, ridge + t),
                          (sign * e, p1, z_at(e) + t),
                          (sign * e, p0, z_at(e) + t))], TIN, outward=under,
                 shader=sheet)
        limb(model, fr, [(sign * e, p0, z_at(e)), (sign * e, p1, z_at(e))],
             0.016, (150, 150, 140))
    s1, q1 = VENT
    lift = 0.035
    for sign in (-1, 1):
        a = [(0.0, -q1), (0.0, q1), (sign * s1, q1), (sign * s1, -q1)]
        add_face(model, [fr.world(s, p, z_at(s) + t + lift) for s, p in a],
                 TIN, outward=under, shader=tin(fr))
        # The dark gap under its three open sides.
        for q, r in zip(a[1:], a[2:] + a[:1]):
            add_face(model, [fr.world(*q, z_at(q[0]) + t),
                             fr.world(*r, z_at(r[0]) + t),
                             fr.world(*r, z_at(r[0]) + t + lift * 0.75),
                             fr.world(*q, z_at(q[0]) + t + lift * 0.75)],
                     GAP, outward=fr.world(0, 0, ridge))
