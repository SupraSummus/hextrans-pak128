"""The stations of SNFOS for three eras: a platform of gravel, asphalt or
concrete, and on it lamps, a shelter, a canopy or half a hall."""
from __future__ import annotations

import numpy as np

from infrastructure.road_stops.hex_terminals.bus import dotted
from tools.threed.plot import PLOT, Look, limb, on_wall
from tools.threed.props import ribbed
from tools.threed.render import Material
from tools.threed.solids import (
    Frame, add_block, add_face, add_prism, add_solid, ngon)
from tools.threed.special_colours import LAMPS
from tools.threed.textures import _cells, render_coat
from tools.threed.through_stop import Reach, bays

from .parts import (
    ASH, BACK, BLACK, CONCRETE, OWNER, YELLOW, Z, across, block, end_beam,
    end_of, frames, lattice, platform, surface)

PALE, SHADE = (222, 220, 220), (46, 46, 44)


def ground(model, fr: Frame, reach: Reach, era, zones=()):
    if era == "early":
        platform(model, fr, reach, ASH, blotch=0.06, grain=0.28, zones=zones,
                 kerbs=((0.0, 0.075, (186, 177, 160)),))
    elif era == "med":
        platform(model, fr, reach, BLACK, blotch=0.1, grain=0.14, zones=zones,
                 kerbs=((0.0, 0.04, (204, 200, 188)),
                        (0.072, 0.095, YELLOW)))
    else:
        platform(model, fr, reach, CONCRETE, blotch=0.12, grain=0.05,
                 zones=zones, kerbs=((0.0, 0.105, (236, 236, 236)),))


# --- On the platform ----------------------------------------------------------

def lamps(model, fr: Frame, era):
    for p in (-0.32, 0.3):
        if era == "med":
            block(model, fr, BACK, p, 0.013, Z, 0.42, (212, 210, 210))
            limb(model, fr, [(BACK, p, 0.42), (BACK + 0.09, p, 0.42)], 0.026,
                 (240, 240, 240))
        else:
            block(model, fr, BACK, p, 0.009, Z, 0.35, (96, 96, 96))
            block(model, fr, BACK, p, 0.017, 0.335, 0.365, (120, 120, 120))
        block(model, fr, BACK, p, 0.013, 0.07, 0.12, OWNER[7])


def board(model, fr: Frame, a, b, era):
    """The station's name from plan point `a` to `b`, along an axis of
    the frame: of enamel on a post, or hung between two."""
    def slat(t0, t1, half, z0, z1, colour):
        q, r = ([u + (v - u) * t for u, v in zip(a, b)] for t in (t0, t1))
        s0, s1, p0, p1 = (v + half * d * (q[i] == r[i]) for v, i, d in (
            (q[0], 0, -1), (r[0], 0, 1), (q[1], 1, -1), (r[1], 1, 1)))
        add_block(model, fr, s0, s1, p0, p1, z0, z1, colour)
    if era == "modern":
        for t in (0, 1):
            block(model, fr, *(b if t else a), 0.009, Z, 0.23, PALE)
        slat(0.06, 0.94, 0.006, 0.165, 0.215, OWNER[7])
        return
    mid = [(u + v) / 2 for u, v in zip(a, b)]
    block(model, fr, *mid, 0.014, Z, 0.17, PALE)
    if era == "early":
        slat(0, 1, 0.012, 0.155, 0.23, PALE)
        slat(0.07, 0.93, 0.016, 0.172, 0.21, OWNER[7])
    else:
        slat(0, 1, 0.014, 0.155, 0.205, OWNER[7])


def end_sign(model, fr: Frame, reach: Reach, era):
    """At one end of a row: from the platform to the track, that on the
    left."""
    if reach.ends[reach.near]:
        p = reach.p1 - 0.03 if reach.near else reach.p0 + 0.03
        board(model, fr, (-0.57, p), (-0.39, p), era)


def name(model, fr: Frame, era):
    """The board in the middle of the outer side."""
    board(model, fr, (BACK, -0.1), (BACK, 0.07), era)


def bench(model, fr: Frame, era):
    for k in range(3):
        p = 0.04 + 0.125 * k
        seat = OWNER[7]
        if era == "modern":
            add_prism(model, fr, [(s, p + 1.5 * (q - p)) for s, q in
                                  ngon(-0.48, p, 0.042, 8)], Z + 0.04,
                      Z + 0.055, seat)
        else:
            add_block(model, fr, -0.515, -0.445, p - 0.045, p + 0.045,
                      Z + 0.04, Z + 0.055, seat)
            add_block(model, fr, -0.53, -0.515, p - 0.036, p + 0.036,
                      Z + 0.055, Z + 0.12, OWNER[7])
    limb(model, fr, [(-0.48, 0.0, Z + 0.035), (-0.48, 0.33, Z + 0.035)],
         0.016, PALE)
    for p in (0.0, 0.33):
        block(model, fr, -0.48, p, 0.01, Z, Z + 0.035, PALE)


def poster(model, fr: Frame):
    """The timetable."""
    for p in (-0.1, 0.065):
        block(model, fr, BACK, p, 0.013, Z, 0.27, (240, 238, 238))
    add_block(model, fr, BACK - 0.008, BACK + 0.008, -0.1, 0.065, 0.06, 0.26,
              (232, 230, 230))
    for side in ("s", "back s"):
        on_wall(model, fr, side, BACK + (0.008 if side == "s" else -0.008),
                (-0.017,), 0.13, 0.075, 0.24, OWNER[7])


def screen(model, fr: Frame):
    """The departures on a post."""
    p = -0.33
    block(model, fr, BACK, p, 0.013, Z, 0.29, PALE)
    add_block(model, fr, BACK, BACK + 0.13, p - 0.02, p + 0.02, 0.2, 0.31,
              PALE)
    for side, at in (("p", p - 0.02), ("back p", p + 0.02)):
        on_wall(model, fr, side, at, (BACK + 0.075,), 0.07, 0.215, 0.285,
                LAMPS[14])


def way_down(model, fr: Frame, reach: Reach, era):
    """The stairs, open towards the middle of the stop."""
    end = end_of(reach)
    if not end:
        return
    p, k = end
    a, b = p + 0.04 * k, p + 0.35 * k
    lo, hi = sorted((a, b))
    s0, s1 = -0.6, -0.385
    if era != "modern":
        add_block(model, fr, s0, s1, lo, hi, Z, Z + 0.015, (190, 184, 176),
                  side_color=(140, 132, 122))
        for t in range(3):              # the steps down
            q = sorted(a + (0.05 + 0.07 * (t + d)) * k for d in (0, 0.5))
            add_block(model, fr, s0 + 0.03, s1 - 0.03, *q, Z + 0.015,
                      Z + 0.017, (150, 144, 138))
        ring = [(s0, b), (s0, a), (s1, a), (s1, b)]
        for q, r in zip(ring, ring[1:]):
            n = 8 if q[0] == r[0] else 6
            for z in (0.045, 0.115):
                limb(model, fr, [(*q, Z + z), (*r, Z + z)], 0.015, OWNER[7])
            for i in range(n + 1):
                at = [u + (v - u) * i / n for u, v in zip(q, r)]
                limb(model, fr, [(*at, Z + 0.01), (*at, Z + 0.125)], 0.016,
                     OWNER[7])
        return
    grey, dark = (206, 208, 216), (128, 128, 132)
    add_block(model, fr, s0, s1, lo, hi, Z, Z + 0.012, dark)
    q = sorted((a, a + 0.025 * k))
    for box_ in ((s0, s0 + 0.03, lo, hi), (s1 - 0.03, s1, lo, hi),
                 (s0, s1, *q)):
        add_block(model, fr, *box_, Z, Z + 0.055, grey)
    # The escalator comes up to the open end.
    for s in (s0 + 0.06, s1 - 0.06):
        limb(model, fr, [(s, a + 0.09 * k, Z + 0.01), (s, b, Z + 0.06)], 0.035,
             (176, 176, 182))
        limb(model, fr, [(s, a + 0.09 * k, Z + 0.035), (s, b, Z + 0.08),
                         (s, b + 0.025 * k, Z + 0.055)], 0.011, (84, 84, 88))
    add_block(model, fr, s0 + 0.06, s1 - 0.06, *sorted((b - 0.04 * k, b)), Z,
              Z + 0.07, grey)


def furniture(model, fr: Frame, reach: Reach, era):
    """Of the stations with a roof."""
    way_down(model, fr, reach, era)
    end_sign(model, fr, reach, era)
    if reach.ends != (False, True):
        bench(model, fr, era)
    if era == "modern":
        name(model, fr, era)
        if reach.ends != (True, False):
            screen(model, fr)


# --- Platforms and shelters ---------------------------------------------------

def bare(here, there, over, fr: Frame, reach: Reach, look: Look, *, era):
    ground(here, fr, reach, era)
    if era != "early":
        lamps(here, fr, era)
    if all(reach.ends) or era == "modern":
        name(here, fr, era)
    if not all(reach.ends):
        end_sign(here, fr, reach, era)


# The plan of a shelter, and its height.
S0, S1, P0, P1, TOP = -0.58, -0.375, -0.225, 0.205, 0.245


def shelter(here, there, over, fr: Frame, reach: Reach, look: Look, *, era):
    ground(here, fr, reach, era, zones=[
        (S0 + 0.02, S1 + 0.05 * (era == "early"), P0 + 0.02, P1 + 0.03,
         SHADE)] if era != "med" else ())
    if era != "early":
        lamps(here, fr, era)
    end_sign(here, fr, reach, era)
    {"early": hut, "med": booth, "modern": glazed}[era](here, fr)


def cover(model, fr: Frame, eaves=(96, 40, 14)):
    slate = (134, 132, 136)
    add_block(model, fr, S0 - 0.01, S1 + 0.015, P0 - 0.01, P1 + 0.02,
              TOP - 0.01, TOP + 0.01, slate, side_color=eaves,
              top_shader=render_coat(fr, slate))


def hut(model, fr: Frame):
    wood, dark = (166, 92, 10), (116, 50, 6)

    def boards(wx, wy, sx, sy):
        k = 0.82 + 0.3 * _cells(fr.local(wx, wy)[1] / 0.024, wx * 0)
        return np.array(wood, float) * k[:, None], np.ones(len(wx), bool)
    add_block(model, fr, S0, S0 + 0.025, P0, P1, Z, TOP, wood,
              side_shader=boards)
    for p in (P0 + 0.012, P1 - 0.012):
        for s in (S0 + 0.02, S1 - 0.025):
            add_block(model, fr, s - 0.02, s + 0.025, p - 0.012, p + 0.012, Z,
                      TOP, wood)
        for z0, z1 in ((Z, 0.1), (0.2, TOP)):
            add_block(model, fr, S0, S1, p - 0.012, p + 0.012, z0, z1, wood)
    add_block(model, fr, S1 - 0.02, S1, P0, P1, TOP - 0.035, TOP, dark)
    for p in (-0.12, 0.09):
        add_block(model, fr, S0 + 0.04, S0 + 0.09, p - 0.075, p + 0.075,
                  Z + 0.05, Z + 0.065, (134, 58, 62))
        add_block(model, fr, S0 + 0.028, S0 + 0.04, p - 0.075, p + 0.075,
                  Z + 0.065, Z + 0.14, (134, 58, 62))
    cover(model, fr)


def booth(model, fr: Frame):
    grey = (206, 198, 184)
    coat = render_coat(fr, grey, stain=0.12)
    add_block(model, fr, S0, S1, P0, P1, Z, TOP, grey, side_shader=coat,
              top_shader=coat)
    door = P1 - 0.1
    for side, wall, a, b in (("s", S1, P0, P1), ("p", P0, S0, S1),
                             ("back s", S0, P0, P1), ("back p", P1, S0, S1)):
        on_wall(model, fr, side, wall, ((a + b) / 2,), b - a, 0.08, 0.125,
                OWNER[7], 0.003)
    on_wall(model, fr, "s", S1, (door,), 0.115, Z, 0.21, (122, 114, 84))
    on_wall(model, fr, "s", S1, (door,), 0.115, Z, 0.1, (78, 72, 44), 0.008)
    on_wall(model, fr, "s", S1, [-0.145 + 0.062 * k for k in range(4)], 0.042,
            0.155, 0.205, (255, 255, 255))
    on_wall(model, fr, "back p", P1, (-0.44,), 0.07, Z, 0.19, (60, 56, 48))


def glazed(model, fr: Frame):
    glass = checked((236, 236, 236))
    corners = [(s, p) for s in (S0, S1) for p in (P0, 0.0, P1)]
    for s, p in corners:
        block(model, fr, s, p, 0.013, Z, TOP, OWNER[7])
    walls = (((S0, P0), (S0, P1)), ((S0, P0), (S1, P0)), ((S0, P1), (S1, P1)),
             ((S1, P0), (S1, 0.0)))
    for a, b in walls:
        for z in (0.075, 0.155, 0.24):
            limb(model, fr, [(*a, z), (*b, z)], 0.015, OWNER[7])
        quad = [fr.world(*q, z) for q, z in ((a, 0.075), (b, 0.075), (b, 0.24),
                                             (a, 0.24))]
        for away in ((3, 0), (-3, 0)) if a[0] == b[0] else ((0, 3), (0, -3)):
            add_face(model, quad, (236, 236, 236), shader=glass,
                     material=Material(glow=0.88), outward=fr.world(*away, 0.1))
    limb(model, fr, [(S1, 0.0, 0.24), (S1, P1, 0.24)], 0.015, OWNER[7])
    cover(model, fr, (150, 150, 156))


def checked(colour):
    """Panes of which every other pixel shows what is behind them,
    darker."""
    base = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        k = (np.floor(sx) + np.floor(sy / 2)).astype(int) % 2 == 0
        return np.where(k[:, None], base, base * 0.5), np.ones(len(wx), bool)
    return shader


# --- Canopies -----------------------------------------------------------------

EAVE = 0.5


def posts(model, fr: Frame, reach: Reach, top, s=BACK):
    for p in frames(reach):
        block(model, fr, s, p, 0.021, Z, top, OWNER[7])


def girder(model, fr: Frame, reach: Reach, s, z0, z1):
    """A lattice along the row."""
    base = OWNER[7]
    p0, p1 = reach.end(0, s), reach.end(1, s)
    face = [fr.world(s, *q) for q in ((p0, z0), (p1, z0), (p1, z1), (p0, z1))]
    for away in (3, -3):
        add_face(model, face, base, outward=fr.world(away, 0, z0),
                 shader=lattice(fr, 1, z0, z1, base))


TIN = (168, 168, 168)


def tin_canopy(here, there, over, fr: Frame, reach: Reach, look: Look):
    ground(here, fr, reach, "med")
    furniture(here, fr, reach, "med")
    poster(here, fr)
    posts(here, fr, reach, EAVE)
    top = [(-PLOT, EAVE), (-0.27, 0.625)]
    surface(over, fr, reach, top, TIN, t=0.018, side=OWNER[7],
            shader=ribbed(fr, TIN, pitch=0.0886, dark=0.78))
    for s, z in top:
        girder(over, fr, reach, s, z - 0.095, z - 0.01)
        limb(over, fr, [(s, reach.end(k, s), z) for k in (0, 1)], 0.02,
             OWNER[7])
    end_beam(over, fr, reach, [(s, z - 0.045) for s, z in top], 0.075,
             OWNER[7])


def glass_roof(over, fr: Frame, reach: Reach, profile, purlins, lamps_at):
    """Glass on the frame of a roof: purlins at each `s` of `purlins`,
    rafters over the middle and the ends."""
    pane = (252, 252, 252)

    def z_at(s):
        for (a, y), (b, z) in zip(profile, profile[1:]):
            if s <= b + 1e-9:
                return y + (z - y) * (s - a) / (b - a)
    for (a, y), (b, z) in zip(profile, profile[1:]):
        for ring in bays(reach, a, b):
            add_face(over, [fr.world(s, p, z_at(s)) for s, p in ring], pane,
                     outward=fr.world(0, 0, -5), shader=dotted(pane, run=2))
    steel = OWNER[7]
    for s in (profile[0][0], *purlins, profile[-1][0]):
        z = z_at(s)
        limb(over, fr, [(s, reach.end(0, s), z), (s, reach.end(1, s), z)],
             0.028, steel)
    limb(over, fr, [(s, 0.0, z) for s, z in profile], 0.026, steel)
    end_beam(over, fr, reach, profile, 0.026, steel)
    for s in lamps_at:
        for p in (-0.3, 0.3):
            add_block(over, fr, s - 0.012, s + 0.012, p - 0.08, p + 0.08,
                      z_at(s) - 0.05, z_at(s) - 0.02, (236, 232, 232))


def glass_canopy(here, there, over, fr: Frame, reach: Reach, look: Look):
    ground(here, fr, reach, "modern")
    furniture(here, fr, reach, "modern")
    posts(here, fr, reach, EAVE)
    glass_roof(over, fr, reach, [(-PLOT, EAVE), (-0.31, 0.62)], (), (-0.38,))


def flat_glass_canopy(here, there, over, fr: Frame, reach: Reach, look: Look):
    ground(here, fr, reach, "modern")
    furniture(here, fr, reach, "modern")
    posts(here, fr, reach, EAVE)
    glass_roof(over, fr, reach, [(-PLOT, EAVE), (-0.12, EAVE)], (-0.31,),
               (-0.42,))


def concrete_canopy(here, there, over, fr: Frame, reach: Reach, look: Look):
    """A trough between ribs that stand up over it, on concrete posts."""
    ground(here, fr, reach, "med")
    furniture(here, fr, reach, "med")
    raw = (212, 204, 190)
    coat = render_coat(fr, raw, stain=0.14)
    back, tip = -PLOT, -0.31

    def profile(ring_of, z0, z1):
        """A solid whose section is given at `back` and at `tip`."""
        for ring in ring_of:
            low, high = ([fr.world(s, p, z[abs(s - back) > 1e-6])
                          for s, p in ring] for z in (z0, z1))
            add_solid(over, low, high, raw, side_shader=coat, top_shader=coat)
    profile(bays(reach, back, tip), (0.34, 0.455), (0.47, 0.47))
    for s0, s1 in ((back, back + 0.025), (tip - 0.02, tip)):
        for ring in bays(reach, s0, s1):
            add_prism(over, fr, ring, 0.46, 0.5, raw, side_shader=coat)
    for p, w in ((-0.03, 0.03), *((p, 0.02) for p in frames(reach))):
        block(here, fr, BACK, p, w, Z, 0.36, raw, side_shader=coat)
        block(here, fr, BACK, p, w + 0.002, 0.1, 0.18, OWNER[7])
        profile([[(back, p - w), (tip, p - w), (tip, p + w), (back, p + w)]],
                (0.33, 0.45), (0.62, 0.5))


# --- Halls: half of a roof that the next track's completes --------------------

def iron_hall(here, there, over, fr: Frame, reach: Reach, look: Look):
    """Tin with four rows of glass on lattice girders, tied over the
    platform and the track."""
    ground(here, fr, reach, "med")
    furniture(here, fr, reach, "med")
    candelabrum(here, fr, -0.03)
    # The cell of a hex has no room for a roof as high as pak128's.
    low, high, tie = 0.51, 0.98 - 0.9 * reach.way, 0.41
    far = reach.way + PLOT
    posts(here, fr, reach, low)
    posts(there, fr, reach, high - 0.05, far - 0.02)
    grey = (170, 170, 168)
    top = [(-PLOT, low), (far, high)]
    surface(over, fr, reach, top, grey, side=grey, t=0.015,
            shader=skylights(fr, reach, grey))
    girder(over, fr, reach, -PLOT, low - 0.095, low)
    girder(over, fr, reach, far, high - 0.095, high)
    for p in frames(reach):
        z0, z1 = 0.09, 0.012
        face = [fr.world(*q) for q in (
            (-PLOT, p, low - z0), (far, p, high - z0), (far, p, high - z1),
            (-PLOT, p, low - z1))]
        for away in (3, -3):
            add_face(over, face, OWNER[7], outward=fr.world(0, away, 0.5),
                     shader=raking(fr, top, z0, z1))
        limb(over, fr, [(BACK, p, tie), (far, p, tie)], 0.036, OWNER[7])
        mid = across(reach, 0.0)
        limb(over, fr, [(mid, p, tie), (mid, p, (low + high) / 2 - 0.05)],
             0.036, OWNER[7])


def raking(fr: Frame, line, z0, z1):
    """The panels of a girder that hangs under a sloping `line`."""
    (a, y), (b, z) = line
    base = np.array(OWNER[7], float)

    def shader(wx, wy, sx, sy, wz):
        s = fr.local(wx, wy)[0]
        u = (y + (z - y) * (s - a) / (b - a) - wz - z1) / (z0 - z1)
        keep = (s / 0.075 % 1.0 < 0.55) | (u < 0.3) | (u > 0.68)
        return np.repeat(base[None], len(wx), 0), keep
    shader.wants_z = True
    return shader


def skylights(fr: Frame, reach: Reach, grey):
    """Ribbed tin, rust at the ends of its four rows of glass, which do
    not show on a roof that leans away from the camera."""
    seen = fr.u[1] > -1e-6
    tin = ribbed(fr, grey, pitch=0.0886, dark=0.76)
    pane = dotted((250, 250, 250), run=2)
    width, start = reach.way + 2 * PLOT, -PLOT
    p0, p1 = reach.p0, reach.p1

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = (s - start) / width
        rgb, keep = tin(wx, wy, sx, sy, wz)
        t0 = (t - 0.045) / 0.205
        # The panes and the frame round them.
        row, side = t0 % 1.0, np.minimum(p - p0, p1 - p) - 0.12
        on = seen & (t0 > 0) & (t0 < 4)
        rgb[on & (side > -0.02)] *= 0.84
        glass = on & (side > 0) & (row < 0.68)
        rust = (np.abs(t0 - 2.2) < 0.5) & (side < -0.01) & (side > -0.09)
        rgb[rust] *= (0.84, 0.77, 0.7)
        light, through = pane(wx, wy, sx, sy)
        rgb[glass] = light[glass]
        return rgb, np.where(glass, through, keep)
    shader.wants_z = True
    return shader


def candelabrum(model, fr: Frame, p):
    """Five globes on arms."""
    iron, globe = (92, 92, 92), (112, 124, 134)
    block(model, fr, BACK, p, 0.013, Z, 0.2, iron)
    for ds, dp, z in ((0, 0, 0.27), (0.07, 0.07, 0.235), (-0.07, -0.07, 0.235),
                      (0.06, -0.06, 0.26), (-0.06, 0.06, 0.26)):
        limb(model, fr, [(BACK, p, 0.17), (BACK + ds, p + dp, 0.18),
                         (BACK + ds, p + dp, z - 0.02)], 0.014, iron)
        block(model, fr, BACK + ds, p + dp, 0.018, z - 0.02, z + 0.012, globe)


def modern_hall(here, there, over, fr: Frame, reach: Reach, look: Look, *,
                inner):
    """Glass over all of it: the outer hall of a station comes down to
    its posts."""
    ground(here, fr, reach, "modern")
    furniture(here, fr, reach, "modern")
    far, z = across(reach, PLOT), 0.62
    knee = across(reach, -0.32)
    posts(here, fr, reach, z if inner else EAVE)
    posts(there, fr, reach, z, far - 0.02)
    roof = [(-PLOT, z if inner else EAVE), (knee, z), (far, z)]
    glass_roof(over, fr, reach, roof,
               [across(reach, s) for s in (-0.32, 0.0, 0.32)],
               [across(reach, s) for s in (-0.43, 0.2)])
