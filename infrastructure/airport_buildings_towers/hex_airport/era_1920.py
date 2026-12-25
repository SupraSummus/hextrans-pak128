"""The airfield of 1920: sheds of pale boards under lean-to roofs, and a
wooden watchtower among trees."""
from __future__ import annotations

import numpy as np

from tools.threed.plot import limb, on_wall
from tools.threed.props import leafy, rect
from tools.threed.solids import Frame, add_block, add_face, add_roof
from tools.threed.textures import (
    _all, _grain, _z, cloud, masonry, roofing, sheeting)

from .parts import BLACK, BRIGHT, PALE, forecourt, old_car, pane

BOARDS = (218, 220, 220)
EARTH = (150, 142, 122)
OLIVE = (76, 72, 48)
FRONT_H, BACK_H = 0.455, 0.265  # the walls of a shed


def clapboards(fr: Frame, base, *, h=0.075):
    """Level boards, streaked with damp."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.8 + 0.24 * cloud((s + p) * 0.3, wz * 2.5, 0.06)
        k = k + 0.05 * _grain(sx, sy) - 0.14 * (wz / h % 1.0 < 0.25)
        return _all(np.array(base, float) * k[:, None])
    return _z(shader)


def shed(model, fr: Frame, p0, p1, *, gate=None, back=True):
    """A long shed, high at `p0` and low at `p1`; `gate` is the colour of
    the two sliding doors in its front."""
    h = 0.595
    paint = clapboards(fr, BOARDS)
    add_block(model, fr, -h, h, p0, p1, 0.0, BACK_H, BOARDS,
              side_shader=paint)
    add_face(model, [fr.world(s, p0, z) for s, z in
                     rect(-h, h, BACK_H, FRONT_H)], BOARDS,
             outward=fr.world(0, p1, BACK_H), shader=paint)
    for s in (-h, h):
        add_face(model, [fr.world(s, p0, BACK_H), fr.world(s, p1, BACK_H),
                         fr.world(s, p0, FRONT_H)], BOARDS,
                 outward=fr.world(0, p0, BACK_H), shader=paint)
    e, tiles = 0.03, (190, 180, 154)
    add_roof(model, fr, -h - e, h + e, p0 - e, p1 + e, FRONT_H + 0.005,
             BACK_H, 0.018, (140, 78, 34),
             shader=roofing(fr, tiles, course=0.04, tab=0.05, vary=0.2))
    for t in (-0.47, -0.24, -0.09, 0.07, 0.21, 0.46):
        barred(model, fr, "p", p0, t, 0.085, 0.335, 0.405, 1)
    for t in (-0.49, 0.49):
        barred(model, fr, "p", p0, t, 0.11, 0.09, 0.235, 3)
    if gate:
        gates(model, fr, p0, gate)
    mid = (p0 + p1) / 2
    for side, wall in (("s", h), ("back s", -h)):
        for t in (mid - 0.15, mid + 0.15):
            barred(model, fr, side, wall, t, 0.1, 0.09, 0.23, 3)
        on_wall(model, fr, side, wall, (mid,), 0.105, 0.0, 0.215, OLIVE)
    if back:
        for t in (-0.45, -0.15, 0.15, 0.45):
            barred(model, fr, "back p", p1, t, 0.11, 0.09, 0.2, 3)


def barred(model, fr: Frame, side, wall, t, w, z0, z1, n):
    """A small window of `n` upright panes in a dark olive frame."""
    on_wall(model, fr, side, wall, (t,), w, z0, z1, (122, 116, 84))
    step = (w - 0.012) / n
    for k in range(n):
        pane(model, fr, side, wall, t + step * (k - (n - 1) / 2), step * 0.62,
             z0 + 0.012, z1 - 0.012, PALE)


def gates(model, fr: Frame, wall, leaf):
    """Two sliding doors, half open, under a tin canopy."""
    on_wall(model, fr, "p", wall, (0.0,), 0.7, 0.0, 0.26, BLACK)
    for t in (-0.15, 0.2):
        on_wall(model, fr, "p", wall, (t,), 0.2, 0.005, 0.255, leaf, 0.01)
    on_wall(model, fr, "p", wall, (-0.345, -0.01, 0.345), 0.025, 0.0, 0.26,
            (150, 148, 144), 0.012)
    add_roof(model, fr, -0.37, 0.37, wall - 0.05, wall, 0.27, 0.32, 0.01,
             (140, 158, 160))


def airport(model, fr: Frame):
    """Two sheds one behind the other."""
    forecourt(model, fr, EARTH, setts=0.045, grain=0.5)
    shed(model, fr, -0.545, -0.005, gate=(132, 144, 144), back=False)
    shed(model, fr, 0.0, 0.48)


def post_office(model, fr: Frame):
    """One shed; a lorry waits in the yard between two lamps."""
    forecourt(model, fr, EARTH, setts=0.045, grain=0.5)
    shed(model, fr, -0.065, 0.44, gate=(92, 40, 38))
    old_car(model, fr, -0.12, -0.44, 180, (64, 62, 60), length=0.56,
            bed=(168, 98, 38))
    for s in (-0.42, 0.54):
        limb(model, fr, [(s, -0.2, 0.0), (s, -0.2, 0.225)], 0.018,
             (44, 36, 48))
        add_block(model, fr, s - 0.03, s + 0.03, -0.23, -0.17, 0.19, 0.215,
                  (176, 176, 182))


# --- The tower ----------------------------------------------------------------

def tower(model, fr: Frame):
    """A lookout on four legs with a gallery half way up, a thatched hut
    and a telegraph pole."""
    forecourt(model, fr, (152, 146, 130), setts=0.05, grain=0.5)
    leafy(model, fr, -0.33, 0.24, 0.78, colour=(118, 146, 52))
    leafy(model, fr, 0.39, 0.45, 0.62, colour=(86, 120, 40))
    lookout(model, fr, 0.36, 0.01)
    hut(model, fr)
    pole = (58, 24, 24)
    limb(model, fr, [(-0.51, -0.47, 0.0), (-0.51, -0.47, 0.72)], 0.032, pole)
    for z in (0.6, 0.67):
        limb(model, fr, [(-0.59, -0.47, z), (-0.43, -0.47, z)], 0.02,
             (112, 62, 48))
        for s in (-0.59, -0.55, -0.47, -0.43):
            limb(model, fr, [(s, -0.47, z), (s, -0.47, z + 0.03)], 0.018,
                 (206, 206, 206))


def lookout(model, fr: Frame, s, p):
    wood, dark = (112, 98, 88), (66, 56, 56)
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))

    def ring(r, z):
        return [(s + r * a, p + r * b, z) for a, b in corners]
    feet, r = ring(0.172, 0.0), 0.172
    for a in feet:
        limb(model, fr, [a, (*a[:2], 1.14)], 0.032, (86, 72, 66))
    for (a, b), (c, d) in zip(zip(ring(r, 0.1), ring(r, 0.64)),
                              zip(ring(r, 0.1)[1:] + ring(r, 0.1)[:1],
                                  ring(r, 0.64)[1:] + ring(r, 0.64)[:1])):
        limb(model, fr, [a, d], 0.022, dark)
        limb(model, fr, [c, b], 0.022, dark)
    # The gallery, a basket of planks round the legs, and its rail.
    g, low, z = 0.262, 0.66, 0.8
    planks = sheeting(fr, wood, pitch=0.05, depth=0.25)
    add_block(model, fr, s - r, s + r, p - r, p + r, low, low + 0.02, wood)
    inner, outer, rail = ring(r, low), ring(g, z), ring(g, z + 0.11)
    for k in range(4):
        q = [inner[k - 1], inner[k], outer[k], outer[k - 1]]
        for d in (0.0, 0.012):      # seen from below and from above
            add_face(model, [fr.world(*a[:2], a[2] + d) for a in q], wood,
                     outward=fr.world(s, p, 5.0 if d == 0.0 else -5.0),
                     shader=planks)
        limb(model, fr, [outer[k], rail[k]], 0.02, dark)
        for line in (outer, rail):
            limb(model, fr, [line[k - 1], line[k]], 0.018, wood)
    # The cabin, behind a parapet.
    b, c = 0.185, 0.145
    add_block(model, fr, s - b, s + b, p - b, p + b, 1.12, 1.24, wood,
              side_shader=sheeting(fr, wood, pitch=0.05, depth=0.4))
    add_block(model, fr, s - c, s + c, p - c, p + c, 1.24, 1.3, dark)
    e, ridge, roof = 0.035, 1.43, (164, 106, 72)
    for a in (s - c, s + c):
        add_face(model, [fr.world(a, p - c, 1.3), fr.world(a, p + c, 1.3),
                         fr.world(a, p, ridge)], (52, 44, 50),
                 outward=fr.world(s, p, 1.3))
    for side, wall in (("s", s + c), ("back s", s - c)):
        pane(model, fr, side, wall, p, 0.06, 1.3, 1.36, BRIGHT)
    for q in (p - c - e, p + c + e):
        add_roof(model, fr, s - c - e, s + c + e, q, p, 1.28, ridge, 0.02,
                 (92, 66, 58), shader=roofing(fr, roof, course=0.05, tab=0.06))


def hut(model, fr: Frame):
    """Brown rubble and a mustard thatch, its ridge along `p`."""
    s0, s1, p0, p1, eave, ridge = -0.43, 0.05, -0.46, -0.13, 0.32, 0.5
    mid = (s0 + s1) / 2
    wall = (112, 92, 74)
    rubble = masonry(fr, wall, h=0.035, w=0.07, vary=0.35)
    add_block(model, fr, s0, s1, p0, p1, 0.0, eave, wall, side_shader=rubble)
    for p in (p0, p1):
        add_face(model, [fr.world(s0, p, eave), fr.world(s1, p, eave),
                         fr.world(mid, p, ridge)], wall,
                 outward=fr.world(mid, (p0 + p1) / 2, eave), shader=rubble)
    thatch = (176, 142, 50)

    def straw(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        k = 0.82 + 0.2 * cloud(s * 0.5, p * 3, 0.06) + 0.14 * _grain(sx, sy)
        return _all(np.array(thatch, float) * k[:, None])
    for foot, sign in ((s0, -1), (s1, 1)):
        a = foot + sign * 0.05
        z = eave - 0.04
        q = [(a, p0 - 0.05, z), (a, p1 + 0.05, z), (mid, p1 + 0.05, ridge),
             (mid, p0 - 0.05, ridge)]
        out = fr.world(mid, (p0 + p1) / 2, 0.0)
        add_face(model, [fr.world(s, p, y + 0.03) for s, p, y in q], thatch,
                 outward=out, shader=straw)
        for p, k in ((p0 - 0.05, -1), (p1 + 0.05, 1)):
            add_face(model, [fr.world(a, p, z), fr.world(mid, p, ridge),
                             fr.world(mid, p, ridge + 0.03),
                             fr.world(a, p, z + 0.03)], (118, 92, 34),
                     outward=fr.world(a, p - k, z))
        add_face(model, [fr.world(a, p0 - 0.05, z), fr.world(a, p1 + 0.05, z),
                         fr.world(a, p1 + 0.05, z + 0.03),
                         fr.world(a, p0 - 0.05, z + 0.03)], (118, 92, 34),
                 outward=fr.world(mid, p0, z))
    for side, w in (("p", p0), ("back p", p1)):
        on_wall(model, fr, side, w, (-0.1,), 0.12, 0.0, 0.2, OLIVE)
        on_wall(model, fr, side, w, (-0.36,), 0.09, 0.1, 0.24, OLIVE)
        pane(model, fr, side, w, mid, 0.06, 0.31, 0.4, BRIGHT)
    for side, w in (("s", s1), ("back s", s0)):
        on_wall(model, fr, side, w, (-0.3,), 0.1, 0.0, 0.24, (54, 46, 44))
        on_wall(model, fr, side, w, (-0.24,), 0.02, 0.0, 0.24, (150, 138, 124),
                0.01)
    for s, p, z in ((-0.33, -0.2, 0.56), (-0.05, -0.3, 0.52)):
        limb(model, fr, [(s, p, 0.36), (s, p, z)], 0.045, (62, 58, 56))
