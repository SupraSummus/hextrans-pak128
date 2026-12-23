"""The bulk dock: a coal hopper and a silo side by side at the back,
stairs and ducts between them, a covered belt over the heap and a
derrick at the water."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.plot import Look, guard, limb, on_wall
from tools.threed.props import lifted, shade
from tools.threed.render import LIT
from tools.threed.solids import Frame, add_block, add_face, add_frustum
from tools.threed.textures import _all, _z, cloud, felt, weathered

from .quay import IRON, LAMP, Shore, lamp, quay

SILO, HOPPER = (150, 145, 136), (106, 110, 124)
RUST, LILAC = (132, 74, 58), (168, 162, 196)
DUCT, SLAB = (122, 118, 122), (178, 174, 158)
COAL, WOOD = (74, 72, 60), (74, 40, 30)
TOWER = 0.15, 0.58, 0.16, 0.6           # the silo's plan, `H` high
H = 0.84
BUNKER = -0.56, -0.09, 0.01, 0.52       # the hopper's


def ringed(fr: Frame, base, line, *, pitch, slant=0.0, stain=None):
    """Plates in rings `pitch` high, joints of colour `line` between
    them, stained in runs; `slant` adds a brace across each ring."""
    base, line = np.array(base, float), np.array(line, float)
    stain = base * 0.75 if stain is None else np.array(stain, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = s + p
        k = 0.9 + 0.2 * cloud(t, wz * 0.3, 0.12)
        rgb = base * k[:, None]
        m = np.clip((cloud(t, wz * 0.25, 0.09, 3) - 0.62) * 3, 0, 0.7)
        rgb = rgb * (1 - m)[:, None] + stain * m[:, None]
        row = wz / pitch
        joint = row % 1.0 < 0.014 / pitch
        if slant:
            u = (t / slant) % 2.0
            joint |= np.abs(np.where(u < 1, u, 2 - u)
                            - (row / 2) % 1.0) < 0.06
        rgb[joint] = line
        return _all(rgb)
    return _z(shader)


def dock(model, fr: Frame, shore: Shore, look: Look):
    quay(model, fr, shore, look, (164, 158, 142), blotch=0.3, grain=0.3,
         discs=[(-0.3, -0.42, 0.18, (120, 116, 108)),
                (0.25, -0.35, 0.22, (112, 108, 100)),
                (-0.1, -0.55, 0.1, (190, 186, 170))])

    def on_quay(m):
        silo(m, fr, look)
        hopper(m, fr, look)
        belt(m, fr, look)
        derrick(m, fr)
    lifted(model, shore.step, on_quay)


def silo(model, fr: Frame, look: Look):
    s0, s1, p0, p1 = TOWER
    add_block(model, fr, s0, s1, p0, p1, 0.0, H, SILO,
              side_shader=ringed(fr, SILO, shade(SILO, 0.62), pitch=0.105,
                                 stain=(146, 122, 104)),
              top_shader=felt(fr, look.roof((160, 154, 140))))
    rim = [(s0 + 0.01, p0 + 0.01), (s1 - 0.01, p0 + 0.01),
           (s1 - 0.01, p1 - 0.01), (s0 + 0.01, p1 - 0.01)]
    guard(model, fr, rim, H, 0.11, (132, 126, 128), step=0.14)
    add_block(model, fr, s0 + 0.03, s0 + 0.2, p0 + 0.08, p0 + 0.24, H, H + 0.06,
              look.roof((158, 152, 138)), side_color=(120, 116, 108))
    limb(model, fr, [(0.42, 0.36, H + 0.02), (0.55, 0.46, H + 0.06)], 0.02,
         IRON)
    for q in (0.345, 0.385):            # the ladder up the front
        limb(model, fr, [(q, p0 - 0.012, 0.28), (q, p0 - 0.012, H + 0.1)],
             0.012, (58, 54, 58))
    for k in range(15):
        z = 0.3 + 0.04 * k
        limb(model, fr, [(0.345, p0 - 0.012, z), (0.385, p0 - 0.012, z)],
             0.01, (76, 72, 78))
    lamp(model, fr, s1 - 0.02, p0 + 0.02, H)
    lamp(model, fr, s0 + 0.02, p1 - 0.03, H, a=(0, -1))
    duct(model, fr, (s0 - 0.055, 0.38), (1, 0), 0.86)


def duct(model, fr: Frame, foot, way, top):
    """A square duct from the ground up a wall and over its edge, `way`
    the plan direction it turns to."""
    s, p = foot
    r = 0.09
    line = [(s, p, 0.0), (s, p, top)]
    for k in range(1, 5):
        a = math.pi / 4 * k
        line.append((s + way[0] * r * (1 - math.cos(a)),
                     p + way[1] * r * (1 - math.cos(a)),
                     top + r * math.sin(a)))
    x, y, z = line[-1]
    limb(model, fr, [*line, (x, y, z - 0.06)], 0.095, DUCT)
    limb(model, fr, [(x, y, z - 0.06), (x, y, z - 0.062)], 0.075, IRON)


def hopper(model, fr: Frame, look: Look):
    """The hopper; its roof falls to the corner by the belt."""
    s0, s1, p0, p1 = BUNKER
    ring = [(s0, p0, 0.8), (s1, p0, 0.55), (s1, p1, 0.86), (s0, p1, 0.88)]
    coat = ringed(fr, HOPPER, RUST, pitch=0.16, slant=0.3, stain=(120, 84, 72))
    inside = fr.world((s0 + s1) / 2, (p0 + p1) / 2, 0.3)
    for a, b in zip(ring, ring[1:] + ring[:1]):
        add_face(model, [fr.world(*a[:2], 0.0), fr.world(*b[:2], 0.0),
                         fr.world(*b), fr.world(*a)], HOPPER, outward=inside,
                 shader=coat)
    top = weathered(look.roof((166, 172, 178)), look.roof((150, 116, 92)),
                    size=0.16, share=0.35)
    a, b, c, d = (fr.world(*q) for q in ring)
    for face in ((a, b, d), (b, c, d)):
        add_face(model, face, (166, 172, 178), outward=inside, shader=top)
    # Louvres under the eaves and a gate at the foot.
    for side, wall, at in (("back s", s0, (p0, p1)), ("p", p0, (s0, s0 + 0.24))):
        for k in range(7):
            t = at[0] + (at[1] - at[0]) * (k + 0.7) / 7.4
            on_wall(model, fr, side, wall, (t,), 0.014, 0.6, 0.72, RUST)
    on_wall(model, fr, "back s", s0, (0.14,), 0.18, 0.02, 0.09, (150, 118, 26))
    # The gallery round the roof and the stair along its falling edge.
    e = 0.025
    deck = look.roof(LILAC)
    walk = [(s0 + e, p1 - e, 0.89), (s0 + e, p0 + e, 0.82)]
    stair = [(s0 + e, p0 + e, 0.82), (s1 - e, p0 + e, 0.57),
             (TOWER[0], TOWER[2] + e, 0.44)]
    for line in (walk, [(s1 - e, p1 - e, 0.87), (s0 + e, p1 - e, 0.89)],
                 stair):
        for a, b in zip(line, line[1:]):
            limb(model, fr, [a, b], 0.045, deck)
            n = max(2, round(math.dist(a, b) / 0.09))
            for k in range(n + 1):
                q = [a[i] + (b[i] - a[i]) * k / n for i in range(3)]
                limb(model, fr, [q, (q[0], q[1], q[2] + 0.1)], 0.01,
                     (140, 134, 160))
            for h in (0.055, 0.1):
                limb(model, fr, [(*a[:2], a[2] + h), (*b[:2], b[2] + h)], 0.01,
                     (140, 134, 160))
    for s, p, z in ((s0 + e, p0 + e, 0.84), (s0 + e, 0.32, 0.88),
                    (s1 - e, p0 + e, 0.6), (0.02, 0.09, 0.5)):
        lamp(model, fr, s, p, z)
    for s in (-0.43, -0.2):
        duct(model, fr, (s, p1 + 0.05), (0, -1), 0.9)


def belt(model, fr: Frame, look: Look):
    """The roof over the belt from side to side, lit along its edge, and
    the coal under and before it."""
    s0, s1, z = -0.57, 0.57, 0.25
    top = felt(fr, look.roof(SLAB))
    for a, b, c, d in ((s0, s1, -0.01, 0.16), (BUNKER[1], TOWER[0], 0.16, 0.5)):
        add_block(model, fr, a, b, c, d, z, z + 0.028, SLAB, top_shader=top)
    for k in range(15):
        s = s0 + 0.03 + (s1 - s0 - 0.06) * k / 14
        add_block(model, fr, s - 0.011, s + 0.011, -0.022, -0.01, z + 0.004,
                  z + 0.024, LAMP, material=LIT)
    for s in (-0.52, -0.3, -0.05, 0.16, 0.34, 0.52):
        for p in (0.02, 0.13):
            limb(model, fr, [(s, p, 0.0), (s, p, z)], 0.035,
                 (156, 92, 44) if s > 0 else (110, 104, 116))
    add_block(model, fr, 0.5, 0.56, 0.03, 0.14, 0.0, z, (150, 122, 30))
    coal = weathered(COAL, look.roof((40, 38, 34)), size=0.05,
                     share=0.35 if look.snow else 0.55)
    for s, p, r, h in ((0.22, -0.13, 0.26, 0.17), (-0.08, -0.12, 0.24, 0.2),
                       (-0.36, -0.12, 0.2, 0.17), (0.05, -0.28, 0.15, 0.07)):
        add_frustum(model, fr, s, p, r, r * 0.62, 0.0, h * 0.55, COAL, n=12,
                    side_shader=coal)
        add_frustum(model, fr, s, p, r * 0.62, r * 0.12, h * 0.55, h, COAL,
                    n=12, side_shader=coal, top_shader=coal)
    for s in (-0.6, 0.6):
        lamp(model, fr, s, -0.05, a=(0, -1))


def derrick(model, fr: Frame):
    s, p, top = -0.02, -0.42, 0.42
    for q in (-0.05, 0.05):
        limb(model, fr, [(s - 0.17, p + q, 0.015), (s + 0.17, p + q, 0.015)],
             0.03, (134, 128, 158))
        limb(model, fr, [(s + q, p - 0.15, 0.015), (s + q, p + 0.15, 0.015)],
             0.03, (134, 128, 158))
    for k in range(8):
        a = math.pi * (k + 0.5) / 4
        limb(model, fr, [(s + 0.15 * math.cos(a), p + 0.15 * math.sin(a), 0.0),
                         (s + 0.06 * math.cos(a), p + 0.06 * math.sin(a), 0.2),
                         (s + 0.035 * math.cos(a), p + 0.035 * math.sin(a),
                          top)], 0.022, (62, 48, 54))
    add_block(model, fr, s - 0.05, s + 0.05, p - 0.05, p + 0.05, top - 0.04,
              top, (52, 40, 44))
    tip = (s, -0.92, 0.66)
    limb(model, fr, [(s, p + 0.06, top - 0.01), tip], 0.026, WOOD)
    limb(model, fr, [tip, (s, tip[1], 0.36)], 0.012, IRON)
    add_block(model, fr, s - 0.022, s + 0.022, tip[1] - 0.022, tip[1] + 0.022,
              0.3, 0.5, WOOD)
    add_block(model, fr, s - 0.034, s + 0.034, tip[1] - 0.034, tip[1] + 0.034,
              0.29, 0.32, shade(WOOD, 0.7))
