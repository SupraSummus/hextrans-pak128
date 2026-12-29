"""mEGa's underground stations for three eras: across the way the vault
over a platform, on this side of it a platform of which the wall is cut
low, to see the trains.

pak128 has the far platform a few pixels above the ground of its tile, and
so it is here (`RAISED`), which leaves the wheels of a train in sight.
"""
from __future__ import annotations

import numpy as np

from tools.threed.plot import limb
from tools.threed.props import lifted
from tools.threed.render import DULL, LIT, Material, Model
from tools.threed.shaders import cell_noise, everywhere
from tools.threed.solids import Frame, add_block, add_face, add_post
from tools.threed.special_colours import (
    GREYS, LAMP_YELLOW, WINDOW, WINDOW_LILAC)
from tools.threed.textures import cloud
from tools.threed.through_stop import Reach, spaced

from .parts import OWNER, Z, platform

EARTH = (112, 108, 106)
STONE, SKIRT = (178, 174, 172), (156, 150, 148)
RIM, PALE, TILE = (250, 250, 250), (218, 218, 218), (232, 226, 216)
DARK, SCREEN = (74, 74, 74), (168, 206, 255)
RAISED = 0.1, 0.018              # the far and the near platform
LILAC, YELLOW = WINDOW_LILAC, LAMP_YELLOW
# Under the vault the lamps light all sides alike, in the cut half less.
GLOW, SHINE = Material(glow=0.9), Material(glow=0.7)
FOOT, OUT, TOP, CUT = -0.47, -0.55, 0.555, 0.15
RIND = 0.055                     # thickness of the vault
# The inside of the vault, as `(s, z)`.
VAULT = [(FOOT, Z), (-0.505, 0.11), (-0.525, 0.24), (-0.51, 0.4),
         (-0.465, 0.5), (-0.42, 0.53)]


def station(here, there, over, fr: Frame, reach: Reach, era):
    # pak128 turned these for the other direction and did not mirror them,
    # but for one alone, whose wall away from the camera is whole.
    # What stands along that wall is turned all the same.
    whole = all(reach.ends) and not reach.near
    inside = side_turned(fr) if reach.mirrored else fr
    if reach.mirrored and not whole:
        fr, reach = inside, reach.turned()
    glow = SHINE if reach.near else GLOW

    def build(model):
        part = Model()
        if reach.near:
            cut(part, fr, reach, era)
        else:
            vault(part, fr, inside, reach, era)
        if era == "modern":
            screen(part, fr, reach)
        model.verts = part.verts
        model.quads = [(*q[:8], q[8] or glow, q[9]) for q in part.quads]
    lifted(here, RAISED[reach.near], build)


def side_turned(fr: Frame) -> Frame:
    """The frame with `p` the other way."""
    out = Frame(fr.u, origin=fr.origin)
    out.v = (-fr.v[0], -fr.v[1])
    return out


def floor(model, fr: Frame, reach: Reach, back, side, **kw):
    platform(model, fr, reach, STONE, side=side, blotch=0.06, grain=0.07,
             back=back, kerbs=((0.02, 0.05, OWNER[7]),), **kw)


def screen(model, fr: Frame, reach: Reach):
    """The glass along the edge of the platform, with its posts."""
    s = reach.edge - 0.035
    p0, p1 = reach.end(0, s), reach.end(1, s)
    pane = np.array(SCREEN, float)

    def shader(wx, wy, sx, sy, wz):
        p = fr.local(wx, wy)[1]
        keep = (np.floor(sx) + np.floor(sy)).astype(int) % 2 == 0
        return np.repeat(pane[None], len(wx), 0), keep | (p / 0.31 % 1 < 0.05)
    add_face(model, [fr.world(s, p, z) for p, z in
                     ((p0, Z), (p1, Z), (p1, 0.15), (p0, 0.15))],
             SCREEN, outward=fr.world(-1, 0, 0) if fr.u[1] < 0
             else fr.world(1, 0, 0), shader=shader, material=LIT)


# --- Behind the way: the vault ------------------------------------------------

def vault(model, fr: Frame, inside: Frame, reach: Reach, era):
    """`inside` is the frame of what stands along the wall."""
    floor(model, fr, reach, OUT, SKIRT)
    box, close = reach.ends[0] and not reach.ends[1], reach.ends[1]
    ring = [*VAULT, (-0.42, TOP), (-0.5, TOP), (OUT, TOP - 0.04), (OUT, 0.0)]
    skin(model, fr, reach, ring, len(VAULT) - 1,
         vaulting(inside, reach, close))
    cable(model, fr, reach, era)
    if box:
        stairs(model, fr, reach.p0, reach.p0 + 0.39)
        hung(model, fr, 0.03)
        name(model, fr, 0.36)
        seats(model, fr, 0.4, era)
    elif close:
        end_wall(model, fr, reach.p1, era)
        way_out(model, inside)
        name(model, inside, -0.27)
        seats(model, inside, -0.27, era)
        kiosk(model, inside, era)
        if reach.ends[0]:
            add_block(model, fr, OUT, reach.edge - 0.03, reach.p0,
                      reach.p0 + 0.035, Z, 0.17, (206, 200, 192))
    else:
        advert(model, fr, era)
        seats(model, fr, -0.42, era)
        hung(model, fr, 0.4)
        if era == "modern":
            network(model, fr, -0.39)
    if era == "modern" and close:
        network(model, inside, 0.27)


def skin(model, fr: Frame, reach: Reach, ring, inside, shader):
    """The wall along the row with `ring` for its section, of which the
    first `inside` edges are of the vault."""
    centre = fr.world(np.mean([s for s, _ in ring]), 0, 0.3)

    def at(k, s, z):
        return fr.world(s, reach.end(k, s), z)
    for i, (a, b) in enumerate(zip(ring, ring[1:])):
        inner = i < inside
        add_face(model, [at(0, *a), at(1, *a), at(1, *b), at(0, *b)],
                 PALE if inner else RIM if a[1] > 0.5 else DARK,
                 outward=centre, shader=shader if inner else None)
    # The ends, cut through the vault.
    grey = np.array((226, 226, 226), float)

    def cut_through(wx, wy, sx, sy, wz):
        return everywhere(grey * (0.9 - 0.62 * wz / TOP)[:, None])
    n = inside + 1
    for k in range(2):
        away = fr.world(0, 0, 0.3)
        for a, b in zip(ring[:n], ring[1:n]):
            add_face(model, [at(k, *a), at(k, *b), at(k, b[0] - RIND, b[1]),
                             at(k, a[0] - RIND, a[1])],
                     DARK, outward=away, shader=cut_through)


def vaulting(fr: Frame, reach: Reach, arch):
    """Slabs, darker the higher, and the arch of the way out."""
    base = np.array((236, 236, 236), float)

    def shader(wx, wy, sx, sy, wz):
        p = fr.local(wx, wy)[1]
        row = np.floor(wz / 0.09)
        t = p / 0.13 + 0.5 * (row % 2)
        k = 1.0 - 0.42 * np.clip((wz - 0.2) / 0.32, 0, 1)
        k *= 0.95 + 0.09 * cell_noise(t, row) - 0.07 * (
            (t % 1 < 0.13) | (wz / 0.09 % 1 < 0.18))
        k *= 0.96 + 0.08 * cloud(p, wz, 0.12)
        rgb = base * k[:, None]
        if arch:
            r = np.hypot((p - 0.09) / 0.105, np.maximum(wz - 0.23, 0) / 0.105)
            hole = r < 1
            rgb[hole] = (np.array((112, 112, 110)) + 60 * np.clip(
                (p - 0.02) / 0.15, 0, 1)[:, None])[hole]
            rgb[hole & (wz < 0.12) & (p < 0.09)] = (84, 82, 80)
            rgb[hole & (r > 0.86)] = (206, 206, 206)
        return everywhere(rgb)
    return shader


def cable(model, fr: Frame, reach: Reach, era):
    """The lamps, on a wire under the vault or in strips."""
    s, z = -0.455, 0.475
    ends = [(s, reach.end(k, s), z) for k in range(2)]
    limb(model, fr, ends, 0.012, DARK if era == "early" else LILAC)
    for p in spaced(reach, 0.31 if era == "early" else 0.41):
        if era == "early":
            add_post(model, fr, s + 0.01, p, 0.007, z - 0.03, z - 0.01, YELLOW)
        else:
            limb(model, fr, [(s + 0.008, p - 0.07, z), (s + 0.008, p + 0.07,
                                                       z)], 0.018, YELLOW)


def plate(model, fr: Frame, p0, p1, z0, z1, colour, *, off=0.004,
          shader=None):
    """A picture on the vault, bent as that is."""
    inside = fr.world(OUT - 0.5, 0, 0.3)
    for (s, y), (t, z) in zip(VAULT, VAULT[1:]):
        lo, hi = max(y, z0), min(z, z1)
        if lo < hi:
            a, b = (s + (t - s) * (h - y) / (z - y) + off for h in (lo, hi))
            add_face(model, [fr.world(a, p0, lo), fr.world(a, p1, lo),
                             fr.world(b, p1, hi), fr.world(b, p0, hi)],
                     colour, outward=inside, shader=shader)


def advert(model, fr: Frame, era):
    """The poster three windows wide; what it shows only in its colours."""
    p0, p1, z0, z1 = -0.1, 0.39, 0.09, 0.44
    frame = (214, 206, 200) if era == "early" else LILAC
    plate(model, fr, p0 - 0.015, p1 + 0.015, z0 - 0.015, z1 + 0.015, frame)
    ground, patches = {
        # An orange car; a portrait, its hair, dress, neck and face; a
        # night of coloured lights.
        "early": ((246, 200, 70), ((0.45, 0.4, 0.45, 0.3, (232, 110, 50)),
                                   (0.8, 0.8, 0.22, 0.2, (232, 72, 40)),
                                   (0.8, 0.35, 0.2, 0.22, (30, 24, 26)),
                                   (0.3, 0.14, 0.25, 0.08, (40, 60, 66)),
                                   (0.05, 0.6, 0.12, 0.5, (250, 214, 190)))),
        "med": ((196, 206, 226), ((0.5, 0.64, 0.19, 0.27, (122, 84, 56)),
                                  (0.45, 0.02, 0.44, 0.34, (240, 236, 214)),
                                  (0.64, 0.36, 0.12, 0.3, (122, 84, 56)),
                                  (0.43, 0.38, 0.12, 0.12, (222, 178, 148)),
                                  (0.43, 0.64, 0.11, 0.17, (232, 192, 164)))),
        "modern": ((14, 10, 22), ((0.3, 0.55, 0.16, 0.3, (112, 44, 104)),
                                  (0.42, 0.3, 0.1, 0.14, (196, 110, 190)),
                                  (0.72, 0.6, 0.2, 0.28, (60, 52, 140)),
                                  (0.72, 0.5, 0.07, 0.16, (226, 232, 255)),
                                  (0.45, 0.12, 0.07, 0.07, (120, 220, 240)))),
    }[era]
    ground = np.array(ground, float)

    def shader(wx, wy, sx, sy, wz):
        p = fr.local(wx, wy)[1]
        u, v = (p - p0) / (p1 - p0), (wz - z0) / (z1 - z0)
        rgb = np.repeat(ground[None], len(wx), 0)
        rag = 0.88 + 0.24 * cloud(p, wz, 0.07)
        for cu, cv, ru, rv, colour in patches:
            rgb[np.hypot((u - cu) / ru, (v - cv) / rv) < rag] = colour
        return everywhere(rgb * (0.86 + 0.28 * cloud(p, wz, 0.05, 3))[:, None])
    plate(model, fr, p0, p1, z0, z1, tuple(ground), off=0.008,
          shader=shader)


def network(model, fr: Frame, p):
    """The map of the lines."""
    plate(model, fr, p - 0.065, p + 0.065, 0.19, 0.33, (12, 12, 12))

    def shader(wx, wy, sx, sy, wz):
        u, v = (fr.local(wx, wy)[1] - p) / 0.05, (wz - 0.26) / 0.055
        rgb = np.repeat(np.array([GREYS[3]], float), len(wx), 0)
        rgb[np.abs(u - v) < 0.35] = (240, 220, 60)
        rgb[np.abs(u + 0.6 * v) < 0.3] = (30, 210, 40)
        rgb[np.abs(v) < 0.22] = (236, 40, 40)
        return everywhere(rgb)
    plate(model, fr, p - 0.05, p + 0.05, 0.205, 0.315, GREYS[3],
          off=0.008, shader=shader)


def name_board(fr: Frame, axis, a, b, z0, z1, *, back=False):
    """A board with round corners in a pale rim that shines, on it the
    name as a row of letters, unless one sees its `back`; it runs from `a`
    to `b` of the frame's `axis`."""
    half, high, r = (b - a) / 2, (z1 - z0) / 2, 0.032
    rim, blue, ink = (np.array(c, float)
                      for c in (GREYS[2], OWNER[3], OWNER[6]))

    def shader(wx, wy, sx, sy, wz):
        t = fr.local(wx, wy)[axis] - (a + b) / 2
        x, y = np.abs(t), np.abs(wz - (z0 + z1) / 2)
        d = np.hypot(np.maximum(x - half + r, 0), np.maximum(y - high + r, 0))
        rgb = np.repeat(blue[None], len(wx), 0)
        if not back:
            rgb[(x < half * 0.8) & (y < 0.02) & (t / 0.032 % 1 < 0.6)] = ink
        rgb[d > r - 0.016] = rim
        return rgb, d < r
    return shader


def standing(model, fr: Frame, axis, at, a, b, z0, z1, **kw):
    """A name board clear of the wall, across the other axis at `at`."""
    for d in (-0.008, 0.008):
        ends = [(at + d, t) if axis else (t, at + d) for t in (a, b)]
        behind = (at - d, a) if axis else (a, at - d)
        add_face(model, [fr.world(*ends[k], z) for k, z in
                         ((0, z0), (1, z0), (1, z1), (0, z1))], OWNER[3],
                 outward=fr.world(*behind, z0),
                 shader=name_board(fr, axis, a, b, z0, z1, **kw))


def name(model, fr: Frame, p):
    """The station's name on the wall."""
    a, b, z0, z1 = p - 0.14, p + 0.14, 0.26, 0.36
    plate(model, fr, a, b, z0, z1, OWNER[3],
          shader=name_board(fr, 1, a, b, z0, z1))


def hung(model, fr: Frame, p):
    """It again, across the platform, from the vault."""
    for s in (-0.34, -0.24):
        add_post(model, fr, s, p, 0.011, 0.33, TOP, OWNER[4])
    standing(model, fr, 0, p, -0.43, -0.16, 0.3, 0.39)


def seats(model, fr: Frame, p, era):
    if era == "early":
        # A bench of wire.
        grid = np.array((78, 82, 78), float)

        def shader(wx, wy, sx, sy, wz):
            k = (np.floor(sx) + np.floor(sy)).astype(int) % 2 == 0
            return everywhere(grid * np.where(k, 1.0, 1.6)[:, None])
        add_block(model, fr, -0.45, -0.43, p - 0.14, p + 0.14, Z + 0.05,
                  Z + 0.15, tuple(grid), side_shader=shader)
        add_block(model, fr, -0.43, -0.35, p - 0.14, p + 0.14, Z + 0.045,
                  Z + 0.06, tuple(grid), top_shader=shader)
        for q in (p - 0.125, p + 0.125):
            add_post(model, fr, -0.36, q, 0.01, Z, Z + 0.05, tuple(grid))
        return
    for k in (-1, 0, 1):
        q = p + 0.115 * k
        add_post(model, fr, -0.4, q, 0.014, Z, Z + 0.04, (92, 74, 70))
        add_block(model, fr, -0.45, -0.355, q - 0.036, q + 0.036, Z + 0.04,
                  Z + 0.06, OWNER[6])
        add_block(model, fr, -0.46, -0.435, q - 0.036, q + 0.036, Z + 0.06,
                  Z + 0.14, OWNER[3])


def well(model, fr: Frame, s0, s1, p0, p1, z, *, rim=0.05, steps=False):
    """A stairwell seen from above: a white rim round a dark hole, its
    lamps or its steps in it."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        rgb = np.full((len(wx), 3), 250.0)
        hole = (s > s0 + rim) & (s < s1 - rim) & (p > p0 + rim) & \
            (p < p1 - rim)
        dark = np.full((len(wx), 3), 72.0)
        if steps:
            dark[(p / 0.05 % 1 < 0.5)] = 118
        else:
            m = np.abs(s - (s0 + s1) / 2) < 0.014
            dark[m & (p / 0.075 % 1 < 0.6)] = YELLOW
        rgb[hole] = dark[hole]
        return everywhere(rgb)
    add_block(model, fr, s0, s1, p0, p1, z - 0.004, z, RIM, top_shader=shader)


def stairs(model, fr: Frame, p0, p1):
    """The stairs up from the end of the platform, in a housing of which
    the side to the way is open."""
    s1, z = -0.15, 0.44
    p0 -= 0.003         # over the cut through the vault
    add_block(model, fr, OUT, s1, p0, p1, Z, z - 0.004, PALE)
    well(model, fr, OUT, s1, p0, p1, z)

    def shader(wx, wy, sx, sy, wz):
        p = fr.local(wx, wy)[1]
        u = (p - p0) / (p1 - p0)
        rgb = np.repeat((60 + 110 * np.clip(1 - wz / z, 0, 1))[:, None], 3, 1)
        rgb[wz < Z + 0.03] = 50
        # The arch springs from the end wall.
        r = np.hypot(np.minimum(u - 0.45, 0) / 0.42,
                     np.maximum(wz - 0.2, 0) / (z - 0.22))
        rgb[(r > 1) | (u > 0.95)] = 206
        return everywhere(rgb)
    add_face(model, [fr.world(s1 + 0.004, p, h) for p, h in
                     ((p0, Z), (p1, Z), (p1, z - 0.02), (p0, z - 0.02))],
             PALE, outward=fr.world(-1, 0, 0.2), shader=shader)


def way_out(model, fr: Frame):
    """The stairs behind the arch, outside the vault."""
    s0, p0, p1, z = -0.82, -0.3, 0.13, 0.5
    add_block(model, fr, s0, OUT, p0, p1, 0.0, z - 0.004, (186, 184, 182))
    well(model, fr, s0, OUT + 0.03, p0, p1, z)


def end_wall(model, fr: Frame, p, era):
    """The tiled wall that closes the station, with its poster."""
    s1 = -0.12
    base = np.array(TILE, float)

    def shader(wx, wy, sx, sy, wz):
        s = fr.local(wx, wy)[0]
        row = np.floor(wz / 0.045)
        k = 0.94 + 0.08 * cell_noise(s / 0.08 + 0.5 * (row % 2), row) \
            - 0.04 * (wz / 0.045 % 1 < 0.3)
        return everywhere(base * k[:, None])
    add_block(model, fr, OUT, s1, p - 0.03, p + 0.003, Z, TOP - 0.03, TILE,
              side_shader=shader)
    add_block(model, fr, OUT, s1 + 0.03, p - 0.035, p + 0.005,
              TOP - 0.03, TOP, RIM)
    a, b, z0, z1 = -0.34, -0.19, 0.12, 0.32
    if era == "modern":
        add_block(model, fr, a, b, p - 0.045, p - 0.03, z0 + 0.07, z1,
                  (12, 12, 12))
        add_block(model, fr, a + 0.02, b - 0.02, p - 0.05, p - 0.045,
                  z0 + 0.09, z1 - 0.02, LILAC)
        return
    gold, night = np.array((214, 150, 40), float), np.array((34, 26, 8), float)

    def poster(wx, wy, sx, sy, wz):
        s = fr.local(wx, wy)[0]
        t = np.clip((wz - z0) / (z1 - z0) * 1.6 - 0.5
                    + cloud(s, wz, 0.05) - 0.4, 0, 1)[:, None]
        return everywhere(night + (gold - night) * t)
    add_block(model, fr, a, b, p - 0.04, p - 0.03, z0, z1, tuple(gold),
              side_shader=poster)


def kiosk(model, fr: Frame, era):
    if era == "modern":
        # A machine for drinks.
        add_block(model, fr, -0.47, -0.3, 0.39, 0.52, Z, 0.3, (186, 60, 60))
        add_block(model, fr, -0.3, -0.293, 0.4, 0.51, Z + 0.02, 0.28,
                  (178, 0, 0))
        add_block(model, fr, -0.293, -0.288, 0.42, 0.485, 0.14, 0.25,
                  GREYS[4])
        return
    wood = (104, 62, 60)
    s0, s1, p0, p1, top = -0.47, -0.37, 0.24, 0.48, 0.235
    add_block(model, fr, s0, s1, p0, p1, 0.13, top, WINDOW)
    for k in range(5):
        low = 0.13 if k % 4 else Z
        add_post(model, fr, s1, p0 + (p1 - p0) * k / 4, 0.007, low, top, wood)
    add_block(model, fr, s0, s1 + 0.004, p0, p1, 0.12, 0.135, wood)
    add_block(model, fr, s0, s1 - 0.03, p1 - 0.14, p1, Z, 0.13, wood)
    add_post(model, fr, s1, p1 - 0.05, 0.012, 0.11, 0.14, (226, 40, 40))
    add_block(model, fr, s0, s1 + 0.02, p0 - 0.02, p1 + 0.02, top, top + 0.02,
              RIM)


# --- On this side of the way: the wall cut low --------------------------------

def cut(model, fr: Frame, reach: Reach, era):
    back = -0.47
    floor(model, fr, reach, -0.51, EARTH, zones=[(-1, back, -2, 2, EARTH)])
    far, near = reach.ends[1], reach.ends[0]
    p0, p1 = reach.end(0, back), reach.end(1, back)
    niche = (-0.34, -0.09) if near and not far else (-0.12, 0.12)
    path = [(back, p0), (back, p1)]
    if near:
        # The way out, a bay in the wall.
        a, b, deep = *niche, -0.68
        add_block(model, fr, deep, back, a, b, 0.0, Z, STONE,
                  side_color=EARTH)
        a, b = a - 0.022, b + 0.022
        path = [(back, p0), (back, a), (deep, a), None, (deep, b), (back, b),
                (back, p1)]
        path.insert(0, (reach.edge - 0.06, p0))
    if far:
        q = p1 - 0.29
        if near:
            path.append((reach.edge - 0.06, p1))
        else:
            add_block(model, fr, back, -0.13, q, p1, Z, 0.186, PALE)
            well(model, fr, back - 0.02, -0.13, q, p1, 0.19, steps=True)
    for a, b in zip(path, path[1:]):
        if a and b:
            low_wall(model, fr, a, b)
    if near or far:
        # The back of the station's name.
        at = 0.27 if near and far else 0.4 if near else 0.02
        standing(model, fr, 1, back + 0.04, at - 0.14, at + 0.14, 0.135,
                 0.235, back=True)


def low_wall(model, fr: Frame, a, b):
    """The foot of a wall from plan point `a` to `b`: white where it is
    cut, dark on the side of the earth, on which the sun shines."""
    base = np.array((255, 255, 255), float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.3 + 0.4 * np.clip((wz - Z) / (CUT - Z), 0, 1)
        inside = s > -0.462
        return everywhere(base * np.where(inside, 0.8, k)[:, None])
    h = 0.022
    s0, s1 = min(a[0], b[0]) - h, max(a[0], b[0]) + h
    p0, p1 = min(a[1], b[1]), max(a[1], b[1])
    if p0 == p1:
        # An end wall stands within the row.
        p0 += 0 if p0 < -0.5 else -2 * h if p0 > 0.5 else -h
        p1 = p0 + 2 * h
    add_block(model, fr, s0, s1, p0, p1, Z, CUT, RIM, side_shader=shader,
              material=DULL)
