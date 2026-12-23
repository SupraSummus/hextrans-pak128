"""The one-tile station buildings, each after its pak128 original.

A builder takes the frame of the picture pak128 drew of its first
layout, `s` towards the lower right and `p` towards the upper right:
its left wall, `-p`, faces the side the building faces.
"""
from __future__ import annotations

import math

from special_buildings.hex_landmarks.parts import (
    GLASS, LAWN, PLOT, SLATE, WHITE, arches, broadleaf, gabled,
    lathe, limb, on_wall, paved, railing)
from tools.threed.hex_synth import HEX_CORNER_XY
from tools.threed.props import (
    along, hedge, pitched, rect, ring_solid, shade, shrub, steel_tank, truck,
    wheels)
from tools.threed.render import METAL
from tools.threed.shaders import speckle_shader
from tools.threed.sights import dormer, stack, steps
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_prism, add_spheroid, ngon)
from tools.threed.textures import (
    felt, flowers, lettering, masonry, render_coat, roofing, seams,
    sheeting, weathered, windows, yard)

SIDES = ("s", "p", "back s", "back p")
YELLOW = (236, 204, 20)
STEEL = (104, 104, 100)
CONCRETE = (180, 178, 170)
DIRT = (134, 124, 102)
SHUTTER = (84, 84, 80)
BRICK = (176, 74, 52)


# --- Parts --------------------------------------------------------------------

def slab(model, fr: Frame, look, corners, h, colour=CONCRETE):
    """A platform over plan `corners`, `h` high."""
    top = look.lawn(colour)
    add_prism(model, fr, corners, 0.0, h, top, side_color=colour,
              top_shader=yard(fr, top, blotch=0.12, grain=0.08))


def panes(model, fr: Frame, side, wall, at, w, z0, z1, *, glass=GLASS,
          frame=WHITE, t=0.016, leaves=1):
    """Framed windows, each of `leaves` side by side."""
    on_wall(model, fr, side, wall, at, w, z0, z1, frame)
    leaf = (w - t) / leaves
    on_wall(model, fr, side, wall,
            [a + (k - (leaves - 1) / 2) * leaf for a in at
             for k in range(leaves)],
            leaf - t, z0 + t, z1 - t, glass, 0.012)


def quoins(model, fr: Frame, corners, z0, z1, colour, w=0.022):
    """A pale strip up each corner of a building."""
    for s, p in corners:
        add_block(model, fr, s - w, s + w, p - w, p + w, z0, z1, colour,
                  side_shader=masonry(fr, colour, h=0.04, w=0.05))


def rails(model, fr: Frame, half, h, colour, *, n=5):
    """A single rail on posts round the plot."""
    for a, b in zip(rect(-half, half, -half, half),
                    rect(-half, half, -half, half)[1:] + [(-half, -half)]):
        limb(model, fr, [(*a, h), (*b, h)], 0.022, colour)
        for k in range(n):
            s, p = (a[i] + (b[i] - a[i]) * k / n for i in (0, 1))
            limb(model, fr, [(s, p, 0), (s, p, h)], 0.02, colour)


def palisade(model, fr: Frame, a, b, h, colour, pitch=0.05):
    """Upright bars between plan points `a` and `b`, two rails on them."""
    n = round(math.dist(a, b) / pitch)
    for k in range(n + 1):
        s, p = (a[i] + (b[i] - a[i]) * k / n for i in (0, 1))
        limb(model, fr, [(s, p, 0), (s, p, h)], 0.014, colour)
    for z in (h * 0.3, h * 0.85):
        limb(model, fr, [(*a, z), (*b, z)], 0.012, colour)


def mail_bike(model, fr: Frame, s, p, a=0.0):
    """A bicycle with the yellow boxes of the post."""
    f = along(fr, s, p, a)
    wheels(model, f, (-0.05, 0.05), 0.006, 0.026)
    limb(model, f, [(-0.05, 0, 0.03), (0.0, 0, 0.055), (0.05, 0, 0.03)],
         0.012, SLATE)
    for q, z in ((-0.05, 0.05), (0.055, 0.06)):
        add_block(model, f, q - 0.025, q + 0.025, -0.022, 0.022, z, z + 0.035,
                  YELLOW)


def booth(model, fr: Frame, s0, s1, p0, p1, h):
    """A concrete guard box with a window in each wall."""
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, (206, 206, 196),
              top_shader=felt(fr, (120, 116, 106)))
    s, p = (s0 + s1) / 2, (p0 + p1) / 2
    for side, wall, at in zip(SIDES, (s1, p0, s0, p1), (p, s, p, s)):
        panes(model, fr, side, wall, (at,), 0.1, h * 0.5, h * 0.8,
              glass=(44, 48, 50), frame=(150, 150, 144))


# --- Stations and post --------------------------------------------------------

def almuthof(model, fr, look):
    """A small timber station on its own platform at the back of the
    tile: a long house under slates and a cross wing with a boarded gable
    at its right end."""
    red, boards = (178, 72, 68), (150, 96, 54)
    slates, z = look.roof((90, 90, 86)), 0.1
    slab(model, fr, look, rect(-PLOT, PLOT, 0.12, PLOT), z, (112, 114, 114))
    coat = sheeting(fr, red, pitch=0.04, depth=0.1)
    gabled(model, fr, -0.54, 0.2, 0.2, 0.56, 0.27, 0.47, red, slates,
           coat=coat, z0=z)
    gabled(model, fr, 0.09, 0.42, 0.19, 0.58, 0.27, 0.48, red, slates,
           ridge_on="p", coat=coat, z0=z)
    # The front: a verandah on posts, and boards up to the gable.
    f = along(fr, 0.255, 0.19, -90)
    add_face(model, [f.world(0.008, q, h) for q, h in
                     ((-0.165, 0.27), (0.165, 0.27), (0.0, 0.47))], boards,
             outward=f.world(-1, 0, 0), shader=sheeting(fr, boards))
    panes(model, fr, "p", 0.18, (0.255,), 0.1, 0.29, 0.37,
          frame=(214, 210, 200))
    on_wall(model, fr, "p", 0.2, (-0.44, -0.12, 0.02), 0.09, z, 0.23, boards)
    on_wall(model, fr, "p", 0.19, (0.32,), 0.09, z, 0.23, boards, 0.008)
    panes(model, fr, "p", 0.2, (-0.32, -0.22), 0.07, 0.15, 0.22, frame=WHITE)
    panes(model, fr, "p", 0.19, (0.16, 0.24), 0.07, 0.15, 0.23, frame=boards)
    for s in (-0.55, -0.35, -0.15, 0.05, 0.255, 0.44):
        limb(model, fr, [(s, 0.155, z), (s, 0.155, 0.255)], 0.014, boards)
    panes(model, fr, "back s", -0.54, (0.3, 0.45), 0.09, 0.16, 0.24)
    panes(model, fr, "s", 0.42, (0.3, 0.45), 0.09, 0.16, 0.24)
    panes(model, fr, "back p", 0.56, (-0.4, -0.2, 0.0), 0.08, 0.15, 0.23)
    for s, p, h in ((-0.46, 0.38, 0.56), (-0.1, 0.38, 0.56),
                    (0.1, 0.3, 0.53), (0.18, 0.38, 0.55)):
        add_block(model, fr, s - 0.025, s + 0.025, p - 0.02, p + 0.02, 0.38,
                  h - 0.03, red)
        add_block(model, fr, s - 0.034, s + 0.034, p - 0.028, p + 0.028,
                  h - 0.03, h, (38, 36, 36))
    for s in (-0.6, 0.6):
        for p in (0.16, 0.28, 0.4, 0.52, 0.6):
            limb(model, fr, [(s, p, z), (s, p, 0.18)], 0.014, STEEL)
        for h in (0.14, 0.175):
            limb(model, fr, [(s, 0.16, h), (s, 0.6, h)], 0.01, STEEL)


def post_office(model, fr, look):
    """A hipped house of two wings round a yard with the bicycles and the
    mail cart; the front, with lamps and steps, faces away."""
    cream, stone, plinth = (250, 242, 196), (236, 236, 232), (190, 190, 188)
    glass, brown = (176, 166, 184), (110, 92, 92)
    tiles, setts = look.roof((114, 98, 96)), (150, 150, 148)
    back = 0.37         # the front wall, on the far side
    paved(model, fr, look, setts, PLOT, setts=0.05, grain=0.3)
    coat = render_coat(fr, cream)
    for s0, s1, p0, p1, on in ((-0.54, -0.02, -0.56, back, "p"),
                               (-0.54, 0.56, -0.15, back, "s")):
        add_block(model, fr, s0 - 0.008, s1 + 0.008, p0 - 0.008, p1 + 0.008,
                  0.0, 0.1, plinth, side_shader=masonry(fr, plinth))
        gabled(model, fr, s0, s1, p0, p1, 0.51, 0.8, cream, tiles,
               ridge_on=on, hip=0.26, coat=coat, over=0.025,
               tiles=lambda f, c: roofing(f, c, course=0.03, tab=0.04,
                                          vary=0.24))
        for z0, z1 in ((0.27, 0.29), (0.45, 0.51)):
            add_block(model, fr, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01,
                      z0, z1, stone)
        quoins(model, fr, rect(s0, s1, p0, p1), 0.0, 0.51, stone)

    def lights(side, wall, at, w=0.13, leaves=2, rows=((0.13, 0.25),
                                                      (0.31, 0.44))):
        for z0, z1 in rows:
            panes(model, fr, side, wall, at, w, z0, z1, glass=glass,
                  frame=brown, leaves=leaves)
    upper = ((0.31, 0.44),)
    lights("p", -0.56, (-0.39, -0.18))
    lights("s", 0.56, (0.0, 0.25), 0.08, 1)
    lights("back s", -0.54, (0.0, 0.25), 0.08, 1)
    lights("p", -0.15, (0.08,), 0.08, 1, upper)
    lights("p", -0.15, (0.36,), rows=upper)
    lights("back p", back, (-0.42,))
    lights("back p", back, (-0.2, 0.2), 0.08, 1,
           ((0.13, 0.25), (0.3, 0.38)))
    lights("back p", back, (0.0,), 0.08, 1, ((0.3, 0.38),))
    lights("back p", back, (0.42,), rows=upper)
    # The passage from the front into the yard.
    for side, wall, s in (("p", -0.15, 0.38), ("back p", back, 0.42)):
        arches(model, fr, side, wall, (s,), 0.17, 0.25, (58, 54, 56), stone)
    add_face(model, [fr.world(s, back + 0.035, z) for s, z in
                     ((0.3, 0.385), (-0.3, 0.385), (-0.3, 0.505),
                      (0.3, 0.505))],
             stone, outward=fr.world(0, 0, 0.4),
             shader=lettering(fr, "POSTAMT", (64, 64, 66), stone, along="s",
                              start=0.27, z0=0.388, dot=-0.0156))
    on_wall(model, fr, "back p", back, (0.0,), 0.08, 0.05, 0.25, (92, 56, 40))
    steps(model, along(fr, 0.0, back, 90), 0.0, 0.1, -0.1, 0.1, 0.05,
          (200, 200, 196))
    for s in (-0.3, 0.3):
        lathe(model, fr, s, 0.54, [
            (0.0, 0.014, (58, 98, 80)), (0.24, 0.014, WHITE),
            (0.25, 0.03, WHITE), (0.27, 0.05, (96, 150, 120)),
            (0.32, 0.0, WHITE)], n=8)

    stack(model, fr, 0.0, 0.0, 0.7, 0.9, w=0.05, colour=(150, 108, 90),
          pots=0)
    for s, p, a in ((-0.36, -0.46, -90), (-0.44, -0.2, 180),
                    (-0.44, 0.1, 180), (0.46, 0.13, 0), (-0.2, 0.27, 90),
                    (0.2, 0.27, 90)):
        dormer(model, fr, s, p, 0.6, a, glass, tiles, w=0.08, h=0.07,
               depth=0.16, glass=glass, frame=glass)
    for k in range(3):
        mail_bike(model, fr, 0.1 + 0.02 * k, -0.45 + 0.09 * k, 10)
    mail_bike(model, fr, 0.5, 0.5, 80)
    add_block(model, fr, 0.4, 0.54, -0.55, -0.45, 0.03, 0.12,
              (214, 180, 40))
    add_block(model, fr, 0.39, 0.55, -0.56, -0.44, 0.12, 0.14,
              (110, 180, 120))
    wheels(model, along(fr, 0.47, -0.5), (0.0,), 0.055, 0.035)
    for s, p in ((0.5, -0.36), (0.55, -0.29), (0.45, -0.3), (0.42, -0.2)):
        add_spheroid(model, fr, s, p, 0.035, 0.036, (236, 212, 176), rings=4,
                     n=8, rise=1.2)


def modern_post_office(model, fr, look):
    """A concrete corner of two flat wings round a yard of post scooters;
    the glazed front, rounded at the corner, faces away under a yellow
    band."""
    grey, dark, gold = (208, 208, 208), (92, 92, 92), (244, 200, 24)
    glass, slot, h = (130, 160, 144), (190, 172, 206), 0.57
    roof = look.roof((202, 202, 202))
    paved(model, fr, look, (168, 168, 168), PLOT, setts=0.05, grain=0.3)
    s0, s1, p0, p1, r = -0.57, 0.57, -0.56, 0.41, 0.36
    arc = [(s0 + r - r * math.cos(a), p1 - r + r * math.sin(a))
           for a in (math.pi / 2 * k / 6 for k in range(7))]
    outline = [*arc, (s1, p1), (s1, -0.16), (-0.01, -0.16), (-0.01, p0),
               (s0, p0)]

    def grown(d):
        """The outline moved out by `d`."""
        n = len(outline)
        out = []
        for i, (s, p) in enumerate(outline):
            (a, b), (c, e) = outline[i - 1], outline[(i + 1) % n]
            na = _normal(a, b, s, p)
            nb = _normal(s, p, c, e)
            k = d / (1 + na[0] * nb[0] + na[1] * nb[1])
            out.append((s + (na[0] + nb[0]) * k, p + (na[1] + nb[1]) * k))
        return out

    # `add_prism` fans the top from the first point, and only the inner
    # corner sees all of the outline.
    k = outline.index((-0.01, -0.16))
    fan = outline[k:] + outline[:k]
    add_prism(model, fr, fan, 0.0, h, dark, top_shader=felt(fr, roof),
              side_color=grey, side_shader=render_coat(fr, grey, stain=0.05))
    rim, wide = outline, grown(0.012)
    inner = grown(-0.045)
    for i in range(len(rim)):
        j = (i + 1) % len(rim)
        ring_solid(model, fr, [wide[i], wide[j], inner[j], inner[i]], h - 0.03,
                   [wide[i], wide[j], inner[j], inner[i]], h + 0.02, dark)

    # The front: glass round the corner, the band above it.
    front = [(s0, -0.1), *arc, (0.3, p1)]
    band = [(s0, p0), *arc, (s1, p1)]
    for path, off, z0, z1, colour in ((front, 0.006, 0.02, 0.23, glass),
                                      (band, 0.03, 0.23, 0.3, YELLOW)):
        for (a, b), (c, d) in zip(path, path[1:]):
            ns, np_ = _normal(a, b, c, d)
            quad = [(a, b), (c, d), (c + ns * off, d + np_ * off),
                    (a + ns * off, b + np_ * off)]
            ring_solid(model, fr, quad, z0, quad, z1, colour)
    for a, b in ((s0, -0.1), (s0, 0.0), *arc[::2], (-0.05, p1), (0.08, p1),
                 (0.2, p1), (0.3, p1)):
        add_block(model, fr, a - 0.014, a + 0.014, b - 0.014, b + 0.014, 0.0,
                  0.23, (34, 38, 36))
    on_wall(model, fr, "back p", p1, (0.45,), 0.2, 0.0, 0.23, (110, 110, 110))
    limb(model, fr, [(0.35, 0.45, 0.04), (0.55, 0.45, 0.04)], 0.02, gold)
    add_face(model, [fr.world(s, p1 + 0.006, z) for s, z in
                     ((0.42, 0.36), (-0.14, 0.36), (-0.14, 0.5),
                      (0.42, 0.5))],
             grey, outward=fr.world(0, 0, 0.4),
             shader=lettering(fr, "POSTAMT", (74, 74, 74), grey, along="s",
                              start=0.4, z0=0.375, dot=-0.0156))
    on_wall(model, fr, "back s", s0, (-0.44, -0.36), 0.03, 0.07, 0.2, slot)

    # The yard.
    for side, wall, at, w, z0, z1 in (
            ("s", s1, 0.13, 0.4, 0.27, 0.5),
            ("p", p0, -0.25, 0.24, 0.3, 0.44)):
        on_wall(model, fr, side, wall, (at,), w, z0, z1, gold)
        on_wall(model, fr, side, wall, (at,), w * 0.4, z0 + 0.06, z1 - 0.03,
                (150, 104, 10), 0.01)
    on_wall(model, fr, "p", p0, (-0.5,), 0.03, 0.3, 0.44, slot)
    on_wall(model, fr, "p", p0, (-0.42, -0.2), 0.14, 0.11, 0.17, slot)
    on_wall(model, fr, "s", -0.01, (-0.36,), 0.2, 0.36, 0.41, slot)
    on_wall(model, fr, "p", -0.16, (0.12,), 0.18, 0.36, 0.42, slot)
    on_wall(model, fr, "p", -0.16, (0.36,), 0.1, 0.36, 0.42, slot)
    on_wall(model, fr, "p", -0.16, (0.12,), 0.1, 0.1, 0.18, slot)
    on_wall(model, fr, "p", -0.16, (0.43,), 0.17, 0.0, 0.22, gold)
    add_block(model, fr, 0.3, 0.575, -0.22, -0.16, 0.22, 0.28, YELLOW)
    for s in (-0.3, -0.24, -0.18, -0.12):
        add_block(model, fr, s - 0.02, s + 0.02, -0.61, -0.57, 0.0, 0.06,
                  WHITE)
    for s, p in ((0.08, -0.5), (0.1, -0.4), (0.12, -0.29), (0.24, -0.45),
                 (0.26, -0.33), (0.47, -0.42), (0.5, -0.32)):
        mail_bike(model, fr, s, p, 20)


def _normal(a, b, c, d):
    """Left of the way from `(a, b)` to `(c, d)`, out of a ring that runs
    clockwise."""
    n = math.dist((a, b), (c, d))
    return (b - d) / n, (c - a) / n


# --- The Avila town houses ----------------------------------------------------

def avila(floors, eave):
    """A town house as wide as the plot: `floors` of five windows a side,
    the arched ones at street level, and a mansard with dormers over a
    cornice at `eave`."""
    def build(model, fr, look):
        wall, stone = (156, 136, 100), (240, 238, 226)
        slates = look.roof((96, 95, 88))
        h, ground = 0.6, 0.5
        add_block(model, fr, -PLOT, PLOT, -PLOT, PLOT, 0.0, 0.1,
                  (182, 180, 168))
        add_block(model, fr, -h, h, -h, h, 0.1, eave, wall,
                  side_shader=render_coat(fr, wall))
        levels = [ground + 0.3 * k for k in range(floors)]
        for z in levels[:-1]:
            add_block(model, fr, -h - 0.015, h + 0.015, -h - 0.015, h + 0.015,
                      z, z + 0.035, stone)
        quoins(model, fr, rect(-h, h, -h, h), 0.1, eave, stone)
        for d, z0, z1, colour in ((0.02, levels[-1] - 0.04, eave - 0.07,
                                   stone),
                                  (0.035, eave - 0.07, eave, (128, 108, 78))):
            add_block(model, fr, -h - d, h + d, -h - d, h + d, z0, z1, colour)
        at = [0.25 * k for k in range(-2, 3)]
        for a in (0, 90, 180, 270):
            f = along(fr, 0.0, 0.0, a)
            on_wall(model, f, "s", h, at, 0.115, 0.115, 0.36, stone)
            arches(model, f, "s", h, at, 0.075, 0.38, SHUTTER, stone)
            for z in levels[:-1]:
                panes(model, f, "s", h, at, 0.105, z + 0.045, z + 0.235,
                      glass=SHUTTER, frame=stone, t=0.022)
                add_block(model, f, h, h + 0.07, -0.18, 0.18, z, z + 0.02,
                          STEEL)
                for q in (-0.18, -0.09, 0.0, 0.09, 0.18):
                    limb(model, f, [(h + 0.07, q, z), (h + 0.07, q, z + 0.09)],
                         0.012, STEEL)
                limb(model, f, [(h, -0.18, z + 0.09), (h + 0.07, -0.18,
                                                       z + 0.09),
                                (h + 0.07, 0.18, z + 0.09), (h, 0.18,
                                                             z + 0.09)],
                     0.014, STEEL)
            # Its side of the roof, in two pitches.
            for c0, z0, c1, z1 in ((0.64, 0.0, 0.42, 0.2),
                                   (0.42, 0.2, 0.3, 0.33)):
                add_face(model, [f.world(c0, -c0, eave + z0),
                                 f.world(c0, c0, eave + z0),
                                 f.world(c1, c1, eave + z1),
                                 f.world(c1, -c1, eave + z1)], slates,
                         outward=f.world(0, 0, eave),
                         shader=seams(f, slates, pitch=0.06, across=True))
            for q in (-0.25, 0.0, 0.25):
                dormer(model, f, 0.55, q, eave + 0.07, 0, (150, 130, 96),
                       slates, w=0.08, h=0.07, depth=0.16, glass=GLASS,
                       frame=(190, 172, 138))
        ring_solid(model, fr, rect(-0.3, 0.3, -0.3, 0.3), eave + 0.33,
                   rect(-0.22, 0.22, -0.01, 0.01), eave + 0.45,
                   shade(slates, 0.9),
                   side_shader=seams(fr, shade(slates, 0.9), pitch=0.06))
        for s, p in ((-0.18, -0.22), (0.04, 0.02)):
            stack(model, fr, s, p, eave + 0.35, eave + 0.52, w=0.05,
                  colour=(140, 118, 84), pots=0)
            add_block(model, fr, s - 0.045, s + 0.045, p - 0.065, p + 0.065,
                      eave + 0.52, eave + 0.55, stone)
            for q in (-0.03, 0.03):
                add_block(model, fr, s - 0.015, s + 0.015, p + q - 0.015,
                          p + q + 0.015, eave + 0.55, eave + 0.6,
                          (84, 80, 76))
    return build


def avila_warehouse(model, fr, look):
    """A long store on a loading platform, under a low sheet roof: stone
    piers, arched windows between them, a wide door in the end."""
    wall, white = (150, 130, 96), (232, 230, 214)
    grey, z = (120, 120, 112), 0.1
    tin = look.roof((124, 123, 116))
    slab(model, fr, look, rect(-PLOT, PLOT, -PLOT, PLOT), z, (186, 184, 168))
    s0, s1, p0, p1, eave = -0.57, 0.57, -0.47, 0.52, 0.43
    pitched(model, fr, s0, s1, p0, p1, eave, 0.67, render_coat(fr, wall), tin,
            z0=z, wall_colour=wall, over=0.05, tiles=lambda f, c: seams(
                f, c, pitch=0.075))
    for s in (s0, s1):          # the gables are sheeted
        f = along(fr, s, 0.025, 0 if s > 0 else 180)
        add_face(model, [f.world(0.006, q, h) for q, h in
                         ((-0.49, eave), (0.49, eave), (0.0, 0.665))], grey,
                 outward=f.world(-1, 0, 0), shader=sheeting(fr, grey))
    bays = [-0.46, -0.23, 0.0, 0.23, 0.46]
    for side, wall_at in (("p", p0), ("back p", p1)):
        on_wall(model, fr, side, wall_at, bays, 0.13, z, 0.2, white)
        panes(model, fr, side, wall_at, bays, 0.13, 0.2, 0.38,
              glass=SHUTTER, frame=white, t=0.03)
        on_wall(model, fr, side, wall_at, (0.0,), 0.1, z, 0.35, SHUTTER,
                0.014)
    for side, wall_at in (("s", s1), ("back s", s0)):
        on_wall(model, fr, side, wall_at, (-0.3, 0.02, 0.34), 0.23, z, 0.4,
                grey)
        panes(model, fr, side, wall_at, (-0.3, 0.34), 0.11, 0.2, 0.36,
              glass=SHUTTER, frame=(92, 90, 84))
        on_wall(model, fr, side, wall_at, (0.02,), 0.16, z, 0.37,
                shade(grey, 1.15), 0.01)
    for s, p, q, h in ((-0.16, -0.55, 0.05, 0.2), (-0.06, -0.55, 0.05, 0.2),
                       (0.02, -0.59, 0.035, 0.17)):
        add_block(model, fr, s - q, s + q, p - q * 0.8, p + q * 0.8, z, h,
                  (214, 180, 154))
    add_block(model, fr, 0.55, 0.61, -0.6, -0.54, z, 0.22, (190, 188, 180))
    # A mast with a lamp on its arm.
    limb(model, fr, [(0.6, 0.36, z), (0.6, 0.36, 0.78)], 0.035, (90, 84, 74))
    limb(model, fr, [(0.6, 0.38, 0.72), (0.6, 0.14, 0.74)], 0.02,
         (190, 188, 178))
    limb(model, fr, [(0.6, 0.22, 0.73), (0.6, 0.22, 0.62)], 0.014, STEEL)
    lathe(model, fr, 0.6, 0.22, [(0.54, 0.04, (236, 232, 206)),
                                 (0.58, 0.045, STEEL), (0.62, 0.015, STEEL)],
          n=8)


# --- Goods --------------------------------------------------------------------

def bulk(model, fr, look):
    """A cobbled yard in the corner of two brick walls: a hopper on orange
    legs over the lane of the lorries, a loader and a belt behind it."""
    blue, orange, green = (166, 206, 250), (255, 134, 62), (0, 176, 0)
    belt = (18, 112, 112)
    paved(model, fr, look, (156, 164, 144), PLOT, setts=0.045, grain=0.5,
          zones=[(-0.5, 0.42, -0.12, 0.5, (100, 100, 100))])
    wall = (210, 122, 108)
    for s0, s1, p0, p1 in ((-0.62, -0.58, -0.16, 0.62),
                           (-0.62, 0.48, 0.58, 0.62)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, 0.25, wall,
                  side_shader=masonry(fr, wall, vary=0.35, joint=0.7))
    s, p, w = 0.32, -0.44, 0.15
    for a, b in rect(-w, w, -w, w):
        add_block(model, fr, s + a - 0.03, s + a + 0.03, p + b - 0.03,
                  p + b + 0.03, 0.0, 0.5, orange,
                  side_shader=windows(fr, orange, (120, 116, 108), orange,
                                      t=0.05, z=0.05, w=0.5, h=0.5))
    for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        limb(model, fr, [(s + a * w - b * w, p + b * w + a * w, 0.47),
                         (s + a * w + b * w, p + b * w - a * w, 0.47)], 0.03,
             orange)
    ring_solid(model, fr, rect(s - 0.05, s + 0.05, p - 0.05, p + 0.05), 0.3,
               rect(s - w, s + w, p - w, p + w), 0.5, shade(blue, 0.8))
    k = w + 0.025
    add_block(model, fr, s - k, s + k, p - k, p + k, 0.5, 0.7, blue,
              side_shader=sheeting(fr, blue, pitch=0.06, depth=0.12),
              top_shader=speckle_shader(blue))
    add_block(model, fr, s - 0.12, s + 0.12, p - 0.12, p + 0.12, 0.7, 0.715,
              (84, 84, 84), top_shader=speckle_shader((84, 84, 84)))
    for t in (-0.36, 0.3):
        truck(model, fr, t, -0.42, cab=green, load="flat", length=0.46)
        ring_solid(model, fr, rect(t - 0.21, t + 0.09, -0.48, -0.36), 0.06,
                   rect(t - 0.24, t + 0.1, -0.5, -0.34), 0.15, blue,
                   top_shader=yard(fr, blue, zones=[
                       (t - 0.22, t + 0.08, -0.48, -0.36,
                        shade(blue, 0.7))]))
    limb(model, fr, [(-0.45, 0.3, 0.05), (0.42, 0.3, 0.05)], 0.05, belt)
    add_block(model, fr, 0.38, 0.5, 0.24, 0.4, 0.0, 0.1, (92, 140, 180))
    wheels(model, along(fr, 0.0, 0.45), (-0.16, 0.06), 0.07, 0.045)
    for a, b, h in ((-0.22, 0.1, 0.1), (-0.2, -0.05, 0.19),
                    (0.18, 0.26, 0.07)):
        add_block(model, fr, a, b, 0.38, 0.52, 0.02, h, YELLOW)
    limb(model, fr, [(0.08, 0.45, 0.09), (0.2, 0.45, 0.05)], 0.04, YELLOW)
    for t in (-0.3, -0.15, 0.0, 0.15):
        on_ground(model, fr, t, t + 0.08, 0.14, 0.16, YELLOW)


def on_ground(model, fr: Frame, s0, s1, p0, p1, colour, z=0.005):
    """A painted line."""
    add_face(model, [fr.world(s, p, z) for s, p in rect(s0, s1, p0, p1)],
             colour, outward=fr.world(0, 0, -1))


def big_car(model, fr: Frame, s, p, colour):
    """A saloon along `p`, half a bay long as pak128 drew them here."""
    f = along(fr, s, p, -90)
    pane, lo = (206, 232, 236), shade(colour, 0.7)
    wheels(model, f, (-0.13, 0.12), 0.09, 0.035)
    ring_solid(model, f, rect(-0.21, 0.21, -0.09, 0.09), 0.03,
               rect(-0.205, 0.205, -0.085, 0.085), 0.09, colour, side_color=lo)
    ring_solid(model, f, rect(-0.14, 0.12, -0.08, 0.08), 0.09,
               rect(-0.08, 0.04, -0.06, 0.06), 0.15, colour, side_color=pane)
    for q in (-0.06, 0.06):
        add_block(model, f, 0.2, 0.212, q - 0.02, q + 0.02, 0.055, 0.075,
                  (250, 246, 214))
        add_block(model, f, -0.212, -0.2, q - 0.02, q + 0.02, 0.055, 0.075,
                  (190, 30, 26))


def car_park(model, fr, look):
    """Six big cars inside a palisade under lamps, a hut at the gate."""
    pale = (212, 212, 212)
    paved(model, fr, look, (138, 146, 128), PLOT, setts=0.045, grain=0.5)
    for (s, p), colour in zip(
            ((s, p) for s in (-0.35, -0.02, 0.31) for p in (-0.28, 0.2)),
            ((226, 208, 144), (186, 98, 84), (40, 92, 130), (176, 62, 140),
             (200, 70, 160), (228, 236, 244))):
        big_car(model, fr, s, p, colour)
    c = 0.6
    for a, b in (((-c, -c), (c, -c)), ((c, -c), (c, -0.05)),
                 ((c, 0.33), (c, c)), ((c, c), (-c, c)), ((-c, c), (-c, -c))):
        palisade(model, fr, a, b, 0.17, pale)
    for p in (-0.05, 0.33):
        for k in range(6):
            add_block(model, fr, c - 0.014, c + 0.014, p - 0.014, p + 0.014,
                      0.035 * k, 0.035 * (k + 1),
                      ((214, 40, 36), WHITE)[k % 2])
    limb(model, fr, [(c, -0.05, 0.17), (c, 0.33, 0.17)], 0.022, WHITE)
    for t in (-0.32, 0.02, 0.34):
        for s, p, ds, dp in ((-c, t, 0.05, 0), (t - 0.08, c, 0, -0.05),
                             (t - 0.02, -c, 0, 0.05)):
            limb(model, fr, [(s, p, 0), (s, p, 0.33), (s + ds, p + dp, 0.33)],
                 0.016, pale)
            add_block(model, fr, s + ds - 0.018, s + ds + 0.018,
                      p + dp - 0.018, p + dp + 0.018, 0.3, 0.32,
                      (255, 240, 90))
    blue = (150, 186, 232)
    pitched(model, fr, 0.41, 0.57, 0.38, 0.56, 0.2, 0.27,
            sheeting(fr, blue), look.roof((140, 140, 142)), wall_colour=blue,
            over=0.015, thick=0.012)
    panes(model, fr, "p", 0.38, (0.49,), 0.1, 0.1, 0.17,
          glass=(226, 226, 252), frame=blue)


def control(model, fr, look):
    """A signal box: a brick stem with stone corners carries the wide
    glazed cabin; a garden inside hedges, a brick path past the door."""
    quoin, dark = (214, 194, 152), (64, 84, 30)
    grass, kerb = (112, 148, 56), (124, 116, 146)
    roof = look.roof((66, 64, 56))
    paved(model, fr, look, (150, 152, 138), PLOT, zones=[
        (-PLOT, 0.57, -0.61, -0.47, (172, 100, 88)),
        (-0.57, 0.52, -0.47, 0.56, kerb), (-0.55, 0.5, -0.44, 0.54, grass),
        (-0.07, 0.07, -0.47, -0.36, kerb), (0.3, 0.5, 0.25, 0.42,
                                            (70, 90, 92))])
    s0, s1, p0, p1 = -0.16, 0.16, -0.37, -0.1
    brick = masonry(fr, BRICK, vary=0.3)
    add_block(model, fr, s0, s1, p0, p1, 0.0, 0.62, BRICK, side_shader=brick)
    quoins(model, fr, rect(s0 + 0.015, s1 - 0.015, p0 + 0.015, p1 - 0.015),
           0.0, 0.6, quoin, w=0.03)
    for side, at in (("p", p0), ("back p", p1)):
        on_wall(model, fr, side, at, (0.0,), 0.2, 0.36, 0.4, WHITE)
        on_wall(model, fr, side, at, (0.0,), 0.16, 0.37, 0.39, (20, 90, 80),
                0.01)
        on_wall(model, fr, side, at, (0.0,), 0.03, 0.46, 0.55, (40, 48, 120))
    on_wall(model, fr, "p", p0, (0.0,), 0.1, 0.25, 0.34, WHITE)
    arches(model, fr, "p", p0, (0.0,), 0.12, 0.23, (112, 62, 38), BRICK)
    for side, at in (("s", s1), ("back s", s0)):
        arches(model, fr, side, at, (-0.235,), 0.15, 0.42, (132, 52, 44),
               (92, 42, 30))
    # The cabin, wider than the stem, on brackets at both ends.
    c0, c1, q0, q1, floor, sill, top = -0.45, 0.43, -0.4, -0.07, 0.6, 0.68, 0.8
    add_block(model, fr, c0, c1, q0, q1, floor, top, BRICK,
              side_shader=sheeting(fr, (170, 84, 56), pitch=0.11))
    for side, at, n, a, b in (("p", q0, 8, c0, c1), ("back p", q1, 8, c0, c1),
                              ("s", c1, 3, q0, q1), ("back s", c0, 3, q0, q1)):
        pitch = (b - a) / n
        panes(model, fr, side, at, [a + pitch * (k + 0.5) for k in range(n)],
              pitch * 0.96, sill, top - 0.02, glass=(60, 78, 150),
              frame=(96, 60, 50), t=0.022)
    for a, b in ((s0, c0 + 0.05), (s1, c1 - 0.05)):
        for p in (p0 + 0.03, p1 - 0.03):
            limb(model, fr, [(a, p, 0.42), (b, p, floor)], 0.05, BRICK)
    pitched(model, fr, c0 - 0.02, c1 + 0.02, q0 - 0.02, q1 + 0.02, top, 0.85,
            render_coat(fr, BRICK), roof, z0=top - 0.01, wall_colour=BRICK,
            over=0.035)
    stack(model, fr, -0.05, -0.12, 0.82, 0.98, w=0.035, colour=(140, 70, 46),
          pots=0)
    limb(model, fr, [(-0.12, -0.3, 0.84), (-0.12, -0.3, 1.0)], 0.018,
         (72, 40, 32))
    limb(model, fr, [(-0.4, -0.1, 0.82), (-0.4, -0.1, 0.98)], 0.012,
         (72, 40, 32))
    limb(model, fr, [(-0.44, -0.1, 0.94), (-0.36, -0.1, 0.94)], 0.012,
         (72, 40, 32))

    green = look.lawn(dark)
    for edge in ((0.49, 0.55, -0.12, 0.58), (-0.05, 0.5, 0.52, 0.58)):
        hedge(model, fr, *edge, 0.13, colour=green)
    for edge in ((-0.56, -0.2, -0.47, -0.43), (0.14, 0.53, -0.47, -0.43),
                 (0.33, 0.5, -0.14, -0.1)):
        hedge(model, fr, *edge, 0.06, colour=green)
    add_block(model, fr, 0.0, 0.42, 0.44, 0.5, 0.0, 0.07, green,
              top_shader=flowers(green, (240, 20, 10), share=0.6),
              side_shader=flowers(green, (240, 20, 10), share=0.4))
    shrub(model, fr, 0.14, 0.18, 0.12, colour=(74, 24, 84))
    leaf = (92, 130, 48)
    for s, p, h, r in ((-0.44, -0.3, 0.36, 0.15), (0.33, -0.3, 0.36, 0.15),
                       (0.4, 0.09, 0.36, 0.15)):
        broadleaf(model, fr, s, p, h, r, look, leaf)
    for s in (-0.38, 0.4):
        limb(model, fr, [(s, -0.41, 0), (s, -0.41, 0.13)], 0.014, dark)
        add_spheroid(model, fr, s, -0.41, 0.15, 0.022, (252, 244, 60),
                     rings=4, n=8)
    limb(model, fr, [(-0.23, -0.4, 0), (-0.23, -0.4, 0.09)], 0.014, dark)
    add_block(model, fr, -0.27, -0.19, -0.405, -0.395, 0.07, 0.13, YELLOW)


def tank_yard(model, fr, look):
    """The bare ground of a tank farm inside its railing."""
    paved(model, fr, look, DIRT, PLOT, discs=[(0.0, 0.0, 0.52,
                                               (124, 122, 112))])
    rails(model, fr, PLOT - 0.02, 0.11, (128, 126, 118))


def fluid(model, fr, look):
    """One wide blue tank under a shallow lid with a ladder over it."""
    blue, steel = (46, 82, 122), STEEL
    tank_yard(model, fr, look)
    r, h = 0.49, 0.37
    steel_tank(model, fr, 0.0, 0.0, r, h, blue, bands=0, n=28, ladder=False,
               roof=0.09, stain=shade(blue, 0.8))
    lathe(model, fr, 0.0, 0.0, [(h, r, blue), (h + 0.015, r * 0.98,
                                               (56, 104, 160)),
                                (h + 0.05, 0.1, (56, 104, 160)),
                                (h + 0.051, 0.0, blue)], n=28,
          side_shader=weathered((62, 112, 168), (46, 88, 136), share=0.3))
    railing(model, fr, 0.0, 0.0, r + 0.03, h - 0.06, 0.07, steel, n=28)
    for q in (-0.02, 0.02):
        limb(model, fr, [(-0.18 + q, -0.46 - q, h + 0.03),
                         (q, -0.02 - q, h + 0.075)], 0.014, steel)
        limb(model, fr, [(0.355 + q, -0.36 + q, 0.0),
                         (0.355 + q, -0.36 + q, h)], 0.012, steel)
    for k in range(9):
        t = k / 8
        s, p = -0.18 + 0.18 * t, -0.46 + 0.44 * t
        limb(model, fr, [(s - 0.02, p + 0.02, h + 0.03 + 0.045 * t),
                         (s + 0.02, p - 0.02, h + 0.03 + 0.045 * t)], 0.012,
             steel)
    railing(model, fr, 0.0, 0.02, 0.05, h + 0.05, 0.05, steel, n=8)
    booth(model, fr, 0.4, 0.59, -0.59, -0.4, 0.28)


def gas(model, fr, look):
    """Two blue spheres in steel cradles, an open shed for the pumps and
    a guard box by the gate."""
    blue, steel = (76, 122, 168), (84, 88, 88)
    tank_yard(model, fr, look)
    r, z = 0.265, 0.36
    for p in (-0.34, 0.28):
        s = -0.17
        add_spheroid(model, fr, s, p, z, r, blue, rings=12, n=24,
                     material=METAL)
        for a, b in ngon(s, p, r + 0.02, 10):
            limb(model, fr, [(a, b, 0), (a, b, z + 0.02)], 0.03, steel)
        railing(model, fr, s, p, r + 0.02, z - 0.08, 0.09, steel, n=10)
        railing(model, fr, s, p, 0.06, z + r - 0.02, 0.05, steel, n=8)
        for k in range(8):      # rungs up the sphere
            a = math.radians(20 + 9 * k)
            q, h = r * math.cos(a), z + r * math.sin(a) + 0.008
            limb(model, fr, [(s - 0.02, p - q, h), (s + 0.02, p - q, h)],
                 0.014, steel)
    limb(model, fr, [(-0.17, -0.34, 0.03), (-0.17, 0.28, 0.03)], 0.04,
         (164, 92, 62))
    # The shed, open towards the front.
    grey, (s0, s1, p0, p1) = (128, 126, 120), (0.15, 0.55, 0.13, 0.55)
    for box in ((s1 - 0.02, s1, p0, p1), (s0, s1, p1 - 0.02, p1),
                (s0, s0 + 0.03, p0, p0 + 0.06)):
        add_block(model, fr, *box, 0.0, 0.27, grey,
                  side_shader=render_coat(fr, grey, stain=0.25))
    add_block(model, fr, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01, 0.27,
              0.3, grey, top_shader=felt(fr, look.roof((128, 124, 114)),
                                         patch=0.12))
    panes(model, fr, "s", s1, (0.28,), 0.1, 0.17, 0.22, glass=(40, 42, 42),
          frame=grey)
    for s, p in ((0.26, 0.3), (0.38, 0.3)):
        add_frustum(model, fr, s, p, 0.05, 0.05, 0.0, 0.14, (72, 72, 70),
                    n=10)
    booth(model, fr, 0.38, 0.56, -0.55, -0.36, 0.28)
    for s, p in ((0.08, -0.52), (0.2, -0.54), (0.1, -0.42), (0.22, -0.43)):
        add_frustum(model, fr, s, p, 0.05, 0.05, 0.0, 0.1, (104, 104, 98),
                    n=10)
    limb(model, fr, [(0.5, -0.36, 0.12), (0.5, 0.02, 0.12)], 0.018, WHITE)


def goods(model, fr, look):
    """Two rows of old board sheds, each of two houses end to end; the
    right one has a loading verandah down its side."""
    board, tin = (146, 145, 136), look.roof((134, 133, 126))
    paved(model, fr, look, DIRT, PLOT)
    coat = sheeting(fr, board, pitch=0.06, rust=(96, 92, 84))
    for s0, s1 in ((-0.6, -0.19), (0.02, 0.43)):
        for p0, p1, up in ((-0.59, 0.0, 0.0), (0.0, 0.59, 0.01)):
            gabled(model, fr, s0, s1, p0, p1, 0.26 + up, 0.35 + up, board, tin,
                   ridge_on="p", coat=coat, over=0.02,
                   tiles=lambda f, c: roofing(f, c, course=0.045, tab=0.045,
                                              vary=0.4))
            mid, end = (s0 + s1) / 2, (p0 + p1) / 2
            for s, p, h in ((mid - 0.08, end + 0.22, 0.4),
                            (mid + 0.12, end + 0.15, 0.4),
                            (mid + 0.1, end - 0.15, 0.36)):
                add_block(model, fr, s - 0.016, s + 0.016, p - 0.016,
                          p + 0.016, 0.3, h + up, (100, 100, 94))
            on_wall(model, fr, "s", s1, (end,), 0.16, 0.0, 0.2, (60, 58, 52))
        for side, wall in (("p", -0.59), ("back p", 0.59)):
            on_wall(model, fr, side, wall, (s0 + 0.14,), 0.09, 0.0, 0.17,
                    (98, 98, 90))
    # The verandah: a lean-to on posts over a low dock.
    for p0, p1, up in ((-0.59, 0.0, 0.0), (0.0, 0.59, 0.01)):
        ring_solid(model, fr, rect(0.42, 0.6, p0, p1), 0.21 + up,
                   rect(0.42, 0.42001, p0, p1), 0.3 + up, tin,
                   side_shader=roofing(along(fr, 0.42, 0, 90), tin,
                                       course=0.045, tab=0.045, vary=0.4))
        for k in range(4):
            p = p0 + 0.02 + (p1 - p0 - 0.04) * k / 3
            limb(model, fr, [(0.585, p, 0), (0.585, p, 0.22 + up)], 0.016,
                 (80, 80, 76))
    add_block(model, fr, 0.43, 0.53, -0.4, 0.56, 0.0, 0.05, (112, 106, 92))
    for p, c in ((-0.3, LAWN), (0.05, LAWN), (0.2, LAWN), (0.45, LAWN)):
        add_block(model, fr, 0.45, 0.51, p - 0.05, p + 0.05, 0.05, 0.1, c)
    for s, p in ((0.5, -0.54), (0.5, -0.46), (0.55, 0.02), (0.5, 0.36)):
        add_frustum(model, fr, s, p, 0.035, 0.035, 0.0, 0.11, (92, 90, 84),
                    n=9)


def modern_warehouse(model, fr, look):
    """A white store with two blue bands on a concrete platform: a pair
    of roller doors at either end, machines on the flat roof."""
    wall, blue, door = (232, 228, 222), (120, 158, 204), (70, 120, 164)
    dark, z = (54, 52, 50), 0.09
    slab(model, fr, look, rect(-PLOT, PLOT, -PLOT, PLOT), z, (186, 184, 176))
    w, top = 0.57, 0.64
    add_block(model, fr, -w, w, -w, w, z, 0.59, wall,
              side_shader=render_coat(fr, wall),
              top_shader=felt(fr, look.roof((186, 182, 176))))
    t = 0.03
    for box in ((-w, w, -w, t - w), (-w, w, w - t, w), (-w, t - w, -w, w),
                (w - t, w, -w, w)):
        add_block(model, fr, *box, 0.585, top, blue)
    add_block(model, fr, -w - 0.006, w + 0.006, -w - 0.006, w + 0.006, 0.34,
              0.385, blue, top_shader=speckle_shader(blue))
    for side, at in (("p", -w), ("back p", w)):
        panes(model, fr, side, at, (-0.24, 0.24), 0.34, z, 0.3, glass=door,
              frame=dark)
        for q in (0.12, 0.16, 0.2, 0.24):
            on_wall(model, fr, side, at, (-0.24, 0.24), 0.3, q, q + 0.012,
                    shade(door, 0.75), 0.015)
        panes(model, fr, side, at, (-0.22, 0.23), 0.08, 0.44, 0.54,
              frame=dark, glass=(110, 108, 104))
    for side, at, turn in (("s", w, 1), ("back s", -w, -1)):
        panes(model, fr, side, at, (-0.27, 0.0, 0.27), 0.09, 0.44, 0.54,
              frame=dark, glass=(110, 108, 104))
        panes(model, fr, side, at, (-0.27 * turn,), 0.09, 0.19, 0.29,
              frame=dark, glass=(110, 108, 104))
        on_wall(model, fr, side, at, (0.13 * turn,), 0.12, z, 0.31, dark)
        panes(model, fr, side, at, (0.38 * turn,), 0.13, 0.19, 0.29,
              frame=dark, glass=door)
    for s, p in ((-0.28, -0.02), (-0.27, 0.27)):
        add_block(model, fr, s - 0.11, s + 0.11, p - 0.06, p + 0.06, 0.6,
                  0.68, (244, 244, 242))
        on_wall(model, fr, "s", s + 0.11, (p,), 0.06, 0.63, 0.67,
                (60, 110, 160))
    for s in (0.0, 0.2, 0.4):
        for q in (-0.05, 0.05):
            limb(model, fr, [(s + q, 0.36, 0.59), (s + q, 0.36, 0.68)],
                 0.014, SLATE)
        add_face(model, [fr.world(s + a, 0.3 + b, h) for a, b, h in
                         ((-0.075, -0.075, 0.61), (0.075, -0.075, 0.61),
                          (0.075, 0.075, 0.7), (-0.075, 0.075, 0.7))],
                 (44, 52, 56), outward=fr.world(s, 0.3, 0.5))
        add_face(model, [fr.world(s + a, 0.301 + b, h) for a, b, h in
                         ((-0.075, -0.075, 0.61), (0.075, -0.075, 0.61),
                          (0.075, 0.075, 0.7), (-0.075, 0.075, 0.7))],
                 (92, 96, 98), outward=fr.world(s, 0.3, 0.8))
    add_block(model, fr, 0.14, 0.42, -0.38, -0.14, 0.59, 0.594,
              look.roof((132, 114, 102)))
    s, p = -0.2, -0.3
    add_frustum(model, fr, s, p, 0.09, 0.03, 0.59, 0.64, blue, n=4)
    limb(model, fr, [(s, p, 0.64), (s, p, 0.84)], 0.03, (48, 46, 46))
    add_spheroid(model, fr, s, p, 0.86, 0.022, (250, 40, 32), rings=4, n=8)


# --- High platforms -----------------------------------------------------------

def hexagon(fr: Frame):
    """The tile's own outline in `fr`: a platform joins the next one."""
    return [fr.local(x, y) for x, y in HEX_CORNER_XY]


PLATFORM = (188, 188, 188)


def plain_platform(model, fr, look):
    slab(model, fr, look, hexagon(fr), 0.03, PLATFORM)


def ramp_platform(model, fr, look):
    """A high platform with a ramp cut into the front, an office beside
    it and a floodlight mast in the far corner."""
    z, w, back = 0.09, 0.3, 0.36
    edge, side = math.sqrt(3) / 2, 1 - back / math.sqrt(3)
    f = along(fr, 0.0, 0.0, -90)        # `s` out over the ramp
    slab(model, f, look, [(back, -side), (back, side), (0, 1), (-edge, 0.5),
                          (-edge, -0.5), (0, -1)], z, PLATFORM)
    for q in (-1, 1):
        slab(model, f, look, [(back, q * w), (edge, q * w), (edge, q * 0.5),
                              (back, q * side)], z, PLATFORM)
        for k in range(12):
            a = back + (edge - back) * k / 12
            add_block(model, f, a, a + (edge - back) / 12,
                      q * w + min(q, 0) * 0.02, q * w + max(q, 0) * 0.02, z,
                      z + 0.004, (YELLOW, SLATE)[k % 2])
    top = look.lawn(PLATFORM)
    add_face(model, [f.world(back, -w, z), f.world(back, w, z),
                     f.world(edge, w, 0.002), f.world(edge, -w, 0.002)], top,
             outward=f.world(0, 0, -1), shader=yard(f, top, blotch=0.12,
                                                    grain=0.08))
    white = (240, 240, 236)
    gabled(model, fr, 0.34, 0.64, -0.6, -0.12, 0.29, 0.36, white,
           look.roof((142, 138, 138)), ridge_on="p", z0=z, over=0.015)
    for side, wall in (("back s", 0.34), ("s", 0.64)):
        panes(model, fr, side, wall, (-0.5, -0.4, -0.3, -0.2), 0.07, 0.17,
              0.25, glass=(76, 76, 76), frame=white)
    panes(model, fr, "p", -0.6, (0.44, 0.54), 0.07, 0.17, 0.25,
          glass=(76, 76, 76), frame=white)
    on_wall(model, fr, "back p", -0.12, (0.43,), 0.08, z, 0.24, (126, 98, 84))
    s, p, blue = -0.47, 0.47, (140, 176, 220)
    for k in range(6):
        add_block(model, fr, s - 0.018, s + 0.018, p - 0.018, p + 0.018,
                  z + 0.035 * k, z + 0.035 * (k + 1), (YELLOW, SLATE)[k % 2])
    limb(model, fr, [(s, p, 0.3), (s, p, 1.32)], 0.036, (142, 136, 142))
    for q in (0.03, 0.065):
        limb(model, fr, [(s + q, p + q, 0.32), (s + q, p + q, 1.32)], 0.012,
             blue)
    for k in range(17):
        h = 0.34 + 0.06 * k
        limb(model, fr, [(s + 0.03, p + 0.03, h), (s + 0.065, p + 0.065, h)],
             0.012, blue)
    railing(model, fr, s, p, 0.1, 1.3, 0.06, blue, n=8)
    for k in range(6):
        g = along(fr, s, p, 60 * k + 15)
        limb(model, g, [(0.1, 0, 1.32), (0.13, 0, 1.4)], 0.03, blue)
        add_block(model, g, 0.12, 0.14, -0.03, 0.03, 1.36, 1.42,
                  (236, 236, 252))


BUILDINGS = {
    "Almuthof_StationBlg": almuthof,
    "Avila_Big_StationBlg": avila(3, 1.28),
    "Avila_Small_StationBlg": avila(2, 0.9),
    "Avila_Warehouse_StationBlg": avila_warehouse,
    "Bulk_StationBlg": bulk,
    "Car_StationBlg": car_park,
    "Control_StationBlg": control,
    "Fluid_StationBlg": fluid,
    "Gas_StationBlg": gas,
    "Goods_StationBlg": goods,
    "ModernPostOffice": modern_post_office,
    "Modern_Warehouse": modern_warehouse,
    "PostOffice": post_office,
    "plain_tile_high": plain_platform,
    "ramp_tile_high": ramp_platform,
}
