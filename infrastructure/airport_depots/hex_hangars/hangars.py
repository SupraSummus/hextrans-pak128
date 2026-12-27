"""The hangars pak128 drew, a function each: a hall as deep as the plot,
open at `-p`, its ridge along `p`.  Walls and paint are those of the
airport of the same year.
"""
from __future__ import annotations

from infrastructure.airport_buildings_towers.hex_airport.era_1930 import (
    BROWN, GREEN)
from infrastructure.airport_buildings_towers.hex_airport.era_1950 import (
    STONE, chequer, speckled)
from infrastructure.airport_buildings_towers.hex_airport.era_1990 import (
    CREAM, NAVY, slabs, wash)
from infrastructure.airport_buildings_towers.hex_airport.parts import (
    BLACK, GREY, H, SLATE, pane, windows)
from infrastructure.depots_rail_road_tram.hex_depots.shell import (
    BACK, EXIT, LEFT, RIGHT, shade_floor, side, wall)
from tools.threed.building_kit import vault
from tools.threed.laid import gravel
from tools.threed.panes import SomeLit
from tools.threed.plot import box, edges, limb, on_wall, plate, slab
from tools.threed.props import rect
from tools.threed.solids import Frame, add_block, add_face, add_roof
from tools.threed.special_colours import WINDOW
from tools.threed.textures import seams, sheeting, tin, weathered

SIDES = ("s", "back s")
SKY = (82, 122, 164)
SOME = SomeLit(0.55, (80, 94, 104))


def house(model, fr: Frame, h, top, gable, colour, paint, *, door,
          inside=(60, 56, 52)):
    """Four walls `h` from the middle: the long ones `top` high, those at
    the ends up to the line `gable`, with a `door` in the one at `-p`."""
    for which in (EXIT, RIGHT, BACK, LEFT):
        f, end = side(fr, which), which in (EXIT, BACK)
        wall(model, f, -h, h, -h, gable if end else top, colour,
             door=door if which == EXIT else None, inside=inside,
             top_shader=paint(f))
    shade_floor(model, fr, -h + 0.03, h - 0.03, -h, h - 0.03, 0.2)


def roof(model, fr: Frame, line, p0, p1, t, colour, paint=None):
    """A roof over the cross-section `line`, `(s, z)` from eave to eave."""
    f = side(fr, LEFT)              # its `p` is the `s` of `fr`
    for (a, y0), (b, y1) in zip(line, line[1:]):
        add_roof(model, f, -p1, -p0, a, b, y0, y1, t, colour,
                 shader=paint and paint(f))


def benches(model, fr: Frame, s, colour, *, h=0.045, w=0.14):
    """A raised walk along both walls, `s` from the middle."""
    for a, b in ((-s, w - s), (s - w, s)):
        add_block(model, fr, a, b, -0.56, 0.5, 0.0, h, colour)


def level(z, h):
    return [(-h, z), (h, z)]


def kerb(model, fr: Frame, h, colour):
    """Paving round a house up to the edge of the plot."""
    e = 0.62
    for q in ((-e, e, -e, -h), (-e, e, h, e), (-e, -h, -h, h), (h, e, -h, h)):
        slab(model, fr, q, colour)


def hangar_1920(model, fr: Frame):
    """Weathered boards over a long window of odd panes, under a roof of
    pale planks."""
    h, eave, ridge, low = 0.58, 0.35, 0.6, 0.21
    kerb(model, fr, h - 0.02, (150, 148, 142))
    old = (112, 104, 84)
    house(model, fr, h, eave, [(-h, eave), (0, ridge), (h, eave)], old,
          lambda f: weathered(old, (66, 58, 44), size=0.09),
          door=level(low, h - 0.07))
    for wall_at, name in ((h, "s"), (-h, "back s")):
        on_wall(model, fr, name, wall_at, (0.0,), 1.15, 0.0, low,
                (54, 54, 34))
        on_wall(model, fr, name, wall_at, (-0.41,), 0.3, low - 0.02,
                low + 0.03, (40, 70, 34), 0.012)
        pane(model, fr, name, wall_at, -0.41, 0.09, 0.01, 0.15, (150, 148, 142))
        for k in range(27):
            t, tall = -0.21 + 0.029 * k, (0.09, 0.13, 0.07, 0.15, 0.11)[k % 5]
            z = 0.015 + (0.02, 0.0, 0.035, 0.01)[k * 7 % 4]
            on_wall(model, fr, name, wall_at, (t,), 0.027, z, z + tall,
                    ((226, 222, 92), (150, 148, 68), (190, 188, 90),
                     (104, 108, 66))[k * 5 % 4], 0.01)
    for t in (-0.55, 0.55):
        for wall_at, name in ((-h, "p"), (h, "back p")):
            on_wall(model, fr, name, wall_at, (t,), 0.035, 0.0, low,
                    (170, 132, 88))
    on_wall(model, fr, "back p", h, (0.0,), 1.06, 0.0, low, (104, 98, 92))
    pane(model, fr, "back p", h, 0.0, 0.25, 0.01, 0.18, (214, 210, 206))
    for t in (-0.2, 0.2):
        on_wall(model, fr, "back p", h, (t,), 0.1, 0.01, 0.19, (214, 178, 60),
                0.01)
        for q in (t - 0.024, t + 0.024):
            pane(model, fr, "back p", h, q, 0.03, 0.03, 0.17, WINDOW, 0.014)
    for t in (-0.38, 0.38):
        pane(model, fr, "back p", h, t, 0.1, 0.02, 0.13, (150, 148, 142))
    e = 0.61
    slope = (ridge - eave) / h
    line = [(-e, eave - (e - h) * slope), (0.0, ridge),
            (e, eave - (e - h) * slope)]
    border, planks = (226, 186, 158), (232, 208, 154)
    roof(model, fr, line, -e, e, 0.018, border)
    for sign in (-1, 1):
        a, b = sign * (e - 0.1), sign * 0.05
        q = [(a, -e + 0.1), (a, e - 0.1), (b, e - 0.1), (b, 0.1 - e)]
        add_face(model, [fr.world(s, p, ridge - abs(s) * slope + 0.024)
                         for s, p in q], planks, outward=fr.world(0, 0, 0),
                 shader=weathered(planks, (196, 160, 98), size=0.1))


def hangar_1930(model, fr: Frame):
    """Brown boards, green gables and window frames, a long lantern on a
    sheet roof."""
    eave, ridge = 0.58, 0.745
    house(model, fr, H, eave, [(-H, eave), (0, ridge), (H, eave)], BROWN,
          lambda f: sheeting(f, BROWN, pitch=0.045, depth=0.25),
          door=level(eave - 0.005, H - 0.03), inside=(84, 42, 24))
    benches(model, fr, H - 0.03, (92, 90, 98))
    for (s0, p0), (s1, p1) in list(edges(rect(-H, H, -H, H)))[1:]:
        e = 0.006
        add_block(model, fr, min(s0, s1) - e, max(s0, s1) + e,
                  min(p0, p1) - e, max(p0, p1) + e, 0.0, 0.03, GREEN)
    for name in ("p", "back p"):
        plate(model, fr, name, -H if name == "p" else H,
              [(-H, eave), (H, eave), (0.0, ridge)], GREEN)
    for name, at in zip(SIDES, (H, -H)):
        windows(model, fr, name, at, (-0.41, -0.14, 0.12, 0.39), 0.17, 0.41,
                0.525, GREEN, SOME)
    windows(model, fr, "back p", H, (-0.39, 0.39), 0.18, 0.41, 0.525, GREEN,
            SLATE)
    on_wall(model, fr, "back p", H, (0.0,), 0.42, 0.04, 0.24, (66, 58, 44))
    sheet = (146, 142, 148)

    def ribs(f):
        return seams(f, sheet, pitch=0.04, across=True)
    e = 0.64
    low = eave - (e - H) * (ridge - eave) / H
    roof(model, fr, [(-e, low), (0.0, ridge), (e, low)], -e, e, 0.02, sheet,
         ribs)
    w, z = 0.165, 0.8
    add_block(model, fr, -w, w, -0.42, 0.38, 0.68, z, BROWN)
    for p, out in ((-0.42, -1), (0.38, 1)):
        add_face(model, [fr.world(-w, p, z), fr.world(w, p, z),
                         fr.world(0, p, 0.855)], BROWN,
                 outward=fr.world(0, p - out, z))
    roof(model, fr, [(-w - 0.01, z), (0.0, 0.855), (w + 0.01, z)], -0.43,
         0.39, 0.014, sheet, ribs)


def hangar_1940(model, fr: Frame):
    """A round hut of rusty corrugated iron, open at both ends."""
    w, rise = 0.515, 0.605
    concrete, iron = (184, 174, 168), (160, 164, 160)
    kerb(model, fr, w - 0.02, concrete)
    line = vault(w, 0.0, rise, n=14)
    roof(model, fr, line, -0.6, 0.61, 0.012, iron,
         lambda f: tin(f, iron, (104, 90, 72), pitch=0.06, share=0.45))
    dark = (70, 72, 70)
    lining = [(s * 0.965, z * 0.965) for s, z in line]
    for (a, y0), (b, y1) in zip(lining, lining[1:]):
        add_face(model, [fr.world(a, -0.6, y0), fr.world(b, -0.6, y1),
                         fr.world(b, 0.61, y1), fr.world(a, 0.61, y0)], dark,
                 outward=fr.world((a + b), 0.0, (y0 + y1)),
                 shader=seams(side(fr, LEFT), dark, pitch=0.05))
    for p in (0.27, 0.29):          # the wall across it, seen from both ends
        for (a, y0), (b, y1) in zip(lining[:-1], lining[1:]):
            add_face(model, [fr.world(a, p, 0.0), fr.world(b, p, 0.0),
                             fr.world(b, p, y1), fr.world(a, p, y0)],
                     (44, 46, 44), outward=fr.world(0, 0.56 - p, 0.1))
    slab(model, fr, (-w, w, 0.29, 0.61), concrete)
    shade_floor(model, fr, -w + 0.02, w - 0.02, -0.55, 0.27, 0.0)
    benches(model, fr, w - 0.02, (164, 160, 168), h=0.04)


def hangar_1950(model, fr: Frame):
    """Speckled stone under a course of blocks, a glazed vault on the
    flat roof."""
    top, low = 0.6, 0.53
    house(model, fr, H, low, level(low, H), STONE, speckled,
          door=level(low - 0.005, H - 0.03), inside=(150, 146, 118))
    benches(model, fr, H - 0.03, (130, 126, 156))
    paint, e = chequer(fr), 0.02
    for (s0, p0), (s1, p1) in edges(rect(-H, H, -H, H)):
        q = (min(s0, s1), max(s0, s1), min(p0, p1), max(p0, p1))
        add_block(model, fr, q[0] - e, q[1] + e, q[2] - e, q[3] + e, low, top,
                  BLACK, side_shader=paint)
        limb(model, fr, [(s0, p0, top), (s1, p1, top)], 0.02, (226, 226, 226))
    grey = (124, 120, 144)
    add_face(model, [fr.world(s, p, low + 0.03) for s, p in
                     rect(-H, H, -H, H)], grey, outward=fr.world(0, 0, 0),
             shader=gravel(fr, grey))
    for name, at in zip(SIDES, (H, -H)):
        windows(model, fr, name, at, (-0.4, -0.11, 0.18, 0.46), 0.175, 0.39,
                0.495, (62, 62, 66), SOME, rim=0.012)
    glazed_vault(model, fr, low + 0.03)


def glazed_vault(model, fr: Frame, z):
    """Sheet and strips of green glass by turns, the ridge along `s`."""
    s0, s1, sheet = -0.29, 0.41, (134, 132, 116)
    green, light = (18, 116, 18), (20, 186, 20)
    # From the eave to the ridge: how far out, how high, and what covers
    # the step up to the next.
    line = [(0.285, z, green), (0.28, z + 0.06, sheet),
            (0.18, z + 0.11, light), (0.17, z + 0.14, sheet),
            (0.0, z + 0.18, sheet)]
    for sign in (-1, 1):
        for (p, a, colour), (q, b, _) in zip(line, line[1:]):
            add_face(model, [fr.world(s0, sign * p, a),
                             fr.world(s1, sign * p, a),
                             fr.world(s1, sign * q, b),
                             fr.world(s0, sign * q, b)], colour,
                     outward=fr.world(0, 0, 0))
    for s, colour in ((s0, (128, 128, 128)), (s1, (96, 96, 98))):
        for (p, a, _), (q, b, _) in zip(line, line[1:]):
            add_face(model, [fr.world(s, -p, a), fr.world(s, p, a),
                             fr.world(s, q, b), fr.world(s, -q, b)], colour,
                     outward=fr.world(0, 0, a))


def hangar_1990(model, fr: Frame):
    """Cream walls and a blue vault with two rows of rooflights, orange
    louvres over the way in."""
    eave, rise = 0.575, 0.255
    line = vault(H, eave, rise, n=12)
    house(model, fr, H, eave, line, CREAM, lambda f: wash(f, CREAM),
          door=level(eave - 0.02, H - 0.025), inside=(110, 100, 86))
    benches(model, fr, H - 0.03, (196, 192, 204), w=0.1)
    for name, at in (("p", -H), ("back p", H)):
        for (a, y0), (b, y1) in zip(line, line[1:]):
            plate(model, fr, name, at, [(a, eave - 0.02), (b, eave - 0.02),
                                        (b, y1), (a, y0)], NAVY)
    for name, at in zip(SIDES, (H, -H)):
        on_wall(model, fr, name, at, (0.0,), 2 * H, eave - 0.03, eave + 0.02,
                NAVY, 0.012)
    plate(model, fr, "p", -H, box(-0.2, 0.2, eave - 0.005, eave + 0.185),
          (176, 92, 32), off=0.012)
    for k in range(5):
        z = eave + 0.004 + 0.036 * k
        on_wall(model, fr, "p", -H, [-0.17 + 0.068 * j + 0.034 * (k % 2)
                                     for j in range(6 - k % 2)], 0.034, z,
                z + 0.026, (250, 226, 200), 0.016)
    e = 0.64
    over = [(s * e / H, z) for s, z in line]
    roof(model, fr, over, -e, e, 0.018, SKY,
         lambda f: slabs(f, SKY))
    f = side(fr, LEFT)
    for sign in (-1, 1):
        for k in range(6):
            p = -0.5 + 0.2 * k
            a, b = 0.19, 0.29
            za, zb = (eave + 0.026 + rise * (1 - (q / e) ** 2) ** 0.5
                      for q in (a, b))
            for m, tint, up in ((0.018, (30, 62, 122), 0.004),
                                (0.0, (206, 200, 206), 0.01)):
                add_roof(model, f, -p - 0.03 - m, -p + 0.03 + m,
                         sign * (a - m), sign * (b + m),
                         za + m * 0.15 + up, zb - m * 0.35 + up, 0.006, tint)
    for t in (-0.385, 0.385):
        on_wall(model, fr, "back p", H, (t,), 0.29, 0.0, 0.205, (208, 122, 38))
        on_wall(model, fr, "back p", H, (t - 0.07, t + 0.07), 0.115, 0.02,
                0.185, (244, 176, 74), 0.01)
    windows(model, fr, "back p", H, (-0.065, 0.065), 0.13, 0.03, 0.225, NAVY,
            GREY, rim=0.012)
