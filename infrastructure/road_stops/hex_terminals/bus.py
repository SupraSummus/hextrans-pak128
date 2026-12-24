"""The bus terminus: an apron between two platforms under one glass roof,
its front cut back to a wide mouth over the exit.

A bus drives up to the edge of the tile, so the apron and the platforms
go that far on a hex; the roof and what stands under it do not."""
from __future__ import annotations

import numpy as np

from tools.threed.plot import (
    APOTHEM, HEX_RING, PLOT, in_hex, limb, on_wall)
from tools.threed.props import rect
from tools.threed.solids import Frame, add_block, add_face, add_prism
from tools.threed.special_colours import PLAYER
from tools.threed.textures import _cells, yard

OWNER = PLAYER[0]
IRON, KERB, EDGE = (40, 40, 42), (148, 148, 148), (255, 204, 0)
WOOD, SEAT = (120, 80, 18), (112, 52, 50)
BEIGE, PANE = (200, 184, 170), (232, 232, 255)
IN, STEP = 0.37, 0.045          # the kerbs, the platforms
CURB = 0.07                     # the strip along the back
# The roof across the way, and how far to the exit it reaches there.
ROOF = [(-PLOT, 0.455, -PLOT), (-0.28, 0.595, -0.3), (0.0, 0.612, -0.3),
        (0.28, 0.595, -0.3), (PLOT, 0.455, -PLOT)]


def setts(fr: Frame):
    """Cobbles about a pixel wide, some light, some green."""
    tones = np.array([(88, 93, 71), (108, 117, 97), (130, 138, 119),
                      (157, 167, 148), (194, 203, 188)], float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        n = _cells(s / 0.0155, p / 0.0155)
        return tones[(n * 4.99).astype(int)], np.ones(len(wx), bool)
    return shader


def dotted(colour, *, rows=True, run=1):
    """Glass as pak128 draws it, every other pixel, or every other
    column of a wall; in its later roofs in dashes `run` pixels high."""
    base = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        k = np.floor(sx) + (np.floor(sy / run) if rows else 0)
        return np.repeat(base[None], len(wx), 0), k.astype(int) % 2 == 0
    shader.pane = True          # that snow closes
    return shader


def terminus(floor, house, roof, fr: Frame, ring):
    apron(floor, fr, ring is HEX_RING)
    for p in (-0.46, -0.25, 0.17, 0.38):
        seat(house, fr, -0.52, p, 1)
    for p in (-0.34, -0.1):
        seat(house, fr, 0.52, p, -1)
    mailbox(house, fr, -0.52, -0.04)
    kiosk(house, fr)
    for s in (-0.595, 0.595):
        for p in (-0.57, 0.585):
            add_block(house, fr, s - 0.018, s + 0.018, p - 0.018, p + 0.018,
                      0.0, 0.44, OWNER[5])
    sign(house, fr)
    glass(roof, fr)


def apron(model, fr: Frame, to_hex):
    """The ground; on a hex it is cut from a rectangle past the tile."""
    out, end = (1.1, APOTHEM) if to_hex else (PLOT, PLOT)

    def area(s0, s1, p0, p1):
        poly = rect(s0, s1, p0, p1)
        return in_hex(fr, poly) if to_hex else poly
    tar = (76, 80, 82)
    add_prism(model, fr, area(-out, out, -end, end), 0.0, 0.004, tar,
              top_shader=yard(fr, tar, blotch=0.12, grain=0.1, zones=[
                  (-IN, IN, -end, -end + 0.022, EDGE)]))
    cobbles = setts(fr)
    e = 0.025                       # the kerbs' width
    for s0, s1, p0, p1 in ((-out, -IN, -end, end), (IN, out, -end, end),
                           (-IN, IN, end - CURB, end)):
        add_prism(model, fr, area(s0, s1, p0, p1), 0.0, STEP, KERB,
                  side_color=IRON)
        poly = area(s0 + e, s1 - e, p0 + e, p1 - e)
        for k in range(1, len(poly) - 1):
            add_face(model, [fr.world(*q, STEP + 0.002) for q in
                             (poly[0], poly[k], poly[k + 1])], KERB,
                     outward=fr.world(0, 0, -1), shader=cobbles)


def seat(model, fr: Frame, s, p, way):
    """A bench facing `way` along `s`."""
    a, b = p - 0.085, p + 0.085
    z = STEP
    add_block(model, fr, *sorted((s - way * 0.03, s + way * 0.035)), a, b,
              z + 0.03, z + 0.045, SEAT)
    add_block(model, fr, *sorted((s - way * 0.045, s - way * 0.03)), a, b,
              z + 0.045, z + 0.1, WOOD)
    for q in (a + 0.02, b - 0.02):
        add_block(model, fr, s - 0.025, s + 0.025, q - 0.007, q + 0.007, z,
                  z + 0.03, IRON)


def mailbox(model, fr: Frame, s, p):
    """The owner's round-topped box, its slot to the bus."""
    z = STEP
    add_block(model, fr, s - 0.045, s + 0.045, p - 0.045, p + 0.045, z,
              z + 0.15, OWNER[4])
    add_block(model, fr, s - 0.032, s + 0.032, p - 0.032, p + 0.032, z + 0.15,
              z + 0.172, OWNER[5])
    on_wall(model, fr, "s", s + 0.045, (p,), 0.04, z + 0.1, z + 0.12, IRON)


def kiosk(model, fr: Frame):
    """The glazed waiting room, framed in beige, seats inside."""
    s0, s1, p0, p1, z, top = 0.375, 0.6, 0.06, 0.6, STEP, 0.285
    for s in (s0, s1):
        for p in (p0, p1):
            add_block(model, fr, s - 0.013, s + 0.013, p - 0.013, p + 0.013,
                      z, top, BEIGE)
    for h in (z + 0.012, top):
        for a, b in (((s0, p0), (s1, p0)), ((s1, p0), (s1, p1)),
                     ((s1, p1), (s0, p1)), ((s0, p1), (s0, p0))):
            limb(model, fr, [(*a, h), (*b, h)], 0.026, BEIGE)
    inside = fr.world((s0 + s1) / 2, (p0 + p1) / 2, 0.15)
    pane = dotted(PANE, rows=False)
    for a, b in (((s0, p0), (s1, p0)), ((s1, p0), (s1, p1)),
                 ((s1, p1), (s0, p1)), ((s0, p1), (s0, p0))):
        for lo, hi, colour, shader in ((z, 0.095, PANE, pane),
                                       (0.095, 0.12, OWNER[3], None),
                                       (0.12, top, PANE, pane)):
            add_face(model, [fr.world(*a, lo), fr.world(*b, lo),
                             fr.world(*b, hi), fr.world(*a, hi)], colour,
                     outward=inside, shader=shader)
    add_face(model, [fr.world(s, p, top + 0.004) for s, p in
                     ((s0, p0), (s1, p0), (s1, p1), (s0, p1))], PANE,
             outward=inside, shader=dotted(PANE))
    add_block(model, fr, s1 - 0.09, s1 - 0.03, p0 + 0.05, p1 - 0.05, z,
              z + 0.09, WOOD, side_color=SEAT)


def sign(model, fr: Frame):
    """The owner's sign on the post at the exit, a bus in white."""
    s1, p, z0, z1 = 0.577, -0.57, 0.27, 0.36
    add_block(model, fr, s1 - 0.13, s1, p - 0.008, p + 0.008, z0, z1, OWNER[2])
    for side, wall in (("p", p - 0.008), ("back p", p + 0.008)):
        for ds, dz in ((-0.095, 0.06), (-0.07, 0.035), (-0.05, 0.06),
                       (-0.028, 0.035)):
            on_wall(model, fr, side, wall, (s1 + ds,), 0.024, z0 + dz - 0.01,
                    z0 + dz + 0.012, (240, 240, 244))


def glass(model, fr: Frame):
    clear = dotted((226, 228, 228))
    steel, edge = OWNER[6], OWNER[3]
    under = fr.world(0, 0, 0)

    def rib(a, b, w=0.012, colour=steel):
        limb(model, fr, [a, b], w, colour)

    def at(k, p):
        s, z, front = ROOF[k]
        return s, max(p, front), z
    for k in range(4):
        line = [at(k, -PLOT), at(k + 1, -PLOT), at(k + 1, PLOT), at(k, PLOT)]
        add_face(model, [fr.world(*q) for q in line], (226, 228, 228),
                 outward=under, shader=clear)
        rib(line[0], line[1], 0.024, edge)
        rib(line[2], line[3], 0.02, edge)
        rib(at(k, 0.15), at(k + 1, 0.15), 0.02, edge)
        for p in (-0.08, 0.38):
            rib(at(k, p), at(k + 1, p))
        a, b = line[0], line[1]     # purlins, half way up a pane
        c, d = line[3], line[2]
        mid = [tuple((u + v) / 2 for u, v in zip(q, r))
               for q, r in ((a, b), (c, d))]
        rib(*mid)
    for k in (1, 3):
        rib(at(k, -PLOT), at(k, PLOT), 0.014)
    for k in (0, 4):                # the gutters
        rib(at(k, -PLOT), at(k, PLOT), 0.034, OWNER[4])
