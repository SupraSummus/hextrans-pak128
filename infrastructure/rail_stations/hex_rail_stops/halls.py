"""The three halls over the track: the wooden roof on arches of glass, the
glass one of today and the closed shed of 1936's depot."""
from __future__ import annotations

import numpy as np

from infrastructure.depots_rail_road_tram.hex_depots.shell import (
    BACK, EXIT, side)
from infrastructure.depots_rail_road_tram.hex_through_depots.train_1936 import (
    TIMBER, cover, roof_z)
from infrastructure.road_stops.hex_terminals.bus import dotted
from tools.threed.plot import PLOT, Look, limb, plate
from tools.threed.props import along
from tools.threed.render import Material
from tools.threed.solids import Frame, add_block, add_face, add_frustum
from tools.threed.textures import _all, _cells, _z, cloud
from tools.threed.through_stop import Reach, spaced

from .parts import (
    OWNER, PALE, SIGN, Z, fenced_stairs, lamp, platforms, roof_over_way, seat,
    signpost, walled_stairs)

WOOD = (124, 104, 78)
# The light of the hall shows on both slopes.
LAMPLIT = Material(glow=0.88)


def gables(fr: Frame, reach: Reach):
    """The frames and planes of the ends of a row, seen from outside."""
    if reach.ends[0]:
        yield side(fr, EXIT), reach.p0
    if reach.ends[1]:
        yield side(fr, BACK), -reach.p1


def furniture(under, over, fr: Frame, reach: Reach, way_down):
    """The same on both platforms, the way down at the end nearer the
    camera, and lamps along the near one."""
    for p in (0.23, 0.52):
        lamp(over, fr, 0.22, reach.at(p), h=0.2)
    if reach.mirrored:
        fr, under, over = along(fr, 0.0, 0.0, 180), over, under
    for s, model in ((-0.4, under), (0.4, over)):
        way_down(model, fr, s, -0.42)
        signpost(model, fr, s, -0.09)
        for p in (0.09, 0.37):
            seat(model, fr, s, p)


# --- TrainStop ----------------------------------------------------------------

# From the wooden roof down to the girder.
ARC = [(0.31, 0.765), (0.42, 0.71), (0.5, 0.63), (0.57, 0.53), (0.61, 0.43),
       (0.62, 0.34)]
CROWN = 0.94


def lattice(f: Frame, axis, *, pitch=0.08, row=0.062, t0=-PLOT):
    """Panes that show only their bars, up along `z` and across on the
    frame's `axis`."""
    light, dim = (np.array(OWNER[k], float) for k in (7, 6))

    def shader(wx, wy, sx, sy, wz):
        t = (f.local(wx, wy)[axis] - t0) / pitch
        u = (wz - ARC[-1][1]) / row
        keep = (t % 1.0 < 0.3) | (u % 1.0 < 0.34)
        rgb = np.where((_cells(t, u) < 0.75)[:, None], light, dim)
        return rgb, keep
    return _z(shader)


def planks(fr: Frame, look: Look):
    base = np.array(WOOD, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        k = 0.8 + 0.3 * cloud(s * 3, p, 0.2) + 0.1 * _cells(s / 0.03, p / 0.05)
        rgb = base * k[:, None]
        if look.snow:
            rgb[np.abs(s) > 0.13 + 0.05 * cloud(p, p * 0, 0.1)] = \
                look.roof(WOOD)
        return _all(rgb)
    return shader


def wooden(under, house, over, fr: Frame, reach: Reach, look: Look):
    platforms(under, over, fr, reach, look, PALE, line=SIGN)
    furniture(under, over, fr, reach, fenced_stairs)
    p0, p1 = reach.p0, reach.p1
    inside = fr.world(0, 0, 0.5)
    foot = ARC[-1][1]
    for sign, model in ((-1, under), (1, over)):
        for p in spaced(reach, 0.62):
            add_frustum(model, fr, sign * 0.595, p, 0.028, 0.028, Z, foot,
                        OWNER[6], n=8)
            add_frustum(model, fr, sign * 0.595, p, 0.042, 0.042, Z, Z + 0.03,
                        OWNER[3], n=8)
        limb(over, fr, [(sign * PLOT, p0, foot), (sign * PLOT, p1, foot)],
             0.036, OWNER[4])
        limb(over, fr, [(sign * 0.31, p0, 0.765), (sign * 0.31, p1, 0.765)],
             0.024, OWNER[3])
        arc = [(sign * s, z) for s, z in ARC]
        for quad in roof_over_way(fr, arc, p0, p1):
            for away in (inside, fr.world(sign * 3, 0, 2)):
                add_face(over, quad, OWNER[7], outward=away,
                         shader=lattice(fr, 1),
                         material=LAMPLIT)
        lines = [p0 + 0.012, p1 - 0.012]
        for p in lines + spaced(reach, 0.41):
            limb(over, fr, [(s * 0.965, p, z - 0.01) for s, z in arc], 0.02,
                 OWNER[4] if p in lines else (150, 110, 62))
    roof = [(-0.335, 0.755), (0.0, CROWN), (0.335, 0.755)]
    for dz, away, kw in ((0.02, inside, {"shader": planks(fr, look)}),
                         (0.0, fr.world(0, 0, 3), {})):
        for quad in roof_over_way(fr, [(s, z + dz) for s, z in roof],
                                  p0, p1):
            add_face(over, quad, (78, 64, 48), outward=away, **kw)
    outline = [(-s, z) for s, z in reversed(ARC)] + [(0.0, CROWN), *ARC]
    for f, at in gables(fr, reach):
        plate(house, f, "p", at, outline, OWNER[7], shader=lattice(f, 0),
              material=LAMPLIT)
        limb(house, f, [(-PLOT, at, foot), (PLOT, at, foot)], 0.036, OWNER[4])


# --- ModernTrainStop ----------------------------------------------------------

GLASS = [(-PLOT, 0.39), (-0.31, 0.545), (0.0, 0.575), (0.31, 0.545),
         (PLOT, 0.39)]


def modern(under, house, over, fr: Frame, reach: Reach, look: Look):
    platforms(under, over, fr, reach, look, PALE, line=SIGN)
    furniture(under, over, fr, reach, walled_stairs)
    for sign, model in ((-1, under), (1, over)):
        for p in spaced(reach, 0.41):
            add_block(model, fr, *sorted((sign * 0.575, sign * 0.61)),
                      p - 0.014, p + 0.014, Z, 0.39, OWNER[5])
    p0, p1 = reach.p0, reach.p1
    pane, steel = (250, 250, 250), OWNER[6]
    for quad in roof_over_way(fr, GLASS, p0, p1):
        add_face(over, quad, pane, outward=fr.world(0, 0, 0),
                 shader=dotted(look.roof(pane), run=2), material=LAMPLIT)
    for s, z in GLASS[1:-1]:
        limb(over, fr, [(s, p0, z), (s, p1, z)], 0.013, steel)
    for s, z in GLASS[::4]:
        limb(over, fr, [(s, p0, z), (s, p1, z)], 0.028, OWNER[5])
    for p in spaced(reach, 0.41):
        limb(over, fr, [(s, p, z) for s, z in GLASS], 0.011, steel)
    for p, end in zip((p0, p1), reach.ends):
        limb(over, fr, [(s, p, z) for s, z in GLASS], 0.024 if end else 0.011,
             OWNER[4])


# --- ClosedTrainStop ----------------------------------------------------------

EAVE, RIDGE, W = 0.355, 0.62, 0.605


def slats(f: Frame, foot):
    """A timber wall of which half the boards are left out."""
    wood = np.array(TIMBER, float)

    def shader(wx, wy, sx, sy, wz):
        t = (f.local(wx, wy)[0] + PLOT) / 0.031
        k = 0.75 + 0.5 * _cells(t, t * 0 + 1)
        keep = (t % 1.0 < 0.42) | (_cells(t, t * 0 + 8) < 0.2)
        for z in (foot + 0.02, 0.19, EAVE - 0.02):
            keep |= np.abs(wz - z) < 0.013
        return wood * k[:, None], keep
    return _z(shader)


def closed(under, house, over, fr: Frame, reach: Reach, look: Look):
    platforms(under, over, fr, reach, look, (168, 170, 156))
    p0, p1 = reach.p0, reach.p1
    for sign, model in ((-1, under), (1, over)):
        for p in (-0.05, 0.25):
            seat(model, fr, sign * 0.45, p)
        add_block(model, fr, sign * 0.36 - 0.01, sign * 0.36 + 0.01, -0.45,
                  -0.43, Z, 0.2, (92, 92, 88))
        wall = [fr.world(sign * W, p, z) for p, z in
                ((p0, Z), (p1, Z), (p1, EAVE), (p0, EAVE))]
        along_way = Frame(fr.v)
        for away in (fr.world(0, 0, 0.2), fr.world(sign * 3, 0, 0.2)):
            add_face(model, wall, TIMBER, outward=away,
                     shader=slats(along_way, Z))
        for p in (p0 + 0.014, *spaced(reach, 0.31), p1 - 0.014):
            limb(model, fr, [(sign * W, p, Z), (sign * W, p, EAVE)], 0.024,
                 TIMBER)
    head = 0.325
    for f, at in gables(fr, reach):
        plate(house, f, "p", at + 0.014,
              [(-W, head), (W, head), (W, EAVE), (0.0, RIDGE), (-W, EAVE)],
              TIMBER, shader=slats(f, head))
        limb(house, f, [(-W, at + 0.01, head), (W, at + 0.01, head)], 0.028,
             TIMBER)
        limb(house, f, [(s, at, roof_z(s, EAVE, RIDGE) - 0.012)
                        for s in (-PLOT, 0.0, PLOT)], 0.024, TIMBER)
    over_end = [0.004 * end for end in reach.ends]
    cover(over, fr, eave=EAVE, ridge=RIDGE, p0=p0 - over_end[0],
          p1=p1 + over_end[1])
