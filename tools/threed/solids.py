"""Solids for 3D scenes, placed in a plan-view frame.

`Frame` maps `(s, p, z)` to world: `s` along a unit direction `u`,
`p` across it (left of `u` positive), from an origin.  Every helper
takes plan corners in frame coordinates, so a scene is written once
in its own frame and placed by choosing the frame.
"""
from __future__ import annotations

import math

import numpy as np

from .render import Model, dot, unit


class Frame:
    def __init__(self, u, origin=(0.0, 0.0)):
        n = math.hypot(*u)
        self.u = (u[0] / n, u[1] / n)
        self.v = (-self.u[1], self.u[0])
        self.origin = origin

    def world(self, s, p, z):
        return (self.origin[0] + s * self.u[0] + p * self.v[0],
                self.origin[1] + s * self.u[1] + p * self.v[1], z)

    def local(self, wx, wy):
        """Frame `(s, p)` of world plan points (arrays welcome)."""
        dx, dy = wx - self.origin[0], wy - self.origin[1]
        return (dx * self.u[0] + dy * self.u[1],
                dx * self.v[0] + dy * self.v[1])

    def front_sign(self) -> int:
        """Sign of `p` on the side nearer the camera (lower world y);
        0 when both sides are equally near."""
        if abs(self.v[1]) < 1e-9:
            return 0
        return -1 if self.v[1] > 0 else 1


def add_face(model: Model, pts, color, layer="back", *, outward=None,
             shader=None, material=None, normals=None):
    """Planar face of 3 or 4 world points, wound so its normal points
    away from `outward` (a point inside the solid) when given.
    `normals`, one per point, shade it as a facet of a curved surface
    (see `Model.add_quad`)."""
    pts = list(pts)
    normals = None if normals is None else list(normals)
    if len(pts) == 3:
        pts.append(pts[2])
        if normals is not None:
            normals.append(normals[2])
    if outward is not None:
        n = np.cross(np.subtract(pts[1], pts[0]), np.subtract(pts[3], pts[0]))
        if dot(n, np.mean(pts, axis=0) - outward) < 0:
            pts = pts[::-1]
            normals = None if normals is None else normals[::-1]
    model.add_quad(pts, color, layer=layer, shader=shader,
                   material=material, normals=normals)


def add_solid(model: Model, bottom, top, color, layer="back", *,
              top_shader=None, side_color=None, side_shader=None,
              material=None, smooth=False):
    """Solid between two rings of world points (same order, same
    length): the top face (fanned from its first point) and the sides.
    The bottom is never seen.  `smooth` shades the sides as one round
    surface about the rings' centres, the top of a frustum."""
    centre = np.mean(list(bottom) + list(top), axis=0)
    n = len(top)
    for i in range(1, n - 1, 2):
        add_face(model, [top[0], top[i], top[i + 1], top[min(i + 2, n - 1)]],
                 color, layer, outward=centre, shader=top_shader,
                 material=material)
    normals = _ring_normals(bottom, top) if smooth else None
    for i in range(n):
        j = (i + 1) % n
        add_face(model, [bottom[i], bottom[j], top[j], top[i]],
                 side_color or color, layer, outward=centre,
                 shader=side_shader, material=material,
                 normals=None if normals is None else
                 [normals[i], normals[j], normals[j], normals[i]])


def _ring_normals(bottom, top):
    """Normal at each corner of the side of a frustum between two
    horizontal rings: out from the axis, tilted up as the side leans
    in."""
    cb, ct = np.mean(bottom, axis=0), np.mean(top, axis=0)
    rb = np.mean([math.hypot(p[0] - cb[0], p[1] - cb[1]) for p in bottom])
    rt = np.mean([math.hypot(p[0] - ct[0], p[1] - ct[1]) for p in top])
    tilt = (rb - rt) / max(ct[2] - cb[2], 1e-9)
    out = []
    for p in bottom:
        r = math.hypot(p[0] - cb[0], p[1] - cb[1])
        if r < 1e-9:
            out.append((0.0, 0.0, 1.0))
            continue
        v = np.array([(p[0] - cb[0]) / r, (p[1] - cb[1]) / r, tilt])
        out.append(tuple(v / math.hypot(*v)))
    return out


def add_prism(model, fr: Frame, poly, z0, z1, color, layer="back", **kw):
    """Vertical prism over a plan polygon of (s, p) corners."""
    add_solid(model, [fr.world(s, p, z0) for s, p in poly],
              [fr.world(s, p, z1) for s, p in poly], color, layer, **kw)


def add_block(model, fr: Frame, s0, s1, p0, p1, z0, z1, color,
              layer="back", **kw):
    """Box aligned with the frame."""
    add_prism(model, fr, [(s0, p0), (s1, p0), (s1, p1), (s0, p1)],
              z0, z1, color, layer, **kw)


def add_roof(model, fr: Frame, s0, s1, p0, p1, z_p0, z_p1, t, color,
             layer="back", shader=None, **kw):
    """Roof slab `t` thick rising from `z_p0` at `p0` to `z_p1` at `p1`."""
    poly = [(s0, p0), (s1, p0), (s1, p1), (s0, p1)]
    zs = [z_p0, z_p0, z_p1, z_p1]
    add_solid(model, [fr.world(s, p, z) for (s, p), z in zip(poly, zs)],
              [fr.world(s, p, z + t) for (s, p), z in zip(poly, zs)],
              color, layer, top_shader=shader, **kw)


def ngon(cs, cp, r, n=8, phase=0.0):
    """Plan corners of a regular `n`-gon around `(cs, cp)`."""
    return [(cs + r * math.cos(phase + 2 * math.pi * k / n),
             cp + r * math.sin(phase + 2 * math.pi * k / n))
            for k in range(n)]


def add_frustum(model, fr: Frame, cs, cp, r0, r1, z0, z1, color,
                layer="back", n=8, **kw):
    """Vertical frustum (cone when `r1` is 0) over a regular n-gon."""
    add_solid(model, [fr.world(s, p, z0) for s, p in ngon(cs, cp, r0, n)],
              [fr.world(s, p, z1) for s, p in ngon(cs, cp, max(r1, 1e-4), n)],
              color, layer, smooth=True, **kw)


def add_spheroid(model, fr: Frame, cs, cp, zc, r, color, layer="back", *,
                 rise=1.0, dome=False, rings=8, n=16, shader=None,
                 material=None):
    """Spheroid round `(cs, cp, zc)`, `r` across and `rise * r` up; only
    its upper half with `dome`.  `rings` bands of latitude over what it
    draws, each `n` facets round, shaded as the smooth surface."""
    lo = 0.0 if dome else -math.pi / 2
    centre = fr.world(cs, cp, zc)
    across = [np.subtract(fr.world(s, p, 0.0), fr.world(cs, cp, 0.0))
              for s, p in ngon(cs, cp, 1.0, n)]
    pts, nrm = [], []
    for k in range(rings + 1):
        a = lo + (math.pi / 2 - lo) * k / rings
        c = max(math.cos(a), 1e-3)
        z = zc + rise * r * math.sin(a)
        pts.append([(centre[0] + r * c * d[0], centre[1] + r * c * d[1], z)
                    for d in across])
        nrm.append([tuple(unit((c * d[0], c * d[1], math.sin(a) / rise)))
                    for d in across])
    for k in range(rings):
        for i in range(n):
            j = (i + 1) % n
            add_face(model, [pts[k][i], pts[k][j], pts[k + 1][j],
                             pts[k + 1][i]], color, layer, outward=centre,
                     shader=shader, material=material,
                     normals=[nrm[k][i], nrm[k][j], nrm[k + 1][j],
                              nrm[k + 1][i]])
