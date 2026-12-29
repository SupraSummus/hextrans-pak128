"""Solids for 3D scenes, placed in a plan-view frame.

`Frame` maps `(s, p, z)` to world: `s` along a unit direction `u`,
`p` across it (left of `u` positive), from an origin.  Every helper
takes plan corners in frame coordinates, so a scene is written once
in its own frame and placed by choosing the frame.
"""
from __future__ import annotations

import math

import numpy as np

from .frame import Frame
from .render import Model, dot, quad_normal, unit


def add_face(model: Model, pts, color, layer="back", *, outward=None,
             shader=None, material=None, normals=None):
    """Planar face of 3 or 4 world points, wound so its normal points
    away from `outward` (a point inside the solid) when given: one in
    the plane of the face is refused, for rounding would choose the side.
    `normals`, one per point, shade it as a facet of a curved surface
    (see `Model.add_quad`)."""
    # Plain floats: numpy's are many times slower in all that follows,
    # most of all in the key of the render (`render_cache.py`).
    pts = [tuple(map(float, p)) for p in pts]
    normals = None if normals is None else [tuple(map(float, n))
                                            for n in normals]
    if len(pts) == 3:
        pts.append(pts[2])
        if normals is not None:
            normals.append(normals[2])
    if outward is not None:
        side = dot(quad_normal(pts), np.mean(pts, axis=0) - outward)
        if abs(side) < 1e-9:
            raise ValueError(f"{outward} is neither before nor behind {pts}")
        if side < 0:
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


def add_post(model, fr: Frame, s, p, r, z0, z1, color, layer="back", **kw):
    """Square block about `(s, p)`, `r` to each side."""
    add_block(model, fr, s - r, s + r, p - r, p + r, z0, z1, color, layer,
              **kw)


def add_beam(model, a, b, w, color, layer="back", **kw):
    """Square beam `w` thick between world points `a` and `b`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = unit(b - a)
    side = np.cross(d, (0.0, 0.0, 1.0))
    if math.hypot(*side) < 1e-6:
        side = np.cross(d, (1.0, 0.0, 0.0))
    side = unit(side)
    lift = np.cross(side, d)
    h = w / 2
    ring = [side * h + lift * h, -side * h + lift * h,
            -side * h - lift * h, side * h - lift * h]
    add_solid(model, [tuple(a + r) for r in ring], [tuple(b + r) for r in ring],
              color, layer, **kw)


def limb(model, fr: Frame, points, w, color, layer="back", **kw):
    """Beams `w` thick through `(s, p, z)` points."""
    for a, b in zip(points, points[1:]):
        add_beam(model, fr.world(*a), fr.world(*b), w, color, layer, **kw)


def add_roof(model, fr: Frame, s0, s1, p0, p1, z_p0, z_p1, t, color,
             layer="back", shader=None, **kw):
    """Roof slab `t` thick rising from `z_p0` at `p0` to `z_p1` at `p1`."""
    poly = [(s0, p0), (s1, p0), (s1, p1), (s0, p1)]
    zs = [z_p0, z_p0, z_p1, z_p1]
    add_solid(model, [fr.world(s, p, z) for (s, p), z in zip(poly, zs)],
              [fr.world(s, p, z + t) for (s, p), z in zip(poly, zs)],
              color, layer, top_shader=shader, **kw)


def rect(s0, s1, p0, p1):
    """Plan corners of a rectangle."""
    return [(s0, p0), (s1, p0), (s1, p1), (s0, p1)]


def ngon(cs, cp, r, n=8, phase=0.0):
    """Plan corners of a regular `n`-gon around `(cs, cp)`."""
    return [(cs + r * math.cos(phase + 2 * math.pi * k / n),
             cp + r * math.sin(phase + 2 * math.pi * k / n))
            for k in range(n)]


def add_level(model, fr: Frame, corners, z, color, layer="back", **kw):
    """The level face at `z` over the plan `corners`, seen from above."""
    add_face(model, [fr.world(s, p, z) for s, p in corners], color, layer,
             outward=(0.0, 0.0, -1e3), **kw)


def add_frustum(model, fr: Frame, cs, cp, r0, r1, z0, z1, color,
                layer="back", n=8, **kw):
    """Vertical frustum (cone when `r1` is 0) over a regular n-gon."""
    add_solid(model, [fr.world(s, p, z0) for s, p in ngon(cs, cp, r0, n)],
              [fr.world(s, p, z1) for s, p in ngon(cs, cp, max(r1, 1e-4), n)],
              color, layer, smooth=True, **kw)


# How wide a facet of a ball is, about two pixels: the flat bake gives each
# one shade, and wider ones show.
FACET = 0.04


def add_spheroid(model, fr: Frame, cs, cp, zc, r, color, layer="back", *,
                 rise=1.0, dome=False, shader=None, material=None):
    """Spheroid round `(cs, cp, zc)`, `r` across and `rise * r` up; only
    its upper half with `dome`."""
    quarter = max(2, round(math.pi / 2 * r / FACET))    # its facets
    n, rings = 4 * quarter, quarter if dome else 2 * quarter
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
