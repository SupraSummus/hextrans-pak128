"""What stands round a building: trees, vehicles, signs, lamps, flags,
heaps and pits, containers, tanks on their sides; and the shapes that
make a hall of it.  On top of `building_kit` and `factory_kit`, painted
with `textures.py`.

Every part takes a `Frame` and plan coordinates in it, like the parts
of the kits below.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .building import SQRT3, footprint, tile_centre
from .building_kit import (
    add_beam, ground, outside_distance, plot_corners, wall_quad)
from .factory_kit import SOOT, YELLOW, log
from .render import GLASS, METAL, Model, quad_normal, unit
from .shaders import speckle_shader
from .solids import (
    Frame, add_block, add_face, add_frustum, add_solid, add_spheroid)
from .textures import (
    SNOW, cloud, felt, foliage, lettering, masonry, render_coat, roofing,
    sheeting, tin, weathered)
from .trees import MOUND, SKIRTS, SPINDLE, tree

LEAVES = ((66, 112, 46), (84, 128, 52), (52, 96, 44), (104, 136, 58))
FIR = ((36, 78, 46), (44, 90, 50), (30, 68, 44))
CAR_PAINT = ((186, 40, 36), (230, 230, 226), (52, 92, 170), (60, 62, 68),
             (206, 176, 62), (58, 120, 74), (150, 154, 160), (120, 40, 60))
CONTAINERS = ((178, 54, 40), (44, 96, 150), (70, 122, 80), (214, 168, 60),
              (120, 74, 120), (196, 196, 190), (206, 104, 40), (54, 62, 80))
TYRE = (34, 34, 36)
PANE = (66, 84, 106)
CAR_PANE = (62, 92, 100)
WINDSCREEN = (206, 232, 236)


def shade(colour, k):
    return tuple(min(255, int(c * k)) for c in colour)


# --- Plots --------------------------------------------------------------------

# The largest rectangle that fits the footprint of `Dims`, as
# `(degrees, half_s, half_p)`: `s` runs `degrees` clockwise from east, so
# 90 faces S and 120 SSW.  A building of any `Dims` has a plot to fill
# without a tooth of the hex outline showing.
PLOTS = {
    (2, 2): (120, 1.25, 1.25),
    (3, 2): (120, 1.25, 2.16),
    (3, 3): (60, 2.0, SQRT3),
    (3, 4): (90, 2.59, 2.0),
    (4, 4): (120, 2.74, 2.165),
    (4, 5): (90, 3.03, 2.75),
    (5, 5): (90, 2.59, 3.5),
    (2, 6): (0, 1.25, 4.76),
}


def turned_frame(dims, degrees) -> Frame:
    """Frame about the middle of the footprint, `s` pointing `degrees`
    clockwise from east (90 is S, towards the camera)."""
    a = math.radians(degrees)
    return Frame((math.cos(a), -math.sin(a)),
                 origin=tile_centre((dims[0] - 1) / 2, (dims[1] - 1) / 2))


def plot_of(dims, plot=None):
    """`(frame, half_s, half_p)` of a plot, by default the one `PLOTS`
    has for `dims`; an error when it leaves the footprint."""
    degrees, hs, hp = plot or PLOTS[dims]
    fr = turned_frame(dims, degrees)
    s, p = np.meshgrid(np.linspace(-hs, hs, 41), np.linspace(-hp, hp, 41))
    out = outside_distance(dims, fr.origin[0] + s * fr.u[0] + p * fr.v[0],
                           fr.origin[1] + s * fr.u[1] + p * fr.v[1])
    if out.min() < -0.01:
        raise ValueError(f"plot {(degrees, hs, hp)} leaves {dims} by "
                         f"{-out.min():.3f}")
    return fr, hs, hp


def plot_ground(model, plot, dims, shader):
    """Ground on the `plot` (`plot_of`) alone."""
    fr, hs, hp = plot
    ground(model, shader, dims, plot_corners(fr, hs, hp))


# --- Shapes -------------------------------------------------------------------

def lifted(model: Model, dz: float, build) -> None:
    """Run `build` on a fresh model and add its parts `dz` higher."""
    sub = Model()
    build(sub)
    base = len(model.verts)
    model.verts.extend((x, y, z + dz) for x, y, z in sub.verts)
    model.quads.extend((i0 + base, i1 + base, i2 + base, i3 + base, *rest)
                       for i0, i1, i2, i3, *rest in sub.quads)


def along(fr: Frame, s, p, degrees=0.0) -> Frame:
    """Frame at `(s, p)` of `fr`, turned `degrees` counterclockwise."""
    a = math.radians(degrees)
    u = (math.cos(a) * fr.u[0] + math.sin(a) * fr.v[0],
         math.cos(a) * fr.u[1] + math.sin(a) * fr.v[1])
    return Frame(u, origin=fr.world(s, p, 0.0)[:2])


def ring_solid(model, fr, poly0, z0, poly1, z1, colour, **kw):
    add_solid(model, [fr.world(s, p, z0) for s, p in poly0],
              [fr.world(s, p, z1) for s, p in poly1], colour, **kw)


def rect(s0, s1, p0, p1):
    return [(s0, p0), (s1, p0), (s1, p1), (s0, p1)]


def flat_block(model, fr: Frame, s0, s1, p0, p1, top, wall, *, z0=0.0,
               roof=(104, 102, 100), parapet=0.035, trim=None, wall_colour=None):
    """A block with a flat roof behind a parapet; `wall` paints all four
    walls (`textures.py`), `wall_colour` is what the parapet has."""
    c = wall_colour or (190, 186, 176)
    add_block(model, fr, s0, s1, p0, p1, z0, top, c, side_shader=wall,
              top_shader=felt(fr, roof))
    t = 0.028
    for a in ((s0, s1, p0, p0 + t), (s0, s1, p1 - t, p1),
              (s0, s0 + t, p0, p1), (s1 - t, s1, p0, p1)):
        add_block(model, fr, *a, top, top + parapet, trim or c)


def pitched(model, fr: Frame, s0, s1, p0, p1, eave, ridge, wall, roof, *,
            z0=0.0, wall_colour=(190, 186, 176), over=0.04, hip=0.0,
            thick=0.022, tiles=None):
    """A block under a pitched roof, its ridge along `s`.  `wall` paints
    the walls and gables; `hip` draws the ridge in from both ends.
    `tiles` is the roof's shader maker (`roofing`, `seams`)."""
    mid, half = (p0 + p1) / 2, (p1 - p0) / 2
    rf = Frame(fr.u, origin=fr.world(0, mid, 0)[:2])
    add_block(model, fr, s0, s1, p0, p1, z0, eave, wall_colour,
              side_shader=wall)
    drop = over * (ridge - eave) / half
    a0, a1 = s0 - over, s1 + over
    r0, r1 = (s0 - over, s1 + over) if not hip else (s0 + hip, s1 - hip)
    paint = (tiles or roofing)(rf, roof)
    low, z_low = half + over, eave - drop
    centre = rf.world((s0 + s1) / 2, 0, eave)
    for side in (-1, 1):
        for dz, sh in ((0.0, None), (thick, paint)):
            add_face(model, [rf.world(a0, side * low, z_low + dz),
                             rf.world(a1, side * low, z_low + dz),
                             rf.world(r1, 0, ridge + dz),
                             rf.world(r0, 0, ridge + dz)],
                     shade(roof, 0.7), outward=centre, shader=sh)
        add_face(model, [rf.world(a0, side * low, z_low),
                         rf.world(a1, side * low, z_low),
                         rf.world(a1, side * low, z_low + thick),
                         rf.world(a0, side * low, z_low + thick)],
                 shade(roof, 0.8), outward=centre)
    for a, r, s in ((a0, r0, s0), (a1, r1, s1)):
        if hip:
            ef = Frame(fr.v, origin=rf.world(r, 0, 0)[:2])
            add_face(model, [rf.world(a, -low, z_low + thick),
                             rf.world(a, low, z_low + thick),
                             rf.world(r, 0, ridge + thick)], roof,
                     outward=centre, shader=(tiles or roofing)(ef, roof))
            continue
        add_face(model, [rf.world(s, -half, eave), rf.world(s, half, eave),
                         rf.world(s, 0, ridge)], wall_colour, outward=centre,
                 shader=wall)

def lean_to(model, fr: Frame, a, b, p0, p1, colour, *, t=0.014, **kw):
    """A roof sloping from `a` to `b`, points `(s, z)`, `t` thick."""
    ring = [(*a, p0), (*b, p0), (*b, p1), (*a, p1)]
    add_solid(model, [fr.world(s, p, z - t) for s, z, p in ring],
              [fr.world(s, p, z) for s, z, p in ring], colour, **kw)


def ribbed(fr: Frame, base, *, pitch=0.054, dark=0.84, stain=None):
    """Tin sheets, their ribs along `s`, blotched with `stain`."""
    skin = weathered(base, stain or base, size=0.09, share=0.4)

    def shader(wx, wy, *at):
        p = fr.local(wx, wy)[1]
        k = np.where((p / pitch) % 1.0 < 0.4, dark, 1.0)
        rgb, keep = skin(wx, wy, *at)
        return rgb * k[:, None], keep
    shader.wants_z = True
    return shader


def vaulted(model, fr: Frame, s0, s1, p0, p1, eave, rise, wall, roof, *,
            z0=0.0, n=10, wall_colour=(190, 186, 176), tiles=None,
            material=None):
    """A block under an arched roof, its crown along `s`."""
    mid, half = (p0 + p1) / 2, (p1 - p0) / 2
    if eave > z0:
        add_block(model, fr, s0, s1, p0, p1, z0, eave, wall_colour,
                  side_shader=wall)
    ring = [(mid - half * math.cos(math.pi * k / n),
             eave + rise * math.sin(math.pi * k / n)) for k in range(n + 1)]
    nrm = [unit((0, -math.cos(math.pi * k / n) / half,
                 math.sin(math.pi * k / n) / max(rise, 1e-6)))
           for k in range(n + 1)]
    inside = fr.world((s0 + s1) / 2, mid, eave - 0.2)

    def world_n(v):
        return (v[1] * fr.v[0], v[1] * fr.v[1], v[2])
    paint = tiles(Frame(fr.u, origin=fr.world(0, mid, 0)[:2]), roof) \
        if tiles else None
    for k in range(n):
        (pa, za), (pb, zb) = ring[k], ring[k + 1]
        add_face(model, [fr.world(s0 - 0.02, pa, za), fr.world(s1 + 0.02, pa, za),
                         fr.world(s1 + 0.02, pb, zb), fr.world(s0 - 0.02, pb, zb)],
                 roof, outward=inside, shader=paint, material=material,
                 normals=[world_n(nrm[k])] * 2 + [world_n(nrm[k + 1])] * 2)
        for s in (s0, s1):
            add_face(model, [fr.world(s, pa, eave), fr.world(s, pb, eave),
                             fr.world(s, pb, zb), fr.world(s, pa, za)],
                     wall_colour, outward=inside, shader=wall)


def lying_tank(model, fr: Frame, s, p, z, length, r, colour, *, n=14,
               material=METAL, cap=0.35, shader=None):
    """A round tank along `s`, its axis at `z`, with dished ends."""
    rings = [(-length / 2 - cap * r, 0.25), (-length / 2 - cap * r * 0.6, 0.75),
             (-length / 2, 1.0), (length / 2, 1.0),
             (length / 2 + cap * r * 0.6, 0.75), (length / 2 + cap * r, 0.25)]
    centre = fr.world(s, p, z)

    def at(k, i):
        ds, k_r = rings[k]
        a = 2 * math.pi * i / n
        return fr.world(s + ds, p + r * k_r * math.cos(a),
                        z + r * k_r * math.sin(a))

    def normal(k, i):
        a = 2 * math.pi * i / n
        lean = {0: -1.6, 1: -0.8, 4: 0.8, 5: 1.6}.get(k, 0.0)
        q = math.cos(a)
        return tuple(unit((lean * fr.u[0] + q * fr.v[0],
                           lean * fr.u[1] + q * fr.v[1], math.sin(a))))
    for k in range(len(rings) - 1):
        for i in range(n):
            add_face(model, [at(k, i), at(k + 1, i), at(k + 1, i + 1),
                             at(k, i + 1)], colour, outward=centre,
                     material=material, shader=shader,
                     normals=[normal(k, i), normal(k + 1, i),
                              normal(k + 1, i + 1), normal(k, i + 1)])
    for k in (0, 5):
        for i in range(1, n - 1, 2):
            add_face(model, [at(k, 0), at(k, i), at(k, i + 1),
                             at(k, min(i + 2, n - 1))], colour, outward=centre,
                     material=material)


def pipe(model, fr: Frame, points, w, colour, **kw):
    """A pipe through `(s, p, z)` points of the frame."""
    kw.setdefault("material", METAL)
    pts = [fr.world(*q) for q in points]
    for a, b in zip(pts, pts[1:]):
        add_beam(model, a, b, w, colour, **kw)


def steel_tank(model, fr: Frame, s, p, r, h, colour, *, z0=0.0, roof=0.18,
               bands=2, n=20, ladder=True, stain=None):
    """An upright steel tank under a shallow cone, hooped, a ladder up
    its side."""
    side = weathered(colour, stain) if stain else None
    add_frustum(model, fr, s, p, r, r, z0, h, colour, n=n, material=METAL,
                side_shader=side)
    add_frustum(model, fr, s, p, r * 1.02, r * 0.12, h, h + roof * r,
                shade(colour, 0.93), n=n, material=METAL)
    add_frustum(model, fr, s, p, r * 0.13, r * 0.13, h + roof * r * 0.9,
                h + roof * r + 0.03, shade(colour, 0.7), n=8)
    for k in range(1, bands + 1):
        z = z0 + (h - z0) * k / (bands + 1)
        add_frustum(model, fr, s, p, r * 1.025, r * 1.025, z - 0.008,
                    z + 0.008, shade(colour, 0.78), n=n, material=METAL)
    if ladder:
        a = -0.8
        ls, lp = s + r * 1.04 * math.cos(a), p + r * 1.04 * math.sin(a)
        for d in (-0.018, 0.018):
            add_beam(model, fr.world(ls, lp + d, z0), fr.world(ls, lp + d, h),
                     0.009, (70, 72, 76))


def silo(model, fr: Frame, s, p, r, h, colour, *, z0=0.0, cone=0.9, n=18,
         material=METAL, bands=5):
    """A hooped silo under a cone roof."""
    add_frustum(model, fr, s, p, r, r, z0, h, colour, n=n, material=material,
                side_shader=None if material else render_coat(fr, colour))
    for k in range(bands):
        z = z0 + (h - z0) * (k + 0.7) / bands
        add_frustum(model, fr, s, p, r * 1.02, r * 1.02, z - 0.006, z + 0.006,
                    shade(colour, 0.8), n=n)
    add_frustum(model, fr, s, p, r * 1.06, 0.015, h, h + cone * r,
                shade(colour, 0.86), n=n, material=material)


def roof_units(model, fr: Frame, spots, z, *, size=0.08):
    """Air handling units and vents on a flat roof."""
    for k, (s, p) in enumerate(spots):
        w = size * (1.0 + 0.3 * (k % 2))
        add_block(model, fr, s - w, s + w, p - size * 0.7, p + size * 0.7, z,
                  z + size * 0.85, (176, 178, 180), side_color=(136, 138, 142))
        add_frustum(model, fr, s, p, size * 0.45, size * 0.45,
                    z + size * 0.85, z + size * 0.98, (70, 72, 76), n=10)


# --- Trees --------------------------------------------------------------------

def leafy(model, fr: Frame, s, p, h, *, colour=None, seed=0):
    """A broad crown on a trunk."""
    rng = random.Random(f"{seed} {s:.3f} {p:.3f}")
    tree(model, fr, s, p, h, 0.38 * h, colour or rng.choice(LEAVES))


def poplar(model, fr: Frame, s, p, h, *, colour=(56, 164, 20)):
    """A narrow upright tree."""
    tree(model, fr, s, p, h, 0.14 * h, colour, SPINDLE, foot=0.1)


def fir(model, fr: Frame, s, p, h, *, r=None, colour=None, seed=0,
        snow=False):
    """A conifer, its lowest skirt `r` round."""
    rng = random.Random(f"{seed} {s:.3f} {p:.3f}")
    tree(model, fr, s, p, h, r or 0.22 * h, colour or rng.choice(FIR),
         SKIRTS, foot=0.1, evergreen=True, snow=snow)


def palm(model, fr: Frame, s, p, h, r, leaf, *, turn=0.0, fronds=5,
         trunk=(176, 140, 82)):
    """A bare trunk under `fronds` that arch out and droop, a rib and
    leaflets hanging on both sides of it."""
    lean = fr.world(s + 0.02, p, h)
    for k in range(6):
        a, b = k / 6, (k + 1) / 6
        add_frustum(model, fr, s + 0.02 * a, p, 0.018 - 0.005 * a,
                    0.015 - 0.005 * a, h * a, h * b,
                    shade(trunk, 0.9 if k % 2 else 1.08), n=6)
    top = np.array(lean)
    for k in range(fronds):
        a = turn + 2 * math.pi * k / fronds
        out = np.array((math.cos(a), math.sin(a), 0.0))
        side = np.array((-out[1], out[0], 0.0))
        rib = [top + out * r * t + np.array((0, 0, r * (1.5 * t - 1.6 * t * t)))
               for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
        wide = [r * w for w in (0.03, 0.15, 0.2, 0.18, 0.03)]
        for i in range(4):
            for d in (-1, 1):
                def edge(j):
                    return rib[j] + side * d * wide[j] \
                        - np.array((0, 0, 0.55 * wide[j]))
                tone = shade(leaf, (1.12, 0.92)[(i + (d > 0)) % 2])
                add_face(model, [rib[i], rib[i + 1], edge(i + 1), edge(i)],
                         tone, outward=top - np.array((0, 0, 5.0)),
                         shader=speckle_shader(tone))


def shrub(model, fr: Frame, s, p, r, *, colour=(62, 104, 46), snow=False):
    """A round bush, `r` round."""
    tree(model, fr, s, p, 1.35 * r, r, colour, MOUND, foot=0.0,
         evergreen=True, snow=snow)


def hedge(model, fr: Frame, s0, s1, p0, p1, h=0.08, colour=(56, 98, 44)):
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, colour,
              top_shader=foliage(shade(colour, 1.12)),
              side_shader=foliage(shade(colour, 0.85)))


def wood(model, fr: Frame, rng, n, region, keep=lambda s, p: True, *,
         kinds=(fir,), h=(0.55, 0.95), gap=0.22):
    """`n` trees of `kinds` scattered over `region` `(s0, s1, p0, p1)`
    where `keep` is true; as many as fit."""
    out = []
    for _ in range(n * 40):
        if len(out) == n:
            break
        s, p = rng.uniform(*region[:2]), rng.uniform(*region[2:])
        if keep(s, p) and all(math.dist((s, p), q) > gap for q in out):
            out.append((s, p))
            rng.choice(kinds)(model, fr, s, p, rng.uniform(*h))
    return out


def fits(dims, fr: Frame, margin=0.12):
    """True at frame points of the footprint at least `margin` inside."""
    def keep(s, p):
        x, y, _ = fr.world(s, p, 0.0)
        return bool(outside_distance(dims, np.array([x]), np.array([y]))[0]
                    > margin) and any(
            math.dist((x, y), tile_centre(*t)) <= 1 for t in footprint(dims))
    return keep


# --- Vehicles -----------------------------------------------------------------

def wheels(model, f: Frame, spots, half_w, r):
    """Pairs of wheels at `spots` along the frame."""
    for s in spots:
        for side in (-1, 1):
            q = side * half_w
            ring = [(s + r * math.cos(k * math.pi / 4),
                     r + r * math.sin(k * math.pi / 4)) for k in range(8)]
            face = [f.world(a, q + side * 0.003, z) for a, z in ring]
            back = f.world(s, q - side, r)
            for k in range(1, 7, 2):
                add_face(model, [face[0], face[k], face[k + 1], face[k + 2]],
                         TYRE, outward=back)


def wheel(model, f: Frame, s, p, r, hub, *, w=0.036):
    """A round wheel with a `hub`."""
    axle = along(f, s, p, 90)
    log(model, axle, 0, 0, r, w, r, 12, bark=TYRE, end=TYRE)
    log(model, axle, 0, 0, r, w + 0.006, r * 0.62, 10, bark=hub, end=hub)


def chamfered(l0, l1, w, c):
    """A plan rectangle about the `s` axis without its corners."""
    return [(l0, c - w), (l0 + c, -w), (l1 - c, -w), (l1, c - w),
            (l1, w - c), (l1 - c, w), (l0 + c, w), (l0, w - c)]


def motorcar(model, fr: Frame, s, p, colour, *, a=0.0, kind="saloon",
             hood=None):
    """A car centred on `(s, p)`, its bonnet turned `a` degrees from
    `s`: `saloon`, `estate`, `van` or `old`, its roof of colour `hood`.  0.41 long, as pak128 draws
    those parked by its buildings; its traffic is smaller."""
    f = along(fr, s, p, a)
    l, w, c = 0.205, 0.08, 0.032
    zs, zw = 0.022, 0.074
    ring_solid(model, f, chamfered(-l, l, w, c), zs,
               chamfered(0.01 - l, l - 0.012, w - 0.005, c), zw, colour,
               side_color=shade(colour, 0.78))
    # The cabin: its foot and its roof, from back to front.
    foot, top = {"saloon": ((-0.13, 0.085), (-0.075, 0.02)),
                 "estate": ((-0.19, 0.085), (-0.165, 0.02)),
                 "van": ((-0.195, 0.14), (-0.185, 0.09)),
                 "old": ((-0.14, 0.035), (-0.12, 0.015))}[kind]
    zt = zw + {"van": 0.085, "old": 0.065}.get(kind, 0.048)
    ring_solid(model, f, rect(*foot, -w * 0.88, w * 0.88), zw,
               rect(*top, -w * 0.72, w * 0.72), zt, CAR_PANE,
               side_color=colour if kind == "van" else CAR_PANE, material=GLASS)
    ring_solid(model, f, rect(*top, -w * 0.74, w * 0.74), zt,
               rect(*top, -w * 0.68, w * 0.68), zt + 0.008,
               hood or colour)
    # The windscreen and the rear window, a van has none, catch the sky.
    for end, out in ((1, 0.003), (0, -0.003))[:1 if kind == "van" else 2]:
        ring = [(foot[end] + (top[end] - foot[end]) * t + out, side * q,
                 zw + (zt - zw) * t)
                for t, q, side in ((0.1, 0.06, -1), (0.1, 0.06, 1),
                                   (0.9, 0.053, 1), (0.9, 0.053, -1))]
        add_face(model, [f.world(*at) for at in ring], WINDSCREEN,
                 outward=f.world(0, 0, 0))
    for side in (-1, 1):
        for end, lamp in ((l, (250, 246, 214)), (-l, (170, 30, 26))):
            add_block(model, f, *sorted((end * 0.93, end * 0.985)),
                      side * 0.044 - 0.014, side * 0.044 + 0.014, 0.046, 0.066,
                      lamp)
        for at in (-0.12, 0.125):
            wheel(model, f, at, side * (w - 0.012), 0.032, (186, 188, 192),
                  w=0.026)


def parked(model, fr: Frame, spots, *, a=0.0, seed=0, kinds=("saloon",
           "saloon", "estate", "van")):
    """Cars in every colour on `spots`."""
    rng = random.Random(seed)
    for k, (s, p) in enumerate(spots):
        motorcar(model, fr, s, p, CAR_PAINT[(k * 3 + seed) % len(CAR_PAINT)],
                 a=a + 180 * rng.randrange(2), kind=rng.choice(kinds))


def tractor(model, fr: Frame, s, p, colour, hub, *, a=0.0, cab=True):
    """A farm tractor as pak128 draws them, larger than its cars; the
    bonnet points `a` degrees from `s`."""
    f = along(fr, s, p, a)
    for side in (-1, 1):
        wheel(model, f, -0.1, side * 0.075, 0.06, hub)
        wheel(model, f, 0.115, side * 0.06, 0.04, hub)
    add_block(model, f, -0.045, 0.165, -0.037, 0.037, 0.05, 0.115, colour)
    add_block(model, f, -0.145, -0.035, -0.052, 0.052, 0.05, 0.1,
              shade(colour, 0.7))
    add_beam(model, f.world(0.05, 0.026, 0.11), f.world(0.05, 0.026, 0.18),
             0.014, TYRE)
    for q in (-0.022, 0.022):
        add_block(model, f, 0.165, 0.169, q - 0.01, q + 0.01, 0.085, 0.105,
                  (250, 240, 200))
    if cab:
        for ds in (-0.135, -0.04):
            for q in (-0.047, 0.047):
                add_beam(model, f.world(ds, q, 0.1), f.world(ds, q, 0.185),
                         0.012, TYRE)
        add_block(model, f, -0.15, -0.025, -0.058, 0.058, 0.185, 0.205, colour)
    else:
        add_block(model, f, -0.13, -0.08, -0.03, 0.03, 0.1, 0.14, TYRE)
        add_beam(model, f.world(-0.045, 0, 0.11), f.world(-0.065, 0, 0.15),
                 0.026, TYRE)


def truck(model, fr: Frame, s, p, *, a=0.0, cab=(180, 44, 38),
          load="box", colour=(226, 224, 216), length=0.42):
    """A lorry centred on `(s, p)`; `load` is `box`, `tank`, `tipper`,
    `flat` or a pair of container colours."""
    f = along(fr, s, p, a)
    w, l = 0.068, length / 2
    add_block(model, f, -l, l, -w * 0.8, w * 0.8, 0.028, 0.045, SOOT)
    wheels(model, f, (-l + 0.05, -l + 0.12, l - 0.06), w, 0.03)
    c0 = l - 0.11
    ring_solid(model, f, rect(c0, l, -w, w), 0.035, rect(c0, l, -w, w), 0.1,
               cab, side_color=shade(cab, 0.85))
    ring_solid(model, f, rect(c0, l, -w, w), 0.1,
               rect(c0, l - 0.022, -w * 0.94, w * 0.94), 0.155, PANE,
               material=GLASS)
    add_block(model, f, c0 - 0.004, l - 0.02, -w * 0.96, w * 0.96, 0.152,
              0.164, cab)
    b0, b1 = -l, c0 - 0.02
    if load == "box":
        add_block(model, f, b0, b1, -w * 1.04, w * 1.04, 0.045, 0.19, colour,
                  side_shader=sheeting(f, colour, pitch=0.08, depth=0.07))
    elif load == "tank":
        lying_tank(model, f, (b0 + b1) / 2, 0.0, 0.115, b1 - b0 - 0.03, 0.066,
                   colour)
    elif load == "tipper":
        ring_solid(model, f, rect(b0 + 0.02, b1, -w * 0.9, w * 0.9), 0.045,
                   rect(b0, b1, -w * 1.05, w * 1.05), 0.13, (84, 76, 66),
                   side_color=colour, top_shader=speckle_shader((84, 76, 66)))
    elif load == "flat":
        add_block(model, f, b0, b1, -w, w, 0.045, 0.058, (120, 96, 70))
    else:
        mid = (b0 + b1) / 2
        for (x0, x1), c in zip(((b0, mid - 0.004), (mid + 0.004, b1)), load):
            add_block(model, f, x0, x1, -w, w, 0.045, 0.18, c,
                      side_shader=sheeting(f, c, pitch=0.035))


def digger(model, fr: Frame, s, p, *, a=0.0, colour=YELLOW):
    """A tracked excavator, its arm along the frame."""
    f = along(fr, s, p, a)
    for side in (-1, 1):
        add_block(model, f, -0.1, 0.1, side * 0.06 - 0.02, side * 0.06 + 0.02,
                  0.0, 0.045, (52, 50, 48))
    add_block(model, f, -0.09, 0.07, -0.06, 0.06, 0.05, 0.11, colour,
              side_color=shade(colour, 0.84))
    add_block(model, f, 0.01, 0.07, 0.0, 0.055, 0.11, 0.17, PANE)
    add_block(model, f, 0.005, 0.075, -0.004, 0.06, 0.17, 0.18, colour)
    pts = [(0.06, -0.02, 0.1), (0.17, -0.02, 0.24), (0.29, -0.02, 0.15),
           (0.3, -0.02, 0.05)]
    for q, r in zip(pts, pts[1:]):
        add_beam(model, f.world(*q), f.world(*r), 0.026, colour)
    add_block(model, f, 0.26, 0.33, -0.055, 0.015, 0.02, 0.07, (70, 66, 60))


def loader(model, fr: Frame, s, p, *, a=0.0, colour=YELLOW):
    """A wheel loader, its bucket along the frame."""
    f = along(fr, s, p, a)
    wheels(model, f, (-0.07, 0.07), 0.07, 0.042)
    add_block(model, f, -0.12, 0.09, -0.05, 0.05, 0.04, 0.1, colour,
              side_color=shade(colour, 0.84))
    add_block(model, f, -0.03, 0.03, -0.045, 0.045, 0.1, 0.165, PANE)
    add_block(model, f, -0.035, 0.035, -0.05, 0.05, 0.165, 0.177, colour)
    for side in (-1, 1):
        add_beam(model, f.world(0.03, side * 0.04, 0.1),
                 f.world(0.18, side * 0.04, 0.04), 0.018, shade(colour, 0.7))
    add_block(model, f, 0.16, 0.22, -0.085, 0.085, 0.01, 0.065, (90, 84, 74))


def container(model, fr: Frame, s, p, colour, *, z=0.0, length=0.4, w=0.075,
              h=0.15):
    add_block(model, fr, s - length / 2, s + length / 2, p - w, p + w, z,
              z + h, colour, side_shader=sheeting(fr, colour, pitch=0.045),
              top_shader=None)
    add_block(model, fr, s - length / 2 - 0.002, s + length / 2 + 0.002,
              p - w - 0.002, p + w + 0.002, z + h - 0.012, z + h + 0.002,
              shade(colour, 1.08))


def container_stack(model, fr: Frame, s0, p0, rows, cols, *, high=3, seed=0,
                    length=0.4, w=0.075):
    """Containers stacked by a seeded hand, `rows` along `s`, `cols`
    along `p`, up to `high`."""
    rng = random.Random(seed)
    for i in range(rows):
        for j in range(cols):
            for k in range(rng.randint(max(1, high - 2), high)):
                container(model, fr, s0 + (length + 0.02) * (i + 0.5),
                          p0 + (2 * w + 0.015) * (j + 0.5),
                          rng.choice(CONTAINERS), z=k * 0.152, length=length,
                          w=w)


# --- Furniture ----------------------------------------------------------------

def street_lamp(model, fr: Frame, s, p, h=0.42, *, a=0.0, arm=0.09):
    """A mast with an arm `a` degrees from `s`."""
    f = along(fr, s, p, a)
    add_beam(model, f.world(0, 0, 0), f.world(0, 0, h), 0.014, (112, 114, 118))
    add_beam(model, f.world(0, 0, h), f.world(arm, 0, h + 0.012), 0.012,
             (112, 114, 118))
    add_block(model, f, arm - 0.03, arm + 0.02, -0.014, 0.014, h, h + 0.018,
              (238, 234, 206))


def lantern(model, fr: Frame, s, p, h=0.28):
    add_beam(model, fr.world(s, p, 0), fr.world(s, p, h), 0.013, (40, 44, 48))
    add_spheroid(model, fr, s, p, h + 0.02, 0.026, (250, 244, 214), rings=4,
                 n=8)


def bench(model, fr: Frame, s, p, *, a=0.0, colour=(150, 60, 40)):
    f = along(fr, s, p, a)
    add_block(model, f, -0.02, 0.02, -0.07, 0.07, 0.028, 0.038, colour)
    add_block(model, f, -0.026, -0.018, -0.07, 0.07, 0.04, 0.075, colour)
    for q in (-0.055, 0.055):
        add_block(model, f, -0.018, 0.018, q - 0.006, q + 0.006, 0, 0.028, SOOT)


COATS = ((180, 60, 50), (60, 90, 150), (220, 200, 90), (80, 130, 90),
         (230, 226, 216), (90, 70, 110))


def person(model, fr: Frame, s, p, *, k=0, z=0.0):
    c = COATS[k % len(COATS)]
    add_block(model, fr, s - 0.01, s + 0.01, p - 0.013, p + 0.013, z, z + 0.045,
              (56, 58, 74))
    add_block(model, fr, s - 0.012, s + 0.012, p - 0.018, p + 0.018, z + 0.045,
              z + 0.092, c)
    add_spheroid(model, fr, s, p, z + 0.106, 0.014, (222, 184, 150), rings=4,
                 n=6)


def flag(model, fr: Frame, s, p, h, stripes, *, w=0.16, fh=0.1, a=0.0):
    """A pole with a flag of `stripes` flying `a` degrees from `s`."""
    f = along(fr, s, p, a)
    add_beam(model, f.world(0, 0, 0), f.world(0, 0, h), 0.012, (206, 208, 210))
    n = len(stripes)
    for k, c in enumerate(stripes):
        z1 = h - 0.01 - fh * k / n
        add_block(model, f, 0.006, w, -0.004, 0.004, z1 - fh / n, z1, c)


def text_width(text, dot):
    return (5 * len(text) - 1) * dot


def wall_sign(model, fr: Frame, text, at, along_axis, facing, z0, *, dot=0.022,
              ink=(240, 236, 220), board=(150, 40, 34), off=0.014, pad=2,
              bold=False):
    """`text` on the wall that faces `facing` (±1) along the other axis,
    reading left to right from outside.  `at` is `(centre, wall)`: the
    middle of the sign along `along_axis` (`"s"` or `"p"`) and where the
    wall stands on the other one.  `board` None: the letters alone."""
    mid, wall = at
    # Outside a wall facing +s, `p` grows to the right; facing +p, `s`
    # grows to the left.
    right = facing if along_axis == "p" else -facing
    width = text_width(text, dot)
    start = mid - right * width / 2
    half = width / 2 + pad * dot
    z1 = z0 + 7 * dot * 1.05
    paint = lettering(fr, text, ink, board, along=along_axis, start=start,
                      z0=z0, dot=right * dot, bold=bold)
    q = wall + facing * off
    m = pad * dot * 0.7
    if along_axis == "p":
        pts = [(q, mid - half), (q, mid + half)]
        inside = fr.world(wall - facing, mid, z0)
    else:
        pts = [(mid - half, q), (mid + half, q)]
        inside = fr.world(mid, wall - facing, z0)
    (a, b) = pts
    add_face(model, [fr.world(*a, z0 - m), fr.world(*b, z0 - m),
                     fr.world(*b, z1 + m), fr.world(*a, z1 + m)],
             board or ink, outward=inside, shader=paint)


def billboard(model, fr: Frame, text, s, p, z0, *, a=0.0, dot=0.022, **kw):
    """A sign on two posts facing `a` degrees from `s`."""
    f = along(fr, s, p, a)
    half = text_width(text, dot) / 2
    for q in (-half * 0.8, half * 0.8):
        add_beam(model, f.world(-0.015, q, 0), f.world(-0.015, q, z0), 0.02,
                 (90, 88, 86))
    m = dot * 2
    add_block(model, f, -0.02, 0.0, -half - m, half + m, z0 - m * 0.7,
              z0 + 7.35 * dot + m * 0.7, shade(kw.get("board", (150, 40, 34)),
                                               0.7))
    wall_sign(model, f, text, (0.0, 0.0), "p", 1, z0, dot=dot, off=0.004, **kw)


def dock_door(model, fr: Frame, a, b, inward, h=0.2, colour=(150, 154, 160),
              surround=(70, 72, 78)):
    """A roller door in the wall from `a` to `b`."""
    wall_quad(model, fr, a, b, 0.0, h + 0.015, 0.006, surround, inward)
    d = 0.09
    a2 = (a[0] + (b[0] - a[0]) * d, a[1] + (b[1] - a[1]) * d)
    b2 = (b[0] - (b[0] - a[0]) * d, b[1] - (b[1] - a[1]) * d)
    n = 5
    for k in range(n):
        wall_quad(model, fr, a2, b2, h * k / n, h * (k + 0.86) / n, 0.012,
                  colour, inward)


# --- Terrain ------------------------------------------------------------------

def terrain(model, fr: Frame, height, s0, s1, p0, p1, ns, np_, shader,
            *, whole=False):
    """The surface `z = height(s, p)` over a rectangle in `ns` by `np_`
    facets, shaded smooth.  Its rim should meet the ground: nothing
    closes it.  It lies on the plot's ground and leaves out where that
    is as high, unless it is the `whole` of it, pits too."""
    ss = [s0 + (s1 - s0) * i / ns for i in range(ns + 1)]
    ps = [p0 + (p1 - p0) * j / np_ for j in range(np_ + 1)]
    z = [[height(s, p) for p in ps] for s in ss]
    ds, dp = (s1 - s0) / ns, (p1 - p0) / np_

    def normal(i, j):
        a = z[min(i + 1, ns)][j] - z[max(i - 1, 0)][j]
        b = z[i][min(j + 1, np_)] - z[i][max(j - 1, 0)]
        gs = a / (ds * (min(i + 1, ns) - max(i - 1, 0)))
        gp = b / (dp * (min(j + 1, np_) - max(j - 1, 0)))
        return tuple(unit((-gs * fr.u[0] - gp * fr.v[0],
                           -gs * fr.u[1] - gp * fr.v[1], 1.0)))
    for i in range(ns):
        for j in range(np_):
            ring = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            if not whole and max(z[a][b] for a, b in ring) < 0.004:
                continue
            pts = [fr.world(ss[a], ps[b], z[a][b]) for a, b in ring]
            low = (*fr.world(ss[i], ps[j], 0)[:2], -100.0)
            add_face(model, pts, (128, 120, 110), outward=low, shader=shader,
                     normals=[normal(a, b) for a, b in ring])


def pile(model, fr: Frame, s, p, r, h, colour):
    """A tipped heap, its foot and its slopes uneven."""
    def height(a, b):
        x, y = np.array([a]), np.array([b])
        k = 0.8 + 0.4 * float(cloud(x, y, r * 0.6)[0])
        d = math.dist((a, b), (s, p)) / (r * k)
        return h * max(0.0, 1.0 - d) ** 0.85
    q = r * 1.2
    n = round(q / 0.035)
    terrain(model, fr, height, s - q, s + q, p - q, p + q, n, n,
            speckle_shader(colour))


def bump(s, p, cs, cp, r, h, sharp=1.5):
    """A hill `h` high and `r` round, for `terrain` heights."""
    d = math.hypot(s - cs, p - cp) / r
    return h * max(0.0, 1 - d ** sharp)


# --- Seasons ------------------------------------------------------------------

def _snowy(shader, colour, depth):
    base = np.array(colour, float)

    def at(wx, wy, sx, sy, wz=None):
        if shader is None:
            rgb, keep = np.repeat(base[None], len(wx), 0), np.ones(len(wx), bool)
        elif getattr(shader, "wants_z", False):
            rgb, keep = shader(wx, wy, sx, sy, wz)
        else:
            rgb, keep = shader(wx, wy, sx, sy)
        k = rgb @ np.array((0.3, 0.59, 0.11)) / 255
        return rgb * (1 - depth) + SNOW * (0.82 + 0.3 * k)[:, None] * depth, keep
    at.wants_z = getattr(shader, "wants_z", False)
    return at


def snowed(model: Model) -> Model:
    """The model under snow: every face that lies flatter than a steep
    roof turns white, the flatter the whiter.  A shader with a `winter`
    says itself what it turns into, `None` for nothing (`trees.py`)."""
    out = Model()
    out.verts = list(model.verts)
    for q in model.quads:
        if hasattr(q[7], "winter"):
            if q[7].winter:
                out.quads.append(q[:7] + (q[7].winter,) + q[8:])
            continue
        up = quad_normal([model.verts[i] for i in q[:4]])[2]
        if up > 0.45:
            depth = min(0.88, 0.35 + 0.75 * (up - 0.45) / 0.55)
            q = q[:7] + (_snowy(q[7], q[4], depth), None, q[9])
        out.quads.append(q)
    return out


def cross_lines(s, at, n, pitch, half, colour=(224, 222, 210)):
    """Lines round `n` parking bays along `p` from `at`, crossing the
    line `s`."""
    return [(s - half, at + k * pitch, s + half, at + k * pitch, 0.014, colour)
            for k in range(n + 1)]


def forklift(model, fr, s, p, a, colour=YELLOW):
    """A forklift, its fork towards the frame's `s` turned by `a`."""
    f = along(fr, s, p, a)
    add_block(model, f, -0.07, 0.04, -0.04, 0.04, 0.02, 0.07, colour)
    for ds in (-0.05, 0.03):
        for q in (-0.042, 0.042):
            add_frustum(model, f, ds, q, 0.018, 0.018, 0.0, 0.034,
                        (40, 40, 42), n=8)
    for ds in (-0.05, 0.03):
        for q in (-0.035, 0.035):
            add_beam(model, f.world(ds, q, 0.07), f.world(ds, q, 0.15), 0.01,
                     (50, 50, 52))
    add_block(model, f, -0.06, 0.04, -0.045, 0.045, 0.15, 0.16, colour)
    for q in (-0.025, 0.025):
        add_beam(model, f.world(0.055, q, 0.01), f.world(0.055, q, 0.2), 0.012,
                 (60, 60, 64))
        add_beam(model, f.world(0.055, q, 0.03), f.world(0.14, q, 0.03), 0.01,
                 (60, 60, 64))


def pallet(model, fr, s, p, colour, *, w=0.1, h=0.13, a=0.0):
    """Goods banded on a pallet, bricks, tiles or slabs."""
    f = along(fr, s, p, a)
    add_block(model, f, -w, w, -w * 0.8, w * 0.8, 0.0, 0.02, (120, 92, 62))
    add_block(model, f, -w, w, -w * 0.8, w * 0.8, 0.02, h, colour,
              side_shader=masonry(f, colour, h=0.028, w=0.05))


TIN, TIN_RUST = (200, 200, 202), (216, 164, 154)
BOARDS = (166, 152, 136)


def tin_shed(model, fr: Frame, s0, s1, p0, p1, eave, ridge, *, wall=None,
             wall_colour=BOARDS, open_end=False):
    """The shed of pak128's yards: grey boards under a tin roof, its
    ridge along `p`; with `open_end` it has no wall towards `+p`."""
    side = along(fr, 0, 0, 90)          # its `s` is our `p`, its `p` our `-s`
    wall = wall or sheeting(fr, wall_colour, pitch=0.05, depth=0.22)
    pitched(model, side, p0, p1, -s1, -s0, eave, ridge, wall, TIN,
            z0=eave - 0.01 if open_end else 0.0, wall_colour=wall_colour,
            over=0.025, tiles=lambda f, c: tin(f, c, TIN_RUST))
    if open_end:
        t = 0.02
        for a in ((s0, s1, p0, p0 + t), (s0, s0 + t, p0, p1),
                  (s1 - t, s1, p0, p1)):
            add_block(model, fr, *a, 0.0, eave, wall_colour, side_shader=wall)


def old_pine(model, fr: Frame, s, p, h, *, a=0.0):
    """An old pine, its bare red limbs to one side, `a` degrees from
    `s`, and what needles it has left to the other."""
    f, bark = along(fr, s, p, a), (150, 58, 34)
    add_frustum(model, f, 0, 0, 0.016, 0.011, 0.0, 0.72 * h, bark, n=6)
    for z, ds, dp, dz in ((0.3, 0.17, 0.05, 0.2), (0.36, 0.1, -0.12, 0.22),
                          (0.45, 0.14, -0.02, 0.2), (0.4, -0.2, 0.0, 0.12)):
        knee = (0.7 * ds * h, 0.7 * dp * h, (z + 0.35 * dz) * h)
        add_beam(model, f.world(0, 0, z * h), f.world(*knee), 0.014, bark)
        add_beam(model, f.world(*knee), f.world(ds * h, dp * h, (z + dz) * h),
                 0.01, bark)
    for ds, z, r in ((-0.08, 0.6, 0.14), (-0.2, 0.28, 0.15)):
        tree(model, f, ds * h, 0, 0.42 * h, r * h, (112, 116, 44), z=z * h,
             foot=0.0, evergreen=True)
