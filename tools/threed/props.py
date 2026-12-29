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

from .building import SQRT3, tile_centre
from .building_kit import add_beam
from .factory_kit import SOOT, YELLOW, log
from .laid import gravel, slates, slope
from .render import GLASS, METAL, Model, unit
from .shaders import speckle_shader
from .snow import kept_clear, patched
from .solids import (
    Frame, add_block, add_face, add_frustum, add_solid, add_spheroid, ngon)
from .special_colours import (
    LAMP_WHITE, LAMP_YELLOW, OWNER, SECOND, lit)
from .textures import (
    clipped, cloud, sheeting, tin, weathered)
from .trees import MOUND, SKIRTS, tree

LEAVES = ((66, 112, 46), (84, 128, 52), (52, 96, 44), (104, 136, 58))
FIR = ((36, 78, 46), (44, 90, 50), (30, 68, 44))
TYRE = (34, 34, 36)
PANE = (66, 84, 106)
CAR_PANE = (62, 92, 100)
WINDSCREEN = (206, 232, 236)


def shade(colour, k):
    """`colour` times `k`; one of the owner's stays the owner's."""
    if tuple(colour) in OWNER + SECOND:
        return lit(colour, k)
    return tuple(int(c * k) for c in colour)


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
    has for `dims`."""
    degrees, hs, hp = plot or PLOTS[dims]
    return turned_frame(dims, degrees), hs, hp


def part(fr: Frame, s0, s1, p0, p1):
    """The rectangle of `fr` as a plot of its own."""
    return (along(fr, (s0 + s1) / 2, (p0 + p1) / 2), (s1 - s0) / 2,
            (p1 - p0) / 2)


# --- Shapes -------------------------------------------------------------------

def lifted(model: Model, up: float, build, *, size=1.0, about=(0.0, 0.0)):
    """Add what `build(model)` builds, `up` higher and `size` times as large
    about the plan point `about`."""
    part = Model()
    build(part)
    model.add(part.scaled(size, about, up))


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


def walls_of(s0, s1, p0, p1, t):
    """The strips `t` wide inside the four sides of a rectangle."""
    return ((s0, s1, p0, p0 + t), (s0, s1, p1 - t, p1),
            (s0, s0 + t, p0, p1), (s1 - t, s1, p0, p1))


def flat_block(model, fr: Frame, s0, s1, p0, p1, top, wall, *, z0=0.0,
               roof=(104, 102, 100), parapet=0.035, trim=None, wall_colour=None):
    """A block with a flat roof behind a parapet; `wall` paints all four
    walls (`textures.py`), `wall_colour` is what the parapet has."""
    c = wall_colour or (190, 186, 176)
    add_block(model, fr, s0, s1, p0, p1, z0, top, c, side_shader=wall,
              top_shader=gravel(fr, roof))
    for a in walls_of(s0, s1, p0, p1, 0.028) if parapet else ():
        add_block(model, fr, *a, top, top + parapet, trim or c)


def pitched(model, fr: Frame, s0, s1, p0, p1, eave, ridge, wall, roof, *,
            z0=0.0, wall_colour=(190, 186, 176), over=0.04, hip=0.0,
            thick=0.022, tiles=slates):
    """A block under a pitched roof, its ridge along `s`.  `wall` paints
    the walls and gables; `hip` draws the ridge in from both ends.
    `tiles` is the roof's shader maker, for a frame on its eaves (`laid`,
    `seams`)."""
    mid, half = (p0 + p1) / 2, (p1 - p0) / 2
    rf = Frame(fr.u, origin=fr.world(0, mid, 0)[:2])
    add_block(model, fr, s0, s1, p0, p1, z0, eave, wall_colour,
              side_shader=wall)
    drop = over * (ridge - eave) / half
    a0, a1 = s0 - over, s1 + over
    r0, r1 = (s0 - over, s1 + over) if not hip else (s0 + hip, s1 - hip)
    low, z_low = half + over, eave - drop
    centre = rf.world((s0 + s1) / 2, 0, eave)
    for side in (-1, 1):
        below, top = ([rf.world(a0, side * low, z_low + dz),
                       rf.world(a1, side * low, z_low + dz),
                       rf.world(r1, 0, ridge + dz),
                       rf.world(r0, 0, ridge + dz)] for dz in (0.0, thick))
        add_face(model, below, shade(roof, 0.7), outward=centre)
        slope(model, top, roof, tiles, inside=centre)
        add_face(model, [rf.world(a0, side * low, z_low),
                         rf.world(a1, side * low, z_low),
                         rf.world(a1, side * low, z_low + thick),
                         rf.world(a0, side * low, z_low + thick)],
                 shade(roof, 0.8), outward=centre)
    for a, r, s in ((a0, r0, s0), (a1, r1, s1)):
        if hip:
            slope(model, [rf.world(a, -low, z_low + thick),
                          rf.world(a, low, z_low + thick),
                          rf.world(r, 0, ridge + thick)], roof, tiles,
                  inside=centre)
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
    return shader


def vaulted(model, fr: Frame, s0, s1, p0, p1, eave, rise, wall, roof, *,
            z0=0.0, n=10, wall_colour=(190, 186, 176), tiles=None):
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
    for k in range(n):
        eaves = p0 if k < n / 2 else p1
        paint = tiles(Frame(fr.u, fr.world(0, eaves, 0)[:2]), roof) \
            if tiles else None
        (pa, za), (pb, zb) = ring[k], ring[k + 1]
        add_face(model, [fr.world(s0 - 0.02, pa, za), fr.world(s1 + 0.02, pa, za),
                         fr.world(s1 + 0.02, pb, zb), fr.world(s0 - 0.02, pb, zb)],
                 roof, outward=inside, shader=paint,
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


@kept_clear
def hoop(model, fr: Frame, s, p, r, z, half, colour, n, material=None):
    """Round a tank, too narrow for snow; `half` its height from `z`."""
    add_frustum(model, fr, s, p, r, r, z - half, z + half, colour, n=n,
                material=material)


def steel_tank(model, fr: Frame, s, p, r, h, colour, *, z0=0.0, roof=0.18,
               bands=2, n=20, ladder=True, stain=None, side=None, cap=None):
    """An upright steel tank under a shallow cone, hooped, a ladder up
    its side.  `side` is a shader of its own, `cap` the colour of the
    cone."""
    if stain and side is None:
        side = weathered(colour, stain)
    cap = cap or colour
    add_frustum(model, fr, s, p, r, r, z0, h, colour, n=n, material=METAL,
                side_shader=side)
    add_frustum(model, fr, s, p, r * 1.02, r * 0.12, h, h + roof * r,
                shade(cap, 0.93), n=n, material=METAL)
    add_frustum(model, fr, s, p, r * 0.13, r * 0.13, h + roof * r * 0.9,
                h + roof * r + 0.03, shade(cap, 0.7), n=8)
    for k in range(1, bands + 1):
        z = z0 + (h - z0) * k / (bands + 1)
        hoop(model, fr, s, p, r * 1.025, z, 0.008, shade(colour, 0.78), n,
             METAL)
    if ladder:
        a = -0.8
        ls, lp = s + r * 1.04 * math.cos(a), p + r * 1.04 * math.sin(a)
        for d in (-0.018, 0.018):
            add_beam(model, fr.world(ls, lp + d, z0), fr.world(ls, lp + d, h),
                     0.009, (70, 72, 76))


# --- Trees --------------------------------------------------------------------

def leafy(model, fr: Frame, s, p, h, *, r=None, colour=None, seed=0):
    """A broad crown, `r` round, on a trunk."""
    rng = random.Random(f"{seed} {s:.3f} {p:.3f}")
    tree(model, fr, s, p, h, r or 0.38 * h, colour or rng.choice(LEAVES))


def fir(model, fr: Frame, s, p, h, r=None, colour=None, *, seed=0, z=0.0,
        foot=0.1):
    """A conifer, about `r` round, its trunk bare up to `foot` of its
    height: light ragged skirts before a dark inside."""
    rng = random.Random(f"{seed} {s:.3f} {p:.3f}")
    r, colour = r or 0.22 * h, colour or rng.choice(FIR)
    tree(model, fr, s, p, 0.95 * h, 0.8 * r, shade(colour, 0.62), SKIRTS,
         z=z, foot=foot, evergreen=True)
    tree(model, fr, s, p, h, 1.08 * r, colour, SKIRTS, z=z, foot=0.9 * foot,
         evergreen=True, airy=True)


def palm(model, fr: Frame, s, p, h, r, leaf, *, z=0.0, turn=0.0, fronds=5,
         tiers=1, trunk=(176, 140, 82)):
    """A bare trunk under `tiers` of `fronds` that arch out and droop,
    each tier narrower and steeper than the one below: a rib and leaflets
    hanging on both sides of it."""
    lean = fr.world(s + 0.02, p, z + h)
    for k in range(6):
        a, b = k / 6, (k + 1) / 6
        add_frustum(model, fr, s + 0.02 * a, p, 0.018 - 0.005 * a,
                    0.015 - 0.005 * a, z + h * a, z + h * b,
                    shade(trunk, 0.9 if k % 2 else 1.08), n=6)
    crown(model, np.array(lean), r, leaf, turn, fronds, tiers)


@patched
def crown(model, top, r, leaf, turn, fronds, tiers):
    """The leaves of a `palm`, from the `top` of its trunk."""
    for k in range(fronds * tiers):
        tier = k // fronds
        a = turn + 2 * math.pi * (k + tier / 2) / fronds
        lift = 1.5 + 0.5 * tier
        out = np.array((math.cos(a), math.sin(a), 0.0))
        side = np.array((-out[1], out[0], 0.0))
        rib = [top + out * r * t + np.array((0, 0, r * (lift * t - 1.6 * t * t)))
               for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
        wide = [r * w / tiers for w in (0.03, 0.15, 0.2, 0.18, 0.03)]
        for i in range(4):
            for d in (-1, 1):
                def edge(j):
                    return rib[j] + side * d * wide[j] \
                        - np.array((0, 0, 0.55 * wide[j]))
                tone = shade(leaf, (1.12, 0.92)[(i + (d > 0)) % 2])
                add_face(model, [rib[i], rib[i + 1], edge(i + 1), edge(i)],
                         tone, outward=top - np.array((0, 0, 5.0)),
                         shader=speckle_shader(tone))


def shrub(model, fr: Frame, s, p, r, *, colour=(62, 104, 46)):
    """A round bush, `r` round."""
    tree(model, fr, s, p, 1.35 * r, r, colour, MOUND, foot=0.0,
         evergreen=True)


def hedge(model, fr: Frame, s0, s1, p0, p1, h=0.08, colour=(56, 98, 44)):
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, colour,
              top_shader=clipped(shade(colour, 1.12)),
              side_shader=clipped(shade(colour, 0.85)))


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


@kept_clear
def motorcar(model, fr: Frame, s, p, colour, *, a=0.0, kind="saloon",
             hood=None, glass=None):
    """A car centred on `(s, p)`, its bonnet turned `a` degrees from
    `s`: `saloon`, `hatch`, `estate`, `van`, the taller `camper` with a
    window in each side, `old` or the upright `vintage`, its roof of
    colour `hood` and all its panes of colour `glass`.  0.41 long, as
    pak128 draws those parked by its buildings; its traffic is smaller."""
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
                 "camper": ((-0.2, 0.17), (-0.195, 0.14)),
                 "old": ((-0.14, 0.035), (-0.12, 0.015)),
                 "hatch": ((-0.17, 0.1), (-0.14, 0.04)),
                 "vintage": ((-0.16, 0.02), (-0.155, 0.01))}[kind]
    boxy = kind in ("van", "camper")
    zt = zw + {"van": 0.085, "camper": 0.13, "old": 0.065, "hatch": 0.057,
               "vintage": 0.09}.get(kind, 0.048)
    ring_solid(model, f, rect(*foot, -w * 0.88, w * 0.88), zw,
               rect(*top, -w * 0.72, w * 0.72), zt,
               glass or CAR_PANE, material=GLASS,
               side_color=colour if boxy else glass or CAR_PANE)
    ring_solid(model, f, rect(*top, -w * 0.74, w * 0.74), zt,
               rect(*top, -w * 0.68, w * 0.68), zt + 0.008,
               hood or colour)
    # The windscreen and the rear window, a van has none, catch the sky.
    for end, out in ((1, 0.003), (0, -0.003))[:1 if boxy else 2]:
        ring = [(foot[end] + (top[end] - foot[end]) * t + out, side * q,
                 zw + (zt - zw) * t)
                for t, q, side in ((0.1, 0.06, -1), (0.1, 0.06, 1),
                                   (0.9, 0.053, 1), (0.9, 0.053, -1))]
        add_face(model, [f.world(*at) for at in ring],
                 glass or WINDSCREEN, outward=f.world(0, 0, 0))
    for side in (-1, 1) if kind == "camper" else ():
        ring = [(q, side * (0.004 + w * (0.88 - 0.16 * t)),
                 zw + (zt - zw) * t)
                for q, t in ((-0.13, 0.15), (0.05, 0.15), (0.05, 0.7),
                             (-0.13, 0.7))]
        add_face(model, [f.world(*at) for at in ring],
                 glass or WINDSCREEN, outward=f.world(0, 0, 0))
    for side in (-1, 1):
        for end, lamp in ((l, (250, 246, 214)), (-l, (170, 30, 26))):
            add_block(model, f, *sorted((end * 0.93, end * 0.985)),
                      side * 0.044 - 0.014, side * 0.044 + 0.014, 0.046, 0.066,
                      lamp)
        for at in (-0.12, 0.125):
            wheel(model, f, at, side * (w - 0.012), 0.032, (186, 188, 192),
                  w=0.026)


@kept_clear
def tractor(model, fr: Frame, s, p, colour, hub, *, a=0.0, cab=True):
    """A farm tractor as pak128 draws them, larger than its cars; the
    bonnet points `a` degrees from `s`.  The roof of its `cab` may have a
    colour of its own."""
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
        add_block(model, f, -0.15, -0.025, -0.058, 0.058, 0.185, 0.205,
                  colour if cab is True else cab)
    else:
        add_block(model, f, -0.13, -0.08, -0.03, 0.03, 0.1, 0.14, TYRE)
        add_beam(model, f.world(-0.045, 0, 0.11), f.world(-0.065, 0, 0.15),
                 0.026, TYRE)


@kept_clear
def truck(model, fr: Frame, s, p, *, a=0.0, cab=(180, 44, 38),
          load="box", colour=(226, 224, 216), length=0.42, bonnet=0.0):
    """A lorry centred on `(s, p)`; `load` is `box`, `tank`, `tipper`,
    `flat`, a `mixer` for concrete or a pair of container colours.  An old
    one has a `bonnet` that long before its cab."""
    f = along(fr, s, p, a)
    w, l = 0.068, length / 2
    add_block(model, f, -l, l, -w * 0.8, w * 0.8, 0.028, 0.045, SOOT)
    wheels(model, f, (-l + 0.05, -l + 0.12, l - 0.06), w, 0.03)
    if bonnet:
        add_block(model, f, l - bonnet, l, -w, w, 0.035, 0.065, shade(cab, 0.8))
        add_block(model, f, l - bonnet, l, -w * 0.6, w * 0.6, 0.065, 0.105, cab)
        l -= bonnet
    c0 = l - 0.11
    ring_solid(model, f, rect(c0, l, -w, w), 0.035, rect(c0, l, -w, w), 0.1,
               cab, side_color=shade(cab, 0.85))
    ring_solid(model, f, rect(c0, l, -w, w), 0.1,
               rect(c0, l - 0.022, -w * 0.94, w * 0.94), 0.155, PANE,
               material=GLASS)
    add_block(model, f, c0 - 0.004, l - 0.02, -w * 0.96, w * 0.96, 0.152,
              0.164, cab)
    b0, b1 = -length / 2, c0 - 0.02
    if load == "box":
        add_block(model, f, b0, b1, -w * 1.04, w * 1.04, 0.045, 0.19, colour,
                  side_shader=sheeting(f, colour, pitch=0.08, depth=0.07))
    elif load == "tank":
        lying_tank(model, f, (b0 + b1) / 2, 0.0, 0.115, b1 - b0 - 0.03, 0.066,
                   colour)
    elif load == "mixer":
        lying_tank(model, f, (b0 + b1) / 2, 0.0, 0.14, 0.3 * (b1 - b0), 0.1,
                   colour, cap=1.1)
        lying_tank(model, f, (b0 + b1) / 2, 0.0, 0.14, 0.03, 0.103, cab,
                   cap=0.0)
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


def container(model, fr: Frame, s, p, colour, *, z=0.0, length=0.4, w=0.075,
              h=0.15):
    add_block(model, fr, s - length / 2, s + length / 2, p - w, p + w, z,
              z + h, colour, side_shader=sheeting(fr, colour, pitch=0.045),
              top_shader=None)
    add_block(model, fr, s - length / 2 - 0.002, s + length / 2 + 0.002,
              p - w - 0.002, p + w + 0.002, z + h - 0.012, z + h + 0.002,
              shade(colour, 1.08))


# --- Furniture ----------------------------------------------------------------

def street_lamp(model, fr: Frame, s, p, h=0.42, *, a=0.0, arm=0.035,
                colour=(112, 114, 118), light=LAMP_YELLOW):
    """A mast with a small `light` under the end of its arm, which points
    `a` degrees from `s`."""
    f = along(fr, s, p, a)
    add_beam(model, f.world(0, 0, 0), f.world(0, 0, h), 0.016, colour)
    add_block(model, f, 0.0, arm, -0.01, 0.01, h - 0.008, h, colour)
    add_block(model, f, arm - 0.03, arm, -0.01, 0.01, h - 0.025, h - 0.008,
              light)


def lantern(model, fr: Frame, s, p, h=0.28, *, light=LAMP_YELLOW,
            capped=False):
    """A post under a globe or, `capped`, a small light with a lid."""
    dark = (40, 44, 48)
    add_beam(model, fr.world(s, p, 0), fr.world(s, p, h), 0.013, dark)
    if not capped:
        add_spheroid(model, fr, s, p, h + 0.02, 0.026, light)
        return
    for r, z0, z1, colour in ((0.02, 0.0, 0.028, light),
                              (0.024, 0.028, 0.046, dark)):
        add_frustum(model, fr, s, p, r, r, h + z0, h + z1, colour, n=6)


def lamp_tree(model, fr: Frame, s, p, h=0.25):
    """An iron post with a white globe on top and four round it."""
    iron = (24, 28, 56)
    add_beam(model, fr.world(s, p, 0), fr.world(s, p, h), 0.014, iron)
    add_frustum(model, fr, s, p, 0.04, 0.04, 0.0, 0.02, iron, n=8)
    for a, b, z in ((0.06, 0, -0.02), (-0.06, 0, -0.02), (0, 0.06, -0.02),
                    (0, -0.06, -0.02), (0, 0, 0.04)):
        add_spheroid(model, fr, s + a, p + b, h + z, 0.018, LAMP_WHITE)


def bench(model, fr: Frame, s, p, *, a=0.0, z=0.0, long=0.16,
          colour=(150, 60, 40)):
    """A seat with a back, on `z`, facing `a` degrees from `s`."""
    f, h = along(fr, s, p, a), long / 2
    add_block(model, f, -0.03, 0.03, -h, h, z + 0.034, z + 0.047, colour)
    add_block(model, f, -0.042, -0.03, -h, h, z + 0.047, z + 0.1, colour)
    for q in (0.02 - h, h - 0.02):
        add_block(model, f, -0.02, 0.02, q - 0.007, q + 0.007, z, z + 0.034,
                  SOOT)


COATS = ((180, 60, 50), (60, 90, 150), (220, 200, 90), (80, 130, 90),
         (230, 226, 216), (90, 70, 110), (236, 128, 44), (226, 120, 184))


@kept_clear
def person(model, fr: Frame, s, p, *, k=0, z=0.0):
    """Someone on `z`, in the `k`-th of the coats."""
    for low, high, deep, wide, colour in (
            (0.0, 0.06, 0.013, 0.017, (56, 58, 74)),
            (0.06, 0.123, 0.016, 0.024, COATS[k % len(COATS)])):
        add_block(model, fr, s - deep, s + deep, p - wide, p + wide,
                  z + low, z + high, colour)
    add_spheroid(model, fr, s, p, z + 0.141, 0.019, (222, 184, 150))


@kept_clear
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
    """A tipped heap, its foot and its slopes uneven.  `colour` may be a
    shader."""
    def height(a, b):
        x, y = np.array([a]), np.array([b])
        k = 0.8 + 0.4 * float(cloud(x, y, r * 0.6)[0])
        d = math.dist((a, b), (s, p)) / (r * k)
        return h * max(0.0, 1.0 - d) ** 0.85
    q = r * 1.2
    n = round(q / 0.035)
    terrain(model, fr, height, s - q, s + q, p - q, p + q, n, n,
            colour if callable(colour) else speckle_shader(colour))


@kept_clear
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


def hoist(model, fr, s, p, a, colour=YELLOW):
    """A forklift under a black canopy, its fork `a` degrees from `s`, as
    large as pak128 drew it among buildings."""
    f = along(fr, s, p, a)
    dark = (16, 16, 18)

    def limb(q, w, *ends):
        one, two = ends
        add_beam(model, f.world(one[0], q, one[1]), f.world(two[0], q, two[1]),
                 w, dark)
    add_block(model, f, -0.1, 0.07, -0.055, 0.055, 0.03, 0.1, colour)
    add_block(model, f, -0.1, -0.04, -0.055, 0.055, 0.1, 0.13, colour)
    for ds in (-0.07, 0.045):
        for q in (-0.055, 0.055):
            add_frustum(model, f, ds, q, 0.026, 0.026, 0.0, 0.05, dark, n=8)
        for q in (-0.05, 0.05):
            limb(q, 0.012, (ds, 0.1), (ds, 0.22))
    add_block(model, f, -0.09, 0.07, -0.065, 0.065, 0.22, 0.235, dark)
    for q in (-0.035, 0.035):
        limb(q, 0.016, (0.09, 0.02), (0.09, 0.24))
        limb(q, 0.014, (0.09, 0.03), (0.21, 0.03))


TIN, TIN_RUST = (200, 200, 202), (216, 164, 154)
BOARDS = (166, 152, 136)


def cowl(model, fr: Frame, s, p, z, *, a=0.0, r=0.09, h=0.0):
    """A ventilator on a roof at `z`: a pipe `r` thick that bends over
    towards `a` degrees from `s`, its dark mouth a little down; `h` is
    how far it stands up before the bend."""
    f, pale = along(fr, s, p, a), (176, 176, 177)

    def ring(tip, wide):
        # The mouth of the pipe when it is `tip` degrees over.
        c, d = math.cos(math.radians(tip)), math.sin(math.radians(tip))
        return [f.world(r - (r - x) * c, wide * y,
                        z + h + (r - x) * d)
                for x, y in ngon(0.0, 0.0, r, 12)]
    rings = [ring(0, 1.0), ring(35, 1.05), ring(70, 1.05), ring(100, 1.0)]
    if h:
        add_frustum(model, f, 0, 0, r, r, z, z + h, pale, n=12)
    for low, high in zip(rings, rings[1:]):
        add_solid(model, low, high, (44, 45, 48), side_color=pale)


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
    """An old pine: red limbs to all sides, the needles left in ragged
    tufts at the top and low on one side, `a` degrees from `-s`."""
    f, bark = along(fr, s, p, a), (164, 62, 34)
    top = 0.04 * h, 0.0, 0.62 * h
    add_beam(model, f.world(0, 0, 0), f.world(*top), 0.026, bark)
    for z, ds, dp, dz in ((0.3, 0.24, 0.05, 0.26), (0.36, 0.1, -0.2, 0.24),
                          (0.42, 0.1, 0.2, 0.2), (0.45, 0.2, -0.05, 0.14),
                          (0.32, -0.26, 0.03, 0.12), (0.4, -0.2, -0.1, 0.12),
                          (0.5, -0.12, 0.1, 0.24), (0.6, 0.02, 0.0, 0.26)):
        foot = 0.06 * z * h, 0.0, z * h
        knee = (0.6 * ds * h, 0.6 * dp * h, (z + 0.35 * dz) * h)
        add_beam(model, f.world(*foot), f.world(*knee), 0.017, bark)
        add_beam(model, f.world(*knee), f.world(ds * h, dp * h, (z + dz) * h),
                 0.012, bark)
    for ds, dp, z, r in ((-0.02, 0.0, 0.72, 0.17), (-0.1, 0.09, 0.62, 0.13),
                         (0.02, -0.09, 0.6, 0.12), (-0.24, 0.02, 0.27, 0.17),
                         (-0.2, -0.1, 0.42, 0.11)):
        tree(model, f, ds * h, dp * h, 1.7 * r * h, r * h, (92, 94, 32),
             z=z * h, foot=0.0, airy=True, evergreen=True)
