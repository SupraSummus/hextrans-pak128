"""Parts of the attractions and large station buildings, on top of
`props`: towers and battlements, dormers and steps, stalls and play
things.  Each takes a `Frame` and plan coordinates in it.
"""
from __future__ import annotations

import math

from .building_kit import add_beam, wall_quad
from .factory_kit import SOOT
from .props import along, pitched, ring_solid, shade
from .render import METAL
from .shaders import speckle_shader
from .solids import (
    Frame, add_block, add_face, add_frustum, ngon)
from .textures import (
    clipped, flowers, masonry, mesh, render_coat, stripes)

GOLD = (222, 186, 70)


# --- Towers and walls ---------------------------------------------------------

def crenels(model, fr: Frame, s0, s1, p0, p1, z, colour, *, h=0.05, t=0.035,
            pitch=0.1, shader=None):
    """Merlons round a rectangle, on top of a wall at `z`."""
    for a0, a1, b0, b1 in ((s0, s1, p0, p0 + t), (s0, s1, p1 - t, p1),
                           (s0, s0 + t, p0, p1), (s1 - t, s1, p0, p1)):
        along_s = a1 - a0 > b1 - b0
        length = a1 - a0 if along_s else b1 - b0
        n = max(2, round(length / pitch))
        w = length / (2 * n - 1)
        for k in range(n):
            q = 2 * k * w
            if along_s:
                box = (a0 + q, a0 + q + w, b0, b1)
            else:
                box = (a0, a1, b0 + q, b0 + q + w)
            add_block(model, fr, *box, z, z + h, colour, side_shader=shader)


def ring_crenels(model, fr: Frame, s, p, r, z, colour, *, n=8, h=0.05):
    for k in range(n):
        a = 2 * math.pi * k / n
        f = along(fr, s + r * math.cos(a), p + r * math.sin(a), math.degrees(a))
        w = r * 0.42 * 8 / n
        add_block(model, f, -0.03, 0.0, -w / 2, w / 2, z, z + h, colour)


def slits(model, fr: Frame, s, p, r, z, colour=(44, 42, 44), *, n=6, h=0.07,
          w=0.03):
    """Windows round a round tower."""
    for k in range(n):
        f = along(fr, s, p, 360 * k / n + 15)
        wall_quad(model, f, (r, -w / 2), (r, w / 2), z, z + h, 0.004, colour,
                  (-1, 0))


def round_tower(model, fr: Frame, s, p, r, h, colour, *, z0=0.0, roof=None,
                roof_h=None, crown=False, n=16, flare=1.12, wall=None,
                windows_at=()):
    """A round tower: under a cone (`roof` its colour) or behind
    battlements (`crown`)."""
    wall = wall or masonry(fr, colour, h=0.045, w=0.09, vary=0.3)
    add_frustum(model, fr, s, p, r * 1.04, r, z0, h, colour, n=n,
                side_shader=wall)
    top = h
    if flare > 1:
        add_frustum(model, fr, s, p, r, r * flare, h, h + 0.04, shade(colour, 0.9),
                    n=n)
        add_frustum(model, fr, s, p, r * flare, r * flare, h + 0.04, h + 0.09,
                    colour, n=n, side_shader=wall)
        top = h + 0.09
    if crown:
        ring_crenels(model, fr, s, p, r * flare * 0.98, top, colour)
    if roof:
        add_frustum(model, fr, s, p, r * flare * 1.14, 0.0, top,
                    top + (roof_h or r * 2.4), roof, n=n,
                    side_shader=speckle_shader(roof))
    for z in windows_at:
        slits(model, fr, s, p, r * 1.02, z)


def dormer(model, fr: Frame, s, p, z, facing, wall, roof, *, w=0.09, h=0.1,
           depth=0.2, glass=(58, 72, 98), frame=(232, 230, 222)):
    """A gabled dormer whose face stands at `(s, p)`, looking along the
    frame direction `facing` degrees from `s`."""
    f = along(fr, s, p, facing)
    pitched(model, f, -depth, 0.0, -w / 2, w / 2, z + h, z + h + w * 0.5,
            render_coat(f, wall), roof, z0=z, wall_colour=wall, over=0.012,
            thick=0.012)
    wall_quad(model, f, (0.0, -w * 0.32), (0.0, w * 0.32), z + 0.015,
              z + h - 0.008, 0.004, frame, (-1, 0))
    wall_quad(model, f, (0.0, -w * 0.22), (0.0, w * 0.22), z + 0.025,
              z + h - 0.018, 0.007, glass, (-1, 0))


def stack(model, fr: Frame, s, p, z0, z1, *, w=0.05, colour=(160, 96, 74),
          pots=2):
    """A square chimney with pots."""
    add_block(model, fr, s - w * 0.6, s + w * 0.6, p - w, p + w, z0, z1,
              colour, side_shader=masonry(fr, colour, h=0.025, w=0.05))
    add_block(model, fr, s - w * 0.75, s + w * 0.75, p - w * 1.15,
              p + w * 1.15, z1 - 0.02, z1, shade(colour, 0.8))
    for k in range(pots):
        q = p + (k - (pots - 1) / 2) * w
        add_frustum(model, fr, s, q, 0.014, 0.012, z1, z1 + 0.035,
                    (186, 104, 72), n=6)


def steps(model, fr: Frame, s0, s1, p0, p1, h, colour=(196, 192, 182), n=4):
    """Steps up from `s1` on the ground to height `h` at `s0`."""
    for k in range(n):
        add_block(model, fr, s0, s0 + (s1 - s0) * (n - k) / n, p0, p1,
                  h * k / n, h * (k + 1) / n, colour)


def colonnade(model, fr: Frame, s, p0, p1, n, z0, z1, *, r=0.022,
              colour=(228, 224, 212), axis="p"):
    """Columns with bases and capitals in a row from `p0` to `p1` (or
    along `s` when `axis` is `"s"`, `s` then the fixed `p`)."""
    for k in range(n):
        q = p0 + (p1 - p0) * k / max(n - 1, 1)
        a, b = (s, q) if axis == "p" else (q, s)
        add_frustum(model, fr, a, b, r, r * 0.86, z0, z1, colour, n=8)
        for z in (z0, z1 - 0.02):
            add_block(model, fr, a - r * 1.3, a + r * 1.3, b - r * 1.3,
                      b + r * 1.3, z, z + 0.02, colour)


def arch_door(model, fr: Frame, a, b, inward, h, colour, surround, *, off=0.012,
              z0=0.0):
    """A round-headed opening in the wall from `a` to `b`, from `z0` up to
    `h`."""
    length = math.dist(a, b)
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
    n = (-inward[0], -inward[1])
    for grow, c, o in ((0.025, surround, off * 0.6), (0.0, colour, off)):
        r = length / 2 + grow
        z = h - length / 2
        foot = z0 - grow if z0 else 0.0
        pts = [(-r, foot), (r, foot)] + [
            (r * math.cos(math.pi * k / 8), z + r * math.sin(math.pi * k / 8))
            for k in range(9)]
        world = [fr.world(mid[0] + d[0] * t + n[0] * o,
                          mid[1] + d[1] * t + n[1] * o, zz) for t, zz in pts]
        inside = fr.world(mid[0] - n[0], mid[1] - n[1], h / 2)
        for k in range(1, len(world) - 1, 2):
            add_face(model, [world[0], world[k], world[k + 1],
                             world[min(k + 2, len(world) - 1)]], c,
                     outward=inside)


def archway(model, fr: Frame, s0, s1, curve, top, colour, *, shader=None):
    """The wall over an opening that runs along `s` from `s0` to `s1`,
    from the arch `curve`, `(p, z)` points across it, up to `top`."""
    for (p0, z0), (p1, z1) in zip(curve, curve[1:]):
        for s, away in ((s0, s0 + 1), (s1, s1 - 1)):
            add_face(model, [fr.world(s, p0, z0), fr.world(s, p1, z1),
                             fr.world(s, p1, top), fr.world(s, p0, top)],
                     colour, outward=fr.world(away, p0, z0), shader=shader)
        add_face(model, [fr.world(s0, p0, z0), fr.world(s1, p0, z0),
                         fr.world(s1, p1, z1), fr.world(s0, p1, z1)],
                 shade(colour, 0.8), outward=fr.world(s0, p0, top + 1))
        add_face(model, [fr.world(s0, p0, top), fr.world(s1, p0, top),
                         fr.world(s1, p1, top), fr.world(s0, p1, top)],
                 colour, outward=fr.world(s0, p0, 0))


def arch_curve(p0, p1, spring, crown, *, n=8, pointed=False):
    """The `(p, z)` points of an arch over `p0 .. p1`, round or
    `pointed`."""
    mid, half = (p0 + p1) / 2, (p1 - p0) / 2
    out = []
    for k in range(n + 1):
        x = -math.cos(math.pi * k / n)
        up = math.sqrt(1 - x * x)
        if pointed:
            up = 0.55 * up + 0.45 * (1 - abs(x))
        out.append((mid + half * x, spring + (crown - spring) * up))
    return out


def cross(model, fr: Frame, s, p, z, h=0.12, colour=GOLD, *, w=0.014):
    add_beam(model, fr.world(s, p, z), fr.world(s, p, z + h), w, colour)
    add_beam(model, fr.world(s, p - h * 0.3, z + h * 0.66),
             fr.world(s, p + h * 0.3, z + h * 0.66), w, colour)


def crescent(model, fr: Frame, s, p, z, h=0.15, colour=GOLD, *, r=0.036,
             w=0.016):
    """A new moon `r` round on a pole, `h` tall in all, seen from `+s` and
    open to the upper right."""
    mid = z + h - r
    add_beam(model, fr.world(s, p, z), fr.world(s, p, mid - r), w, colour)
    arc = [fr.world(s, p + r * math.cos(a), mid + r * math.sin(a))
           for a in (math.radians(80 + 32 * k) for k in range(9))]
    for a, b in zip(arc, arc[1:]):
        add_beam(model, a, b, w, colour)


# --- Garden and square --------------------------------------------------------

def bed(model, fr: Frame, s0, s1, p0, p1, *blooms, h=0.035, rim=True,
        leaf=(64, 104, 48)):
    """A flower bed inside a clipped hedge."""
    if rim:
        t = 0.045
        for a in ((s0, s1, p0, p0 + t), (s0, s1, p1 - t, p1),
                  (s0, s0 + t, p0, p1), (s1 - t, s1, p0, p1)):
            add_block(model, fr, *a, 0.0, h * 2.0, (52, 92, 42),
                      top_shader=clipped((66, 110, 50)),
                      side_shader=clipped((46, 82, 38)))
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, leaf,
              top_shader=flowers(leaf, *blooms))


def fountain(model, fr: Frame, s, p, r=0.16, *, stone=(196, 190, 176),
             tiers=2):
    add_frustum(model, fr, s, p, r, r, 0.0, 0.045, stone, n=16)
    add_frustum(model, fr, s, p, r * 0.86, r * 0.86, 0.045, 0.048,
                (92, 142, 190), n=16)
    z, q = 0.045, r
    for _ in range(tiers):
        q *= 0.5
        add_frustum(model, fr, s, p, q * 0.35, q * 0.3, z, z + 0.08, stone, n=8)
        z += 0.08
        add_frustum(model, fr, s, p, q * 0.5, q, z, z + 0.025, stone, n=12)
        add_frustum(model, fr, s, p, q * 0.84, q * 0.84, z + 0.025, z + 0.028,
                    (120, 170, 210), n=12)
        z += 0.025
    add_frustum(model, fr, s, p, 0.012, 0.0, z, z + 0.08, (214, 232, 244), n=5)


def rock(model, fr: Frame, s, p, r, h, colour=(140, 134, 124), *, a=0.0):
    f = along(fr, s, p, a)
    pts = [(r * k * math.cos(t), r * k * math.sin(t)) for t, k in
           ((0.2, 1.0), (1.2, 0.86), (2.3, 1.05), (3.4, 0.84), (4.4, 1.0),
            (5.4, 0.9))]
    ring_solid(model, f, pts, 0.0, [(x * 0.62 + r * 0.08, y * 0.58)
                                    for x, y in pts], h, colour,
               side_shader=speckle_shader(colour),
               top_shader=speckle_shader(shade(colour, 1.1)))


def parasol(model, fr: Frame, s, p, colours, *, r=0.09, h=0.17):
    add_beam(model, fr.world(s, p, 0), fr.world(s, p, h), 0.01, (220, 220, 216))
    ring = ngon(s, p, r, 8)
    top = fr.world(s, p, h + 0.05)
    for k in range(8):
        a, b = ring[k], ring[(k + 1) % 8]
        add_face(model, [fr.world(*a, h), fr.world(*b, h), top],
                 colours[k % len(colours)], outward=fr.world(s, p, 0))
    add_frustum(model, fr, s, p, r * 0.45, r * 0.45, 0.05, 0.06,
                (226, 222, 210), n=10)


def stall(model, fr: Frame, s, p, colours, *, a=0.0, length=0.3, goods=()):
    """A market stall: a counter under a striped awning, open along the
    frame turned by `a`."""
    f = along(fr, s, p, a)
    l = length / 2
    add_block(model, f, -0.05, 0.05, -l, l, 0.0, 0.06, (140, 100, 64),
              top_shader=flowers((150, 110, 70), *(goods or (
                  (206, 60, 40), (226, 180, 60), (90, 150, 60))), share=0.75))
    for ds in (-0.07, 0.07):
        for q in (-l, l):
            add_beam(model, f.world(ds, q, 0), f.world(ds, q, 0.15), 0.012,
                     (120, 90, 64))
    paint = stripes(f, *colours, pitch=0.05, along="p")
    for side in (-1, 1):
        add_face(model, [f.world(side * 0.1, -l - 0.02, 0.135),
                         f.world(side * 0.1, l + 0.02, 0.135),
                         f.world(0, l + 0.02, 0.2), f.world(0, -l - 0.02, 0.2)],
                 colours[0], outward=f.world(0, 0, 0), shader=paint)


def picnic(model, fr: Frame, s, p, *, a=0.0, colour=(186, 44, 36), size=1.0):
    f = along(fr, s, p, a)

    def part(*box, c=colour):
        add_block(model, f, *(size * v for v in box), c)
    part(-0.03, 0.03, -0.075, 0.075, 0.045, 0.055)
    for q in (-0.055, 0.055):
        part(q - 0.014, q + 0.014, -0.075, 0.075, 0.022, 0.03)
        part(-0.05, 0.05, q - 0.006, q + 0.006, 0.0, 0.045,
             c=shade(colour, 0.7))


def netting(model, a, b, h, colour, *, posts=0.4, z0=0.0):
    """A tall netting fence between world plan points."""
    n = max(1, round(math.dist(a, b) / posts))
    for k in range(n + 1):
        t = k / n
        x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        add_beam(model, (x, y, z0), (x, y, h), 0.013, colour)
    add_beam(model, (*a, h), (*b, h), 0.011, colour)
    pts = [(*a, z0), (*b, z0), (*b, h), (*a, h)]
    for quad in (pts, pts[::-1]):
        model.add_quad(quad, colour, shader=mesh(colour))


def swing(model, fr: Frame, s, p, *, a=0.0, colour=(80, 150, 110)):
    f = along(fr, s, p, a)
    for q in (-0.13, 0.13):
        for d in (-0.06, 0.06):
            add_beam(model, f.world(d, q, 0), f.world(0, q, 0.17), 0.012,
                     colour)
    add_beam(model, f.world(0, -0.13, 0.17), f.world(0, 0.13, 0.17), 0.013,
             colour)
    for q in (-0.05, 0.05):
        for d in (-0.018, 0.018):
            add_beam(model, f.world(0, q + d, 0.17), f.world(0, q + d, 0.045),
                     0.005, SOOT)
        add_block(model, f, -0.012, 0.012, q - 0.024, q + 0.024, 0.04, 0.046,
                  (190, 50, 40))


def slide(model, fr: Frame, s, p, *, a=0.0, colour=(214, 74, 50)):
    f = along(fr, s, p, a)
    for q in (-0.025, 0.025):
        add_beam(model, f.world(-0.12, q, 0), f.world(-0.08, q, 0.13), 0.01,
                 (150, 152, 156))
    pts = [f.world(-0.08, -0.03, 0.13), f.world(0.12, -0.03, 0.015),
           f.world(0.12, 0.03, 0.015), f.world(-0.08, 0.03, 0.13)]
    add_face(model, pts, colour, outward=f.world(0, 0, -1), material=METAL)
