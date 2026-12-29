"""Parts of the attractions and large station buildings, on top of
`props`: towers and battlements, dormers and steps, stalls and play
things.  Each takes a `Frame` and plan coordinates in it.
"""
from __future__ import annotations

import math

import numpy as np

from .building_kit import wall_quad
from .laid import bricks
from .panes import pane
from .props import along, pitched, ring_solid, walls_of
from .render import unit
from .shaders import speckle_shader
from .solids import (
    Frame, add_block, add_face, add_frustum, add_post, limb, ngon)
from .special_colours import shade
from .textures import render_coat

GOLD = (222, 186, 70)


# --- Towers and walls ---------------------------------------------------------

def crenels(model, fr: Frame, s0, s1, p0, p1, z, colour, *, h, t, pitch,
            shader):
    """Merlons round a rectangle, on top of a wall at `z`."""
    for a0, a1, b0, b1 in walls_of(s0, s1, p0, p1, t):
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


def ring_crenels(model, fr: Frame, s, p, r, z, colour, *, n, h):
    for k in range(n):
        a = 2 * math.pi * k / n
        f = along(fr, s + r * math.cos(a), p + r * math.sin(a), math.degrees(a))
        w = r * 0.42 * 8 / n
        add_block(model, f, -0.03, 0.0, -w / 2, w / 2, z, z + h, colour)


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
              colour, side_shader=bricks(fr, colour))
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


def colonnade(model, fr: Frame, s, p0, p1, n, z0, z1, *, r, colour):
    """Columns with bases and capitals in a row from `p0` to `p1`."""
    for k in range(n):
        p = p0 + (p1 - p0) * k / max(n - 1, 1)
        add_frustum(model, fr, s, p, r, r * 0.86, z0, z1, colour, n=8)
        for z in (z0, z1 - 0.02):
            add_post(model, fr, s, p, r * 1.3, z, z + 0.02, colour)


def arch_door(model, fr: Frame, a, b, inward, h, colour, surround, *, off=0.012,
              z0=0.0):
    """A round-headed opening in the wall from `a` to `b`, from `z0` up to
    `h`."""
    colour = pane(colour, a, z0)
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
    limb(model, fr, [(s, p, z), (s, p, z + h)], w, colour)
    limb(model, fr, [(s, p - h * 0.3, z + h * 0.66),
                     (s, p + h * 0.3, z + h * 0.66)], w, colour)


# --- Garden and square --------------------------------------------------------

def rock(model, fr: Frame, s, p, r, h, colour=(140, 134, 124), *, a=0.0):
    f = along(fr, s, p, a)
    pts = [(r * k * math.cos(t), r * k * math.sin(t)) for t, k in
           ((0.2, 1.0), (1.2, 0.86), (2.3, 1.05), (3.4, 0.84), (4.4, 1.0),
            (5.4, 0.9))]
    ring_solid(model, f, pts, 0.0, [(x * 0.62 + r * 0.08, y * 0.58)
                                    for x, y in pts], h, colour,
               side_shader=speckle_shader(colour),
               top_shader=speckle_shader(shade(colour, 1.1)))


def dish(model, c, n, r, depth, colour, **kw):
    """A bowl `r` wide, the middle of its mouth the world point `c`, open
    towards the unit vector `n`, its inside painted by `kw` as by
    `add_face`."""
    c, n = np.asarray(c, float), np.asarray(n, float)
    up = (0.0, 0.0, 1.0) if abs(n[2]) < 0.99 else (0.0, 1.0, 0.0)
    u = unit(np.cross(up, n))
    v = np.cross(n, u)

    def ring(k):
        return [tuple(c + r * k * (math.cos(a) * u + math.sin(a) * v)
                      + depth * (k * k - 1) * n)
                for a in (math.tau * i / 20 for i in range(20))]
    for k in range(5):
        a, b = ring(max(k / 5, 1e-3)), ring((k + 1) / 5)
        for i in range(20):
            j = (i + 1) % 20
            quad = [a[i], a[j], b[j], b[i]]
            add_face(model, quad, colour, outward=tuple(c - 9 * n), **kw)
            back = [tuple(np.array(q) - 0.02 * n) for q in quad]
            add_face(model, back, shade(colour, 0.6), outward=tuple(c + 9 * n))


def parasol(model, fr: Frame, s, p, colours, *, r, h):
    limb(model, fr, [(s, p, 0), (s, p, h)], 0.01, (220, 220, 216))
    ring = ngon(s, p, r, 8)
    top = fr.world(s, p, h + 0.05)
    for k in range(8):
        a, b = ring[k], ring[(k + 1) % 8]
        add_face(model, [fr.world(*a, h), fr.world(*b, h), top],
                 colours[k % len(colours)], outward=fr.world(s, p, 0))
    add_frustum(model, fr, s, p, r * 0.45, r * 0.45, 0.05, 0.06,
                (226, 222, 210), n=10)


def picnic(model, fr: Frame, s, p, *, a, colour, size=1.0):
    f = along(fr, s, p, a)

    def part(*box, c=colour):
        add_block(model, f, *(size * v for v in box), c)
    part(-0.03, 0.03, -0.075, 0.075, 0.045, 0.055)
    for q in (-0.055, 0.055):
        part(q - 0.014, q + 0.014, -0.075, 0.075, 0.022, 0.03)
        part(-0.05, 0.05, q - 0.006, q + 0.006, 0.0, 0.045,
             c=shade(colour, 0.7))

