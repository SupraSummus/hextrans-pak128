"""3D models of pak128's cornfield and cotton field for the hex grid.

    python3 -m factories.hex_country.scene
    python3 -m factories.hex_country.scene --preview sheet.png
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np

from tools.threed.building_kit import add_beam, ground, plot_corners
from tools.threed.factory_kit import fence, heap, tractor
from tools.threed.props import (
    along, dock_door, fir, leafy, motorcar, person, pitched, plot_of, shade,
    shrub, silo)
from tools.threed.render import Model
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_spheroid)
from tools.threed.textures import (
    cloud, masonry, seams, sheeting, windows, yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent

DIMS = (3, 3)
PLOT = plot_of(DIMS)
GLASS = (62, 80, 108)
WHITE = (232, 230, 222)
GRASS = (96, 128, 56)
EARTH = (134, 100, 66)
TIMBER = (150, 116, 78)


def cell_noise(a, b, seed=0):
    """A number in 0..1 for each integer cell `(a, b)`."""
    h = np.sin(np.floor(a) * 127.1 + np.floor(b) * 311.7 + seed * 74.7)
    return (h * 43758.5453) % 1.0


def crop(model, fr, s0, s1, p0, p1, h, shader, *, row=0.1, plant=0.055,
         gap=0.35, keep=lambda s, p: True, seed=0):
    """Rows of plants along `s`, `row` apart: a ragged ridge each, the
    ground between them bare over `gap` of the pitch."""
    rng = random.Random(seed)
    n, m = round((p1 - p0) / row), round((s1 - s0) / plant)
    half = row * (1 - gap) / 2
    for j in range(n):
        p = p0 + (j + 0.5) * (p1 - p0) / n
        tops = [h * rng.uniform(0.72, 1.1) for _ in range(m + 1)]
        side = [rng.uniform(-0.25, 0.25) * half for _ in range(m + 1)]
        for i in range(m):
            a, b = s0 + (s1 - s0) * i / m, s0 + (s1 - s0) * (i + 1) / m
            if not keep((a + b) / 2, p):
                continue
            za, zb = tops[i], tops[i + 1]
            qa, qb = p + side[i], p + side[i + 1]
            under = fr.world((a + b) / 2, p, -1.0)
            for d in (-half, half):
                add_face(model, [fr.world(a, p + d, 0), fr.world(b, p + d, 0),
                                 fr.world(b, qb, zb), fr.world(a, qa, za)],
                         (150, 150, 70), outward=under, shader=shader)
            for x, q, z, ok in ((a, qa, za, i and keep(a - plant / 2, p)),
                                (b, qb, zb, i < m - 1 and keep(b + plant / 2,
                                                               p))):
                if not ok:
                    add_face(model, [fr.world(x, p - half, 0),
                                     fr.world(x, p + half, 0),
                                     fr.world(x, q, z)], (150, 150, 70),
                             outward=fr.world((a + b) / 2, p, 0),
                             shader=shader)


def ripe_corn(fr, h):
    """Straw below, gold cobs and tassels above, plant by plant."""
    low, high = np.array((132, 116, 40), float), np.array((236, 200, 64), float)
    leaf = np.array((128, 142, 48), float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = np.clip(wz / h, 0, 1)[:, None]
        rgb = low + (high - low) * t
        n = cell_noise(s / 0.022, wz / 0.02)
        rgb = np.where((n > 0.66)[:, None], leaf * (0.8 + 0.4 * t), rgb)
        k = 0.82 + 0.3 * cloud(s, p, 0.4) + 0.16 * (cell_noise(sx, sy, 3) - 0.5)
        return np.clip(rgb * k[:, None], 0, 255), np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def cotton_leaf(fr, share=0.32):
    """Dark leaf dotted with open bolls."""
    leaf = np.array((92, 120, 48), float)
    boll = np.array((244, 242, 232), float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        ripe = share * (0.5 + cloud(s, p, 0.5, 2))
        n = cell_noise(s / 0.026, wz / 0.022)
        k = 0.8 + 0.35 * cloud(s, p, 0.3) + 0.2 * (cell_noise(sx, sy, 5) - 0.5)
        rgb = leaf * k[:, None]
        white = (n < ripe) & (wz > 0.02)
        rgb[white] = boll * (0.9 + 0.1 * k[white])[:, None]
        return np.clip(rgb, 0, 255), np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def furrows(fr, base, zone, *, row=0.1, grass=GRASS, tracks=(), discs=()):
    """The plot: ploughed soil in furrows over `zone`, grass round it."""
    field = yard(fr, base, blotch=0.35)
    rest = yard(fr, grass, blotch=0.4, lines=tracks, discs=discs)
    s0, s1, p0, p1 = zone

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        a, keep = field(wx, wy, sx, sy)
        b, _ = rest(wx, wy, sx, sy)
        a = a * (0.84 + 0.26 * (((p - p0) / row) % 1.0 < 0.5))[:, None]
        wob = 0.04 * (cloud(s, p, 0.12) - 0.5)
        inside = (s > s0 + wob) & (s < s1 + wob) & (p > p0 + wob) & (
            p < p1 + wob)
        return np.where(inside[:, None], a, b), keep
    return shader


def combine(model, fr, s, p, a):
    """A red combine harvester, its reel towards `+s`."""
    f = along(fr, s, p, a)
    red, dark = (196, 36, 30), (44, 42, 42)
    for q in (-0.085, 0.085):
        for x, r in ((0.09, 0.055), (-0.12, 0.035)):
            pts = [(x + r * math.cos(k * math.pi / 5),
                    r + r * math.sin(k * math.pi / 5)) for k in range(10)]
            for d in (-0.014, 0.014):
                for k in range(0, 8, 2):
                    add_face(model, [f.world(pts[0][0], q + d, pts[0][1]),
                                     *[f.world(x1, q + d, z1)
                                       for x1, z1 in pts[k + 1:k + 4][:3]]],
                             dark, outward=f.world(x, q, r))
            for (x0, z0), (x1, z1) in zip(pts, pts[1:] + pts[:1]):
                add_face(model, [f.world(x0, q - 0.014, z0),
                                 f.world(x0, q + 0.014, z0),
                                 f.world(x1, q + 0.014, z1),
                                 f.world(x1, q - 0.014, z1)], dark,
                         outward=f.world(x, q, r))
    add_block(model, f, -0.2, 0.1, -0.07, 0.07, 0.05, 0.19, red)
    add_block(model, f, -0.17, 0.02, -0.06, 0.06, 0.19, 0.215, (230, 190, 70))
    add_block(model, f, 0.04, 0.15, -0.055, 0.055, 0.17, 0.27, (92, 120, 142),
              top_shader=None)
    add_block(model, f, 0.03, 0.16, -0.06, 0.06, 0.27, 0.285, red)
    add_beam(model, f.world(0.15, 0, 0.12), f.world(0.24, 0, 0.05), 0.06, red)
    add_block(model, f, 0.23, 0.27, -0.2, 0.2, 0.01, 0.07, (216, 180, 60))
    for k in range(5):
        t = 2 * math.pi * k / 5
        add_beam(model, f.world(0.3 + 0.045 * math.cos(t), -0.19,
                                0.075 + 0.045 * math.sin(t)),
                 f.world(0.3 + 0.045 * math.cos(t), 0.19,
                         0.075 + 0.045 * math.sin(t)), 0.012, red)
    add_beam(model, f.world(-0.05, 0.07, 0.2), f.world(-0.12, 0.28, 0.27),
             0.022, red)


def scarecrow(model, fr, s, p):
    add_beam(model, fr.world(s, p, 0), fr.world(s, p, 0.24), 0.018, TIMBER)
    add_beam(model, fr.world(s, p - 0.1, 0.19), fr.world(s, p + 0.1, 0.19),
             0.03, (60, 90, 150))
    add_block(model, fr, s - 0.022, s + 0.022, p - 0.035, p + 0.035, 0.1, 0.2,
              (60, 90, 150))
    add_spheroid(model, fr, s, p, 0.24, 0.028, (222, 190, 130), rings=4, n=8)
    add_frustum(model, fr, s, p, 0.05, 0.045, 0.255, 0.262, (90, 70, 44), n=8)
    add_frustum(model, fr, s, p, 0.026, 0.02, 0.262, 0.295, (90, 70, 44), n=8)


def barn(model, fr, s0, s1, p0, p1, eave, ridge, boards, roof):
    pitched(model, fr, s0, s1, p0, p1, eave, ridge,
            sheeting(fr, boards, pitch=0.045, depth=0.2), roof,
            wall_colour=boards, tiles=seams)
    mid = (p0 + p1) / 2
    dock_door(model, fr, (s1, mid - 0.13), (s1, mid + 0.13), (-1, 0), h=0.24,
              colour=shade(boards, 0.6))


def rails(model, fr, *runs, colour=(122, 90, 60), h=0.11):
    fence(model, [(fr.world(*a, 0)[:2], fr.world(*b, 0)[:2])
                  for a, b in runs], colour, h=h)


def edge_runs(hs, hp, gate, inset=0.06):
    """The plot's edge but for the `gate` `(p0, p1)` in the front."""
    a, b = hs - inset, hp - inset
    return (((a, gate[0]), (a, -b)), ((a, -b), (-a, -b)), ((-a, -b), (-a, b)),
            ((-a, b), (a, b)), ((a, b), (a, gate[1])))


# --- Cornfield ----------------------------------------------------------------

def cornfield():
    model = Model()
    fr, hs, hp = PLOT
    zone = (-1.75, 1.45, -1.5, 1.05)
    ground(model, furrows(fr, (184, 150, 84), zone, tracks=(
        (2.0, 1.32, -1.8, 1.32, 0.13, EARTH), (2.0, -1.2, 1.6, -1.2, 0.1, EARTH),
        (1.68, 1.35, 1.68, -1.5, 0.09, EARTH)), discs=(
            (1.62, 1.3, 0.2, EARTH),)), DIMS, plot_corners(fr, hs, hp))

    # The harvested swath: an L along the front and a bay eaten in.
    def standing(s, p):
        return s < 0.72 and not (-0.62 < p < -0.18 and s > -0.45)
    crop(model, fr, -1.75, 1.45, -1.5, 1.05, 0.21, ripe_corn(fr, 0.2),
         keep=standing, seed=1)
    stubble = yard(fr, (206, 172, 96), blotch=0.4)
    crop(model, fr, -1.75, 1.45, -1.5, 1.05, 0.028, stubble, gap=0.6,
         keep=lambda s, p: not standing(s, p), seed=2)
    combine(model, fr, -0.12, -0.4, 180)
    # The tractor waits with its trailer of cobs.
    f = along(fr, 0.95, -0.35, 90)
    tractor(model, f, 0, 0, (48, 128, 56))
    add_block(model, f, -0.36, -0.12, -0.06, 0.06, 0.04, 0.1, (190, 60, 44))
    add_block(model, f, -0.345, -0.135, -0.048, 0.048, 0.1, 0.13,
              (238, 200, 62))
    for x in (-0.31, -0.17):
        for q in (-0.062, 0.062):
            add_block(model, f, x - 0.022, x + 0.022, q - 0.008, q + 0.008, 0,
                      0.044, (44, 42, 42))
    add_beam(model, f.world(-0.12, 0, 0.05), f.world(-0.06, 0, 0.05), 0.014,
             (60, 58, 56))
    tractor(model, along(fr, 1.7, 0.5, 90), 0, 0, (196, 44, 36))
    # Corn crib and shed on the track at the right.
    barn(model, fr, -1.7, -1.1, 1.18, 1.6, 0.28, 0.42, TIMBER, (126, 120, 112))
    silo(model, fr, -0.85, 1.48, 0.13, 0.62, (188, 192, 194), n=16)
    for k in range(3):
        heap(model, fr, 0.35 + 0.28 * k, 1.55, 0.12, 0.1, (236, 196, 60))
    scarecrow(model, fr, 1.12, 0.4)
    scarecrow(model, fr, -1.9, -0.6)
    rails(model, fr, *edge_runs(hs, hp, (1.12, 1.55)))
    for k, (s, p, h) in enumerate(((1.8, -1.52, 0.75), (-0.4, 1.58, 0.6),
                                   (-1.82, 0.5, 0.65), (1.78, -0.6, 0.42))):
        leafy(model, fr, s, p, h, seed=k)
    for s, p in ((1.8, 0.9), (1.82, 0.05), (1.45, 1.58), (0.0, 1.62)):
        shrub(model, fr, s, p, 0.08)
    person(model, fr, 1.2, -0.75, k=1)
    person(model, fr, 1.6, 0.85, k=3)
    return model


# --- Cotton field -------------------------------------------------------------

def cotton_field():
    model = Model()
    fr, hs, hp = PLOT
    zone = (-0.55, 1.75, -1.5, 1.45)
    ground(model, furrows(fr, (150, 104, 68), zone, row=0.118, tracks=(
        (-0.72, -1.7, -0.72, 1.7, 0.1, EARTH), (-0.72, -0.35, -1.3, -0.35, 0.12,
                                                EARTH),
        (2.0, -0.05, -0.7, -0.05, 0.12, EARTH)), discs=(
            (-1.0, -0.3, 0.32, EARTH),)), DIMS, plot_corners(fr, hs, hp))
    bolls = cotton_leaf(fr)
    crop(model, fr, *zone, 0.12, bolls, row=0.118, plant=0.06, gap=0.32,
         keep=lambda s, p: abs(p + 0.05) > 0.14 and not (p > 0.85 and s > 0.7),
         seed=3)
    crop(model, fr, 0.7, 1.75, 0.86, 1.45, 0.05, yard(
        fr, (150, 134, 66), blotch=0.4), row=0.118, plant=0.08, gap=0.55,
        seed=4)
    # Farmhouse in brick, barn, shed and gin.
    brick = (168, 92, 70)
    side = along(fr, 0, 0, 90)
    pitched(model, side, -1.5, -0.75, 1.15, 1.6, 0.42, 0.68, windows(
        fr, masonry(fr, brick), GLASS, WHITE, t=0.18, z=0.21, z0=0.0, w=0.45,
        h=0.5, sill=0.3), (124, 126, 130), wall_colour=brick)
    add_block(model, fr, -1.42, -1.33, -1.0, -0.9, 0.55, 0.8, brick,
              side_shader=masonry(fr, brick))
    for p in (-1.35, -1.12, -0.89):
        add_beam(model, fr.world(-1.02, p, 0), fr.world(-1.02, p, 0.2), 0.016,
                 WHITE)
    add_face(model, [fr.world(-1.16, -1.42, 0.27), fr.world(-1.16, -0.82, 0.27),
                     fr.world(-0.99, -0.82, 0.2), fr.world(-0.99, -1.42, 0.2)],
             (124, 126, 130), outward=fr.world(-1.1, -1.1, -1))
    barn(model, fr, -1.75, -1.0, 0.05, 0.6, 0.4, 0.68, (156, 84, 58),
         (110, 104, 100))
    pitched(model, side, 0.85, 1.4, 1.2, 1.55, 0.24, 0.36,
            sheeting(fr, TIMBER, pitch=0.045, depth=0.2), (150, 148, 144),
            wall_colour=TIMBER, tiles=seams)
    # Pressed bales before the shed, a wagon of loose cotton.
    for i in range(3):
        for k in range(2 - (i == 2)):
            add_block(model, fr, -1.02, -0.88, 0.86 + 0.17 * i, 1.0 + 0.17 * i,
                      0.09 * k, 0.09 * k + 0.085, (238, 236, 226),
                      side_shader=yard(fr, (226, 222, 208), blotch=0.3))
    f = along(fr, 0.35, -0.05, 180)
    tractor(model, f, 0, 0)
    add_block(model, f, -0.36, -0.12, -0.065, 0.065, 0.04, 0.12, TIMBER)
    add_block(model, f, -0.345, -0.135, -0.055, 0.055, 0.12, 0.15,
              (244, 242, 234))
    for x in (-0.31, -0.17):
        for q in (-0.068, 0.068):
            add_block(model, f, x - 0.022, x + 0.022, q - 0.008, q + 0.008, 0,
                      0.044, (44, 42, 42))
    motorcar(model, fr, -0.88, -0.55, (70, 96, 130), a=90, kind="old")
    rails(model, fr, *edge_runs(hs, hp, (-0.25, 0.15)))
    for k, (s, p, h) in enumerate(((-1.8, -1.55, 0.85), (-1.8, -0.4, 0.75),
                                   (-1.8, 0.85, 0.7), (-0.75, -1.58, 0.55),
                                   (-1.3, 1.62, 0.5), (1.85, 1.58, 0.45))):
        leafy(model, fr, s, p, h, seed=k + 5)
    fir(model, fr, -1.75, -0.12, 0.8)
    for s, p in ((-0.9, -1.4), (-0.92, -0.85), (1.86, -1.6), (-0.85, 0.12)):
        shrub(model, fr, s, p, 0.07)
    rng = random.Random(4)
    for k in range(7):
        person(model, fr, rng.uniform(-0.2, 1.6), rng.choice((-0.11, 0.02)),
               k=k)
    return model


SITES = {
    "cornfield": Site("cornfield", DIMS, cornfield, PLOT),
    "cotton_field": Site("cotton_field", DIMS, cotton_field, PLOT),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
