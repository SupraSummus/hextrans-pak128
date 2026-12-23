"""City buildings for the hex grid, one tile each, and their bake.

pak128 has well over a thousand city buildings, each a hand-drawn
square sprite, so a family of them bakes in one pass from a description
of each.  `measured` builds what `cityhouses/measure.py` read off the
original.  The families not measured yet (`hex_blocks`, `hex_work`) make
one up from the building's `.dat`, level, climates and year, and `pick`,
a choice keyed to its name.

A city building turns to face its road on any of the six hex sides:
`stadt_t::orient_city_building` uses layouts 0..5 of an 8-layout
building as S, SE, N, NW, NE, SW (`ribi_t::layout_to_ribi`).  The
bake renders those six and points layouts 6 and 7 at 0 and 1.
Season 1, where the `.dat` has one, is winter: snow on the roofs and
the ground.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from .bespoke import bake_atlas
from .blocks import hip
from .building import composite, ground_cell, render_tiles
from .building_kit import (AMBIENT, STOREY, edit_dat, rewrite_images,
                           wall_quad)
from .hex_synth import HexGeom
from .plot import PLOT, Look
from .render import Model
from .shaders import (facade_shader, grid_shader, ground_shader,
                      speckle_shader)
from .square_diff import View
from .solids import Frame, add_block, add_face, add_frustum, add_roof
from .textures import felt, foliage, render_coat, roofing, yard
from .trees import BROAD, SKIRTS, tree
from .way import edge_frame

FACES = ("S", "SE", "N", "NW", "NE", "SW")
SNOW = (238, 240, 244)


GLASS = (54, 64, 82)
FRAME_WHITE = (226, 224, 216)


def pick(name: str, salt: str, options):
    """One of `options`, the same every bake for the same name."""
    h = hashlib.sha1(f"{name}/{salt}".encode()).digest()
    return options[int.from_bytes(h[:4], "little") % len(options)]


def unit(name: str, salt: str) -> float:
    """A number in [0, 1), the same every bake for the same name."""
    h = hashlib.sha1(f"{name}/{salt}".encode()).digest()
    return int.from_bytes(h[:4], "little") / 2 ** 32


# --- Parts --------------------------------------------------------------------

def lot(model, fr: Frame, colour, snow: bool):
    """The ground of the tile: paving, snowed over in winter."""
    pts = [fr.world(s, p, 0.003) for s, p in
           ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    base = tuple(int(c * 0.35 + s * 0.65) for c, s in zip(colour, SNOW)) \
        if snow else colour
    add_face(model, pts, (0, 0, 0), outward=fr.world(0, 0, -1),
             shader=ground_shader(base, grain=0.12))


def walls(model, fr: Frame, s0, s1, w, z0, z1, colour, storeys, *,
          sill=0.06, pitch=0.16, glass=GLASS, frame=FRAME_WHITE,
          win_w=0.36, win_h=0.12):
    """A box's four walls from `z0` to `z1`, windowed by `facade_shader`."""
    corners = ((s1, -w), (s1, w), (s0, w), (s0, -w))
    inside = fr.world((s0 + s1) / 2, 0, (z0 + z1) / 2)
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        bays = max(2, round(math.dist(a, b) / pitch))
        add_face(model, [fr.world(*a, z0), fr.world(*b, z0),
                         fr.world(*b, z1), fr.world(*a, z1)], colour,
                 outward=inside,
                 shader=facade_shader(fr, a, b, colour, storeys, bays, sill,
                                      STOREY, glass=glass, frame=frame,
                                      h=win_h, w=win_w))


# --- Apartment blocks ---------------------------------------------------------

@dataclass(frozen=True)
class Apartment:
    storeys: int
    s0: float                   # back wall, along the frame of the front
    s1: float                   # front wall
    w: float                    # half width across
    wall: tuple[int, int, int]
    trim: tuple[int, int, int]  # plinth, cornice, balcony slabs
    rail: tuple[int, int, int] | None   # balcony fronts, None for none
    stair: tuple[int, int, int]         # the glazed stair strip in front
    roof: str = "flat"          # flat or hip
    roof_colour: tuple[int, int, int] = (96, 96, 100)
    wing: float = 0.0           # a lower wing to one side, its depth
    snow: bool = False


def apartment(a: Apartment, face: str) -> Model:
    model = Model()
    fr = edge_frame(face)
    lot(model, fr, (150, 146, 138), a.snow)
    top = a.storeys * STOREY + 0.06
    walls(model, fr, a.s0, a.s1, a.w, 0.0, top, a.wall, a.storeys)
    add_block(model, fr, a.s0 - 0.01, a.s1 + 0.01, -a.w - 0.01, a.w + 0.01,
              0.0, 0.06, a.trim)
    # The stair strip up the front, glazed, with the door at its foot.
    wall_quad(model, fr, (a.s1, -0.06), (a.s1, 0.06), 0.0, top - 0.04,
              0.01, a.stair, (-1, 0))
    wall_quad(model, fr, (a.s1, -0.04), (a.s1, 0.04), 0.0, 0.16, 0.014,
              (70, 54, 44), (-1, 0))
    if a.rail:
        balconies(model, fr, a)
    roof(model, fr, a, top)
    if a.wing:
        wing(model, fr, a)
    return model


def balconies(model, fr: Frame, a: Apartment):
    """A slab and a front at each storey on the front and the left side,
    either side of the stair strip."""
    depth = 0.07
    for k in range(1, a.storeys):
        z = k * STOREY + 0.06
        for p0, p1 in ((-a.w + 0.04, -0.1), (0.1, a.w - 0.04)):
            add_block(model, fr, a.s1, a.s1 + depth, p0, p1, z - 0.012, z,
                      a.trim)
            add_block(model, fr, a.s1 + depth - 0.012, a.s1 + depth, p0, p1,
                      z, z + 0.07, a.rail)
        s0, s1 = a.s0 + 0.05, a.s1 - 0.05
        add_block(model, fr, s0, s1, -a.w - depth, -a.w, z - 0.012, z, a.trim)
        add_block(model, fr, s0, s1, -a.w - depth, -a.w - depth + 0.012, z,
                  z + 0.07, a.rail)


def roof(model, fr: Frame, a: Apartment, top):
    colour = SNOW if a.snow else a.roof_colour
    if a.roof == "hip":
        add_block(model, fr, a.s0 - 0.02, a.s1 + 0.02, -a.w - 0.02, a.w + 0.02,
                  top - 0.03, top, a.trim)
        hip(model, fr, a.s0, a.s1, a.w, top, 0.22, colour)
        return
    add_block(model, fr, a.s0 - 0.015, a.s1 + 0.015, -a.w - 0.015,
              a.w + 0.015, top, top + 0.04, a.trim)
    add_block(model, fr, a.s0 + 0.02, a.s1 - 0.02, -a.w + 0.02, a.w - 0.02,
              top + 0.005, top + 0.03, colour)
    # Lift house over the stair.
    add_block(model, fr, a.s1 - 0.2, a.s1 - 0.04, -0.1, 0.1, top, top + 0.1,
              a.wall)
    add_block(model, fr, a.s1 - 0.21, a.s1 - 0.03, -0.11, 0.11, top + 0.1,
              top + 0.12, SNOW if a.snow else a.trim)


def wing(model, fr: Frame, a: Apartment):
    """A lower wing off the right side."""
    storeys = max(2, a.storeys // 2)
    top = storeys * STOREY + 0.06
    p0, p1 = a.w, a.w + a.wing
    s0, s1 = a.s1 - 0.5, a.s1 - 0.05
    wing_fr = Frame(fr.u, origin=fr.world(0, (p0 + p1) / 2, 0)[:2])
    walls(model, wing_fr, s0, s1, (p1 - p0) / 2, 0.0, top, a.wall, storeys)
    add_block(model, fr, s0 - 0.015, s1 + 0.015, p0, p1 + 0.015, top,
              top + 0.035, a.trim)
    add_block(model, fr, s0 + 0.02, s1 - 0.02, p0 + 0.02, p1 - 0.02,
              top + 0.005, top + 0.025, SNOW if a.snow else a.roof_colour)


# --- Measured buildings ---------------------------------------------------------

TILE = 2 * PLOT     # what a side of pak128's square tile becomes
LOW = 0.04          # a lower block is ground, not a building
SUNK = 0.03         # a roof behind a parapet, and the parapet's width


def leafy(rgb) -> bool:
    r, g, b = rgb
    return g > 0.9 * r and b < 0.75 * g


def hedge(block) -> bool:
    return "roof" not in block and "foot" not in block \
        and block["z"] < 0.8 and leafy(block["top"])


def measured(spec: dict, face: str, snow: bool = False,
             to_hex: bool = True) -> Model:
    """The building `spec` describes, as `cityhouses/measure.py` read it
    off the original.  A plot paved all over is carried on `to_hex`,
    where the neighbours' paving goes on; a garden ends where the
    original's does."""
    model = Model()
    fr = edge_frame(face)
    look = Look(snow, to_hex)
    for i, b in enumerate(spec["blocks"]):
        # Where two share a wall or a top, the first is seen.
        s0, s1, p0, p1 = (TILE * v + d * i for v, d in zip(
            b["plan"], (4e-4, -4e-4, 4e-4, -4e-4)))
        z = max(TILE * b["z"], 0.012) - 4e-4 * i
        if b["z"] <= LOW and "roof" not in b:
            if min(s1, -s0, p1, -p0) > 0.9 * PLOT and not leafy(b["top"]) \
                    and max(b["top"]) < 1.3 * min(b["top"]):
                s0, s1, p0, p1 = (look.out(math.copysign(PLOT, v))
                                  for v in (s0, s1, p0, p1))
            colour = look.lawn(b["top"])
            add_block(model, fr, s0, s1, p0, p1, 0.0, z, colour,
                      top_shader=yard(fr, colour, setts=None if leafy(
                          b["top"]) else 0.07))
        else:
            beside = [_edges(o) for o in spec["blocks"] if o is not b
                      and o["z"] > b["z"] - SUNK]
            _block(model, fr, b, (s0, s1, p0, p1), z, look, beside)
    for t in spec["trees"]:
        _tree(model, fr, t, snow)
    return model


def square_view(path: str, spec: dict, view: int) -> View:
    """The model over the original's layout `view`, a quarter turn
    from the one before."""
    return View(path, partial(measured, spec, "S", to_hex=False),
                90.0 * view, TILE, view)


def _edges(b: dict) -> tuple[float, ...]:
    return tuple(TILE * v for v in b["plan"])


def _block(model, fr: Frame, b: dict, plan, z, look: Look, beside):
    """A box and its roof; `beside` are the plans of the blocks as high."""
    s0, s1, p0, p1 = plan
    roof, wall = b.get("roof", "flat"), b["wall"]
    foot = TILE * b.get("foot", 0.0)
    colour = look.roof(b["top"])
    if roof == "round":
        middle, r = ((s0 + s1) / 2, (p0 + p1) / 2), (s1 - s0) / 2
        add_frustum(model, fr, *middle, r, r, foot, z, wall, n=16,
                    side_shader=render_coat(fr, wall),
                    top_shader=felt(fr, colour))
        return
    if roof == "balcony":
        storey, w = TILE * b["rise"], 0.02
        floor = tuple(0.55 * c for c in wall)
        # On the front or the back, and no rail against the wall.
        outer = s1 - w if s0 + s1 > 0 else s0
        rails = ((outer, outer + w, p0, p1),
                 (s0, s1, p0, p0 + w), (s0, s1, p1 - w, p1))
        while z > storey:
            low = z - 0.45 * storey
            add_block(model, fr, *plan, low, low + w, floor, side_color=wall)
            for rail in rails:
                add_block(model, fr, *rail, low + w, z, wall)
            z -= storey
        return
    leaves = hedge(b) and foliage(b["top"], 0.05, snow=look.snow)
    corners = {"S": ((s1, p0), (s1, p1)), "E": ((s1, p1), (s0, p1)),
               "N": ((s0, p1), (s0, p0)), "W": ((s0, p0), (s1, p0))}
    if "parapet" in b:
        z -= TILE * SUNK
        for side in corners:
            _parapet(model, fr, side, plan, z, b, look, beside)
    inside = fr.world((s0 + s1) / 2, (p0 + p1) / 2, z / 2)
    for side, (c, d) in corners.items():
        add_face(model, [fr.world(*c, foot), fr.world(*d, foot),
                         fr.world(*d, z), fr.world(*c, z)], wall, outward=inside,
                 shader=leaves or _wall(fr, c, d, b, side))
    if roof == "flat":
        add_face(model, [fr.world(*c, z) for c, _ in corners.values()],
                 colour, outward=inside,
                 shader=leaves or felt(fr, colour))
        return
    top, o = z + TILE * b["rise"], 0.02
    along_s = roof == "gable_s" or roof == "hip" and s1 - s0 > p1 - p0
    # The ridge runs along `a` of the frame that has it for its axis.
    if along_s:
        rf, a0, a1, w = Frame(fr.u, fr.world(0, (p0 + p1) / 2, 0)[:2]), \
            s0, s1, (p1 - p0) / 2
    else:
        rf, a0, a1, w = Frame(fr.v, fr.world((s0 + s1) / 2, 0, 0)[:2]), \
            p0, p1, (s1 - s0) / 2
    cut = w if roof == "hip" else 0.0
    ridge = [rf.world(a0 + cut, 0, top), rf.world(a1 - cut, 0, top)]
    if roof == "hip":
        o = 0.0
    for q in (-w, w):
        low = z - o * (top - z) / w
        out = q + math.copysign(o, q)
        add_face(model, [rf.world(a0, out, low), rf.world(a1, out, low),
                         ridge[1], ridge[0]], colour, outward=inside,
                 shader=roofing(rf, colour))
    for a, r in ((a0, ridge[0]), (a1, ridge[1])):
        end = [rf.world(a, -w, z), rf.world(a, w, z), r]
        if roof == "hip":
            turned = Frame(rf.v, rf.world(a, 0, 0)[:2])
            add_face(model, end, colour, outward=inside,
                     shader=roofing(turned, colour))
        else:
            add_face(model, end, wall, outward=inside,
                     shader=render_coat(fr, wall))


def _parapet(model, fr: Frame, side: str, plan, z, b: dict, look: Look,
             beside):
    """The strip round a flat roof at `z` on one side, but not where the
    roof goes on in a block of `beside`."""
    s0, s1, p0, p1 = plan
    w = TILE * SUNK
    s0, s1 = {"S": (s1 - w, s1), "N": (s0, s0 + w)}.get(side, (s0, s1))
    p0, p1 = {"E": (p1 - w, p1), "W": (p0, p0 + w)}.get(side, (p0, p1))
    along_p = side in "SN"
    free = [(p0, p1) if along_p else (s0, s1)]
    for a0, a1, b0, b1 in beside:
        if not along_p:
            a0, a1, b0, b1, at = b0, b1, a0, a1, (p0 + p1) / 2
        else:
            at = (s0 + s1) / 2
        if a0 < at < a1:
            free = [q for c, d in free
                    for q in ((c, min(d, b0 + w)), (max(c, b1 - w), d))
                    if q[1] - q[0] > 0.01]
    for c, d in free:
        strip = (s0, s1, c, d) if along_p else (c, d, p0, p1)
        add_block(model, fr, *strip, z, z + w, look.roof(b["parapet"]),
                  side_color=b["wall"])


def _wall(fr: Frame, c, d, b: dict, side: str):
    grid, panels = (b.get(k, {}).get(side) for k in ("windows", "panels"))
    if not grid and not panels:
        return render_coat(fr, b["wall"])
    grid = {k: [(TILE * v, TILE * w) for v, w in grid[k]]
            if k in ("cols", "rows") else grid[k] for k in grid or ()}
    return grid_shader(fr, c, d, b["wall"], grid, [
        (*(TILE * v for v in p[:4]), p[4]) for p in panels or ()])


def _tree(model, fr: Frame, t: dict, snow):
    s, p, r, h = (TILE * v for v in (*t["at"], t["r"], t["h"]))
    fir = t["kind"] == "fir"
    tree(model, fr, s, p, h, r, t["colour"], SKIRTS if fir else BROAD,
         foot=0.1 if fir else 0.14, evergreen=fir, snow=snow)


# --- Shops and offices --------------------------------------------------------

CARS = ((190, 40, 40), (230, 230, 226), (60, 90, 160), (220, 200, 60),
        (80, 80, 86), (90, 130, 80))


def parked_car(model, fr: Frame, s, p, colour):
    add_block(model, fr, s - 0.05, s + 0.05, p - 0.09, p + 0.09, 0.012,
              0.045, colour, side_color=tuple(int(c * 0.78) for c in colour))
    add_block(model, fr, s - 0.04, s + 0.04, p - 0.05, p + 0.035, 0.045,
              0.075, (70, 86, 104))


@dataclass(frozen=True)
class Shop:
    storeys: int                # 1: a shop; more: flats over a shop
    s0: float
    s1: float
    w: float
    wall: tuple[int, int, int]
    awning: tuple[int, int, int]
    sign: tuple[int, int, int]
    roof: str = "flat"          # flat or hip
    roof_colour: tuple[int, int, int] = (110, 110, 114)
    parking: bool = True
    seed: str = ""
    snow: bool = False


def shop(h: Shop, face: str) -> Model:
    model = Model()
    fr = edge_frame(face)
    lot(model, fr, (110, 110, 114) if h.parking else (160, 154, 144), h.snow)
    ground = STOREY * 1.15
    top = ground + (h.storeys - 1) * STOREY + 0.03
    # The shop: glass along the front and half the sides, a band above.
    add_block(model, fr, h.s0, h.s1, -h.w, h.w, 0.0, ground, h.wall,
              side_shader=speckle_shader(h.wall))
    for a, b, inward in (((h.s1, -h.w + 0.03), (h.s1, h.w - 0.03), (-1, 0)),
                         ((h.s1 - 0.03, -h.w), ((h.s0 + h.s1) / 2, -h.w),
                          (0, 1))):
        wall_quad(model, fr, a, b, 0.02, ground - 0.07, 0.006,
                  (150, 186, 210), inward)
    wall_quad(model, fr, (h.s1, -0.05), (h.s1, 0.05), 0.0, ground - 0.07,
              0.01, (60, 70, 80), (-1, 0))
    if h.storeys > 1:
        walls(model, fr, h.s0, h.s1, h.w, ground, top, h.wall, h.storeys - 1,
              sill=ground)
    # Awning over the shop window, a sign board above it.
    add_roof(model, fr, h.s1, h.s1 + 0.12, -h.w + 0.02, h.w - 0.02,
             ground - 0.05, ground - 0.1, 0.012,
             SNOW if h.snow else h.awning)
    add_block(model, fr, h.s1, h.s1 + 0.015, -h.w * 0.7, h.w * 0.7,
              ground - 0.02, ground + 0.06, h.sign)
    roof_top = top if h.storeys > 1 else ground
    colour = SNOW if h.snow else h.roof_colour
    if h.roof == "hip":
        hip(model, fr, h.s0, h.s1, h.w, roof_top, 0.18, colour)
    else:
        add_block(model, fr, h.s0 - 0.015, h.s1 + 0.015, -h.w - 0.015,
                  h.w + 0.015, roof_top, roof_top + 0.035, (200, 196, 186))
        add_block(model, fr, h.s0 + 0.02, h.s1 - 0.02, -h.w + 0.02,
                  h.w - 0.02, roof_top + 0.005, roof_top + 0.025, colour)
        add_block(model, fr, h.s0 + 0.1, h.s0 + 0.25, -0.1, 0.1, roof_top,
                  roof_top + 0.07, (150, 152, 156))
    if h.parking:
        for k, q in enumerate((-0.45, -0.15, 0.15, 0.45)):
            if unit(h.seed, f"car{k}") < 0.7:
                parked_car(model, fr, h.s1 + 0.3, q,
                           pick(h.seed, f"carc{k}", CARS))
    return model


@dataclass(frozen=True)
class Office:
    storeys: int
    s0: float
    s1: float
    w: float
    wall: tuple[int, int, int]      # piers and spandrels
    glass: tuple[int, int, int]
    ribbon: bool = False            # continuous window bands
    crown: tuple[int, int, int] | None = None   # a coloured top storey
    snow: bool = False


def office(o: Office, face: str) -> Model:
    model = Model()
    fr = edge_frame(face)
    lot(model, fr, (168, 164, 156), o.snow)
    top = o.storeys * STOREY + 0.08
    walls(model, fr, o.s0, o.s1, o.w, 0.0, top, o.wall, o.storeys,
          sill=0.08, pitch=0.12 if o.ribbon else 0.14, glass=o.glass,
          frame=o.glass if o.ribbon else FRAME_WHITE,
          win_w=0.96 if o.ribbon else 0.6, win_h=0.14)
    # Glazed entrance hall across the front.
    wall_quad(model, fr, (o.s1, -o.w * 0.6), (o.s1, o.w * 0.6), 0.0, 0.08,
              0.01, (60, 70, 80), (-1, 0))
    if o.crown:
        add_block(model, fr, o.s0 - 0.01, o.s1 + 0.01, -o.w - 0.01, o.w + 0.01,
                  top - STOREY, top, o.crown)
    add_block(model, fr, o.s0 - 0.015, o.s1 + 0.015, -o.w - 0.015,
              o.w + 0.015, top, top + 0.04, o.wall)
    add_block(model, fr, o.s0 + 0.02, o.s1 - 0.02, -o.w + 0.02, o.w - 0.02,
              top + 0.005, top + 0.03, SNOW if o.snow else (120, 120, 124))
    add_block(model, fr, o.s0 + 0.15, o.s0 + 0.45, -0.18, 0.18, top,
              top + 0.12, (150, 152, 156))
    return model


# --- Workshops and works ------------------------------------------------------

DRUMS = ((60, 90, 150), (170, 60, 40), (90, 120, 70))


@dataclass(frozen=True)
class Works:
    storeys: int
    s0: float
    s1: float
    w: float
    wall: tuple[int, int, int]
    roof: str = "gable"         # gable, sawtooth or flat
    roof_colour: tuple[int, int, int] = (96, 96, 100)
    chimney: float = 0.0        # its height, 0 for none
    tank: bool = False
    yard: bool = True           # crates and drums in front
    seed: str = ""
    snow: bool = False


def works(h: Works, face: str) -> Model:
    from .building_kit import Palette
    from .factory_kit import chimney, crate_stack, cylinder, sawtooth_roof
    model = Model()
    fr = edge_frame(face)
    lot(model, fr, (140, 134, 122), h.snow)
    top = h.storeys * STOREY + 0.06
    walls(model, fr, h.s0, h.s1, h.w, 0.0, top, h.wall, h.storeys,
          sill=0.06, pitch=0.13, win_w=0.5, win_h=0.13)
    # A goods door in the front.
    wall_quad(model, fr, (h.s1, -0.12), (h.s1, 0.12), 0.0, 0.2, 0.01,
              (84, 80, 76), (-1, 0))
    colour = SNOW if h.snow else h.roof_colour
    pal = Palette(wall=h.wall, trim=h.wall, roof=colour,
                  glass=(150, 180, 200))
    if h.roof == "sawtooth":
        sawtooth_roof(model, fr, h.s0, h.s1, -h.w, h.w, top, pal, teeth=3,
                      rise=0.12)
    elif h.roof == "gable":
        inside = fr.world((h.s0 + h.s1) / 2, 0, top)
        for side in (-1, 1):
            add_roof(model, fr, h.s0 - 0.03, h.s1 + 0.03, side * (h.w + 0.03),
                     0.0, top, top + 0.16, 0.02, colour,
                     shader=speckle_shader(colour))
        for s in (h.s0, h.s1):
            add_face(model, [fr.world(s, -h.w, top), fr.world(s, h.w, top),
                             fr.world(s, 0, top + 0.16)], h.wall,
                     outward=inside)
    else:
        add_block(model, fr, h.s0 - 0.015, h.s1 + 0.015, -h.w - 0.015,
                  h.w + 0.015, top, top + 0.035, h.wall)
        add_block(model, fr, h.s0 + 0.02, h.s1 - 0.02, -h.w + 0.02,
                  h.w - 0.02, top + 0.005, top + 0.025, colour)
    if h.chimney:
        chimney(model, fr, h.s0 + 0.12, h.w - 0.1, h.chimney, r0=0.05,
                r1=0.035)
    if h.tank:
        cylinder(model, fr, h.s1 + 0.25, -h.w + 0.12, 0.12, 0.0, 0.32,
                 (200, 200, 196), roof="cone")
    if h.yard:
        crate_stack(model, fr, h.s1 + 0.25, h.w - 0.1, n=2)
        for k in range(3):
            q = -0.05 + 0.08 * k
            cylinder(model, fr, h.s1 + 0.3 + 0.03 * (k % 2), q, 0.03, 0.0,
                     0.08, pick(h.seed, f"drum{k}", DRUMS), n=8)
    return model


# --- Bake ---------------------------------------------------------------------

def layout_face(layout: int) -> int:
    """The face a layout shows: 0..5 their own, 6 and 7 those of 0, 1."""
    return layout if layout < 6 else layout - 6


def bake_city(models: list[list[Model]], out_png: Path, layouts: int
              ) -> list[str]:
    """Write the atlas of a one-tile city building, `models[season][face]`
    over the six faces, a column per face and a row per season and
    height; return the `.dat` image lines for `layouts` layouts."""
    stacks = [[render_tiles(m, (1, 1), levels=6, ambient=AMBIENT)[(0, 0)]
               for m in row]
              for row in models]
    heights = max(len(s) for row in stacks for s in row)
    blank = np.zeros_like(stacks[0][0][0])
    entries, lines = [], []
    for season, row in enumerate(stacks):
        for z in range(heights):
            for face, s in enumerate(row):
                entries.append((f"[{face}][{z}][{season}]",
                                lambda c=(s[z] if z < len(s) else blank): c))
    bake_atlas(out_png=out_png, entries=entries, cols_per_row=len(FACES),
               palette=True, verbose=False)
    for season, row in enumerate(stacks):
        for layout in range(layouts):
            face = layout_face(layout)
            for z in range(len(row[face])):
                lines.append(f"BackImage[{layout}][0][0][{z}][0][{season}]="
                             f"{out_png.stem}.{season * heights + z}.{face}")
    return lines


def city_buildings(dat: Path) -> list[dict[str, str]]:
    """The `key=value` fields of each building in `dat` (keys
    lower-case), with `seasons`: how many its images have."""
    out = []
    text = dat.read_text(errors="replace")
    for block in re.split(r"(?im)^\s*obj\s*=", text)[1:]:
        if not block.strip().lower().startswith("building"):
            continue
        f = {}
        for line in block.splitlines():
            m = re.match(r"^\s*([A-Za-z_]+)\s*=\s*(.*?)\s*$", line)
            if m:
                f.setdefault(m.group(1).lower(), m.group(2))
        keys = re.findall(r"(?im)^\s*backimage((?:\[\d+\])+)", block)
        f["seasons"] = str(1 + max((int(re.findall(r"\d+", k)[5])
                                     for k in keys if k.count("[") >= 6),
                                    default=0))
        out.append(f)
    return out


IMAGE_LINE = re.compile(r"^\s*(back|front)image\[", re.I)
SEASON_COMMENT = re.compile(r"^\s*#\s*(summer|winter)\s*$", re.I)


def rewrite_city_dat(dat: Path, lines: list[str]) -> None:
    """Replace the image block (and its season comments) of the only
    building in `dat`."""
    def edit(old):
        out, done = [], False
        for line in old:
            if IMAGE_LINE.match(line) or SEASON_COMMENT.match(line):
                if not done:
                    out += lines
                    done = True
                continue
            out.append(line)
        return out
    edit_dat(dat, edit)


class Family:
    """The buildings of some folders of `cityhouses`, and the `specs.json`
    beside their scene that says what each looks like."""

    def __init__(self, scene: str, *folders: str):
        self.home = Path(scene).resolve().parent
        self.folders = [self.home.parent / f for f in folders]

    @functools.cached_property
    def specs(self) -> dict[str, dict]:
        return json.loads((self.home / "specs.json").read_text())

    def buildings(self) -> list[tuple[Path, dict[str, str]]]:
        """Each building's `.dat` and its fields."""
        return [(dat, f) for folder in self.folders
                for dat in sorted(folder.glob("*.dat"))
                for f in city_buildings(dat)]

    def square_views(self):
        """What `tools.threed.square_diff` compares: the views each spec
        was read from."""
        for dat, f in self.buildings():
            path = dat.relative_to(self.home.parents[1]) / f["name"]
            spec = self.specs[f["name"]]
            for view in spec["views"]:
                yield square_view(str(path), spec, view)

    def bake_one(self, dat: Path, f: dict[str, str]) -> None:
        models = [[measured(self.specs[f["name"]], face, season == 1)
                   for face in FACES] for season in range(int(f["seasons"]))]
        png = dat.with_name(f"{dat.stem}_hex.png")
        rewrite_images(dat, {f["name"]: bake_city(models, png, 8)})

    def preview(self, out: Path, count: int, start: int, snow: bool) -> None:
        """`count` buildings from `start`, each facing a different side."""
        grass = ground_cell(HexGeom())
        cells = [composite(render_tiles(
                     measured(self.specs[f["name"]], FACES[k % 6], snow),
                     (1, 1), levels=6, ambient=AMBIENT), grass)
                 for k, (_, f) in enumerate(
                     self.buildings()[start:start + count])]
        w = max(c.width for c in cells)
        h = max(c.height for c in cells)
        cols = 8
        sheet = Image.new("RGBA", (w * cols, h * -(-len(cells) // cols)))
        for k, c in enumerate(cells):
            sheet.alpha_composite(c, ((k % cols) * w,
                                      (k // cols) * h + h - c.height))
        sheet.save(out)

    def main(self) -> None:
        ap = argparse.ArgumentParser()
        ap.add_argument("--preview", type=Path,
                        help="write --count buildings from --start, each "
                             "facing a side, here instead of baking")
        ap.add_argument("--count", type=int, default=24)
        ap.add_argument("--start", type=int, default=0)
        ap.add_argument("--snow", action="store_true")
        a = ap.parse_args()
        if a.preview:
            self.preview(a.preview, a.count, a.start, a.snow)
            return
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            list(pool.map(self.bake_one, *zip(*self.buildings()),
                          chunksize=8))
        print(f"baked {len(self.buildings())} buildings")


def rewrite_city_building(dat: Path, name: str, lines: list[str]) -> None:
    """Give building `name` in `dat` the image lines `lines` and
    `dims=1,1,8`, dropping its old images, season comments and dims."""
    def edit(old):
        out, current, done = [], None, False
        for line in old:
            m = re.match(r"(?i)^\s*name\s*=\s*(.*?)\s*$", line)
            if m:
                current, done = m.group(1), False
                out.append(line)
                if current == name:
                    out.append("dims=1,1,8")
                continue
            if re.match(r"(?i)^\s*obj\s*=", line):
                current = None
            if current == name:
                if re.match(r"(?i)^\s*dims\s*=", line) or \
                        SEASON_COMMENT.match(line):
                    continue
                if IMAGE_LINE.match(line):
                    if not done:
                        out += lines
                        done = True
                    continue
            out.append(line)
        return out
    edit_dat(dat, edit)


def dat_fields(dat: Path) -> dict[str, str]:
    """The `key=value` lines of a one-building `.dat`, keys lower-case."""
    out = {}
    for line in dat.read_text(errors="replace").splitlines():
        m = re.match(r"^\s*([A-Za-z_]+)\s*=\s*(.*?)\s*$", line)
        if m:
            out.setdefault(m.group(1).lower(), m.group(2))
    return out


def seasons_of(dat: Path) -> int:
    idx = re.findall(r"(?im)^\s*backimage((?:\[\d+\]){6})", dat.read_text(
        errors="replace"))
    return 1 + max((int(re.findall(r"\d+", k)[5]) for k in idx), default=0)


__all__ = ["Apartment", "apartment", "bake_city", "dat_fields", "pick",
           "replace", "rewrite_city_dat", "seasons_of", "unit"]
