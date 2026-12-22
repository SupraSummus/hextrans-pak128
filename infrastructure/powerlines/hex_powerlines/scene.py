"""Powerlines for the hex grid: the line on its lattice masts, its span
over water and valleys, and the cable that runs underground with the
pit where the line goes down to it.

A tile of the line has a mast at its centre, or none on every second
one along a straight (`nomast`, engine `leitung_t::calc_image`) and
over another way (`crossing`, its wires marked by balls).
The wires hang between masts two tiles apart, so they cross every edge
at one height and one slope, whichever tile lies behind it.

A mast on a slope is taller than one image cell of the pakset, so the
Makefile packs this directory with cells of 176 px.

    python3 -m infrastructure.powerlines.hex_powerlines.scene
"""
from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import numpy as np

from tools.threed import way_topology as wt
from tools.threed.bridge import HEX_EDGES as BRIDGE_EDGES
from tools.threed.building_kit import AMBIENT, bake_keyed
from tools.threed.factory_kit import lattice_tower
from tools.threed.render import (
    GROUND, HexCamera, Material, Model, engine_z_per_step, render)
from tools.threed.shaders import ground_shader
from tools.threed.signs import AXES
from tools.threed.solids import (
    Frame, add_block, add_face, add_solid, add_spheroid)
from tools.threed.way import (
    HEX_ENTRIES, HEX_OPPOSITE_EDGE, RIBI_BIT_NAMES, edge_frame)
from tools.threed.way_bake import slope_cells
from tools.threed.way_surface import APOTHEM
from tools.threed.wires import bar, far_side, piece, runs

POWER_DIR = Path(__file__).resolve().parent.parent

STEP = engine_z_per_step(1)

STEEL = (206, 206, 200)
WIRE_RGB = (44, 92, 140)
BASE = (120, 104, 92)
RED, WHITE = (214, 24, 20), (246, 246, 246)
YELLOW, BLACK = (250, 226, 20), (30, 30, 30)
# A sign that can be read, and a pale wall that stays pale, in the shade.
SIGN, PALE = Material(glow=0.8), Material(glow=0.6)

# Where the three wires hang at a mast, beside the axis and over the
# ground, how much lower midway to the next one, and how far that is.
WIRES = ((-0.17, 0.98), (0.17, 0.98), (0.17, 0.84))
ARM = 0.2               # half the length of the arms that hold them
SAG, HALF_SPAN = 0.065, 2 * APOTHEM
MAST_TOP = 1.0


def cell(m: Model, layer: str | None = None) -> np.ndarray:
    return render(m, HexCamera(levels=2, ambient=AMBIENT), layer_filter=layer)


# --- The line -----------------------------------------------------------------

def level(x, y) -> float:
    return 0.0


def mast(m: Model, axes, foot: float = 0.0, head: float = 0.0) -> None:
    """A lattice mast from the ground at `foot` to the wires, raised by
    `head`, with a pair of arms across each of the `axes`."""
    fr, top = Frame((1.0, 0.0)), MAST_TOP + head
    spread = 0.022 + 0.09 * (top - foot)
    lattice_tower(m, fr, 0.0, 0.0, spread, 0.022, top - foot, STEEL, w=0.02,
                  z0=foot)
    for s in (-spread, spread):
        for p in (-spread, spread):
            add_block(m, fr, s - 0.022, s + 0.022, p - 0.022, p + 0.022, foot,
                      foot + 0.03, BASE)
    bar(m, fr, (0, 0, top), (0, 0, top + 0.16), 0.012, STEEL)
    for ax in axes:
        for z in sorted({head + z for _, z in WIRES}):
            bar(m, ax, (0, -ARM, z), (0, ARM, z), 0.012, STEEL)
            for tip in (-ARM, ARM):
                bar(m, ax, (0, tip, z), (0, 0, z + 0.09), 0.008, STEEL)


def wires(m: Model, edge: str, mast_s: float, lift=level,
          balls: bool = False) -> None:
    """The wires from the middle of the tile out over `edge`, slung from
    a mast `mast_s` along the way, `lift(x, y)` higher than on the
    flat, with `balls` that aircraft and ships can see."""
    fr = edge_frame(edge)
    for w, (p, z) in enumerate(WIRES):
        def at(s):
            q = far_side(fr) * p
            free = 1.0 - abs(s - mast_s) / HALF_SPAN
            return s, q, z - SAG * (1.0 - free ** 2) \
                + lift(*fr.world(s, 0.0, 0.0)[:2])
        points = [at(APOTHEM * i / 4) for i in range(5)]
        for a, b in zip(points, points[1:]):
            bar(m, fr, a, b, 0.008, WIRE_RGB)
        if balls:
            s, q, h = at(0.2 + 0.18 * w)
            add_spheroid(m, fr, s, q, h, 0.036, RED, rings=4, n=8)
            add_spheroid(m, fr, s, q, h + 0.018, 0.036, WHITE, rings=4, n=8,
                         dome=True)


def line(m: Model, edges, foot: float = 0.0, lift=level) -> None:
    """A mast on the ground at `foot` and the wires over `edges`."""
    axes = {min(e, HEX_OPPOSITE_EDGE[e]) for e in edges} or {"N"}
    mast(m, [edge_frame(e) for e in sorted(axes)], foot, lift(0.0, 0.0))
    for e in edges:
        wires(m, e, 0.0, lift)


def span(edges, *, balls: bool) -> Model:
    """The wires alone, between masts on the next tiles."""
    m = Model()
    for e in edges:
        wires(m, e, HALF_SPAN, balls=balls)
    return m


class Line(wt.CrossSection):
    """The line through a tile on its mast."""

    def paint_edges(self, model, edges) -> None:
        line(model, edges)


def bridge_end(edge: str, rise: int, drop: int) -> Model:
    """An end of the bridge that leaves over `edge`: the line climbs
    `rise` steps to it, the ground falls `drop`."""
    m = Model()
    along = edge_frame(edge).local
    line(m, (edge, HEX_OPPOSITE_EDGE[edge]), foot=-drop * STEP / 2,
         lift=lambda x, y: rise * STEP * (0.5 + along(x, y)[0]
                                          / (2 * APOTHEM)))
    return m


# --- The cable ----------------------------------------------------------------

def warning_sign(m, fr, s, p, z, h) -> None:
    """A yellow triangle `h` high on the plane `s` of the frame."""
    for k, (size, colour) in enumerate(((1.0, BLACK), (0.72, YELLOW),
                                        (0.22, BLACK))):
        r, foot = h * size, z + 0.36 * h * (1 - size)
        add_face(m, [fr.world(s + 0.004 * k, p + dp, foot + dz)
                     for dp, dz in ((-0.58 * r, 0), (0.58 * r, 0), (0, r))],
                 colour, outward=fr.world(s - 1.0, p, foot), material=SIGN)


def cable_box(m: Model) -> None:
    fr = Frame((0.5, -math.sqrt(3) / 2))
    add_block(m, fr, -0.1, 0.1, -0.17, 0.17, 0.0, 0.22, (112, 158, 214),
              side_color=(96, 140, 196))
    add_block(m, fr, -0.112, 0.112, -0.182, 0.182, 0.22, 0.235,
              (150, 188, 232))
    warning_sign(m, fr, 0.104, -0.09, 0.07, 0.1)
    for z in (0.07, 0.11, 0.15):
        add_block(m, fr, 0.1, 0.104, 0.02, 0.13, z, z + 0.015,
                  (180, 180, 176))


class Conduit(wt.CrossSection):
    """A striped cable on the ground, and the box it ends or parts at."""

    def paint_edges(self, model, edges) -> None:
        if len(edges) == 2:
            lines = [(p.start, p.end) for p in wt.curve_paths(*edges)]
        else:
            cable_box(model)
            lines = [((0.0, 0.0), edge_frame(e).world(APOTHEM, 0, 0)[:2])
                     for e in edges]
        for ends in lines:
            for k, (a, b) in enumerate(runs(*ends, 0.045)):
                fr, size = piece(a, b)
                add_block(model, fr, 0.0, size, -0.022, 0.022, 0.0, 0.04,
                          BLACK if k % 2 else YELLOW)


# --- The pit ------------------------------------------------------------------

PIT_W, WALL_T = 0.46, 0.05      # half its width, and of its walls
CONCRETE = (222, 222, 216)
# The floor and its grain, and the copings, in summer and in winter.
SEASONS = (((112, 110, 92), 0.5, (214, 214, 212)),
           ((236, 240, 246), 0.06, (250, 250, 252)))


def pit(edge: str, season: int) -> Model:
    """The pit in a double ramp that is low at `edge`: a floor level with
    it, walls up to the ramp, the cable going in by a door."""
    m = Model()
    fr = edge_frame(edge)
    floor, grain, coping = SEASONS[season]
    top, low, high, far = 2 * STEP, APOTHEM, -APOTHEM, 2.0
    back, inner = high + WALL_T, PIT_W - WALL_T

    def ramp(s):
        return min(top, top * (low - s) / (low - high))

    def face(points, below, **kw):
        """A face on the side of its points away from `below`."""
        add_face(m, [fr.world(*q) for q in points], CONCRETE,
                 outward=fr.world(*below), **kw)

    # The engine's ground, open over the pit.
    for s0, s1, p0, p1 in ((low, high, -far, -PIT_W), (low, high, PIT_W, far),
                           (high, -far, -far, far)):
        face([(s0, p0, ramp(s0)), (s0, p1, ramp(s0)), (s1, p1, ramp(s1)),
              (s1, p0, ramp(s1))], (0, 0, -9), layer=GROUND)
    face([(low, -PIT_W, 0), (low, PIT_W, 0), (high, PIT_W, 0),
          (high, -PIT_W, 0)], (0, 0, -9), shader=ground_shader(floor,
                                                               grain=grain))
    # The walls, each under a coping whose foot is down in the ground.
    for k in (-1, 1):
        face([(low, k * inner, 0), (back, k * inner, 0),
              (back, k * inner, ramp(back))], (0, 9 * k, 0), material=PALE)
        rim = [(low, k * inner), (low, k * PIT_W), (high, k * PIT_W),
               (high, k * inner)]
        add_solid(m, *([fr.world(s, p, ramp(s) + z) for s, p in rim]
                       for z in (-0.02, 0.03)), coping)
    face([(back, -PIT_W, 0), (back, PIT_W, 0), (back, PIT_W, top),
          (back, -PIT_W, top)], (-9, 0, 0), material=PALE)
    add_block(m, fr, high, back, -PIT_W, PIT_W, top - 0.02, top + 0.03, coping)
    add_block(m, fr, back, back + 0.01, -0.08, 0.08, 0.0, 0.26, (84, 66, 50))
    for p in (-0.19, 0.19):
        warning_sign(m, fr, back + 0.004, p, 0.12, 0.13)

    line(m, [edge])
    for p, z in WIRES:
        k = far_side(fr) * math.copysign(1, p)
        route = [(0.0, abs(p), z), (-0.03, 0.05, z - 0.12),
                 (-0.1, 0.09, 0.02), (back, 0.04, 0.02)]
        for (s0, p0, z0), (s1, p1, z1) in zip(route, route[1:]):
            bar(m, fr, (s0, k * p0, z0), (s1, k * p1, z1), 0.013,
                (200, 20, 20))
    return m


# --- Bake ---------------------------------------------------------------------

def way_cells(name, cs: wt.CrossSection, axis_image):
    """The images of a way: `axis_image(key, edges)` gives those of a
    `crossing` and a `nomast` tile."""
    def drawn(lay):
        m = Model()
        lay(m)
        return cell(m)

    for label, edges in [("-", ())] + HEX_ENTRIES:
        yield name, f"Image[{label}]", drawn(
            lambda m: cs.paint_edges(m, edges))
    for key in ("crossing", "nomast"):
        for label, edge in AXES:
            yield (name, f"{key}[{label}]",
                   axis_image(key, (edge, HEX_OPPOSITE_EDGE[edge])))
    for cells in slope_cells(has_double_slopes=True).values():
        for keys, lay in cells:
            image = drawn(partial(lay, cs))
            for key in keys:
                yield name, key, image


def conduit_image(key, edges):
    m = Model()
    Conduit().paint_edges(m, edges)
    return cell(m)


def line_cells():
    yield from way_cells("Powerline", Line(), lambda key, edges: cell(
        span(edges, balls=key == "crossing")))
    for season in range(len(SEASONS)):
        for edge in RIBI_BIT_NAMES:
            yield ("PowerTunnel", f"FrontImage[{edge.lower()}][{season}]",
                   cell(pit(edge, season), "back"))
    yield from way_cells("PowerConduits", Conduit(), conduit_image)
    for label, edge in AXES:
        yield ("PowerBridge", f"FrontImage[{label}]", cell(
            span((edge, HEX_OPPOSITE_EDGE[edge]), balls=True)))
    for key, rise, drop in (("FrontRamp", 1, 0), ("FrontRamp2", 2, 0),
                            ("FrontStart", 0, 1), ("FrontStart2", 0, 2)):
        for edge in BRIDGE_EDGES:
            yield ("PowerBridge", f"{key}[{edge}]",
                   cell(bridge_end(edge.upper(), rise, drop)))


def bake_pakset() -> None:
    bake_keyed(POWER_DIR / "way-power_lines-128.dat", line_cells(), cols=8,
               size=176)


if __name__ == "__main__":
    bake_pakset()
