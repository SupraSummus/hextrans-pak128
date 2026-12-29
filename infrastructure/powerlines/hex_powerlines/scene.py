"""Powerlines for the hex grid: the line on its lattice masts, its span
over water and valleys, and the cable that runs underground with the
pit where the line goes down to it.

A tile of the line has a mast at its centre, or none on every second
one along a straight (`nomast`, engine `leitung_t::calc_image`) and
over another way (`crossing`, its wires marked by balls).
The wires are taut, as pak128 draws them, so they cross every edge at
one height, whichever tile lies behind it.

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
from tools.threed.bridge import ENDS
from tools.threed.building_kit import AMBIENT, bake_keyed
from tools.threed.laid import cast
from tools.threed.old_sheets import REPO
from tools.threed.render import (
    GROUND, LIT, HexCamera, Material, Model, engine_z_per_step, render)
from tools.threed.shaders import ground_shader
from tools.threed.signs import AXES
from tools.threed.solids import (
    Frame, add_beam, add_block, add_face, add_level, add_post, add_solid,
    add_spheroid, rect)
from tools.threed.special_colours import OWNER
from tools.threed.square_diff import straights
from tools.threed.way import (
    HEX_ENTRIES, HEX_OPPOSITE_EDGE, RIBI_BIT_NAMES, edge_frame)
from tools.threed.way_bake import slope_cells
from tools.threed.way_surface import APOTHEM
from tools.threed.wires import WIRE, bar, far_side, piece, runs

POWER_DIR = Path(__file__).resolve().parent.parent

STEP = engine_z_per_step(1)

# Of a mast's lattice, on its light side and in the shade.  Its bars are a
# pixel thin, and the light on their own sides would only speckle them.
LIGHT, DARK = (206, 206, 206), (146, 146, 146)
ARM_RGB = (186, 184, 182)
OWN = OWNER[5]
WIRE_RGB = OWNER[0]
FOOT, RUST = (150, 148, 148), (102, 51, 0)
RED, WHITE = (214, 24, 20), (246, 246, 246)
YELLOW, BLACK = (255, 244, 0), (30, 30, 30)
CABLE = (160, 14, 10)
INSULATOR = (96, 70, 66)
# A sign that can be read, and a pale wall that stays pale, in the shade.
SIGN, PALE = Material(glow=0.8), Material(glow=0.6)

# Where the three wires hang at a mast: how far to the far side of the
# way, and how high over the ground; each at the tip of an arm of its own,
# clear of the lattice, and on the middle of a pixel, for a wire along the
# view shows in none on the border of two.
WIRES = ((-7.5 / 64, 0.985), (7.5 / 64, 0.84), (-8.5 / 64, 0.84))
LATTICE, TOP = 1.02, 1.15       # of a mast, without and with its rod
ARM = 0.1                       # as high as this at the mast


def cell(m: Model, layer: str | None = None, slope=None) -> np.ndarray:
    return render(m, HexCamera(levels=2, ambient=AMBIENT, slope=slope), layer)


# --- The line -----------------------------------------------------------------

def level(x, y) -> float:
    return 0.0


def spread(z: float) -> float:
    """Half the width of a mast `z` below its lattice's top."""
    return 0.016 + 0.05 * z / LATTICE


def lattice(m: Model, fr: Frame, foot: float, top: float) -> None:
    """The legs of a mast and the braces between them, crossed above and a
    single one near the ground."""
    levels = 6
    left, front, right, back = ((-1, 1), (-1, -1), (1, -1), (1, 1))

    def at(corner, k):
        z = foot + (top - foot) * k / levels
        s, p = np.multiply(corner, spread(top - z))
        return fr.world(s, p, z)

    for leg, colour in ((back, DARK), (right, DARK), (left, LIGHT),
                        (front, LIGHT)):
        add_beam(m, at(leg, 0), at(leg, levels), 0.013, colour, material=LIT)
    for a, b, colour in ((left, back, DARK), (right, back, DARK),
                         (right, front, DARK), (left, front, LIGHT)):
        for k in range(1, levels):
            add_beam(m, at(a, k), at(b, k + 1), 0.006, colour, material=LIT)
            add_beam(m, at(b, k), at(a, k + 1), 0.006, colour, material=LIT)
        add_beam(m, at(a, 1), at(b, 1), 0.006, colour, material=LIT)


def mast(m: Model, axes, foot: float = 0.0, head: float = 0.0) -> None:
    """A lattice mast from the ground at `foot` to the wires, raised by
    `head`, with an arm for each wire across each of the `axes`."""
    # A corner to the front, and off the border of two pixels.
    fr, top = Frame((1.0, 1.0), origin=(1 / 128, 0.0)), LATTICE + head
    wide = spread(top - foot)
    lattice(m, fr, foot, top)
    for s in (-wide, wide):
        for p in (-wide, wide):
            add_spheroid(m, fr, s, p, foot + 0.015, 0.027, FOOT, dome=True)
            add_post(m, fr, s, p, 0.02, foot, foot + 0.015, RUST,
                     material=LIT)
    add_beam(m, (*fr.origin, top), (*fr.origin, head + TOP), 0.02, LIGHT,
             material=LIT)
    for ax in axes:
        for p, z in WIRES:
            side = far_side(ax) * math.copysign(1, p)
            tip = ax.world(0.0, side * (abs(p) - 0.01), head + z)
            # Filled, for its bars would hide what is between them.
            for back in (-1, 1):
                add_face(m, [ax.world(0, 0, head + z), tip,
                             ax.world(0, 0, head + z + ARM)], ARM_RGB,
                         outward=ax.world(back, 0.0, head + z), material=LIT)
            bar(m, ax, (0, side * (abs(p) - 0.02), head + z),
                (0, side * abs(p), head + z), 0.008, INSULATOR)


def wires(m: Model, fr: Frame, reach: float = APOTHEM, lift=level,
          balls: bool = False) -> None:
    """The wires from the middle of the tile along `fr` to its edge at
    `reach`, `lift(x, y)` higher than on the flat, with `balls` that
    aircraft and ships can see."""
    for w, (p, z) in enumerate(WIRES):
        def at(s):
            return s, far_side(fr) * p, z + lift(*fr.world(s, 0.0, 0.0)[:2])
        bar(m, fr, at(0.0), at(reach), WIRE, WIRE_RGB)
        if balls:
            s, q, h = at(0.2 + 0.18 * w)
            add_spheroid(m, fr, s, q, h, 0.036, RED)
            add_spheroid(m, fr, s, q, h + 0.018, 0.036, WHITE, dome=True)


def line(m: Model, edges, foot: float = 0.0, lift=level) -> None:
    """A mast on the ground at `foot` and the wires over `edges`."""
    axes = {min(e, HEX_OPPOSITE_EDGE[e]) for e in edges} or {"N"}
    mast(m, [edge_frame(e) for e in sorted(axes)], foot, lift(0.0, 0.0))
    for e in edges:
        wires(m, edge_frame(e), lift=lift)


def span(edges, *, balls: bool) -> Model:
    """The wires alone, between masts on the next tiles."""
    m = Model()
    for e in edges:
        wires(m, edge_frame(e), balls=balls)
    return m


class Line(wt.CrossSection):
    """The line through a tile on its mast."""

    def paint_edges(self, model, edges) -> None:
        line(model, edges)

    def paint_straight(self, model, path) -> None:
        d = np.subtract(path.end, path.start)
        mast(model, [Frame(d)])
        for fr in (Frame(d), Frame(-d)):
            wires(model, fr, math.hypot(*d) / 2)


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


BOX = (0.065, 0.15, 0.175)      # half its depth and width, its height


def cable_box(m: Model, fr: Frame) -> None:
    """The owner's box, its sign and louvres on the front, `+s`."""
    d, w, h = BOX
    add_block(m, fr, -d, d, -w, w, 0.0, h, OWN)
    # Seen from the front the left is at `-p`.
    warning_sign(m, fr, d + 0.004, -0.075, 0.035, 0.11)
    for i in range(5):
        z = 0.03 + 0.026 * i
        add_block(m, fr, d, d + 0.004, 0.0, 0.12, z, z + 0.017,
                  (190, 188, 184))


class Conduit(wt.CrossSection):
    """A striped cable on the ground, and the box it ends or parts at.
    At an end the box stands past the middle, broad across the cable."""

    def paint_edges(self, model, edges) -> None:
        if len(edges) == 2:
            lines = [(p.start, p.end) for p in wt.curve_paths(*edges)]
        else:
            at = (0.0, 0.0)
            fr = Frame((0.5, -math.sqrt(3) / 2))
            if len(edges) == 1:
                out = edge_frame(edges[0])
                at = out.world(-0.25, 0.0, 0.0)[:2]
                u = out.u
                fr = Frame(tuple(-v for v in u) if u[1] > 0 else u, origin=at)
            cable_box(model, fr)
            lines = [(at, edge_frame(e).world(APOTHEM, 0, 0)[:2])
                     for e in edges]
        for ends in lines:
            self._cable(model, *ends)

    def paint_straight(self, model, path) -> None:
        self._cable(model, path.start, path.end)

    @staticmethod
    def _cable(model, *ends) -> None:
        for k, (a, b) in enumerate(runs(*ends, 0.03)):
            fr, size = piece(a, b)
            add_level(model, fr, rect(0, size, -0.025, 0.025), 0.008,
                      BLACK if k % 2 else YELLOW, material=LIT)


# --- The pit ------------------------------------------------------------------

PIT_W, WALL_T = 0.46, 0.05      # half its width, and of its walls
CONCRETE = (222, 222, 216)
# The floor and its grain, and the copings, in summer and in winter.
SEASONS = (((98, 98, 82), 0.5, (214, 214, 212)),
           ((236, 240, 246), 0.06, (250, 250, 252)))


def pit(edge: str, season: int) -> Model:
    """The pit in a double ramp that is low at `edge`: a floor level with
    it, walls up to the ramp, the cable going in by a door."""
    m = Model()
    fr = edge_frame(edge)
    floor, grain, coping = SEASONS[season]
    top, low, high, far = 2 * STEP, APOTHEM, -APOTHEM, 2.0
    back, inner = high + WALL_T, PIT_W - WALL_T
    wall = dict(material=PALE, shader=cast(fr, CONCRETE))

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
    # The walls, each under a coping whose foot is down in the ramp.
    for k in (-1, 1):
        face([(low, k * inner, 0), (back, k * inner, 0),
              (back, k * inner, ramp(back))], (0, 9 * k, 0), **wall)
        rim = [(low, k * inner), (low, k * PIT_W), (high, k * PIT_W),
               (high, k * inner)]
        add_solid(m, *([fr.world(s, p, max(0.0, ramp(s) + z)) for s, p in rim]
                       for z in (-0.02, 0.03)), coping)
    face([(back, -PIT_W, 0), (back, PIT_W, 0), (back, PIT_W, top),
          (back, -PIT_W, top)], (-9, 0, 0), **wall)
    add_block(m, fr, high, back, -PIT_W, PIT_W, top - 0.02, top + 0.03, coping)
    add_block(m, fr, back, back + 0.01, -0.08, 0.08, 0.0, 0.26, (84, 66, 50))
    for p in (-0.19, 0.19):
        warning_sign(m, fr, back + 0.004, p, 0.12, 0.13)

    line(m, [edge])
    # Down the leg before the camera.
    leg = Frame((0.0, -1.0))
    for p, z in WIRES:
        x, y, _ = fr.world(0.0, far_side(fr) * p, 0.0)
        down = [(*leg.local(x, y), z)] + [
            (math.sqrt(2) * spread(LATTICE - h) + 0.012, 0.0, h)
            for h in (z - 0.1, 0.0)]
        for a, b in zip(down, down[1:]):
            bar(m, leg, a, b, 0.008, CABLE)
    return m


# --- Bake ---------------------------------------------------------------------

def way_cells(name, cs: wt.CrossSection, axis_image):
    """The images of a way: `axis_image(key, edges)` gives those of a
    `crossing` and a `nomast` tile."""
    def drawn(lay, slope=None):
        m = Model()
        lay(m)
        return cell(m, slope=slope)

    for label, edges in [("-", ())] + HEX_ENTRIES:
        yield name, f"Image[{label}]", drawn(
            lambda m: cs.paint_edges(m, edges))
    for key in ("crossing", "nomast"):
        for label, edge in AXES:
            yield (name, f"{key}[{label}]",
                   axis_image(key, (edge, HEX_OPPOSITE_EDGE[edge])))
    for cells in slope_cells(has_double_slopes=True).values():
        for keys, lay, slope in cells:
            image = drawn(partial(lay, cs), slope)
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
                   cell(pit(edge, season), "back",
                        wt.slope_face(edge, 2)))
    yield from way_cells("PowerConduits", Conduit(), conduit_image)
    for label, edge in AXES:
        yield ("PowerBridge", f"FrontImage[{label}]", cell(
            span((edge, HEX_OPPOSITE_EDGE[edge]), balls=True)))
    for key, rise, drop in (("FrontRamp", 1, 0), ("FrontRamp2", 2, 0),
                            ("FrontStart", 0, 1), ("FrontStart2", 0, 2)):
        for edge, (_, toward) in ENDS.items():
            yield ("PowerBridge", f"{key}[{edge}]",
                   cell(bridge_end(toward, rise, drop)))


def square_views():
    root = f"{POWER_DIR.relative_to(REPO)}/way-power_lines-128.dat"
    return [*straights(f"{root}/Powerline", Line(), south=True),
            *straights(f"{root}/PowerConduits", Conduit())]


def bake_pakset() -> None:
    bake_keyed(POWER_DIR / "way-power_lines-128.dat", line_cells(), cols=8,
               size=176)


if __name__ == "__main__":
    bake_pakset()
