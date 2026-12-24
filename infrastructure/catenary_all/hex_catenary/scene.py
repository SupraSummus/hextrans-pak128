"""The electrification of tracks, tramways and roads for the hex grid:
overhead wires on their masts, and the rails that feed from the ground.

A way object is drawn like the way it belongs to, a ribi and a slope at
a time, so it is a `CrossSection` too: its wire follows the routes the
track takes through the tile (`way_topology`).
As in pak128, the wire crosses each edge of the tile on a support that
stands on the edge, and both tiles there draw it, each the half on its
side of the edge; a dead end's wire ends on another, where the track
stops.
What stands by the way on the camera's side, and all that hangs over it,
is a front image, drawn over the vehicles; the rest is a back one.

A mast on one side, or a feeding rail, stands on the side of the edge's
axis away from the camera (`far_side`), so it comes to the same side
from both tiles; only the curved pylons of the LGV stand on the near
one, as pak128 drew them.

    python3 -m infrastructure.catenary_all.hex_catenary.scene
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np

from tools.threed import way_topology as wt
from tools.threed.building_kit import AMBIENT, rewrite_images
from tools.threed.frame import Frame
from tools.threed.old_sheets import REPO
from tools.threed.render import Model
from tools.threed.solids import add_block
from tools.threed.special_colours import PLAYER
from tools.threed.square_diff import straights
from tools.threed.viaduct import Plan, Straight, beam
from tools.threed.way import edge_frame
from tools.threed.way_bake import Layer, bake_way_atlases, dat_image_lines
from tools.threed.way_surface import APOTHEM
from tools.threed.wires import WIRE, bar, far_side, layer_at, piece, runs

CATENARY_DIR = Path(__file__).resolve().parent.parent

# The engine reads a way object's back images from `BackImage`, a way's
# from `Image`.
BACK, FRONT = Layer("back", "Back"), Layer("front", "Front", "_front")

CONTACT_Z, CARRIER_Z = 0.287, 0.34
WIRE_PITCH = 0.17       # of the pieces of a wire that is bent

# As pak128 has them on the lit side of a mast, which takes 0.8 of the
# light.
GREEN, BROWN, BLACK = (6, 56, 52), (80, 34, 10), (62, 62, 62)
RUST, VIOLET = (132, 132, 80), (112, 0, 175)
STONE, FOOT = (212, 214, 206), (84, 84, 80)
STEEL, PALE, DARK = (156, 156, 156), (188, 192, 198), (102, 102, 102)
TIE = (135, 131, 136)
WOOD, BEAM_WOOD, JOINT = (115, 96, 57), (112, 90, 40), (52, 16, 20)
INDIGO, TEAL = (89, 95, 171), (42, 95, 89)
OWN, OWN_DARK = PLAYER[0][4], PLAYER[0][2]

POST, ARM, THIN = 0.0085, 0.009, 0.006      # half the thickness of parts

# What hangs over the way.
over = partial(bar, layer="front")


def arc(m, fr, points, half, colour, layer="front", s=0.0) -> None:
    """A bent beam through `(p, z)` points across the way."""
    for (p0, z0), (p1, z1) in zip(points, points[1:]):
        bar(m, fr, (s, p0, z0), (s, p1, z1), half, colour, layer)


# --- Supports -----------------------------------------------------------------
# Each stands at the origin of a frame whose `+s` points along the wire
# it holds.

def post(m, fr, p, z0, z1, half, colour, top: float | None = None) -> None:
    """An upright, `top` half wide up there if it tapers."""
    at = Frame(fr.u, origin=fr.world(0.0, p, 0.0)[:2])
    lay = layer_at(fr, p)
    if top is None:
        add_block(m, at, -half, half, -half, half, z0, z1, colour, lay)
        return
    n = 4
    for k in range(n):
        h = half + (top - half) * k / (n - 1)
        add_block(m, at, -h, h, -h, h, z0 + (z1 - z0) * k / n,
                  z0 + (z1 - z0) * (k + 1) / n, colour, lay)


def drop(m, fr, top: float, colour, p: float = 0.0, half=THIN) -> None:
    """The link that holds the contact wire down from `top`."""
    over(m, fr, (0, p, top), (0, 0, CONTACT_Z), half, colour)


def bracket_mast(m, fr) -> None:
    k = far_side(fr)
    post(m, fr, 0.25 * k, 0.0, 0.025, 0.038, FOOT)
    post(m, fr, 0.25 * k, 0.025, 0.4, 0.028, STONE, top=0.012)
    over(m, fr, (0, 0.24 * k, CARRIER_Z), (0, 0, CARRIER_Z), ARM, BLACK)
    over(m, fr, (0, 0.24 * k, 0.265), (0, 0, CARRIER_Z), ARM, STONE)
    drop(m, fr, CARRIER_Z, STEEL)


def stayed_mast(m, fr) -> None:
    """A mast with a boom under a stay; the rail hangs from the boom and
    is held by two ties to it a little way along."""
    k = far_side(fr)
    boom, tip, hold = 0.377, -0.19 * k, 0.3
    post(m, fr, 0.234 * k, 0.0, 0.552, POST, STEEL)
    over(m, fr, (0, 0.234 * k, 0.535), (0, tip, boom), THIN, STEEL)
    over(m, fr, (0, 0.234 * k, boom), (0, tip, boom), ARM, STEEL)
    for p in (tip, 0.14 * k):
        over(m, fr, (0, p, boom - 0.01), (hold, 0, CONTACT_Z + 0.02), THIN,
             INDIGO)
    over(m, fr, (hold - 0.03, 0, CONTACT_Z + 0.012),
         (hold + 0.03, 0, CONTACT_Z + 0.012), 0.013, OWN)
    over(m, fr, (0, 0.07 * k, boom), (0, 0.07 * k, 0.325), THIN, DARK)
    drop(m, fr, 0.325, VIOLET, p=0.07 * k)


def curved_bracket_mast(m, fr) -> None:
    """A mast across whose top a beam lies on two curved braces, bending
    down over the track to the arm that steadies the wire."""
    k = far_side(fr)
    beam_z, mast_p = 0.39, 0.205
    post(m, fr, mast_p * k, 0.0, 0.5, POST, STEEL)
    post(m, fr, mast_p * k, 0.5, 0.54, POST, OWN)
    post(m, fr, mast_p * k, 0.0, 0.012, 0.018, BROWN)
    arc(m, fr, [(p * k, z) for p, z in (
        (0.405, beam_z), (0.0, beam_z), (-0.09, 0.385), (-0.135, 0.36),
        (-0.16, 0.32), (-0.163, 0.27))], ARM, DARK)
    for d, reach in ((1, 0.17), (-1, 0.15)):
        arc(m, fr, [((mast_p + d * reach * (1 - math.cos(a))) * k,
                     0.23 + (beam_z - 0.23) * math.sin(a))
                    for a in np.arange(5) * math.pi / 8], ARM, DARK)
    for p in (0.36, 0.045):
        over(m, fr, (0, mast_p * k, 0.51), (0, p * k, 0.42), THIN, TIE)
        arc(m, fr, [((p + d) * k, z) for d, z in (
            (-0.03, 0.4), (0.0, 0.425), (0.03, 0.4))], ARM, OWN)
    over(m, fr, (0, -0.14 * k, CONTACT_Z), (0, 0, CONTACT_Z), THIN, TIE)


def banded_mast(m, fr) -> None:
    k = far_side(fr)
    p = 0.234 * k
    for z0, z1, colour in ((0.0, 0.013, STONE), (0.013, 0.038, OWN),
                           (0.038, 0.063, STONE), (0.063, 0.088, OWN),
                           (0.088, 0.113, STONE), (0.113, 0.138, OWN),
                           (0.138, 0.362, STONE)):
        post(m, fr, p, z0, z1, POST, colour)
    for z in (CARRIER_Z, 0.27):
        over(m, fr, (0, p, z), (0, 0, CARRIER_Z), THIN, TIE)
        over(m, fr, (0, 0.225 * k, z), (0, 0.195 * k, z), 0.012, VIOLET)
    over(m, fr, (0, 0.11 * k, 0.305), (0, 0, CONTACT_Z), THIN, TIE)
    drop(m, fr, CARRIER_Z, BROWN)


def bowed_mast(m, fr) -> None:
    """Two ribs bent like a bow, side by side along the track and
    meeting at the tip that leans over it, a gusset within the bend."""
    k = -far_side(fr)
    lay = layer_at(fr, k)
    bow = ((0.24, 0.0), (0.268, 0.11), (0.295, 0.25), (0.297, 0.38),
           (0.272, 0.466), (0.234, 0.514), (0.166, 0.544))
    for side in (-1, 1):
        spread = [side * 0.024 * min(1.0, (0.56 - z) / 0.1) for _, z in bow]
        for (p0, z0), (p1, z1), s0, s1 in zip(bow, bow[1:], spread,
                                              spread[1:]):
            bar(m, fr, (s0, p0 * k, z0), (s1, p1 * k, z1), POST, STEEL, lay)
    gusset = ((0.285, 0.24), (0.29, 0.38), (0.225, 0.325), (0.14, 0.293),
              (0.225, 0.29))
    for (p0, z0), (p1, z1) in zip(gusset[1:], gusset[2:] + gusset[:1]):
        bar(m, fr, (0, p0 * k, z0), (0, p1 * k, z1), ARM, OWN, lay)
    bar(m, fr, (0, 0.28 * k, 0.31), (0, 0.17 * k, 0.303), 0.014, OWN, lay)
    over(m, fr, (0, 0.285 * k, 0.375), (0, 0, 0.363), THIN, TIE)
    over(m, fr, (0, 0.14 * k, 0.293), (0, 0, 0.355), THIN, TIE)
    over(m, fr, (0, 0.14 * k, 0.293), (0, 0, CONTACT_Z), THIN, TIE)


def cross_wires(m, fr, *lines, colour, ties=()) -> None:
    """Wires slung over the way, each through its `(p, z)` points for
    one half of it, with ties between the first two at the `ties`."""
    for half in lines:
        arc(m, fr, [(-p, z) for p, z in half[::-1]] + list(half), WIRE,
            colour)
    for p in ties:
        (a, b) = (np.interp(p, *zip(*half)) for half in lines[:2])
        for q in (-p, p):
            over(m, fr, (0, q, a), (0, q, b), WIRE, colour)


def pierced_mast(m, fr, p) -> None:
    """A square steel mast with a row of holes up each side."""
    lay, top = layer_at(fr, p), 0.525
    at = Frame(fr.u, origin=fr.world(0.0, p, 0.0)[:2])
    half, steel = 0.02, np.array((206, 206, 206), float)

    def shader(wx, wy, sx, sy, wz):
        s, q = at.local(wx, wy)
        across = np.where(np.abs(np.abs(s) - half) < 1e-4, q, s)
        hole = ((wz / 0.04) % 1.0 < 0.5) & (np.abs(across) < 0.011)
        return steel * np.where(hole, 0.55, 1.0)[:, None], wz > -1.0
    shader.wants_z = True
    add_block(m, at, -0.027, 0.027, -0.027, 0.027, 0.0, 0.016, (114, 56, 14),
              lay)
    add_block(m, at, -half, half, -half, half, 0.016, top, (206, 206, 206),
              lay, side_shader=shader)
    add_block(m, at, -half, half, -half, half, top - 0.012, top,
              (105, 105, 105), lay)
    add_block(m, at, -0.005, 0.005, -0.005, 0.005, top, top + 0.02,
              (105, 105, 105), lay)


def mesh_masts(m, fr) -> None:
    for k in (-1, 1):
        pierced_mast(m, fr, 0.32 * k)
        for z in (0.29, 0.405):
            over(m, fr, (0, 0.3 * k, z), (0, 0.285 * k, z), ARM, DARK)
    cross_wires(m, fr, ((0.0, CARRIER_Z), (0.14, CARRIER_Z), (0.3, 0.405)),
                ((0.0, CONTACT_Z), (0.3, 0.29)), colour=GREEN,
                ties=(0.14,))


def arch_support(m, fr) -> None:
    """A pointed arch over the track, an arm from its near leg holding
    the wires."""
    k = far_side(fr)
    arch = ((0.234, 0.0), (0.234, 0.31), (0.2, 0.387), (0.152, 0.444),
            (0.075, 0.493), (0.0, 0.511))
    for side in (-1, 1):
        arc(m, fr, [(side * p, z) for p, z in arch], ARM, OWN,
            layer_at(fr, side))
    over(m, fr, (0, -0.215 * k, 0.352), (0, 0.025 * k, 0.352), ARM, DARK)
    over(m, fr, (0, 0.02 * k, 0.355), (0, -0.08 * k, 0.463), THIN, STONE)
    over(m, fr, (0, 0.0, 0.445), (0, -0.04 * k, 0.485), THIN, TEAL)
    drop(m, fr, 0.33, TEAL, p=-0.04 * k)


def wood_gantry(m, fr) -> None:
    """Pairs of crossed poles, tied near the foot, with a beam between
    them where they cross."""
    beam_z, p = 0.463, 0.268
    for k in (-1, 1):
        lay = layer_at(fr, k)
        for d in (-1, 1):
            bar(m, fr, (0.095 * d, p * k, 0.0), (-0.055 * d, p * k, 0.548),
                0.0095, WOOD, lay)
            over(m, fr, (0.07 * d, p * k, 0.105), (0.062 * d, p * k, 0.13),
                 0.011, JOINT)
        bar(m, fr, (-0.066, p * k, 0.117), (0.066, p * k, 0.117), THIN,
            BEAM_WOOD, lay)
        bar(m, fr, (-0.085, p * k, 0.04), (0.066, p * k, 0.117), THIN,
            BEAM_WOOD, lay)
        over(m, fr, (0, p * k, 0.36), (0, 0.14 * k, beam_z), THIN, BEAM_WOOD)
    over(m, fr, (0, -0.337, beam_z), (0, 0.337, beam_z), 0.0115, BEAM_WOOD)
    k = far_side(fr)
    over(m, fr, (0, 0.25 * k, 0.354), (0, -0.025 * k, 0.354), THIN, TIE)
    drop(m, fr, 0.354, TEAL, p=-0.025 * k)


def steel_gantry(m, fr) -> None:
    for k in (-1, 1):
        post(m, fr, 0.32 * k, 0.0, 0.016, 0.022, (195, 195, 195))
        post(m, fr, 0.32 * k, 0.0, 0.372, 0.012, OWN)
        over(m, fr, (0, 0.32 * k, 0.365), (0, 0.156 * k, 0.425), 0.012, OWN)
    over(m, fr, (0, -0.16, 0.425), (0, 0.16, 0.425), 0.012, OWN)
    k = far_side(fr)
    over(m, fr, (0, -0.078 * k, 0.42), (0, -0.078 * k, 0.29), ARM, OWN)
    drop(m, fr, 0.29, TIE, p=-0.07 * k)
    over(m, fr, (0, 0, 0.42), (0, 0, CONTACT_Z), THIN, TIE)
    drop(m, fr, CARRIER_Z, GREEN)
    over(m, fr, (0, 0, 0.352), (0, 0, 0.376), 0.012, (90, 62, 140))


def street_masts(m, fr, own: bool = False) -> None:
    """Masts on both kerbs with two span wires between them, or a rigid
    boom, and in the owner's colours, if `own`."""
    top, p = 0.393, 0.45
    for k in (-1, 1):
        post(m, fr, p * k, 0.0, 0.065, 0.016, PALE)
        post(m, fr, p * k, 0.0, top, POST, PALE)
        if own:
            for z0, z1 in ((0.065, 0.115), (0.3, top)):
                post(m, fr, p * k, z0, z1, POST + 0.0005, OWN)
            over(m, fr, (0, p * k, 0.363), (0, 0.31 * k, 0.35), THIN, GREEN)
    if own:
        over(m, fr, (0, -p, 0.337), (0, p, 0.337), 0.007, PALE)
        return
    cross_wires(m, fr, *(
        [(p * t, low + (high - low) * t * t) for t in np.arange(5) / 4]
        for low, high in ((0.325, 0.363), (CONTACT_Z, 0.3))),
        colour=GREEN, ties=(0.17, 0.33))


def boom_mast(m, fr) -> None:
    k = far_side(fr)
    p, boom = 0.485 * k, 0.337
    post(m, fr, p, 0.0, 0.37, 0.0155, OWN)
    post(m, fr, p, 0.37, 0.571, POST, STEEL)
    over(m, fr, (0, p, 0.55), (0, -0.03 * k, boom + 0.01), THIN, STEEL)
    over(m, fr, (0, p, boom), (0, -0.05 * k, boom), ARM, PALE)
    drop(m, fr, boom, (60, 8, 38), half=0.008)


# --- Wires --------------------------------------------------------------------

def over_track(plan, paths):
    """The lines a track's wire takes."""
    return [(np.array(p.start), np.array(p.end)) for p in paths]


def over_lanes(plan, paths):
    """The same for a trolleybus: a pair of wires over the lane on
    either side of a road, turning round at a dead end."""
    lines = []
    for w in LANE:
        for side in plan.sides(w):
            pts = [side.point(t) for t in side.nodes(WIRE_PITCH)]
            lines += zip(pts, pts[1:])
    return lines


# Of the two wires from the middle of the road.
LANE = (0.165, 0.215)


def holds(edges) -> list[Frame]:
    """Where the wire over `edges` is held: on each edge, and at a dead
    end where the track stops."""
    out = []
    for fr in map(edge_frame, edges):
        def at(s, sign):
            return Frame((sign * fr.u[0], sign * fr.u[1]),
                         origin=fr.world(s, 0.0, 0.0)[:2])
        out.append(at(APOTHEM, -1))
        if len(edges) == 1:
            out.append(at(APOTHEM * (1 - wt.STUB_LENGTH_FRACTION), 1))
    return out


def ends(path: wt.StraightPath) -> list[Frame]:
    """The same for a straight on the square grid."""
    d = np.subtract(path.end, path.start)
    return [Frame(d, origin=path.start), Frame(-d, origin=path.end)]


@dataclass(frozen=True)
class Overhead(wt.CrossSection):
    """Wires over the lines of a `course`, one under the other, each
    slung between two heights, in the middle of the tile and at its
    edge, and tied to the next by `ties` droppers on a straight, on a
    `support` where they are held."""
    support: Callable
    colour: tuple[int, int, int]
    wires: tuple[tuple[float, float], ...]
    ties: int = 0
    half: float = WIRE
    course: Callable = over_track
    ambient = AMBIENT

    def paint_edges(self, model: Model, edges) -> None:
        self._string(model, Plan(edges), wt.for_edges_paths(edges),
                     holds(edges), APOTHEM)

    def paint_straight(self, model: Model, path) -> None:
        self._string(model, Straight(path), [path], ends(path), 0.5)

    def _string(self, model, plan, paths, held, reach) -> None:
        """`reach` from the middle of the tile to its edge."""
        for fr in held:
            self.support(model, fr)

        def at(wire, q):
            low, high = wire
            # Nearly half a pixel aside: a wire along the view would run on
            # the border of two, and show in neither.
            return q[0] + 1 / 150, q[1], low + (high - low) * (
                math.hypot(*q) / reach) ** 2
        for a, b in self.course(plan, paths):
            for w in self.wires:
                sagging = w[0] != w[1]
                for p, q in runs(a, b, WIRE_PITCH if sagging else 9.0):
                    beam(model, at(w, p), at(w, q), self.half, self.colour,
                         "front")
            if self.ties:
                n = max(1, round((self.ties + 1) * math.hypot(*(b - a))
                                 / (2 * reach)))
                for q in (a + (b - a) * k / n for k in range(n + 1)):
                    if math.hypot(*q) > reach - 0.01:
                        continue    # the support holds them there
                    for lo, hi in zip(self.wires, self.wires[1:]):
                        beam(model, at(lo, q), at(hi, q), WIRE, self.colour,
                             "front")


@dataclass(frozen=True)
class FeedingRail(wt.CrossSection):
    """A conductor rail beside the running rails on chairs, under a
    `cover` if it has one; it breaks where it would lie across another
    track.  Each half of a route has it on the `far_side` at the edge it
    leaves by."""
    rail: tuple[int, int, int]
    web: tuple[int, int, int]
    cover: tuple[int, int, int] | None = None
    clip: tuple[int, int, int] = STEEL
    offset: float = 0.105
    ambient = AMBIENT

    def paint_edges(self, model: Model, edges) -> None:
        self._lay(model, wt.for_edges_paths(edges),
                  [edge_frame(e) for e in edges])

    def paint_straight(self, model: Model, path) -> None:
        d = np.subtract(path.end, path.start)
        self._lay(model, [path], [Frame(d), Frame(-d)])

    def _lay(self, model, paths, frames) -> None:
        for path in paths:
            others = [p for p in paths if p is not path]
            for n, (a, b) in enumerate(runs(path.start, path.end, 0.125)):
                # Outwards, to the edge this half leaves by.
                # Rounded, as two edges may be equally far.
                out = max(frames,
                          key=lambda f: round(f.local(*(a + b))[0], 9))
                if out.local(*a)[0] > out.local(*b)[0] + 1e-9:
                    a, b = b, a
                fr, size = piece(a, b)
                k = far_side(out)
                at = np.array(fr.world(size / 2, k * self.offset, 0.0)[:2])
                if any(distance(at, o) < self.offset - 0.03 for o in others):
                    continue
                self._piece(model, Frame(fr.u, origin=fr.world(
                    0.0, k * self.offset, 0.0)[:2]), size, k)

    def _piece(self, model, fr, size, k) -> None:
        """One chair and the rail over it, `k` the side away from the
        track."""
        def block(s0, s1, p0, p1, z0, z1, colour, **kw):
            add_block(model, fr, s0, s1, *sorted((k * p0, k * p1)), z0, z1,
                      colour, **kw)
        lap = 0.002
        block(0.4 * size, 0.4 * size + 0.032, -0.022, 0.01, 0.0, 0.008,
              (90, 90, 90))
        block(-lap, size + lap, -0.009, 0.009, 0.002, 0.018, self.rail,
              side_color=self.web)
        if self.cover:
            block(-lap, size + lap, 0.007, 0.043, 0.008, 0.019, self.cover)
            block(0.4 * size, 0.4 * size + 0.032, 0.025, 0.045, 0.008, 0.021,
                  self.clip)


def distance(q, path: wt.StraightPath) -> float:
    """From the plan point `q` to the middle of `path`."""
    a, b = np.array(path.start), np.array(path.end)
    d = b - a
    t = float(np.clip((d * (q - a)).sum() / (d * d).sum(), 0.0, 1.0))
    return math.hypot(*(q - a - t * d))


@dataclass(frozen=True)
class GroundFeed(wt.CrossSection):
    """A strip between the rails, live segments and dead ones in turn."""
    ambient = AMBIENT

    def paint_straight(self, model: Model, path) -> None:
        for k, (a, b) in enumerate(runs(path.start, path.end, 1 / 32)):
            fr, size = piece(a, b)
            add_block(model, fr, 0.0, size, -0.009, 0.009, 0.0, 0.006,
                      (219, 203, 166) if k % 4 == 0 else (67, 62, 51))


CONTACT, LEVEL = (CONTACT_Z, CONTACT_Z), (CARRIER_Z, CARRIER_Z)

# `.dat` stem, the object's name and its model.
OBJECTS = (
    ("classicalcatenary", "classic_catenary",
     Overhead(bracket_mast, BLACK, (CONTACT, LEVEL), ties=3)),
    ("elecpac", "overhead_feeding_rail",
     Overhead(stayed_mast, RUST, (CONTACT,), half=0.008)),
    ("electrolley", "trolleybus_catenary",
     Overhead(street_masts, GREEN, ((0.315, 0.315),), course=over_lanes)),
    ("greytypecatenary", "grey_type_catenary",
     Overhead(curved_bracket_mast, BROWN, (CONTACT, (CARRIER_Z, 0.437)),
              ties=1)),
    ("highspeedcatenary", "highspeed_catenary",
     Overhead(banded_mast, BROWN, (CONTACT, LEVEL), ties=1)),
    ("lgvcourbe", "curved_pylon_lgv",
     Overhead(bowed_mast, BROWN, (CONTACT, (CARRIER_Z, 0.363)), ties=1)),
    ("metalmeshcatenary", "classic_metal_mesh_catenary",
     Overhead(mesh_masts, GREEN, (CONTACT, LEVEL), ties=3)),
    ("ogivemidicatenary", "ogive_midi_catenary",
     Overhead(arch_support, BROWN, (CONTACT, (CARRIER_Z, 0.444)), ties=1)),
    ("portiquebois", "wood_gantry_catenary",
     Overhead(wood_gantry, GREEN, (CONTACT, (CARRIER_Z, 0.449)), ties=1)),
    ("steelgantrycatenary", "steel_gantry_catenary",
     Overhead(steel_gantry, GREEN, (CONTACT, LEVEL), ties=3)),
    ("third_rail_120", "plastic_covered_third_rail",
     FeedingRail((209, 198, 178), (150, 114, 90), PLAYER[0][5])),
    ("third_rail_80", "third_rail",
     FeedingRail((174, 159, 132), (137, 87, 52))),
    ("third_rail_60", "wood_covered_third_rail",
     FeedingRail((174, 159, 132), (137, 87, 52), (72, 60, 50),
                 clip=(112, 112, 112))),
    ("tramway_aps", "tramway_aps", GroundFeed()),
    ("tramway_classic", "tramway_classic",
     Overhead(street_masts, GREEN, (CONTACT, (0.325, 0.325)), ties=7)),
    ("tramway_classic_pc", "tramway_classic_2",
     Overhead(partial(street_masts, own=True), GREEN,
              (CONTACT, (0.325, 0.325)), ties=7)),
    ("tramway_modern", "tramway_modern",
     Overhead(boom_mast, GREEN, (CONTACT,))),
)


def square_views():
    return [v for stem, name, cs in OBJECTS for v in straights(
        f"{CATENARY_DIR.relative_to(REPO)}/{stem}.dat/{name}", cs,
        south=True)]


def bake_object(stem: str, name: str, cs: wt.CrossSection) -> None:
    kw = dict(has_double_slopes=True,
              layers=(BACK, FRONT) if isinstance(cs, Overhead) else (BACK,))
    bake_way_atlases(cs, out_dir=CATENARY_DIR, name=stem, **kw)
    rewrite_images(CATENARY_DIR / f"{stem}.dat",
                   {name: dat_image_lines(stem, season=None, **kw)})


def bake_pakset() -> None:
    with ProcessPoolExecutor() as pool:
        for job in [pool.submit(bake_object, *o) for o in OBJECTS]:
            job.result()


if __name__ == "__main__":
    bake_pakset()
