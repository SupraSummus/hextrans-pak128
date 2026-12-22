"""The electrification of tracks, tramways and roads for the hex grid:
overhead wires on their masts, and the rails that feed from the ground.

A way object is drawn like the way it belongs to, a ribi and a slope at
a time, so it is a `CrossSection` too: its wire follows the routes the
track takes through the tile (`way_topology`).
The wire crosses each edge of the tile on a support,
which stands just inside it, and a dead end's wire ends on another.
What stands by the way on the camera's side, and all that hangs over it,
is a front image, drawn over the vehicles; the rest is a back one.

A mast on one side, or a feeding rail, stands on the side of the edge's
axis away from the camera (`far_side`), so it comes to the same side
from both tiles.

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
from tools.threed.render import Model
from tools.threed.solids import add_block, add_frustum
from tools.threed.viaduct import Plan, beam
from tools.threed.way import edge_frame
from tools.threed.way_bake import Layer, bake_way_atlases, dat_image_lines
from tools.threed.way_surface import APOTHEM
from tools.threed.wires import bar, far_side, layer_at, piece, runs

CATENARY_DIR = Path(__file__).resolve().parent.parent

# The engine reads a way object's back images from `BackImage`, a way's
# from `Image`.
BACK, FRONT = Layer("back", "Back"), Layer("front", "Front", "_front")

SUPPORT_S = 0.76        # of a support, along the way from the centre
CONTACT_Z, CARRIER_Z = 0.33, 0.41
WIRE = 0.009            # half a wire's thickness
WIRE_PITCH = 0.17       # of its pieces, and of the droppers

GREEN, BROWN, RUST = (30, 78, 78), (120, 40, 24), (150, 116, 72)
CONCRETE, FOOT = (214, 212, 204), (92, 88, 82)
STEEL, GREY, BLUE = (176, 174, 190), (120, 122, 138), (92, 146, 204)
WOOD, WOOD_DARK = (138, 92, 48), (104, 66, 34)
INSULATOR, SKY = (116, 60, 176), (120, 184, 232)

# What hangs over the way.
over = partial(bar, layer="front")


def arc(m, fr, s, points, half, colour, layer="front") -> None:
    """A bent beam through `(p, z)` points across the way."""
    for (p0, z0), (p1, z1) in zip(points, points[1:]):
        bar(m, fr, (s, p0, z0), (s, p1, z1), half, colour, layer)


# --- Supports -----------------------------------------------------------------
# Each is built at `s` along the frame `fr` of an edge.

def lattice_mast(m, fr, s, p, top, half, colour, gap) -> None:
    """A mast with the dark gaps of its lattice, on a foot."""
    layer = layer_at(fr, p)
    add_block(m, fr, s - half - 0.012, s + half + 0.012, p - half - 0.012,
              p + half + 0.012, 0.0, 0.04, FOOT, layer)
    n = round((top - 0.04) / 0.035)
    for k in range(n):
        z0, z1 = (0.04 + (top - 0.04) * (k + i) / n for i in (0, 1))
        inset = 0.008 if k % 2 else 0.0
        h = half - inset
        add_block(m, fr, s - h, s + h, p - h, p + h, z0, z1,
                  gap if k % 2 else colour, layer)


def post(m, fr, s, p, top, half, colour) -> None:
    add_block(m, fr, s - half, s + half, p - half, p + half, 0.0, top,
              colour, layer_at(fr, p))


def bracket_mast(m, fr, s) -> None:
    k = far_side(fr)
    lattice_mast(m, fr, s, 0.32 * k, 0.5, 0.034, CONCRETE, (150, 146, 136))
    over(m, fr, (s, 0.3 * k, 0.46), (s, 0, CARRIER_Z), 0.012, GREY)
    over(m, fr, (s, 0.3 * k, 0.38), (s, 0, CARRIER_Z), 0.01, CONCRETE)
    over(m, fr, (s, 0, CARRIER_Z), (s, 0, CONTACT_Z), WIRE, GREY)


def stayed_mast(m, fr, s) -> None:
    k = far_side(fr)
    post(m, fr, s, 0.32 * k, 0.62, 0.02, STEEL)
    over(m, fr, (s, 0.32 * k, 0.61), (s, -0.1 * k, 0.4), 0.008, STEEL)
    over(m, fr, (s, 0.32 * k, 0.46), (s, -0.1 * k, 0.4), 0.012, GREY)
    over(m, fr, (s, 0.32 * k, 0.34), (s, 0.1 * k, 0.43), 0.01, (110, 104, 190))
    over(m, fr, (s, 0, 0.42), (s, 0, CONTACT_Z), 0.014, SKY)


def curved_bracket_mast(m, fr, s) -> None:
    """A slim mast whose bracket arches over the track and down."""
    k = far_side(fr)
    post(m, fr, s, 0.3 * k, 0.5, 0.018, GREY)
    add_block(m, fr, s - 0.024, s + 0.024, 0.3 * k - 0.024, 0.3 * k + 0.024,
              0.0, 0.03, (120, 60, 50), layer_at(fr, k))
    arch = [(k * (0.3 - 0.46 * math.sin(a)), 0.28 + 0.17 * math.sin(2 * a)
             if a < math.pi / 4 else 0.45 - 0.15 * (4 * a / math.pi - 1) ** 2)
            for a in np.arange(9) * math.pi / 16]
    arc(m, fr, s, arch, 0.013, GREY)
    arc(m, fr, s, [(0.42 * k, 0.45), (0.3 * k, 0.5), (0, 0.46)], 0.01, GREY)
    over(m, fr, (s, 0, 0.46), (s, 0, CONTACT_Z), 0.01, SKY)


def banded_mast(m, fr, s) -> None:
    k = far_side(fr)
    p, layer = 0.3 * k, layer_at(fr, k)
    for i in range(8):
        add_block(m, fr, s - 0.015, s + 0.015, p - 0.015, p + 0.015,
                  0.065 * i, 0.065 * (i + 1),
                  SKY if i % 2 and i < 5 else STEEL, layer)
    for z in (0.47, 0.39):
        over(m, fr, (s, p, z), (s, 0, CARRIER_Z), 0.008, STEEL)
        over(m, fr, (s, p - 0.035 * k, z), (s, p - 0.075 * k, z - 0.005),
             0.016, INSULATOR)
    over(m, fr, (s, 0, CARRIER_Z), (s, 0, CONTACT_Z), WIRE, STEEL)


def bowed_mast(m, fr, s) -> None:
    """A mast bent like a bow, its top leaning over the track."""
    k = far_side(fr)
    zs = np.arange(9) / 8
    arc(m, fr, s, [(k * (0.26 + 0.44 * z * (1 - z) * (1 - 0.35 * z)
                         - 0.05 * z), 0.64 * z) for z in zs], 0.017, STEEL,
        layer_at(fr, k))
    over(m, fr, (s, 0.34 * k, 0.32), (s, 0.12 * k, 0.4), 0.016, BLUE)
    over(m, fr, (s, 0.35 * k, 0.42), (s, 0.0, 0.42), 0.011, BLUE)
    over(m, fr, (s, 0, 0.42), (s, 0, CONTACT_Z), WIRE, STEEL)


def span(m, fr, s, half_w, top, sag, colour, half=WIRE) -> None:
    """A cross wire slung between two masts."""
    pts = [(half_w * t, top - sag * (1 - t * t))
           for t in np.arange(-4, 5) / 4]
    arc(m, fr, s, pts, half, colour)


def mesh_masts(m, fr, s) -> None:
    for p in (-0.36, 0.36):
        lattice_mast(m, fr, s, p, 0.62, 0.03, CONCRETE, (150, 146, 148))
    span(m, fr, s, 0.34, 0.54, 0.13, GREEN)
    over(m, fr, (s, -0.34, 0.36), (s, 0.34, 0.36), WIRE, GREEN)


def arch_support(m, fr, s) -> None:
    pts = [(0.34, 0.0), (0.34, 0.3)] + [
        (0.34 * math.cos(a), 0.3 + 0.32 * math.sin(a))
        for a in np.arange(1, 9) * math.pi / 16]
    for k in (-1, 1):
        lay = layer_at(fr, k)
        arc(m, fr, s, [(k * p, z) for p, z in pts], 0.017, BLUE, lay)
        over(m, fr, (s, k * 0.3, 0.46), (s, 0, CARRIER_Z), 0.008, STEEL)
    over(m, fr, (s, 0, 0.62), (s, 0, CONTACT_Z), WIRE, STEEL)


def wood_gantry(m, fr, s) -> None:
    for k in (-1, 1):
        lay = layer_at(fr, k)
        for ds in (-0.075, 0.075):
            bar(m, fr, (s + ds, 0.35 * k, 0.0),
                (s - 0.3 * ds, 0.35 * k, 0.62), 0.016, WOOD, lay)
        bar(m, fr, (s - 0.05, 0.35 * k, 0.17), (s + 0.05, 0.35 * k, 0.17),
            0.012, WOOD_DARK, lay)
        over(m, fr, (s, 0.35 * k, 0.4), (s, 0.2 * k, 0.55), 0.012, WOOD_DARK)
        over(m, fr, (s, 0.18 * k, 0.55), (s, 0, CARRIER_Z), 0.008, GREY)
    over(m, fr, (s, -0.44, 0.55), (s, 0.44, 0.55), 0.02, WOOD)
    over(m, fr, (s, 0, CARRIER_Z), (s, 0, CONTACT_Z), WIRE, GREY)


def steel_gantry(m, fr, s) -> None:
    for k in (-1, 1):
        post(m, fr, s, 0.36 * k, 0.44, 0.02, BLUE)
        add_frustum(m, fr, s, 0.36 * k, 0.034, 0.028, 0.0, 0.03,
                    (224, 224, 226), layer_at(fr, k), n=6)
        over(m, fr, (s, 0.36 * k, 0.43), (s, 0.17 * k, 0.56), 0.019, BLUE)
    over(m, fr, (s, -0.18, 0.56), (s, 0.18, 0.56), 0.019, BLUE)
    for p in (-0.07, 0.07):
        over(m, fr, (s, p, 0.55), (s, p, 0.44), 0.01, BLUE)
    over(m, fr, (s, -0.07, 0.44), (s, 0.07, 0.44), 0.012, STEEL)
    over(m, fr, (s, 0, 0.44), (s, 0, CONTACT_Z), WIRE, STEEL)


def street_masts(m, fr, s, *, mast=STEEL, wire=GREEN, double=True) -> None:
    """Masts on both kerbs with a span wire, or two, between them."""
    for k in (-1, 1):
        post(m, fr, s, 0.46 * k, 0.58, 0.018, mast)
        add_block(m, fr, s - 0.026, s + 0.026, 0.46 * k - 0.026,
                  0.46 * k + 0.026, 0.0, 0.07, (200, 198, 204),
                  layer_at(fr, k))
    span(m, fr, s, 0.45, 0.57, 0.16, wire)
    if double:
        span(m, fr, s, 0.45, 0.49, 0.13, wire)


def boom_mast(m, fr, s) -> None:
    k = far_side(fr)
    p, lay = 0.46 * k, layer_at(fr, k)
    post(m, fr, s, p, 0.5, 0.03, BLUE)
    add_block(m, fr, s - 0.014, s + 0.014, p - 0.014, p + 0.014, 0.5, 0.7,
              STEEL, lay)
    over(m, fr, (s, p, 0.69), (s, 0, CONTACT_Z + 0.02), 0.008, STEEL)
    over(m, fr, (s, p, 0.52), (s, 0, CONTACT_Z + 0.02), 0.012, STEEL)
    add_block(m, fr, s - 0.018, s + 0.018, -0.018, 0.018, CONTACT_Z - 0.01,
              CONTACT_Z + 0.04, (110, 30, 40), "front")


# --- Wires --------------------------------------------------------------------

def slung(wire, q) -> float:
    """The height at the plan point `q` of a wire that hangs from the
    second of the heights `wire` at the tile's edge to the first."""
    low, high = wire
    return low + (high - low) * (math.hypot(*q) / APOTHEM) ** 2


def over_track(edges):
    """The lines a track's wire takes, and where along each edge it is
    held: near the edge, and at a dead end where the track stops too."""
    held = (SUPPORT_S,) if len(edges) > 1 else (
        SUPPORT_S, APOTHEM * (1 - wt.STUB_LENGTH_FRACTION))
    return [(p.start, p.end) for p in wt.for_edges_paths(edges)], held


def over_lanes(edges):
    """The same for a trolleybus: a pair of wires over the lane on
    either side of a road, turning round at a dead end."""
    lines = []
    for w in (0.165, 0.235):
        for side in Plan(edges).sides(w):
            pts = [side.point(t) for t in side.nodes(WIRE_PITCH)]
            lines += zip(pts, pts[1:])
    return lines, (SUPPORT_S,)


@dataclass(frozen=True)
class Overhead(wt.CrossSection):
    """Wires over the lines of a `course`, one under the other, each
    hung as `slung` says and tied to the next by droppers, on a
    `support` where they are held."""
    support: Callable
    colour: tuple[int, int, int]
    wires: tuple[tuple[float, float], ...]
    half: float = WIRE
    course: Callable = over_track
    ambient = AMBIENT

    def paint_edges(self, model: Model, edges) -> None:
        lines, held = self.course(edges)
        for edge in edges:
            for s in held:
                self.support(model, edge_frame(edge), s)

        def wire(a, za, b, zb, half):
            beam(model, (*a, za), (*b, zb), half, self.colour, "front")
        for line in lines:
            for a, b in runs(*line, WIRE_PITCH):
                for w in self.wires:
                    wire(a, slung(w, a), b, slung(w, b), self.half)
                for lo, hi in zip(self.wires, self.wires[1:]):
                    wire(b, slung(lo, b), b, slung(hi, b), 0.006)


@dataclass(frozen=True)
class FeedingRail(wt.CrossSection):
    """A conductor rail beside the running rails, under a `cover`, on
    chairs; it breaks where it would lie across another track.  Each
    half of a route has it on the `far_side` at the edge it leaves by."""
    cover: tuple[int, int, int]
    side: tuple[int, int, int]
    offset: float = 0.135
    ambient = AMBIENT

    def paint_edges(self, model: Model, edges) -> None:
        paths = wt.for_edges_paths(edges)
        frames = [edge_frame(e) for e in edges]
        for path in paths:
            others = [p for p in paths if p is not path]
            for a, b in runs(path.start, path.end, 0.09):
                # Outwards, to the edge this half leaves by.
                out = max(frames, key=lambda f: f.local(*(a + b))[0])
                if out.local(*a)[0] > out.local(*b)[0]:
                    a, b = b, a
                fr, size = piece(a, b)
                p = far_side(out) * self.offset
                at = np.array(fr.world(size / 2, p, 0.0)[:2])
                if any(distance(at, o) < self.offset - 0.03 for o in others):
                    continue
                mid = size / 2
                add_block(model, fr, mid - 0.012, mid + 0.012, p - 0.026,
                          p + 0.026, 0.0, 0.04, (70, 50, 44))
                add_block(model, fr, -0.002, size + 0.002, p - 0.014,
                          p + 0.014, 0.04, 0.075, self.cover,
                          side_color=self.side)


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

    def paint_edges(self, model: Model, edges) -> None:
        for path in wt.for_edges_paths(edges):
            for k, (a, b) in enumerate(runs(path.start, path.end, 0.06)):
                fr, size = piece(a, b)
                add_block(model, fr, 0.0, size, -0.012, 0.012, 0.0, 0.05,
                          (226, 220, 170) if k % 3 == 0 else (92, 82, 74))


PAIR = ((CONTACT_Z, CONTACT_Z), (CARRIER_Z, CARRIER_Z))
SLUNG = ((CONTACT_Z, CONTACT_Z), (0.37, 0.45))

# `.dat` stem, the object's name and its model.
OBJECTS = (
    ("classicalcatenary", "classic_catenary",
     Overhead(bracket_mast, (70, 66, 66), PAIR)),
    ("elecpac", "overhead_feeding_rail",
     Overhead(stayed_mast, RUST, ((CONTACT_Z, CONTACT_Z),), half=0.015)),
    ("electrolley", "trolleybus_catenary",
     Overhead(street_masts, GREEN, ((0.41, 0.41),),
              course=over_lanes)),
    ("greytypecatenary", "grey_type_catenary",
     Overhead(curved_bracket_mast, BROWN, SLUNG)),
    ("highspeedcatenary", "highspeed_catenary",
     Overhead(banded_mast, BROWN, PAIR)),
    ("lgvcourbe", "curved_pylon_lgv", Overhead(bowed_mast, BROWN, PAIR)),
    ("metalmeshcatenary", "classic_metal_mesh_catenary",
     Overhead(mesh_masts, GREEN, PAIR)),
    ("ogivemidicatenary", "ogive_midi_catenary",
     Overhead(arch_support, BROWN, SLUNG)),
    ("portiquebois", "wood_gantry_catenary",
     Overhead(wood_gantry, GREEN, SLUNG)),
    ("steelgantrycatenary", "steel_gantry_catenary",
     Overhead(steel_gantry, GREEN, PAIR)),
    ("third_rail_120", "plastic_covered_third_rail",
     FeedingRail((186, 214, 240), (120, 150, 190))),
    ("third_rail_80", "third_rail", FeedingRail((214, 170, 120),
                                                (150, 104, 84))),
    ("third_rail_60", "wood_covered_third_rail",
     FeedingRail((140, 100, 72), (96, 66, 52))),
    ("tramway_aps", "tramway_aps", GroundFeed()),
    ("tramway_classic", "tramway_classic",
     Overhead(street_masts, GREEN, PAIR)),
    ("tramway_classic_pc", "tramway_classic_2",
     Overhead(partial(street_masts, mast=(130, 168, 214), wire=STEEL,
                      double=False), GREEN, PAIR)),
    ("tramway_modern", "tramway_modern",
     Overhead(boom_mast, GREEN, ((CONTACT_Z, CONTACT_Z),))),
)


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
