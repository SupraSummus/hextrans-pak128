"""Rail-family parameters and the shared cross-section painter.

Counterpart of `infrastructure/roads/road_params.py`: every rail track
tier reduces to a `RailParams` instance plus a short scene file that
pipes it into the shared `RailCrossSection`.  `RAIL_060` is also the
track-line source for `rail_060_bridge`, so the bridge deck carries the
same ballast / tie / rail stack as the standalone track that joins it.

A tier's cross-section is a ballast bed, cross-ties and twin rails.
The bed is a stack of concentric bands, each with its own colour and
dither density: dense near the rails, fading to a ragged shoulder (the
pak128 convention).

The bed (colour, width, density) and the tie and rail colours differ
from tier to tier and are the required fields; rail gauge, tie length,
tie cadence and the z-stack are the same in every tier and sit in the
dataclass defaults.  Every value is sampled from the tier's pak128
cells 1.5 / 1.6 by `measure_tier.py`, never tuned by eye.

Perpendicular distances are in world units, 1 unit = 1 entry-edge
length = 1 square-tile side = 1 hex-edge length
(`tools/threed/way.py::HEX_TILE_RADIUS`), so 0.5 fills the entry edge
in either projection.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

from tools.threed import way_surface as ws
from tools.threed import way_topology as wt
from tools.threed import way_verify
from tools.threed.building_kit import rewrite_images
from tools.threed.snow import Swept
from tools.threed.solids import Frame
from tools.threed.way import STRAIGHT_CHORD, edge_midpoint, edge_unit_dir
from tools.threed.way_bake import bake_way_atlases


RAIL_DIR = Path(__file__).resolve().parent

RGB = tuple[int, int, int]

# What the wheels leave of the snow, on a rail and between them.
RAIL, TIE = Swept(), Swept(snow=0.5)


# --- Per-tier parameter type ------------------------------------------------

class BallastBand(NamedTuple):
    """One concentric band of the ballast bed, `inner`..`outer` world
    units either side of the track centreline, kept at density `keep`
    (1.0 opaque, lower lets the terrain show through)."""
    inner: float
    outer: float
    keep: float
    color: RGB
    grain: ws.Grain | None = None   # if not that of the tier
    # The heights between which it is a beam, not the top of the bed.
    beam: tuple[float, float] | None = None


@dataclass(frozen=True)
class RailParams:
    """Cross-section + materials for one rail track tier."""
    # Asset name: `<name>.png` / `<name>.dat` in `rail_tracks/`, model
    # dir `<name>/`.
    name: str
    ballast_bands: tuple[BallastBand, ...]
    # The light line and the dark one that pak128 draws of each: of a
    # tie its far and its near half, of a rail its head and its foot.
    tie_colors: tuple[RGB, RGB]
    rail_colors: tuple[RGB, RGB]
    # The stones of the bed, or a bed of one colour.
    grain: ws.Grain | None = None
    # Family constants, the same in every tier.  `measure_tier.py`
    # finds the half-gauge at 0.0474 and ties 0.19 long in every tier;
    # re-run it after a pak128 refresh rather than tweak them by eye.
    tie_half_w: float = 0.09
    # On concrete there are no ties, only a pair of plates under each
    # rail that reach so far to its either side.
    plates: float | None = None
    rail_half_w: float = 0.008       # rail head thickness (perpendicular)
    rail_foot_half_w: float = 0.011
    rail_gauge_half: float = 0.0474  # half the rail-to-rail spacing
    # Stack heights above ground (z=0), on a bridge deck top too
    # (`bridge.DeckTrack`).
    ballast_top_z: float = 0.004
    tie_top_z: float = 0.012
    rail_foot_z: float = 0.014
    rail_top_z: float = 0.026
    # Cross-ties across a through-tile chord (`STRAIGHT_CHORD`).  At
    # pak128's 15.9 to the unit it would be 27, but the N-S chord is 64
    # pixels long and a tie takes three: a light one, a dark one and the
    # gap.  Closer ones drop out here and there.
    n_ties: int = 21
    # `has_double_slopes=1` in the tier's .dat: the bake adds the 0→2
    # ramps (`bake_way_atlases`).
    has_double_slopes: bool = False
    # Whether the bed lies in a street that is kept clear of snow.
    swept: bool = False
    # At the ends of a track that leads nowhere (`Image[-]`).
    buffer_stops: bool = True

    def track(self, length: float, *, away: bool):
        """Ties and rails of `length` of track: flat strips
        `(along0, along1, across0, across1, z, color, material)`.  `away` tells
        whether the way along leads away from the camera."""
        n = round(self.n_ties * length / STRAIGHT_CHORD)
        halves = self.tie_colors[::-1] if away else self.tie_colors
        w, g, p = self.tie_half_w, self.rail_gauge_half, self.plates
        across = [(-w, w)] if p is None else [(-g - p, p - g), (g - p, g + p)]
        for i in range(n):
            for k, color in zip((1 / 6, 1 / 2), halves):
                for a, b in across:
                    yield ((i + k) / n * length, (i + k + 1 / 3) / n * length,
                           a, b, self.tie_top_z, color, TIE)
        head, foot = self.rail_colors
        for x in (-self.rail_gauge_half, self.rail_gauge_half):
            for w, z, color in (
                    (self.rail_foot_half_w, self.rail_foot_z, foot),
                    (self.rail_half_w, self.rail_top_z, head)):
                yield 0.0, length, x - w, x + w, z, color, RAIL


# How far towards the edge a track with no neighbour reaches.
LONE = 0.72

# --- Per-tier instances -----------------------------------------------------

# Every value is `measure_tier.py` output for the tier's pak128 cells
# (`python3 -m infrastructure.rail_tracks.measure_tier rail_080_tracks`),
# colours as model colours (observed / top-face shade).

# The colours of the darkest and lightest stones over the median of the
# bed, set so that the bed and one averaged over a few pixels vary as much
# as pak128's, and how far the channels stray (`ws.Grain`):
# brown gravel, the redder of rail_060 and rail_080b, grey, pale, the
# finest of rail_280 and up, and concrete.
BROWN = ws.Grain((0.80, 0.79, 0.765), (1.25, 1.25, 1.18), 0.07)
RUSTY = ws.Grain((0.80, 0.79, 0.79), (1.33, 1.22, 1.04), 0.035)
GREY = ws.Grain((0.885, 0.88, 0.88), (1.115, 1.12, 1.12), 0.055)
PALE = ws.Grain((0.945, 0.93, 0.925), (1.06, 1.07, 1.08), 0.04)
FINE = ws.Grain((0.955, 0.945, 0.945), (1.045, 1.05, 1.055), 0.025)
SLAB = ws.Grain((0.97, 0.97, 0.97), (1.03, 1.03, 1.03), 0.005, joint=0.5)

# rail_060 — timber ties on a thin dithered gravel bed, the same rails
# and ties pak128 draws for rail_080 and rail_100; the bed is sparser.
RAIL_060 = RailParams(
    name="rail_060_tracks",
    ballast_bands=(
        BallastBand(0.000, 0.090, 0.95, (121, 101, 73)),
        BallastBand(0.090, 0.180, 0.76, (123, 102, 76)),
        BallastBand(0.180, 0.260, 0.54, (110, 91, 69)),
    ),
    tie_colors=((80, 62, 45), (51, 34, 19)),
    rail_colors=((193, 177, 147), (103, 66, 39)),
    grain=RUSTY,
)


# Ballast silhouette.  The pak128 bed is one ragged shape shared by
# tiers 080..240: opaque out to 0.22 off the axis, then a taper to
# nothing by 0.30.  Three bands of (inner, outer, keep) follow.
_GRAVEL_PROFILE = ((0.00, 0.22, 0.99), (0.22, 0.26, 0.65), (0.26, 0.30, 0.14))


def _bed(profile, *colors: RGB) -> tuple[BallastBand, ...]:
    """Bands of `profile` coloured `colors` (core, shoulder, fringe)."""
    return tuple(BallastBand(lo, hi, keep, color)
                 for (lo, hi, keep), color in zip(profile, colors))


# rail_080 / rail_100 — timber ties on brown gravel.  The two tiers'
# pak128 cells measure identically.
RAIL_080 = RailParams(
    name="rail_080_tracks",
    ballast_bands=_bed(_GRAVEL_PROFILE,
                       (130, 113, 92), (130, 117, 93), (178, 155, 122)),
    tie_colors=((83, 65, 47), (56, 38, 23)),
    rail_colors=((193, 177, 147), (103, 66, 39)),
    grain=BROWN,
)
RAIL_100 = replace(RAIL_080, name="rail_100_tracks")

# rail_080b — lighter rails, redder gravel.
RAIL_080B = RailParams(
    name="rail_080b_tracks",
    ballast_bands=_bed(_GRAVEL_PROFILE,
                       (117, 98, 74), (117, 98, 74), (166, 129, 84)),
    tie_colors=((127, 99, 71), (81, 54, 30)),
    rail_colors=((232, 220, 198), (113, 86, 68)),
    grain=RUSTY,
)

# rail_120 — grey gravel, bright cream rails.
RAIL_120 = RailParams(
    name="rail_120_tracks",
    ballast_bands=_bed(_GRAVEL_PROFILE,
                       (145, 138, 129), (145, 140, 130), (167, 163, 151)),
    tie_colors=((83, 66, 50), (56, 40, 25)),
    rail_colors=((248, 226, 188), (132, 83, 50)),
    grain=GREY,
)

# rail_120b — brown gravel like rail_080's under pale rails, lighter ties.
RAIL_120B = RailParams(
    name="rail_120b_tracks",
    ballast_bands=_bed(_GRAVEL_PROFILE,
                       (130, 113, 92), (130, 117, 93), (178, 155, 122)),
    tie_colors=((127, 99, 72), (84, 57, 33)),
    rail_colors=((235, 222, 200), (113, 86, 68)),
    grain=BROWN,
)

# rail_140 — bed and rails like rail_120's, lighter ties.
RAIL_140 = RailParams(
    name="rail_140_tracks",
    ballast_bands=_bed(_GRAVEL_PROFILE,
                       (145, 138, 129), (145, 140, 130), (167, 163, 151)),
    tie_colors=((128, 101, 75), (85, 59, 36)),
    rail_colors=((248, 226, 188), (132, 83, 50)),
    grain=GREY,
)

# rail_160 — grey gravel, pale rails, pale grey ties.
RAIL_160 = RailParams(
    name="rail_160_tracks",
    ballast_bands=_bed(_GRAVEL_PROFILE,
                       (145, 138, 129), (145, 140, 130), (167, 163, 151)),
    tie_colors=((177, 176, 169), (124, 124, 116)),
    rail_colors=((235, 222, 200), (113, 86, 68)),
    grain=GREY,
)

# rail_180 — bed and rails like rail_160's, paler ties.
RAIL_180 = RailParams(
    name="rail_180_tracks",
    ballast_bands=_bed(_GRAVEL_PROFILE,
                       (145, 138, 129), (145, 140, 130), (167, 163, 151)),
    tie_colors=((213, 212, 204), (144, 143, 133)),
    rail_colors=((235, 222, 200), (113, 86, 68)),
    grain=GREY,
)

# rail_200 — light-grey gravel, steel-grey rails, dark-grey ties.
RAIL_200 = RailParams(
    name="rail_200_tracks",
    ballast_bands=_bed(_GRAVEL_PROFILE,
                       (180, 176, 168), (180, 178, 168), (197, 195, 186)),
    tie_colors=((179, 178, 172), (126, 126, 118)),
    rail_colors=((215, 217, 221), (87, 92, 96)),
    grain=PALE,
)

# rail_240 — bed and rails like rail_200's, ties paler than the bed.
RAIL_240 = RailParams(
    name="rail_240_tracks",
    ballast_bands=_bed(_GRAVEL_PROFILE,
                       (180, 176, 168), (180, 178, 168), (197, 195, 186)),
    tie_colors=((215, 215, 206), (146, 146, 135)),
    rail_colors=((215, 217, 221), (87, 92, 96)),
    grain=PALE,
)

# Tiers 280 and up: a wider bed, the taper starting near the tile edge
# (0.44) instead of at 0.22.
_WIDE_PROFILE = ((0.00, 0.44, 1.00), (0.44, 0.47, 0.68), (0.47, 0.50, 0.32))

# rail_280 — pale gravel out to the tile edge, white rails, dark-grey ties.
RAIL_280 = RailParams(
    name="rail_280_tracks",
    ballast_bands=_bed(_WIDE_PROFILE,
                       (203, 199, 192), (202, 199, 192), (212, 211, 206)),
    tie_colors=((151, 150, 144), (120, 118, 112)),
    rail_colors=((255, 255, 255), (166, 170, 172)),
    grain=FINE,
)

# The slab under the rails of the fastest tracks.
CONCRETE = BallastBand(0.0, ws.SLAB_W, 1.0, (210, 210, 210), SLAB)

# rail_320 — rail_280 on a concrete slab: flat cool grey out to 0.18 off
# the axis (the bed's colour spread is 3..5 there against 9+ in the
# gravel beside it).
RAIL_320 = RailParams(
    name="rail_320_tracks",
    ballast_bands=(
        CONCRETE,
        BallastBand(0.18, 0.44, 1.00, (201, 196, 190)),
        BallastBand(0.44, 0.47, 0.68, (201, 193, 188)),
        BallastBand(0.47, 0.50, 0.32, (208, 205, 199)),
    ),
    tie_colors=((208, 208, 209), (134, 134, 134)),
    plates=0.024,
    rail_colors=((255, 255, 255), (166, 170, 172)),
    grain=FINE,
)

# rail_400 — slab track: concrete across the whole tile.
RAIL_400 = RailParams(
    name="rail_400_tracks",
    ballast_bands=(
        CONCRETE,
        BallastBand(ws.SLAB_W, 0.50, 1.00, CONCRETE.color, SLAB),
    ),
    tie_colors=((208, 208, 209), (134, 134, 134)),
    plates=0.024,
    rail_colors=((255, 255, 255), (166, 170, 172)),
    grain=FINE,
)


# --- Cross-section painter --------------------------------------------------



class RailCrossSection(wt.CrossSection):
    """Ballast bed + cross-ties + twin rails on top, configured by
    `RailParams`.  Tie count is proportional to the segment's chord
    length so density stays uniform — `n_ties` across a through-tile
    chord (`STRAIGHT_CHORD`), half that across a stub, ~3 across a
    V-bend leg, all the same ties-per-world-unit."""

    def __init__(self, params: RailParams) -> None:
        self.params = params

    def paint_edges(self, model, edges) -> None:
        """A track with no neighbour is the three axes crossing, cut
        short, and ended by buffer stops where the tier has them."""
        if edges:
            return super().paint_edges(model, edges)
        for edge, far in (("N", "S"), ("NE", "SW"), ("SE", "NW")):
            ends = [tuple(LONE * v for v in edge_midpoint(e))
                    for e in (edge, far)]
            cap = edge_unit_dir(edge)
            path = wt.StraightPath(*ends, cap, cap)
            self.paint_straight(model, path)
            if self.params.buffer_stops:
                self._buffers(model, path)

    def paint(self, model, paths) -> None:
        """Each path lies a hair over the one before, so that where they
        cross, which one shows does not hang on the last bit."""
        for i, path in enumerate(paths):
            first = len(model.verts)
            self.paint_straight(model, path)
            model.verts[first:] = [(x, y, z + 2e-5 * i)
                                   for x, y, z in model.verts[first:]]

    def _buffers(self, model, path) -> None:
        add_slab, length = wt.make_slab_emitter(model, path)
        g, top = self.params.rail_gauge_half, self.params.rail_top_z
        deep = 0.03 / length
        for a, b in ((0.0, deep), (1.0 - deep, 1.0)):
            for side in (-g, g):
                add_slab(a, b, side - 0.014, side + 0.014, top, 0.10,
                         (120, 122, 120))
            add_slab(a, b, -0.085, 0.085, 0.10, 0.135, (64, 66, 68))

    def paint_straight(self, model, path: wt.StraightPath) -> None:
        p = self.params
        add_slab, chord_len = wt.make_slab_emitter(model, path)

        # 1. Ballast bands.
        fr = Frame((path.end[0] - path.start[0], path.end[1] - path.start[1]),
                   origin=path.start)
        for band in p.ballast_bands:
            grain = band.grain or p.grain
            for sign in (-1, +1):
                a, b = sign * band.inner, sign * band.outer
                add_slab(0.0, 1.0, min(a, b), max(a, b),
                         *(band.beam or (0.0, p.ballast_top_z)), band.color,
                         dither_keep=band.keep, sides=bool(band.beam),
                         material=RAIL if p.swept else None,
                         shader=grain and ws.gravel(
                             band.color, grain, fr, chord_len))

        # 2. Cross-ties and rails.
        for s0, s1, x0, x1, z, color, material in p.track(
                chord_len, away=path.end[1] >= path.start[1]):
            add_slab(s0 / chord_len, s1 / chord_len, x0, x1, z, z, color,
                     sides=False, material=material)


# --- Per-tier scene helper --------------------------------------------------

def make_tier(params: RailParams):
    """Wire one rail tier up for hex bake + square verification.

    Each tier's `scene.py` reduces to::

        from infrastructure.rail_tracks.rail_params import RAIL_080, make_tier
        CS, bake_pakset = make_tier(RAIL_080)
        if __name__ == "__main__":
            bake_pakset()

    The returned `CS` is the per-tier `RailCrossSection` instance
    (consumed by `way_verify.verify_square` for the dimetric diff
    against pak128 cells 1.5 / 1.6).  `bake_pakset()` delegates to
    `tools.threed.way_bake`, which writes the hex atlases next to the
    tier's `.dat` and the image block of that `.dat`.
    """
    cs = RailCrossSection(params)

    def bake_pakset() -> None:
        rewrite_images(RAIL_DIR / f"{params.name}.dat", {
            params.name: bake_way_atlases(
                cs, out_dir=RAIL_DIR, name=params.name, lone=True,
                has_double_slopes=params.has_double_slopes, winter=True)})

    return cs, bake_pakset


def verify_tier(scene_mod) -> None:
    """Square-projection verification + hex bake for one rail tier.

    Cropped refs, candidate renders, debug diffs land in the tier's
    own model dir under `infrastructure/rail_tracks/<name>/`.  Each
    tier's `build.py` reduces to::

        from . import scene
        from infrastructure.rail_tracks.rail_params import verify_tier
        if __name__ == "__main__":
            verify_tier(scene)
    """
    name = scene_mod.CS.params.name
    way_verify.verify_square(
        scene_mod=scene_mod,
        sheet_path=RAIL_DIR / f"{name}.png",
        here=RAIL_DIR / name,
    )
