"""The six tram track tiers, built like the rail tiers on a narrow bed.

Through `RailCrossSection` they take the rail topology,
so a 120° bend follows the chord the trams drive.
Only tram_track_090_a lays ties;
tram_track_050_a is bare rails, for laying in a road.
Bed colours are band medians of each tier's pak128 straights
over the top-face shade, as `measure_tier.py` reads rail tiers.
Traffic keeps the paved ones clear of snow; pak128 drew it lying on the
other two alone, tram_track_070_b and tram_track_090_b.
The cursor and the icon stay on the legacy sheet.

    python3 -m infrastructure.tram_tracks.hex_trams.scene
"""
from __future__ import annotations

from pathlib import Path

from infrastructure.rail_tracks.rail_params import (
    FINE, BallastBand, RailCrossSection, RailParams)
from tools.threed.building_kit import rewrite_images
from tools.threed.square_diff import straights
from tools.threed.way_bake import bake_way_atlases, dat_image_lines

TRAM_DIR = Path(__file__).resolve().parent.parent

RAIL = ((198, 186, 179), (86, 67, 57))
TIE = ((148, 133, 90), (128, 119, 100))
CORE, EDGE = 0.12, 0.15


def _bed(core, edge) -> tuple[BallastBand, ...]:
    return (BallastBand(0.0, CORE, 1.0, core),
            BallastBand(CORE, EDGE, 1.0, edge))


def _tier(name, bed=(), *, n_ties=0, **kw) -> RailParams:
    """Ties, where a tier lays them, span the core.  The rails lie sunk in
    the street, lower than a railway's."""
    return RailParams(name=name, ballast_bands=bed, tie_colors=TIE,
                      rail_colors=RAIL, tie_half_w=CORE, n_ties=n_ties,
                      rail_foot_half_w=0.021, buffer_stops=False,
                      tie_top_z=0.007, rail_foot_z=0.009, rail_top_z=0.01,
                      grain=FINE, **kw)


TIERS = (
    _tier("tram_track_050_a", swept=True, has_double_slopes=True),
    # Asphalt edged in ochre.
    _tier("tram_track_070_a", _bed((120, 112, 90), (183, 158, 70)),
          swept=True, has_double_slopes=True),
    # Grey paving.
    _tier("tram_track_070_b", _bed((162, 154, 149), (150, 149, 148)),
          has_double_slopes=True),
    # Olive ties on ochre gravel.
    _tier("tram_track_090_a", _bed((193, 167, 66), (186, 160, 70)),
          n_ties=RailParams.n_ties, swept=True),
    # Grass between kerbs.
    _tier("tram_track_090_b", _bed((118, 154, 62), (148, 149, 139))),
    # Pale concrete.
    _tier("tram_track_110_a", _bed((182, 183, 184), (166, 167, 168)),
          swept=True),
)


def bake_pakset() -> None:
    for p in TIERS:
        kw = dict(has_double_slopes=p.has_double_slopes, lone=True,
                  winter=not p.swept)
        bake_way_atlases(RailCrossSection(p), out_dir=TRAM_DIR, name=p.name,
                         **kw)
        rewrite_images(TRAM_DIR / f"{p.name}.dat",
                       {p.name: dat_image_lines(p.name, **kw)})


def square_views():
    return [v for p in TIERS for v in straights(
        f"infrastructure/tram_tracks/{p.name}.dat/{p.name}",
        RailCrossSection(p))]


if __name__ == "__main__":
    bake_pakset()
