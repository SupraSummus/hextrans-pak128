"""The six tram track tiers, built like the rail tiers on a narrow bed.

Through `RailCrossSection` they take the rail topology,
so a 120° bend follows the chord the trams drive.
Only tram_track_090_a lays ties;
tram_track_050_a is bare rails, for laying in a road.
Bed colours are band medians of each tier's pak128 straights
over the top-face shade, as `measure_tier.py` reads rail tiers.
`Image[-]`, the cursor and the icon stay on the legacy sheet.

    python3 -m infrastructure.tram_tracks.hex_trams.scene
"""
from __future__ import annotations

from pathlib import Path

from infrastructure.rail_tracks.rail_params import (
    BallastBand, RailCrossSection, RailParams)
from tools.threed.building_kit import rewrite_images
from tools.threed.way_bake import bake_way_atlases, dat_image_lines

TRAM_DIR = Path(__file__).resolve().parent.parent

RAIL = (198, 186, 179)
TIE = (140, 126, 90)
CORE, EDGE = 0.12, 0.15


def _bed(core, edge) -> tuple[BallastBand, ...]:
    return (BallastBand(0.0, CORE, 1.0, core),
            BallastBand(CORE, EDGE, 1.0, edge))


def _tier(name, bed=(), *, n_ties=0, **kw) -> RailParams:
    """Ties, where a tier lays them, span the core."""
    return RailParams(name=name, ballast_bands=bed, tie_color=TIE,
                      rail_color=RAIL, tie_half_w=CORE, n_ties=n_ties, **kw)


TIERS = (
    _tier("tram_track_050_a", has_double_slopes=True),
    # Asphalt edged in ochre.
    _tier("tram_track_070_a", _bed((128, 119, 100), (183, 158, 70)),
          has_double_slopes=True),
    # Grey paving.
    _tier("tram_track_070_b", _bed((168, 161, 156), (150, 149, 148)),
          has_double_slopes=True),
    # Olive ties on ochre gravel.
    _tier("tram_track_090_a", _bed((193, 167, 66), (186, 160, 70)),
          n_ties=RailParams.n_ties),
    # Grass between kerbs.
    _tier("tram_track_090_b", _bed((122, 161, 66), (148, 149, 139))),
    # Pale concrete.
    _tier("tram_track_110_a", _bed((188, 190, 192), (166, 167, 168))),
)


def bake_pakset() -> None:
    for p in TIERS:
        bake_way_atlases(RailCrossSection(p), out_dir=TRAM_DIR, name=p.name,
                         has_double_slopes=p.has_double_slopes)
        lines = [f"Image[-][0]={p.name}.1.0"] + dat_image_lines(
            p.name, has_double_slopes=p.has_double_slopes)
        rewrite_images(TRAM_DIR / f"{p.name}.dat", {p.name: lines})


if __name__ == "__main__":
    bake_pakset()
