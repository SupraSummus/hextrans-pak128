"""The fourteen elevated tracks: the rails of the track tier each is
named for (`rail_params.py`) on a viaduct (`tools/threed/viaduct.py`).

pak128 has them in three families: open tracks on blue steel, girders
under the deck, then trusses beside it; ballast on arches of stone and
then of concrete; and the fast lines on steel frames or on concrete, a
trough that closes into a tube.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

from infrastructure.rail_tracks import rail_params as rp
from tools.threed.building_kit import AMBIENT
from tools.threed.deck import RAILING, STEEL, STEEL_DARK
from tools.threed.girders import Floor, Lattice, Portals, Shell, Slab
from tools.threed.parapets import Parapet, Rail
from tools.threed.piers import SUNK, Arcade, Knees, Legs, Panels, Stem
from tools.threed.square_diff import tier_views
from tools.threed.stonework import (
    BLOCKS, BRICK, CONCRETE, DARK_CONCRETE, DARK_RUBBLE, GREY_CONCRETE, MESH,
    PALE_CONCRETE, RUBBLE, TRIM)
from tools.threed.viaduct import DROP, Ballast, Viaduct
from tools.threed.way_bake import BACK_FRONT, bake_tiers

ROOT = Path(__file__).resolve().parents[1]

STRINGER = (112, 118, 128)
PALE = (236, 236, 234)


class OpenTrack(rp.RailCrossSection):
    """A track that is steelwork itself, for the light of the rest of it."""
    ambient = AMBIENT


def open_deck(params):
    """The track without ballast or ties, on a steel stringer to each rail
    and a frame of steel."""
    bands = (rp.BallastBand(0.039, 0.084, 1.0, STRINGER,
                            beam=(-0.07, params.tie_top_z)),)
    return Viaduct(OpenTrack(replace(
        params, ballast_bands=bands, grain=None, n_ties=0)), 0.2,
        (Floor(STEEL),), runs_on=True)


def ballasted(params, parts, half_w=0.485):
    """The track on gravel from side to side, of its bed's colour."""
    bed = params.ballast_bands[0].color
    bare = rp.RailCrossSection(replace(params, ballast_bands=(
        rp.BallastBand(0.0, 0.11, 0.6, bed),)))
    return Viaduct(bare, half_w, parts, runs_on=True,
                   floor=Ballast(bed, params.grain, params.swept_w))


def steel(params, legs, *more):
    """An open track on legs far out."""
    return open_deck(params).plus(legs, *more)


def on(stone, half=0.0625):
    return Legs(half, stone, STEEL, out=0.4375)


GIRDER = Lattice(-0.24, -0.02, STEEL, pitch=0.1, tied=True)
TRUSS = Lattice(-0.04, 0.35, STEEL, web="x", member=0.015, thin=0.009,
                shortest=0.6, braced=True)
# One to each tile.
TILE_TRUSS = replace(TRUSS, full=(1, -1))


def arches(params, stone, parapet=None, **kw):
    return ballasted(params, (
        Arcade(stone, **kw), parapet or Parapet(stone, kerb=TRIM)))


# The sections of the concrete trough and of the tubes over it, `(half_w,
# z)` from the foot under the deck up; the tubes lean in at the top.  Only
# the trough closes a dead end.
TROUGH = ((0.42, -0.20), (0.45, -0.12), (0.48, -0.06), (0.5, 0.0),
          (0.5, 0.145))
TUBE = ((0.5, 0.145), (0.5, 0.38), (0.48, 0.44), (0.45, 0.49),
        (0.42, 0.54), (0.38, 0.59), (0.33, 0.63), (0.28, 0.655))
VAULT = TUBE + ((0.17, 0.705), (0.09, 0.73), (0.0, 0.745))
WINDOWS, RIBS = (0.15, 0.52, 0.5), (0.665, 0.745, 0.5)
STEM = Stem((0.12, 0.26), (0.16, 0.42), CONCRETE.colour, neck=-0.4)


def concrete(params, *over):
    """The trough on stems, with what is `over` it."""
    return ballasted(params, (Shell(TROUGH, CONCRETE), *over, STEM))


TOWERS = Legs(0.13, STEEL, STEEL, top=-0.03, split=True)
PARAPET = Lattice(-0.03, 0.15, STEEL, pitch=0.125, inset=0.0,
                  kerb=STEEL)

TIERS = {
    "rail_60_elevated": steel(rp.RAIL_060, on(STEEL), GIRDER),
    "rail_80_elevated": steel(rp.RAIL_080, on(DARK_RUBBLE), GIRDER),
    "rail_80b_elevated": steel(rp.RAIL_080B, on(DARK_CONCRETE)),
    "rail_100_elevated": steel(
        rp.RAIL_100, on(BLOCKS), TILE_TRUSS),
    "rail_120b_elevated": steel(rp.RAIL_120B, on(DARK_CONCRETE), TRUSS),
    "rail_120_elevated": arches(
        rp.RAIL_120, RUBBLE),
    "rail_140_elevated": arches(
        rp.RAIL_140, BRICK),
    "rail_160_elevated": arches(
        rp.RAIL_160, GREY_CONCRETE, Parapet(
            CONCRETE, share=0.16, coping=PALE, kerb=PALE),
        panels=SUNK),
    "rail_180_elevated": arches(
        rp.RAIL_180, PALE_CONCRETE, Rail(
            colour=RAILING, post=STEEL_DARK, kerb=PALE, bars=(0.125,),
            pitch=0.125, kerb_size=(0.075, 0.05)), pier=0.0625, leg=0.125,
        panels=Panels(0.125, 0.02, MESH)),
    "rail_200_elevated": ballasted(rp.RAIL_200, (
        Slab(0.03, STEEL), TOWERS, Knees(0.24, 0.55, STEEL),
        PARAPET)),
    "rail_240_elevated": ballasted(rp.RAIL_240, (
        Slab(0.03, STEEL), TOWERS, replace(PARAPET, top=0.18),
        Portals(0.18, 0.67, 0.15, STEEL, member=0.015))),
    "rail_280_elevated": concrete(rp.RAIL_280),
    "rail_320_elevated": concrete(
        rp.RAIL_320, Shell(TUBE, CONCRETE, (WINDOWS,), through=True)),
    "rail_400_elevated": concrete(
        rp.RAIL_400, Shell(VAULT, CONCRETE, (WINDOWS, RIBS),
                           through=True)),
}

square_views = partial(tier_views, TIERS, ROOT)


if __name__ == "__main__":
    bake_tiers(TIERS, ROOT, layers=BACK_FRONT, drop=DROP)
