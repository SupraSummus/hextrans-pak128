"""The fourteen elevated tracks: the rails of the track tier each is
named for (`rail_params.py`) on a viaduct (`tools/threed/viaduct.py`).

pak128 has them in three families: open tracks on blue steel, girders
under the deck, then trusses beside it; ballast on arches of stone and
then of concrete; and the fast lines on steel frames or on concrete, a
trough that closes into a tube.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from infrastructure.rail_tracks import rail_params as rp
from tools.threed import viaduct as vd
from tools.threed.viaduct import BLUE, CONCRETE, STONE, STONE_TRIM

ROOT = Path(__file__).resolve().parents[1]

STEEL = (126, 180, 228)
STEEL_DARK = (74, 118, 158)
PALE = (250, 250, 246)
RUBBLE = (196, 178, 150)
RAILING = (60, 140, 150)


def open_track(params):
    """The track without ballast, its ties on two steel stringers."""
    bands = (rp.BallastBand(0.03, 0.065, 1.0, STEEL_DARK),)
    return rp.RailCrossSection(replace(
        params, ballast_bands=bands, grain=None, tie_half_w=0.13))


def ballasted(params, parts, half_w=0.485):
    """The track on gravel from side to side, of its bed's colour."""
    bed = params.ballast_bands[0].color
    bare = rp.RailCrossSection(replace(params, ballast_bands=(
        rp.BallastBand(0.0, 0.11, 0.6, bed),)))
    return vd.Viaduct(bare, half_w, parts, floor=vd.Ballast(bed, params.grain))


def girder(**kw):
    """The lattice girder under an open track's sides."""
    return vd.Lattice(-0.17, -0.02, STEEL, **kw)


def steel(params, legs, *more):
    return vd.Viaduct(open_track(params), 0.27, (legs, girder(), *more))


def masonry_legs(colour, block):
    return vd.Legs(0.075, colour, STEEL_DARK, block=block, top=-0.16)


def arches(params, stone, trim, parapet=None, **kw):
    return ballasted(params, (
        vd.Arcade(colour=stone, ring=trim, **kw),
        parapet or vd.Parapet(post=trim, panel=BLUE, kerb=stone)))


# The section of the concrete trough and tubes, `(half_w, z)` from the
# foot under the deck up.
TROUGH = ((0.36, -0.13), (0.46, -0.07), (0.485, 0.0), (0.485, 0.13))
TUBE = ((0.36, -0.13), (0.45, -0.07), (0.485, 0.02), (0.485, 0.12),
        (0.475, 0.24), (0.44, 0.35), (0.37, 0.43))
VAULT = TUBE + ((0.26, 0.485), (0.13, 0.51), (0.012, 0.52))
STEM = vd.Stem((0.12, 0.18), (0.16, 0.38), PALE, neck=-0.4)

TIERS = {
    "rail_60_elevated": steel(
        rp.RAIL_060, vd.Legs(0.055, STEEL, STEEL_DARK, steel=True)),
    "rail_80_elevated": steel(
        rp.RAIL_080, masonry_legs((190, 162, 130), (0.06, 0.035))),
    "rail_80b_elevated": steel(
        rp.RAIL_080B, vd.Legs(0.07, CONCRETE, STEEL_DARK, top=-0.16)),
    "rail_100_elevated": steel(
        rp.RAIL_100, masonry_legs((226, 212, 188), (0.075, 0.05)),
        vd.Lattice(0.0, 0.3, STEEL, pitch=0.29, lean=0.2, shortest=1.0,
                   member=0.014)),
    "rail_120b_elevated": steel(
        rp.RAIL_120B, vd.Legs(0.07, CONCRETE, STEEL_DARK, top=-0.16),
        vd.Lattice(0.0, 0.32, STEEL, pitch=0.29, shortest=1.0,
                   member=0.014)),
    "rail_120_elevated": arches(
        rp.RAIL_120, RUBBLE, (204, 198, 186), block=(0.065, 0.05)),
    "rail_140_elevated": arches(
        rp.RAIL_140, STONE, STONE_TRIM),
    "rail_160_elevated": arches(
        rp.RAIL_160, CONCRETE, (250, 250, 246), block=None, pier=0.13,
        spring=-0.34),
    "rail_180_elevated": arches(
        rp.RAIL_180, PALE, (255, 255, 252), block=None, pier=0.08,
        spring=-0.24, crown=-0.09,
        parapet=vd.Rail(colour=RAILING, post=RAILING, kerb=PALE)),
    "rail_200_elevated": ballasted(rp.RAIL_200, (
        vd.Slab(0.03, STEEL_DARK),
        vd.Legs(0.075, STEEL, STEEL_DARK, steel=True, top=-0.03),
        vd.Lattice(-0.2, -0.03, STEEL, pitch=0.17, web="x"),
        vd.Lattice(0.0, 0.13, STEEL, pitch=0.17, inset=0.02))),
    "rail_240_elevated": ballasted(rp.RAIL_240, (
        vd.Slab(0.03, STEEL_DARK),
        vd.Legs(0.075, STEEL, STEEL_DARK, steel=True, top=-0.03),
        vd.Lattice(-0.17, -0.03, STEEL, pitch=0.17),
        vd.Lattice(0.0, 0.1, STEEL, pitch=0.17, inset=0.02),
        vd.Lattice(0.1, 0.42, STEEL, pitch=0.5, inset=0.02, posts=False,
                   member=0.016, shortest=1.0),
        vd.Portals(0.42, STEEL, at=(0.25, 0.75)))),
    "rail_280_elevated": ballasted(rp.RAIL_280, (
        vd.Shell(TROUGH, PALE), STEM)),
    "rail_320_elevated": ballasted(rp.RAIL_320, (
        vd.Shell(TUBE, PALE, windows=((3, 5),)), STEM)),
    "rail_400_elevated": ballasted(rp.RAIL_400, (
        vd.Shell(VAULT, PALE, windows=((3, 5), (6, 9))), STEM)),
}


if __name__ == "__main__":
    vd.bake(TIERS, ROOT)
