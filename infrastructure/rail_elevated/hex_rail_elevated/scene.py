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
from tools.threed import viaduct as vd
from tools.threed.stonework import BLOCKS, BRICK, CONCRETE, RUBBLE, TRIM

ROOT = Path(__file__).resolve().parents[1]

STEEL = vd.STEEL
STRINGER = (72, 76, 84)
PALE = (236, 236, 234)


def open_track(params):
    """The track without ballast or ties, on a steel stringer to each
    rail."""
    bands = (rp.BallastBand(0.03, 0.095, 1.0, STRINGER),)
    return rp.RailCrossSection(replace(
        params, ballast_bands=bands, grain=None, n_ties=0))


def ballasted(params, parts, half_w=0.485):
    """The track on gravel from side to side, of its bed's colour."""
    bed = params.ballast_bands[0].color
    bare = rp.RailCrossSection(replace(params, ballast_bands=(
        rp.BallastBand(0.0, 0.11, 0.6, bed),)))
    return vd.Viaduct(bare, half_w, parts, floor=vd.Ballast(bed, params.grain))


def steel(params, legs, *more):
    """An open track on a frame of steel, on legs far out."""
    return vd.Viaduct(open_track(params), 0.2,
                      (legs, vd.Floor(STEEL), *more))


def on(stone, half=0.0625):
    return vd.Legs(half, stone, STEEL)


GIRDER = vd.Lattice(-0.23, -0.02, STEEL, pitch=0.125)
TRUSS = vd.Lattice(0.0, 0.35, STEEL, pitch=0.25, web="x", member=0.013,
                   shortest=0.6, braced=True)


def arches(params, stone, parapet=None, **kw):
    return ballasted(params, (
        vd.Arcade(stone, **kw), parapet or vd.Parapet(stone, kerb=TRIM)))


# The section of the concrete trough and tubes, `(half_w, z)` from the
# foot under the deck up; the tubes lean in at the top.
KEEL = ((0.42, -0.20), (0.45, -0.12), (0.48, -0.06), (0.5, 0.0))
TROUGH = KEEL + ((0.5, 0.145),)
TUBE = KEEL + ((0.5, 0.38), (0.48, 0.44), (0.45, 0.49), (0.42, 0.54),
               (0.38, 0.59), (0.33, 0.63), (0.28, 0.655))
VAULT = TUBE + ((0.17, 0.705), (0.09, 0.73), (0.0, 0.745))
WINDOWS, RIBS = (0.15, 0.52, 0.5), (0.665, 0.745, 0.5)
STEM = vd.Stem((0.12, 0.26), (0.16, 0.42), CONCRETE.colour, neck=-0.4)

TOWERS = vd.Legs(0.13, STEEL, STEEL, top=-0.03)
PARAPET = vd.Lattice(-0.03, 0.13, STEEL, pitch=0.125)
# The frames over the 240, here and on its bridge.  pak128's stand 0.69
# high, but over a bridge ramp of two steps a cell holds no more than this.
FRAME_TOP = 0.62

TIERS = {
    "rail_60_elevated": steel(rp.RAIL_060, on(STEEL), GIRDER),
    "rail_80_elevated": steel(rp.RAIL_080, on(RUBBLE), GIRDER),
    "rail_80b_elevated": steel(rp.RAIL_080B, on(CONCRETE)),
    "rail_100_elevated": steel(
        rp.RAIL_100, on(BLOCKS), replace(TRUSS, lean=0.23)),
    "rail_120b_elevated": steel(rp.RAIL_120B, on(CONCRETE), TRUSS),
    "rail_120_elevated": arches(
        rp.RAIL_120, RUBBLE),
    "rail_140_elevated": arches(
        rp.RAIL_140, BRICK),
    "rail_160_elevated": arches(
        rp.RAIL_160, CONCRETE, vd.Parapet(
            CONCRETE, share=0.16, coping=PALE, kerb=PALE)),
    "rail_180_elevated": arches(
        rp.RAIL_180, CONCRETE, vd.Rail(
            colour=vd.RAILING, post=vd.STEEL_DARK, kerb=PALE, bars=(0.125,),
            pitch=0.125, kerb_size=(0.075, 0.05)), pier=0.07),
    "rail_200_elevated": ballasted(rp.RAIL_200, (
        vd.Slab(0.03, STEEL), TOWERS, vd.Knees(0.3, 0.42, STEEL),
        PARAPET)),
    "rail_240_elevated": ballasted(rp.RAIL_240, (
        vd.Slab(0.03, STEEL), TOWERS, replace(PARAPET, top=0.18),
        vd.Portals(0.18, FRAME_TOP, 0.15, STEEL))),
    "rail_280_elevated": ballasted(rp.RAIL_280, (
        vd.Shell(TROUGH, CONCRETE), STEM)),
    "rail_320_elevated": ballasted(rp.RAIL_320, (
        vd.Shell(TUBE, CONCRETE, (WINDOWS,)), STEM)),
    "rail_400_elevated": ballasted(rp.RAIL_400, (
        vd.Shell(VAULT, CONCRETE, (WINDOWS, RIBS)), STEM)),
}

square_views = partial(vd.square_views, TIERS, ROOT)


if __name__ == "__main__":
    vd.bake(TIERS, ROOT)
