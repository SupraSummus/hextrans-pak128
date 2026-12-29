"""The landmarks of `special_buildings/city`: churches, a mosque, old
houses, an arch, the Atomium."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.laid import (
    PX, UP, blocks, hipped, slates, stones)
from tools.threed.panes import SomeLit
from tools.threed.plot import (
    COBBLE, CORNERS, DARK_STONE, GOLD, PLOT, RED, WHITE, arches,
    bed_square, cobbled, lathe, limb, loft, on_wall, paved, polished, pyramid,
    railing, rod, slab, spire, viewer)
from tools.threed.props import (
    along, fir, hedge, leafy, shade,
    shrub)
from tools.threed.shaders import everywhere, speckle_shader
from tools.threed.sights import arch_curve, archway, cross
from tools.threed.snow import Swept, kept_clear, patched
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_post, add_prism, add_spheroid)
from tools.threed.special_colours import (
    LAMP_GREEN, LAMP_RED, LAMP_WHITE, LAMP_YELLOW, WINDOW,
    WINDOW_GREY)
from tools.threed.textures import (
    flowers, render_coat, sheeting, trail, windows, yard)
from tools.threed.trees import poplar, tree
from tools.threed.words import built

from .parts import plan

STONE = (196, 190, 176)


def crescent(model, f: Frame, z, h, colour):
    """A new moon on a pole, `h` tall in all, seen from `+s` and open to
    the upper right."""
    r = 0.028
    mid = z + h - r
    limb(model, f, [(0, 0, z), (0, 0, mid - r)], 0.012, colour)
    limb(model, f, [(0, r * math.cos(a), mid + r * math.sin(a)) for a in
                    (math.radians(80 + 32 * k) for k in range(9))], 0.016,
         colour)


BRICK = (184, 94, 62)


def tent(fr: Frame, brick, trim, green):
    """The middle tower of St Basil's: rows of little gables, a chequered
    band, a tent with dotted ribs."""
    brick, trim, green = (np.array(c, float) for c in (brick, trim, green))

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        a = np.arctan2(p, s) * 8 / math.pi      # sixteen to the round
        gable = (wz / 0.1 + 0.5 * np.abs(a % 2.0 - 1.0)) % 1.0 < 0.3
        odd = (np.floor(a * 2) + np.floor(wz / 0.03)) % 2 > 0
        rgb = np.where(gable[:, None], trim, brick)
        band = wz > 1.18
        rgb[band] = np.where(odd[:, None], trim, green)[band]
        up = wz > 1.28
        dots = (np.abs(a % 2.0 - 1.0) < 0.3) & (wz / 0.045 % 1.0 < 0.55)
        dot = np.where((wz > 1.45)[:, None], trim, green)
        rgb[up] = np.where(dots[:, None], dot, brick)[up]
        return everywhere(rgb)
    return shader


def church(model, fr, *, paints, **parts):
    """In a churchyard behind a low wall, a red path and a kerb of cobbles
    along the right side.  Each hall is a gabled house, and the tower has a
    parapet round its roof and a cross on it."""
    built(
        model, fr, facing="left", paints=dict(
            grass=(92, 112, 56), path=(136, 72, 66), brown=(110, 60, 36),
            leaf=(92, 146, 40), hedge=(80, 136, 32), iron=(75, 80, 84),
            louvre=(70, 50, 32), green=LAMP_GREEN, red=LAMP_RED,
            yellow=LAMP_YELLOW) | paints,
        cobbles=dict(at=[30.2, 0], wide=3.6, deep=64),
        lawn=dict(at=[-5, 0], wide=54, deep=64),
        yard=dict(at=[25, 0], wide=7, deep=64, paint="path"),
        yard_front=dict(at=[13.5, 29], wide=17, deep=5.5, paint="path"),
        wall=dict(at=[-30, 0], wide=2, deep=62, high=8, sides=["left"],
                  laid="bricks", paint="yard_wall"),
        wall_front=dict(at=[-22, 30], wide=16, deep=2, high=8,
                        sides=["front"], laid="bricks", paint="yard_wall"),
        cross=dict(at=parts["tower"]["at"], on="tower", high=14,
                   paint="iron"),
        **parts)


# The parts of a church.  Its lights are narrow under round heads.
MASONRY = dict(paint="wall", brick=dict(paint="joint", share=0.2))
LIGHT = dict(wide=2.4, arch=True, rim="reveal")
WEST = dict(front=1, wide=5, low=13, high=31, arch=True, paint="green",
            rim="brown")
SQUARE_TOWER = MASONRY | dict(
    wide=10.5, deep=10.5, deck="reveal", corners=dict(wide=1.3, paint="pale"),
    parapet=dict(high=3, paint="pale"))


def church_02(model, fr):
    """Sandstone under teal roofs: a nave crossed by two gabled halls, a
    chapel towards the front left and a square tower before it."""
    blue, teal = dict(paint="blue", eaves=1), dict(paint="teal", eaves=1)
    church(
        model, fr, paints=dict(
            wall=(204, 172, 122), joint=(155, 126, 86), pale=(240, 208, 150),
            reveal=(128, 109, 78), yard_wall=(230, 196, 140),
            blue=(82, 146, 158), teal=(116, 186, 168)),
        chapel=MASONRY | dict(
            at=[-5.2, 15.7], wide=17.5, deep=31.5, high=25,
            windows=LIGHT | dict(right=[3], low=8, high=18),
            windows_west=WEST | dict(goods=["lilac", "yellow", "yellow"]),
            roof=blue | dict(along="deep", high=15)),
        nave=MASONRY | dict(at=[0.8, 0.8], wide=19, deep=29.4, high=28.5,
                            roof=blue | dict(along="deep", high=22)),
        choir=MASONRY | dict(at=[0, -21.4], wide=14.5, deep=15, high=29,
                             roof=blue | dict(along="deep", high=16.5)),
        transept_left=MASONRY | dict(at=[-9.3, -2.3], wide=18.6, deep=15,
                                     high=27, roof=teal | dict(high=24)),
        transept=MASONRY | dict(
            at=[11.9, -5.2], wide=23.7, deep=14.5, high=28,
            windows=LIGHT | dict(right=1, low=21, high=35),
            windows_low=LIGHT | dict(front=[20.5], low=13, high=23),
            roof=teal | dict(high=19)),
        aisle=MASONRY | dict(
            at=[10.8, 9.3], wide=11.4, deep=18.6, high=21,
            windows=LIGHT | dict(right=[4.6, 11.4], low=11, high=19),
            roof=blue | dict(kind="shed", side="right", high=12)),
        tower=SQUARE_TOWER | dict(
            at=[14.5, 22.2], high=54.5,
            windows=dict(all=1, abreast=2, wide=1.4, low=33, high=50,
                         paint="louvre"),
            windows_sill=dict(all=1, wide=4.6, low=26, high=30.5,
                              paint="brown"),
            door=dict(front=1, wide=4, high=13, arch=True, paint="wood",
                      rim="stone")),
        post=dict(at=[-18, -2.3], foot=50, high=7, paint="iron"),
        post_nave=dict(at=[0, -13.5], foot=50, high=6,
                       paint="iron"),
        post_choir=dict(at=[0, -28.5], foot=45, high=6,
                        paint="iron"),
        post_transept=dict(at=[23, -5.2], foot=46, high=6,
                           paint="iron"),
        fir=dict(at=[18.6, -28], high=43, wide=14.5, paint="leaf"),
        fir_low=dict(at=[[14.5, -26], [-27, 23.7]], high=33, wide=12,
                     paint="leaf"),
        bush=dict(at=[[4, 25], [26, -20]], high=12, wide=11, paint="hedge"),
        shrub=dict(at=[19.5, 7], wide=6, deep=16, high=9),
        lamps=dict(at=[[22.2, 30], [26.8, -9.8]], high=13))


def church_03(model, fr):
    """The dark church: a hall across the front of its nave and a chapel
    before that, two gabled porches on the right side, the tower behind."""
    slate, light = dict(eaves=1), dict(paint="light", eaves=1)
    church(
        model, fr, paints=dict(
            wall=(104, 85, 63), joint=(80, 64, 46), pale=(120, 98, 72),
            reveal=(62, 51, 38), yard_wall=(150, 120, 84),
            roof=(88, 80, 92), light=(140, 128, 118)),
        chapel=MASONRY | dict(
            at=[1, 23.5], wide=16.5, deep=16, high=26.5,
            windows_west=WEST | dict(goods=["yellow", "red"]),
            roof=slate | dict(along="deep", high=18)),
        hall=MASONRY | dict(at=[1.5, 22.2], wide=19.6, deep=15.5, high=33,
                            roof=light | dict(high=24)),
        nave=MASONRY | dict(at=[2.6, -0.5], wide=19.6, deep=36, high=28.5,
                            roof=slate | dict(along="deep", high=20)),
        choir=MASONRY | dict(at=[2, -24.5], wide=14.5, deep=12, high=28.5,
                             roof=slate | dict(along="deep", high=16)),
        transept_front=MASONRY | dict(
            at=[9.3, 4.6], wide=18.6, deep=12.4, high=24,
            windows=LIGHT | dict(right=1, low=13, high=27),
            roof=light | dict(high=15)),
        transept_back=MASONRY | dict(
            at=[11.1, -15.5], wide=22.2, deep=10.3, high=26.5,
            windows=LIGHT | dict(right=1, low=18, high=29),
            roof=light | dict(high=12.5)),
        aisle=MASONRY | dict(
            at=[13.7, -3], wide=6.7, deep=37, high=23,
            windows=LIGHT | dict(front=[4.6], right=[4, 19.6, 24.3], low=11,
                                 high=20),
            roof=light | dict(kind="shed", side="right", high=9)),
        tower=SQUARE_TOWER | dict(
            at=[-9.3, -16], high=59,
            windows=dict(all=1, abreast=2, wide=1.4, low=37, high=53,
                         paint="louvre")),
        post=dict(at=[-7.8, 22.2], foot=56, high=5, paint="wall"),
        post_choir=dict(at=[2, -30], foot=44, high=5,
                        paint="wall"),
        post_transept=dict(at=[18.3, 4.6], foot=38, high=5,
                           paint="wall"),
        tree=dict(at=[-23.7, 20.6], high=29, wide=20.6, paint="hedge"),
        tree_low=dict(at=[22.7, 22.7], high=18, wide=14.5, paint="hedge"),
        shrub=dict(at=[20, -10.8], wide=3, deep=20, high=8),
        lamps=dict(at=[[15.5, 29], [25.8, -21.7]], high=13))


def church_04(model, fr):
    """A mosque: a stone cube under a wide dome, two gates in its left
    wall, a round minaret behind it and a garden along the right one."""
    built(
        model, fr, facing="left", paints=dict(
            wall=(126, 108, 93), pale=(154, 138, 120), copper=(126, 160, 149),
            gate=(170, 116, 48), dark=(96, 60, 24),
            leaf=(70, 30, 34), rug=(134, 84, 88), dusk=(118, 100, 116),
            glass=(88, 88, 88), mould=(66, 74, 38), box=(57, 58, 30),
            frond=(74, 128, 32), palm=(20, 92, 24)),
        yard=dict(paint=(146, 132, 115)),
        house=dict(at=[-6.5, 6.5], wide=45, deep=41, high=53.5, deck="pale",
                   laid="smooth", stain={},
                   door=dict(front=[12, 33], wide=13, high=38, deep=3,
                             arch="pointed", paint="gate", reveal="dark")),
        ring=dict(at=[-6.5, 6.5], round=True, wide=42, foot=53, high=2,
                  paint="pale", deck="pale", laid="smooth"),
        dome=dict(at=[-6.5, 6.5], wide=40, foot=55, paint="copper"),
        annex=dict(at=[3, -20], wide=26, deep=12, high=48, deck="dusk",
                   laid="smooth", parapet=dict(high=4, paint="pale")),
        slab_leaf=dict(at=[[-10.8, 28.5], [10.2, 28.5]], deep=3, high=17,
                       paint="leaf"),
        slabs=dict(at=[[-15, 30], [6, 30]], wide=8, deep=3.5, paint="rug"),
        lamps=dict(at=[[-28, 30], [14.5, 29.5]], high=13),
        minaret=dict(at=[15.5, -22.5], round=True, wide=13, high=60,
                     stain={},
                     ledge=dict(low=54, high=1, out=0.4, paint="pale"),
                     windows={"1": 1, "wide": 2.5, "low": 28, "high": 36}),
        gallery=dict(at=[15.5, -22.5], round=True, wide=18, foot=60, high=4,
                     deck="dusk", parapet=dict(high=4, paint="pale")),
        turret=dict(at=[15.5, -22.5], round=True, wide=10, foot=64, high=12,
                    ledge=dict(low=10.5, high=1.5, out=0.6, paint="pale")),
        dome_small=dict(at=[15.5, -22.5], wide=10, foot=76, paint="copper"),
        bed=dict(at=[24, -4.5], wide=13, deep=54, paint="mould"),
        hedge=dict(at=[24, -4.5], wide=13, deep=54, high=3, paint="box",
                   sides=["front", "right", "back"]),
        bush=dict(at=[[25, 14], [26, 5], [26, -5], [25, -15], [26, -25]],
                  high=7, wide=9, paint="frond"),
        palm=dict(at=[[21, 18], [22, -4], [20, -20]], high=19, wide=14),
        palm_light=dict(at=[[25, 11], [26, 1], [26, -11], [25, -23]],
                        high=14, wide=13, paint="frond"))


# Three lights under a pierced round.
LIGHTS = dict(abreast=3, wide=1.1, paint="dark")
ROSE = dict(round=True, wide=5, paint="dark", panes=[2, 2], posts="tracery")


def church_06(model, fr):
    """A white church, its stone weathered, under black roofs: the tower
    before the gable on the left, dormers round the foot of its spire; a
    tree at the corner, a garden behind a fence along the right."""
    soot = dict(by=0.42)
    tower = dict(at=[-7.5, 18.5], stain=soot,
                 corners=dict(wide=2, paint="pale"))
    skirt = dict(kind="hip", eaves=1.6, slope=[[2.7, 6]])
    built(
        model, fr, facing="left", paints=dict(
            wall=(202, 194, 185), pale=(222, 216, 207), shadow=(124, 118, 112),
            dark=(44, 48, 54), tracery=(170, 165, 158), roof=(42, 36, 28),
            brown=(112, 62, 48), glass=(70, 80, 92), iron=(44, 44, 42),
            grass=(98, 108, 48), leaves=(100, 120, 34)),
        cobbles={},
        lawn=dict(at=[24.5, -7], wide=15, deep=48),
        nave=dict(at=[-7.5, -6], wide=49, deep=46, high=30, stain=soot,
                  door=dict(front=[6.5, 41], wide=5.5, high=17, arch=True,
                            paint="brown", rim="shadow"),
                  windows=dict(front=[7, 41], wide=3, low=22, high=30),
                  windows_lights=LIGHTS | dict(right=[21, 36.5], low=3,
                                               high=18),
                  windows_rose=ROSE | dict(right=[21, 36.5], low=19, high=24),
                  pilasters=dict(right=[1, 13.5, 29, 45], wide=1.5,
                                 paint="pale"),
                  roof=dict(along="deep", high=18.5)),
        tower=tower | dict(
            wide=14, high=77, pilasters=dict(all=[2.5, 11.5], wide=1,
                                             paint="shadow"),
            door=dict(front=1, wide=5, high=17, arch=True, paint="brown",
                      rim="shadow"),
            windows=LIGHTS | dict(front=1, low=32, high=46),
            windows_rose=ROSE | dict(front=1, low=48, high=54),
            windows_rose_high=ROSE | dict(front=1, wide=6, low=61, high=70),
            ledge=dict(low=76, high=1, out=1.4, paint="brown"), roof=skirt),
        belfry=tower | dict(
            wide=12, foot=77, high=26,
            windows=LIGHTS | dict(all=1, low=7, high=13.5),
            windows_rose=ROSE | dict(all=1, low=15, high=21),
            ledge=dict(low=25, high=1, out=1.4, paint="brown"), roof=skirt),
        spire=dict(at=[-7.5, 18.5], round=8, askew=22.5, wide=12, foot=106,
                   high=1, roof=dict(
                       kind="hip", eaves=0.5, high=49, dormers=dict(
                           all=1, wide=3.6, high=7.5, inset=0.6))),
        slab=dict(at=[[-26, 20], [9, 20], [-7.5, 28]], wide=8, deep=5,
                  high=0.8),
        tree=dict(at=[28, 27], high=40, wide=21),
        bush=dict(at=[[24, 12], [22, 2], [24, -8], [22, -18]], high=8,
                  wide=9),
        bush_low=dict(at=[[2, 20.5], [15, 20], [-31, 21]], high=6, wide=5),
        palings=dict(at=[[18, 17], [31.5, 17], [31.5, -27]],
                     ends=[[31.5, 17], [31.5, -27], [18, -27]], high=13,
                     paint="iron"))


def st_peter(model, fr):
    """A white basilica, its ribs and arches picked out in brown: a nave
    between aisles, a transept across the back under an octagonal
    lantern with a tall spire, a small one over the front."""
    ribs = dict(wide=1, paint="brown")
    line = dict(high=1, out=0.2, paint="brown")
    teeth = dict(wide=1, paint="brown")
    light = dict(rim="brown", paint="black")
    slit = dict(wide=1.2, paint="black")
    aisle = dict(
        wide=16, deep=39, high=20, corners=ribs,
        ledge=line | dict(low=19), ledge_low=line | dict(low=13),
        windows_teeth=teeth | dict(all=8, low=11, high=13),
        windows_teeth_high=teeth | dict(right=16, left=16, low=16, high=18),
        windows=light | dict(front=[8], wide=2.5, low=16, high=21),
        windows_slit=slit | dict(front=[8], low=5, high=8.5),
        windows_side=light | dict(right=[6, 14, 26, 34], left=[5, 13, 25, 33],
                                  wide=2.5, low=5, high=11),
        door=dict(right=[21], left=[18], wide=3.5, high=8, paint="wood",
                  rim="brown"))
    built(
        model, fr, paints=dict(
            wall=(250, 247, 243), brown=(166, 98, 56), roof=(62, 92, 114),
            wood=(110, 56, 44), black=(28, 24, 24), cross=(100, 124, 146),
            gold=(220, 200, 40)),
        cobbles={},
        aisle=aisle | dict(at=[21.5, 10.5], roof=dict(
            kind="shed", side="right", high=8, eaves=1)),
        aisle_left=aisle | dict(at=[-21.5, 10.5], roof=dict(
            kind="shed", side="left", high=8, eaves=1)),
        nave=dict(
            at=[0, 5], wide=27, deep=50, high=42.5, corners=ribs,
            ledge=line | dict(low=21), ledge_mid=line | dict(low=37),
            windows_teeth=teeth | dict(front=9, low=19, high=21),
            windows_teeth_high=teeth | dict(front=9, low=35, high=37),
            windows=light | dict(front=1, abreast=3, wide=3.6, low=24,
                                 high=34, arch=True),
            windows_blind=dict(front=1, abreast=3, wide=3, low=40, high=46,
                               arch=True, paint="wall", rim="brown"),
            windows_bell=dict(front=1, wide=4, low=48, high=52, round=True,
                              paint="black", panes=[2, 2], posts="gold"),
            windows_side=light | dict(sides=[11.5, 30], wide=8, low=26,
                                      high=37.5, arch=True, panes=[4, 1],
                                      posts=[70, 70, 72]),
            windows_slit=slit | dict(front=[4.5, 22.5], low=8, high=12),
            door_porch=dict(front=1, wide=9, high=18, arch=True, paint="wall",
                            rim="brown"),
            door=dict(front=1, wide=5, high=12, rim="brown"),
            roof=dict(along="deep", high=13.5, eaves=1)),
        transept=dict(
            at=[0, -18.5], wide=62, deep=19, high=44, corners=ribs,
            ledge=line | dict(low=22),
            windows_teeth=teeth | dict(sides=7, low=20, high=22),
            windows_teeth_high=teeth | dict(sides=7, low=38.5, high=40.5),
            windows=light | dict(sides=1, wide=4, low=30.5, high=37,
                                 round=True),
            windows_low=light | dict(sides=[4, 15], wide=2.5, low=25,
                                     high=30),
            windows_slit=slit | dict(sides=[3, 5, 14, 16], low=33, high=37),
            windows_top=light | dict(sides=[6.5, 12.5], wide=3.5, low=43,
                                     high=47),
            windows_niche=light | dict(faces=[9, 53], wide=3, low=27, high=37,
                                       arch=True, paint="wood"),
            door=dict(sides=[7], wide=5, high=9, arch=True, rim="brown"),
            roof=dict(high=12, eaves=1)),
        lantern=dict(
            at=[0, -21.5], round=8, wide=21, foot=42, high=24,
            corners=dict(wide=0.5, paint="brown"),
            ledge=line | dict(low=12),
            windows=light | dict(all=1, wide=3, low=13, high=21.5,
                                 arch=True),
            windows_slit=slit | dict(all=1, low=6, high=11),
            roof=dict(kind="hip", high=43, eaves=0, dormers=dict(
                all=1, wide=8.6, high=1, inset=0, glass="wall"))),
        cross=dict(at=[0, -21.5], foot=108, high=14, paint="cross"),
        turret=dict(at=[0, 21.5], round=8, wide=7, foot=52, high=11,
                    paint="roof", windows=slit | dict(all=1, low=5, high=9),
                    roof=dict(kind="hip", high=13, eaves=0.6)),
        cross_small=dict(at=[0, 21.5], foot=75, high=6, paint="cross"))


def st_benedict(model, fr):
    """Sandstone under green copper: a cross of gabled halls, its front
    between two slim towers, and over the crossing a great drum and dome
    with an angel on top."""
    wall, copper = (240, 186, 104), (62, 126, 88)
    brick = (190, 112, 92)
    pale = (252, 222, 160)
    hall = dict(paint="wall", brick=dict(paint="mortar", share=0.06),
                corners=dict(wide=1.5, paint="pale"))
    slits = dict(wide=2.5, arch=True, paint="stained", rim="pale")
    rose = dict(round=True, wide=9, low=40, high=51, paint="lilac_glass",
                rim="pale", panes=[3, 3], posts="stained")
    eye = dict(round=True, wide=2.4, low=58, high=63)
    cap = dict(wide=10.5, high=8, paint="copper")
    cross = dict(high=12.5, paint="pale")
    green = dict(laid="tiles", eaves=1.5)
    built(
        model, fr, facing="left", ground="cobbles", paints=dict(
            wall=(222, 172, 98), mortar=(190, 138, 74), pale=(244, 212, 150),
            roof=(58, 112, 78), stained=(125, 122, 170),
            copper=copper, lilac_glass=(132, 128, 176), red=(180, 28, 30)),
        transept=hall | dict(
            at=[-9, 2], wide=26, deep=56, high=52,
            windows=slits | dict(front=[4, 22], right=[4], back=2, left=4,
                                 low=28, high=40),
            windows_rose=rose | dict(front=1),
            windows_eye=eye | dict(front=1),
            windows_low=slits | dict(front=[7, 19], back=2, left=4, wide=1.5,
                                     abreast=2, low=6, high=15),
            roof=green | dict(along="deep", high=17)),
        nave=hall | dict(
            at=[0.5, -2], wide=53, deep=29, high=48,
            windows=slits | dict(back=4, left=2, right=[5, 24], low=28,
                                 high=40),
            windows_rose=rose | dict(right=1),
            windows_eye=eye | dict(right=1),
            door=dict(right=[7.5, 14.5, 21.5], wide=5, high=20, arch=True,
                      paint="red", rim="pale", deep=1),
            roof=green | dict(high=15)),
        aisle=hall | dict(
            at=[12, 12], wide=24, deep=24, high=38,
            windows=slits | dict(front=[7, 17], low=5, high=33),
            roof=green | dict(kind="shed", side="front", high=19)),
        tower=hall | dict(
            at=[[25, 16.5], [25, -20.5]], wide=8.5, deep=8.5, high=55,
            windows=slits | dict(all=1, low=8, high=19),
            windows_high=slits | dict(all=1, low=30, high=44)),
        dome=dict(at=[-6.7, 2], foot=92.5, wide=24, high=16, paint="copper"),
        dome_tower=cap | dict(at=[25, 16.5], foot=78.5),
        dome_tower_right=cap | dict(at=[25, -20.5], foot=86),
        cross=cross | dict(at=[25, 16.5], foot=89),
        cross_right=cross | dict(at=[25, -20.5], foot=96.5),
        cross_front=cross | dict(at=[-9, 30], foot=67, high=9),
        cross_side=cross | dict(at=[27, -2], foot=66, high=9))
    for p, h in ((-0.32, 1.2), (0.4, 1.32)):
        lathe(model, fr, 0.48, p, [
            (0.86, 0.1, pale), (0.9, 0.05, (96, 70, 50)), (h, 0.05, pale),
            (h, 0.09, pale), (h + 0.04, 0.09, pale)], n=8)
        for k in range(8):
            a = math.pi * k / 4
            limb(model, fr,
                 [(0.48 + 0.07 * math.cos(a), p + 0.07 * math.sin(a), z)
                             for z in (0.9, h)], 0.022, pale)
    s, p = -0.13, -0.04
    lathe(model, fr, s, p, [
        (0.8, 0.15, wall), (1.04, 0.24, pale), (1.09, 0.24, pale),
        (1.11, 0.205, (196, 140, 76)), (1.38, 0.205, pale),
        (1.38, 0.245, pale), (1.46, 0.245, pale)], n=20)
    for k in range(16):
        a = math.pi * k / 8
        limb(model, fr, [(s + 0.21 * math.cos(a), p + 0.21 * math.sin(a), z)
                         for z in (1.11, 1.38)], 0.034, pale)
    lathe(model, fr, s, p, [(1.68, 0.04, pale), (1.77, 0.04, copper),
                            (1.77, 0.05, copper), (1.82, 0.02, copper),
                            (1.86, 0.0, copper)], n=8)
    f, stone = viewer(fr, s, p), (150, 170, 196)
    loft(model, f, [(1.84, 0, 0.0, 0.035, 0.05), (1.9, 0, 0.0, 0.02, 0.025),
                    (1.99, 0, 0.0, 0.02, 0.035), (2.01, 0, 0, 0.01,
                                                  0.01)], stone)
    add_spheroid(model, f, 0, 0, 2.03, 0.025, stone)
    for side in (-1, 1):
        limb(model, f, [(0, side * 0.03, 1.96), (-0.02, side * 0.07, 2.1)],
             0.035, stone)
    for s, p, z in ((-0.42, -0.58, 0.82), (0.08, -0.58, 0.82),
                    (0.52, -0.24, 0.8), (0.52, 0.32, 0.8),
                    (-0.17, -0.24, 0.98),
                    (0.1, 0.32, 0.9)):
        lathe(model, fr, s, p, [(0.0, 0.03, pale), (z, 0.03, brick),
                                (z, 0.022, brick), (z + 0.12, 0.022, pale),
                                (z + 0.12, 0.034, copper),
                                (z + 0.17, 0.026, copper),
                                (z + 0.2, 0.0, copper)], n=6)
    for side, c, ends in (("p", -0.58, (-0.4, 0.06)), ("s", 0.52, (-0.22,
                                                                   0.3))):
        # A balustrade across each front, its shadow under it.
        at, w = sum(ends) / 2, ends[1] - ends[0]
        on_wall(model, fr, side, c, (at,), w, 0.4, 0.42, (150, 104, 54), 0.01)
        for k in range(int(w / 0.045)):
            on_wall(model, fr, side, c, (ends[0] + 0.045 * k + 0.02,), 0.02,
                    0.42, 0.48, pale, 0.012)
        on_wall(model, fr, side, c, (at,), w, 0.48, 0.5, pale, 0.014)
    for s, p in ((-0.17, -0.6), (0.52, -0.5)):      # little apses
        lathe(model, fr, s, p, [(0.0, 0.055, wall), (0.13, 0.06, copper),
                                (0.13, 0.085, copper), (0.2, 0.065, copper),
                                (0.32, 0.0, copper)], n=10)


def mosque(model, fr):
    """Golden domes over pale walls under battlements, two minarets
    behind them."""
    hall = dict(
        high=47, storeys=3, storey=15, stain={}, deck="ochre",
        laid="smooth", parapet=dict(high=0.5, paint="pale"),
        blotches=dict(paint="worn", share=0.16),
        stripe=dict(low=41, floors="ground", paint="pale"),
        ledge=dict(low=40, high=1, floors="ground", paint="shade"),
        ledge_top=dict(low=46, high=1, floors="ground", paint="pale"),
        windows_teeth=dict(all=11, wide=1, low=42, high=45, floors="ground",
                           paint="rose"))
    front = hall | dict(
        door_niche=dict(wide=10, high=24, arch="pointed", paint="pale",
                        rim="rose"),
        door=dict(wide=6, high=17, arch="pointed", paint="dark", rim="rose"),
        windows=dict(wide=2.4, low=3, high=13, floors="lower",
                     rim="rose"),
        windows_top=dict(wide=2.4, low=2, high=7, floors="top",
                         rim="rose"))

    def gates(side, *at):
        """The fittings of the wall on that `side` at their places."""
        return {name: front[name] | {side: places} for name, places in (
            ("door_niche", at[1:2]), ("door", at[1:2]),
            ("windows", at[::2]), ("windows_top", at[::2]))}
    domes = [[-10.5, 21], [11, 19.5], [20.5, -2.5], [-14.5, 1]]
    drum = dict(round=True, high=6, deck="pale", laid="smooth", windows=dict(
        all=2, wide=1.2, low=1, high=5, paint="rose"))
    built(
        model, fr, facing="left", paints=dict(
            wall=(230, 198, 146), pale=(242, 210, 152), shade=(206, 166, 110),
            worn=(226, 178, 126), rose=(180, 112, 82), dark=(120, 84, 66),
            glass=(108, 92, 84), ochre=(190, 146, 62), gold=(250, 214, 50),
            red=(166, 16, 18), yellow=(236, 190, 30), tiles=(168, 90, 70),
            grass=(100, 116, 50), leaves=(24, 110, 28), wood=(150, 78, 40)),
        cobbles={},
        lawn=dict(at=[25.5, 25.5], wide=13, deep=13),
        lawn_left=dict(at=[-24.5, 14], wide=15, deep=36),
        lawn_right=dict(at=[30, -26], wide=4, deep=12),
        slabs=dict(at=[[0.5, 30], [29.5, 0.5]], wide=5, deep=4, paint="red",
                   kerb="yellow"),
        porch=hall | gates("front", 5.5, 16.5, 27.5) | dict(
            kind="body", at=[0.5, 17.5], wide=33, deep=20),
        main=hall | gates("right", 6, 17, 28) | dict(
            at=[5.5, -5], wide=42, deep=45),
        pier=hall | dict(at=[23.5, -21.5], wide=8, deep=13,
                         windows_teeth=hall["windows_teeth"] | dict(all=4)),
        roof=dict(at=[2, -19], wide=36, deep=15, foot=46, high=1,
                  roof=dict(kind="hip", high=12, eaves=0, paint="tiles")),
        trunk=dict(at=[1, 1], round=True, wide=19, foot=44, high=12),
        drum=drum | dict(at=[1, 1], wide=20, foot=56),
        drum_small=drum | dict(at=domes, wide=11.5, foot=44),
        dome=dict(at=[1, 1], wide=21, foot=62, high=28, paint="gold"),
        dome_small=dict(at=domes, wide=12.5, foot=50, high=18, paint="gold"),
        **{f"minaret_{k}": dict(
            kind="turned", at=at, foot=foot, paint="wall",
            profile=[[7, -16], [7, 13], [10, 15], [10, 20], [6.8, 22],
                     [6.8, 32], [8.6, 33], [8.6, 37], [5.8, 38], [5.8, 43],
                     [8, 45], [8.8, 48], [7, 52], [3, 54], [2, 55], [3.8, 57],
                     [3, 59], [0, 60]],
            paints=["wall", "shade", "pale", "shade", "worn", "shade", "pale",
                    "shade", "worn", "pale", "pale", "wall", "wall", "wall",
                    "pale", "pale", "pale"])
           for k, (at, foot) in enumerate((([-15.5, -10.5], 58),
                                           ([23.5, -25.5], 43)))},
        bench=dict(at=[29.5, -24], wide=9, paint="red", facing="right"),
        post=dict(at=[[23.5, 23.5], [-22, 22]], high=16, paint="wood"),
        bush=dict(at=[[23.5, 23.5], [-22, 22]], foot=3, high=9, wide=8),
        bush_top=dict(at=[[23.5, 23.5], [-22, 22]], foot=13, high=6, wide=6))
    for (a, b), foot in ((domes[0], 68), (domes[1], 68), (domes[2], 68),
                         (domes[3], 68), ((1, 1), 90), ((-15.5, -10.5), 118),
                         ((23.5, -25.5), 103)):
        crescent(model, viewer(fr, a * PX, -b * PX), foot * UP, 0.16,
                 (84, 50, 38))


def russian_cathedral(model, fr):
    """St Basil's: a tent tower among eight domes, the larger four on the
    corners and the smaller on the sides, over a green roof."""
    corners = {"left": [-15.5, 15.5], "front": [15.5, 15.5],
               "right": [15.5, -15.5], "back": [-15.5, -15.5]}
    sides = {"left": [0, 14], "right": [14, 0], "back": [0, -14],
             "far": [-14, 0]}
    # Turned so that a wall of each looks at the viewer.
    drum = dict(round=True, askew=15, deck="wall", laid="smooth")
    ring = dict(high=1, paint="white", out=0.2)
    ribs = dict(all=1, wide=1, paint="white")
    corner = drum | dict(at=[*corners.values()])
    side = drum | dict(at=[*sides.values()])
    hall = dict(high=24, roof=dict(kind="hip", high=9, paint="green"))
    door = dict(wide=5, low=1, high=12, rim="cream", paint="door")
    window = dict(wide=4, low=16, high=22, rim="cream", panes=[2, 2])
    big = dict(wide=15.5, foot=61, high=21)
    small = dict(wide=11.5, foot=48, high=15)
    knob = dict(kind="turned", paint="gold", profile=[
        [1.2, -2], [1, 3], [2.6, 4], [2.6, 5.5], [1, 6.5]])
    cross = dict(paint="white", facing=45)
    paving = dict(high=1, deck="teal", laid="cobbles", paint="white")
    built(
        model, fr, facing="left", ground="cobbles", paints=dict(
            wall=(160, 82, 54), white=(182, 176, 172), cream=(196, 182, 156),
            green=(10, 96, 14), teal=(100, 142, 146), stone=(128, 128, 132),
            gold=(246, 220, 84), door=(200, 124, 54), rail=(140, 10, 16),
            glass=(110, 122, 142), sky=(104, 132, 194), pale=(206, 214, 234),
            moss=(136, 140, 104), ivory=(226, 212, 180), wine=(140, 34, 36),
            ash=(150, 104, 100), blue=(66, 62, 176), pink=(176, 120, 160)),
        moat=paving | dict(wide=56, deep=56, rounded=dict.fromkeys(
            ("front left", "front right", "back right", "back left"), 12)),
        plinth=corner | dict(wide=21, high=3, paint="stone", deck="stone"),
        hall=hall | dict(wide=15, deep=46, door=door | dict(front=1),
                         windows=window | dict(front=1)),
        hall_across=hall | dict(wide=46, deep=15, windows=window | dict(
            right=1), windows_blind=door | dict(right=1, paint="wall")),
        palings=dict(at=[[-6, 24], [4, 24]], ends=[[-6, 30], [4, 30]],
                     high=6, apart=3, paint="rail"),
        foot=corner | dict(wide=17.5, high=24),
        shaft=corner | dict(
            wide=14, foot=24, high=22, pilasters=ribs, ledge=ring | dict(
                low=0), ledge_mid=ring | dict(low=15),
            ledge_top=ring | dict(low=19, high=3, out=0.6, paint="wall"),
            windows={side: 1 for side in ("1", "4", "7", "10")}
            | dict(wide=2.6, low=2, high=10)),
        neck=corner | dict(
            wide=11.5, foot=46, high=14, pilasters=ribs,
            ledge=ring | dict(low=1.5), ledge_mid=ring | dict(low=8),
            ledge_top=ring | dict(low=12, high=2, out=0.8, paint="gold")),
        shaft_small=side | dict(
            wide=10, foot=26, high=12, ledge=ring | dict(low=5),
            ledge_top=ring | dict(low=9)),
        neck_small=side | dict(
            wide=8, foot=38, high=10, pilasters=ribs,
            ledge=ring | dict(low=1),
            ledge_top=ring | dict(low=8, high=2, out=0.8, paint="gold")),
        **{f"dome_{at}": big | dict(at=corners[at], onion=True, paint=one,
                                    stripe=other)
           for at, one, other in (
               ("left", "moss", "ivory"), ("front", "sky", "pale"),
               ("right", "wine", "ash"), ("back", "gold", "moss"))},
        **{f"dome_small_{at}": small | dict(at=sides[at], onion=True,
                                            paint=one, stripe=other)
           for at, one, other in (
               ("left", "blue", "pink"), ("right", "wine", "pink"),
               ("back", "blue", "pink"), ("far", "wine", "pink"))},
        dome_top=dict(at=[0, 0], wide=9.5, foot=117, high=12, onion=True,
                      paint="gold"),
        knob=knob | dict(at=corner["at"], foot=81),
        knob_small=knob | dict(at=side["at"], foot=62),
        knob_top=knob | dict(at=[0, 0], foot=128),
        cross=cross | dict(at=corner["at"], foot=87, high=12),
        cross_small=cross | dict(at=side["at"], foot=68, high=11),
        cross_top=cross | dict(at=[0, 0], foot=134, high=12),
        collar=dict(kind="turned", at=[0, 0], foot=103, profile=[
            [4.5, 0], [6.5, 1], [6.5, 4], [4, 5], [4.4, 7], [5, 8.5],
            [6, 10], [7, 11.5], [7.6, 13], [7.6, 14]],
            paints=["white", "white", "white", "wall", "white", "wall",
                    "white", "wall", "white"]))
    patched(lathe)(model, fr, 0.0, 0.0, [
        (0.45, 0.2, BRICK), (0.95, 0.185, BRICK),
        (1.18, 0.165, BRICK), (1.19, 0.185, BRICK),
        (1.28, 0.145, BRICK), (1.29, 0.13, BRICK),
        (1.45, 0.08, BRICK), (1.64, 0.04, BRICK)],
        n=16, side_shader=tent(fr, BRICK, (200, 194, 192),
                               (20, 100, 24)))


def justice(model, fr):
    """Two storeys of columns under a flat blue roof, on it a belfry with
    two deep arches and an eight-sided copper lantern under a spire."""
    cream, pale, brown = (226, 196, 142), (250, 222, 170), (84, 40, 24)
    blue, navy = (78, 124, 152), (36, 62, 92)
    paved(model, fr, (164, 170, 164), to_hex=True, laid=stones)
    w = 0.52
    for z0, z1, glass, share, high, sill in (
            (0.0, 0.225, (30, 26, 24), 0.5, 0.84, 0.02),
            (0.225, 0.47, WINDOW, 0.4, 0.45, 0.25)):
        add_post(model, fr, 0.0, 0.0, w, z0, z1, cream,
                 side_shader=windows(fr, cream, glass, shade(cream, 0.72),
                                     t=0.085, z=0.24, z0=z0, w=share, h=high,
                                     sill=sill))
    for z, d, h, c in ((0.215, 0.03, 0.02, cream), (0.235, 0.045, 0.025, pale),
                       (0.44, 0.03, 0.02, cream), (0.46, 0.05, 0.025, pale)):
        add_post(model, fr, 0.0, 0.0, w + d, z, z + h, c)
    add_post(model, fr, 0.0, 0.0, w, 0.48, 0.5, blue,
             top_shader=speckle_shader(blue))
    for a in ((-w - 0.02, w + 0.02, -w - 0.02, 0.01 - w),
              (-w - 0.02, w + 0.02, w - 0.01, w + 0.02),
              (-w - 0.02, 0.01 - w, -w, w), (w - 0.01, w + 0.02, -w, w)):
        add_block(model, fr, *a, 0.485, 0.535, brown)

    w = 0.205
    coat = render_coat(fr, cream)
    add_post(model, fr, 0.0, 0.0, w, 0.5, 1.16, cream, side_shader=coat)
    for s, p in ((w, -w), (-w, -w), (w, w)):
        add_post(model, fr, s, p, 0.03, 0.74, 1.14, navy)
        add_post(model, fr, s, p, 0.02, 0.5, 0.74, pale)
    belfry = SomeLit(0.5, (68, 84, 92))
    for side, c in (("s", w), ("p", -w)):
        for at, h, z0, colour, rim, off in (
                (0.3, 1.13, 0.52, shade(cream, 0.8), pale, 0.006),
                (0.2, 1.04, 0.6, (60, 66, 62), pale, 0.018),
                (0.13, 0.98, 0.64, belfry, (60, 58, 50), 0.03)):
            arches(model, fr, side, c, (0.0,), at, h, colour, rim, z0=z0,
                   off=off)
    for z, d, h, c in ((1.13, 0.03, 0.02, brown), (1.15, 0.055, 0.04, cream),
                       (1.19, 0.085, 0.05, pale)):
        add_post(model, fr, 0.0, 0.0, w + d, z, z + h, c)
    pyramid(model, fr, 0.0, 0.0, ((1.24, w + 0.04), (1.32, 0.12)), blue)
    built(model, fr, facing="left", paints=dict(
        copper=(188, 118, 102), shadow=(70, 45, 52)),
        lantern=dict(
            wide=17, deep=17, foot=78, high=20, paint="copper",
            cut={"front left": 5, "front right": 5,
                 "back right": 5, "back left": 5},
            windows=dict(all=1, wide=4, low=2, high=16, paint="shadow",
                         arch=True),
            roof=dict(kind="hip", slope=[[4, 9], [9, 27]], paint="copper",
                      eaves=1)))
    f = viewer(fr)
    limb(model, f, [(0.0, 0.0, 1.9), (0.0, 0.0, 2.2)], 0.016, brown)
    for z in (2.06, 2.21):
        cross(model, f, 0.0, 0.0, z, 0.09, brown, w=0.016)


def observatory(model, fr):
    """A white dome with its slit open on a round drum, in a garden."""
    wall, white = (132, 114, 84), (222, 222, 230)
    paved(model, fr, COBBLE, laid=stones, zones=[
        (-0.58, 0.58, -0.58, 0.58, (92, 112, 46)),
        (0.0, PLOT, 0.44, 0.56, (128, 62, 52))])
    r, z, c = 0.38, 0.4, -0.06
    add_frustum(model, fr, c, 0.0, r, r, 0.0, z - 0.03, wall, n=28,
                side_shader=render_coat(fr, wall))
    add_frustum(model, fr, c, 0.0, r + 0.02, r + 0.02, z - 0.03, z + 0.02,
                (196, 196, 206), n=28)
    add_spheroid(model, fr, c, 0.0, z + 0.02, r, white, dome=True)
    f = along(fr, c, 0.0, 12)
    arc = [(math.cos(a), math.sin(a)) for a in
           (math.radians(5 + 10.5 * k) for k in range(10))]
    for (e0, z0), (e1, z1) in zip(arc, arc[1:]):    # the slit and its rims
        for d, w, up, colour in ((0.0, 0.05, 0.006, (92, 88, 92)),
                                 (0.06, 0.012, 0.02, (186, 96, 92)),
                                 (-0.06, 0.012, 0.02, (186, 96, 92)),
                                 (-0.12, 0.008, 0.01, (120, 120, 134))):
            k = math.sqrt(max(r * r - d * d, 0.0)) + up
            kept_clear(add_face)(
                model, [f.world(k * e, d + q, z + 0.02 + k * h)
                        for e, h, q in ((e0, z0, -w), (e0, z0, w),
                                        (e1, z1, w), (e1, z1, -w))],
                colour, outward=fr.world(c, 0, z))
    f = along(fr, c, 0.0, 78)
    add_block(model, f, 0.36, 0.44, -0.06, 0.06, 0.0, 0.24, (170, 140, 100))
    on_wall(model, f, "s", 0.44, (0.0,), 0.08, 0.0, 0.2, (104, 44, 30))
    for s, p, h, q in ((0.46, -0.44, 0.46, 0.17), (-0.32, -0.5, 0.42, 0.17),
                       (-0.5, -0.36, 0.42, 0.15), (-0.46, 0.46, 0.46, 0.17)):
        leafy(model, fr, s, p, h, r=q, colour=(88, 124, 48))
    green = (78, 96, 44)
    hedge(model, fr, 0.5, 0.56, -0.3, 0.3, 0.07, green)
    hedge(model, fr, -0.2, 0.36, -0.56, -0.5, 0.07, green)
    shrub(model, fr, 0.42, 0.36, 0.09, colour=(104, 32, 100))
    for s, p in ((0.58, -0.54), (0.58, -0.05), (0.58, 0.34), (0.1, 0.6)):
        limb(model, fr, [(s, p, 0.0), (s, p, 0.15)], 0.014, (90, 90, 96))
        add_spheroid(model, fr, s, p, 0.17, 0.024, LAMP_WHITE)


def old_gate(model, fr):
    """A gate tower under a steep slate roof between corner turrets, a
    timber storey below it, the road running through; a stub of town wall
    with a stair, scaffolding in the corner."""
    stone, wood = (250, 236, 208), (92, 66, 58)
    slate, finial = (104, 128, 130), (222, 208, 170)
    s0, s1, p0, p1 = -0.2, 0.4, -0.03, 0.44
    ps, pp = (s0 + s1) / 2, (p0 + p1) / 2
    coat = blocks(fr, stone)
    a0, a1 = 0.06, 0.36         # the passage
    for q0, q1 in ((p0, a0), (a1, p1)):
        add_block(model, fr, s0, s1, q0, q1, 0.0, 0.8, stone,
                  side_shader=coat)
    archway(model, fr, s0, s1, arch_curve(a0, a1, 0.3, 0.46), 0.8, stone,
            shader=coat)
    on_wall(model, fr, "p", a1, (ps,), s1 - s0 - 0.02, 0.0, 0.31,
            (112, 98, 80), 0.002)       # in the shade
    brown, rim = (120, 100, 80), shade(stone, 1.1)
    arches(model, fr, "s", s1, (0.05, 0.17, 0.25, 0.37), 0.06, 0.72, brown,
           rim, z0=0.56)
    on_wall(model, fr, "p", p0, (-0.03,), 0.075, 0.34, 0.53, (90, 66, 60))
    for s in (-0.08, 0.1, 0.22):
        on_wall(model, fr, "p", p0, (s,), 0.02, 0.62, 0.7, brown)
        on_wall(model, fr, "p", p0, (s,), 0.045, 0.65, 0.67, brown)
    add_block(model, fr, s0 - 0.03, s1 + 0.03, p0 - 0.03, p1 + 0.03, 0.8,
              1.0, wood, side_shader=sheeting(fr, wood, pitch=0.058,
                                              depth=0.6))

    def ring(ds, dp, z):
        return [fr.world(ps + a * ds, pp + b * dp, z) for a, b in CORNERS]
    for low, high in ((ring(0.35, 0.31, 0.98), ring(0.27, 0.23, 1.06)),
                      (ring(0.27, 0.23, 1.06), ring(0.13, 0.01, 1.34))):
        hipped(model, low, high, slate, slates)
    for s, p in ((s0, p0), (s1, p0), (s1, p1)):
        lathe(model, fr, s, p, [
            (0.72, 0.03, stone), (0.82, 0.08, stone), (1.05, 0.08, slate),
            (1.05, 0.095, slate), (1.27, 0.0, slate)], n=8)
        limb(model, fr, [(s, p, 1.24), (s, p, 1.35)], 0.014, finial)
        for a in (-45, 0, -90):
            on_wall(model, along(fr, s, p, a), "s", 0.076, (0.0,), 0.03, 0.89,
                    1.0, (66, 58, 54))
    for k in range(6):
        s = ps - 0.13 + 0.052 * k
        limb(model, fr, [(s, pp, 1.32), (s, pp, 1.38 + 0.08 * (k in (0, 5)))],
             0.014, finial)
    # The town wall: steps up its end, a grassy walk behind a tiled
    # parapet along the top.
    moss = (118, 136, 48)
    for k in range(5):
        add_block(model, fr, -0.17, 0.02, -0.6 + 0.05 * k, -0.35, 0.0,
                  0.09 + 0.055 * k, stone, side_shader=coat,
                  top_shader=yard(fr, stone, blotch=0.5, grain=0.3,
                                  discs=[(-0.1, -0.57 + 0.05 * k, 0.03,
                                          moss)]))
    add_block(model, fr, -0.17, 0.02, -0.35, p0, 0.0, 0.33, stone,
              side_shader=coat, top_shader=yard(fr, moss, grain=0.4))
    add_block(model, fr, -0.17, -0.12, -0.36, p0, 0.33, 0.45, stone)
    add_block(model, fr, -0.18, -0.1, -0.37, p0, 0.45, 0.475,
              (146, 66, 58))
    crown = ((0.0, 0.8), (0.15, 1.0), (0.4, 0.95), (0.7, 0.75), (0.9, 0.4),
             (1.0, 0.05))
    for h, r, leaf, airy in ((0.8, 0.2, (26, 78, 14), True),
                             (0.7, 0.14, (22, 60, 14), False)):
        tree(model, fr, -0.38, -0.12, h, r, leaf, crown, foot=0.08, airy=airy)
    slab(model, fr, (s0 - 0.05, 0.6, a0, a1), (128, 144, 160))
    pole, plank = (110, 128, 140), (156, 136, 110)
    for s in (0.05, 0.2, 0.34):
        for q in (-0.07, -0.16):
            limb(model, fr, [(s, q, 0.0), (s, q, 0.42)], 0.014, pole)
        limb(model, fr, [(s, -0.16, 0.05), (s - 0.1, -0.16, 0.32)], 0.012,
             pole)
    for z in (0.17, 0.33):
        add_block(model, fr, 0.03, 0.36, -0.16, -0.07, z, z + 0.02, plank)


def old_house(model, fr):
    """Yellow town houses on an arcade, battlements round two steep red
    roofs, an oriel on the corner; a grey house joins the right."""
    built(model, fr, facing="left", ground="cobbles", paints=dict(
        yellow=(250, 225, 70), orange=(228, 172, 84), mortar=(176, 122, 58),
        roof=(88, 58, 54), tile=(208, 88, 98), tan=(170, 134, 100),
        stone=(135, 125, 115), pale=(205, 198, 180),
        grey=(118, 112, 114), soot=(92, 87, 90), brown=(165, 95, 60),
        glass=(70, 45, 55), shadow=(70, 62, 55)),
        arcade=dict(
            at=[2, 13], wide=42, deep=28, high=28, paint="orange",
            brick=dict(paint="mortar", share=0.2),
            door=dict(front=[7, 18, 30], wide=7, high=16, arch=True,
                      deep=3, rim="stone", paint="shadow"),
            door_wide=dict(right=[15], wide=17, high=24, arch=True, deep=3,
                           rim="stone", paint="shadow")),
        house=dict(
            at=[2, 13], wide=42, deep=28, on="arcade", storeys=2, storey=15,
            paint="yellow", deck="soot",
            stripe=dict(paint="stone", low=0, high=1),
            stripe_eaves=dict(paint="stone", low=14, high=15, floors="top"),
            windows=dict(front=[7, 18, 30], abreast=2, wide=3, low=3, high=12,
                         rim="brown"),
            windows_side=dict(right=[12], abreast=3, wide=3, low=3, high=12,
                              rim="brown"),
            parapet=dict(high=4, paint="tile"),
            chimney=dict(at=[[-19, -9], [0, -6], [0, -13]], high=20, wide=4,
                         paint="yellow")),
        cap=dict(kind="block", at=[[-17, 4], [2, 7], [2, 0]], foot=77, wide=5,
                 high=2, paint="stone"),
        roofs=dict(at=[[-9, 13], [12, 13]], wide=20, deep=26, high=0,
                   on="house", roof=dict(
                       kind="hip", gables=["back"], high=22, eaves=0,
                       slopes=dict(front="tile"), laid="tiles")),
        oriel=dict(
            at=[23, 26], askew=45, wide=7.5, foot=9, storeys=2, storey=17,
            paint="pale", stripe=dict(paint="stone", low=0, high=1),
            windows_panel=dict(all=1, wide=5.5, low=1, high=5,
                               paint="yellow"),
            windows=dict(all=1, wide=4, low=6, high=14, rim="brown"),
            roof=dict(kind="hip", high=7, paint="tile")),
        neighbour=dict(
            at=[2, -10], wide=42, deep=17, storeys=4, storey=14, paint="grey",
            windows=dict(right=3, wide=2, low=3, high=11, paint="shadow",
                         rim="soot", floors="upper"),
            door=dict(right=1, wide=9, high=16, arch=True, deep=2,
                      paint="shadow", rim="stone"),
            gable=dict(side="right", edge="tile", outline=[
                [8, 0], [8, 4], [2.5, 4], [2.5, 9]]),
            roof=dict(high=9, eaves=0, paint="tan")),
        merlons=dict(
            at=[[-16.5, 26], [-7, 26], [2, 26], [11, 26], [20.5, 26],
                [20.5, 14], [20.5, 3]],
            wide=5, deep=3, high=8, on="house", paint="yellow",
            windows=dict(front=1, wide=2, low=2, high=6, paint="pale"),
            roof=dict(high=3, eaves=0.5, paint="tile")))


def clock_tower(model, fr):
    """A white tower in three tiers with red railings, a golden clock
    storey and a red pointed roof."""
    white, red = (250, 247, 222), (150, 30, 50)
    paved(model, fr, (112, 130, 58), lines=[
        (0.0, 0.0, 0.6 * a, 0.6 * b, 0.13, cobbled(fr))
        for a, b in CORNERS], discs=[(0.0, 0.0, 0.38, cobbled(fr))],
        swept=[trail([(0.0, 0.0), (PLOT * a, PLOT * b)], 0.12, 0.9)
               for a, b in CORNERS])
    for r0, r1, z0, z1 in ((0.3, 0.28, 0.0, 0.21), (0.235, 0.21, 0.21, 0.56),
                           (0.205, 0.19, 0.56, 0.93)):
        add_frustum(model, fr, 0, 0, r0, r1, z0, z1, white, n=20)
        add_frustum(model, fr, 0, 0, r1, r1 + 0.03, z1 - 0.04, z1, white, n=20)
        railing(model, fr, 0, 0, r1 + 0.025, z1, 0.045, red, n=20)
    f = viewer(fr)
    for r, zs, w, h, at in (
            (0.292, (0.05,), 0.045, 0.11, (-64, -48, -40, 40, 48, 64)),
            (0.225, (0.27, 0.41), 0.045, 0.1, (-80, -28, 28, 80)),
            (0.2, (0.62, 0.77), 0.045, 0.1, (-80, -28, 28, 80))):
        for a in at:
            for z in zs:
                on_wall(model, along(f, 0, 0, a), "s", r, (0.0,), w, z, z + h,
                        WINDOW, 0.006)
    on_wall(model, f, "s", 0.298, (0.0,), 0.13, 0.0, 0.17, white, 0.012)
    on_wall(model, f, "s", 0.298, (0.0,), 0.08, 0.0, 0.14, (124, 36, 32), 0.02)
    for a in (-52, 52):
        limb(model, along(f, 0, 0, a), [(0.27, 0.0, 0.21), (0.27, 0.0, 0.38)],
             0.016, white)
        add_spheroid(model, along(f, 0, 0, a), 0.27, 0.0, 0.4, 0.042, RED)
    add_frustum(model, fr, 0, 0, 0.175, 0.195, 0.93, 1.1, white, n=20)
    for k in range(20):
        a = math.tau * k / 20
        limb(model, fr, [(0.19 * math.cos(a), 0.19 * math.sin(a), z)
                         for z in (0.97, 1.09)], 0.02, shade(white, 0.8))
    clock, gold = (224, 186, 62), (206, 160, 40)
    add_post(model, fr, 0.0, 0.0, 0.14, 1.08, 1.34, clock)
    add_post(model, fr, 0.0, 0.0, 0.155, 1.08, 1.12, gold)
    add_post(model, fr, 0.0, 0.0, 0.155, 1.31, 1.34, gold)
    for side in ("s", "p"):
        c = 0.14 if side == "s" else -0.14
        on_wall(model, fr, side, c, (0.0,), 0.12, 1.16, 1.28, WHITE)
        on_wall(model, fr, side, c, (0.0,), 0.085, 1.175, 1.265,
                (110, 140, 220), 0.012)
        on_wall(model, fr, side, c, (0.0,), 0.016, 1.21, 1.26, DARK_STONE,
                0.018)
    spire(model, fr, 0, 0, 1.34, 0.13, 0.4, (186, 22, 22))
    add_spheroid(model, fr, 0, 0, 1.75, 0.03, GOLD)
    for s, p in ((-0.5, -0.05), (0.05, 0.5), (-0.1, -0.56), (0.56, 0.1)):
        poplar(model, fr, s, p, 0.42, 0.075, (22, 116, 22))


def triumph(model, fr):
    """The triumphal arch: a wide passage through its long sides, a narrow
    one through its ends, an attic on a deep cornice."""
    stone = (214, 180, 122)
    bed_square(model, fr, (96, 150, 44), swept=[
        trail([(s, k * p) for s, p in way], 0.03, 0.45, gauge=0.1)
        for k in (-1, 1) for way in (
            ((-PLOT, -0.3), (-0.4, -0.08), (0.4, 0.08), (PLOT, 0.3)),
            ((-PLOT, 0.02), (0.0, -0.04), (PLOT, 0.06)))])
    s, p, a, b = 0.28, 0.53, 0.17, 0.115       # and half the passages
    coat = blocks(fr, stone)
    turned = along(fr, 0.0, 0.0, 90)
    for q in (-1, 1):
        ends = sorted((q * a, q * p))
        for r in (-1, 1):
            add_block(model, fr, *sorted((r * b, r * s)), *ends, 0.0, 0.9,
                      stone, side_shader=coat)
        archway(model, turned, *ends, arch_curve(-b, b, 0.36, 0.48), 0.9,
                stone, shader=coat)
    archway(model, fr, -s, s, arch_curve(-a, a, 0.54, 0.73), 0.9, stone,
            shader=coat)
    dark = (142, 114, 74)       # inside the passages
    for q in (-1, 1):
        on_wall(model, fr, "s", -b, (q * (a + p) / 2,), p - a - 0.02, 0.0,
                0.38, dark, 0.002)
        on_wall(model, fr, "p", a, (q * (b + s) / 2,), s - b, 0.0, 0.56,
                dark, 0.002)
    pale, floor = shade(stone, 1.3), speckle_shader(
        shade(stone, 0.95))
    for z, d, h in ((0.86, 0.03, 0.03), (0.9, 0.07, 0.05), (1.1, 0.02, 0.05)):
        add_block(model, fr, -s - d, s + d, -p - d, p + d, z, z + h, pale,
                  top_shader=floor)
    for z in (0.54, 0.5):       # the string course stops at the passage
        for q in (-1, 1):
            add_block(model, fr, -s - 0.02, s + 0.02, *sorted((
                q * a, q * (p + 0.02))), z, z + 0.018,
                pale if z > 0.52 else shade(stone, 0.7))
    add_block(model, fr, -s, s, -p, p, 0.95, 1.1, stone, side_shader=coat)
    add_block(model, fr, -0.17, 0.17, -0.3, 0.3, 1.15, 1.18, pale,
              top_shader=speckle_shader((236, 208, 156)))
    for side, c, at, w in (("s", s, (-0.35, 0.35), 0.22), ("p", -p, (0.0,),
                                                           0.42)):
        on_wall(model, fr, side, c, at, w, 0.6, 0.84, shade(stone, 0.7))
        on_wall(model, fr, side, c, at, w - 0.03, 0.62, 0.83, stone, 0.01)
    for q in (-a - 0.035, a + 0.035):       # pilasters by the passage
        on_wall(model, fr, "s", s, (q,), 0.03, 0.0, 0.54, pale)
    for q, r, h, w in ((0.43, -0.43, 0.76, 0.13), (0.42, 0.32, 0.8, 0.15),
                       (-0.43, -0.44, 0.76, 0.13)):
        fir(model, fr, q, r, h, r=1.3 * w, colour=(84, 106, 52), foot=0.05)


def atomium(model, fr):
    """The iron crystal on its corner, leaning back so that all nine
    spheres show: tubes join them, over a round pavilion, two of the lower
    ones on legs."""
    steel, tube = (184, 178, 180), (196, 186, 186)
    bed_square(model, fr, swept=[
        trail([(-PLOT, 0.0), (PLOT, 0.0)], 0.2, 0.6),
        trail([(0.0, -PLOT), (0.0, PLOT)], 0.2, 0.6)])
    f = viewer(fr)
    brown, post = (188, 144, 116), (170, 104, 30)
    lathe(model, f, 0, 0, [(0.0, 0.31, WINDOW_GREY), (0.15, 0.31, post),
                           (0.15, 0.335, post), (0.17, 0.335, brown),
                           (0.23, 0.12, brown)], n=24)
    for k in range(24):
        a = math.tau * k / 24
        limb(model, f, [(0.32 * math.cos(a), 0.32 * math.sin(a), z)
                        for z in (0.0, 0.15)], 0.016, post)
    # `(s, p, z, r)`, those farther from the axis of the drawing smaller.
    foot, top, mid = (0, 0, 0.22, 0.19), (0, 0, 1.97, 0.16), (0, 0, 1.05, 0.19)
    high = ((0.32, 0.0, 1.74, 0.2), (-0.22, 0.61, 1.16, 0.16),
            (-0.22, -0.61, 1.16, 0.16))
    low = ((-0.33, 0.0, 0.49, 0.16), (0.03, -0.69, 0.96, 0.2),
           (0.0, 0.69, 0.77, 0.2))
    w = 0.032
    for k, a in enumerate(high):
        rod(model, f, [top[:3], a[:3]], w, tube)
        for j, b in enumerate(low):
            if j != k:
                rod(model, f, [a[:3], b[:3]], w, tube)
    for b in low:
        rod(model, f, [foot[:3], b[:3]], w, tube)
    for a in (*high, *low, foot, top):
        rod(model, f, [mid[:3], a[:3]], w * 0.85, tube)
    for b in low[1:]:
        rod(model, f, [b[:3], (0.05, b[1] * 1.14, 0.0)], 0.055, tube)
    for s, p, z, r in (foot, top, mid, *high, *low):
        add_spheroid(model, f, s, p, z, r, steel,
                     shader=polished(f.world(s, p, z), r, steel))
    for s, p, z, r in (top, *low[1:]):
        for q in (-0.055, 0.055):
            c = math.sqrt(r * r - q * q)
            add_block(model, f, s + 0.9 * c, s + c + 0.004, p + q - 0.045,
                      p + q + 0.045, z + 0.03, z + 0.07, WINDOW_GREY)


def french_park(model, fr):
    """Four clipped beds of flowers, those before and behind the statue the
    larger, on paths of sand under lamps."""
    sand, box = (244, 236, 206), (156, 138, 70)
    paved(model, fr, sand)
    h, rim, cut, side = 0.09, 0.09, 0.12, (132, 154, 72)
    blooms = (206, 58, 24), (216, 74, 24), (232, 214, 206), (190, 30, 30)
    for a, b in CORNERS:
        inner = 0.0 if a > 0 > b or a < 0 < b else 0.21

        def bed(d, c):
            """The outline `d` inside the hedge, the corner at the statue
            cut off by `c`."""
            lo, hi = inner + d, PLOT - d
            return [(a * q, b * r) for q, r in (
                (lo + c, lo), (hi, lo), (hi, hi), (lo, hi), (lo, lo + c))]
        c = 0.0 if inner else cut
        out, mid = bed(0.0, c), bed(rim, c * 0.6)
        # A corner that is not cut stands there twice.
        round_it = list(dict.fromkeys(out if a * b > 0 else out[::-1]))
        add_prism(model, fr, round_it, 0.0, h, box,
                  side_shader=speckle_shader(side),
                  top_shader=speckle_shader(box))
        # Under snow the green gap tells the bed from its hedge.
        for ring, z, colour, shader, material in (
                (mid, h + 0.004, (78, 100, 88), None, Swept()),
                (bed(rim + 0.035, c * 0.5), h + 0.008,
                 (34, 70, 24),
                 flowers((34, 70, 24), *blooms, share=0.6), None)):
            for corners in ((0, 1, 2, 3), (0, 3, 4)):
                add_face(model, [fr.world(*ring[k], z) for k in corners],
                         colour, outward=fr.world(0, 0, -1), shader=shader,
                         material=material)
    iron = (46, 48, 46)
    for x, y in ((-32, 14), (32, 14), (-12, 3), (12, 3), (-12, -7), (12, -7),
                 (-32, -15), (32, -15)):
        s, p = plan(x, y)
        limb(model, fr, [(s, p, 0.0), (s, p, 0.28)], 0.012, iron)
        add_post(model, fr, s, p, 0.015, 0.28, 0.34, iron)
        on_wall(model, viewer(fr, s, p), "s", 0.015, (0.0,), 0.015, 0.285,
                0.325, LAMP_YELLOW, 0.012)
    bronze = (96, 108, 130)
    lathe(model, fr, 0, 0, [
        (0.0, 0.07, STONE), (0.02, 0.07, STONE), (0.02, 0.05, (110, 104, 96)),
        (0.05, 0.03, bronze), (0.09, 0.045, bronze), (0.13, 0.04, bronze),
        (0.17, 0.05, bronze), (0.18, 0.02, bronze), (0.24, 0.0, bronze)],
        n=10)


LANDMARKS = {
    "CHURCH_02": church_02,
    "CHURCH_03": church_03,
    "CHURCH_04": church_04,
    "CHURCH_06": church_06,
    "CUR_01_128_JH": atomium,
    "french_park_1": french_park,
    "JUSTICE": justice,
    "OBSERVATORY": observatory,
    "Old_gate": old_gate,
    "OLD_HOUSE_0": old_house,
    "rmax_clock_tower": clock_tower,
    "rmax_mosque": mosque,
    "Russian_Cathedral": russian_cathedral,
    "st_benedict_church": st_benedict,
    "ST_PETER": st_peter,
    "TRIUMPH": triumph,
}
