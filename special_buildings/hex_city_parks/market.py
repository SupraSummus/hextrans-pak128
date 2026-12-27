"""The market place: stalls on the cobbles between the old town wall
with its tower and a half-timbered pharmacy, the lime tree at the back.

`s` runs towards the lower left of the original's screen, `p` towards the
lower right.
"""
from __future__ import annotations

from tools.threed.building_kit import ground
from tools.threed.plot import limb, on_wall, sashes, wall_sign
from tools.threed.props import along, person, pitched, plot_of, shade
from tools.threed.render import Model
from tools.threed.sights import parasol
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_solid)
from tools.threed.special_colours import LAMP_RED, LAMP_WHITE, WINDOW_LILAC
from tools.threed.textures import (
    flowers, masonry, roofing, stripes, timbered, yard)
from tools.threed.trees import forked, tree

DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR = PLOT[0]

COBBLE = (128, 136, 116)
OLD_BRICK, COPING, CAP = (196, 142, 106), (226, 190, 158), (158, 78, 58)
BRICK, TILES, BEAM = (232, 126, 70), (136, 70, 50), (74, 34, 36)
CREAM, GREEN = (252, 250, 206), (24, 52, 24)
WHITE = (255, 255, 255)
STALL_WOOD, STALL_YELLOW = (255, 180, 76), (255, 236, 130)
LINEN = (255, 246, 250)


# --- Town wall ----------------------------------------------------------------

def old_wall(model, s0, s1, p0, p1, h):
    coat = masonry(FR, OLD_BRICK, h=0.028, w=0.06)
    add_block(model, FR, s0, s1, p0, p1, 0.0, h - 0.06, OLD_BRICK,
              side_shader=coat)
    d = 0.008
    add_block(model, FR, s0 - d, s1 + d, p0 - d, p1 + d, h - 0.06, h - 0.02,
              COPING)
    add_block(model, FR, s0 - d, s1 + d, p0 - d, p1 + d, h - 0.02, h, CAP,
              top_shader=roofing(FR, CAP))


def tower(model):
    s, p, r = 1.0, -1.04, 0.18
    add_frustum(model, FR, s, p, r, r, 0.0, 0.44, OLD_BRICK, n=24,
                side_shader=masonry(FR, (226, 158, 120), h=0.024, w=0.045))
    add_frustum(model, FR, s, p, r + 0.012, 0.0, 0.43, 0.68, (196, 158, 172),
                n=24)
    for a in (-10, 100):
        f = along(FR, s, p, a)
        sashes(model, f, "s", r, [0.0], 0.05, 0.27, 0.05, cols=1, rows=1,
               glass=(214, 222, 240), frame=(120, 78, 62))
    on_wall(model, along(FR, s, p, 72), "s", r, [0.0], 0.08, 0.0, 0.17,
            (110, 44, 28))


# --- Pharmacy -----------------------------------------------------------------

def half_hipped(model, s0, s1, p0, p1, eave, ridge):
    """A roof along `p` with timbered gables whose tips are hipped."""
    o, mid, half = 0.03, (s0 + s1) / 2, (s1 - s0) / 2
    clip, inset = 0.68, 0.13        # height and depth of the hip
    paint = roofing(along(FR, mid, 0, 0), TILES, course=0.03, tab=0.03)

    def slope(z):
        """How far from the ridge the roof stands at `z`."""
        return half * (ridge - z) / (ridge - eave)
    inside = FR.world(mid, (p0 + p1) / 2, eave)
    low = eave - o * (ridge - eave) / half
    for d in (-1, 1):
        points = [(mid + d * slope(low), p0 - o, low),
                  (mid + d * slope(low), p1 + o, low),
                  (mid + d * slope(clip), p1 + o, clip),
                  (mid, p1 - inset, ridge), (mid, p0 + inset, ridge),
                  (mid + d * slope(clip), p0 - o, clip)]
        for dz, sh in ((0.0, None), (0.022, paint)):
            for part in ((0, 1, 2, 5), (5, 2, 3, 4)):
                add_face(model, [FR.world(*points[k][:2], points[k][2] + dz)
                                 for k in part], TILES, outward=inside,
                         shader=sh)
    for wall, out in ((p0, -1), (p1, 1)):
        edge = wall + o * out
        add_face(model, [FR.world(mid - slope(clip), edge, clip + 0.022),
                         FR.world(mid + slope(clip), edge, clip + 0.022),
                         FR.world(mid, wall - inset * out, ridge + 0.022)],
                 TILES, outward=inside, shader=paint)
        add_face(model, [FR.world(mid - half, wall, eave),
                         FR.world(mid + half, wall, eave),
                         FR.world(mid + slope(clip), wall, clip),
                         FR.world(mid - slope(clip), wall, clip)],
                 CREAM, outward=inside, shader=timbered(
                     FR, CREAM, GREEN, t=0.115, z=0.13, z0=eave, w=0.12))


def pharmacy(model):
    s0, s1, p0, p1 = -1.03, -0.45, 0.18, 1.17
    mid, eave, ridge = (s0 + s1) / 2, 0.43, 0.8
    add_block(model, FR, s0, s1, p0, p1, 0.0, eave, BRICK, side_shader=masonry(
        FR, BRICK, h=0.025, w=0.055))
    half_hipped(model, s0, s1, p0, p1, eave, ridge)
    for z in (0.205, 0.415):
        add_block(model, FR, s0 - 0.012, s1 + 0.012, p0 - 0.012, p1 + 0.012, z,
                  z + 0.024, BEAM)
    look = dict(glass=WINDOW_LILAC, frame=WHITE)
    for z in (0.05, 0.27):
        for wall, face in ((s1, "s"), (s0, "back s")):
            sashes(model, FR, face, wall, (0.3, 0.49, 0.68, 0.86, 1.05), 0.115,
                   z, 0.12, **look)
        for wall, face in ((p1, "back p"), (p0, "p")):
            sashes(model, FR, face, wall, (-0.6, -0.76, -0.92), 0.1, z, 0.12,
                   **look)
    for side, wall in (("back p", p1), ("p", p0)):
        sashes(model, FR, side, wall, [mid], 0.12, eave + 0.06, 0.12, **look)
    # The red A of a pharmacy, on both sides of its corner.
    for wall, face, at in ((s1, "s", 0.86), (p1, "back p", -0.6)):
        wall_sign(model, FR, "A", face, wall, at, 0.03, dot=0.022, pad=1,
                  ink=LAMP_RED, board=LAMP_WHITE, bold=True)
    on_wall(model, FR, "s", s1, [0.68], 0.07, 0.0, 0.17, (60, 66, 70), 0.012)
    # Two long dormers under one slope each, on both sides.
    for p, turn in ((0.4, 0), (0.92, 0), (0.4, 180), (0.92, 180)):
        f = along(FR, s0 + 0.07 if turn else s1 - 0.07, p, turn)
        a, b, low, high = -0.16, 0.16, 0.48, 0.595
        inside = f.world(-0.1, 0, low)
        add_block(model, f, -0.02, 0.0, a, b, low, high, CREAM)
        sashes(model, f, "s", 0.0, (-0.075, 0.075), 0.1, low + 0.03, 0.07,
               rows=1, **look)
        back = -0.17
        add_face(model, [f.world(0.03, a - 0.02, high), f.world(0.03, b + 0.02,
                                                                high),
                         f.world(back, b, high + 0.12),
                         f.world(back, a, high + 0.12)], TILES, outward=inside,
                 shader=roofing(f, TILES, course=0.03, tab=0.03))
        for q in (a, b):
            add_face(model, [f.world(0.0, q, low), f.world(0.0, q, high),
                             f.world(back, q, high + 0.12)], CREAM,
                     outward=inside)
    add_block(model, FR, mid - 0.16, mid - 0.09, 0.62, 0.69, 0.68, 0.79, BRICK)
    add_block(model, FR, mid - 0.15, mid - 0.1, 0.63, 0.68, 0.79, 0.8,
              (20, 16, 16))


# --- Stalls -------------------------------------------------------------------

def booth(model, s, p, length, wood, awning, *, back=False):
    """A boarded counter with flowers on its square side, under a striped
    awning that falls towards `+s`; `back` is one behind the square."""
    f = along(FR, s, p)
    l = length / 2
    add_block(model, f, -0.09, 0.09, -l, l, 0.0, 0.13, wood,
              side_shader=masonry(f, wood, h=0.044, w=0.34, vary=0.2, joint=0.7))
    for x, z in ((-0.09, 0.22), (0.07, 0.16)):
        for q in (-l + 0.01, l - 0.01):
            limb(model, f, [(x, q, 0.12), (x, q, z)], 0.014, wood)
    green, blooms = (60, 140, 30), ((240, 30, 30), (250, 250, 60))
    side = 1 if back else -1
    on_wall(model, f, "s" if back else "back s", 0.09 * side, [0.0],
            length - 0.04, 0.08, 0.13, green)
    add_block(model, f, *sorted((0.0, 0.1 * side)), 0.02 - l, l - 0.02, 0.125,
              0.15, green, top_shader=flowers(green, *blooms),
              side_shader=flowers(green, *blooms))
    low, high = ((0.02, 0.21), (-0.12, 0.27)) if back else (
        (0.11, 0.16), (-0.12, 0.235))
    top = [f.world(low[0], -l - 0.01, low[1]),
           f.world(low[0], l + 0.01, low[1]),
           f.world(high[0], l + 0.01, high[1]),
           f.world(high[0], -l - 0.01, high[1])]
    add_face(model, top, awning[0], outward=f.world(0, 0, 0),
             shader=stripes(f, *awning, pitch=0.03 if back else 0.046, along="s"))
    add_face(model, [(*q[:2], q[2] - 0.004) for q in top],
             shade(awning[0], 0.6), outward=f.world(0, 0, 1))


def cart(model):
    """The baker under a plain yellow awning."""
    f = along(FR, -0.18, -0.95)
    add_block(model, f, 0.02, 0.12, -0.12, 0.12, 0.0, 0.12, (130, 86, 50),
              top_shader=flowers((150, 110, 60), (240, 230, 220)))
    yellow = (250, 196, 54)
    for x, z in ((-0.17, 0.3), (0.17, 0.24)):
        for q in (-0.13, 0.13):
            limb(model, f, [(x, q, 0.0), (x, q, z)], 0.014, (120, 80, 40))
    corners = [f.world(0.19, -0.15, 0.24), f.world(0.19, 0.15, 0.24),
               f.world(-0.19, 0.15, 0.3), f.world(-0.19, -0.15, 0.3)]
    add_solid(model, [(*q[:2], q[2] - 0.015) for q in corners], corners, yellow)
    person(model, FR, -0.04, -0.98, k=1)
    person(model, FR, -0.03, -0.84, k=4)


def cafe(model):
    """A laid table and two parasols."""
    f = along(FR, 0.56, 0.95)
    add_block(model, f, -0.07, 0.07, -0.13, 0.13, 0.05, 0.085, LINEN,
              top_shader=flowers(LINEN, (200, 220, 240), (240, 200, 200),
                                 share=0.2))
    add_block(model, f, -0.05, 0.05, -0.11, 0.11, 0.0, 0.05, (120, 60, 34))
    for x, q, c in ((0.11, -0.1, (40, 120, 90)), (0.02, 0.18, (30, 190, 190)),
                    (-0.11, 0.08, (30, 190, 190)), (-0.11, -0.06, (190, 60, 50))):
        add_block(model, f, x - 0.02, x + 0.02, q - 0.02, q + 0.02, 0.0, 0.09, c)
    for s, p in ((0.42, 1.03), (0.27, 0.88)):
        parasol(model, FR, s, p, ((255, 20, 20), WHITE), r=0.12, h=0.19)


def telephone(model):
    """The box, yellow."""
    s, p, yellow = -0.07, 1.04, (255, 206, 40)
    for a in (-0.045, 0.045):
        for b in (-0.045, 0.045):
            limb(model, FR, [(s + a, p + b, 0.0), (s + a, p + b, 0.19)], 0.02,
                 yellow)
    add_block(model, FR, s - 0.045, s + 0.045, p - 0.045, p + 0.045, 0.0, 0.17,
              (150, 130, 60))
    add_block(model, FR, s - 0.06, s + 0.06, p - 0.06, p + 0.06, 0.19, 0.23,
              yellow)


def booths(model):
    """The stalls of the summer."""
    for p, colours in ((-0.375, ((46, 112, 176), (166, 220, 246))),
                       (0.115, ((206, 112, 132), (244, 184, 196))),
                       (0.71, ((170, 34, 62), (232, 140, 168)))):
        booth(model, 1.09, p, 0.45, STALL_WOOD, colours)
    booth(model, -0.46, -0.7, 0.42, STALL_YELLOW, ((140, 72, 36), WHITE),
          back=True)
    booth(model, -0.45, -0.17, 0.4, STALL_YELLOW,
          ((255, 40, 240), (255, 240, 60)), back=True)


def hut(model, s, p, *, back=False):
    """A stall of the Christmas market: a boarded hut with a string of
    lights along the open side, that towards `+s` unless it is `back`."""
    f = along(FR, s, p, 180 if back else 0)
    boards = masonry(f, STALL_WOOD, h=0.044, w=0.34, vary=0.2, joint=0.7)
    pitched(model, f, -0.1, 0.1, -0.1, 0.1, 0.17, 0.25, boards, STALL_WOOD,
            wall_colour=STALL_WOOD, over=0.012, thick=0.015)
    on_wall(model, f, "s", 0.1, [0.0], 0.18, 0.07, 0.15, (70, 40, 24))
    for k in range(6):
        q = -0.1 + 0.04 * k
        add_block(model, f, 0.115, 0.125, q - 0.011, q + 0.011, 0.15, 0.17,
                  ((40, 170, 60), (240, 40, 40), WHITE)[k % 3])


def christmas(model):
    for p in (-0.6, -0.375, -0.15, 0.5, 0.725):
        hut(model, 1.09, p, back=True)
    for p in (-0.84, -0.615, -0.39):
        hut(model, -0.5, p)
    for p in (0.2, 0.425, 0.65):
        hut(model, 0.42, p)
    for p in (0.3, 0.525):
        hut(model, 0.1, p)
    hut(model, 0.42, -0.44, back=True)
    wood = (84, 40, 30)
    for s, a, b in ((1.18, 0.2, 1.1), (-0.32, -0.95, 0.0)):
        for p in (a, b):
            limb(model, FR, [(s, p, 0.0), (s, p, 0.42)], 0.024, wood)
        for z in (0.41, 0.36):
            limb(model, FR, [(s, a, z), (s, (a + b) / 2, z - 0.05), (s, b, z)],
                 0.012, WHITE)


def market(snow=False):
    model = Model()
    ground(model, PLOT, yard(FR, COBBLE, setts=0.035, blotch=0.2,
                                        grain=0.5))
    old_wall(model, -1.23, 0.86, -1.23, -1.17, 0.25)
    old_wall(model, -1.23, -1.17, -1.17, 1.23, 0.27)
    tower(model)
    pharmacy(model)

    if snow:
        christmas(model)
    else:
        booths(model)
        cafe(model)
    telephone(model)
    cart(model)
    # The column for posters.
    add_frustum(model, FR, 0.185, -0.165, 0.09, 0.09, 0.0, 0.29,
                (240, 240, 130), n=18)
    add_frustum(model, FR, 0.185, -0.165, 0.11, 0.09, 0.29, 0.33,
                (160, 160, 168), n=18)
    tree(model, FR, -0.85, -0.85, 0.88, 0.36, (134, 160, 48), foot=0.14,
         dense=True)
    forked(model, FR, -0.8, -0.44, 0.54, 0.2, (30, 84, 28))
    forked(model, FR, 0.56, -0.86, 0.6, 0.22, (30, 84, 28))
    orange, pink = 6, 7
    for s, p, coat in ((0.05, -0.45, orange), (0.62, -0.42, orange),
                       (0.33, 0.24, orange), (0.2, 0.52, pink),
                       (-0.12, 0.12, orange)):
        person(model, FR, s, p, k=coat, h=0.16)
    return model
