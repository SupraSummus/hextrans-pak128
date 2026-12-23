"""yoshi's station of the suspended monorail: a platform either side of the
trough under the track, and over the wider one a leaning wall and a roof
of glass, which ends short of the track."""
from __future__ import annotations

from tools.threed.plot import Look, limb
from tools.threed.render import Material
from tools.threed.solids import Frame, add_block, add_face, add_prism, ngon
from tools.threed.special_colours import PLAYER
from tools.threed.textures import mesh, yard
from tools.threed.through_stop import Reach, slab

OWNER = PLAYER[0]
Z = 0.065
STONE, SIDE = (214, 206, 208), (196, 196, 188)
YELLOW, WOOD, BLACK = (222, 222, 52), (120, 54, 54), (14, 10, 16)
PANE = (92, 107, 117)
# The glass, as `(s, z)`: the wall from its foot, and the roof.
GLASS = [(0.51, 0.0), (0.255, 0.515), (0.1, 0.59)]
RAIL = [(0.1, 0.59), (0.1, 0.63), (-0.03, 0.63)]


def station(under, house, over, fr: Frame, reach: Reach, look: Look):
    for model, s0, s1, edge in ((under, -0.36, -0.15, -0.15),
                                (over, 0.05, 0.4, 0.05)):
        line = (edge - 0.022, edge, -2, 2, YELLOW) if edge < 0 else \
            (edge, edge + 0.022, -2, 2, YELLOW)
        slab(model, fr, reach, s0, s1, Z, STONE, side_color=SIDE,
             top_shader=yard(fr, STONE, zones=[line], blotch=0.05,
                             grain=0.06))
    slab(under, fr, reach, -0.15, 0.05, 0.006, (222, 222, 222))
    furniture(over, fr, reach)
    glass(over, fr, reach)


def furniture(model, fr: Frame, reach: Reach):
    """The stairs down in an oval railing, a lamp, and two benches with a
    screen over each."""
    at = reach.at
    oval = [(0.23 + s, at(-0.35) + p * 1.6) for s, p in ngon(0, 0, 0.105, 12)]
    add_prism(model, fr, oval, Z, Z + 0.003, (92, 100, 102))
    for a, b in zip(oval, [*oval[1:], oval[0]]):
        if a[1] != b[1]:
            limb(model, fr, [(*a, Z + 0.045), (*b, Z + 0.045)], 0.011, BLACK)
        limb(model, fr, [(*a, Z), (*a, Z + 0.045)], 0.01, BLACK)
    p = at(-0.02)
    limb(model, fr, [(0.24, p, Z), (0.24, p, 0.23)], 0.015, BLACK)
    add_block(model, fr, 0.22, 0.26, p - 0.035, p + 0.035, 0.225, 0.245,
              YELLOW)
    for p in map(at, (0.16, 0.44)):
        add_block(model, fr, 0.2, 0.26, p - 0.1, p + 0.1, Z + 0.035,
                  Z + 0.05, WOOD)
        add_block(model, fr, 0.26, 0.275, p - 0.1, p + 0.1, Z, Z + 0.1, WOOD)
        limb(model, fr, [(0.29, p, Z), (0.29, p, 0.27)], 0.013, BLACK)
        add_block(model, fr, 0.28, 0.3, p - 0.05, p + 0.05, 0.235, 0.275,
                  (0, 0, 226))


def glass(model, fr: Frame, reach: Reach):
    inside = fr.world(-0.2, 0, 0.2)
    pane = mesh(PANE, step=1)
    ends = range(2)
    for profile in (GLASS, RAIL):
        for a, b in zip(profile, profile[1:]):
            add_face(model, [fr.world(s, reach.end(k, s), z) for k, (s, z) in
                             ((0, a), (1, a), (1, b), (0, b))],
                     PANE, outward=inside, shader=pane,
                     material=Material(glow=0.9))
    for s, z, colour in ((*GLASS[0], OWNER[3]), (*GLASS[1], OWNER[3]),
                         (*GLASS[2], OWNER[6]), (*RAIL[1], OWNER[6]),
                         (*RAIL[2], OWNER[6])):
        limb(model, fr, [(s, reach.end(k, s), z) for k in ends], 0.013,
             colour)
    # The bars between the panes, the last at an open end.
    n = round((reach.p1 - reach.p0) / 0.155)
    for k in range(n + reach.ends[1]):
        p = reach.p0 + (reach.p1 - reach.p0) * k / n
        q = min(max(p, reach.p0 + 0.006), reach.p1 - 0.006)
        limb(model, fr, [(s, q, z) for s, z in GLASS[:2]], 0.012, OWNER[3])
        limb(model, fr, [(s, q, z) for s, z in GLASS[1:]], 0.012, OWNER[6])
        limb(model, fr, [(s, q, z) for s, z in RAIL[:2]], 0.012, OWNER[3])
