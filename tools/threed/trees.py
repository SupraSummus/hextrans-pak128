"""The trees and shrubs that stand by buildings.

A crown is a dark core within two shells of leaves with gaps in them, all
of one outline: light tufts, the shade between them and a ragged edge,
for few faces.  Under snow a tree that sheds its leaves loses the core,
and its shells turn into twigs round the boughs; an evergreen turns white
on top of its tufts, but for one that is clipped.  A shell's shader keeps
that other look in `winter`, for `snow.under_snow`.

The trees of `landscape/trees` are grown apart, for one view (`plants.py`).
"""
from __future__ import annotations

import math
import random
from functools import partial

import numpy as np

from .building_kit import add_beam
from .render import Material, unit
from .snow import kept_clear, snowless
from .solids import Frame, add_face, add_frustum, ngon
from .textures import foliage

BARK = (92, 68, 48)
TWIGS = (65, 58, 44)

# Outlines from the foot of the crown to its top, `(height, radius)` in
# shares of the whole.
BROAD = ((0.0, 0.3), (0.12, 0.74), (0.34, 1.0), (0.58, 0.95), (0.8, 0.68),
         (0.94, 0.34), (1.0, 0.04))
SPINDLE = ((0.0, 0.4), (0.1, 0.9), (0.3, 1.0), (0.55, 0.88), (0.78, 0.56),
           (0.92, 0.26), (1.0, 0.03))
SPIRE = ((0.0, 0.35), (0.12, 0.85), (0.3, 1.0), (0.55, 0.82), (0.78, 0.46),
         (0.92, 0.17), (1.0, 0.02))
# Broad down to the grass.
BEEHIVE = ((0.0, 0.8), (0.12, 1.0), (0.4, 0.88), (0.7, 0.58), (0.9, 0.26),
           (1.0, 0.03))
MOUND = ((0.0, 0.8), (0.3, 1.0), (0.62, 0.88), (0.86, 0.52), (1.0, 0.06))
# A fan of boughs, flat on top.
FAN = ((0.0, 0.15), (0.45, 0.66), (0.74, 1.0), (0.92, 0.72), (1.0, 0.08))
# A conifer's five skirts, each drawn in under the next.
SKIRTS = (*(q for k, wide in enumerate((1.0, 0.86, 0.69, 0.49, 0.27))
            for q in ((k / 5, wide), ((k + 0.8) / 5, 0.62 * wide))),
          (1.0, 0.02))

NEEDLES = Material(sheen=(
    (-0.1, 0.45), (0.3, 0.6), (0.55, 0.9), (0.72, 1.35)))

# From the core out: `(radius, tone, share of gaps)`.
SHELLS = ((0.66, 0.6, 0.0), (0.84, 0.9, 0.4), (1.0, 1.15, 0.5))
# Of an airy tree, whose boughs show through: no core and small leaves.
AIRY = ((0.72, 1.05, 0.45), (1.0, 1.45, 0.62))
# Of a bare one, a few leaves on its boughs.
BARE = ((0.9, 1.3, 0.8),)

# Of a dense tree, a rounded mass with a lit and a shaded side.
DENSE = ((0.94, 0.72, 0.0), (1.0, 1.02, 0.3))
# Of one clump of a forked tree.
CLUMP = ((0.75, 0.88, 0.3), (1.05, 1.2, 0.55))


def shell(model, fr: Frame, s, p, z0, z1, r, outline, shader, bulge, n=9,
          material=None):
    """The outline turned round the axis at `(s, p)`, each corner moved
    in or out by up to the share `bulge`."""
    chance = random.Random(f"{s:.3f} {p:.3f}").uniform
    rings = []
    for t, w in outline:
        spokes = [1 + chance(-bulge, bulge) for _ in range(n)]
        rings.append([fr.world(s + k * a, p + k * b, z0 + t * (z1 - z0))
                      for k, (a, b) in zip(spokes, ngon(0, 0, r * w, n))])
    out = [unit(np.subtract(fr.world(s + a, p + b, 0.3), fr.world(s, p, 0)))
           for a, b in ngon(0, 0, 1, n)]
    for low, high in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            add_face(model, [low[i], low[j], high[j], high[i]], BARK,
                     shader=shader, material=material,
                     normals=material and [out[i], out[j], out[j], out[i]])


def crown_at(outline, up) -> float:
    """How wide an outline is at the share `up` of its height."""
    for (a, wide), (b, narrow) in zip(outline, outline[1:]):
        if up <= b:
            return wide + (narrow - wide) * (up - a) / (b - a)
    return 0.0


@kept_clear
def boughs(model, fr: Frame, s, p, z0, z1, r, outline, thick, bark=BARK,
           n=9):
    """From the trunk at `(s, p)` up to the `outline` of the crown, two
    twigs on each."""
    for k in range(n):
        a = 2.4 * k + 5 * s
        up = 0.35 + 0.6 * k / n
        z, q = z0 + (z1 - z0) * up, 0.9 * r * crown_at(outline, up)
        foot = z - 0.8 * q

        def at(turn, along, up):
            return fr.world(s + q * along * math.cos(a + turn),
                            p + q * along * math.sin(a + turn),
                            foot + (z - foot) * up)
        add_beam(model, at(0, 0, 0), at(0, 1, 1), thick, bark)
        for turn, up in ((0.6, 0.8), (-0.6, 1.15)):
            x, y = at(0, 0.45, 0.45), at(turn, 0.95, up)
            add_face(model, [x, y, (*y[:2], y[2] + 0.02),
                             (*x[:2], x[2] + 0.02)], bark)


def tree(model, fr: Frame, s, p, h, r, colour, outline=BROAD, *, z=0.0,
         foot=0.22, evergreen=False, bark=BARK, airy=False,
         dense=False, bare=False, hang=1.0):
    """A tree `h` tall on `z`, its crown `r` round from `foot * h` up.
    `bark` is that of the trunk, the boughs are darker.  An `airy` crown
    shows its boughs, a `bare` one little else, a `dense` one only leaves;
    `hang` draws the leaves out in strands, as a birch's."""
    z0, z1 = z + foot * h, z + h
    if foot:
        add_frustum(model, fr, s, p, 0.008 + 0.02 * h, 0.006 + 0.008 * h,
                    z, z + 0.75 * h, bark, n=6)
    if not evergreen:
        boughs(model, fr, s, p, z0, z1, 0.8 * r if dense else r,
               outline, 0.012 + (not airy) * 0.012 * h,
               [0.6 * c for c in bark])
    leaves(model, fr, s, p, z0, z1, r, colour, outline,
           AIRY if airy else BARE if bare else DENSE if dense else SHELLS,
           0.035 if airy or bare or dense else 0.03 + 0.18 * r,
           0.05 if evergreen else 0.1 if dense else 0.18,
           evergreen=evergreen, hang=hang)


def cypress(model, fr: Frame, s, p, h, r, colour=(58, 164, 24), *, z=0.0,
            outline=SPIRE, foot=0.1, sheds=False, relief=0.7):
    """A slim tree on a short trunk: its fine needles close to one coat,
    dark where they stand in their own shade; the more `relief`, the more
    the sprays stand out.  One that `sheds` is bare in winter."""
    wood, centre = 0.006 + 0.02 * h, fr.world(s, p, 0)[:2]
    z0, z1 = z + foot * h, z + h
    add_frustum(model, fr, s, p, wood, wood / 2, z, z + 0.75 * h, BARK, n=6)
    coat = foliage(colour, 0.02, centre, hang=3.0, relief=relief)
    if sheds:
        boughs(model, fr, s, p, z0, z1, 0.8 * r, outline, wood / 2,
               [0.6 * c for c in BARK])
        coat.winter = foliage(TWIGS, 0.02, centre, gaps=0.68)
    shell(model, fr, s, p, z0, z1, r, outline, coat, 0.04, material=NEEDLES)


poplar = partial(cypress, sheds=True)
thuja = snowless(partial(cypress, outline=BEEHIVE, foot=0.0, relief=1.4))


def leaves(model, fr: Frame, s, p, z0, z1, r, colour, outline, shells, size,
           bulge, *, evergreen=False, hang=1.0):
    """The `shells` of a crown, in tufts `size` across; one without gaps is
    its core, layer 0."""
    centre = fr.world(s, p, 0)[:2]
    for layer, (reach, tone, gaps) in enumerate(shells, shells[0][2] > 0):
        coat = foliage(colour, size, centre, tone, gaps, layer, hang=hang)
        if evergreen:
            coat.winter = foliage(colour, size, centre, tone, gaps, layer,
                                  snow=layer > 0)
        elif layer:
            coat.winter = foliage(TWIGS, 0.4 * size, centre, 1.0, 0.68, layer)
        else:
            coat.winter = None
        shell(model, fr, s, p, z0, z0 + (z1 - z0) * (0.9 + 0.1 * reach),
              reach * r, outline, coat, bulge)


def forked(model, fr: Frame, s, p, h, r, colour, *, z=0.0, foot=0.3,
           bark=BARK):
    """A broad tree: its trunk forks at `foot * h`, and each of its
    boughs carries a clump of leaves of its own, the last one the top."""
    n = 11
    fork, thick = z + foot * h, 0.008 + 0.018 * h
    add_frustum(model, fr, s, p, thick, 0.75 * thick, z, fork, bark, n=6)
    chance = random.Random(f"{s:.3f} {p:.3f}").uniform
    crown = z + h - fork
    for k in range(n):
        up = k / (n - 1)
        a, out = 2.4 * k + 5 * s, 0.7 * r * math.sqrt(1 - up ** 2)
        x, y = s + out * math.cos(a), p + out * math.sin(a)
        top = fork + crown * min(1, 0.52 + 0.5 * up + chance(-0.1, 0.1))
        wide = r * chance(0.36, 0.5)
        low = top - 0.42 * crown
        add_beam(model, fr.world(s, p, fork - 0.5 * thick),
                 fr.world(x, y, (low + top) / 2), 0.7 * thick, bark)
        leaves(model, fr, x, y, low, top, wide,
               [chance(0.92, 1.06) * c for c in colour], MOUND, CLUMP, 0.025,
               0.15)
