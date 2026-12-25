"""What stands on a field: rows of plants on bare soil, after pak128's
grain, cotton and corn, and the stand of firs of the forest plantation.

pak128 lays the rows along one axis of the tile, the grain and the cotton
from the upper left to the lower right, the corn across.  The `rows` frame
has them along `s`; the `outline`, plan points, is that of the tile.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from landscape.trees.hex_trees import plants
from landscape.trees.hex_trees.scene import TREES
from tools.threed.hex_synth import hash_noise01
from tools.threed.render import LIT, Model
from tools.threed.solids import Frame, add_face
from tools.threed.sprite_kit import Body
from tools.threed.textures import cloud

# On the hexes a plant is 3 px to the right and 1 down from the last in its
# row, and the next row 3 px over and 3 up: whole pixels, so that the rows
# stay even, and go on in the same step on the next tile.
PITCH = 3 / 32                          # between rows
EVERY = 3 / (32 * math.sqrt(3))         # between the plants of a row

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Soil:
    """`light` and `dark` in long smears along the rows, or `dark` in a
    furrow between them, `furrow` of the pitch wide; `fleck` on a `share`
    of the ground."""
    light: RGB
    dark: RGB
    furrow: float = 0.0
    fleck: RGB | None = None
    share: float = 0.0


@dataclass(frozen=True)
class Plants:
    """An upright sheet of them a row.  Seen from the side a plant is a
    pixel for each of `strands`, how light it is or None for a gap, and
    darkens from `tip` to `foot` as deep as a row stands clear of the one
    before it.  It is from `ragged` to all of `height` tall, `rough` in
    tone from pixel to pixel, with `fleck` on a `share` of its top."""
    height: float
    tip: RGB
    foot: RGB
    strands: tuple[float | None, float | None, float | None]
    ragged: float = 0.8
    rough: float = 0.3
    fleck: RGB | None = None
    share: float = 0.0


def noise(a, b, seed=0):
    """In 0..1, one value for each pair of whole numbers."""
    a, b = (np.floor(x).astype(np.int64) + 512 for x in (a, b))
    return hash_noise01((a + 1024 * seed).astype(np.uint32),
                        b.astype(np.uint32))


def soil_shader(rows: Frame, soil: Soil):
    light, dark = (np.array(c, float) for c in (soil.light, soil.dark))

    def shader(wx, wy, sx, sy):
        s, p = rows.local(wx, wy)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        smear = cloud(s * 0.16, p, 0.03) - 0.5
        if soil.furrow:
            off = np.abs((p / PITCH) % 1.0 - 0.5)       # from the furrow
            t = 0.5 + 8.0 * (off - soil.furrow / 2) + 0.9 * smear
        else:
            t = 0.1 + 0.8 * n + 1.4 * smear
        t = np.clip(t, 0, 1)
        rgb = dark + (light - dark) * t[:, None]
        rgb *= (0.9 + 0.2 * n)[:, None]
        if soil.fleck is not None:
            at = noise(s / 0.022, p / 0.022, 7) < soil.share
            rgb[at] = soil.fleck
        return rgb, np.ones(len(wx), bool)
    return shader


def plant_shader(rows: Frame, plants: Plants, row: int):
    tip, foot = (np.array(c, float) for c in (plants.tip, plants.foot))
    light = np.array([0.0 if x is None else x for x in plants.strands])
    bare = np.array([x is None for x in plants.strands])

    def shader(wx, wy, sx, sy, wz):
        # Every other row a strand further on: no gap behind a gap, across
        # the edge of the tile too, as its neighbours lie 16 rows away or 0.
        strand = np.floor(3 * rows.local(wx, wy)[0] / EVERY
                          ).astype(int) + row % 2
        n = noise(strand // 3, np.full(len(wx), row), 1)
        top = plants.height * (plants.ragged + (1 - plants.ragged) * n)
        down = (top - wz) / PITCH
        leaf = noise(strand, wz / 0.019 + 16 * row, 3)
        tone = np.clip(light[strand % 3] - 0.9 * down
                       + 2 * plants.rough * (leaf - 0.5), 0, 1)
        rgb = foot + (tip - foot) * tone[:, None]
        if plants.fleck is not None:
            rgb[(leaf < plants.share) & (down < 0.5)] = plants.fleck
        return rgb, ~bare[strand % 3] & (down > 0)
    shader.wants_z = True
    return shader


def within(outline, at: float):
    """Where the row at `p = at` runs inside the convex `outline`, given
    in the frame of the rows; None outside it."""
    cut = []
    for (a0, a1), (b0, b1) in zip(outline, outline[1:] + outline[:1]):
        if (a1 <= at) != (b1 <= at):
            cut.append(a0 + (b0 - a0) * (at - a1) / (b1 - a1))
    return (min(cut), max(cut)) if len(cut) == 2 else None


def field(outline, rows: Frame, soil: Soil, plants: Plants | None) -> Model:
    model = Model()
    ground = soil_shader(rows, soil)
    for k in range(1, len(outline) - 1, 2):
        add_face(model, [(*outline[i % len(outline)], 0.0)
                         for i in (0, k, k + 1, k + 2)],
                 soil.light, outward=(0.0, 0.0, -1.0), shader=ground)
    if plants is None:
        return model
    ring = [tuple(float(c) for c in rows.local(*q)) for q in outline]
    lines = math.ceil(1.1 / PITCH)
    for k in range(-lines, lines + 1):
        at = k * PITCH
        ends = within(ring, at)
        if ends is None or ends[1] - ends[0] < PITCH:
            continue
        add_face(model, [rows.world(s, at, z) for s, z in
                         zip((*ends, *ends[::-1]),
                             (0.0, 0.0, plants.height, plants.height))],
                 plants.tip, material=LIT,
                 shader=plant_shader(rows, plants, k))
    return model


# Where they stand in the original, to the right and towards the camera,
# how tall, and as which of its trees.
FIRS = ((-0.15, -0.05, 1.15, "tree130"),
        (-0.35, 0.15, 1.05, "tree120"),
        (0.2, -0.02, 1.05, "tree120"),
        (0.0, 0.5, 0.98, "tree140"))
SNOWY = (236, 240, 248)


def firs(spread: float = 1.0, snow=False) -> Body:
    """Trees of the woods, to be drawn like them (`plants.draw`), `spread`
    further apart than on pak128's tile."""
    known = json.loads(TREES.read_text())
    out = Body()
    for x, d, h, name in FIRS:
        spec = known[name]["3,0"]
        if snow:        # on what the light falls on
            leaves, *wood = spec["layers"]
            dark = 2 * len(leaves["colours"]) // 3
            light = [[SNOWY]] * (len(leaves["colours"]) - dark)
            spec = spec | {"layers": [leaves | {
                "colours": leaves["colours"][:dark] + light}, *wood]}
        k = h / spec["h"]
        at = [spread * (x * a + d * b)
              for a, b in zip(plants.RIGHT, plants.TOWARDS)]
        for points, *_, colour in plants.grow(name, spec).faces:
            out.face(k * points + at, colour)
    return out
