"""A crop in rows of plants."""
from __future__ import annotations

import random

import numpy as np

from tools.threed.hex_synth import hash_noise01
from tools.threed.solids import add_face


def cells(a, b, seed=0):
    """A number in 0..1 for each integer cell `(a, b)`."""
    a, b = (np.floor(v).astype(np.int64) & 0xffff for v in (a, b))
    return hash_noise01((a + 977 * seed).astype(np.uint32), b.astype(np.uint32))


def crop(model, fr, s0, s1, p0, p1, h, shader, *, row, plant=0.055, gap=0.35,
         top=0.0, ragged=0.3, seed=0):
    """Rows of plants along `s`, `row` apart: a ridge each, uneven by
    the share `ragged`, the ground between them bare over `gap` of the
    pitch.  A row of dense corn is flat over `top` of its width."""
    rng = random.Random(seed)
    n, m = round((p1 - p0) / row), round((s1 - s0) / plant)
    half = row * (1 - gap) / 2
    for j in range(n):
        p = p0 + (j + 0.5) * (p1 - p0) / n
        tops = [h * rng.uniform(1 - ragged, 1) for _ in range(m + 1)]
        side = [rng.uniform(-ragged, ragged) * half for _ in range(m + 1)]
        ridge = [(s0 + (s1 - s0) * i / m, p + side[i], tops[i])
                 for i in range(m + 1)]

        def at(end, d, high):
            return fr.world(end[0], p + d, 0) if not high else \
                fr.world(end[0], end[1] + d * top, end[2])
        for a, b in zip(ridge, ridge[1:]):
            under = fr.world((a[0] + b[0]) / 2, p, -1.0)
            for ring in ((-half, 0, -half, 1), (half, 0, half, 1),
                         (-half, 1, half, 1))[:3 if top else 2]:
                d, h0, e, h1 = ring
                add_face(model, [at(a, d, h0), at(b, d, h0), at(b, e, h1),
                                 at(a, e, h1)], (150, 150, 70), outward=under,
                         shader=shader)
        for end, inside in ((ridge[0], s1), (ridge[-1], s0)):
            add_face(model, [fr.world(end[0], p - half, 0),
                             fr.world(end[0], p + half, 0), fr.world(*end)],
                     (150, 150, 70), outward=fr.world(inside, p, 0),
                     shader=shader)
