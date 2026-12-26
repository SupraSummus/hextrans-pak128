"""Bodies without edges: statues and people, one skin over a few masses.

A mass is a chain of balls `(s, p, z, r)`, thick or thin by the way; a leg
is one, so are the shoulders, or a fold of a cloak lying on the chest."""
from __future__ import annotations

import numpy as np

from .frame import Frame
from .hex_synth import hash_noise01
from .plot import limb
from .props import shade
from .render import HEX_SUN_DIR
from .snow import sweep
from .solids import add_face

# What lies close before the skin darkens it, by up to `DEEP`.
DEEP = 0.85


def both(*chains):
    """The chains and their mirror images, left and right."""
    return [*chains, *([(s, -p, z, r) for s, p, z, r in c] for c in chains)]


def _length(v):
    return np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _from_chain(at, chain):
    """How far the points `at` lie outside the chain."""
    out = np.inf
    for a, b in zip(chain, chain[1:] or chain):
        d = [y - x for x, y in zip(a, b)]
        t = np.clip(sum((q - x) * k for q, x, k in zip(at, a, d[:3]))
                    / max(sum(k * k for k in d[:3]), 1e-12), 0, 1)
        out = np.minimum(out, _length(
            [q - x - t * k for q, x, k in zip(at, a, d)]) - a[3] - t * d[3])
    return out


def _field(at, chains, soft):
    """The distance to the skin, drawn smooth over `soft` where two masses
    meet, and the number of the nearest."""
    far = [_from_chain(at, c) for c in chains]
    out = far[0]
    for d in far[1:]:
        k = np.maximum(soft - abs(out - d), 0) / soft
        out = np.minimum(out, d) - k * k * soft / 4
    return out, np.argmin(far, axis=0)


def sculpt(model, f: Frame, z, parts, *, soft=0.02, cell=0.013, gloss=0.0,
           reach=0.04, grain=0.0):
    """The skin over `parts`, pairs of a colour and its chains, on `z`.
    `gloss` adds the glint of metal where it faces the sun, what lies within
    `reach` darkens it, and `grain` roughens it."""
    chains = [c for _, some in parts for c in some]
    paint = np.array([colour for colour, some in parts for _ in some], float)
    balls = np.array([b for c in chains for b in c], float)
    low = (balls[:, :3] - balls[:, 3:]).min(axis=0) - 2 * cell
    high = (balls[:, :3] + balls[:, 3:]).max(axis=0) + 2 * cell
    axes = [a + cell * np.arange(int((b - a) / cell) + 1)
            for a, b in zip(low, high)]
    d, _ = _field(np.meshgrid(*axes, indexing="ij"), chains, soft)
    inside = d < 0

    # A corner of the skin in each cell it runs through, the mean of where
    # it cuts the edges of the cell; a face round each edge it cuts.
    total, count = np.zeros((3, *d.shape)), np.zeros(d.shape)
    faces = []
    for k in range(3):
        d0, d1 = (np.moveaxis(d, k, 0)[q] for q in (slice(-1), slice(1, None)))
        i0, i1 = (np.moveaxis(inside, k, 0)[q]
                  for q in (slice(-1), slice(1, None)))
        cut = np.argwhere(i0 != i1)
        t = d0[i0 != i1] / (d0[i0 != i1] - d1[i0 != i1])
        at = np.insert(cut[:, 1:], k, cut[:, 0], axis=1)
        a, b = (q for q in range(3) if q != k)
        ring = []
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            c = at.copy()
            c[:, a] -= u
            c[:, b] -= v
            ring.append(c)
            for q in range(3):
                np.add.at(total[q], tuple(c.T),
                          at[:, q] + (t if q == k else 0.0))
            np.add.at(count, tuple(c.T), 1)
        faces.append(np.stack(ring, 1))
    faces = np.concatenate(faces)
    cells = tuple(faces.reshape(-1, 3).T)
    pts = [o + cell * total[q][cells] / count[cells]
           for q, o in enumerate(low)]
    _, near = _field(pts, chains, soft)

    def off(k, e):
        return _field([x + e * (q == k) for q, x in enumerate(pts)], chains,
                      soft)[0]
    slope = [off(k, cell / 2) - off(k, -cell / 2) for k in range(3)]
    size = np.maximum(_length(slope), 1e-9)
    out = [q / size for q in slope]
    # Darker where the body itself hides the sky from it.
    sky, _ = _field([x + reach * n for x, n in zip(pts, out)], chains, soft)
    light = 1 - DEEP * (1 - np.clip(sky / reach, 0, 1))
    zero = f.world(0, 0, 0)
    pts = f.world(pts[0], pts[1], pts[2] + z)
    out = [a - b for a, b in zip(f.world(*out), zero)]
    glint = np.maximum(-sum(a * b for a, b in zip(out, HEX_SUN_DIR)), 0)
    light = light * (1 + gloss * glint ** 2 * glint ** 2 * glint ** 2)
    tone = (paint[near] * light[:, None]).reshape(-1, 4, 3)
    tone = (tone[:, 0] + tone[:, 1] + tone[:, 2] + tone[:, 3]) / 4
    if grain:
        i, j, k = faces[:, 0].astype(np.uint32).T
        tone *= 1 + grain * (hash_noise01(i + 97 * k, j) - 0.5)[:, None]
    pts, out = (np.stack(q, 1).reshape(-1, 4, 3) for q in (pts, out))
    for corners, normals, colour in zip(pts, out, tone):
        add_face(model, [tuple(q) for q in corners], tuple(colour),
                 outward=corners[0] - normals[0] - normals[2],
                 normals=[tuple(q) for q in normals])


def face(model, f: Frame, s, z, r, skin):
    """Eyes and a mouth, `s` before the middle of a head `r` across."""
    dark = shade(skin, 0.4)
    for a in (-1, 1):
        limb(model, f, [(s, a * 0.2 * r, z + 0.15 * r),
                        (s - 0.1 * r, a * 0.6 * r, z + 0.15 * r)], 0.25 * r,
             dark)
    limb(model, f, [(s, -0.25 * r, z - 0.6 * r), (s, 0.25 * r, z - 0.6 * r)],
         0.16 * r, dark)


# The arms of a `figure` from the shoulders to the hands, the one on the left
# of the picture first, in shares of its height.
DOWN = ((0.0, 0.12, 0.76, 0.038), (0.0, 0.138, 0.62, 0.032),
        (0.04, 0.125, 0.47, 0.026))
ARMS = {
    "down": both(DOWN)[::-1],
    "crook": [both(DOWN)[1], [(0.0, 0.125, 0.76, 0.038),
                              (0.0, 0.16, 0.62, 0.03),
                              (0.1, 0.07, 0.6, 0.026)]],
    "raised": [both(DOWN)[1], [(0.0, 0.115, 0.76, 0.038),
                               (0.04, 0.2, 0.7, 0.032),
                               (0.09, 0.3, 0.82, 0.028)]],
    "folded": [[(0.0, -0.13, 0.76, 0.04), (0.02, -0.15, 0.64, 0.036),
                (0.1, 0.04, 0.67, 0.032)],
               [(0.0, 0.13, 0.76, 0.04), (0.02, 0.15, 0.64, 0.036),
                (0.1, -0.05, 0.64, 0.032)]],
    "hilt": both([(0.0, 0.13, 0.77, 0.042), (0.02, 0.165, 0.63, 0.034),
                  (0.11, 0.02, 0.5, 0.03)])[::-1]}


def figure(model, f: Frame, z, h, top, legs=None, skin=None, *,
           shoes=None, arms="down", broad=1.0, hair=None, more=(), **kw):
    """A person `h` tall on `z`, looking along `f`: `top` on the body, the
    rest of the same stone unless given.  `more` parts, in shares of its
    height, are worn or carried; `kw` goes to `sculpt`."""
    legs, skin = legs or top, skin or top
    hands = [c[-1] for c in ARMS[arms]]
    parts = [
        (top, [[(0.0, 0.0, 0.52, 0.08), (0.0, 0.0, 0.6, 0.08),
                (0.0, 0.0, 0.72, 0.085)],
               [(0.0, -0.05, 0.5, 0.06), (0.0, 0.05, 0.5, 0.06)],
               [(0.0, -0.055, 0.73, 0.07), (0.0, 0.055, 0.73, 0.07)],
               [(0.0, -0.1, 0.785, 0.035), (0.0, 0.0, 0.81, 0.035),
                (0.0, 0.1, 0.785, 0.035)], *ARMS[arms]]),
        (legs, both([(0.0, 0.06, 0.04, 0.034), (0.0, 0.055, 0.27, 0.042),
                     (0.0, 0.05, 0.47, 0.06)])),
        (shoes or legs, both([(0.0, 0.06, 0.02, 0.034),
                              (0.06, 0.065, 0.015, 0.03)])),
        (skin, [[(0.0, 0.0, 0.82, 0.034), (0.01, 0.0, 0.9, 0.046),
                 (0.015, 0.0, 0.94, 0.054)],
                *([(s, p, q, r + 0.006)] for s, p, q, r in hands)]),
        (hair or shade(skin, 0.6), [[(-0.012, 0.0, 0.955, 0.056)]]), *more]
    sculpt(model, f, z, [
        (colour, [[(h * s, h * broad * p, h * q, h * r * (1 + broad) / 2)
                   for s, p, q, r in c] for c in chains])
        for colour, chains in parts], **kw)
    face(model, f, 0.068 * h, z + 0.92 * h, 0.05 * h, skin)


def stone_goddess(model, f: Frame, z, stone):
    """She holds a lotus and wears a robe, 1.3 high; `s` is where she looks."""
    start = len(model.quads)
    sculpt(model, f, z, [
        (stone, [
            *both([(0.06, 0.035, 0.02, 0.028), (0.0, 0.035, 0.05, 0.032),
                   (0.0, 0.04, 0.3, 0.042), (0.0, 0.045, 0.62, 0.06)],
                  [(0.05, 0.045, 0.9, 0.04)],
                  [(0.0, 0.0, 0.98, 0.045), (0.0, 0.1, 0.94, 0.04)]),
            [(0.01, 0.0, 0.7, 0.085), (0.0, 0.0, 0.82, 0.07),
             (0.01, 0.0, 0.92, 0.075)],
            [(0.0, 0.0, 0.98, 0.04), (0.03, 0.0, 1.09, 0.042),
             (0.02, 0.0, 1.14, 0.052)],
            [(0.0, -0.11, 0.94, 0.04), (0.01, -0.125, 0.78, 0.032),
             (0.07, -0.085, 0.64, 0.026)],
            [(0.0, 0.11, 0.94, 0.04), (0.03, 0.14, 0.83, 0.032),
             (0.05, 0.12, 1.03, 0.024)],
            [(0.015, 0.0, 1.18, 0.058), (0.0, 0.0, 1.28, 0.022)]]),
        (shade(stone, 0.8), [
            # Her hair, the shawl, two folds of the skirt.
            *both([(0.0, 0.05, 1.14, 0.034), (0.0, 0.065, 1.09, 0.034)],
                  [(-0.04, 0.1, 0.92, 0.045), (-0.03, 0.12, 0.6, 0.034),
                   (-0.03, 0.115, 0.32, 0.032)],
                  [(0.0, 0.03, 0.62, 0.078), (0.0, 0.045, 0.3, 0.058)]),
            [(0.08, 0.06, 0.72, 0.016), (0.09, 0.02, 0.56, 0.018),
             (0.07, 0.03, 0.32, 0.016)],
            [(0.07, -0.07, 0.6, 0.014), (0.06, -0.065, 0.32, 0.016)]]),
        (shade(stone, 0.5), [
            [(0.05, -0.1, 0.72, 0.012), (0.09, 0.0, 0.69, 0.014),
             (0.05, 0.1, 0.72, 0.012)]]),               # the girdle
        (shade(stone, 0.9), [                           # the lotus
            [(0.05, 0.12, 1.05, 0.024), (0.05, 0.12, 1.14, 0.038),
             (0.05, 0.11, 1.23, 0.018)]])])
    face(model, f, 0.074, z + 1.1, 0.05, stone)
    sweep(model, start)
