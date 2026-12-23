"""Measure the pak128 city buildings from their sheets.

    python3 -m cityhouses.measure hex_houses [NAME ...] [--paint]

Writes `<family>/specs.json`: for each of the family's `buildings()` the
solids it is made of, which `tools/threed/city.py` builds.  The bake
reads only that file, never the sheets.  All of a family take hours on
four cores; with names, the rest of the file is kept.

A building is a pile of solids: boxes with a flat, gabled or hipped roof,
drums, trees, and yards with a fence or a hedge round them.  A lawn, a path
or a pool is a box of no height, a tower on a shop two boxes, one inside the
other, a chimney a thin one.  So a park or a pool needs no case of its own.

They are found by drawing them.  `fit` adds the one that brings the
drawing closest to the original, moves its sides until nothing improves,
and goes on until another would explain too little.  It draws a face in
one colour, the average of the original under it.  Of several fits the
one stays whose bake is the closest, windows (`facade.py`) and all.

Where pak128 drew the building turned, two views are fitted at once, to
see its back, and the paint is read from all; `views` in the spec tells
which.  `unread` is the share of the original that the solids leave
unexplained.

What fits best is not always what people build, so `settle` prefers the
likelier where it costs little: ground at the height of the ground, a flat
roof where both slopes would be equally bright, a round factory chimney.

An entry with a key `solids` has them from elsewhere, where the closest
pile is not what a person sees: "by hand", or "as" another house that is
the same but for its colours and its number of storeys, a note of where they
were copied from.  They are kept, and only colours and windows are read, as
`--paint` does for all.  `cars` and `signs`, with the words of the original,
are by hand too, and kept.  Only by hand come the balconies and what stands
on a `foot` over the ground: a tank on legs, a sign on its pole.  A ball or
a cooling tower is a stack of drums, three at least, which the model smooths.

The solids of `hex_blocks` follow a rule.  They are six plans, under a flat
or a pitched roof, and blocks of one plan have the same `plan`s in their
`blocks`.  `RES_<scheme>_<level>` has a storey, 0.1904, more every six
levels, in the `z` of all that stands on the ground plate.  So a plan is
changed in one block and copied to the others, their `z` moved by storeys.
They have the same windows on each storey too, which `--paint` therefore
looks for in all blocks of a plan at once (`ALIKE` in their scene).

Lengths are in sides of the square tile, `s` counted from its middle to
the front (layout 0 faces S) and `p` to the left of one looking out.
"""
from __future__ import annotations

import argparse
import importlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

from cityhouses.facade import (BIN, SIDES, Wall, differ, main_colour, openings,
                               panels, repeated, rgb_of, stretched, unseen,
                               windows)
from tools.threed.building_kit import AMBIENT
from tools.threed.city import hedge, leafy, square_view
from tools.threed.old_sheets import REPO
from tools.threed.render import (ELEV, PIXELS_PER_UNIT, SQUARE_VIEW, SUN_DIR,
                                 face_shade)
from tools.threed.square_diff import closeness, pair, score
from tools.threed.square_stitch import canvas

BY_HAND = "solids", "cars", "signs"      # keys of a spec
ACROSS = 64.0                           # px right, a unit east or south
DOWN = float(SQUARE_VIEW.screen((1, 0, 0), 0, 0)[1])
UP = float(PIXELS_PER_UNIT * np.cos(ELEV))      # px, a unit of height
# A point of the screen shows the ground `(x, y)`, east and south, and all
# the points `(x + LEAN z, y + LEAN z, z)` over it.
LEAN = UP / (2 * DOWN)

FAR = 70.0          # summed over r, g and b: a pixel this far off is wrong
EXTRA = 1.2         # cost of a pixel drawn where the original has none
# Wrong pixels, at half size, that a primitive must save, in each of the
# fits to choose from; and those that a chimney must.
PENALTIES = 18, 18, 30, 45
SMALL = 7
UNLIKELY = 0.2      # cost of a pixel of an unlikely wall (`doubt`)
MOST = 14           # primitives


class Solid(NamedTuple):
    kind: str           # flat, gable_s or gable_p (along the ridge), hip,
                        # round: an upright drum, its plan a square;
                        # fence: ground with a fence, wall or hedge round it;
                        # balcony: a rail at each storey, one behind another
    p0: float
    p1: float
    s0: float
    s1: float
    z: float            # height of the eaves, or of the topmost rail
    rise: float         # of the roof over them, or from rail to rail
    foot: float = 0.0   # what is under it: a tank on legs, a sign


class Tree(NamedTuple):
    kind: str           # tree (round) or fir (a cone)
    p: float
    s: float
    r: float
    h: float


# --- The original -------------------------------------------------------------

def turned(p0, p1, s0, s1, view: int):
    """The plan of a box, `(east0, east1, south0, south1)` in `view`:
    each layout stands a quarter anticlockwise from the one before."""
    for _ in range(view):
        p0, p1, s0, s1 = s0, s1, -p1, -p0
    return p0, p1, s0, s1


class Target:
    """Pixels of some views of a building in one row, at half size."""

    def __init__(self, cells: dict[int, tuple[np.ndarray, int]]):
        self.views = list(cells)
        self.shapes, self.parts, self.tops = [], [], []
        rows = []
        for i, (cell, middle) in enumerate(cells.values()):
            top = max(0, np.nonzero(cell[..., 3].any(1))[0][0] // 2 * 2 - 8)
            cell = cell[top:].astype(float)
            h = len(cell) // 2
            four = cell.reshape(h, 2, 64, 2, 4).transpose(0, 2, 1, 3, 4) \
                .reshape(-1, 4, 4)
            drawn = four[..., 3] > 0
            n = drawn.sum(1)
            rgb = (four[..., :3] * drawn[..., None]).sum(1) \
                / np.maximum(n, 1)[:, None]
            sy, sx = np.mgrid[0:h, 0:64].reshape(2, -1) * 2 + 1.0
            sx, sy = (sx - 64) / ACROSS, (sy + top - middle) / DOWN
            # A shadow on the climate's ground is black, every other pixel.
            solid = (n > 2) | (n == 2) & (rgb.sum(1) > 90)
            rows.append(((sx + sy) / 2, (sy - sx) / 2, rgb, solid,
                         np.full(len(sx), i)))
            start = self.parts[-1].stop if self.parts else 0
            self.tops.append((top - middle) / 2)
            self.parts.append(slice(start, start + len(sx)))
            self.shapes.append((h, 64))
        self.x, self.y, self.rgb, self.on, self.view = map(
            np.concatenate, zip(*rows))


    def window(self, i: int, box, height: float) -> np.ndarray:
        """The pixels of view `i` round a box, in rows."""
        h, w = self.shapes[i]
        x0, x1, y0, y1 = box
        left = max(0, int((x0 - y1) * ACROSS / 2) + w // 2 - 2)
        right = min(w, int((x1 - y0) * ACROSS / 2) + w // 2 + 3)
        rows = [v / 2 - self.tops[i] for v in
                ((x0 + y0) * DOWN - height * UP, (x1 + y1) * DOWN)]
        top, low = max(0, int(rows[0]) - 2), min(h, int(rows[1]) + 3)
        return (self.parts[i].start + np.arange(top, low)[:, None] * w
                + np.arange(left, max(left, right))).ravel()


def cells_of(path: str) -> dict[int, tuple[np.ndarray, int]]:
    """The layouts that show the building turned: all of two or four, and
    the first four of eight, the others being for corners.  A second one
    is not of use if it is the first one's mirror image."""
    out = {}
    for layout in range(8):
        try:
            im, (_, middle) = canvas(path, layout)
        except ValueError:
            break
        out[layout] = np.asarray(im)[:middle + 32, :128], middle
    if len(out) not in (2, 4, 8) or \
            len(out) < 8 and mirrored(out[0][0], out[1][0]):
        return {0: out[0]}
    return {i: out[i] for i in range(min(len(out), 4))}


def mirrored(a, b) -> bool:
    if a.shape != b.shape:
        return False
    off = np.abs(a.astype(int) - b[:, ::-1]).max(-1) > 40
    return off[(a[..., 3] > 0) | (b[:, ::-1, 3] > 0)].mean() < 0.25


# --- Drawing primitives -------------------------------------------------------

FACES = 5           # of a primitive: its top, the walls E and S, the slopes
E, S, EDGE = 1, 2, 3    # the third the edge of a flat roof
ROOF, WALL = (0, 3, 4), (1, 2)
RIM = 0.05          # how wide that edge is
RAIL = 0.45         # of a storey: the height of a balcony's rail and floor
PITCHED = "gable_p", "gable_s", "hip"
YARD = 0.25         # the least side of what is ground and not a building
LOWEST = 0.2        # building
RAISED = 60         # what a yard that is raised must explain over one that
                    # is not,
ALIKE = 25          # and a pitched roof whose slopes are alike over a flat one


def slopes(a: Solid, x0, x1, y0, y1, view: int, x, y):
    """`(z, faces up to the viewer)` along the rays at each roof slope."""
    along_x = (a.kind == "gable_p") != bool(view % 2)
    half_x, half_y = (x1 - x0) / 2, (y1 - y0) / 2
    x, y, top = x - (x0 + x1) / 2, y - (y0 + y1) / 2, a.z + a.rise
    if a.kind == "hip":
        dirs = [(x, min(half_x, half_y)), (y, min(half_x, half_y))]
    else:
        dirs = [(y, half_y)] if along_x else [(x, half_x)]
    for d, half in dirs:
        g = a.rise / half
        yield (top - g * d) / (1 + g * LEAN), True
        if abs(1 - g * LEAN) > 1e-6:
            yield (top + g * d) / (1 - g * LEAN), g * LEAN < 1


def cast(t: Target, a) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pixels that show `a` when nothing hides it, the height at
    which the ray of each meets it, and the face it meets."""
    out = []
    for i, view in enumerate(t.views):
        if isinstance(a, Tree):
            x, _, y, _ = turned(a.p, a.p, a.s, a.s, view)
            r = a.r * PIXELS_PER_UNIT / ACROSS / 2
            box = x - r, x + r, y - r, y + r
            at = t.window(i, box, a.h)
            near = x + y - t.x[at] - t.y[at]
            q = near * DOWN / (a.h * UP)        # 0 the foot, 1 the top
            half = np.sqrt(np.clip(1 - ((q - 0.57) / 0.43) ** 2, 0, None)) \
                if a.kind == "tree" else np.where(q > 0.1, (1 - q) / 0.9, 0)
            aside = np.abs(t.x[at] - t.y[at] - (x - y)) / 2
            hit = (half > 0) & (aside < half * r)
            out.append((at[hit], near[hit] / (2 * LEAN) + 0.05,
                        np.zeros(hit.sum(), int)))
            continue
        x0, x1, y0, y1 = box = turned(*a[1:5], view)
        at = t.window(i, box, top := a.z + a.rise * (a.kind in PITCHED))
        x, y = t.x[at], t.y[at]
        if a.kind == "round":
            # The ray crosses the drum from `mid - half` to `mid + half`.
            r = (x1 - x0) / 2
            x, y = x - (x0 + x1) / 2, y - (y0 + y1) / 2
            mid, half = -(x + y) / 2, 2 * r * r - (x - y) ** 2
            hit = half > 0
            mid, half = mid[hit], np.sqrt(half[hit]) / 2
            z = np.minimum((mid + half) / LEAN, a.z)
            seen = z >= np.maximum((mid - half) / LEAN, a.foot)
            out.append((at[hit][seen], z[seen],
                        np.where(z < a.z, E, 0)[seen]))
            continue
        if a.kind == "fence":
            z = np.where((x > x0) & (x < x1) & (y > y0) & (y < y1), 0.0, -1.0)
            face = np.zeros(len(x), int)
            for k, ahead, b0, b1, at_far in (
                    (E, x, y0, y1, (x1, x0)), (S, y, x0, x1, (y1, y0))):
                for far in at_far:
                    up = (far - ahead) / LEAN
                    b = (y if k == E else x) + LEAN * up
                    on = (up > z) & (up > 0) & (up < a.z) & (b > b0) & (b < b1)
                    z, face = np.where(on, up, z), np.where(on, k, face)
            out.append((at[z >= 0], z[z >= 0], face[z >= 0]))
            continue
        over = [np.full(len(x), top), (x1 - x) / LEAN,
                (y1 - y) / LEAN]
        under = np.maximum(np.maximum(x0 - x, y0 - y) / LEAN, 0)
        if a.kind in PITCHED:
            for z, up in slopes(a, x0, x1, y0, y1, view, x, y):
                if up:
                    over.append(z)
                else:
                    under = np.maximum(under, z)
        z, face = over[0], np.zeros(len(x), int)
        for k, other in enumerate(over[1:], 1):
            less = other < z
            z = np.where(less, other, z)
            face[less] = min(k, FACES - 1)
        if a.kind == "flat" and a.z > 0.16 and \
                min(x1 - x0, y1 - y0) > 4 * RIM:
            x, y = x + LEAN * z, y + LEAN * z
            face[(face == 0) & (np.min(
                [x - x0, x1 - x, y - y0, y1 - y], 0) < RIM)] = EDGE
        hit = z >= np.maximum(under, a.foot) - 1e-9
        if a.kind == "balcony":
            hit &= (face != 0) & (z > 0.8 * a.rise) \
                & ((a.z - z) % a.rise < RAIL * a.rise)
        out.append((at[hit], z[hit], face[hit]))
    return tuple(map(np.concatenate, zip(*out)))


def paint(k, rgb, primitives: int, views: int) -> np.ndarray:
    """The colour of each label `k`: its own brightness, in the hue its
    walls or its roof have over all views."""
    n = views * primitives * FACES
    total = np.stack([np.bincount(k, c, n) for c in rgb.T], 1)
    light = total.sum(1) / np.maximum(np.bincount(k, minlength=n), 1)
    by_face = total.reshape(views, primitives, FACES, 3).sum(0)
    hue = np.zeros(by_face.shape)
    for group in (ROOF, WALL):
        hue[:, group] = by_face[:, group].sum(1, keepdims=True)
    hue /= np.maximum(hue.sum(-1, keepdims=True), 1e-9)
    return light[:, None] * np.tile(hue.reshape(-1, 3), (views, 1))


def wrong(t: Target, labels: np.ndarray, primitives: int, at=slice(None)):
    """How wrong each pixel, or each of those `at`, is: 0 to 1, or
    `EXTRA`."""
    n = max(primitives, 1)
    on = t.on[at]
    both = (labels >= 0) & on
    k = (labels + t.view[at] * n * FACES)[both]
    rgb = t.rgb[at][both]
    # The colour of most of a face, not the mean of it and its windows.
    off = np.abs(rgb - paint(k, rgb, n, len(t.views))[k]).sum(1)
    near = off < FAR
    off = np.abs(rgb - paint(k[near], rgb[near], n, len(t.views))[k]).sum(1)
    out = np.zeros(len(labels))
    out[both] = np.minimum(off / FAR, 1)
    out[on & (labels < 0)] = 1
    out[(labels >= 0) & ~on] = EXTRA
    return out


def green(rgb) -> bool:
    return rgb[1] > rgb[0] and leafy(rgb)


def doubt(a, face, rgb) -> float:
    """What it costs to take the pixels `rgb` for `a`: trees are green
    or purple, what is green all over has no pitched roof, and a wall that
    is green or painted like the roof is more often a hedge or a roof slope."""
    if isinstance(a, Tree):
        if not len(rgb):
            return np.inf
        r, g, b = c = np.median(rgb, 0)
        purple = r > 1.5 * g and b > max(1.2 * g, r / 2)
        return 0.0 if leafy(c) or purple else np.inf
    walls = np.isin(face, WALL)
    if not walls.any():
        return 0.0
    wall = rgb[walls].mean(0)
    alike = green(wall)
    if not walls.all():
        top = rgb[~walls].mean(0)
        if a.kind in PITCHED and alike and green(top):
            return np.inf
        if np.ptp(wall) > 0.25 * wall.max():
            alike |= np.abs(wall / max(wall.sum(), 1)
                            - top / max(top.sum(), 1)).sum() < 0.08
    if a.z <= 0.15:
        return 0.0
    return UNLIKELY * walls.sum() * bool(alike)


class Scene:
    """Primitives, the later ones hidden by the earlier where they meet."""

    def __init__(self, t: Target, penalty: float):
        self.penalty = penalty
        self.t, self.solids, self.rays, self.prices = t, [], [], []

    def labels(self, skip: int | None = None):
        """`(z, label)` of what each pixel shows, -1 for nothing."""
        z = np.full(len(self.t.x), -0.5)
        label = np.full(len(self.t.x), -1)
        rays = [r for i, r in enumerate(self.rays) if i != skip]
        for i, (at, zs, face) in enumerate(rays):
            near = zs > z[at] + 1e-6
            z[at[near]] = zs[near]
            label[at[near]] = i * FACES + face[near]
        return z, label

    def errors(self, skip: int | None = None) -> np.ndarray:
        return wrong(self.t, self.labels(skip)[1],
                     len(self.solids) - (skip is not None))

    def cost(self, skip: int | None = None) -> float:
        return self.errors(skip).sum() + sum(
            c for i, c in enumerate(self.prices) if i != skip)

    def trial(self, skip: int | None = None):
        """The cost with one more primitive, or another one for `skip`,
        the colours of what it does not hide left as they are."""
        t = self.t
        z, _ = self.labels(skip)
        errors, rest = self.errors(skip), self.cost(skip)

        def cost(a) -> float:
            at, zs, face = cast(t, a)
            near = zs > z[at] + 1e-6
            seen, face = at[near], face[near]
            return rest + self.price(a, seen, face) - errors[seen].sum() \
                + wrong(t, face, 1, seen).sum()
        return cost

    def price(self, a, seen, face) -> float:
        """What a primitive must explain to be worth it; a pitched roof
        counts too."""
        on = self.t.on[seen]
        return doubt(a, face[on], self.t.rgb[seen][on]) \
            + self.penalty * len(self.t.views) * (
                1.5 if a.kind in PITCHED else 1)

    def put(self, a, at: int | None = None) -> None:
        """Add `a`, or have it in place of number `at`."""
        z, _ = self.labels(at)
        ray = cast(self.t, a)
        near = ray[1] > z[ray[0]] + 1e-6
        price = self.price(a, ray[0][near], ray[2][near])
        if at is None:
            at = len(self.solids)
        self.solids[at:at + 1] = [a]
        self.rays[at:at + 1] = [ray]
        self.prices[at:at + 1] = [price]

    def drop(self, i: int) -> None:
        del self.solids[i], self.rays[i], self.prices[i]


# --- Search -------------------------------------------------------------------

ROOFS = ("flat", "round", *PITCHED)
THIN = 0.03         # the least side of a block


def span(a: Solid) -> float:
    """What the roof spans, the ridge in its middle."""
    p, s = a.p1 - a.p0, a.s1 - a.s0
    return {"gable_p": s, "gable_s": p}.get(a.kind, min(p, s))


def allowed(a) -> bool:
    edge = 0.5 + 1e-6
    if isinstance(a, Tree):
        return max(abs(a.p), abs(a.s)) <= edge and 0.04 < a.r < 0.35 \
            and 2 * a.r < a.h < 1
    return min(a.p0, a.s0) >= -edge and max(a.p1, a.s1) <= edge \
        and min(a.p1 - a.p0, a.s1 - a.s0) >= THIN and a.z >= 0 \
        and roofed(a)


def roofed(a: Solid) -> bool:
    if a.kind == "round":
        return a.z > 0.1 and abs(a.p1 - a.p0 - a.s1 + a.s0) < 1e-6
    if a.kind == "fence":
        return 0.04 < a.z < LOWEST and \
            min(a.p1 - a.p0, a.s1 - a.s0) > YARD
    if a.kind == "balcony":
        return a.z > a.rise > 0.12
    return a.kind == "flat" or \
        a.z > 0.1 and 0.2 * span(a) <= a.rise <= 0.7 * span(a)


def squared(a: Solid) -> Solid:
    if a.kind != "round":
        return a
    p, s = (a.p0 + a.p1) / 2, (a.s0 + a.s1) / 2
    r = min(a.p1 - a.p0, a.s1 - a.s0) / 2
    return a._replace(p0=p - r, p1=p + r, s0=s - r, s1=s + r)


def neighbours(a, h: float):
    """`a` with a side or the whole of it moved by `h`, or another roof."""
    def moved(**by):
        return a._replace(**{k: getattr(a, k) + v for k, v in by.items()})
    for d in (h, -h):
        if isinstance(a, Tree):
            yield from (moved(p=d), moved(s=d), moved(r=d), moved(h=d))
            continue
        yield from (moved(p0=d), moved(p1=d), moved(s0=d), moved(s1=d),
                    moved(z=d), moved(p0=d, p1=d), moved(s0=d, s1=d),
                    moved(p0=-d, p1=d, s0=-d, s1=d))
        # Towards the viewer: the same outline.
        n = d * LEAN
        yield moved(p0=n, p1=n, s0=n, s1=n, z=d)
        if a.rise:
            yield from (moved(rise=d), moved(z=-d, rise=d))
    if isinstance(a, Tree):
        yield a._replace(kind="fir" if a.kind == "tree" else "tree")
    else:
        for kind in ROOFS:
            if kind != a.kind:
                b = squared(a._replace(kind=kind))
                yield b._replace(rise=0.0 if kind in ("flat", "round") else
                                 min(max(
                                     a.rise, 0.2 * span(b)), 0.7 * span(b)))


def refine(cost, a, step: float, ok=allowed):
    best = cost(a)
    while step > 0.01:
        moved = True
        while moved:
            moved = False
            for b in neighbours(a, step):
                if ok(b) and (c := cost(b)) < best - 1e-9:
                    a, best, moved = b, c, True
        step /= 2
    return best, a


def propose(rng, t: Target, errors):
    """A random primitive over a pixel that is wrong."""
    while True:
        i = rng.choice(len(errors), p=errors / errors.sum())
        x, y, kind = t.x[i], t.y[i], rng.random()
        if kind < 0.2:
            r = rng.uniform(0.05, 0.3)
            h = r * rng.uniform(2.2, 5)
            z = h * rng.uniform(0.3, 0.9)
        elif kind < 0.45:
            z = 0.0
        else:
            z = rng.uniform() ** 2 * max(0.05, (0.5 - max(x, y)) / LEAN)
        x, y = x + LEAN * z, y + LEAN * z
        p, _, s, _ = turned(x, x, y, y, -t.views[t.view[i]] % 4)
        if kind < 0.2:
            a = Tree("fir" if kind < 0.05 else "tree", p, s, r, h)
        else:
            left, right, back, front = rng.uniform(0.03, 1, 4) ** 1.5
            roof = ROOFS[rng.integers(len(ROOFS))] if z > 0.12 else "flat"
            a = Solid(roof, max(p - left, -0.5), min(p + right, 0.5),
                      max(s - back, -0.5), min(s + front, 0.5), z, 0.0)
            if roof == "round":
                a = squared(a)
            elif roof != "flat":
                a = a._replace(rise=rng.uniform(0.2, 0.6) * span(a))
        if allowed(a):
            return a


def best_of(scene: Scene, some, step: float, ok=allowed):
    """`(cost, primitive)`: the best to add, from the six best of
    `some`."""
    cost = scene.trial()
    some = sorted(((cost(a), a) for a in some), key=lambda c: c[0])
    return min((refine(cost, a, step, ok) for _, a in some[:6]),
               key=lambda c: c[0], default=(np.inf, None))


def polish(scene: Scene) -> None:
    for i, a in enumerate(scene.solids):
        scene.put(refine(scene.trial(i), a, 0.03)[1], i)


def yards(scene: Scene) -> None:
    """A low slab is most often a yard, at the height of the ground and with
    a fence round it if its sides have another colour."""
    for i, a in enumerate(scene.solids):
        if not (isinstance(a, Solid) and a.kind in ("flat", "fence")
                and 0 < a.z < LOWEST
                and min(a.p1 - a.p0, a.s1 - a.s0) > YARD):
            continue
        cost = scene.trial(i)
        flat = a._replace(kind="flat")
        some = [refine(cost, b, 0.03, lambda c, b=b: allowed(c)
                       and c[0] == b.kind and (b.z > 0 or c.z == 0))
                for b in (flat._replace(z=0.0), a._replace(kind="fence"))
                if allowed(b)]
        some.append((cost(flat) + RAISED * len(scene.t.views), flat))
        _, new = min(some, key=lambda c: c[0])
        scene.put(new, i)
        if new.kind == "fence" and not fenced(scene, i):
            scene.put(new._replace(kind="flat", z=0.0), i)


def fenced(scene: Scene, i: int) -> bool:
    """Whether the fence `i` has another colour than its ground."""
    t = scene.t
    _, labels = scene.labels()
    colours = [np.median(t.rgb[m], 0) / light(face) for face in (0, E, S)
               if (m := (labels == i * FACES + face) & t.on).sum() > 12]
    return len(colours) < 2 or min(
        np.abs(c - colours[0]).sum() for c in colours[1:]) > 75


def flat_roofs(scene: Scene) -> None:
    """The light falls on one slope of a hip more than on the other; where
    it does not the roof is likely flat."""
    _, labels = scene.labels()
    for i, a in enumerate(scene.solids):
        if a[0] != "hip":
            continue
        slopes = [scene.t.rgb[(labels == i * FACES + k) & scene.t.on].sum(1)
                  for k in (3, 4)]
        if min(map(len, slopes)) < 25:
            continue
        ratio = np.median(slopes[1]) / max(np.median(slopes[0]), 1)
        if not 0.92 < ratio < 1.08:
            continue
        cost = scene.trial(i)
        new = min((refine(cost, a._replace(kind="flat", rise=0.0,
                                           z=a.z + k * a.rise), 0.06,
                          lambda c: allowed(c) and c[0] == "flat")
                   for k in (0.0, 0.5)), key=lambda c: c[0])
        if new[0] < cost(a) + ALIKE * len(scene.t.views):
            scene.put(new[1], i)


def chimneys(scene: Scene, rng) -> None:
    """What is still wrong on the roofs: up to two small boxes that stand
    on them."""
    t = scene.t
    houses = {i: a for i, a in enumerate(scene.solids)
              if isinstance(a, Solid) and a.z > 0.15}

    def stands(a) -> bool:
        return a.kind == "flat" and THIN <= a.p1 - a.p0 < 0.2 \
            and THIN <= a.s1 - a.s0 < 0.2 and any(
                h.p0 + 0.02 < a.p0 and a.p1 < h.p1 - 0.02 and a.z > h.z
                and h.s0 + 0.02 < a.s0 and a.s1 < h.s1 - 0.02
                for h in houses.values())
    scene.penalty = SMALL
    for _ in range(2):
        z, label = scene.labels()
        errors = scene.errors() * (np.isin(label // FACES, list(houses))
                                   & np.isin(label % FACES, ROOF))
        if errors.sum() < SMALL:
            return
        some = []
        for i in rng.choice(len(z), 200, p=errors / errors.sum()):
            x, y = t.x[i] + LEAN * z[i], t.y[i] + LEAN * z[i]
            p, _, s, _ = turned(x, x, y, y, -t.views[t.view[i]] % 4)
            w = rng.uniform(0.02, 0.06)
            some.append(Solid("flat", p - w, p + w, s - w, s + w,
                              z[i] + rng.uniform(0.04, 0.2), 0.0))
        cost, a = best_of(scene, filter(stands, some), 0.03, stands)
        if cost >= scene.cost():
            return
        scene.put(a)


def fit(t: Target, seed: int) -> Scene:
    rng = np.random.default_rng(seed)
    scene = Scene(t, PENALTIES[seed])
    while len(scene.solids) < MOST:
        errors = scene.errors() + 1e-3
        cost, a = best_of(scene, [propose(rng, t, errors)
                                  for _ in range(350)], 0.125)
        if cost >= scene.cost():
            break
        scene.put(a)
        if len(scene.solids) % 3 == 0:
            polish(scene)
    for i in reversed(range(len(scene.solids))):
        if scene.cost(i) < scene.cost():
            scene.drop(i)
    polish(scene)
    settle(scene)
    chimneys(scene, rng)
    return scene


def settle(scene: Scene) -> None:
    """What people build rather than what fits a little closer."""
    flat_roofs(scene)
    yards(scene)
    stacks(scene)


def stacks(scene: Scene) -> None:
    """What rises over all beside it to several times its width is a
    factory chimney or a mast, and round."""
    for i, a in enumerate(scene.solids):
        if a[0] != "flat":
            continue
        wide, long = sorted((a.p1 - a.p0, a.s1 - a.s0))
        p, s = (a.p0 + a.p1) / 2, (a.s0 + a.s1) / 2
        under = max((b.z for k, b in enumerate(scene.solids) if k != i
                     and isinstance(b, Solid) and b.p0 < p < b.p1
                     and b.s0 < s < b.s1 and b.z < a.z), default=0.0)
        if long < 0.2 and long < 1.6 * wide and a.z - under > 4 * wide:
            r = (wide + long) / 4
            scene.put(a._replace(kind="round", p0=p - r, p1=p + r,
                                 s0=s - r, s1=s + r), i)


# --- The spec -----------------------------------------------------------------

def light(view_face: int) -> float:
    """How bright the square camera's sun makes a face."""
    normal = {0: (0, 0, 1), E: (1, 0, 0), S: (0, -1, 0)}[view_face]
    return face_shade(normal, AMBIENT, SUN_DIR)


def spec_of(scene: Scene, cells, known=None, keep=None) -> dict:
    """What the solids of `scene` look like in `cells`.  `known` has the
    `openings` of the walls of `alike` buildings, by plan and side; `keep`
    gets all the walls, to find them."""
    t = scene.t
    _, labels = scene.labels()
    errors = scene.errors()
    tops, edges, walls, best = {}, {}, {}, {}
    for part, shape, view, (cell, _) in zip(t.parts, t.shapes, t.views,
                                            cells.values()):
        # At full size, for the windows.
        label = labels[part].reshape(shape).repeat(2, 0).repeat(2, 1)
        cell = cell[len(cell) - len(label):]
        sy, sx = np.mgrid[0:len(cell), 0:128]
        sx = (sx + 0.5 - 64) / ACROSS
        sy = (sy + 0.5 - (len(cell) - 32)) / DOWN
        x, y = (sx + sy) / 2, (sy - sx) / 2
        for i, a in enumerate(scene.solids):
            for face in range(FACES):
                m = (label == i * FACES + face) & (cell[..., 3] > 0)
                if m.sum() < 6:
                    continue
                rgb = cell[m][:, :3].astype(float)
                colour = main_colour(rgb)
                if isinstance(a, Tree) or face in ROOF:
                    (edges if a[0] == "flat" and face == EDGE else tops
                     ).setdefault(i, []).append((colour, light(0), m.sum()))
                    continue
                x0, x1, y0, y1 = turned(*a[1:5], view)
                z = ((x1 - x if face == E else y1 - y) / LEAN)[m]
                u = (y if face == E else x)[m] + LEAN * z
                lo, hi = (y0, y1) if face == E else (x0, x1)
                side = SIDES[(view + (3 if face == E else 0)) % 4]
                flat = z < a.z
                u = u - lo if face == S else hi - u     # from its left
                flat &= (u > 0) & (u < hi - lo)
                seen = walls.setdefault(i, {})
                # pak128 draws other windows on the darker side.
                size = flat.sum() * (1.5 if face == S else 1)
                if side not in seen or best[i, side][0] < size:
                    # The brightest of a drum is its lit part, on both halves.
                    best[i, side] = size, colour, light(
                        S if a.kind == "round" else face)
                    # In the light of the front, so that windows stand out
                    # as well on the darker side.
                    k = light(S) / light(face)
                    seen[side] = Wall(u[flat], z[flat], k * rgb[flat],
                                      k * colour, light(S))
    blocks, trees = [], []
    for i, a in enumerate(scene.solids):
        if i not in tops and i not in walls:
            continue
        top = tops.get(i)
        if isinstance(a, Tree):
            trees.append({"kind": a.kind, "at": [round(a.s, 3),
                                                 round(a.p, 3)],
                          "r": round(a.r, 3), "h": round(a.h, 3),
                          "colour": rgb_of(top)})
            continue
        # A wall with few windows shows its colour best.
        wall = [(*best[i, side][1:], (w.odd < 15).sum() ** 2 + 1)
                for side, w in walls.get(i, {}).items()]
        paint = rgb_of(top or edges.get(i) or wall)
        if a.kind == "flat" and a.z < 0.15 and green(paint) \
                and min(a.p1 - a.p0, a.s1 - a.s0) > 0.2:
            a = a._replace(z=0.0)       # a lawn, with a hedge at its edge
        block = {"plan": [round(v, 3) for v in (a.s0, a.s1, a.p0, a.p1)],
                 "z": round(a.z, 3), "top": paint}
        if a.kind != "flat":
            block |= {"roof": a.kind, "rise": round(a.rise, 3)}
        if a.foot:
            block["foot"] = round(a.foot, 3)
        if a.z > 0.02:
            block["wall"] = rgb_of(wall or top or edges[i])
        if i in edges and differ(rgb_of(edges[i]), paint, 45):
            block["parapet"] = rgb_of(edges[i])
        # Not on a hedge, a plinth, a chimney or a drum.
        if a.z > 0.16 and min(a.p1 - a.p0, a.s1 - a.s0) > 0.15 \
                and not hedge(block) \
                and a.kind not in ("round", "balcony", "fence"):
            # A side of which only a strip shows is not known.
            plan = tuple(block["plan"])
            if keep is not None:
                keep |= {(plan, k): w for k, w in walls.get(i, {}).items()}
                continue
            read = {k: (windows(w) if known is None else
                        repeated(w, known.get((plan, k), [])), w)
                    for k, w in walls.get(i, {}).items()
                    if (w.count > 0).sum() * BIN ** 2 > 0.12 * (a.z - a.foot)
                    * (a.p1 - a.p0 if k in "SN" else a.s1 - a.s0)}
            block["windows"] = unseen(
                {k: grids for k, (grids, _) in read.items()},
                dict(zip(SIDES, (a.p1 - a.p0, a.s1 - a.s0) * 2)))
            block["panels"] = {k: p for k, (grids, w) in read.items()
                               if (p := panels(w, grids))}
            block["seen"] = "".join(read)
        blocks.append(block)
    for b in blocks:
        borrowed(b, blocks)
    for b in blocks:
        b.pop("seen", None)
    return {"views": t.views, "unread": round(float(
        errors.sum() / t.on.sum()), 2), "blocks": blocks, "trees": trees}


def borrowed(block: dict, blocks: list) -> None:
    """Give a wing that shows no windows, on the sides that were not seen,
    those of the largest block with walls of the same colour."""
    if block.get("windows", True) or block["z"] - block.get("foot", 0) < 0.25:
        return
    like = [b for b in blocks if b.get("windows")
            and not differ(b["wall"], block["wall"], 60)]
    if not like:
        return
    like = max(like, key=lambda b: b["z"])
    long = [dict(zip(SIDES, (b["plan"][3] - b["plan"][2],
                             b["plan"][1] - b["plan"][0]) * 2))
            for b in (like, block)]
    for side, grids in like["windows"].items():
        if side in block["seen"]:
            continue
        grids = [stretched(g, long[0][side], long[1][side]) for g in grids]
        low, high = block.get("foot", 0), block["z"] - 0.02
        block["windows"][side] = [g | {"rows": rows} for g in grids if (
            rows := [r for r in g["rows"] if low < r[0] and r[1] < high])]


def solids_of(spec: dict) -> list:
    out = [Solid(b.get("roof", "flat"), *b["plan"][2:], *b["plan"][:2],
                 b["z"], b.get("rise", 0.0), b.get("foot", 0.0))
           for b in spec["blocks"]]
    return out + [Tree(t["kind"], *t["at"][::-1], t["r"], t["h"])
                  for t in spec["trees"]]


def read(solids: list, cells, known=None, keep=None) -> dict:
    """The spec of `solids`, painted as in `cells`."""
    scene = Scene(Target(cells), PENALTIES[0])
    for a in solids:
        scene.put(a)
    return spec_of(scene, cells, known, keep)


def walls_of(path: str, known: dict) -> dict:
    """The walls of a building of `known` solids by plan and side."""
    walls = {}
    read(solids_of(known), cells_of(path), keep=walls)
    return walls


def storeys_of(specs: dict, paths: dict, pool) -> dict[str, dict]:
    """The openings, by plan and side, of each building of a scene that has
    many of every plan."""
    alike = {}
    for name in paths:
        alike.setdefault(str([b["plan"] for b in specs[name]["blocks"]]),
                         []).append(name)
    out = {}
    for names in alike.values():
        some = {}
        for walls in pool.map(walls_of, map(paths.get, names),
                              map(specs.get, names)):
            for k, wall in walls.items():
                some.setdefault(k, []).append(wall)
        out |= dict.fromkeys(names, {k: openings(v)
                                     for k, v in some.items()})
    return out


def measure(path: str, known: dict | None = None,
            storeys: dict | None = None) -> dict:
    """The spec of a building; only its colours and windows, if the
    solids are `known`, and the windows after `storeys` if those are."""
    cells = cells_of(path)
    first = {0: cells[0]}
    if known:
        by = {k: known[k] for k in BY_HAND if k in known}
        return by | read(solids_of(known),
                         first if known["views"] == [0] else cells, storeys)
    # The first and the third view together show all sides.
    two = {v: cells[v] for v in ((0, 2) if len(cells) == 4 else cells)}
    best = max((read(fit(Target(two), seed).solids, cells)
                for seed in range(len(PENALTIES))),
               key=partial(likeness, path, cells))
    if len(cells) > 1:
        # Where another view spoils the first, it is not the same building.
        alone = read(fit(Target(first), 0).solids, first)
        if likeness(path, first, alone) > likeness(path, first, best) + 0.1:
            return alone
    return best


def likeness(path: str, views, spec: dict) -> float:
    """How close to the original in `views` the bake will be."""
    return np.mean([closeness(score(*pair(square_view(path, spec, v))))
                    for v in views])


def write(out: Path, specs: dict[str, dict]) -> None:
    lines = [f" {json.dumps(k)}: {json.dumps(v)}"
             for k, v in sorted(specs.items())]
    out.write_text("{\n" + ",\n".join(lines) + "\n}\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("family", help="a directory here with a scene.py")
    ap.add_argument("names", nargs="*", help="buildings, by default all")
    ap.add_argument("--paint", action="store_true",
                    help="keep all solids, read only colours and windows")
    ap.add_argument("-j", type=int, default=3)
    a = ap.parse_args()
    scene = importlib.import_module(f"cityhouses.{a.family}.scene")
    paths = {f["name"]: f"{dat.relative_to(REPO)}/{f['name']}"
             for dat, f in scene.buildings()}
    out = Path(scene.__file__).with_name("specs.json")
    specs = json.loads(out.read_text()) if out.exists() else {}
    names = a.names or list(paths)
    if unknown := set(names) - set(paths):
        ap.error(f"not in {a.family}: {', '.join(sorted(unknown))}")
    known = [specs.get(n) if a.paint or "solids" in specs.get(n, ())
             else None for n in names]
    with ProcessPoolExecutor(a.j) as pool:
        storeys = storeys_of(specs, paths, pool) \
            if a.paint and getattr(scene, "ALIKE", False) else {}
        for name, spec in zip(names, pool.map(
                measure, map(paths.get, names), known,
                map(storeys.get, names))):
            kept = {k: v for k, v in specs.get(name, {}).items()
                    if k in BY_HAND}
            specs[name] = kept | spec
            print(name, spec["unread"], len(spec["blocks"]),
                  len(spec["trees"]), flush=True)
    specs = {k: v for k, v in specs.items() if k in paths}
    write(out, specs)


if __name__ == "__main__":
    main()
