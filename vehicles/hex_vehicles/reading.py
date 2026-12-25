"""What `measure.py` and `measure_plane.py` read the old sheets with: their
cells, colours by family, the bands of paint in rows of pixels, and the
choice of the best of a few specs."""
from __future__ import annotations

from functools import lru_cache
from operator import add

import numpy as np

from tools.threed.old_sheets import Directory
from tools.threed.render import ELEV, PIXELS_PER_UNIT
from tools.threed.special_colours import PLAYER, SPECIAL
from tools.threed.sprite_diff import overlaid
from tools.threed.sprite_kit import CELLS
from tools.threed.square_diff import closeness, score

from .scene import FAMILIES


# --- The sheets -----------------------------------------------------------------

class Sheets(Directory):
    """The vehicles of a directory of `FAMILIES` and how its cells are
    measured."""

    def __init__(self, rev: str, family: str):
        super().__init__(family, FAMILIES[family], rev)
        self.family = family
        self.road = "road" in family or family == "citycars"
        camera, _ = CELLS[self.cell]
        self.cx, self.cy = camera.cx, camera.cy
        self.unit = float(PIXELS_PER_UNIT)
        self.side = float(self.unit * np.cos(ELEV))    # a unit of height
        self.roof = float(self.unit * np.sin(ELEV))    # a unit of depth

    def objects(self):
        """The keys of each object that has direction images."""
        return (keys for keys in super().objects()
                if "emptyimage[s]" in keys or "image[s]" in keys)


# --- Colours --------------------------------------------------------------------

def family_of(rgb) -> tuple | None:
    """What a special colour is one of: a player ramp or itself."""
    return _family(tuple(rgb))


@lru_cache(None)
def _family(rgb):
    rgb = tuple(int(c) for c in rgb)
    for i, ramp in enumerate(PLAYER):
        if rgb in ramp:
            return ("player", i)
    return ("lamp", rgb) if rgb in SPECIAL else None


def clusters(pixels):
    """Label the colours of `pixels` (None a gap), like with like:
    `(labels, colours)`, the most common first."""
    groups, labels = [], []
    for p in pixels:
        p = p and tuple(map(float, p))  # not of numpy's, which are slow
        fam = None if p is None else family_of(p)
        for i, g in enumerate(groups):
            if p is None or g["gap"]:
                same = p is None and g["gap"]
            elif fam or g["fam"]:
                same = fam == g["fam"]
            else:
                n = len(g["px"])
                same = sum(abs(t / n - v) for t, v in zip(g["sum"], p)) < 60
            if same:
                break
        else:
            groups.append({"gap": p is None, "fam": fam, "px": [],
                           "sum": (0.0, 0.0, 0.0)})
            i = len(groups) - 1
        groups[i]["px"].append(p)
        if p is not None:
            groups[i]["sum"] = tuple(map(add, groups[i]["sum"], p))
        labels.append(i)
    order = sorted(range(len(groups)), key=lambda i: -len(groups[i]["px"]))
    rank = {g: r for r, g in enumerate(order)}
    return (np.array([rank[l] for l in labels]),
            [colour_of(groups[i]) for i in order])


def colour_of(group):
    if group["gap"]:
        return None
    if group["fam"] and group["fam"][0] == "player":
        ramp = PLAYER[group["fam"][1]]
        at = np.mean([ramp.index(tuple(int(c) for c in p))
                      for p in group["px"]])
        return list(ramp[int(round(at))])
    return [int(round(t / len(group["px"]))) for t in group["sum"]]


def alike(a, b, tol=45) -> bool:
    if a is None or b is None:
        return a is b
    fa, fb = family_of(a), family_of(b)
    return fa == fb if fa or fb else sum(abs(x - y) for x, y in zip(a, b)) < tol


def chosen(px):
    """The most common paint of the pixels, where no shadow lies on it,
    the lights left out."""
    px = [p for p in px if (family_of(p) or " ")[0] != "lamp"] or px
    labels, _ = clusters(px)
    own = sorted((p for p, k in zip(px, labels) if k == 0), key=sum)
    return tuple(int(v) for v in own[int(0.7 * len(own))])


# --- Bands ----------------------------------------------------------------------

COLOURS = 5             # of a band: the paint, windows, doors, a sign
GAP_ERROR = 120.0       # error of a pixel where one of two is a gap
OWNER_ERROR = 60.0      # one is a player's colour, the other not
BAND_COST = 5.0         # error a pixel a further band has to save


def band_of(rows):
    """The band that fits the pixel `rows` best, `(error, colour,
    stretches)`: each column gets one of a few colours, and those not in
    the most common one are the stretches, `[from, to, colour]`."""
    n = len(rows[0])
    columns = []
    for x in range(n):
        col = [r[x] for r in rows if r[x] is not None]
        if 2 * len(col) <= len(rows):
            columns.append(None)
        elif any(family_of(p) for p in col):
            _, colours = clusters(col)
            columns.append(tuple(colours[0]))
        else:
            columns.append(tuple(sum(map(float, c)) / len(col)
                                 for c in zip(*col)))
    labels, colours = clusters(columns)
    share = np.bincount(labels, minlength=len(colours)) / n
    colours = [c for c, f in zip(colours, share) if f >= 0.05][:COLOURS] \
        or colours[:1]
    own = [min(range(len(colours)), key=lambda i: error(c, colours[i]))
           for c in columns]
    runs, start = [], 0
    for x in range(1, n + 1):
        if x == n or own[x] != own[start]:
            if own[start]:
                runs.append([round(start / n, 2), round(x / n, 2),
                             colours[own[start]]])
            start = x
    err = sum(error(r[x], colours[own[x]]) for r in rows for x in range(n))
    return err, colours[0], runs


def error(a, b) -> float:
    if a is None or b is None:
        return 0.0 if a is b else GAP_ERROR
    miss = OWNER_ERROR if owners(a) != owners(b) else 0.0
    (x, y, z), (u, v, w) = a, b
    return miss + (abs(x - u) + abs(y - v) + abs(z - w)) / 3


@lru_cache(None)
def _owners(rgb):
    family = family_of(rgb)
    return family if family and family[0] == "player" else None


def owners(rgb):
    """The player ramp a colour is of, or None."""
    return _owners(tuple(rgb))


def bands(rows, unit, most):
    """The pixel `rows`, `unit` of them to a world unit, as up to `most`
    bands `[from, to, colour, stretches]`, the split with the
    least error."""
    n = len(rows)
    rows = [[p and tuple(map(float, p)) for p in row] for row in rows]
    fits = {(a, b): band_of(rows[a:b])
            for a in range(n) for b in range(a + 1, n + 1)}
    cost = BAND_COST * len(rows[0])
    best = {(0, 0): (0.0, [])}
    for k in range(1, most + 1):
        for b in range(1, n + 1):
            options = [(best[k - 1, a][0] + fits[a, b][0] + cost,
                        best[k - 1, a][1] + [(a, b)])
                       for a in range(b) if (k - 1, a) in best]
            if options:
                best[k, b] = min(options)
    _, cuts = min(best[k, n] for k in range(1, most + 1) if (k, n) in best)
    return [[round(a / unit, 3), round(b / unit, 3), *fits[a, b][1:]]
            for a, b in cuts]


# --- Fitting --------------------------------------------------------------------

def fit(build, views, spec) -> float:
    """How well the model of `spec` lies over all the views."""
    body = build(spec)
    return np.mean([closeness(score(*overlaid(ref, body, h)))
                    for h, ref in views.items()])


GAIN = 0.002


def fitted(build, views, spec, options):
    """`spec` with the choice of each of `options`, functions of the spec
    that list what it may be instead, whose model lies the best over all
    the views; `(option, gain)` for one that has to gain more than most."""
    best = fit(build, views, spec)
    for option in options:
        option, gain = option if isinstance(option, tuple) else (option, GAIN)
        for other in option(spec):
            if (got := fit(build, views, other)) > best + gain:
                spec, best = other, got
    return spec


def tried(key: str, *choices):
    """The option of `fitted` to have any of `choices` in the place of the
    last numbers of `spec[key]`."""
    def option(spec):
        for choice in choices:
            yield {**spec, key: choice if not isinstance(choice, tuple)
                   else [*spec[key][:len(spec[key]) - len(choice)], *choice]}
    return option
