"""Measure the parameters of the hex vehicles from their pak128 sheets.

    python3 -m vehicles.hex_vehicles.measure [--rev REV] [FAMILY|NAME ...]

Writes one `specs/<family>.json` per directory in `FAMILIES`, except of the
vehicles written by hand (`WRITTEN`), or into them only those named, from the
sheets of the commit `REV`, the last one that has them; the bake
(`scene.py`) reads only those files, never the sheets.

The shape is a row of sections.  A vehicle whose nose or bonnet they cut
into scattered steps is written instead (`scene.Table`).

Four of the eight pak128 views show all that is measured, since a vehicle
seen from straight ahead or straight aside is an elevation of itself:
the camera (`render.SQUARE_VIEW`) draws a height `z` 78.8 px a unit above
the ground, then the roof 44.6 px a unit deep on top of it.

- `sw`, heading left: the left side and, above it, the roof.
- `ne`, heading right: the paint of the other side.
- `se` and `nw`, heading down and up: the width, the front and the back,
  how round they are, and whether a post stands in the middle of the roof
  or one on either side.

What comes out is a `body`: the vehicle cut along its length into
sections, each a height at either end and the colours of its side and
roof as horizontal bands, a band having a colour and the stretches where
it has another one, such as windows or doors.  A colour of None is
a gap one sees through, between wheels.  A section says how its right
side differs from the left (`right`) and how its end walls are painted
where they show (`front`, `back`), and what share of the width it takes
(`wide`), from a height `step` up.  The whole has the drawn-in ends of
its plan (`ends`), the `bevel` of its roof edge, the wheels of a road
vehicle and its `lamps`, exact special colours.  Thin things over the
roof (`posts`: funnels, masts, trolley poles; `arms`: pantographs) are
told from it by a morphological opening.  `light` is how bright its
flanks and its ends are in the shade and in the sun (`daylight`), as each
author lit a vehicle in a light of their own.

What carries goods is read once more for its shape (`goods.py`): the
sections of an open body have a floor `bed` lower than their boards, a
tank's are `round`.
What stands over a ship is its `rig` (`rigging`).

What no single view shows, such as the roundness of an end, the deck of
a ship among its houses or the row where a wall ends and the roof
begins, is `fitted`: of a few values the one whose model overlays all
the drawn views best.  The measures of ships and aircraft are then
`nudged`, a small step at a time, as long as that helps.

An aircraft has a spec of its own (`measure_plane.py`), and sailing ships
are rigged by hand (`sail.py`).

Lengths are in world units of the square camera, a tile's edge; the
position along the vehicle is counted forwards from the point the engine
moves (`documentation/moving-object-art.md` in the engine).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product, repeat
from pathlib import Path

import numpy as np

from tools.threed.old_sheets import REPO, REV
from tools.threed.render import ELEV
from tools.threed.special_colours import (
    LAMP_BLUE, LAMP_GREEN, LAMP_PURPLE, LAMP_RED, LAMP_WHITE,
    LAMP_YELLOW, lit)
from tools.threed.sprite_diff import drawn_views
from tools.threed.sprite_kit import Body

from . import named
from .body import COLLECTOR, abreast
from .goods import DUMPED, HOLDS, level, refined, with_hold
from .measure_plane import measure_plane
from .reading import (
    FINE, Laid, Sheets, alike, bands, chosen, clusters, fit, fitted, nudged,
    overlaid, preferred, tried,
)
from .loads import churned, freights
from .scene import FAMILIES, TABLES, group, model
from .sail import SHIPS
from .ship import (
    BOWS, STERNS, bare, beam, housed, is_house, roof_of,
)

SPECS = Path(__file__).resolve().parent / "specs"


# --- The body -------------------------------------------------------------------

def opened(mask, h, w):
    """Morphological opening of `mask` by an `h` x `w` box."""
    def slide(m, op, back):
        out = m.copy()
        for axis, n in ((0, h), (1, w)):
            parts = [np.roll(out, (-k if not back else k), axis)
                     for k in range(n)]
            out = op.reduce(parts)
        return out
    return slide(slide(mask, np.logical_and, False), np.logical_or, True)


def width_of(drawn, unit) -> float:
    rows = drawn.sum(1)
    return float(np.percentile(rows[rows > 0], 75)) / unit


def between(drawn, wide):
    """A view along a road vehicle without the mirrors on either side of
    the `wide` columns in its middle."""
    xs = np.nonzero(drawn.any(0))[0]
    if not len(xs):
        return drawn
    out = max(round((xs[-1] + 1 - xs[0] - wide) / 2), 0)
    drawn = drawn.copy()
    drawn[:, :xs[0] + out] = drawn[:, xs[-1] + 1 - out:] = False
    return drawn


def sections(top, rgb, drawn, max_n=6, slopes=1, colours=1.0):
    """Cut the columns of a side view where its outline or its colours
    change: the split into at most `max_n` runs of columns with the least
    error, a run's outline a line, or level with `slopes` 0, its colours
    their mean, counted `colours` times."""
    n = len(top)
    ys = np.linspace(0, 1, 10)
    feat = []
    bottom = np.where(drawn.any(1))[0][-1]
    for x in range(n):
        col = [rgb[int(round(bottom - y * (bottom - top[x]))), x] for y in ys]
        feat.append(np.concatenate(col))
    feat = np.array(feat, float)
    # windows and wheels repeat within a section, so blur them out
    k = 3
    pad = np.pad(feat, ((k, k), (0, 0)), "edge")
    feat = np.mean([pad[i:i + n] for i in range(2 * k + 1)], 0)
    t = np.asarray(top, float)
    cost = np.full((n + 1, n + 1), np.inf)
    for a in range(n):
        for b in range(a + 3, n + 1):
            x = np.arange(a, b)
            fit = np.polyfit(x, t[a:b], slopes)
            err = ((np.polyval(fit, x) - t[a:b]) ** 2).sum() * 6
            err += colours * ((feat[a:b] - feat[a:b].mean(0)) ** 2).sum() \
                / 9000
            cost[a, b] = err + 28
    best = [(0.0, [])] + [(np.inf, [])] * n
    for b in range(3, n + 1):
        for a in range(0, b - 2):
            c = best[a][0] + cost[a, b]
            if c < best[b][0] and len(best[a][1]) < max_n:
                best[b] = (c, best[a][1] + [(a, b)])
    return best[n][1] or [(0, n)]


def coarse_sections(colours: float, top, rgb, drawn):
    """The same of a ship, level ones, at half the size: it is large, and
    its parts are not finer."""
    cuts = sections(top[::2] // 2, rgb[::2, ::2], drawn[::2, ::2], 10, 0,
                    colours)
    return [(2 * a, min(2 * b, len(top))) for a, b in cuts]


STAKE = 0.035           # a post thicker than this is none


def posts(thin, rgb, s_of, ground):
    """Connected thin parts over the roof, as `(s0, s1, rows from and to
    over the ground, lean, colour)`; `lean` is 1 where it rises forwards,
    -1 backwards."""
    todo = {(y, x) for y, x in zip(*np.nonzero(thin))}
    out = []
    while todo:
        stack, part = [todo.pop()], []
        while stack:
            y, x = stack.pop()
            part.append((y, x))
            # a pole of two pixels to a step skips a row
            for q in [(y + dy, x + dx) for dy in (-2, -1, 0, 1, 2)
                      for dx in (-1, 0, 1)]:
                if q in todo:
                    todo.remove(q)
                    stack.append(q)
        ys, xs = np.array(part).T
        h = ys.max() - ys.min() + 1
        if h < 3 or len(part) < 3:
            continue
        colours = [tuple(rgb[y, x]) for y, x in part]
        labels, cols = clusters(colours)
        many = np.bincount(labels)
        # a stake is as wide in the light as in the shade
        colour = max((c for c, n in zip(cols, many) if n == many[0]),
                     key=np.ptp)
        lean = 0
        if len(part) > 5 and xs.std() > 0:
            r = np.corrcoef(xs, -ys)[0, 1]
            lean = int(np.sign(r)) if abs(r) > 0.6 else 0
        out.append((round(s_of(xs.min()), 3), round(s_of(xs.max() + 1), 3),
                    int(ground - ys.max()), int(ground - ys.min() + 1),
                    lean, colour))
    return sorted(out)


RIG = 11                # px of a ship's sheet: what is narrower is rigging


def rigging(sheets: Sheets, ref: str, spec) -> list:
    """What stands over the houses of a ship, funnels, masts and cranes:
    pieces `[s, s, z, z, colour, base]` as wide and high as their patch of
    one colour in the side view, in the plane amidships; `base` is true of
    those that stand on the ship."""
    rgb, drawn = (a[:, ::-1] for a in sheets.view(ref))
    at = len(rgb) - sheets.cx
    thin = drawn & ~opened(drawn, 3, RIG)
    ground = np.nonzero(drawn.any(1))[0][-1] + 1
    first = np.where(drawn.any(0), drawn.argmax(0), len(rgb))
    solid = opened(drawn, 3, RIG)
    top = np.where(solid.any(0), solid.argmax(0), ground)
    out, open_ = [], []
    lift = spec["w"] / 2 * np.tan(ELEV)

    def close(piece):
        x0, x1, y0, y1, px = piece
        if (x1 - x0) * (y1 - y0) < 2:
            return
        base = any(y1 >= top[x] for x in range(x0, x1))
        z0, z1 = ((ground - y) / sheets.side - lift for y in (y1, y0))
        if z1 > spec["deck"] + 0.01:
            out.append([round((x0 - at) / sheets.unit, 3),
                        round((x1 - at) / sheets.unit, 3), round(float(z0), 3),
                        round(float(z1), 3), list(chosen(px)), base])
    for y in range(first.min(), ground + 1):
        runs, x = [], 0
        while y < ground and x < len(rgb):
            a = x
            while x < len(rgb) and thin[y, x] and y < top[x] \
                    and alike(rgb[y, x], rgb[y, a], 90):
                x += 1
            if x > a:
                runs.append((a, x))
            x = max(x, a + 1)
        still = []
        for a, b in runs:
            px = [tuple(rgb[y, x]) for x in range(a, b)]
            for piece in open_:
                if abs(piece[0] - a) + abs(piece[1] - b) < 2 \
                        and alike(chosen(piece[4]), chosen(px), 90):
                    open_.remove(piece)
                    piece[3], piece[4] = y + 1, piece[4] + px
                    still.append(piece)
                    break
            else:
                still.append([a, b, y, y + 1, px])
        for piece in open_:
            close(piece)
        open_ = still
    return held(out, 1.5 / sheets.unit)


def held(pieces, gap) -> list:
    """Those that stand on the ship, or on or by one another, and not the
    flag on a mast too thin to see."""
    up = [p for p in pieces if p[-1]]
    for p in up:            # grows as it goes
        up += [q for q in pieces if q not in up
               and q[0] < p[1] + gap and p[0] < q[1] + gap
               and q[2] < p[3] + gap and p[2] < q[3] + gap]
    return up


# How high and long a part is at least that belongs to the body, in px.  The
# drawbar of a trailer is lower than the first of `HITCHED` leaves in.
BODY, HITCHED = (2, 5), (5, 5)


class Side:
    """A view of one side with the front turned to the right, so that
    columns count forwards: what it draws, the columns `x0` to `x1` of
    the body, its top in each, and the row of the ground."""

    def __init__(self, sheets: Sheets, ref: str, left: bool, least=BODY):
        self.sheets = sheets
        self.rgb, self.drawn = sheets.view(ref)
        at = sheets.cx
        if left:
            self.rgb, self.drawn = self.rgb[:, ::-1], self.drawn[:, ::-1]
            at = len(self.rgb) - at
        self.s_of = lambda x: (x - at) / sheets.unit
        if not self.drawn.any():
            return
        self.body = opened(self.drawn, *(
            (3, RIG) if sheets.family.startswith("vehicles/ships")
            else least))
        solid = self.body.any(0)
        if solid.sum() < 6:
            self.body, solid = self.drawn, self.drawn.any(0)
        self.x0, last = np.nonzero(solid)[0][[0, -1]]
        self.x1 = last + 1
        self.ground = np.nonzero(self.drawn.any(1))[0][-1]
        low = np.nonzero(self.body.any(1))[0][-1]
        if self.ground - low > 3:
            self.ground = low
        # a drawbar is thinner than the opening keeps
        self.top = np.array([self.first(x) for x in range(self.x0, self.x1)])

    def gap(self, end: int) -> int:
        """How many rows over the ground the underside of the back (0) or
        of the front (1) hangs."""
        xs = range(self.x0, self.x0 + 2) if end == 0 \
            else range(self.x1 - 2, self.x1)
        low = max(np.nonzero(self.body[:, x])[0].max(initial=0) for x in xs)
        return int(min(max(self.ground - low, 0), 6))

    def first(self, x: int) -> int:
        for mask in (self.body, self.drawn):
            on = np.nonzero(mask[:self.ground + 1, x])[0]
            if len(on):
                return on[0]
        return self.ground

    def rows(self, a: int, b: int, roof_px: float):
        """The pixels of the columns `a` to `b` of the body from the
        ground up, and how many of the rows are the wall's.  Under a
        sloping outline the roof's rows follow it, and a column of the
        wall that ends early goes on with its last pixel."""
        rise = max(int(round(self.ground + 1 - np.median(self.top[a:b]))), 1)
        wall = min(max(int(round(rise - roof_px)), 1), rise)
        rows = []
        for k in range(rise):
            row = []
            for x in range(a, b):
                own = self.ground + 1 - self.top[x]
                j = max(min(k, own - (rise - wall) - 1), 0) if k < wall \
                    else max(own - (rise - k), 0)
                y, x = self.ground - j, self.x0 + x
                row.append(tuple(self.rgb[y, x]) if self.drawn[y, x]
                           else None)
            rows.append(row)
        return rows, wall


def corner(drawn, unit: float, roof: float) -> list[float]:
    """How far the corners of the end that a view along the vehicle shows
    are cut off, `[across, along]`: the ground line of a square end is
    level, that of a round one rises to the sides."""
    drawn = opened(drawn, 2, 4)     # without the poles over the back
    cols = np.nonzero(drawn.any(0))[0]
    if len(cols) < 6:
        return [0.0, 0.0]
    low = np.array([np.nonzero(drawn[:, x])[0].max(initial=0)
                    for x in range(cols[0], cols[-1] + 1)])
    rise = low.max() - low
    n = len(rise) // 2
    rise = (rise[:n] + rise[::-1][:n]) / 2      # from the side to the middle
    # wheels hang below the bumper between them, so the middle may rise
    across = next((i for i, r in enumerate(rise) if r < 1), 0)
    if not 0 < across <= n * 0.8:
        return [0.0, 0.0]
    along = min(2 * rise[:across].mean(), 5.0 * across)
    return [round(across / unit, 3), round(along / roof, 3)]


SEAMS = 0, 1, 2, -1     # rows by which the top of a wall may be drawn higher


def painted(sheets: Sheets, views, width, by: int) -> dict | None:
    """The bands of a section, `side`, `right` where it differs, and
    `roof`, from its `Side.rows` in `views`, the roof also in two `halves`,
    each from the side where it is near.  The wall takes `by` rows from
    the roof, for pak128 did not draw the edge between them where the
    width puts it."""
    out = {}
    for key, (rows, wall) in views.items():
        at, roof = wall + by, len(rows) - wall
        if by and (at < 2 or roof - by < 2):
            return None
        seen = bands(rows[:at], sheets.side * at / wall, 8)
        if key == "side":
            out["side"] = seen
            out["roof"] = bands(rows[at:], sheets.roof * (roof - by) / roof,
                                5) if roof else \
                [[0, round(width, 3), seen[-1][2], []]]
        elif seen != out["side"]:
            out[key] = seen
    near = [rows[wall + by:] for rows, wall in views.values()]
    if len(near) == 2 and min(deep := [len(rows) for rows in near]) > 2:
        across, long = (min(deep), min(len(rows[0]) for rows in near))
        far = across // 2
        out["halves"] = bands([row[:long] for row in (
            *near[0][:across - far], *near[1][:far][::-1])],
            across / width, 5)
    return out


def measure_body(sheets: Sheets, keys, prefix) -> dict | None:
    """The state `prefix` of an object: of the readings with all in the body
    and with a drawbar apart, the one that lies better."""
    bodies = [BODY]
    if sheets.road and not int(keys.get("power", 0)):
        bodies.append(HITCHED)
    found = [read for body in bodies
             if (read := read_body(sheets, keys, prefix, body))]
    if not found:
        return None
    _, spec = max(found, key=lambda read: read[0])
    for sec in spec["sections"]:
        sec.pop("halves", None)
    carries = sheets.family.endswith("cargo") and prefix == "emptyimage"
    return refined(sheets, keys, spec) if carries else spec


def read_body(sheets: Sheets, keys, prefix, least):
    """How well it lies and the spec; its body has only what is as large as
    `least`."""
    at_sea = sheets.family.startswith("vehicles/ships")
    def key(h, other):
        return keys.get(f"{prefix}[{h}]") or keys[f"{prefix}[{other}]"]
    left = Side(sheets, key("sw", "sw"), True, least)
    right = Side(sheets, key("ne", "sw"), f"{prefix}[ne]" not in keys, least)
    f_rgb, f_drawn = sheets.view(key("se", "se"))
    b_rgb, b_drawn = sheets.view(key("nw", "se"))
    if not left.drawn.any():
        return None
    width = width_of(f_drawn, sheets.unit) if f_drawn.any() else 0.12
    if sheets.road:
        f_drawn, b_drawn = (between(d, width * sheets.unit)
                            for d in (f_drawn, b_drawn))
    x0, x1, top, ground = left.x0, left.x1, left.top, left.ground
    roof_px = width * sheets.roof
    lift = (sheets.cy + roof_px / 2 - (ground + 1)) / sheets.side

    thin = left.drawn & ~left.body
    for i, x in enumerate(range(x0, x1)):
        thin[top[i]:, x] = False

    def described(cuts):
        """The spec with the sections `cuts` makes, and for each of them its
        other `SEAMS`."""
        out, seams = measured_sections(left, right, width, cuts, at_sea)
        return {
            "w": round(width, 3), "z": round(lift, 3),
            "ends": [corner(d, sheets.unit, sheets.roof)
                     for d in (b_drawn, f_drawn)], "bevel": 0.12,
            "sections": out,
            "lamps": side_lamps(sheets, left, "left", out)
            + side_lamps(sheets, right, "right", out),
            "wheels": wheels(sheets, left) if sheets.road else [],
            "posts": [[s0, s1, round((lo - roof_px / 2) / sheets.side, 3),
                       round((hi - roof_px / 2) / sheets.side, 3), lean, 0.0,
                       colour] for s0, s1, lo, hi, lean, colour in
                      posts(thin, left.rgb, left.s_of, ground)]}, seams

    def closed(under, spec):
        """The `spec` with what its ends show, their lowest rows as many
        over the ground as `under` says."""
        secs = [{k: v for k, v in sec.items() if k not in ("front", "back")}
                for sec in spec["sections"]]
        lamps = [lamp for lamp in spec["lamps"]
                 if lamp[0] not in ("front", "back")] \
            + end_lamps(sheets, secs[::-1], "front", f_rgb, f_drawn,
                        under[1]) \
            + end_lamps(sheets, secs, "back", b_rgb, b_drawn, under[0])
        if not at_sea:
            poles = [p[-1] for p in spec["posts"]
                     if p[4] and max(p[-1]) - min(p[-1]) > 60]
            end_walls(sheets, secs[::-1], "front", f_rgb, f_drawn, poles,
                      under[1])
            end_walls(sheets, secs, "back", b_rgb, b_drawn, poles, under[0])
        return {**spec, "sections": secs, "lamps": lamps}
    build = partial(model, sheets.family, keys)
    views = drawn_views(sheets, keys, prefix + "[%s]")
    if at_sea:
        spec = measure_ship(
            sheets, key("sw", "sw"), build, views,
            lambda cuts: (closed((0, 0), described(cuts)[0]), None))
        spec = fitted(build, views, spec, [other_plans])
        if prefix == "emptyimage" and keys["name"] in HOLDS:
            spec = with_hold(spec, *HOLDS[keys["name"]])
        spec = sharpened(sheets, build, views, spec)
        return fit(build, views, spec), spec

    spec, seams = described(sections)
    out = spec["sections"]
    if "-cargo" in sheets.family \
            and sum(p[1] - p[0] < STAKE and not p[4]
                    for p in spec["posts"]) > 1:
        # a row of them are stakes, on either side
        spec["posts"] = [abreast(p, 0.9, spec["w"]) for p in spec["posts"]]
    electric = keys.get("engine_type", "").lower() == "electric"
    if electric and sheets.road:
        # over a road there are two wires, so a pole for each
        spec["posts"] = [abreast(p, 0.4, spec["w"]) if p[4] else p
                         for p in spec["posts"]]
    if keys.get("freight", "").lower() == "oel" \
            or "tank" in keys["name"].lower():
        spec["round"] = level(spec)
    spec = closed((0, 0), spec)
    if electric and not sheets.road:
        spec = pantographs(spec)

    # Under the bumpers of a lorry or a bus one sees its wheels, but the ends
    # of a train or a trailer hang as far over the ground as its sides do.
    gaps = [0, 0] if sheets.road and int(keys.get("power", 0)) \
        else [left.gap(end) for end in (0, 1)]

    def hung(spec):
        for under in {(0, gaps[1]), (gaps[0], 0), tuple(gaps)} - {(0, 0)}:
            yield closed(under, spec)
    # A heap of coal or grain is rough, though plain it may lie better.
    rough = group(sheets.family, keys) == "tenders" or prefix != "emptyimage" \
        and keys.get("freight", "").lower() in DUMPED
    options = (other_ends, other_backs, other_places,
               *(partial(other_arms, i) for i in range(2)),
               *(partial(other_roofs, i) for i in range(len(out))),
               *((partial(other_widths, i, seen_widths(
                   sheets, i, out, b_drawn, f_drawn)), SLIM)
                 for i in range(len(out))
                 if sheets.family in FRAMED),
               *((partial(plain_roofs, sheets, b_rgb, b_drawn, i), PLAIN)
                 for i in range(len(out))
                 if not rough),
               *(partial(other_seams, i, paints)
                 for i, paints in enumerate(seams)),
               hung)
    spec = fitted(build, views, spec, options)
    if not rough:
        tops = [seen_roofs(sheets, end, up, spec) for up in (0, 3) for end in (
            (b_rgb, b_drawn, gaps[0], 0), (f_rgb, f_drawn, gaps[1], 1))]
        spec = fitted(build, views, spec, [
            partial(other_tops, i, roofs)
            for i, roofs in enumerate(zip(*tops))])
        spec = preferred(build, views, spec, near_halves(spec), PLAIN)
    spec = lighted(build, views, spec)
    return fit(build, views, spec), spec


def measured_sections(left: Side, right: Side, width, cuts, level):
    """The sections that `cuts` makes of a side view, their tops `level` or
    on a slope, and for each its paints with the edge of the roof elsewhere
    (`painted`)."""
    sheets, x0, x1, top = left.sheets, left.x0, left.x1, left.top
    roof_px = width * sheets.roof
    out, seams = [], []
    for a, b in cuts(top, left.rgb[:, x0:x1], left.drawn[:, x0:x1]):
        xs = np.arange(a, b)
        line = np.polyfit(xs, top[a:b], 1) if b - a > 3 and not level \
            else (0, top[a:b].mean())
        h = [(left.ground + 1 - np.polyval(line, x) - roof_px) / sheets.side
             for x in (a, b - 1)]
        views = {"side": left.rows(a, b, roof_px)}
        # The other side has its doors and its lettering elsewhere.
        if right.drawn.any() and abs(right.x1 - right.x0 - (x1 - x0)) < 4:
            f = (right.x1 - right.x0) / (x1 - x0)
            c, d = round(a * f), round(b * f)
            views["right"] = right.rows(c, max(d, c + 1), roof_px)
        paints = [painted(sheets, views, width, by) for by in SEAMS]
        out.append({"s": [round(left.s_of(x0 + a), 3),
                          round(left.s_of(x0 + b), 3)],
                    "h": [round(max(v, 0.02), 3) for v in h], **paints[0]})
        seams.append([p for p in paints[1:] if p])
    return out, seams


def measure_ship(sheets: Sheets, ref: str, build, views, described) -> dict:
    """A ship is long, and what lies on its deck in rows, such as hatches,
    is one section with stretches or one each: cut at its colours, unless
    the outline alone, which leaves out more, lies better by `SLIM`."""
    found = []
    for colours in (1.0, 0.0):
        spec, _ = described(partial(coarse_sections, colours))
        spec |= {"deck": 0.08, "plan": ["round", "slim"],
                 "lines": [[0.0, 0.0], [0.0, 0.035]], "house": 0.7,
                 "rig": []}
        each = range(len(spec["sections"]))
        spec = fitted(build, views, spec, (
            other_beams, other_decks, other_plans,
            tried("house", 0.5, 0.85, 1.0), other_decks, other_plans,
            partial(other_lines, 0), partial(other_lines, 1),
            *(partial(other_houses, i) for i in each),
            *(partial(other_roofs, i) for i in each)))
        spec["rig"] = rigging(sheets, ref, spec)
        spec = fitted(build, views, spec, [(partial(other_rigs, i), REACH)
                                           for i in range(len(spec["rig"]))])
        found.append((fit(build, views, spec) + SLIM * colours, spec))
    return max(found, key=lambda f: f[0])[1]


def walls_and_roofs(sheets: Sheets, build, views, spec) -> list:
    """For each house the options to have its roof, and the walls at its
    ends, as the views along the ship show them.  A deck keeps the paint
    it has from the side, where what stands on it hides less of it."""
    body, half, w = build(spec), beam(spec)[0], spec["w"]
    laid = {way: Laid(views[h], body, h) for h, way in
            (("se", 1), ("nw", -1)) if h in views}
    secs, out = spec["sections"], []
    n = max(round(w * sheets.unit), 5)
    across = 1 - 2 * (np.arange(n) + 0.5) / n        # from port

    def high(i):
        """What lies before a wall reaches so far up."""
        return roof_of(spec, secs[i]) if 0 <= i < len(secs) \
            and is_house(spec, secs[i]) else spec["deck"]
    for i, sec in enumerate(secs):
        if not is_house(spec, sec):
            continue
        (a, b), top = sec["s"], high(i)

        def wide(s):
            return min(sec.get("wide", spec["house"]) * w / 2, half(s))
        long = max(round((b - a) * sheets.roof), 1)
        # what reaches across it hides it from there
        clear = not any(q[6:] and a < (q[0] + q[1]) / 2 < b
                        for q in spec["rig"])
        for view in laid.values() if clear else ():
            rows = view.at([[(s, u * wide(s), top)
                             for s in a + (b - a) * (np.arange(long) + 0.5)
                             / long] for u in across])
            out.append(partial(changed, i, {"roof": bands(rows, n / w, 5)}))
        for way, view in laid.items():
            s, m = (a, b)[way > 0], round((top - high(i + way)) * sheets.side)
            if m >= 2 and wide(s) >= 0.02:
                rows = view.at([[(s, -way * u * wide(s),
                                  top - (k + 0.5) / sheets.side)
                                 for u in across] for k in range(m)])
                out.append(partial(changed, i, {
                    ("back", "front")[way > 0]: bands(rows, sheets.side, 6)}))
    return out


def changed(i: int, changes, spec):
    yield with_section(spec, i, **changes)


def ship_steps(spec) -> list:
    """What `nudged` moves of a ship."""
    secs = range(len(spec["sections"]))

    def h(i):
        return tuple(("sections", i, "h", k) for k in (0, 1))
    return [
        ((("w",),), 0.01), ((("deck",),), 0.01), ((("house",),), 0.05),
        (tuple(p for i in secs for p in h(i)), 0.01),
        *(((("lines", i, k),), 0.01) for i in (0, 1) for k in (0, 1)),
        ((("sections", 0, "s", 0),), 0.012),
        ((("sections", secs[-1], "s", 1),), 0.012),
        *(step for i in secs for step in [
            (h(i), 0.01),
            *([((("sections", i, "wide"),), 0.05)]
              if "wide" in spec["sections"][i] else []),
            *([((("sections", i, "s", 1), ("sections", i + 1, "s", 0)),
                0.012)] if i < secs[-1] else [])])]


def sharpened(sheets: Sheets, build, views, spec) -> dict:
    """The `spec` of a ship once more, from what lies over the drawings
    already."""
    spec = nudged(build, views, spec, ship_steps(spec), 2)
    spec = fitted(build, views, spec, [
        (option, FINE) for option in
        walls_and_roofs(sheets, build, views, spec)])
    spec = fitted(build, views, spec, [
        (partial(other_rigs, i), REACH) for i in range(len(spec["rig"]))])
    return lighted(build, views, spec)


REACH = 0.003           # what a rig across the ship has to gain
KINDS = "diamond", "ahead", "behind"
DIAMOND = 0.06          # a shorter foot shows no four arms, only a clump


def pantographs(spec) -> dict:
    """The `spec` of an electric train with what stands on its roof as
    `arms`, `[from, to, height, kind, colour]`, in the place of `posts`,
    but for a trolley pole."""
    roof = max(max(sec["h"]) for sec in spec["sections"])
    arms, posts_ = [], []
    for post in spec["posts"]:
        s0, s1, _, z1, _, _, colour = post
        if z1 <= roof and s1 - s0 < 0.06 and colour:
            posts_.append(abreast(post, 0.9, spec["w"]))    # a handrail
        elif z1 <= roof or s1 - s0 > 0.15 or colour is None:
            posts_.append(post)
        elif arms and s0 - arms[-1][1] < 0.04:
            _, _, high, *_ = arms[-1]
            arms[-1][1:3] = [s1, max(high, z1)]
        else:
            arms.append([s0, s1, z1, KINDS[0], colour])
    for arm in arms:
        # What stands highest is the far end of the collector.
        reach = COLLECTOR * spec["w"] * float(np.tan(ELEV))
        arm[2] = round(max(arm[2] - reach, roof + 0.02), 3)
        if arm[1] - arm[0] < DIAMOND:
            arm[3] = KINDS[1]
        # an upright one has its knee somewhere
        short = max(0.044 - (arm[1] - arm[0]), 0.0) / 2
        arm[:2] = [round(arm[0] - short, 3), round(arm[1] + short, 3)]
    return {**spec, "arms": arms, "posts": posts_}


def other_arms(i: int, spec):
    if i < len(arms := spec.get("arms", ())):
        for kind in KINDS:
            if kind == arms[i][3] or \
                    kind == KINDS[0] and arms[i][1] - arms[i][0] < DIAMOND:
                continue
            yield {**spec, "arms": [
                [*arm[:3], kind, arm[4]] if k == i else arm
                for k, arm in enumerate(arms)]}


def without_poles(rgb, lo, hi, poles):
    """A view along the vehicle, the `poles` in front of it, of these
    colours, painted over with what is beside them."""
    rgb = rgb.copy()
    for y in range(len(rgb)):
        for x in range(lo + 1, hi):
            if any(alike(rgb[y, x], c) for c in poles):
                rgb[y, x] = rgb[y, x - 1]
    return rgb


def end_walls(sheets: Sheets, secs, key: str, rgb, drawn, poles,
              under: int) -> None:
    """Paint the walls that a view along the vehicle shows, one wherever a
    section stands higher than the one before it: `key` of the section
    holds its bands, `[z, z, colour, stretches]`, the stretches
    from left to right.  `secs` begin at the end that is seen, whose lowest
    row is `under` rows over the ground.  The rows are counted from there:
    asked of the drawing with the model over it, as for ships, a wall gets
    a better score but the paint of the bed or the roof next to it."""
    if not drawn.any():
        return
    solid = opened(drawn, 2, 4)
    ys, xs = np.nonzero(solid if solid.any() else drawn)
    ground, lo, hi = ys.max() + under, xs.min(), xs.max() + 1
    rgb = without_poles(rgb, lo, hi, poles)
    near = 0 if key == "back" else 1
    nose, below = secs[0]["s"][near], 0.0
    for sec in secs:
        s, height = sec["s"][near], sec["h"][near]
        # what stands farther back stands higher on the screen
        up = abs(nose - s) * sheets.roof
        first, last = (int(round(up + z * sheets.side))
                       for z in (below, height))
        if last - first >= 2 and height > below + 0.005:
            rows = [[tuple(rgb[y, x]) if 0 <= y < len(rgb) and drawn[y, x]
                     else None
                     for x in range(lo, hi)]
                    for y in range(ground - first, ground - last, -1)]
            sec[key] = [[round(z0 + below, 3), round(z1 + below, 3), *rest]
                        for z0, z1, *rest in bands(rows, sheets.side, 6)]
        below = max(below, sec["h"][1 - near])


# --- Lamps and wheels -----------------------------------------------------------

LIT = [LAMP_YELLOW, LAMP_RED, LAMP_GREEN, LAMP_WHITE, LAMP_PURPLE,
       LAMP_BLUE]


def lamps_of(rgb, drawn) -> list:
    """The small lights of a view as `(x0, x1, y0, y1, colour)`: head
    lamps, tail lamps and indicators, which shine at night."""
    out = []
    for colour in LIT:
        found = []
        todo = {(int(y), int(x)) for y, x in
                zip(*np.nonzero(drawn & (rgb == colour).all(-1)))}
        while todo:
            stack = [todo.pop()]
            part = []
            while stack:
                y, x = stack.pop()
                part.append((y, x))
                for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if q in todo:
                        todo.remove(q)
                        stack.append(q)
            ys, xs = zip(*part)
            if len(part) <= 6:
                found.append((min(xs), max(xs) + 1, min(ys), max(ys) + 1,
                              colour))
        # A row of them is a strip of lit windows, or yellow paint.
        out += found if len(found) <= 6 else []
    return sorted(out)


def end_lamps(sheets: Sheets, secs, where: str, rgb, drawn,
              under: int) -> list:
    """The lamps that a view along the vehicle shows, on the walls of
    `end_walls` or on a slope, `[where, across, across, z, z, s, colour]`,
    across in shares of the width from left to right."""
    if not drawn.any():
        return []
    ys, xs = np.nonzero(opened(drawn, 2, 4))
    if not len(ys):
        return []
    ground, lo, wide = ys.max() + 1 + under, xs.min(), xs.max() + 1 - xs.min()
    near = 0 if where == "back" else 1
    nose, tail = secs[0]["s"][near], secs[-1]["s"][1 - near]
    along = np.linspace(nose, tail, round(abs(tail - nose) / 0.005))
    whole = sorted(secs, key=lambda sec: sec["s"])
    high = np.interp(along, [s for sec in whole for s in sec["s"]],
                     [h for sec in whole for h in sec["h"]])
    out = []
    for x0, x1, y0, y1, colour in lamps_of(rgb, drawn):
        # on the first place that is as high as its foot seems there
        up = ground - np.abs(nose - along) * sheets.roof
        here = np.nonzero((up - y1 + 0.3) / sheets.side <= high)[0]
        if len(here):
            z0, z1 = ((up[here[0]] - y) / sheets.side for y in (y1, y0))
            out.append([where, round((x0 - lo) / wide, 2),
                        round((x1 - lo) / wide, 2), round(z0, 3),
                        round(z1, 3), round(along[here[0]], 3),
                        list(colour)])
    return out


def side_lamps(sheets: Sheets, side: Side, where: str, secs) -> list:
    """The same on a side, `[where, s, s, z, z, None, colour]`."""
    if not side.drawn.any():
        return []
    out = []
    for x0, x1, y0, y1, colour in lamps_of(side.rgb, side.drawn):
        a, b = side.s_of(x0), side.s_of(x1)
        z0, z1 = ((side.ground + 1 - y) / sheets.side for y in (y1, y0))
        if any(q["s"][0] <= (a + b) / 2 <= q["s"][1] and z1 < min(q["h"])
               for q in secs):
            out.append([where, round(a, 3), round(b, 3), round(z0, 3),
                        round(z1, 3), None, list(colour)])
    return out


def wheels(sheets: Sheets, side: Side) -> list:
    """The wheels of a road vehicle, `[s, radius, tyre, hub]`: where the
    dark of a tyre touches the ground."""
    def dark(x):
        return side.drawn[side.ground, x] \
            and side.rgb[side.ground, x].sum() < 210
    out, x = [], side.x0
    while x < side.x1:
        a = x
        while x < side.x1 and dark(x):
            x += 1
        if 0 < x - a < 7:
            # a circle stands on about half its width
            size = min(max(x - a + 2, 3), 6)
            mid = (a + x) / 2
            tyre, hub = (side.rgb[side.ground - up, int(mid)]
                         for up in (0, size // 2))
            out.append([round(side.s_of(mid), 3),
                        round(size / 2 / sheets.unit, 3),
                        [int(v) for v in tyre], [int(v) for v in hub]])
        x += 1
    return out


# --- What no one view shows -----------------------------------------------------

def other_ends(spec):
    """Square ends, for what looked round was a buffer beam or a hitch."""
    back, front = spec["ends"]
    square = [0.0, 0.0]
    for ends in ([square, front], [back, square], [square, square]):
        if ends != spec["ends"]:
            yield {**spec, "ends": ends}


def other_backs(spec):
    """Roofs with edges sharper or rounder."""
    for bevel in (0.04, 0.2, 0.3):
        yield {**spec, "bevel": bevel}


def with_section(spec, i: int, **changes) -> dict:
    """The `spec` with these `changes` to its section `i`."""
    secs = [*spec["sections"]]
    secs[i] = {**secs[i], **changes}
    return {**spec, "sections": secs}


def other_seams(i: int, paints, spec):
    """Section `i` in the `paints` with the edge of its roof elsewhere."""
    for paint in paints:
        other = with_section(spec, i, **{"right": paint["side"], **paint})
        yield other
        yield from other_roofs(i, other)


def hatched(roof) -> bool:
    """Whether the `roof` has five bands, light and dark in turn: nine of
    them would shimmer in the slanted headings, being finer than pixels."""
    light = [sum(colour or ()) for _, _, colour, _ in roof]
    steps = [b - a for a, b in zip(light, light[1:])]
    return len(roof) == 5 and all(a * b < 0 for a, b in zip(steps, steps[1:]))


def other_roofs(i: int, spec):
    """The roof of section `i` the same from either edge, as an open wagon
    has a board on both sides of its load."""
    sec = spec["sections"][i]
    if len(sec["roof"]) > 1 and not hatched(sec["roof"]):
        half = sec["roof"][:-1]
        end = sec["roof"][-1][1] + half[-1][1]
        yield with_section(spec, i, roof=[
            *half, [half[-1][1], *sec["roof"][-1][1:]],
            *([round(end - b, 3), round(end - a, 3), *rest]
              for a, b, *rest in half[::-1])])


def seen_roofs(sheets: Sheets, end, up: int, spec) -> list:
    """The roof of each section as a view along the vehicle shows it, the
    `end` of it and whether that is the front, where its whole width is drawn,
    rather than from the side, where a board hides what lies behind it.  The
    wall before them was drawn `up` rows higher than the side has it."""
    secs, n = spec["sections"], round(spec["w"] * sheets.unit)
    roofs = [sec["roof"] for sec in secs]
    rgb, drawn, under, front = end
    solid = opened(drawn, 2, 4)
    if not solid.any() or n < 5:
        return roofs
    ys, xs = np.nonzero(solid)
    first, last = (secs[-1], secs[0]) if front else (secs[0], secs[-1])
    nose, ground = first["s"][front], ys.max() + 1 + under

    def row(s, h):
        """How far over the ground such a place is."""
        return abs(s - nose) * sheets.roof + h * sheets.side
    wall = row(nose, first["h"][front])
    far = row(last["s"][1 - front], last["h"][1 - front]) - wall
    # Most were drawn a little longer than they are from the side.
    long = min(max((ground - ys.min() - wall - up) / max(far, 1), 0.9), 1.25)
    # from the left to the right
    cols = np.clip(((xs.min() + xs.max() + 1) / 2 - n / 2
                    + np.arange(n)).astype(int), xs.min(), xs.max())
    cols = cols[::-1] if front else cols
    for i, sec in enumerate(secs):
        y0, y1 = (ground - wall - up - (row(s, h) - wall) * long
                  for s, h in zip(sec["s"], sec["h"]))
        k = max(round(abs(y1 - y0)), 1)
        rows = np.clip(np.linspace(y0, y1, 2 * k + 1)[1::2], 0,
                       len(rgb) - 1).astype(int)
        px = [[tuple(rgb[y, x]) for y in rows if drawn[y, x]] for x in cols]
        if "wide" not in sec and all(len(p) == k for p in px) \
                and not hatched(roof := bands(px, n / spec["w"], 5)):
            roofs[i] = roof
    return roofs


def near_halves(spec):
    """The `spec` with either half of a roof whose edges have two paints from
    the side that it is near to.  pak128 drew it alike from both sides, so
    the farther edge has the light of the other half."""
    def evened(sec):
        a, b = (sec["roof"][k][2] for k in (0, -1))
        far = a and b and "bed" not in sec and "halves" in sec \
            and sec["s"][1] - sec["s"][0] > 0.1 and not alike(a, b, 90)
        return {**sec, "roof": sec["halves"]} if far else sec
    yield {**spec, "sections": [evened(sec) for sec in spec["sections"]]}


def other_tops(i: int, roofs, spec):
    for roof in roofs:
        yield with_section(spec, i, roof=roof)


# Where one sees frames, boilers and tanks narrower than the vehicle, and
# what a narrower section, or a ship cut at its outline alone, has to gain.
FRAMED = "vehicles/rail-engines", "vehicles/road-cargo"
SLIM = 0.01
PLAIN = 0.02            # what a roof without its details has to gain


def plain_roofs(sheets: Sheets, rgb, drawn, i: int, spec):
    """The roof of section `i` of one colour, as the view from behind shows
    it: some side views were drawn from so low that they hardly have a
    roof."""
    if not drawn.any():
        return
    sec = spec["sections"][i]
    ys, xs = np.nonzero(drawn)
    mid = (xs.min() + xs.max() + 1) // 2
    wide = max(int(0.25 * spec["w"] * sheets.unit), 1)
    far, near = (int(round(
        ys.max() + 1 - (s - spec["sections"][0]["s"][0]) * sheets.roof
        - h * sheets.side)) for s, h in zip(sec["s"][::-1], sec["h"][::-1]))
    if px := [tuple(rgb[y, x]) for y in range(max(far, 0), near)
              for x in range(mid - wide, mid + wide) if drawn[y, x]]:
        yield with_section(spec, i, roof=[[0.0, 1.0, chosen(px), []]])


WIDTHS = 0.45, 0.65, 0.85


def seen_widths(sheets: Sheets, i: int, secs, back, front):
    """Those of `WIDTHS` that section `i` may have: the first and the last
    show theirs at the top of their end wall."""
    if 0 < i < len(secs) - 1:
        return WIDTHS
    end, drawn = (0, back) if i == 0 else (1, front)
    rows = np.nonzero(opened(drawn, 2, 4).any(1))[0]
    if not len(rows):
        return WIDTHS
    y = int(rows[-1] + 1 - 0.8 * secs[i]["h"][end] * sheets.side)
    share = drawn[y].sum() / drawn.sum(1).max()
    return [wide for wide in WIDTHS if abs(wide - share) < 0.12]


def other_widths(i: int, widths, spec):
    """Section `i` narrower than the vehicle, from the ground up or from
    where its side changes colour."""
    sec = spec["sections"][i]
    steps = [0.0, *(b for _, b, *_ in sec["side"]
                    if 0.03 < b < 0.7 * min(sec["h"]))][:4]
    for wide in widths:
        for step in steps:
            yield with_section(spec, i, wide=wide, step=step)


def other_places(spec):
    """Posts not in the middle but two abreast: a pair of pantograph horns,
    or stakes along either side."""
    if any(post[5] for post in spec["posts"]):
        return
    for across in (0.3, 0.9):
        if posts := [abreast(post, across, spec["w"])
                     for post in spec["posts"]]:
            yield {**spec, "posts": posts}


def other_decks(spec):
    """How high the hull of a ship is, and where its houses begin: not far
    below its lowest section, or all of the hull would be a house."""
    tops = [h for sec in spec["sections"] for h in sec["h"]]
    for k in range(3, 30):
        if min(tops) - 0.03 < 0.01 * k < max(tops) \
                and 0.01 * k != spec["deck"]:
            yield {**spec, "deck": 0.01 * k}


def other_houses(i: int, spec):
    """How wide the house on section `i` of a ship is, in shares of the
    beam."""
    secs = spec["sections"]
    if max(secs[i]["h"]) > spec["deck"] + 0.03:
        for wide in (0.35, 0.5, 0.65, 0.8, 1.0):
            yield with_section(spec, i, wide=wide)


def other_rigs(i: int, spec):
    """Piece `i` of what stands on the deck, if nothing is on it, as the end of
    what reaches across, `[share of the beam, whether a wall]`
    (`ship.gantry`)."""
    rig = spec["rig"]
    a, b, z0, z1, _, base, *_ = rig[i]
    if z1 > spec["deck"] + 0.04:
        # only what stands alone on the deck has legs
        legs = base and b - a < 0.05 and bare(spec, a, b, z1) \
            and not housed(spec, a, b)
        for across in product((0.25, 0.5, 0.75, 1.0),
                              (0, 1) if legs else (1,)):
            yield {**spec, "rig": [*rig[:i], [*rig[i][:6], *across],
                                   *rig[i + 1:]]}


def other_beams(spec):
    """A slimmer hull, for yards or paddle boxes may be what is widest:
    of what a side view shows, more is its height then."""
    for f in (0.55, 0.7, 0.85):
        up = (1 - f) * spec["w"] * float(np.tan(ELEV))
        yield {**spec, "w": round(f * spec["w"], 3), "sections": [
            {**sec, "h": [round(h + up, 3) for h in sec["h"]]}
            for sec in spec["sections"]]}


def other_plans(spec):
    """How the hull narrows to its ends, the bow level or rising: a square
    one would not be found while it rises."""
    stern_line, (rake, _) = spec["lines"]
    for stern, bow, rise in product(STERNS, BOWS, (0.0, 0.035)):
        yield {**spec, "plan": [stern, bow],
               "lines": [stern_line, [rake, rise]]}


def other_lines(end: int, spec):
    """How far the stern (0) or the bow (1) of a ship leans out over the
    water, and how much higher than amidships it is."""
    for line in product((0.0, 0.03, 0.06, 0.09), (0.0, 0.02, 0.035, 0.05)):
        lines = [*spec["lines"]]
        lines[end] = list(line)
        yield {**spec, "lines": lines}


GLARE = 0.70, 1.35      # what is more is paint
USUAL = 0.88, 1.05      # of all the vehicles


def lighted(build, views, spec) -> dict:
    """The `spec` in its own `daylight`, in the usual one or halfway: what is
    of many paints may have been lit unevenly."""
    own = daylight(build, views, spec)
    return max(({**spec, "light": [[round(b + (a - b) * share, 2)
                                    for a, b in zip(pair, USUAL)]
                                   for pair in own]}
                for share in (1.0, 0.5, 0.0)),
               key=lambda other: fit(build, views, other))


def daylight(build, views, spec) -> list[list[float]]:
    """How bright the flanks and the ends are away from the sun and towards
    it (`body.sunlight`): in the slanted views, over all that the drawings
    and the model have of them."""
    body = build(spec)
    if not body.faces:
        return [USUAL, USUAL]
    plain, marks = Body(), Body()
    plain.shown = marks.shown = lambda paint, *_: lit(paint, 1.0)
    plain.faces = body.faces
    for pts, n, _ in body.faces:
        wall = abs(n[2]) < 0.5
        marks.faces.append((pts, n, (1 + int(abs(n[0]) > abs(n[1]) and wall)
                                    + 9 * (not wall), 0, 0)))
    seen = np.zeros((2, 2, 2))      # flank or end, away or towards; ref, model
    for h, ref in views.items():
        if len(h) == 1:
            ref_, got = overlaid(ref, plain, h)
            _, mark = overlaid(ref, marks, h)
            both = (ref_[..., 3] > 0) & (got[..., 3] > 0)
            for end in (0, 1):
                on = both & (mark[..., 0] == 1 + end)
                # the sun is at the left of the picture
                facing = int((h in "ns") == bool(end))
                seen[end, facing] += [im[on][:, :3].sum(dtype=float)
                                    for im in (ref_, got)]
    return [[round(float(np.clip(a / b, *GLARE)), 2) if b else usual
             for usual, (a, b) in zip(USUAL, pair)] for pair in seen]


# --- Objects --------------------------------------------------------------------

def measure(sheets: Sheets, keys) -> dict:
    states = {}
    if sheets.family == "vehicles/airplanes":
        return {"name": keys["name"], "states": {"emptyimage": measure_plane(
            sheets, keys)}}
    for prefix in freights(keys):
        if prefix not in churned(keys):
            states[prefix] = measure_body(sheets, keys, prefix)
    return {"name": keys["name"], "states": states}


# What is written by hand instead.
WRITTEN = {*SHIPS, *named.written(), *(name for table in TABLES.values()
                     for shape in table.shapes for name in shape.names)}


def main() -> None:
    families = list(FAMILIES)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rev", default=REV)
    ap.add_argument("what", nargs="*", metavar="FAMILY|NAME",
                    default=families)
    args = ap.parse_args()
    left = set(args.what)
    SPECS.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        for family in families if left - set(families) else args.what:
            sheets = Sheets(args.rev, family)
            objects = [keys for keys in sheets.objects()
                       if keys["name"] not in WRITTEN]
            measured = [keys for keys in objects
                        if {family, keys["name"]} & set(args.what)]
            left -= {family, *(keys["name"] for keys in measured)}
            if not measured:
                continue
            path = SPECS / (family.rsplit("/", 1)[-1] + ".json")
            specs = {s["name"]: s for s in json.loads(path.read_text())} \
                if path.exists() else {}
            specs |= zip((keys["name"] for keys in measured), pool.map(
                measure, repeat(sheets), measured, chunksize=4))
            path.write_text("[\n" + ",\n".join(
                json.dumps(specs[keys["name"]], separators=(",", ":"))
                for keys in objects if keys["name"] in specs) + "\n]\n")
            print(f"{path.relative_to(REPO)}: {len(measured)}", flush=True)
    if left:
        raise SystemExit(f"no such vehicle: {', '.join(sorted(left))}")


if __name__ == "__main__":
    main()
