"""The measuring of an aircraft (`measure.py`)."""
from __future__ import annotations

import re
from functools import partial
from itertools import product

import numpy as np

from tools.threed.special_colours import SPECIAL, lit
from tools.threed.sprite_diff import drawn_views, overlaid

from .plane import (
    BELLY, FINS, NOSES, T_TAIL, TAILS, THICK, engines, mounted, sheen,
)
from .reading import (
    Laid, Sheets, alike, bands, chosen, clusters, family_of, fit, fitted,
    nudged, tried,
)
from .scene import model

# Discs of turning propellers, `[radius, colour]`.
PROPELLERS = [[radius, list(colour)] for radius in (0.05, 0.035, 0.065)
              for colour in ((130, 134, 142), (180, 180, 170),
                             (222, 214, 150), (226, 226, 222))]


def theil(x, y):
    """The line `y = a x + b` through most of the points."""
    slopes = [(y[j] - y[i]) / (x[j] - x[i])
              for i in range(len(x)) for j in range(i + 3, len(x))
              if abs(x[j] - x[i]) > 1e-6]
    a = float(np.median(slopes)) if slopes else 0.0
    return a, float(np.median(np.asarray(y) - a * np.asarray(x)))


def wing_rows(drawn, rows, lo, hi):
    """The chord of a wing in the `rows` of a side view from its tip
    inwards, `(row, from, to)`: the first run of columns between `lo` and
    `hi`, for the fin begins before them, then the longest that meets the
    last, give or take the step under a winglet."""
    out = []
    for y in rows:
        on = np.nonzero(drawn[y])[0]
        runs = [r for r in np.split(on, np.nonzero(np.diff(on) > 1)[0] + 1)
                if len(r) and (r[0] < hi + 3 and r[-1] >= lo - 3 if out
                               else lo <= r[0] and r[-1] < hi)]
        if runs:
            run = max(runs, key=len)
            lo, hi = run[0], run[-1] + 1
            out.append((y, lo, hi))
    return out


def moved(tail, by, stern) -> list:
    """A `tail`plane further to the front `by` that much, and no further
    back than the `stern` it stands on."""
    half, lead, trail = tail
    by = max(by, stern - trail[1])
    return [half, *([a, round(b + by, 3)] for a, b in (lead, trail))]


# What the two measured views of an aircraft hide: where the tailplane is,
# and the size of the engines, how far before the wing they are and how far
# under it.
def other_tails(spec):
    """A tailplane a little more to the front or the back."""
    for by in (-0.05, -0.025, 0.025, 0.05):
        yield {**spec, "tail": moved(spec["tail"], by, spec["s"][0])}


def other_pods(spec):
    for size in (0.4, 0.5, 0.65, 0.9):
        for ahead in (0.05, 0.09, 0.13):
            for under in (-1.6, 0.0, 1.1, 1.6):
                yield {**spec, "pods": [size, ahead, under,
                                        spec["pods"][3]]}


def other_girths(spec):
    """A fuselage thinner than the side view has it, or not as wide as
    high: a hump or the wing may run into it."""
    for thin, wide in product((0.8, 0.9, 1.0), (0.8, 0.9, 1.0)):
        yield {**spec, "r": round(thin * spec["r"], 4), "wide": wide}


def other_shapes(spec):
    """Other ends, the nose reaching further too: what slopes is taken for
    shorter."""
    s0, s1 = spec["s"]
    for tail, nose, by in product(TAILS, NOSES, (0.0, 0.02, 0.04)):
        yield {**spec, "shape": [tail, nose], "s": [s0, round(s1 + by, 3)]}


def other_pod_colours(spec):
    for colour in (spec["fin_colour"], [214, 214, 214], [150, 152, 156],
                   [70, 72, 78]):
        yield {**spec, "pod_colour": colour}


PARTS = "paint", "stern", "wing", "tail_colour", "fin_colour"
LETTERING = 70          # as far from the paint as this is something else
ENOUGH = 20             # pixels to tell a colour by


def colours_in(value) -> list:
    """The colours in `value` of a spec, but for the owner's and the
    lamps."""
    if not isinstance(value, (list, tuple)):
        return []
    if len(value) == 3 and all(isinstance(v, (int, np.integer))
                               for v in value):
        return [] if tuple(value) in SPECIAL else [value]
    return [c for v in value for c in colours_in(v)]


def recoloured(value, old, new):
    """`value` of a spec with the colour `new` for `old`."""
    if not isinstance(value, (list, tuple)):
        return value
    if tuple(value) == tuple(old):
        return [int(v) for v in new]
    return [recoloured(v, old, new) for v in value]


def levelled(build, views, spec) -> dict:
    """`spec` with each paint as light, over all the views, as the original
    is where the model shows it: one view has it in the sun or in the
    shade."""
    for part in PARTS:
        for colour in dict.fromkeys(map(tuple, colours_in(spec[part]))):
            def painted(new):
                return {**spec, part: recoloured(spec[part], colour, new)}
            body, marked = build(spec), build(painted((1, 2, 3)))
            there, here = [], []
            for heading, ref in views.items():
                ref, got = overlaid(ref, body, heading)
                _, mark = overlaid(ref, marked, heading)
                on = (ref[..., 3] > 0) & (got != mark).any(-1)
                there.append(ref[on][:, :3].mean(1))
                here.append(got[on][:, :3].mean(1))
            there, here = np.concatenate(there), np.concatenate(here)
            if len(there) < ENOUGH:
                continue
            paint = np.abs(there - np.median(there)) < LETTERING
            factor = there[paint].mean() / max(here[paint].mean(), 1)
            spec = painted(lit(colour, min(factor, 255 / max(*colour, 1))))
    return spec


def started(name, spec):
    """`spec` with what no view shows as the reader first takes it."""
    r = spec["r"]
    _, places = engines(name)
    return {**spec, "places": list(places),
            "tail_up": round(spec["fin"][0] - 0.01 if re.search(T_TAIL, name)
                             else 0.5 * r, 3),
            "pods": [0.55, 0.05, 1.1, 0.15], "root": 0.0,
            "marks": NO_MARKS}


def steps(spec) -> list:
    """What `nudged` moves of an aircraft: `(paths, by)`."""
    def ends(part, k):
        return ((part, k, 1),)
    return [
        ((("tail_up",),), 0.02), (ends("tail", 1) + ends("tail", 2), 0.02),
        *(((("places", i),), 0.02) for i in range(len(spec["places"]))),
        ((("pods", 1),), 0.02), ((("pods", 2),), 0.3), ((("pods", 0),), 0.06),
        ((("pods", 3),), 0.02),
        ((("root",),), 0.04), ((("rise",),), 0.015),
        ((("lead", 1), ("trail", 1)), 0.015),
        ((("trail", 1),), 0.015), ((("trail", 0),), 0.03),
        ((("lead", 0),), 0.03),
        ((("fin", 0),), 0.015), (ends("fin", 1), 0.015),
        (ends("fin", 2), 0.015),
        ((("fin", 1, 0),), 0.1), ((("fin", 2, 0),), 0.1),
        (ends("tail", 1), 0.015), (ends("tail", 2), 0.015),
        ((("tail", 1, 0),), 0.1), ((("tail", 2, 0),), 0.1),
        ((("tail", 0),), 0.01),
        ((("s", 0),), 0.015), ((("s", 1),), 0.015), ((("r",),), 0.002),
        ((("wide",),), 0.05), ((("span",),), 0.01),
        *(((("hump", i),), by) for i, by in
          ((0, 0.02), (1, 0.02), (2, 0.01)) if spec["hump"])]


NO_MARKS = {part: [] for part in
            ("port", "starboard", "fin_port", "fin_starboard", "wing")}
MARK = 100              # as far from the paint of the model a mark is
INK = 0.3               # as light, of the same hue: what is lighter is shade
SPOT = 8                # px of one at least: less is no door and no word
SPACE = 3               # px between the letters of a word at most


def words(pixels) -> list[list]:
    """The `(row, column)` that lie side by side, a list each."""
    todo, out = set(pixels), []
    while todo:
        part = [todo.pop()]
        for y, x in part:       # grows as it goes
            near = {(y + dy, x + dx) for dy in (-1, 0, 1)
                    for dx in range(-SPACE, SPACE + 1)} & todo
            todo -= near
            part += sorted(near)
        out.append(sorted(part))
    return sorted(out)


def runs_of(pixels) -> list:
    """The `{(row, column): colour}` as patches `[column, column, row, row,
    colour]`, equal rows one below the other as one."""
    out, open_ = [], {}
    for y in sorted({y for y, _ in pixels}):
        runs = []
        for x in sorted(x for v, x in pixels if v == y):
            if runs and runs[-1][1] == x and runs[-1][2] == pixels[y, x]:
                runs[-1][1] = x + 1
            else:
                runs.append([x, x + 1, pixels[y, x]])
        still = {}
        for a, b, colour in runs:
            patch = open_.get((a, b, colour))
            if patch:
                patch[3] = y + 1
            else:
                out.append(patch := [a, b, y, y + 1, colour])
            still[a, b, colour] = patch
        open_ = still
    return out


def stands_out(there, here) -> bool:
    """Whether a pixel is a mark on such a paint: of another hue, or as dark
    as ink.  The same hue a little darker or lighter is shade."""
    if sum(abs(a - b) for a, b in zip(there, here)) < MARK:
        return False
    f = sum(there) / max(sum(here), 1)
    return f < INK or sum(abs(a - min(f * b, 255))
                          for a, b in zip(there, here)) > MARK / 2


def marked(sheets, name, build, views, spec) -> dict:
    """What the original has on the fuselage, the fin and the wing that the
    model has not: letters, a cheat line, a door.  Each is read from one
    view and stays if another shows it too."""
    # A row of windows hardly darker than the paint is the shade of letters.
    spec = {**spec, "windows": [w for w in spec["windows"] if not alike(
        w[-1], _at(spec["paint"], w[0]), LETTERING)]}
    unit, side, roof = sheets.unit, sheets.side, sheets.roof
    r, z, body = spec["r"], BELLY + spec["r"], build(spec)
    offset, gap = mounted(name, r)

    def seen(heading, parts, off):
        """What is unlike the model of what `parts` paint, as `runs_of` has
        each, round the origin, but for the edge of the model, which may
        lie `off` pixels."""
        laid = Laid(views[heading], body, heading)
        ref, got, cx, cy = laid.ref, laid.got, laid.cx, laid.cy
        other = {**spec, **{part: masked(spec[part]) for part in parts}}
        _, mark = overlaid(views[heading], build(other), heading)
        on = (ref[..., 3] > 0) & (got != mark).any(-1)
        for by, axis in product(range(1, off + 1), (0, 1)):
            drawn = got[..., 3] > 0
            on &= np.roll(drawn, by, axis) & np.roll(drawn, -by, axis)
        px = [(y, x) for y, x in zip(*np.nonzero(on))
              if stands_out(ref[y, x, :3].tolist(), got[y, x, :3].tolist())]
        for part in words(px):
            if len(part) >= SPOT:
                labels, paints = clusters(
                    [tuple(ref[y, x, :3]) for y, x in part])
                yield [(a - cx, b - cx, cy - low, cy - high, colour)
                       for a, b, high, low, colour in runs_of(
                           {q: tuple(paints[k])
                            for q, k in zip(part, labels)})]

    def patch(place, colour, light):
        """One in the light of its place."""
        return [*(round(float(v), 3) for v in place),
                colour if colour in SPECIAL else
                lit(colour, 1 / (1 + spec["shine"] * (light - 1)))]

    def on_body(way, a, b, y0, y1, colour):
        low, high = ((y - z * side) / unit for y in (y0, y1))
        return patch((*sorted((way * a / unit, way * b / unit)), low, high),
                     colour, sheen(0.5 + (low + high) / 4 / r))

    def on_fin(way, a, b, y0, y1, colour):
        return patch((*sorted((way * a / unit, way * b / unit)),
                      y0 / side - z, y1 / side - z), colour, sheen(0.0))

    def on_wing(way, a, b, y0, y1, colour):
        p = abs(a + b) / 2 / unit
        up = z + offset + THICK / 2 + spec["rise"] * p / spec["span"]
        s0, s1 = ((up * side - y) / roof for y in (y1, y0))
        return patch((s0, s1, a / unit, b / unit), colour, 1.0)

    bare = {h: overlaid(ref, body, h) for h, ref in views.items()}

    def shown(part, heading, mark) -> bool:
        """Whether a view but for `heading` has most of the `mark` where it
        lies in the model, or a pixel beside it."""
        found = build({**spec, "marks": {**NO_MARKS, part: mark}})
        for h, (ref, got) in bare.items():
            _, with_it = overlaid(views[h], found, h)
            at = np.argwhere((with_it != got).any(-1))
            if h == heading or len(at) < SPOT / 2:
                continue
            near = 0
            for y, x in at:
                ink, paint = (im[y, x, :3].astype(int)
                              for im in (with_it, got))
                px = ref[y - 1:y + 2, x - 1:x + 2, :3].astype(int)
                miss = np.abs(px - ink).sum(-1)
                near += ((miss < MARK)
                         & (miss < np.abs(px - paint).sum(-1))).any()
            if near > 0.7 * len(at):
                return True
        return False

    marks = {part: [] for part in NO_MARKS}
    # not what is between two wings
    for part, heading, way, on, paints, off in (
            ("port", "sw", -1, on_body, ("paint", "stern"), 1),
            ("starboard", "ne", 1, on_body, ("paint", "stern"), 1),
            ("fin_port", "sw", -1, on_fin, ("fin_colour",), 2),
            ("fin_starboard", "ne", 1, on_fin, ("fin_colour",), 2),
            *([] if gap else [("wing", "se", 1, on_wing, ("wing",), 1)])):
        for word in seen(heading, paints, off):
            mark = [on(way, *q) for q in word]
            if shown(part, heading, mark):
                marks[part] += mark
    return {**spec, "marks": marks}


def masked(value):
    """`value` of a spec with one colour, of no paint, for every other."""
    if not isinstance(value, (list, tuple)):
        return value
    if len(value) == 3 and all(isinstance(v, (int, np.integer))
                               for v in value):
        return [1, 2, 3]
    return [masked(v) for v in value]


def finished(sheets, keys, build, views, spec) -> dict:
    """The `spec` once more, from what lies over the drawings already."""
    way = steps(spec)
    spec = nudged(build, views, spec, way, 2)
    spec = fitted(build, views, spec, [other_shapes])
    # The second time by half as much.
    spec = levelled(build, views, nudged(build, views, spec, [
        (paths, by / 2) for paths, by in way], 1))
    return marked(sheets, keys["name"], build, views, spec)


def _at(paint, up):
    """The colour of the bands `paint` at `up`."""
    return next(c for _, b, c, _ in paint if up <= b)


def edges(rows, at):
    """Lines through both ends of the runs `(place, from, to)`, in the
    lengths that `at` makes of columns or rows."""
    places = [p for p, _, _ in rows]
    return [[round(v, 3) for v in theil(places, [at(e[k]) for e in rows])]
            for k in (1, 2)]


def cabins(rgb, drawn, rows, cols, s_of, crown, thick, unit, dim) -> list:
    """The rows of windows in the side view, `[up, from, to, pitch, long,
    high, colour]` (`plane.cabin`): marks as far apart as each other, less
    than `dim` as light as the paint."""
    def marks(y):
        """The dark pixels of a row, their runs, none if no windows, and
        their colour."""
        line = rgb[y, cols].sum(-1).astype(float)
        paint = np.median(np.lib.stride_tricks.sliding_window_view(
            np.pad(line, 6, "edge"), 13), -1)
        upper = np.maximum(paint, np.percentile(np.lib.stride_tricks
                           .sliding_window_view(np.pad(line, 3, "edge"), 7),
                           70, -1))
        dark = drawn[y, cols] & (line < dim * upper)
        on = np.nonzero(dark)[0]
        runs = [r for r in np.split(on, np.nonzero(np.diff(on) > 1)[0] + 1)
                if 0 < len(r) <= 3]
        steps = np.diff([r[0] for r in runs])
        if len(runs) < 6 or (steps <= 5).mean() < 0.7:
            runs = []
        return upper, dark, runs, steps, \
            np.median(rgb[y, cols][dark], 0) if runs else None
    out = []
    y = rows[0]
    while y < rows[-1]:
        upper, dark, runs, steps, colour = marks(y)
        # the row below may show the same windows more clearly
        _, _, more, _, other = marks(y + 1)
        if not runs or len(more) > len(runs) and alike(colour, other, 150):
            y += 1
            continue
        small = steps[steps <= 5]
        pitch = float(small.mean())
        long = float(np.mean([len(r) for r in runs]))
        high = 1
        below = drawn[y + 1, cols] & (rgb[y + 1, cols].sum(-1)
                                      < dim * upper)
        if (below & dark).sum() > 0.6 * dark.sum():
            high = 2
        starts = np.split(np.arange(len(runs)), np.nonzero(steps > 5)[0] + 1)
        for group in starts:
            if len(group) > 2:
                a, b = (runs[group[k]][0] for k in (0, -1))
                out.append([round((crown + thick - y - high / 2) / thick, 3),
                            round(s_of(cols[a]), 3), round(s_of(cols[b]), 3),
                            round(pitch / unit, 4), round(long / unit, 3),
                            round(high / unit, 3),
                            [int(v) for v in colour]])
        y += high + 1
    return out


def measure_plane(sheets: Sheets, keys) -> dict:
    """An aircraft.  The view of its left side has the fuselage, the fin
    and both halves of the wing, one under and one over the fuselage: the
    columns are the way along it, so neither the height of a wing nor a
    propeller moves it.  The view from ahead has the spans."""
    rgb, drawn = sheets.view(keys["emptyimage[sw]"])
    rgb, drawn = rgb[:, ::-1], drawn[:, ::-1]
    plan_rgb, plan = sheets.view(keys["emptyimage[se]"])
    unit, roof = sheets.unit, sheets.roof
    ys, xs = np.nonzero(plan)
    mid = (xs.min() + xs.max() + 1) / 2
    nose, tail = np.nonzero(plan[:, int(mid)])[0].max(), ys.min()
    span = float((xs.max() + 1 - xs.min()) / 2 / unit)

    # The fuselage is as high on the screen as it is thick: before the
    # wing, or behind it where engines beside the nose make it thicker.
    cols = np.nonzero(drawn.sum(0) >= 3)[0]
    x0, x1 = cols[0], cols[-1] + 1

    def part(a, b):
        """The columns from `a` to `b` of the length, where the fuselage
        begins in them and how thick it is."""
        cols = [x for x in range(x0 + int(a * (x1 - x0)),
                                 x0 + int(b * (x1 - x0))) if drawn[:, x].any()]
        return (cols, int(np.median([np.nonzero(drawn[:, x])[0][0]
                                     for x in cols])),
                float(np.percentile(drawn[:, cols].sum(0), 30)))
    front, back = part(0.78, 0.95), part(0.24, 0.36)
    hump = None
    if 1 < back[1] - front[1] < 0.4 * back[2] and front[2] > back[2] + 1:
        # A second deck before the wing: as high as the front of it is.
        hump = back[1] - front[1]
    _, crown, thick = back if hump or front[2] > 1.4 * back[2] else front
    axis = crown + thick / 2
    on = np.nonzero(drawn[int(axis) - 1:int(axis) + 2].any(0))[0]
    x1 = on[-1] + 1
    length = (x1 - x0) / unit
    r = thick / unit / 2

    def s_of(x):
        return (x - (len(rgb) - sheets.cx)) / unit
    s0 = s_of(x0)
    if hump:
        # the last columns that are as high, for the wing passes there too
        on = np.array([x for x in range(x0, x1) if drawn[:, x].any() and abs(
            crown - np.nonzero(drawn[:, x])[0][0] - hump) < 1])
        run = np.split(on, np.nonzero(np.diff(on) > 1)[0] + 1)[-1]
        hump = [round(s_of(run[0]), 3), round(s_of(run[-1] + 1), 3),
                round(hump / sheets.side, 3)]

    # The wing: the farther half over the fuselage, then the nearer one,
    # whose tip is under that of the farther; an engine may hang lower.
    far = wing_rows(drawn, range(0, crown), x0 + 0.12 * (x1 - x0),
                    x1 - 0.1 * (x1 - x0))
    near = wing_rows(drawn, range(len(drawn) - 1, int(axis + thick / 2), -1),
                     far[0][1] - 8, far[0][2] + 8)
    offset, gap = mounted(keys["name"], r)
    root = axis - (offset + gap / 2) * sheets.side
    level = (near[0][0] + 1 + far[0][0]) / 2
    rise = min(max((root - level) / sheets.side, 0.0), 0.15 * span)
    # A half begins at its tip, at `span`, and a row is as much of it.
    places, leads, trails, paint = [], [], [], {-1: {}, 1: {}}
    for half, sign in ((near, -1), (far, 1)):
        step = 1 / (roof + sign * rise / span * sheets.side)
        for i, (y, a, b) in enumerate(half):
            places.append(span - (i + 0.5) * step)
            leads.append(s_of(b))
            trails.append(s_of(a))
            if places[-1] < r:
                continue
            # behind the engines
            paint[sign].setdefault(int(10 * places[-1] / span),
                                   []).extend(
                tuple(rgb[y, x]) for x in range(a, b - (b - a) // 3))
    lead, trail = (theil(places, e) for e in (leads, trails))
    # Its paint from the root, hidden by the fuselage, to the tip, a tenth
    # at a time: letters are fewer than the paint round them, and one half
    # may lie in shadow.
    tenths = [max((chosen(half[k]) for half in paint.values() if half.get(k)),
                  key=sum, default=None) for k in range(10)]
    row = [c for c in tenths if c]
    stripes = []
    for q0, _, colour, _ in bands([[c] for c in row], 1, 3):
        if not stripes or not alike(stripes[-1][1], colour, 90):
            stripes.append([round(1 - (len(row) - q0) / 10, 2), colour])
    stripes[0][0] = 0.0
    # What lies between twice the same paint is lettering, or the paint
    # itself where it covers the most.
    if len(stripes) == 3 and alike(stripes[0][1], stripes[2][1], 150):
        wide = stripes[2][0] - stripes[1][0] > 0.4
        stripes = [[0.0, stripes[1 if wide else 0][1]]]

    # The tailplane, in the view from ahead before the wing begins.
    behind = plan[tail:tail + int(0.35 * (nose - tail))].sum(1) / 2 / unit
    wide = np.nonzero(behind > 0.55 * span)[0]
    end = wide[0] - 1 if len(wide) else len(behind)
    off = int(r * unit) + 2
    tail_px = [tuple(plan_rgb[y, x]) for y in range(tail, tail + max(end, 1))
               for x in range(xs.min(), xs.max() + 1)
               if plan[y, x] and abs(x - mid) > off]
    half_tail = float(max(behind[:end], default=0.3 * span))
    standing = re.search(f"{T_TAIL}|{FINS}", keys["name"])

    # The fin: what rises over the fuselage at the tail, before the tip of
    # the farther wing does.  The farther half of the tailplane, or the fin
    # on it, is what rises highest where it stands on the fin or carries
    # fins.
    aft = range(x0, x0 + int(0.2 * (x1 - x0)))
    top = min(np.nonzero(drawn[:, x])[0][0] for x in aft if drawn[:, x].any())
    high = max((axis - top - (half_tail * roof if standing else 0))
               / sheets.side, r + 0.06)
    top = int(round(axis - high * sheets.side))
    # away from the tailplane, which is at one end of it
    clear = (0.5, 1.0) if re.search(T_TAIL, keys["name"]) else (0.0, 0.4)
    first, last = (int(top + at * (crown - top)) for at in clear)
    fin_px = [tuple(rgb[y, x]) for y in range(first + 1, last + 2)
              for x in aft if drawn[y, x]]
    # The livery on it, rather than the bare metal round it.
    labels, colours = clusters(fin_px or [(200, 200, 200)])
    fin_colour = next((c for i, c in enumerate(colours)
                       if max(c) - min(c) > 40
                       and (labels == i).mean() > 0.12), colours[0])

    def finned(y, x):
        return drawn[y, x] and (
            family_of(rgb[y, x]) == family_of(fin_colour)
            and np.abs(rgb[y, x] - fin_colour).sum() < 200)
    rows, lo, hi = [], x0, x0 + int(0.36 * (x1 - x0))
    for y in range(crown - 2, top - 1, -1):     # from the fuselage up
        on = np.array([x for x in range(lo, hi) if finned(y, x)], int)
        runs = [q for q in np.split(on, np.nonzero(np.diff(on) > 2)[0] + 1)
                if len(q) > 1]
        if runs:
            run = max(runs, key=len)
            lo, hi = max(run[0] - 4, 0), run[-1] + 3
            rows.append(((axis - y - 0.5) / sheets.side, run[-1] + 1, run[0]))
    fin = [round(float(high), 3), *(
        edges(rows, s_of) if len(rows) > 4 else
        [[-0.4, round(s0 + 0.2 * length, 3)],
         [-0.4, round(s0 + 0.06 * length, 3)]])]
    # The far half of the tailplane may run into its back edge.
    slope, at = fin[2]
    fin[2] = [min(max(slope, -1.2), 0.0),
              max(at + slope * r, s0 + 0.02 * length)
              - min(max(slope, -1.2), 0.0) * r]
    fin[2] = [round(v, 3) for v in fin[2]]

    # The edges of the tailplane, along the columns of the view from ahead.
    lift = high * sheets.side if re.search(T_TAIL, keys["name"]) \
        else 0.5 * r * sheets.side

    def along(y):
        """Where a point as high as the tailplane is on the row `y`."""
        return s0 + length - (nose + 1 - y - lift - 0.22 * r * sheets.side) \
            / roof
    rows = []
    for x in range(xs.min(), xs.max() + 1):
        place = abs(x + 0.5 - mid) / unit
        on = np.nonzero(plan[tail:tail + end, x])[0] + tail
        if off / unit < place < half_tail - 0.5 / unit and len(on):
            rows.append((place, on[-1] + 1, on[0]))
    tails = edges(rows, along) if len(rows) > 8 else [[0.0, 0.0]] * 2
    (la, lb), (ta, tb) = tails
    root, tip = lb - tb, (la - ta) * half_tail + lb - tb
    if root < 0.05 * length or not 0.15 * root < tip < 1.1 * root:
        # not a tailplane: the fin or the fuselage ran into it
        tails = [[-0.4, round(s0 + 0.13 * length, 3)],
                 [-0.2, round(s0 + 0.03 * length, 3)]]

    def painted(a, b, shine):
        """The paint of a part of the fuselage from the belly up, without
        the light that lies on it, which the model has of its own."""
        cols, high, deep = part(a, b)
        rows = []
        for y in range(high, min(int(high + deep), len(rgb))):
            px = [rgb[y, x] for x in cols if drawn[y, x]]
            # the median, for the windows are put on again
            rows.append([tuple(np.median(px, 0).astype(int)) if px else None])
        n = len(rows)
        rows = [[lit(c, 1 / (1 + shine * (sheen((k + 0.5) / n) - 1)))
                 if c and tuple(c) not in SPECIAL else c for c in row]
                for k, row in enumerate(rows[::-1])]
        return bands(rows, n, 7)

    def other_paints(spec):
        """As it is between wing and tail: engines may hide the nose."""
        yield {**spec, "paint": painted(0.24, 0.36, spec["shine"])}

    def other_leads(spec):
        """The front edge of the outer half, beside the engines."""
        outer = [i for i, p in enumerate(places) if p > 0.5 * span]
        lead = theil([places[i] for i in outer], [leads[i] for i in outer])
        yield {**spec, "lead": [round(v, 3) for v in lead]}

    def other_sterns(spec):
        """The tail in a paint of its own, as far as some ring of it."""
        for rings, b in ((2, 0.22), (4, 0.36)):
            paint = painted(b - 0.1, b, spec["shine"])
            if any(not alike(_at(paint, up), _at(spec["paint"], up), 150)
                   for up in (0.2, 0.5, 0.8)):
                yield {**spec, "stern": [rings, paint]}

    def windows(dim):
        return cabins(
            rgb, drawn, range(crown + 1, int(crown + 0.85 * thick)),
            np.arange(int(x0 + 0.12 * (x1 - x0)), int(x0 + 0.95 * (x1 - x0))),
            s_of, crown, thick, unit, dim)

    pods = fin_colour if max(fin_colour) - min(fin_colour) > 30 \
        else [150, 152, 156]
    spec = {
        "s": [round(s0, 3), round(s0 + length, 3)], "r": round(r, 3),
        "stern": None,
        "windows": windows(0.72), "wide": 1.0, "shape": ["full", "blunt"],
        "hump": hump,
        "lead": [round(v, 3) for v in lead],
        "trail": [round(v, 3) for v in trail],
        "span": round(span, 3), "rise": round(float(rise), 3),
        "wing": stripes,
        "tail": moved([round(half_tail, 3), *tails], 0.0, round(s0, 3)),
        "tail_colour": chosen(tail_px or row),
        "fin": fin,
        "fin_colour": fin_colour,
        "pod_colour": pods, "propeller": PROPELLERS[0]}
    spec = started(keys["name"], spec)
    build = partial(model, sheets.family, keys)
    views = drawn_views(sheets, keys, "emptyimage[%s]")
    # The strength of its light goes with how light its paint is.
    spec = max((levelled(build, views, {
        **spec, "shine": shine, "paint": painted(0.78, 0.95, shine)})
        for shine in (1.0, 0.7, 0.4, 0.15)), key=partial(fit, build, views))
    spec = levelled(build, views, fitted(build, views, spec, (
        other_leads, other_sterns, other_paints, other_girths, other_shapes,
        other_tails, other_pods, other_pod_colours,
        tried("propeller", *PROPELLERS))))
    # Its paint is right only now, and with it what is seen on the paint.
    return finished(sheets, keys, build, views, levelled(
        build, views, fitted(build, views, spec, (
            tried("windows", windows(0.8), windows(0.88)),))))
