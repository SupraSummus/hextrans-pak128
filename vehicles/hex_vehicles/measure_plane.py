"""The measuring of an aircraft (`measure.py`)."""
from __future__ import annotations

import re
from functools import partial

import numpy as np

from tools.threed.sprite_diff import drawn_views

from .plane import FINS, T_TAIL, mounted
from .reading import (Sheets, alike, bands, chosen, clusters, family_of,
                      fitted, tried)
from .scene import model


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


# What the two measured views of an aircraft hide: chord and sweep of the
# tailplane; the chords of the fin and its sweep; size of the engines' pods,
# how far before the wing and how far under it they hang.
other_tails = tried("tail", (0.07, 0.4), (0.07, 0.8), (0.09, 0.0),
                    (0.09, 0.8), (0.12, 0.0), (0.12, 0.4))
other_fins = tried("fin", (0.12, 0.04, 0.4), (0.12, 0.05, 0.9),
                   (0.16, 0.06, 0.9), (0.18, 0.09, 0.1), (0.20, 0.06, 0.6))


def other_whites(spec):
    """White a little whiter: the side a view shows may lie in shadow."""
    for more in (1.1, 1.2, 1.3):
        yield {**spec, "paint": [
            [a, b, c if c is None or family_of(c) or max(c) - min(c) > 24
             or min(c) < 130 else [min(int(v * more), 245) for v in c], runs]
            for a, b, c, runs in spec["paint"]]}


def other_pods(spec):
    for size in (0.45, 0.65, 0.9):
        for ahead in (0.05, 0.09, 0.13):
            for under in (1.1, 1.6):
                yield {**spec, "pods": [size, ahead, under]}


def other_pod_colours(spec):
    for colour in (spec["fin_colour"], [214, 214, 214], [150, 152, 156],
                   [70, 72, 78]):
        yield {**spec, "pod_colour": colour}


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
    _, crown, thick = back if front[2] > 1.4 * back[2] else front
    axis = crown + thick / 2
    on = np.nonzero(drawn[int(axis) - 1:int(axis) + 2].any(0))[0]
    x1 = on[-1] + 1
    length = (x1 - x0) / unit
    r = thick / unit / 2

    def s_of(x):
        return (x - (len(rgb) - sheets.cx)) / unit
    s0 = s_of(x0)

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

    # The tailplane, in the view from ahead before the wing begins.
    behind = plan[tail:tail + int(0.35 * (nose - tail))].sum(1) / 2 / unit
    wide = np.nonzero(behind > 0.55 * span)[0]
    end = wide[0] - 1 if len(wide) else len(behind)
    off = int(r * unit) + 2
    tail_px = [tuple(plan_rgb[y, x]) for y in range(tail, tail + max(end, 1))
               for x in range(xs.min(), xs.max() + 1)
               if plan[y, x] and abs(x - mid) > off]

    # The fin: what rises over the fuselage at the tail, before the tip of
    # the farther wing does.
    aft = range(x0, x0 + int(0.2 * (x1 - x0)))
    top = min(np.nonzero(drawn[:, x])[0][0] for x in aft if drawn[:, x].any())
    # The farther half of the tailplane, or the fin on it, is what rises
    # highest where it stands on the fin or carries fins.
    half_tail = float(max(behind[:end], default=0.3 * span))
    fin = (crown - top - (half_tail * roof if re.search(
        f"{T_TAIL}|{FINS}", keys["name"]) else 0)) / sheets.side
    fy = int(top + 0.4 * (crown - top))
    fin_px = [tuple(rgb[y, x]) for y in range(top + 1, fy + 2)
              for x in aft if drawn[y, x]]
    # The livery on it, rather than the bare metal round it.
    labels, colours = clusters(fin_px or [(200, 200, 200)])
    fin_colour = next((c for i, c in enumerate(colours)
                       if max(c) - min(c) > 40
                       and (labels == i).mean() > 0.12), colours[0])

    def painted(a, b):
        """The paint of a part of the fuselage from the belly up."""
        cols, high, deep = part(a, b)
        rows = []
        for y in range(high, min(int(high + deep), len(rgb))):
            px = [rgb[y, x] for x in cols if drawn[y, x]]
            # the median, for the windows are put on again
            rows.append([tuple(np.median(px, 0).astype(int)) if px else None])
        return bands(rows[::-1], len(rows), 7)

    def other_paints(spec):
        """As it is between wing and tail: engines may hide the nose."""
        yield {**spec, "paint": painted(0.24, 0.36)}

    def other_leads(spec):
        """The front edge of the outer half, beside the engines."""
        outer = [i for i, p in enumerate(places) if p > 0.5 * span]
        lead = theil([places[i] for i in outer], [leads[i] for i in outer])
        yield {**spec, "lead": [round(v, 3) for v in lead]}

    def other_sterns(spec):
        """The tail in a paint of its own, as far as some ring of it."""
        for rings, b in ((2, 0.22), (4, 0.36)):
            yield {**spec, "stern": [rings, painted(b - 0.1, b)]}

    pods = fin_colour if max(fin_colour) - min(fin_colour) > 30 \
        else [150, 152, 156]
    spec = {
        "s": [round(s0, 3), round(s0 + length, 3)], "r": round(r, 3),
        "paint": painted(0.78, 0.95), "stern": None,
        "windows": 1,
        "lead": [round(v, 3) for v in lead],
        "trail": [round(v, 3) for v in trail],
        "span": round(span, 3), "rise": round(float(rise), 3),
        "wing": stripes,
        "tail": [round(half_tail, 3), 0.09, 0.4],
        "tail_colour": chosen(tail_px or row),
        "fin": [round(float(fin), 3), 0.16, 0.06, 0.4],
        "fin_colour": fin_colour,
        "pods": [0.55, 0.05, 1.1], "pod_colour": pods, "propeller": None}
    return fitted(partial(model, sheets.family, keys),
                  drawn_views(sheets, keys, "emptyimage[%s]"), spec,
                  (other_leads, other_sterns, other_paints, other_whites,
                   tried("windows", 0), other_tails, other_fins, other_pods,
                   other_pod_colours, tried("propeller", [222, 214, 150],
                                            [226, 226, 222], [130, 134, 142])))
