"""Measure the parameters of the hex vehicles from their pak128 sheets.

    python3 -m vehicles.hex_vehicles.measure [--rev REV] [family ...]

Writes one `specs/<family>.json` per directory in `FAMILIES`, the sheets
taken from the commit `REV`, the last one that has them; the bake
(`scene.py`) reads only those files, never the sheets.

Two of the eight pak128 views show all that is measured, since a vehicle
seen from straight ahead or straight aside is an elevation of itself:
the camera (`render.SQUARE_VIEW`) draws a height `z` 78.8 px a unit above
the ground, then the roof 44.6 px a unit deep on top of it.

- `sw`, heading left: the left side and, above it, the roof.
- `se` and `nw`, heading down and up: the width, the front and the back.

What comes out is a `body`: the vehicle cut along its length into
sections, each a height at either end and the colours of its side and
roof as horizontal bands, a band having a colour and the stretches where
it has another one, such as windows, doors or wheels.  A colour of None is
a gap one sees through, between wheels.  Thin things over the roof
(`posts`: funnels, masts, pantographs) are told from it by a
morphological opening.

Lengths are in world units of the square camera, a tile's edge; the
position along the vehicle is counted forwards from the point the engine
moves (`documentation/moving-object-art.md` in the engine).
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from tools.threed.old_sheets import REPO, REV, git, sheet
from tools.threed.render import ELEV, PIXELS_PER_UNIT
from tools.threed.special_colours import PLAYER, SPECIAL, TRANSPARENT
from tools.threed.sprite_kit import CELLS

from .scene import FAMILIES

SPECS = Path(__file__).resolve().parent / "specs"
MAX_SECTIONS = 6


# --- The sheets -----------------------------------------------------------------

class Sheets:
    """The .dat objects and image cells of a directory at a commit."""

    def __init__(self, rev: str, family: str):
        self.rev, self.family = rev, family
        self.cell = FAMILIES[family]
        camera, _ = CELLS[self.cell]
        # px to a sample: a ship is large, and its parts are not finer
        self.grain = 2 if self.cell == 250 else 1
        self.cx, self.cy = camera.cx / self.grain, camera.cy / self.grain
        self.unit = float(PIXELS_PER_UNIT) / self.grain
        self.side = float(self.unit * np.cos(ELEV))    # a unit of height
        self.roof = float(self.unit * np.sin(ELEV))    # a unit of depth
        names = git("ls-tree", "-z", "--name-only", rev,
                    f"{family}/").decode().split("\0")
        self.names = {n.rsplit("/", 1)[-1].lower(): n for n in names if n}

    def objects(self):
        """The keys of each object that has direction images."""
        for low, name in sorted(self.names.items()):
            if not low.endswith(".dat"):
                continue
            text = git("show", f"{self.rev}:{name}").decode("latin-1")
            for block in re.split(r"(?m)^-.*$", text):
                keys = {k.lower().replace(" ", ""): v.strip() for k, v in
                        re.findall(r"(?m)^\s*([A-Za-z][^=#\n]*?)\s*="
                                   r"\s*(.*?)\s*$", block)}
                for k in [k for k in keys if "," in k]:
                    keys |= expanded(k, keys.pop(k))
                if "name" in keys and ("emptyimage[s]" in keys
                                       or "image[s]" in keys):
                    yield keys

    def view(self, ref: str):
        """`(rgb, drawn)` of the image `ref` names, drawn offset undone."""
        stem, row, col = ref.lstrip("> ").split(",")[0].rsplit(".", 2)
        n, r, c = self.cell, int(row), int(col)
        rgb = sheet(self.rev, self.names[stem.lower() + ".png"])[
            r * n:(r + 1) * n:self.grain, c * n:(c + 1) * n:self.grain]
        return rgb, (rgb != TRANSPARENT).any(-1)


def expanded(key: str, value: str) -> dict[str, str]:
    """`image[a,b]=x.0.<$0>` written out, `<$0>` counting the names."""
    head, names, tail = re.fullmatch(r"(.*?)\[([^\]]*,[^\]]*)\](.*)",
                                     key).groups()
    return {f"{head}[{n}]{tail}": value.replace("<$0>", str(i))
            for i, n in enumerate(names.split(","))}


# --- Colours --------------------------------------------------------------------

def family_of(rgb) -> tuple | None:
    """What a special colour is one of: a player ramp or itself."""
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
        fam = None if p is None else family_of(p)
        for i, g in enumerate(groups):
            if p is None or g["gap"]:
                same = p is None and g["gap"]
            elif fam or g["fam"]:
                same = fam == g["fam"]
            else:
                same = np.abs(np.mean(g["px"], 0) - p).sum() < 75
            if same:
                break
        else:
            groups.append({"gap": p is None, "fam": fam, "px": []})
            i = len(groups) - 1
        groups[i]["px"].append(p)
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
    return [int(round(c)) for c in np.mean(group["px"], 0)]


def alike(a, b, tol=45) -> bool:
    if a is None or b is None:
        return a is b
    fa, fb = family_of(a), family_of(b)
    return fa == fb if fa or fb else sum(abs(x - y) for x, y in zip(a, b)) < tol


# --- Bands ----------------------------------------------------------------------

GAP_ERROR = 120.0       # error of a pixel where one of two is a gap
BAND_COST = 9.0         # error a pixel a further band has to save


def band_of(rows):
    """The band that fits the pixel `rows` best, `(error, colour, other,
    stretches)`: each column gets one of two colours."""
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
            columns.append(tuple(np.mean(col, 0)))
    labels, colours = clusters(columns)
    share = np.bincount(labels, minlength=len(colours)) / n
    colour = colours[0]
    two = len(colours) > 1 and share[1] >= 0.08
    other = colours[1] if two else None
    on = [two and error(c, other) < error(c, colour) for c in columns]
    runs, start = [], None
    for x, o in enumerate([*on, False]):
        if o and start is None:
            start = x
        elif not o and start is not None:
            runs.append([round(start / n, 2), round(x / n, 2)])
            start = None
    err = sum(error(r[x], other if on[x] else colour)
              for r in rows for x in range(n))
    return err, colour, other if runs else None, runs


def error(a, b) -> float:
    if a is None or b is None:
        return 0.0 if a is b else GAP_ERROR
    return sum(abs(x - y) for x, y in zip(a, b)) / 3


def bands(rows, unit, most):
    """The pixel `rows`, `unit` of them to a world unit, as up to `most`
    bands `[from, to, colour, other, stretches]`, the split with the
    least error."""
    n = len(rows)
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


def sections(top, rgb, drawn, max_n):
    """Cut the columns of a side view where its outline or its colours
    change: the split into at most `max_n` runs of columns with the least
    error, a run's outline a line, its colours their mean."""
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
            fit = np.polyfit(x, t[a:b], 1)
            err = ((np.polyval(fit, x) - t[a:b]) ** 2).sum() * 6
            err += ((feat[a:b] - feat[a:b].mean(0)) ** 2).sum() / 9000
            cost[a, b] = err + 28
    best = [(0.0, [])] + [(np.inf, [])] * n
    for b in range(3, n + 1):
        for a in range(0, b - 2):
            c = best[a][0] + cost[a, b]
            if c < best[b][0] and len(best[a][1]) < max_n:
                best[b] = (c, best[a][1] + [(a, b)])
    return best[n][1] or [(0, n)]


def posts(thin, rgb, body_top, x0, s_of, ground):
    """Connected thin parts over the roof, as `(s0, s1, z0, z1, lean,
    colour)`; `lean` is 1 where it rises forwards, -1 backwards."""
    todo = {(y, x) for y, x in zip(*np.nonzero(thin))}
    out = []
    while todo:
        stack, part = [todo.pop()], []
        while stack:
            y, x = stack.pop()
            part.append((y, x))
            for q in [(y + dy, x + dx) for dy in (-2, -1, 0, 1, 2)
                      for dx in (-2, -1, 0, 1, 2)]:
                if q in todo:
                    todo.remove(q)
                    stack.append(q)
        ys, xs = np.array(part).T
        h = ys.max() - ys.min() + 1
        if h < 3 or len(part) < 4:
            continue
        colours = [tuple(rgb[y, x]) for y, x in part]
        _, cols = clusters(colours)
        lean = 0
        if len(part) > 5 and xs.std() > 0:
            r = np.corrcoef(xs, -ys)[0, 1]
            lean = int(np.sign(r)) if abs(r) > 0.6 else 0
        out.append([round(s_of(xs.min()), 3), round(s_of(xs.max() + 1), 3),
                    int(ground - ys.max()), int(ground - ys.min() + 1),
                    lean, cols[0]])
    return out


def measure_body(sheets: Sheets, side_ref, front_ref, back_ref, *,
                 max_n=MAX_SECTIONS) -> dict | None:
    rgb, drawn = sheets.view(side_ref)
    f_rgb, f_drawn = sheets.view(front_ref)
    b_rgb, b_drawn = sheets.view(back_ref)
    if not drawn.any():
        return None
    width = width_of(f_drawn, sheets.unit) if f_drawn.any() else 0.12
    # front to the right, so that columns count forwards
    rgb, drawn = rgb[:, ::-1], drawn[:, ::-1]

    def s_of(x):
        return (x - (len(rgb) - sheets.cx)) / sheets.unit

    body = opened(drawn, 2, 5)
    solid = body.any(0)
    if solid.sum() < 6:
        body, solid = drawn, drawn.any(0)
    x0, x1 = np.nonzero(solid)[0][[0, -1]]
    x1 += 1
    ground = np.nonzero(drawn.any(1))[0][-1]
    if ground - np.nonzero(body.any(1))[0][-1] > 3:
        ground = np.nonzero(body.any(1))[0][-1]
    # a drawbar is thinner than the opening keeps
    top = np.array([np.nonzero((body if body[:, x].any() else drawn)[
        :ground + 1, x])[0][0] if drawn[:ground + 1, x].any() else ground
        for x in range(x0, x1)])
    roof_px = width * sheets.roof
    lift = (sheets.cy + roof_px / 2 - (ground + 1)) / sheets.side

    out = []
    for a, b in sections(top, rgb[:, x0:x1], drawn[:, x0:x1], max_n):
        xs = np.arange(a, b)
        fit = np.polyfit(xs, top[a:b], 1) if b - a > 3 else (0, top[a:b].mean())
        h = [(ground + 1 - np.polyval(fit, x) - roof_px) / sheets.side
             for x in (a, b - 1)]
        rise = max(int(round((ground + 1 - np.median(top[a:b])))), 1)
        n_side = min(max(int(round(rise - roof_px)), 1), rise)
        # Under a sloping outline the roof's rows follow it, and a column of
        # the side that ends early goes on with its last pixel.
        rows = []
        for k in range(rise):
            row = []
            for x in range(a, b):
                own = ground + 1 - top[x]
                j = max(min(k, own - (rise - n_side) - 1), 0) if k < n_side \
                    else max(own - (rise - k), 0)
                y = ground - j
                row.append(tuple(rgb[y, x0 + x]) if drawn[y, x0 + x] else None)
            rows.append(row)
        side = bands(rows[:n_side], sheets.side, 5)
        roof = bands(rows[n_side:], sheets.roof, 3) if rise > n_side else \
            [[0, round(width, 3), side[-1][2], None, []]]
        out.append({"s": [round(s_of(x0 + a), 3), round(s_of(x0 + b), 3)],
                    "h": [round(max(v, 0.02), 3) for v in h],
                    "side": side, "roof": roof})
    thin = drawn & ~body
    for i, x in enumerate(range(x0, x1)):
        thin[top[i]:, x] = False
    return {"w": round(width, 3), "z": round(lift, 3), "sections": out,
            "front": face(sheets, f_rgb, f_drawn, height_near(out[::-1])),
            "back": face(sheets, b_rgb, b_drawn, height_near(out)),
            "posts": [[a, b, round((lo - roof_px / 2) / sheets.side, 3),
                       round((hi - roof_px / 2) / sheets.side, 3), lean, c]
                      for a, b, lo, hi, lean, c in
                      posts(thin, rgb, top, x0, s_of, ground)]}


def height_near(secs) -> float:
    """Height of the wall seen from the end where `secs` begin: past
    buffers and a low bonnet, what stands next behind them."""
    end = secs[0]["s"]
    return max(max(s["h"]) for s in secs
               if min(abs(a - b) for a in end for b in s["s"]) < 0.06)


def face(sheets, rgb, drawn, height):
    """The bands of the end of the vehicle that a view along it shows,
    from the ground up to `height`; stretches run from left to right."""
    if not drawn.any():
        return []
    solid = opened(drawn, 2, 4)
    ys, xs = np.nonzero(solid if solid.any() else drawn)
    ground, lo, hi = ys.max(), xs.min(), xs.max() + 1
    n = max(int(round(height * sheets.side)), 2)
    rows = [[tuple(rgb[ground - k, x]) if drawn[ground - k, x] else None
             for x in range(lo, hi)] for k in range(min(n, ground))]
    return bands(rows, sheets.side, 4)


# --- Aircraft -------------------------------------------------------------------

def theil(x, y):
    """The line `y = a x + b` through most of the points."""
    slopes = [(y[j] - y[i]) / (x[j] - x[i])
              for i in range(len(x)) for j in range(i + 3, len(x))]
    a = float(np.median(slopes)) if slopes else 0.0
    return a, float(np.median(np.asarray(y) - a * np.asarray(x)))


def measure_plane(sheets: Sheets, side_ref, front_ref) -> dict:
    """An aircraft, from the view of its left side and the one from ahead,
    which shows its plan: the fuselage, the edges of the wing and of the
    tailplane as lines, the fin and the paint."""
    rgb, drawn = sheets.view(side_ref)
    rgb, drawn = rgb[:, ::-1], drawn[:, ::-1]
    plan_rgb, plan = sheets.view(front_ref)
    unit, roof = sheets.unit, sheets.roof
    ys, xs = np.nonzero(plan)
    mid = (xs.min() + xs.max() + 1) / 2
    # the nose is on the axis: the wing of an old one reaches lower
    nose, tail = np.nonzero(plan[:, int(mid)])[0].max(), ys.min()
    cols = np.nonzero(drawn.sum(0) >= 3)[0]
    x0, x1 = cols[0], cols[-1] + 1
    ahead = list(range(x1 - int(0.22 * (x1 - x0)), x1 - 6))
    # A round fuselage is as high on the screen as it is thick.
    r = float(np.percentile(drawn[:, ahead].sum(0), 30)) / unit / 2
    length = (x1 - x0) / unit
    s0 = (x0 - (len(rgb) - sheets.cx)) / unit

    # A column of the plan beside the fuselage crosses the wing, and near
    # the tail the tailplane: its runs, from the tail forwards.
    def runs(x):
        on = np.nonzero(plan[:, x])[0]
        return np.split(on, np.nonzero(np.diff(on) > 1)[0] + 1) \
            if len(on) else []
    wing, half = [], 0.0
    span = (xs.max() + 1 - xs.min()) / 2
    for d in range(int(r * unit) + 3, int(span)):
        for x in (int(mid + d), int(mid - d - 1)):
            if not 0 <= x < plan.shape[1]:
                continue
            rs = runs(x)
            if rs:
                w = max(rs, key=len)
                wing.append((d / unit, w[-1], w[0]))
    d = [w[0] for w in wing]
    lead_a, lead_b = theil(d, [w[1] / roof for w in wing])
    trail_a, trail_b = theil(d, [w[2] / roof for w in wing])
    # The plan's row of a point at the height of the wing: the nose stands
    # at `s0 + length`.
    row0 = (nose - r * unit) / roof - (s0 + length)
    tail_rows = plan[tail:tail + int(0.35 * (nose - tail))]
    half_tail = [row.sum() / 2 / unit for row in tail_rows]
    wing_top = min(w[2] for w in wing)
    clear = [h for y, h in enumerate(half_tail, tail) if y < wing_top - 1]

    # The fin: what rises over the fuselage at the tail.
    back = [np.nonzero(drawn[:, x])[0][0] for x in range(x0, x0 + int(
        0.3 * (x1 - x0))) if drawn[:, x].any()]
    crown = np.median([np.nonzero(drawn[:, x])[0][0] for x in ahead])
    fin = (crown - min(back)) / sheets.side
    fy = int(min(back) + 0.4 * (crown - min(back)))
    fin_px = [tuple(rgb[y, x]) for y in range(min(back) + 1, fy + 2)
              for x in range(x0, x0 + int(0.3 * (x1 - x0))) if drawn[y, x]]
    # The livery on it, rather than the bare metal round it.
    labels, colours = clusters(fin_px or [(200, 200, 200)])
    fin_colour = next((c for i, c in enumerate(colours)
                       if max(c) - min(c) > 40
                       and (labels == i).mean() > 0.12), colours[0])

    rows = []
    for k in range(int(2 * r * unit)):
        y = int(crown + k)
        rows.append([tuple(rgb[y, x])
                     if y < len(rgb) and drawn[y, x] else None
                     for x in ahead])
    paint = bands(rows[::-1], len(rows), 5)
    wing_px = [tuple(plan_rgb[(w[1] + w[2]) // 2, int(mid + w[0] * unit)])
               for w in wing[::2] if mid + w[0] * unit < plan.shape[1]]
    return {
        "s": [round(s0, 3), round(s0 + length, 3)], "r": round(r, 3),
        "lead": [round(lead_a, 3), round(lead_b - row0, 3)],
        "trail": [round(trail_a, 3), round(trail_b - row0, 3)],
        "span": round(span / unit, 3),
        "tail": round(max(clear, default=0.3 * span / unit), 3),
        "fin": round(float(fin), 3), "fin_colour": fin_colour,
        "wing_colour": clusters(wing_px)[1][0], "paint": paint}


# --- Objects --------------------------------------------------------------------

def freights(keys) -> list[str]:
    """The prefixes of an object's image keys, one per state it is drawn
    in: empty, then each freight."""
    if "image[s]" in keys:
        return ["image"]
    many = [f"freightimage[{i}]" for i in range(127)
            if f"freightimage[{i}][s]" in keys]
    return ["emptyimage"] + (many or (["freightimage"]
                                      if "freightimage[s]" in keys else []))


def measure(sheets: Sheets, keys) -> dict:
    states = {}
    if sheets.family == "vehicles/airplanes":
        return {"name": keys["name"], "states": {"emptyimage": measure_plane(
            sheets, keys["emptyimage[sw]"], keys["emptyimage[se]"])}}
    for prefix in freights(keys):
        side = keys[f"{prefix}[sw]"]
        front = keys[f"{prefix}[se]"]
        back = keys.get(f"{prefix}[nw]", front)
        states[prefix] = measure_body(sheets, side, front, back)
    return {"name": keys["name"], "states": states}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rev", default=REV)
    ap.add_argument("families", nargs="*", default=list(FAMILIES))
    args = ap.parse_args()
    SPECS.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        for family in args.families:
            sheets = Sheets(args.rev, family)
            specs = list(pool.map(measure, repeat(sheets), sheets.objects(),
                                  chunksize=8))
            path = SPECS / (family.rsplit("/", 1)[-1] + ".json")
            path.write_text("[\n" + ",\n".join(
                json.dumps(s, separators=(",", ":")) for s in specs) + "\n]\n")
            print(f"{path.relative_to(REPO)}: {len(specs)}")


if __name__ == "__main__":
    main()
