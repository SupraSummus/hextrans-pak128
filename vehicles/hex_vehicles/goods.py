"""The shape that a body has for its goods, which the outline of a closed
one does not tell: `measure.py` fits what follows from the freight of the
`.dat` to the views of the empty vehicle."""
from __future__ import annotations

import itertools
import re
from functools import partial

import numpy as np

from tools.threed.render import ELEV
from tools.threed.sprite_diff import drawn_views

from .body import flat
from .reading import Laid, Sheets, chosen, clusters, fit
from .scene import model

# Goods that lie in an open body, and that may travel in a tank.
DUMPED, POURED = ("kohle", "grain"), ("milk", "cement", "concrete")
# A body of the shape its goods ask for may lie this much worse over the
# drawings than a closed box, whose paint is of what was drawn inside.
SLACK = 0.1
LIDS = 0.0             # the same of grain on a train, which may be covered
# Barges that are a hold open from this share of their length to the bow;
# the holds of the other ships are shut.
HOLDS, HOLD = "MHz-[CP]11C", 0.26


def refined(sheets: Sheets, keys, side, spec) -> dict:
    """The `spec` of what carries goods, empty and seen from the left
    `side`, with the shape its body has for them: open for coal, round
    vessels in a row or a tank for what is poured."""
    goods = keys.get("freight", "").lower()
    if "deck" in spec or goods not in (*DUMPED, *POURED):
        return spec
    build = partial(model, sheets.family, keys)
    views = drawn_views(sheets, keys, "emptyimage[%s]")

    def shaped(spec, others, slack):
        """The best of the `others` unless `spec` is better by `slack`."""
        others = [(fit(build, views, other), i, other)
                  for i, other in enumerate(others)]
        best = max(others, default=None)
        return best[2] if best and best[0] > fit(build, views, spec) - slack \
            else spec
    if goods in DUMPED:
        lid = goods == "grain" and not sheets.road
        return shaped(spec, other_beds(spec), LIDS if lid else SLACK)
    vats = shaped(spec, other_vats(side, sheets, spec), SLACK)
    return vats if vats is not spec else \
        shaped(spec, [{**spec, "round": level(spec)}], 0.0)


def level(spec) -> list[int]:
    """The longest section and those as high as it."""
    longest = max(spec["sections"], key=lambda sec: sec["s"][1] - sec["s"][0])
    return [i for i, sec in enumerate(spec["sections"])
            if abs(max(sec["h"]) - max(longest["h"])) < 0.015]


def other_beds(spec):
    """Open on top: a load or a floor lies lower than the boards round
    it."""
    own = level(spec)
    height = max(spec["sections"][own[0]]["h"])
    for deep in (0.03, 0.045, 0.06, 0.08):
        if deep > height - 0.015:
            break
        yield {**spec, "sections": [
            {**sec, "bed": deep} if i in own else sec
            for i, sec in enumerate(spec["sections"])]}


def with_hold(name: str, build, views, spec) -> dict:
    """The `spec` of a ship, of the barges in `HOLDS` with their hold: its
    floor, its walls and its rim in the paint they have in the views."""
    if not re.search(HOLDS, name):
        return spec
    secs = spec["sections"]
    s0, s1 = secs[0]["s"][0], secs[-1]["s"][1]
    start = round(s0 + HOLD * (s1 - s0), 3)
    longest = max(secs, key=lambda sec: sec["s"][1] - sec["s"][0])
    deck, w = max(longest["h"]), spec["w"]
    before = [{**sec, "s": [sec["s"][0], min(sec["s"][1], start)]}
              for sec in secs if sec["s"][0] < start - 0.02]
    before[-1]["s"][1] = start
    # the far rim is no rigging
    far = deck + w / 2 * float(np.tan(ELEV))
    rig = [q for q in spec["rig"] if q[1] < start + 0.02 or q[3] > far + 0.05]

    def opened(deep, floor, wall, rim):
        return {**spec, "deck": deck, "plan": ["square", "square"],
                "rig": rig, "sections": [*before, {
                    **longest, "s": [start, s1], "h": [deck, deck],
                    "bed": deep, "rim": rim, "roof": [
                        [0.0, 0.7, floor, []], [0.7, 1.0, wall, []]]}]}

    def seen(headings, places):
        """What the views have there, the places on the left mirrored."""
        return [px for h, way in headings for row in
                Laid(views[h], build(spec), h).at(
                    [[(s, way * p, z) for s, p, z in places]])
                for px in row if px]
    along = np.linspace(start + 0.1, s1 - 0.1, 30)
    ends, sides = (("se", 1), ("nw", 1)), (("sw", 1), ("ne", -1))
    wall = chosen(seen(sides, [(s, 0.01 - w / 2, deck - 0.02) for s in along]))
    # posts stand on the rim, in another paint than its boards
    labels, paints = clusters(seen(sides, [
        (s, w / 2 - 0.005, deck + up) for s in along
        for up in (-0.015, 0.0, 0.015, 0.03)]))
    rim = max((c for i, c in enumerate(paints) if (labels == i).mean() > 0.07),
              key=lambda c: sum(abs(x - y) for x, y in zip(c, wall)))
    found = [opened(deep, chosen(seen(ends, [
        (s, p, deck - deep) for s in along for p in (-0.05, 0.0, 0.05)])),
        wall, rim) for deep in (0.06, 0.08, 0.1)]
    return max(found, key=partial(fit, build, views))


def crowns(top) -> list[tuple[int, int]]:
    """The columns of each of a row of humps in the outline `top`, rows
    counted downwards, if they are like one another; a cab at either end
    may be higher."""
    n = len(top)
    for a, b in ((0, n), (0, 3 * n // 4), (n // 4, n)):
        if out := humps_of(np.asarray(top[a:b])):
            return [(a + x, a + y) for x, y in out]
    return []


def humps_of(top) -> list[tuple[int, int]]:
    peak = top.min()
    out, x = [], 0
    while x < len(top):
        a = x
        while x < len(top) and top[x] <= peak + 1:
            x += 1
        if x > a:
            out.append((a, x))
        x += 1
    if len(out) < 2 or any(     # round, not a flat floor between stakes
            b - a > 0.87 * (out[1][0] - out[0][0]) for a, b in out) or any(
            top[b:c].max() < peak + 2 for (_, b), (c, _) in zip(out, out[1:])):
        return []
    mids = [(a + b) / 2 for a, b in out]
    steps = np.diff(mids)
    return out if steps.min() > 6 and steps.max() < 1.15 * steps.min() else []


def other_vats(side, sheets: Sheets, spec):
    """Round vessels in a row on a flat wagon, where the outline has as
    many humps; a cab before them stays."""
    if not (humps := crowns(side.top)):
        return
    mids = [(a + b) / 2 for a, b in humps]
    step = float(np.mean(np.diff(mids)))
    top = min(side.top[a:b].min() for a, b in humps)
    back, front = (side.s_of(side.x0 + m)
                   for m in (mids[0] - step / 2, mids[-1] + step / 2))
    secs = [(sum(sec["s"]) / 2, sec) for sec in spec["sections"]]
    behind = [sec for s, sec in secs if s < back]
    under = [sec for s, sec in secs if back <= s <= front]
    before = [sec for s, sec in secs if s > front]
    if not under:
        return

    def paint(y0, y1, middles, wide):
        """The mean colour between two rows, round some columns."""
        px = [side.rgb[y, side.x0 + x]
              for y in range(int(y0), max(int(y1), int(y0) + 1))
              for m in middles for x in range(int(m - wide), int(m + wide) + 1)
              if side.drawn[y, side.x0 + x]]
        return [int(v) for v in np.mean(px, 0)] if px else None

    def shades(y1):
        """The colours of all the vessels down to the row `y1`, in equal
        shares from dark to light."""
        half = (y1 - top) / 2
        px = np.array([side.rgb[y, side.x0 + x] for y in range(top, int(y1))
                       for m in mids
                       for x in range(int(m - step / 2), int(m + step / 2))
                       if side.drawn[y, side.x0 + x]
                       and np.hypot((x - m) / (0.48 * step),
                                    (y + 0.5 - top - half) / half) < 1])
        px = px[np.argsort(px.sum(-1), kind="stable")]
        return [[int(v) for v in part.mean(0)]
                for part in np.array_split(px, 10)]

    # how high the crowns reach over the middle of the ground, on the screen
    reach = (side.ground + 1 - top) / sheets.unit \
        - spec["w"] / 2 * np.sin(ELEV)
    sizes = []      # width, length, foot, half the height
    for share in (0.86, 1.0, 1.08):
        long = share * step / sheets.unit
        # a ball looks as high as it is, wherever one stands
        foot = (reach - long / 2) / np.cos(ELEV) - long / 2
        if foot > 0.01:
            sizes.append((long, long, foot, long / 2))
        for wide, foot in itertools.product((0.8, 0.95), (0.03, 0.045, 0.06)):
            half = wide * spec["w"] / 2
            up = next((c for c in np.arange(0.01, 0.2, 0.001)
                       if (foot + c) * np.cos(ELEV)
                       + np.hypot(c * np.cos(ELEV), half * np.sin(ELEV))
                       >= reach), None)
            if up:
                sizes.append((2 * half, long, foot, up))
    for wide, long, foot, up in sizes:
        rows = np.linspace(side.ground - foot * sheets.side, top, 6)
        colours = [paint(rows[1], rows[0], mids, step / 5), *shades(rows[0])]
        floor = paint(rows[0] - 1, rows[0], [m + step / 2 for m in mids[:-1]],
                      0)
        yield {**spec, "sections": [
                    *behind, *flat(under, round(max(foot, 0.03), 3), floor),
                    *before],
               "vats": [[round(side.s_of(side.x0 + m), 3), 0.0,
                         round(long, 3), round(wide, 3), round(foot, 3),
                         round(float(foot + 2 * up), 3), colours]
                        for m in mids]}
