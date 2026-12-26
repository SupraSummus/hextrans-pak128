"""Finds the measures of the shapes in a table (`scene.TABLES`)
that look most like pak128's drawings, and the paints of each
vehicle.  One without a start in `kinds.STARTS` has its numbers from a
person; only the light on it and its paints are looked for.

    python3 -m vehicles.hex_vehicles.fit TABLE [NAME ...]

Writes `specs/TABLE.json`, or into it only the shapes named, from the
sheets of the last commit that has them.  A shape starts as `kinds.STARTS`
says, and one measure at a time moves a step as long as the picture gets
better, but no further than leaves a wheel a wheel and a window a window,
and never past its neighbour (`kinds.ORDERS`).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from tools.threed.old_sheets import Directory
from tools.threed.special_colours import LAMPS, LAMP_RED as RED, PLAYER
from tools.threed.sprite_diff import drawn_views

from . import heads, kinds, parts
from .kinds import ACROSS, ORDERS
from .scene import FAMILIES, HERE, TABLES

STARTS = kinds.STARTS | heads.STARTS
SKY = -1000.0
HEADS = [c for c in LAMPS if len(set(c)) > 1 and c != RED]
LIGHT = {"side_away": 0.85, "side_facing": 1.05,
         "end_away": 0.85, "end_facing": 1.05}


def laid(view, box):
    """The drawing where it overlaps `box` most."""
    a, b = (np.fft.rfft2(m) for m in (view[..., 3] > 0, box))
    both = np.fft.irfft2(b * np.conj(a), box.shape).round()
    dy, dx = np.unravel_index(both.argmax(), both.shape)
    return np.roll(view, (dy, dx), (0, 1))


def off(a, b):
    """How unlike two pictures are in each pixel, from 0 to 1."""
    return np.minimum(np.abs(a - b).sum(-1) / 210, 1)


def nearest(a, b):
    """The same against the most like of the nine pixels round it in `b`."""
    return np.min([off(a, np.roll(b, (dy, dx), (0, 1)))
                   for dy in (0, -1, 1) for dx in (0, -1, 1)], 0)


def usual(pixels, light):
    """The paint of `pixels` in that `light`, one of a player's
    colours if most of them are."""
    paint = np.median(pixels / light[:, None], 0)
    for ramp in np.array(PLAYER):
        if (pixels[:, None] == ramp).all(-1).any(-1).mean() > 0.5:
            return ramp[np.abs(ramp - paint).sum(-1).argmin()].astype(float)
    return paint


def canvas(view, size):
    ys, xs = np.nonzero(view[..., 3])
    cut = view[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    out = np.zeros((size, size, 4), np.uint8)
    out[:cut.shape[0], :cut.shape[1]] = cut
    return out


def start(kind, views) -> tuple[dict, dict]:
    """The measures to begin with, and how far each may go."""
    if kind not in STARTS:
        return LIGHT, dict.fromkeys(LIGHT, 0.4)
    # The two sides are not drawn in one place.  A head is placed by the
    # one that `measure.py` places the coaches behind it by.
    side = views["sw"][:, ::-1] if kind in heads.STARTS or "ne" not in views \
        else views["ne"]
    side, end = (view[..., 3] > 0 for view in (side, views["se"]))
    xs, ys = (np.nonzero(side.any(k))[0] for k in (0, 1))
    s0, s1 = (int(x) - side.shape[1] // 2 for x in (xs[0], xs[-1] + 1))
    wide = float(np.percentile(end.sum(1)[end.any(1)], 75))
    high = len(ys) - wide / 2       # above the wall one sees the roof
    along, up, wheel = STARTS[kind]
    at = {**{k: s0 + v * (s1 - s0) for k, v in along.items()},
          **{k: v * high for k, v in up.items()},
          **{k: v * wide for k, v in ACROSS.items()},
          "wheel": wheel, "sill": 1.5}
    reach = {**dict.fromkeys(at, 1.0), **dict.fromkeys(along, 4.0),
             "wheel": 0.5}
    if kind in heads.STARTS:      # its coats are counted from them
        reach |= {"tail": 0, "nose": 0, "wide": 0}
    return ({k: round(2 * v) / 2 for k, v in at.items()} | LIGHT,
            reach | dict.fromkeys(LIGHT, 0.4))


class Fit:
    def __init__(self, shape, cars):
        """`cars`: name -> its drawings by heading, all of one shape."""
        self.shape = shape
        self.start, self.reach = start(shape.kind, cars[shape.names[0]])
        self.now = dict(self.start)
        self.size = 16 + max(np.ptp(x) + 1 for views in cars.values()
                             for v in views.values()
                             for x in np.nonzero(v[..., 3])) // 8 * 8 + 8
        self.cars = {name: {h: canvas(v, self.size)
                            for h, v in views.items()}
                     for name, views in cars.items()}
        self.heads = {name: self.head(views) for name, views in cars.items()}

    @staticmethod
    def head(views):
        """The colour of the lamps in front."""
        seen = np.concatenate([v[v[..., 3] > 0][:, :3]
                               for v in views.values()])
        many = [(seen == c).all(-1).sum() for c in HEADS]
        return HEADS[int(np.argmax(many))] if max(many) else None

    def look(self, measures):
        """Which part shows in each pixel of each view, and how light."""
        spec = self.shape.spec(measures, {})
        self.roles = list(dict.fromkeys(
            p[0] for p in spec["parts"] if not p[0].startswith("load")))
        body = parts.build(spec | {"paints": {
            r: (i, 150, 0) for i, r in enumerate(self.roles)}})
        shown = body.shown
        body.shown = lambda paint, *how: (
            paint[0], shown((150, 150, 150), *how)[0], 0)
        out = {h: body.draw_square(h, self.size) for h in
               next(iter(self.cars.values()))}
        return {h: (np.where(v[..., 3] > 0, v[..., 0].astype(int), -1),
                    v[..., 1] / 150) for h, v in out.items()}

    def lay(self):
        seen = self.look(self.now)
        self.cars = {name: {h: laid(v, seen[h][0] >= 0)
                            for h, v in views.items()}
                     for name, views in self.cars.items()}
        self.refs = {name: {h: np.where(v[..., 3:] > 0, v[..., :3], SKY)
                            for h, v in views.items()}
                     for name, views in self.cars.items()}

    def paints(self, name, seen):
        """The usual colour of the drawing where each part shows."""
        on = np.stack([seen[h][0] for h in seen])
        light = np.stack([seen[h][1] for h in seen])
        ref = np.stack([self.refs[name][h] for h in seen])
        grey = np.ptp(ref, -1) < 25
        # Rubber and steel have no colour, and a wheel is so small that
        # half of what is drawn there may be the body.
        only = {"hub": grey, "tyre": grey & (ref.max(-1) < 120)}
        none = {"tyre": 0.0}
        out = {}
        for i, role in enumerate(self.roles):
            here = (on == i) & (ref[..., 0] > SKY)
            many = here.sum()
            here &= only.get(role, True)
            out[role] = usual(ref[here], light[here]) \
                if here.sum() > many / 4 else np.full(3, none.get(role, 80.0))
        out["red"] = np.array(RED, float)
        if self.heads[name]:
            out["head"] = np.array(self.heads[name], float)
        out |= {k: np.array(v, float) for k, v in self.shape.known.items()}
        return {k: np.clip(v, 0, 255) for k, v in out.items()}

    def error(self, measures) -> float:
        seen, out = self.look(measures), []
        for name, refs in self.refs.items():
            paints = self.paints(name, seen)
            table = np.array([np.atleast_2d(paints[r]).mean(0)
                              for r in self.roles] + [[SKY] * 3])
            glow = np.array([r in ("red", "head") for r in self.roles]
                            + [True])
            for h, ref in refs.items():
                on, light = seen[h]
                got = table[on] * np.where(glow[on], 1, light)[..., None]
                n = (ref[..., 0] > SKY).sum()
                out.append((off(got, ref) + nearest(got, ref)
                            + nearest(ref, got)).sum() / n)
        return float(np.mean(out))

    def allowed(self, measures) -> bool:
        ranks = [[measures[k] for k in order if k in measures]
                 for order in ORDERS]
        return all(r == sorted(r) for r in ranks) and all(
            abs(v - self.start[k]) <= self.reach[k] + 1e-6
            for k, v in measures.items())

    def run(self):
        self.lay()
        for step in (1.0, 0.5, 0.5):
            self.lay()
            best = self.error(self.now)
            better = True
            while better:
                better = False
                for k in self.now:
                    for by in (step, -step):
                        by *= 0.1 if k in LIGHT else 1
                        while self.allowed(new := self.now | {
                                k: round(self.now[k] + by, 2)}):
                            e = self.error(new)
                            if e >= best - 1e-4:
                                break
                            self.now, best, better = new, e, True
        return self

    def found(self) -> dict:
        seen = self.look(self.now)
        return {"measures": self.now, "paints": {
            name: {r: np.array(p, int).tolist()
                   for r, p in self.paints(name, seen).items()}
            for name in self.cars}}


def fitted(table: str, i: int) -> dict:
    """What the `i`th shape of a table, which another process looks up,
    comes to."""
    table = TABLES[table]
    shape = table.shapes[i]
    old = Directory(table.family, FAMILIES[table.family])
    return Fit(shape, {k["name"]: drawn_views(old, k, table.key + "[%s]")
                       for k in old.objects()
                       if k.get("name") in shape.names}).run().found()


def written(found) -> str:
    """A line for the measures of a shape and one for each car."""
    return "{\n" + ",\n".join(
        f' "{first}": {{\n  "measures": {json.dumps(f["measures"])},\n'
        '  "paints": {\n' + ",\n".join(
            f'   "{name}": {json.dumps(p)}'
            for name, p in f["paints"].items()) + "}}"
        for first, f in found.items()) + "}\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("table", choices=TABLES)
    ap.add_argument("names", nargs="*", metavar="NAME")
    ap.add_argument("-j", "--jobs", type=int)
    a = ap.parse_args()
    table, specs = TABLES[a.table], HERE / "specs" / f"{a.table}.json"
    found = json.loads(specs.read_text()) if a.names else {}
    todo = [i for i, s in enumerate(table.shapes)
            if not a.names or set(a.names) & set(s.names)]
    with ProcessPoolExecutor(a.jobs) as pool:
        found |= {table.shapes[i].names[0]: f for i, f in zip(
            todo, pool.map(partial(fitted, a.table), todo))}
    specs.write_text(written({s.names[0]: found[s.names[0]]
                              for s in table.shapes}))


if __name__ == "__main__":
    main()
