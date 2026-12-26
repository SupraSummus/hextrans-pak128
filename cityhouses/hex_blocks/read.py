"""Read the pak128 blocks of flats from their sheets.

    python3 -m cityhouses.hex_blocks.read [NAME ...] [-j 3]

Writes `specs.json`: of each block the plan, roof and balconies whose
drawing comes closest to the original, and the paint of every part, from all
pixels of the four views that show it (`flats.py` says what a spec holds).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from tools.threed.building_kit import WHITEST
from tools.threed.city_specs import write
from tools.threed.old_sheets import REPO
from tools.threed.render import Material
from tools.threed.square_diff import pair, score

from .flats import PARTS
from .scene import FAMILY, buildings, square_view

VIEWS = 0, 1, 2, 3
FEW = 12            # pixels are not enough to tell a colour


def common_colour(rgb) -> np.ndarray:
    """The one that most of `rgb` are near to: not a mixture of the light
    and the dark side of a frame."""
    some = rgb[::max(1, len(rgb) // 40)]
    near = np.abs(rgb[:, None] - some).sum(-1) < 75
    return rgb[near[:, near.sum(0).argmax()]].mean(0)


def rgb_of(colours) -> list[int]:
    """The paint that has the `(rgb, light, weight)` best."""
    up = sum(w * k * np.asarray(c) for c, k, w in colours)
    c = up / sum(w * k * k for _, k, w in colours)
    return [int(round(v)) for v in c * min(1, WHITEST / max(c.max(), 1))]


def plans(name: str):
    """What a block of this name may look like.  The names count levels from
    19, and every six add a storey."""
    storeys = 3 + (int(name.rsplit("_", 1)[1]) - 19) // 6
    for kind, turned in (("boxes", False), ("boxes", True),
                         ("loggias", False),
                         ("terraces", False), ("terraces", True),
                         ("oriels", False), ("oriels", True),
                         ("piers", False), ("piers", True)):
        yield {"kind": kind, "turned": turned, "storeys": storeys,
               "roof": "flat", "closed": True, "top": (1, 1)}


def bright(share: float, rgb) -> np.ndarray:
    """The mean of the brightest `share`."""
    top = np.argsort(rgb.sum(1), kind="stable")[-round(share * len(rgb)):]
    return rgb[top].mean(0)


# A part has the colour that most of it has, but a rim fades into the roof
# behind and the wall before it,
PICK = {"rim": partial(bright, 0.5), "edge": partial(bright, 0.2)}
# and these are mixed with other parts or the dark, so what is `ALIKE` to
# those is left out, if a `SHARE` is left.
BESIDE = {"frame": ("glass", "shaded", "wall", "accent", "dark"),
          "lattice": ("glass", "shaded", "wall", "dark"),
          "rail": ("floor", "wall", "accent")}
ALIKE = 80
SHARE = 0.15


def seen(path: str, spec: dict, view: int, paint: dict, glow: float = 0.0):
    """`(original, model)`, every part of the model in its `paint` alone."""
    drawn = square_view(path, spec | {"paint": paint}, view)

    def build():
        model = drawn.build(plain=True)
        model.quads = [(*q[:8], Material(glow=glow), q[9])
                       for q in model.quads]
        return model
    return pair(drawn._replace(build=build))


def painted(path: str, spec: dict, views) -> dict:
    """`spec` with the paint its parts have in the original."""
    some = {part: [] for part in PARTS}
    names = {part: (7 * k + 7,) * 3 for k, part in enumerate(PARTS)}
    for view in views:
        ref, label = seen(path, spec, view, names, 1.0)
        light = seen(path, spec, view, dict.fromkeys(PARTS, (200,) * 3))[1]
        drawn = ref[..., 3] > 0
        label = label[..., 0] * drawn
        # A rail shows its own colour where the sky is seen through it.
        on = label == names["rail"][0]
        bars = on & ~(np.roll(drawn, 1, 1) & np.roll(drawn, -1, 1))
        if bars.sum() >= FEW:
            label[on & ~bars] = 0
        for part in PARTS:
            on = label == names[part][0]
            for k in np.unique(light[on, 0]):
                m = on & (light[..., 0] == k)
                some[part].append((ref[m][:, :3].astype(float), k / 200))
    paint = {"dark": (0, 0, 0)}
    for part, seen_ in some.items():
        others = [paint[other] for other in BESIDE.get(part, ())
                  if other in paint]
        own = [(rgb[np.all([np.abs(rgb - k * np.array(c)).sum(1) > ALIKE
                            for c in others], axis=0)], k)
               for rgb, k in seen_] if others else []
        if sum(len(rgb) for rgb, _ in own) \
                <= SHARE * sum(len(rgb) for rgb, _ in seen_):
            own = seen_
        colours = [(PICK.get(part, common_colour)(rgb), k, len(rgb))
                   for rgb, k in own if len(rgb) >= FEW]
        if colours:
            paint[part] = rgb_of(colours)
    del paint["dark"]
    return spec | {"paint": paint}


def likeness(path: str, spec: dict, views) -> float:
    """How close the model is, its outline above all."""
    some = [score(*pair(square_view(path, spec, v))) for v in views]
    return np.mean([4 * s["shape"] + s["colour"] for s in some])


def railed(path: str, spec: dict) -> bool:
    """Whether the sky shows through between the rails of a balcony."""
    gaps = 0
    for view in VIEWS:
        ref, label = seen(path, spec, view, dict.fromkeys(PARTS, (9, 9, 9)))
        on = ref[..., 3] > 0
        gaps += (~on & np.roll(on, 1, 1) & (np.roll(on, -1, 1)
                 | np.roll(on, -2, 1)) & (label[..., 3] > 0)).sum()
    return gaps > 2 * FEW


def gabled(path: str, spec: dict) -> bool:
    """Whether the slope in the sun is brighter than the one behind."""
    only = dict.fromkeys(PARTS, (0, 0, 0)) | {"roof": (200, 200, 200)}
    ref, light = seen(path, spec | {"roof": "gable"}, 0, only)
    light = light[..., 0] * (ref[..., 3] > 0)
    lights, often = np.unique(light[light > 0], return_counts=True)
    back, front = (np.median(ref[light == k][:, :3].sum(1))
                   for k in sorted(lights[np.argsort(often)[-2:]]))
    return front > 1.3 * back


def read(path: str) -> dict:
    def best(some, views):
        return max((painted(path, c, views) for c in some),
                   key=lambda c: likeness(path, c, views))
    spec = best(plans(path.rsplit("/", 1)[1]), VIEWS[:1])
    if gabled(path, spec):
        spec["roof"] = "gable"
    if spec["kind"] != "boxes" and railed(path, spec):
        spec["closed"] = False
    spec = painted(path, spec, VIEWS[:2])
    gable = spec["roof"] == "gable"
    # In its own paint a hut could hide on the roof where there is none.
    paint = {} if gable else {"hut": spec["paint"]["roof"]}
    ends = [spec | {"top": (end, slope), "paint": spec["paint"] | paint}
            for end in (-1, 1) for slope in ((-1, 1) if gable else (1,))]
    if gable:
        ends = [painted(path, c, VIEWS[:2]) for c in ends]
    spec = max(ends, key=lambda c: likeness(path, c, VIEWS[:2]))
    return painted(path, spec, VIEWS) | {"views": VIEWS}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("names", nargs="*", help="blocks, by default all")
    ap.add_argument("-j", type=int, default=3)
    a = ap.parse_args()
    paths = {f["name"]: f"{dat.relative_to(REPO)}/{f['name']}"
             for dat, f in buildings()}
    names = a.names or list(paths)
    out = FAMILY.home / "specs.json"
    specs = FAMILY.specs if a.names else {}
    with ProcessPoolExecutor(a.j) as pool:
        for name, spec in zip(names, pool.map(read, map(paths.get, names))):
            specs[name] = spec
            print(name, {k: v for k, v in spec.items() if k != "paint"},
                  flush=True)
    write(out, specs)


if __name__ == "__main__":
    main()
