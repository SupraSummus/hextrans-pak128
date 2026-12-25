"""Which objects of the pakset have been reviewed, and when.

    python3 -m tools.reviews                          # some to look at now
    python3 -m tools.reviews -n 5 factories           # the same, of these
    python3 -m tools.reviews --add factories/dairy.dat

An object goes by its `.dat` and its name, `factories/dairy.dat/dairy`;
a path stands for every object under it.

A review is of an object as it is drawn: `devdocs/reviews.tsv` keeps the
date, the object and a digest of its images, so an object that has
changed since counts as not reviewed.  It says that the object was
looked at, not that it is fine; what is wrong goes in `TODO.md`.
The file holds the last review of each object, sorted by object,
so that two branches that review different things seldom conflict.

What has no review is listed first, then the oldest reviews, in random
order within a date.  Add none on top of a `PAK_RENDER=fine` bake: the
digest is of the flat art the repository holds.
"""
from __future__ import annotations

import argparse
import datetime
import functools
import hashlib
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from tools.threed.building_kit import IMAGE_LINE

REPO_ROOT = Path(__file__).resolve().parents[1]
LOG = REPO_ROOT / "devdocs/reviews.tsv"

PACKED = re.compile(r"^DIRS(\d+) \+= (\S+)", re.M)
NAME = re.compile(r"^name\s*=\s*(.*?)\s*$", re.M | re.I)
# `sheet.row.column`, then the offset it is drawn at and a comment.
CELL = re.compile(r"(?:>\s*)?([^,#]+)\.(\d+)\.(\d+)\s*(,[^#]*)?(?:#.*)?")


class Object(NamedTuple):
    dat: Path
    name: str
    lines: list[str]        # of its images
    size: int               # of a cell, px

    @property
    def path(self) -> str:
        dat = self.dat.relative_to(REPO_ROOT).as_posix()
        return f"{dat}/{self.name}"


def objects() -> list[Object]:
    """The objects the Makefile packs that have images."""
    out = []
    for size, d in PACKED.findall((REPO_ROOT / "Makefile").read_text()):
        for dat in sorted((REPO_ROOT / d).glob("*.dat")):
            text = dat.read_text(encoding="utf-8-sig", errors="replace")
            for obj in re.split(r"^-.*$", text, flags=re.M):
                lines = [line for line in obj.splitlines()
                         if IMAGE_LINE.match(line) and "#" not in line.partition("[")[0]]
                if lines:
                    out.append(Object(dat, NAME.search(obj)[1], lines,
                                      int(size)))
    return out


def under(path: str, objs: list[Object]) -> list[Object]:
    found = [o for o in objs
             if f"{o.path}/".startswith(path.rstrip("/") + "/")]
    return found or sys.exit(f"no object under {path}")


@functools.lru_cache(8)
def pixels(png: Path) -> np.ndarray:
    return np.asarray(Image.open(png).convert("RGBA"))


def digest(o: Object) -> str:
    """Of the image lines of `o`, with the pixels of each cell in place
    of where it lies on a sheet."""
    h = hashlib.sha256()
    for line in sorted(o.lines):
        key, _, value = line.partition("=")
        if m := CELL.fullmatch(value.strip()):
            y, x = int(m[2]) * o.size, int(m[3]) * o.size
            sheet = pixels(o.dat.parent / f"{m[1]}.png")
            h.update(sheet[y:y + o.size, x:x + o.size].tobytes())
            value = m[4] or ""
        h.update(f"{key.strip().lower()}={value.strip()}\n".encode())
    return h.hexdigest()[:12]


def reviews() -> list[list[str]]:
    """`[date, object, digest]` each."""
    return [line.split("\t")
            for line in LOG.read_text(encoding="utf-8").splitlines()]


def add(drawn: list[tuple[str, str]]) -> None:
    """A review of today in place of any before it."""
    today, new = datetime.date.today().isoformat(), dict(drawn)
    log = [row for row in reviews() if row[1] not in new]
    log += [[today, path, d] for path, d in new.items()]
    log.sort(key=lambda row: row[1])
    LOG.write_text("".join("\t".join(row) + "\n" for row in log),
                   encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-n", type=int, default=10, help="how many to list")
    ap.add_argument("--add", action="store_true",
                    help="record a review of today")
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args()
    if a.add and not a.paths:
        ap.error("--add needs a path")

    objs = objects()
    if a.paths:
        objs = list({o.path: o for p in a.paths
                     for o in under(p, objs)}.values())
    with ProcessPoolExecutor() as pool:
        digests = pool.map(digest, objs, chunksize=16)
        drawn = [(o.path, d) for o, d in zip(objs, digests)]

    if a.add:
        add(drawn)

    last = {(path, d): date for date, path, d in reviews()}
    print(f"{sum(o in last for o in drawn)} of {len(drawn)} reviewed")
    random.shuffle(drawn)
    for o in sorted(drawn, key=lambda o: last.get(o, ""))[:a.n]:
        print(f"{last.get(o, '-'):10}  {o[0]}")


if __name__ == "__main__":
    main()
