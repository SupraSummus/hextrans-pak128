"""The pak128 sheets that a hex remake has replaced, read from the
history."""
from __future__ import annotations

import functools
import io
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from .special_colours import TRANSPARENT

REPO = Path(__file__).resolve().parents[2]
REV = "ef05571a"        # the last commit that has them


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO, check=True,
                          stdout=subprocess.PIPE).stdout


@functools.lru_cache(4)
def sheet(rev: str, path: str) -> np.ndarray:
    data = git("show", f"{rev}:{path}")
    return np.array(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)


def without_shadow(rgb: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    """`drawn` less the shadow of a tree or cactus, a chequer of black,
    or of the dark green that some have: dark pixels that touch nothing
    but by their corners, in the middle of the chequer or at its edge."""
    def shifted(mask, dy, dx):
        big = np.pad(mask, 1)
        return big[1 + dy:big.shape[0] - 1 + dy, 1 + dx:big.shape[1] - 1 + dx]

    def corners(mask):
        return sum(shifted(mask, dy, dx).astype(int)
                   for dy in (-1, 1) for dx in (-1, 1))

    beside = (shifted(drawn, 0, 1) | shifted(drawn, 0, -1)
              | shifted(drawn, 1, 0) | shifted(drawn, -1, 0))
    alone = drawn & ~beside & (rgb.sum(-1) < 130)
    chequer = alone & ((corners(alone) >= 3) | (rgb.sum(-1) < 16))
    for _ in range(4):
        chequer |= alone & (corners(chequer) > 0)
    return drawn & ~chequer


def expanded(key: str, value: str) -> dict[str, str]:
    """`image[a,b]=x.0.<$0>` written out, `<$0>` counting the names."""
    head, names, tail = re.fullmatch(r"(.*?)\[([^\]]*,[^\]]*)\](.*)",
                                     key).groups()
    return {f"{head}[{n}]{tail}": value.replace("<$0>", str(i))
            for i, n in enumerate(names.split(","))}


class Directory:
    """The .dat objects and the image cells of `folder` at a commit."""

    def __init__(self, folder: str, cell: int = 128, rev: str = REV):
        self.rev, self.cell = rev, cell
        names = git("ls-tree", "-z", "--name-only", rev,
                    f"{folder}/").decode().split("\0")
        self.names = {n.rsplit("/", 1)[-1].lower(): n for n in names if n}

    def objects(self):
        """The keys of each object that has a name, in lower case."""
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
                if "name" in keys:
                    yield keys

    def view(self, ref: str):
        """`(rgb, drawn)` of the image `ref` names, drawn offset undone."""
        stem, row, col = ref.lstrip("> ").split(",")[0].rsplit(".", 2)
        n, r, c = self.cell, int(row), int(col)
        rgb = sheet(self.rev, self.names[stem.lower() + ".png"])[
            r * n:(r + 1) * n, c * n:(c + 1) * n]
        return rgb, (rgb != TRANSPARENT).any(-1)

    def plant(self, ref: str):
        """The same, without its shadow."""
        rgb, drawn = self.view(ref)
        return rgb, without_shadow(rgb, drawn)
