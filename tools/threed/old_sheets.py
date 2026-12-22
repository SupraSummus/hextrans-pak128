"""The pak128 sheets that a hex remake has replaced, read from the history
for the `measure.py` of vehicles and trees."""
from __future__ import annotations

import functools
import io
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
REV = "ef05571a"        # the last commit that has them


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO, check=True,
                          stdout=subprocess.PIPE).stdout


@functools.lru_cache(4)
def sheet(rev: str, path: str) -> np.ndarray:
    data = git("show", f"{rev}:{path}")
    return np.array(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)
