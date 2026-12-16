"""Run every parametric and bespoke baker from a single entry point.

Exists so CI (`.github/workflows/lint.yml`) and contributors have one
command — `python3 -m tools.bake_all` — that rebuilds every committed
deliverable, instead of a shell loop that has to know how to translate
file paths into dotted module names.

Discovery is by glob, matching the conventions in CLAUDE.md:
  - `landscape/grounds/<name>/build_pakset.py` for parametric atlases.
  - `landscape/rivers/<asset>/scene.py`,
  - `infrastructure/<class>/<asset>/scene.py`,
    `special_buildings/<class>/<asset>/scene.py` and
    `factories/<family>/scene.py` and `cityhouses/<family>/scene.py`
    for bespoke ones, whose
    `if __name__ == "__main__"` block calls `bake_pakset()`.

Each baker runs as `python -m <module>`, exactly as a contributor
would invoke it, and as many at once as there are CPUs (`-j`): no
baker reads another's output.  `PAK_RENDER=fine` in the environment
bakes the lit release art instead of the flat art the repository holds
(`tools/threed/render.py`, `LIGHTING`).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PATTERNS = [
    "landscape/grounds/*/build_pakset.py",
    "landscape/rivers/*/scene.py",
    "infrastructure/*/*/scene.py",
    "special_buildings/*/*/scene.py",
    "factories/*/scene.py",
    "cityhouses/*/scene.py",
]


def modules() -> list[str]:
    return [".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
            for pat in PATTERNS for path in sorted(REPO_ROOT.glob(pat))]


def bake(mod: str) -> int:
    run = subprocess.run([sys.executable, "-m", mod], cwd=REPO_ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    print(f"=== {mod} ===\n{run.stdout}", end="", flush=True)
    return run.returncode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    mods = modules()
    with ThreadPoolExecutor(args.jobs) as pool:
        failed = [m for m, code in zip(mods, pool.map(bake, mods)) if code]
    if failed:
        sys.exit("failed: " + " ".join(failed))


if __name__ == "__main__":
    main()
