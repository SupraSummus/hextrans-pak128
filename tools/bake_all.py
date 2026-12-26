"""Run every parametric and bespoke baker from a single entry point.

Exists so CI (`.github/workflows/lint.yml`) and contributors have one
command — `python3 -m tools.bake_all` — that rebuilds every committed
deliverable, instead of a shell loop that has to know how to translate
file paths into dotted module names.

A baker is any `build_pakset.py` (parametric atlases) or `scene.py`
(bespoke assets) git tracks or would track, at any depth; its
`if __name__ == "__main__"` block bakes.

Each baker runs as `python -m <module>`, exactly as a contributor
would invoke it, but one object at a time (`tools/threed/jobs.py`),
and as many at once as there are CPUs (`-j`): no baker reads another's
output, and those that write one `.dat` go through `jobs`.
The log gives the time each took, and what it printed only if it failed.
`PAK_RENDER=fine` in the environment bakes the lit release art instead of
the flat art the repository holds (`tools/threed/render.py`, `LIGHTING`).

Then `tools/credits.py` credits the remakes, and the images no baker
used leave the render cache.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools import credits
from tools.threed import jobs, render_cache

REPO_ROOT = Path(__file__).resolve().parents[1]


def modules() -> list[str]:
    paths = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard",
         "--", "*/scene.py", "*/build_pakset.py"],
        cwd=REPO_ROOT, check=True, text=True, stdout=subprocess.PIPE,
    ).stdout.splitlines()
    return sorted(path.removesuffix(".py").replace("/", ".")
                  for path in paths)


def bake(mod: str) -> int:
    start = time.time()
    run = subprocess.run([sys.executable, "-m", mod], cwd=REPO_ROOT,
                         env=os.environ | {jobs.AT_ONCE: "1"},
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    said = f"  failed:\n{run.stdout}" if run.returncode else "\n"
    print(f"{time.time() - start:6.1f} s  {mod}{said}", end="", flush=True)
    return run.returncode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    start = time.time()
    mods = modules()
    with ThreadPoolExecutor(args.jobs) as pool:
        failed = [m for m, code in zip(mods, pool.map(bake, mods)) if code]
    if failed:
        sys.exit("failed: " + " ".join(failed))
    credits.main()
    render_cache.prune(start)
    print(f"{time.time() - start:6.1f} s  all {len(mods)}")


if __name__ == "__main__":
    main()
