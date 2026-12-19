"""Run every parametric and bespoke baker from a single entry point.

Exists so CI (`.github/workflows/lint.yml`) and contributors have one
command — `python3 -m tools.bake_all` — that rebuilds every committed
deliverable, instead of a shell loop that has to know how to translate
file paths into dotted module names.

A baker is any `build_pakset.py` (parametric atlases) or `scene.py`
(bespoke assets) in the repository, at any depth: the convention in
CLAUDE.md, where its `if __name__ == "__main__"` block bakes.

Each baker runs as `python -m <module>`, exactly as a contributor
would invoke it, and as many at once as there are CPUs (`-j`): no
baker reads another's output.  `PAK_RENDER=fine` in the environment
bakes the lit release art instead of the flat art the repository holds
(`tools/threed/render.py`, `LIGHTING`).

The PNGs the bakers write are kept in Git LFS: they are rewritten
whole on every camera or lighting change, and plain git would keep
each version in every clone.  After a successful run the block of
`.gitattributes` that tracks them is rewritten to list exactly the
PNGs this run wrote, scratch that git ignores left out, so a new
baker's output joins LFS on its first `bake_all`, and
`rebake-constant` fails on a PR that forgot it.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ATTRIBUTES = REPO_ROOT / ".gitattributes"
LFS_BEGIN = "# Baked PNGs, in Git LFS; this block is written by tools/bake_all.py."
LFS_END = "# End of baked PNGs."
LFS_ATTRS = "filter=lfs diff=lfs merge=lfs -text"


def repo_files(*pathspecs: str) -> list[str]:
    """Files git tracks or would track, matching `pathspecs`."""
    return subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard",
         "--", *pathspecs], cwd=REPO_ROOT, check=True, text=True,
        stdout=subprocess.PIPE).stdout.splitlines()


def modules() -> list[str]:
    return sorted(path.removesuffix(".py").replace("/", ".")
                  for path in repo_files("*/scene.py", "*/build_pakset.py"))


def bake(mod: str) -> int:
    run = subprocess.run([sys.executable, "-m", mod], cwd=REPO_ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    print(f"=== {mod} ===\n{run.stdout}", end="", flush=True)
    return run.returncode


def now() -> int:
    """The time a file written now gets, on the clock file times use."""
    with tempfile.TemporaryFile() as f:
        return os.fstat(f.fileno()).st_mtime_ns


def written_pngs(since: int) -> list[str]:
    return sorted(path for path in repo_files("*.png")
                  if (REPO_ROOT / path).stat().st_mtime_ns >= since)


def track_in_lfs(paths: list[str]) -> None:
    """Rewrite the LFS block of `.gitattributes` to list `paths`."""
    lines = ATTRIBUTES.read_text().splitlines()
    if LFS_BEGIN in lines:
        del lines[lines.index(LFS_BEGIN):lines.index(LFS_END) + 1]
    while lines and not lines[-1]:
        lines.pop()
    block = [LFS_BEGIN, *(f"/{path} {LFS_ATTRS}" for path in paths), LFS_END]
    ATTRIBUTES.write_text("\n".join([*lines, "", *block]) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    mods = modules()
    start = now()
    with ThreadPoolExecutor(args.jobs) as pool:
        failed = [m for m, code in zip(mods, pool.map(bake, mods)) if code]
    if failed:
        sys.exit("failed: " + " ".join(failed))
    track_in_lfs(written_pngs(start))


if __name__ == "__main__":
    main()
