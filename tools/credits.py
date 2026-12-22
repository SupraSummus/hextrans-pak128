"""Add `hextrans` to the `copyright` of every object that draws from
a `*_hex*` sheet (`CLAUDE.md`, "Authorship and licence").
`tools.bake_all` runs it after the bakes."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTHOR = b"hextrans"

# Bytes, since some of the .dat files are not UTF-8.
SEPARATOR = re.compile(rb"(?m)^(-.*\n)")
HEX_SHEET = re.compile(rb"(?m)^[^#\n=]+=[^#\n]*_hex\w*\.\d")
COPYRIGHT = re.compile(rb"(?mi)^copyright[ \t]*=[ \t]*(\S.*?)[ \t\r]*$")


def credit(obj: bytes) -> bytes:
    """`obj`, the text of one object, with the credit it is due."""
    if not HEX_SHEET.search(obj):
        return obj
    m = COPYRIGHT.search(obj)
    if not m:
        raise ValueError("a remake must name the original's author")
    if AUTHOR in re.split(rb"\s*&\s*", m[1]):
        return obj
    return obj[:m.end(1)] + b" & " + AUTHOR + obj[m.end(1):]


def main() -> None:
    names = subprocess.run(["git", "ls-files", "-z", "--", "*.dat"],
                           cwd=REPO_ROOT, check=True, text=True,
                           stdout=subprocess.PIPE).stdout.split("\0")
    for name in filter(None, names):
        dat = REPO_ROOT / name
        old = dat.read_bytes()
        try:
            new = b"".join(map(credit, SEPARATOR.split(old)))
        except ValueError as e:
            sys.exit(f"{name}: {e}")
        if new != old:
            dat.write_bytes(new)


if __name__ == "__main__":
    main()
