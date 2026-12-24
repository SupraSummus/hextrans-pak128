"""Plates of the menu: the empty button, what is laid on one, and the badges
pak128 marks its icons with."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

BUTTON = 32
RIM = 2         # px of the bevel round the face of a button


def button() -> np.ndarray:
    """An empty button: a grey plate, lit from the top left."""
    y, x = np.mgrid[0:BUTTON, 0:BUTTON]
    grey = 204 - (x + y) * 4 // 3
    for ring, (light, dark) in enumerate(((223, 83), (245, 107))):
        last = BUTTON - 1 - ring
        inside = (x >= ring) & (y >= ring) & (x <= last) & (y <= last)
        grey[inside & ((x == ring) | (y == ring))] = light
        grey[inside & ((x == last) | (y == last))] = dark
    return np.repeat(grey[..., None], 3, axis=2).astype(np.uint8)


def laid(plate: np.ndarray, img: np.ndarray, x: int, y: int) -> None:
    """Lay the RGBA `img` on the face of the button, its top left corner at
    `(x, y)`; what reaches over the bevel is cut off."""
    h, w = img.shape[:2]
    x0, y0 = max(x, RIM), max(y, RIM)
    x1, y1 = min(x + w, BUTTON - RIM), min(y + h, BUTTON - RIM)
    if x0 >= x1 or y0 >= y1:
        return
    part = img[y0 - y:y1 - y, x0 - x:x1 - x].astype(int)
    face = plate[y0:y1, x0:x1]
    a = part[..., 3:]
    face[:] = (part[..., :3] * a + face * (255 - a) + 127) // 255


def fitted(img: np.ndarray, k: float) -> np.ndarray:
    """The RGBA `img` at `k` of its size: a pixel is the mean of what is
    drawn where it lies, or clear if less than a third of it is drawn."""
    if k == 1:
        return img
    h, w = img.shape[:2]
    out = np.array(Image.fromarray(img).resize(
        (max(1, round(w * k)), max(1, round(h * k))), Image.BOX))
    out[..., 3] = np.where(out[..., 3] < 85, 0, 255)
    return out


def over(*cells) -> np.ndarray:
    """The RGBA `cells`, each drawn over the one before."""
    img = Image.fromarray(cells[0])
    for cell in cells[1:]:
        img.alpha_composite(Image.fromarray(cell))
    return np.asarray(img)


# --- Badges -------------------------------------------------------------------

def drawn(rows: str, colours: dict[str, tuple]) -> np.ndarray:
    """An RGBA image of the pixels `rows` spells, clear where a character
    is not among `colours`."""
    rows = rows.split()
    img = np.zeros((len(rows), len(rows[0]), 4), dtype=np.uint8)
    for y, row in enumerate(rows):
        for x, c in enumerate(row):
            if c in colours:
                img[y, x] = (*colours[c], 255)
    return img


def disc(d: int, rim: tuple, ring: int, middle=(255, 255, 255)) -> np.ndarray:
    """A round sign of diameter `d` with a rim `ring` wide, its edges smooth:
    the share of 8 x 8 points of each pixel that lie in it."""
    n = 8
    c = 2 * np.arange(d * n) + 1 - d * n        # in half steps, so whole
    r2 = c[:, None] ** 2 + c ** 2

    def share(r):
        inside = r2 <= (2 * n * r) ** 2
        return inside.reshape(d, n, d, n).sum((1, 3))[..., None]
    whole, white = share(d / 2), share(d / 2 - ring)
    rgb = (np.array(rim) * (n * n - white) + np.array(middle) * white
           ) // (n * n)
    return np.dstack((rgb, whole * 255 // (n * n))).astype(np.uint8)


DIGITS = """
 xxx .x. xxx xxx x.x xxx xxx xxx xxx xxx
 x.x xx. ..x ..x x.x x.. x.. ..x x.x x.x
 x.x .x. ..x xxx x.x xxx xxx ..x xxx x.x
 x.x .x. xxx ..x xxx ..x x.x .x. x.x xxx
 x.x .x. x.. ..x ..x ..x x.x .x. x.x ..x
 xxx xxx xxx xxx ..x xxx xxx .x. xxx xxx
"""
BLACK, WHITE = (0, 0, 0), (255, 255, 255)
RED = (245, 24, 24)
YELLOW = (230, 216, 23)


def number(n: int, colour=BLACK) -> np.ndarray:
    rows = [line.split() for line in DIGITS.strip().splitlines()]
    return drawn("\n".join(".".join(row[int(c)] for c in str(n))
                           for row in rows), {"x": colour})


def _centred(img: np.ndarray, mark: np.ndarray) -> np.ndarray:
    h, w = mark.shape[:2]
    y, x = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    img[y:y + h, x:x + w][mark[..., 3] > 0] = mark[mark[..., 3] > 0]
    return img


def speed_sign(speed: int) -> np.ndarray:
    return _centred(disc(17, RED, 2.5), number(speed))


NO_ENTRY = _centred(disc(17, RED, 8.5), np.full((3, 11, 4), 255, np.uint8))


def speed_plate(speed: int, tram: bool) -> np.ndarray:
    """A white plate with a black rim, for a tram a yellow one."""
    mark = number(speed)
    h, w = mark.shape[:2]
    img = np.full((h + 4, w + 4, 4), (*(YELLOW if tram else BLACK), 255),
                  dtype=np.uint8)
    img[1:-1, 1:-1] = (*(YELLOW if tram else WHITE), 255)
    return _centred(img, mark)


PASSENGERS = drawn("""
 .hh...hh..
 .ff...ff..
 vvvv.oooo.
 vvvv.oooo.
 vvvv.oooo.
 .bb...bb..
 .bb...bb..
 .bb...bb..
 .rr...rr..
""", {"h": (130, 98, 80), "f": (249, 192, 181), "v": (164, 155, 216),
      "o": (236, 150, 32), "b": (45, 45, 45), "r": (187, 64, 19)})
MAIL = drawn("""
 yyyyyyyy
 dyyyyyyd
 ydyyyydy
 yyddddyy
 yyyyyyyy
 yyyyyyyy
""", {"y": (255, 255, 0), "d": (119, 119, 0)})
GOODS = drawn("""
 ...bl....
 ..bbbk...
 .dbkbbd..
 bbbdddbdb
 bbkdbbbdd
 .bdkkddk.
 ..dddbb..
""", {"b": (102, 74, 44), "d": (114, 83, 50), "k": (64, 47, 28),
      "l": (161, 118, 71)})
POWER = drawn("""
 ...rrr
 ..rrr.
 .rrr..
 rrrrrr
 rrrrrr
 ..rrr.
 .rrr..
 .rr...
 rrr...
 rr....
""", {"r": (255, 0, 0)})
_SYMBOL = {"k": (40, 27, 17), "w": WHITE, "g": (165, 165, 165)}
ARCH = drawn("""
 kkkkkkkkkkkkkkkkkkkkk
 kwwwwwwwwwwwwwwwwwwwk
 kwwwwwwwwwwwwwwwwwwwk
 kwwwwwwwkkkkkwwwwwwwk
 kwwwwwkk.....kkwwwwwk
 kwwwwk.........kwwwwk
 kwwwk...........kwwwk
 kwwwk...........kwwwk
 kwwk.............kwwk
 kwwk.............kwwk
 kwwk.............kwwk
 kkkk.............kkkk
""", _SYMBOL)
PIER = drawn("""
 kkkkkkkkkkkkkkkkkkkkk
 kwwwwwwwwwwwwwwwwwwwk
 kwwwwwwwwwwwwwwwwwwwk
 kkkkkkkkwwwwwkkkkkkkk
 .......kwwwwwk.......
 .......kwwwwwk.......
 .......kwwwwwk.......
 .......kwwwwwk.......
 .......kwwwwwk.......
 .......kwwwwwk.......
 .......kwwwwwk.......
""", _SYMBOL)
PORTAL = drawn("""
 ....gwwgwwg....
 ..gwwwkkkwwwg..
 .gwwkkkkkkkwwg.
 .wwkkkkkkkkkww.
 .gwkkkkkkkkkwg.
 wwkkkkkkkkkkkww
 gwkkkkkkkkkkkwg
 wwkkkkkkkkkkkww
 gwkkkkkkkkkkkwg
 wwkkkkkkkkkkkww
 gwkkkkkkkkkkkwg
""", {"k": BLACK, "w": WHITE, "g": (120, 120, 120)})
BUS = drawn("""
 ..kkkkkkkkkkk
 .kkkkkkkkkkkk
 .k.k.k.k.k.kk
 kkkkkkkkkkkkk
 kkkkkkkkkkkkk
 ..kk.....kk..
""", {"k": BLACK})
