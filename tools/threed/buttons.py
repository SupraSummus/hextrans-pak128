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
    """The RGBA `img` at `k` of its size, each pixel the mean of those it
    covers."""
    if k == 1:
        return img
    h, w = img.shape[:2]
    return np.asarray(Image.fromarray(img).resize(
        (max(1, round(w * k)), max(1, round(h * k))), Image.BOX))


def over(*cells) -> np.ndarray:
    """The RGBA `cells`, each drawn over the one before."""
    img = Image.fromarray(cells[0])
    for cell in cells[1:]:
        img.alpha_composite(Image.fromarray(cell))
    return np.asarray(img)
