"""The owner's colours and the lamps on a building, exact in any light.

The engine finds them by their RGB (`special_colours.py`), which shading
changes.  So a model is painted in them as in any others, and the image
gets them back: a player colour as the step of its ramp that is as
bright as the light left it, a lamp as it was painted.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .special_colours import SPECIAL, lit


def owned(draw, camera) -> dict[str, np.ndarray]:
    """The images of `draw(camera)`, by layer, with the special colours
    of the model put back."""
    images = draw(camera)
    # Full light from all sides shows the paint.
    paint = draw(replace(camera, ambient=1.0, lighting=None))
    for layer, im in images.items():
        bare = paint[layer]
        for colour in SPECIAL:
            at = (bare[..., :3] == colour).all(-1) & (bare[..., 3] == 255) \
                & (im[..., 3] == 255)
            for bright in np.unique(im[at][:, :3].sum(-1)):
                here = at & (im[..., :3].sum(-1) == bright)
                im[here, :3] = lit(colour, int(bright) / sum(colour))
    return images
