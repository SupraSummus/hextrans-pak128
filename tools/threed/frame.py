"""`Frame`, the plan-view frame solids and shaders are placed in.

Apart from the solids, so that a shader that holds a frame does not
depend on them (`shaders.py`).
"""
from __future__ import annotations

import math


class Frame:
    def __init__(self, u, origin=(0.0, 0.0)):
        n = math.hypot(*u)
        self.u = (u[0] / n, u[1] / n)
        self.v = (-self.u[1], self.u[0])
        self.origin = origin

    def world(self, s, p, z):
        return (self.origin[0] + s * self.u[0] + p * self.v[0],
                self.origin[1] + s * self.u[1] + p * self.v[1], z)

    def local(self, wx, wy):
        """Frame `(s, p)` of world plan points (arrays welcome)."""
        dx, dy = wx - self.origin[0], wy - self.origin[1]
        return (dx * self.u[0] + dy * self.u[1],
                dx * self.v[0] + dy * self.v[1])

    def front_sign(self) -> int:
        """Sign of `p` on the side nearer the camera (lower world y);
        0 when both sides are equally near."""
        if abs(self.v[1]) < 1e-9:
            return 0
        return -1 if self.v[1] > 0 else 1
