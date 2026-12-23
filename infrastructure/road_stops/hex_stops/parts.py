"""What the road stops are put together from.

Either side of the road is built in a frame of its own: `s` runs away
from the road and `p` along it, to the end where a stop has its sign, so
the two sides are one another turned half round.
"""
from __future__ import annotations

from tools.threed.props import along
from tools.threed.solids import Frame
from tools.threed.through_stop import Reach

IN = 0.42               # the kerb


def sides(fr: Frame, reach: Reach):
    """The frame and reach of the near and of the far side."""
    p0, p1, ends = reach.p0, reach.p1, reach.ends
    return ((fr, reach),
            (along(fr, 0.0, 0.0, 180), reach._replace(p0=-p1, p1=-p0,
                                                 ends=ends[::-1])))
