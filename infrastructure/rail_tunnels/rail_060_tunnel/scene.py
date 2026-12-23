"""3D model of the rail_060 tunnel portal:
a stone head wall and wing walls.  All values live in
`infrastructure/tunnel_params.RAIL_060_TUNNEL`.

Hex deliverable: `rail_060_tunnel_hex.png`, the 6×3 atlas the sibling
`rail_060_tunnel.dat` points at.  The legacy upstream art is in `src/`.
"""
from pathlib import Path

from infrastructure.tunnel_params import RAIL_060_TUNNEL, make_tunnel

bake_pakset, square_views = make_tunnel(
    RAIL_060_TUNNEL, out_dir=Path(__file__).resolve().parent.parent)


if __name__ == "__main__":
    bake_pakset()
