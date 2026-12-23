"""3D model of the rail_100_tunnel portal, its values in
`infrastructure/tunnel_params.RAIL_100_TUNNEL`.

Hex deliverable: `rail_100_tunnel_hex.png`, the 6×3 atlas
the sibling `rail_100_tunnel.dat` points at.
The legacy upstream art is in `src/`.
"""
from pathlib import Path

from infrastructure.tunnel_params import RAIL_100_TUNNEL, make_tunnel

bake_pakset, square_views = make_tunnel(
    RAIL_100_TUNNEL, out_dir=Path(__file__).resolve().parent.parent)


if __name__ == "__main__":
    bake_pakset()
