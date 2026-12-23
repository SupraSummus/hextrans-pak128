"""3D model of the highway_110_tunnel portal, its values in
`infrastructure/tunnel_params.HIGHWAY_110_TUNNEL`.

Hex deliverable: `highway_110_tunnel_hex.png`, the 6×3 atlas
the sibling `highway_110_tunnel.dat` points at.
The legacy upstream art is in `src/`.
"""
from pathlib import Path

from infrastructure.tunnel_params import HIGHWAY_110_TUNNEL, make_tunnel

bake_pakset, square_views = make_tunnel(
    HIGHWAY_110_TUNNEL, out_dir=Path(__file__).resolve().parent.parent)


if __name__ == "__main__":
    bake_pakset()
