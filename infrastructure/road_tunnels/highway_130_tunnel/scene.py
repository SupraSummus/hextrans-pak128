"""3D model of the highway_130_tunnel portal, its values in
`infrastructure/tunnel_params.HIGHWAY_130_TUNNEL`.

Hex deliverable: `highway_130_tunnel_hex.png`, the 6×3 atlas
the sibling `highway_130_tunnel.dat` points at.
The legacy upstream art is in `src/`.
"""
from pathlib import Path

from infrastructure.tunnel_params import HIGHWAY_130_TUNNEL, make_tunnel

bake_pakset, square_views = make_tunnel(
    HIGHWAY_130_TUNNEL, out_dir=Path(__file__).resolve().parent.parent)


if __name__ == "__main__":
    bake_pakset()
