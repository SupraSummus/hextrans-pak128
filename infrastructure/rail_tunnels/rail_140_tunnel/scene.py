"""3D model of the rail_140_tunnel portal, its values in
`infrastructure/tunnel_params.RAIL_140_TUNNEL`.

Hex deliverable: `rail_140_tunnel_hex.png`, the 6×3 atlas
the sibling `rail_140_tunnel.dat` points at.
The legacy upstream art is in `src/`.
"""
from pathlib import Path

from infrastructure.tunnel_params import RAIL_140_TUNNEL, make_tunnel

bake_pakset, square_views = make_tunnel(
    RAIL_140_TUNNEL, out_dir=Path(__file__).resolve().parent.parent)


if __name__ == "__main__":
    bake_pakset()
