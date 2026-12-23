"""3D model of the road_040_tunnel portal, its values in
`infrastructure/tunnel_params.ROAD_040_TUNNEL`.

Hex deliverable: `road_040_tunnel_hex.png`, the 6×3 atlas
the sibling `road_040_tunnel.dat` points at.
The legacy upstream art is in `src/`.
"""
from pathlib import Path

from infrastructure.tunnel_params import ROAD_040_TUNNEL, make_tunnel

bake_pakset, square_views = make_tunnel(
    ROAD_040_TUNNEL, out_dir=Path(__file__).resolve().parent.parent)


if __name__ == "__main__":
    bake_pakset()
