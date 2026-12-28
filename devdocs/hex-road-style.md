# Hex road style

What the hex road bakes aim for,
and how each tier is told apart.
The bakes live in `infrastructure/roads/`;
`tools/threed/way_preview.py` draws every tier as a small network
next to its pak128 cells,
which is the sheet to judge a change against.

## Goals

1. **Read at a glance.**
   A player looking at a town should see the road network first:
   where it runs, where it branches, where it ends.
   Roads have a crisp edge against grass,
   and the edge is a kerb or verge;
   only loose earth and gravel fray into the grass, as in pak128.
2. **Each tier is recognisable on its own,**
   by surface material first and markings second,
   colour alone is not enough.
3. **Pak128 at heart.**
   Same palette family, same pixel-art grain,
   same conventions (cobble sidewalks, pale dashes, zebras),
   so a pak128 player feels at home.
4. **Hex-native geometry, pak128 shapes.**
   Sharp bends are arcs, as in pak128's curve cells;
   gentle bends are straight,
   so a street of them runs straight between the hex axes.
   A junction is the bends and straights between its roads
   and the area they close,
   so a straight street stays straight through it;
   its lines end at its edge, where zebras cross;
   dead ends are cut square.
   Nothing reads as square art bent onto hexes.

A road cell is one flat surface shaded per pixel
from the distance to its centreline;
`tools/threed/way_surface.py` has the shapes,
`infrastructure/roads/road_params.py` the tiers below.
A kerb shows its side only where it faces the camera
(`Painted.depth`), and the wall of a canal does the same.
The autobahns' barriers stand in 3D along the carriageway's edge,
and a dead end is closed by a red and white one;
those before the carriageway are its front images, drawn over the vehicles.

## Tiers

| Tier | Surface | Width | Edge | Markings |
| --- | --- | --- | --- | --- |
| road_030 | orange-brown earth in dark and light streaks, two ruts | narrow | soft grass verge | none |
| cityroad_030 | the same earth | medium | sandy verge with a few stones and a bush, hidden by snow | none |
| road_040 | small brown setts | medium | cobble sidewalk, thin grey kerb | none |
| road_050 | grey asphalt | medium | cobble sidewalk, thin grey kerb | pale solid centre, zebras at junctions |
| road_055 | pinkish-grey gravel in soft patches | narrow | soft verge | none |
| road_070 | asphalt | medium | clean tarmac, no sidewalk | pale dashed centre, solid uphill and in a tunnel |
| road_090 | asphalt | wide | pale solid lines close to it | pale dashed centre, solid uphill and in a tunnel |
| highway_110 | asphalt | full | pale solid lines a shoulder off it | pale dashed centre |
| highway_130 | dark brown asphalt | full | steel guardrail on posts | as highway_110 |
| highway_200 | as highway_130 | full | blue and yellow noise wall behind, concrete wall before | as highway_110 |
