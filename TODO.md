# TODO

Open debt for the pak 3D-modelling work;
`CLAUDE.md`, "Open debt registry", says how entries are kept.

## Open

**Way .dat migration to hex ribi keys.**
The engine's `way_writer` reads 64 flat images keyed by hex ribi
(`Image[se]`, `Image[se_nw]`, …) and 54 slope images
(engine `TODO.md` → "Way .dat migration to hex ribi keys").
Migrated, each a hex bake:
every rail track tier, rail_060 .. rail_400
(`RailParams` in `infrastructure/rail_tracks/rail_params.py`),
the single-layer roads, road_030 .. road_090, cityroad_030 and highway_110
(`RoadParams`, through `make_tier`),
the canals canal_020 and canal_030 (`hex_canals/scene.py`),
the six tram tracks
(`tram_tracks/hex_trams/scene.py`, rail tiers on a narrow bed),
the five rivers (`landscape/rivers/hex_rivers/scene.py`),
the runways and taxiways
(`airport_ways_items/hex_airways/scene.py`),
and highway_130 and highway_200, whose barriers before the carriageway
are front images (`RoadParams.barriers`, `bake_way_atlases(front=True)`).
Still on square keys, and so blank on the map for most connectivities
(engine `TODO.md` says which few draw square art):
every elevated rail and road,
the suspended monorail and the maglev.
A cell repoint (pak `N` = hex NE etc.) leaves the third-axis combinations blank;
a 3D bake of the family's cross-section through the shared topology
gives all 63 cells.
The catenaries, the third rails
and the runway's extra markings (`airport_ways_items/runway_addon.dat`)
are way-objects, whose engine writer still reads square keys (`way_obj_writer.cc`);
they migrate when it widens, with the first hex way-object bake.
The powerlines, their conduits, bridge and tunnel are a cell repoint
(`infrastructure/powerlines/way-power_lines-128.dat`);
a 3D bake of mast and wires would give them the N-S axis.
Next move: the elevated road as a `RoadParams` tier,
its parapets along `way_surface.band_outline`
and those before the deck in the front layer, as the autobahns' barriers are;
crop its legacy cells first
to see how much of the pillar the way image carries.

**Legacy vehicles out of scale on hex tiles.**
The hex camera draws a world unit 64 px across (`render.hex_view`),
against pak128's 90.5,
so the pak128 vehicle sprites the engine still draws
are √2 too wide for the hex ways
and about 1.5 times too tall for the hex tunnel mouths and station roofs.
Next move: bake a first vehicle through the hex camera,
a rail engine modelled against its pak128 sheet.

**Rail image blocks by hand.**
The rail tiers keep hand-written image blocks in their `.dat`,
where every other hex way has its block written by the bake
(`way_bake.dat_image_lines`, `replace_dat_images`).
Their `Image[-]`, and the tram tracks',
still borrows a square cell from the legacy atlas.
Next move: the rail bake calls `replace_dat_images`
with `lone=True`, as the roads' `make_tier` does,
which needs a no-edge cell from `RailCrossSection`.

**Canal crossings on all three axis pairs.**
The road and rail crossings over a canal
(`Canal_crossing.dat` in `infrastructure/road_water_crossings/`
and `rail_water_crossings/`)
still have the square `[ns]` and `[ew]` lists,
which the engine draws with NE-SW shown as E-W.
They are movable bridges,
the deck down while the crossing is open
and raised while a boat passes.
The canal is drawn over the road or track,
so, as with the level crossings,
the crossing repaints the patch where the two overlap
(`hex_crossings.lay_patch`).
Next move: a scene beside `road_rail_crossings/hex_crossings`
that lays the canal of `hex_canals.CanalSurface`
under a deck carrying the road surface or the track,
on the six ordered pairs of axes,
the deck raised in the closed images.

**Signs and signals on the third axis.**
A sign or signal has an image for each of the six edges it can face,
`image[<edge>][<state>]` (engine `roadsign_desc_t::place`).
`rail_signals/hex_rail_signals` bakes the classic and modern signals
of `p128_sign_rail_signals_classic_modern.dat`.
The other `.dat` files under `infrastructure/road_signs/`, `rail_signals/`,
`schwebebahn_all/` and `airport_ways_items/` point `ne` and `sw`
at the square art of `n` and `s`,
and the `n` and `s` art was drawn for a way that runs 60° off the hex N-S one,
so a signal on the N-S axis stands well away from its track.
Next move: the early signals and the rail gate
on the parts of `hex_rail_signals`,
moved into a kit in `tools/threed/` that `hex_trafficlights` takes too,
then the monorail signals and the road signs.
Signals on the left wait on the engine
(its `TODO.md`, "Signals on the left stand on the track").

**Cliff back-wall notch at indices 9 and 10.**
`landscape/grounds/back_wall/render.py` bakes the middle-slope indices 9 and 10
as single-step half-cliffs, one corner at 0 and one at 1,
in place of pak128's double-height notch.
Next move: model the notch in `render.py` and rebake those two indices.

**Road bends drawn off the vehicles' path.**
`way_surface.centreline_field` draws a bend as an arc tangent to the legs,
but the engine moves vehicles along the chord between the edge midpoints
(`vehicle/screen_chord.h`).
On a bend through edges 120° apart the arc sits 0.2 inside the chord,
so a street of such bends, straight for the vehicles, waves on screen
(the engine's `documentation/hex-city-frontage.md`).
Next move: draw that bend along the chord,
compare a lone bend and a chord street on `tools/threed/way_preview.py`,
and rebake the roads.

**Setts change direction at junctions and bends.**
road_040's sett rows follow each leg's own `s`/`v`
(`RoadSurface._material`),
so where legs meet in a junction core the courses switch direction
along the seam between legs, and on arcs the joints fan.
Next move: in junction cells, lay the setts on one fixed grid
keyed to plan coordinates along the hex axis nearest the through
route, and keep per-leg courses only outside the core.

**Platforms break at the joins between stop tiles.**
`hex_stops.platform_poly` runs a platform out to `PLATFORM_OUT`, 0.62,
from the middle of the way;
past 0.5 it crosses the corner of the hex beside the way,
which the stop's image is clipped off,
so a row of road stops, rail stops or parkings
shows a V-shaped gap at each join.
Next move: clip the stop's image to its hex plus the corners it crosses,
and check with `tools/ingame_check` that the neighbour's ground,
drawn later, does not paint over them.
If it does, the gaps stay and this entry goes.

**Two sets of platform parts.**
`hex_platforms` cuts its platforms with `hex_poly`,
the hex between two lines along the track;
`hex_stops` and `hex_rail_stops` use `platform_poly`, a trapezoid inside it,
and the two modules each have their own `reach` and `bench`.
Next move: build `platform_poly` on `hex_poly`,
share one `bench` that takes the platform height,
and rebake the road stops, rail stops and parking.

**The water bridge is still square art.**
`water_bridge` in `infrastructure/water_all/Canals.dat`
draws pak128's square aqueduct over hex canals.
Next move: a `BridgeParams` for it in `tools/threed/bridge.py`,
a stone trough on arches,
with the deck surface painted by `hex_canals/scene.py`'s `CanalSurface`.

**Airport buildings: the 3x3 terminal is still legacy.**
`infrastructure/airport_buildings_towers/hex_airport/scene.py` bakes
every one-tile airport building and tower.
`Very_Big_Terminal` is `Dims=3,3`, a 9-hex rhombus.
Next move: the hall on the disc of `building_kit.core_frame(3)`,
the two tips as apron, as the refinery in `factories/hex_oil` stands.

**Station buildings: the multi-tile ones are still legacy.**
`infrastructure/station_buildings/hex_station_buildings/scene.py` bakes
the fifteen one-tile station buildings from `tools/threed/blocks.py`.
VictorianStation, CunnersdorfStopBlg, the two large post offices,
`modern_warehouse_big`, `hall_extended_station` and the container cranes
are `Dims=2,1` and larger, cut from square art.
Next move: `Block`s placed across a `Dims` footprint
(the per-tile slicing of `building.render_tiles`, a frame per layout),
starting with the `Dims=2,1` ones, whose two tiles are hex neighbours.

**Attractions still legacy: the multi-tile ones.**
`special_buildings/hex_landmarks/scene.py` bakes the 48 one-tile
monuments and attractions, a builder each.
The multi-tile attractions under `special_buildings/city` and `landscape`
(`Dims=2,2` and larger: stadium, castle, parks, the zoo...)
are square art cut into tiles.
Next move: the `Dims=2,2` ones on the triangle-plus-front-tile layout
of the townhalls, a builder each in a `hex_attractions` scene.

**City buildings: parks, pools and statues bake as buildings.**
`cityhouses/hex_blocks`, `hex_houses` and `hex_work` bake every pak128
city building from `tools/threed/city.py`, mapped from its `.dat`
by level, climates, year and a hash of its name.
A handful of them were drawn as a park, a pool, a statue, a field
or a construction site; they now bake as a house, shop or workshop
of their level.
Next move: a table of those names in the family scenes
and a `Park` model in `city.py` (lawn, paths, trees, a fountain or a statue).

**Factories still legacy, except those baked below.**
`factories/hex_mines/scene.py` bakes both shaft coal mines,
`factories/hex_wood/scene.py` the sawmill, furniture factory, paper mill
and printing works,
`factories/hex_industry/scene.py` the cement mill, glass works and textile mill,
`factories/hex_oil/scene.py` the oil field and the refinery,
`factories/hex_farms/scene.py` the corn, cotton and grain farms,
`factories/hex_town_works/scene.py` the car dealer, publisher,
food processing plant, dairy and concrete works,
all from the parts in `tools/threed/factory_kit.py`.
Every other factory is square art cut into `Dims` tiles,
which falls apart on the hex rhombus as the townhalls did.
Next move: the other `Dims=3,3` and `5,5` ones,
on the disc of `building_kit.core_frame` as the refinery stands.
An even rhombus (`Dims=4,4`: brewery, steel mill, open coal mine,
sand quarry, shopping mall, supermarket) has no centre tile
and so no disc to stand on;
the proposal is the 10-tile hexagon left
when a triangle of three tiles is cut off each acute tip,
the building along its long axis and the two triangles as yard,
to be tried on the steel mill.

**One-tile scenes throw no shadow on the ground.**
In a lit bake `render_tiles` darkens the open ground round a building
(`render(ground=True)`),
but the one-tile scenes that render a layer at a time
(`bake_layers`, `cut_at_centre`: the stops, platforms, depots and hangars)
leave `ground` off,
so their canopies shade their own way but not the ground beside it.
Next move: pass `ground=True` for the back layer of those scenes,
whose open ground is the engine's flat ground,
and check in `--preview` under `PAK_RENDER=fine`
that no shadow runs onto the next tile's way.

**Steel parts of `factory_kit` carry a brick grain.**
Tanks, silos and steel chimneys are painted by `speckle_shader`,
so under lighting they read as brick, not metal.
Next move: `material=METAL` in place of the grain on those parts.

**Solar fields are square diamonds.**
`factories/hex_fields/scene.py` bakes the crop fields and the plantation's
stand of conifers as hexes.
The six power-plant fields under `factories/powerplants/`
(mirrors, trackers, dishes, collectors, the solar pond) are still square.
Next move: a `Season`-like entry per kind in `hex_fields`
with the panels laid along one hex axis.

**Bridge generator bypasses way_topology.**
`tools/threed/bridge.py` builds every part along a `length_half`
picked per projection (`length_half()`: chord 1.0 in square, √3 in hex
with `HEX_TILE_RADIUS = 1.0`)
instead of the `StraightPath` chord that the track bakers get from
`way_topology`, which hides that scale inside the chord it builds from
`edge_midpoint`s.
Port `build_segment` / `build_end` to take a `StraightPath` (or a
shared "build along this chord" helper) and derive the length from it,
so square and hex stop needing a separate constant.

**Way-baker shared topology.** `tools/threed/way.py` +
`tools/threed/way_topology.py` carry the asset-agnostic hex topology
(stub / chord / V-bend / junction / axis-slope path builders + a
`CrossSection` painter ABC).  Consumers today:
the rail family (ballast + ties + rails cross-section,
`RailCrossSection` in `infrastructure/rail_tracks/rail_params.py`,
also laying the tram tracks) and
the road family (every tier in `infrastructure/roads/road_params.py`,
sharing the `RoadSurface` painter, which overrides `paint_edges`
to shade the whole cell from `tools/threed/way_surface.py`) — every one bakes the full
63-cell hex set into `<asset>_hex.png` plus a 6-cell axis-slope
atlas.  Open work: rail wants a buffer-stop short beam at the
centre end of single-edge stubs (currently a clean cut reads as
"track ending mid-air").

**Way winter art.** Every rail track tier (rail_060 .. rail_400) and
the migrated road family (road_030 / road_040 / road_050 / road_055 /
road_070 / road_090 / cityroad_030 / highway_110) are single-season
now — engine treats `Image[-][1]` absent as year-round summer.  The
rail tiers' legacy .dats had a full `#WINTER` block, dropped by the
migration; the pak128 snow art it pointed at is still in
`rail_*_tracks.png`: rows 5..8, or rows 6..10 for rail_280 and up,
with the NS / EW straights at cells 5.5 / 5.6 (6.5 / 6.6).  Hex
winter art is deferred per family; lands as a colour/material
variant on the same scene parts (rail: ballast + tie palette swap,
sampled by running `measure_tier` on those winter straights; road:
snow-dusted pavement) producing `<asset>_hex_winter.png` and
re-introducing the `[1]` season block.
The level crossings (`road_rail_crossings/hex_crossings`)
are single-season too,
and take their winter deck from the same variants.
So are the runways and taxiways (`airport_ways_items/hex_airways`);
the snow cells of the 1918 ones are in `old_runway.png` from row 3
and `old_taxiway.png` from row 4,
laid out like the summer cells.
So are highway_130 and highway_200;
their pak128 snow cells are from row 7 of `highway_130.png`
and row 6 of `highway_200.png`,
laid out like the summer cells.
So are the tram tracks (`tram_tracks/hex_trams`);
the pak128 snow art the legacy `.dat`s pointed at
is in each `tram_track_*.png`,
from cell 4.4 in 050_a, 070_a and 070_b and from row 4 in the others,
laid out like the summer cells.

**Tunnels still legacy: highway_110 and road_070.**  Their .dats still
key `FrontImage[N]` and friends, so under the hex engine they compile
with unknown-key warnings and show no portal on the map.  The other
rail and road tunnels are `TunnelParams` instances
(`infrastructure/tunnel_params.py`) measured by
`infrastructure/measure_tunnel.py`, whose docstring says how.  These
two were left out because their wing walls and trim run past the face,
so the face's top corners cannot be read off the cell.  Next move: pick
a convention for the front panel between the wings (the left and right
columns and the top-edge line of the panel), add `Marks` entries and
check them with `--overlay`, then do for each what the migrated
tunnels got: instance, `scene.py` / `build.py` / `__init__.py` /
`statsignore.conf`, legacy sheet and .dat moved to `<name>/src/`, .dat
rewritten to the 6x2 layout of `rail_060_tunnel.dat`.

**Tunnel portal fidelity.**  A portal is two buttresses, a lintel and a
dark opening; the retaining wings, ring and reveal, trench and the
ground-top of the legacy cells are not modelled, and the opening is a
rectangle the size of the arch's span and crest, measured to about
0.03.  `build.py`'s square diff against the legacy cells therefore
scores low (back-layer IoU about 0.4 and front-layer 0.15 for the
measured tunnels, 0.12 to 0.15 back for the hand-set rail_060) because
pak128 paints the trench and the mountain top into the cell; read it as
a regression check.  Three improvements: (a) arched openings, which need
no renderer change (`Emit.prism` in `tools/threed/bridge.py` extrudes any
convex section): `opening_top_z` and `opening_half_w` already are the
crest and the span, a springline height would be the one new field;
(b) a depth-clip front layer, which carves the cliff along the
camera-near plane (per-orientation `front_normal`, as the bridge's
`Orient` does) and needs `add_box` to grow a "split at this plane"
option; (c) the interior is a closed box through the whole mass, so the
`n`, `ne` and `nw` cells, whose portal faces away from the camera, show
its far end as a dark rectangle: end the interior short of the mass's
back face and close the slot with a wall-coloured slab in
`build_portal`, which re-bakes every tunnel, `rail_060_tunnel` included.

**rail_060_tunnel predates measure_tunnel.**  `RAIL_060_TUNNEL` keeps
the hand-set defaults of `TunnelParams` (opening half width 0.10 and
height 0.22), while every measured tunnel has openings from 0.17 half
width and 0.38 high up.  The legacy rail_060 sheet has its own layout
(`rail_060_tunnel/src/`: portal cell 1.0, wing wedge 0.0).  Next move:
add a `MARKS` entry for it, take the measured values into
`RAIL_060_TUNNEL`, and re-bake.

**Tunnel icons and winter art.**  The hex tunnel .dats point `icon`
and `cursor` at the portal's `BackImage[n]` cell (as `rail_060_tunnel`
did), so the build menu no longer shows pak128's speed-sign icon, cell
0.6 of each legacy sheet (cursor: 0.7), in `<name>/src/`.  Next move:
have `make_tunnel`'s bake append a row of those two cells copied from
the legacy sheet and point `icon` / `cursor` at it.  The tunnels are
single-season; the legacy winter cells are row 2 of each
`<name>/src/<name>_tunnel.png` (rows 2 and 3 for rail_060: Front, then
Back), laid out like the summer cells.  Hex winter art lands as a
colour variant of the same portal (a snow-capped top on `wall_color`)
baked to `<name>_winter.png` and a `[1]` season block in the .dat, with
the way winter art above.

**Rail bridge tiers are set from a few cell rows, not measured.**
Every tier in `infrastructure/rail_bridges/rail_bridge_params.py`
is a `BridgeParams` whose heights come from the top and bottom rows
of its pak128 cells on the girder planes,
and whose colours and piers come from `measure_bridge.py`.
Next move: wire that script's plane helpers into `report`
(deck half-width on the deck plane from the bed class,
side z range on the side plane from the FrontImage cell,
girder bottom from the Back cell's lower envelope),
print each tier's values beside its `BridgeParams`,
and refit those that differ.
Two measurement facts found so far:
the pillar face-step picks rail_160's buttress instead of the wall end,
so take the rightmost strong step, not the largest;
060b and 080 share one NS segment cell.

**rail_240's truss is not pak128's.**
`RAIL_240_BRIDGE` puts a Warren truss of lattice members over each tile,
its top nodes over the tile centres.
pak128 draws a portal frame per tile,
an inclined lattice leg on each side rising to a lattice beam across the deck,
and the top of its cell reaches 22 px higher.
Next move: crop the NS segment and start cells side by side
with `tools/threed/crop_ref.py`,
read off where the legs stand and how the beam runs,
and rebuild the paths of its `LatticeFrame` from that.

**Rail bridges have no winter images.**
Every tier bakes a single season.
The pak128 snow cells of each `rail_*_bridge.png`
sit in the rows after its summer block,
in the summer block's order
(the pre-hex `.dat`s, git history).
Next move: a winter colour for each material of `BridgeParams`
(snow on decks, walls and girders),
a second bake to `<name>_hex_winter.png`,
and the `[1]` season keys from `dat_image_lines`.

**The concrete troughs lack their haunches and abutment.**
pak128 deepens the trough walls into a curved haunch over each pier
and runs the start's outer wall down to the ground as a wedge;
rail_280 to rail_400 have walls on a level foot.
Next move: a haunch on `Wall` and `Shell`, the foot dropping towards the pier
at the tile centre where the hex bake stands it,
and on starts the outer wall run down to the slope (`Span.ground_at`).

**Bridge deep supports clip at the image bottom.**
The hex cell is 128 px tall with the ground plane at y=96,
the S edge of the tile on its bottom row,
so what stands under the deck at a tile's front edge is cut off:
a step of supports on every tile (`TILES` in `bridge.py`),
two on start2.
pak128's double-height `Image2`
(taller arches, rail_080's deeper girder) is not baked either,
so the engine draws the single-height segment on high bridges.
Render the hex cells higher (`HexCamera(anchor_y=…)` less 32)
and write them with the draw offset `,0,32`, as pak128's square cells are,
then add a span two steps over the ground to `TILES`
and bake `BackImage2` / `FrontImage2` from it.

**rail_060_bridge front half.**
The FrontImage score plateaus against pak128's cells,
likely because pak128
uses a fascia under the deck edge (front-side bar that extends
below deck) rather than our kick-rail-on-top-of-deck geometry.
Verify by eyeballing a front-half ref cell side-by-side with the
candidate, then add the fascia geometry.  The kick-rail tweaks
(RAILING_TOP_Z, TOP_BAR_THICKNESS) are still the wrong move —
they fit the bbox by shrinking the railing to a hairline.

**Aggregate scoring across slices not designed.** Multi-view
supervision gives one score per slice; there's no rolled-up
per-asset or per-pakset score. For tracking progress across many
slices and assets, need a strategy (sum, max, weighted, separate
panes). Defer until more slices are wired and the right shape
becomes obvious from use.

**render.py projection vs canonical engine math.** Rasterizer uses
`YAW=45°`, `ELEV=29.5°` hardcoded, both empirically calibrated
against the flat tile. The canonical math is
`screen_x = (tile_x-tile_y)*W/2`, `screen_y = (tile_x+tile_y)*W/4`
(`viewport.cc::get_screen_coord`); a 30° elevation gives a 2:1
dimetric exactly. Cross-check that the rasterizer reproduces the
engine projection bit-for-bit, not just close enough — pick this
up before scaling to many assets where rounding errors compound.

**`Image[<slope>][k]` second-axis semantics on the engine writer.**
The marker baker emits `Image[<slope>][0]` (front) and
`Image[<slope>][1]` (back) under one `Obj=ground / Name=Marker`
block — using `[k]` as a front/back discriminator rather than the
season axis it conventionally is.  Lightmap and borders only use
`[0]`, so this encoding hasn't been exercised yet.  Whether
`descriptor/writer/ground_writer.cc` (or whatever ends up parsing
the hex marker block) preserves `[k]>0` for `Obj=ground` is
unverified.  If it doesn't, the alternatives are a split-by-
offset encoding (`Image[<slope>][0]` front, `Image[<slope>+4096][0]`
back) or a separate `Obj=ground / Name=MarkerBack` block.  Pin
this when wiring the engine-side hex marker lookup, before any
in-game test depends on the current shape.

**Per-slope water_ani.** The `landscape/grounds/water_ani/` baker
covers all 6 × 32 (depth, stage) cells but only at the flat slope.
`get_water_tile`'s slope axis (`stage + water_animation_stages *
doubleslope_to_imgnr[slope]`) is still collapsed to slope_idx = 0.
The shore-side equivalent is now done —
`landscape/grounds/texture_shore/` bakes one ALPHA_RED-keyed alpha
cell per realisable
`(slope, water_mask)`, and the wet/dry boundary lives there — so
this is the last slope-axis collapse in the parametric ground
family.

**Water_ani art is procedural-placeholder.** The renderer is a
top-K hash speckle that reads as uniform-random sparkle rather
than the layered, clustered glints of pak128's palette art.  Two
measurable gaps remain against the legacy: (a) motion energy/cycle
392 vs 201 — per-frame ~1 / GLINT_PERSISTENCE re-hash is still
roughly twice the legacy shimmer rate; raising GLINT_PERSISTENCE
or cross-fading two hash sets phased on `cos(2π t/32)` /
`sin(2π t/32)` would lower it.  (b) Per-frame stddev 13.8 vs 8.8 —
single-tier glint amplitude too high; multi-tier brightness (e.g.
4% + 4% + 4% at staggered deltas) would lower contrast while
keeping mean exact.  Both deferred until the deliverable is in-game
and the cartoon-vs-realistic balance can be judged against the
rest of the hex tileset.

**Comments still cite the engine's dropped `synth_overlay`.**
The engine dropped `synth_overlay` and `synth_geometry.h` (`13ce68197`),
so `tools/threed/hex_synth.py` no longer mirrors them:
it is the source the ground bakers draw from.
Its docstring and section headers, `tools/threed/render.py`
and the `render.py` docstrings under `landscape/grounds/`
still name them as the ground truth.
Point each at the engine code that still holds the constant,
such as `display/hex_proj.h`,
or else drop the citation.
