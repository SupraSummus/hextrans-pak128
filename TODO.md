# TODO

Open debt for the pak 3D-modelling work;
`CLAUDE.md`, "Open debt registry", says how entries are kept.

## Open

**The nightly renders every lit image on each push to `main`.**
That step took 33 and 41 minutes in two runs of December 2026,
and most pushes change few models.
Next move: keep `.render_cache/` between runs with `actions/cache`
in `.github/workflows/pak128-nightly.yml`,
and have `tools/bake_all.py` delete the images a full bake did not use,
or the cache grows with every change to the renderer
(one flat bake is 270 MB on disk).

**Town halls and headquarters bake one layout.**
`hex_townhalls`, `hex_palace` and `hex_hq` call `building_kit.bake_tiles`
with its default of one layout,
so a map turned by 60° shows them with their tiles in the wrong places
(`CLAUDE.md`, "Multi-tile buildings").
Next move: pass `layouts=6` in the three scenes
and write the count with `building_kit.set_layouts`,
as `sites.bake_site` does,
then make six the default and drop `sites.LAYOUTS`.

**Third rail changes sides along a zigzag.**
`hex_catenary.FeedingRail` picks a side at the edge a way leaves by
(`far_side`), and in the alternating 120° bends of a zigzag street
that comes out as another side in every tile,
so the rail jumps across the track at each join.
Next move: `far_side` gives the two tiles that share an edge the same side
for the ways that go on in a straight chord through it.

**Shadows of the tallest trees are cut at the cell.**
A tree's shadow falls half its height to the north-east,
and in the largest crowns of `hex_trees` it runs past the 128 px cell.
Next move: bake those trees in the 176 px cell with its offset,
as `sprite_kit.CELLS` does.

**Tunnel image blocks by hand.**
The road and rail tunnels keep hand-written image blocks in their `.dat`,
where every hex way has its block written by the bake
(`way_bake.dat_image_lines`, `building_kit.rewrite_images`).
Next move: `tunnel_params`' `bake_pakset` writes them the same way.

**Icons and cursors show the square art.**
The `icon` and `cursor` of most ways, signs, stations and docks
still come from the pak128 sheets,
so the toolbar shows another object than the map
and the cursor a square tile, and those sheets have to stay.
Next move: `building_kit.rewrite_images` writes both keys as well,
the icon cut from the straight of a way or the first layout of a building,
starting with the roads.

**Construction sites are square.**
`base/misc_GUI/construction.dat` draws ten pak128 sites,
each on the diamond of a square tile,
on the ground a city building, factory or attraction is rising on.
Next move: a scene beside it with one site
per kind of building the `.dat` lists:
a pit inside a `factory_kit.fence`, and a crane over the larger ones.

**Other menu buttons show square tiles.**
`base/misc_GUI_64/hex_terraform` draws the terraforming toolbar;
in `wkz_icons.png` the buttons of the grid, the underground view
and the city road still show the square one.
Next move: draw them in that scene too, from its `tile`.

**The ramp buttons share one tooltip.**
All of them say "Build artificial slopes",
the text of `tool_setslope_t::get_tooltip` in the engine's `simtool.h`.
Next move: name the edge and the height there, from the tool's parameter.

**Cliff back-wall notch at indices 9 and 10.**
`landscape/grounds/back_wall/render.py` bakes the middle-slope indices 9 and 10
as single-step half-cliffs, one corner at 0 and one at 1,
in place of pak128's double-height notch.
Next move: model the notch in `render.py` and rebake those two indices.

**Setts change direction at junctions and bends.**
road_040's sett rows follow the `s`/`v` of the nearest path
(`RoadSurface._material`),
so in a junction the courses switch direction
along the seams between its paths, and on arcs the joints fan.
Next move: in junction cells, lay the setts on one fixed grid
keyed to plan coordinates along the hex axis nearest the through
route, and keep the courses along a path only in two-edge cells.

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
Next move: replace `hex_poly` with `plot.in_hex`,
which cuts any convex polygon to the hex,
build `platform_poly` on it,
share one `bench` that takes the platform height,
and rebake the road stops, rail stops and parking.

**The blocks, shops and works of the cities don't follow their originals.**
`cityhouses/hex_blocks` and `hex_work` make their buildings up
from the level, climates and year in the `.dat`,
so none has the shape or the colours of its own original,
and a park, a pool or a car park among them bakes as a shop or a workshop.
The houses follow theirs (`cityhouses/measure.py`).
Next move: give both scenes `buildings()` and `square_views()`,
measure them, bake with `city.measured`,
and delete `Apartment`, `Shop`, `Office`, `Works`
and `pick` from `city.py`.
Layouts 4 to 7 of the blocks are corner buildings,
which the measuring leaves out.

**What the measured houses miss.**
`cityhouses/measure.py` piles up boxes with three kinds of roof
and two kinds of tree, and `facade.py` paints windows on them.
What is left, the most seen first:
- the light frame round a window,
  which gives pak128's houses most of their contrast,
  is a faint rim of a guessed colour;
- a flat roof has no parapet (`RES_07_38` and its many sisters),
  and is sometimes read as a hip or a gable
  (`RES_09_35`, `RES_13_60`, `RES_13_31`, `RES_06_58`);
- there are no balconies, doors, or lean-to and mansard roofs,
  dormers are at best small boxes on the roof,
  and a statue is a post (`RES_00_52`, `RES_02_33`);
- two wings with a yard between them get one roof
  (`RES_00_06`, `RES_03_18`, `RES_06_17`);
- where glass covers most of a wall, it is taken for the wall
  and no windows are found (`RES_06_60`).

Next move: read the frame's colour beside the glass in `facade.windows`
and give it to `shaders.grid_shader`,
then give flat roofs a parapet in `city._block`
and make a pitched roof on a tower cost more in `measure.doubt`.

**Should the houses without winter images return?**
The 117 houses in `cityhouses/res/no-winter` are baked but not packed.
pak128 left them out on purpose (2459c33a):
their summer images spoiled the look of towns in snow.
Our models can bring winter images, so that reason can go;
whether the houses return is for the owner to decide.
Next move, if they do: give their `.dat` files two seasons,
bake, and add the directory to `DIRS128` in the Makefile.

**`square_diff` misses the town halls and headquarters.**
`tools/threed/square_diff.py` ranks the scenes
that list `SITES` or have a `square_views()`.
`hex_townhalls`, `hex_palace` and `hex_hq` have neither,
and bake their several tiles in their own way.
Next move: list their buildings in a `SITES` each
and let `sites.main` bake them.

**A triangle that `add_face` turns round gets no snow.**
`solids.add_face` repeats the last corner of a triangle
and reverses the four when the face looks inwards.
The repeated corner is then the first,
so `props.snowed` measures a normal of zero and takes the face for a wall:
hips and the like may stay bare in winter.
`half_hipped` in `hex_city_parks/market.py` goes round it by the order
of its corners.
Next move: let `snowed` take the normal from the diagonals of the face,
rebake the scenes with a winter and drop that order.

**Many factories follow only the kind of their original.**
`python3 -m tools.threed.square_diff` ranks every scene;
at the bottom are the ones not read off their sheets:
in `hex_country_sights` the ski resort, the temple and the oasis.
Most of the factories also pave all of their hexes,
where the original has a square plot or no ground of its own.
Next move: remodel the three of `hex_country_sights`
the way `hex_farms` stands on the plot of its originals.
Then `shopping_mall`, `Moebelhaus`, `car_dealer`, `chicken_farm`,
`brewery` and `cannery`, the worst left of `hex_shops`
and `hex_food_plants`.

**Pale walls are darker than pak128 painted them.**
A wall gets at most 0.75 of its colour in the square view,
and 0.5 when it faces away from the sun
(`building_kit.AMBIENT` is 0.5),
so a white one comes out no brighter than 191 or 128 of 255.
The cream panels of `Moebelfabrik` are 240 and 180 in the original.
On the 45 buildings of nine scenes
whose original's lower left walls average 130 or more,
the median brightness of those walls is 152 there and 129 in ours,
and 108 and 85 for the lower right ones.
The contrast between the two sides is right:
0.72 in the originals, 0.67 in ours, the median of 100 buildings.
Next move: bake `hex_city_sights` with `AMBIENT` 0.6
and look at it on the hex and in the fine bake.
Base colours chosen to make up for the dark walls
(`hex_industry` got worse at 0.6) then have to come down.

**One gable of a pitched house is lit like a flat roof.**
`solids.add_face` doubles the last corner of a triangle
and turns the points round when they wind the wrong way;
the doubled corner is then the first two points,
`render._quad_normal` gets no normal from them and takes "up",
so the triangle shows its full base colour above a wall at 0.75 or 0.5 of it.
`props.pitched` does it at one end of every house,
`add_solid` in tops with an odd number of corners;
`plot.plate` and the `profiled` of `hex_food_plants` wind theirs right.
Next move: in `add_face`, reverse the three corners before doubling the last,
and rebake every scene in a change of its own.

**Parked cars are two thirds the size pak128 drew them.**
On the buildings a parked car measures 26 to 30 px across
(`oilkraftwerk`, `shopping_mall`, `CHURCH_05`, `supermarket`),
0.39 long at the scale of our plots;
`props.motorcar` is 0.26 long, 19 px,
the median length of the cars in `citycars/`.
Next move: draw `motorcar` 1.5 times as large
and look at it in game next to the traffic:
the plots are 1.24 times larger than pak128's, the traffic is not.

**Each phase of an animation is a whole sheet.**
`sites.bake_site` writes all cells again for every phase,
so the two flames of `oilkraftwerk`,
which differ in one cell per layout, take 530 KB each,
and the three turns of the fans of `dairy` 270 KB each.
Next move: have it point a cell that did not change
at the sheet of the phase before,
then give the flare the four flames of the original.

**A bare tree throws the shadow of a full crown.**
The lit render's shadow maps (`render._ShadowMap`) take a face as solid,
also where its shader leaves pixels out,
so in winter the twigs of `trees.py` shade the snow like leaves,
and a mesh fence like a wall.
Next move: draw a face into the maps with the share of it that is kept.

**Snow lies on the ruts of the cotton farm.**
`props.snowed` whitens all flat ground,
where pak128 kept the ruts of `cotton_farm_w_fields` brown.
Next move: give the ground a shader with a `winter` that leaves them out.

**The ground goes on to the hex in three ways.**
A one-tile scene lists names in `TO_HEX`,
and `plot.paved` moves what reaches the edge of the plot past it.
A larger building gives `Site.to_hex`, a finished shader,
whose zones have to run past the plot already
(`OUT` in `factories/hex_shops`);
it has no slab with sides, as a platform needs.
`slab.py` of `station_buildings/hex_large_stations` has one,
raised or flat, laid by the `build` itself.
Next move: give `plot.Look` the half sizes of the plot
and let `paved` and `platform` take them,
pass a `Look` to the `build` of a `Site`,
and make `Site.to_hex` the flag that the `Look` has;
`slab.py` then goes into `platform`.

**The grain of a building's paint shifts with its height limit.**
`render` hands a shader rows counted from the top of the image,
so `levels`, the heights a tile may take, moves the noise of the paint,
and `sites.LEVELS` has to be one number for all.
Next move: count the rows from the ground in `render._hex_frame`,
drop `levels` for the height of the model, and bake again.

**City buildings write their `.dat` their own way.**
`city.rewrite_city_dat` and `rewrite_city_building` repeat
`building_kit.rewrite_images`,
the one to find a building by its file, the other to set `dims`.
Next move: name the building in both calls,
set the `dims` in `building_kit.set_layouts`, and delete the two.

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

**Backs that pak128 drew are not compared.**
`site_views` of `square_diff` lays a model over layout 0 only,
but 8 more of the objects under `SITES` were drawn in four layouts:
`Corn_Farm`, `cotton_farm_w_fields`, `electronics_factory_new`,
`Moebelhaus`, `MaterialsWholesales`, `radiant_house`,
`Cross_Country_skiing_resort` and `Percival_Maya_Temple`.
Next move: look at their layouts 1 to 3 (`square_stitch.canvas`),
correct the sides that were made up,
and list the views with `square_diff.all_sides`.

**Two farm tractors.**
`props.tractor` is pak128's, with a bonnet, round wheels and hubs;
`factory_kit.tractor` is the older one of blocks,
which only `factories/hex_country` still uses.
Next move: remodel its farms after their originals with the new one
and delete the other.

**Thin lettering.**
`textures.lettering` draws strokes one dot wide,
so signs such as GOODS and OFFICE on `modern_warehouse_big`
are fainter than pak128's bold ones.
Widening the strokes by half a dot was tried:
it helps some signs and fills the holes of O, G and A on others.
Next move: add a second, bold `FONT` with letters six dots wide,
and use it where the original's sign is bold.

**Three tipped heaps.**
`props.pile`, `hex_quarries.pile` and `factory_kit.heap`
draw the same loose heap,
the first two as uneven ground, the last as stacked cones.
Next move: use `props.pile` in the scenes with the other two,
its shader an argument for the strata of the quarries.

**Steel parts of `factory_kit` carry a brick grain.**
Tanks, silos and steel chimneys are painted by `speckle_shader`,
so under lighting they read as brick, not metal.
Next move: `material=METAL` in place of the grain on those parts.

**Two sets of bridge and viaduct parts.**
`bridge.py` and `viaduct.py` both have a parapet, a shell,
a railing, an arch and a lattice:
the bridge's emits into the frame of one straight tile (`bridge.Emit`),
the viaduct's follows the sides of any tile (`viaduct.Plan`).
Each also has its own rule for Back and Front
(`Emit.face`, `viaduct.Side.layer`).
A viaduct part already stands on a bridge through `road_bridge.RoadDeck`,
as on every road bridge.
Next move: give the rail bridges `viaduct.Parapet` and `viaduct.Shell`
that way, compare rail_120 and rail_320 with their pak128 sheets,
and delete the bridge's own.

**Bridge generator bypasses way_topology.**
`tools/threed/bridge.py` builds every part along the `length_half`
of its `Grid` (chord 1.0 in square, √3 in hex)
instead of the `StraightPath` chord that the track bakers get from
`way_topology`, which hides that scale inside the chord it builds from
`edge_midpoint`s.
Port `Span` to take a `StraightPath` and derive the length from it.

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
So are the elevated roads and tracks (`tools/threed/viaduct.py`),
where snow would lie on the parapets, girders and verges.

**Three tunnels are set by eye.**
`RAIL_060_TUNNEL`, `ROAD_070_TUNNEL` and `HIGHWAY_110_TUNNEL`
(`infrastructure/tunnel_params.py`) are not measured from their legacy cells
like the other tunnels.
The legacy rail_060 sheet has its own layout
(`rail_060_tunnel/src/`: portal cell 1.0, wing wedge 0.0),
and the wing walls and trim of the other two run past the face,
so its top corners cannot be read off the cell.
Next move: pick a convention for the front panel between the wings,
add `MARKS` entries to `infrastructure/measure_tunnel.py`,
check them with `--overlay`, take the values over and re-bake.

**Tunnel winter art.**
The hex tunnels are single-season.
The legacy winter cells are row 2 of each `<name>/src/<name>_tunnel.png`
(rows 2 and 3 for rail_060: Front, then Back), laid out like the summer cells.
Next move: a colour variant of the same portal, with snow on deck and copings,
baked to `<name>_hex_winter.png` and a `[1]` season block in the .dat,
with the way winter art above.

**The crane span can lose a strip of its beam.**
The beam over the gap hangs on the tiles of the quays
(`station_buildings/hex_large_stations/span.py`),
96 px beside them in the two layouts whose quays run N-S.
The engine draws a tile only up to 64 px outside the screen
or the strip of a drawing thread,
so up to 32 px of the beam can be missing there;
it was not seen in a screenshot.
Next move: scroll one of those layouts over the edge of the window in game,
and if the beam breaks off, widen that margin in the engine.

**The rail viaducts have pak128's shape, not its surfaces.**
`bridge_diff` puts rail_120 to rail_180 right in outline,
but their stone is one flat colour and their edges are simpler:
pak128 has brick on rail_140 and rubble between brick corners on rail_120,
a lattice of blue steel between the parapet's posts
over a kerb (`Parapet` dithers a blue panel),
and on rail_180 a high white kerb under the railing
and spandrels with a sunk mesh panel.
Next move: `block` on their `Arch` and `BoxPillar`, as the road bridges have,
a kerb, and `Truss`'s lattice for the panel;
see "Two sets of bridge and viaduct parts" first.

**The steel tiers stop short at the bridge's ends.**
pak128 stands a pier under the bridge edge of a start and a ramp,
as its piers stand on the tile edges;
ours stand at the tile centres, so an end has none.
It also ties the two girders of rail_060b and rail_080 at the bottom,
and stands the ramp's posts on concrete feet.
Next move: the cross ties in `Truss`,
then decide in game whether an end wants a pier of its own.

**Rail bridges have no winter images.**
Every tier bakes a single season.
The pak128 snow cells of each `rail_*_bridge.png`
sit in the rows after its summer block,
in the summer block's order
(the pre-hex `.dat`s, git history).
Next move: a winter colour for each material of `BridgeParams`
(snow on decks, walls and girders),
a second bake to `<name>_hex_winter.png`,
and the `[1]` season keys from `hex_entries`.

**High bridges use the single-height span.**
pak128 draws a span two steps over the ground (`Image2`)
with taller arches, and rail_080 with a deeper girder;
the engine draws ours as the span one step up.
Next move: a span two steps over the ground in `TILES` (`bridge.py`),
and its `BackImage2` / `FrontImage2` from `hex_entries`.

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
cell per slope and corner atom,
and the wet/dry boundary lives there — so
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

**Ten monuments, two level crossings, two menus and the tool cursors
don't say who drew the original.**
Their `copyright` is `unknown & hextrans`
(`git grep -l "unknown & hextrans"`).
One monument `.dat` has the comment "created by: Hj.Malthaner",
which may mean only the file.
Next move: ask on the pak128 forum, and write the names in.
