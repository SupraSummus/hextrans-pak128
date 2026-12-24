# TODO

Open debt for the pak 3D-modelling work;
`CLAUDE.md`, "Open debt registry", says how entries are kept.

## Open

**The nightly renders every lit image on each push to `main`.**
That step took 33 and 41 minutes in two runs of December 2026,
and most pushes change few models.
Next move: keep `.render_cache/` between runs with `actions/cache`
in `.github/workflows/pak128-nightly.yml`,
as `lint.yml` does, under a `render-fine-` key.
First measure a lit bake on disk (a flat one is 270 MB):
both caches share the 10 GB GitHub gives a repository.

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

**The suspended monorail lies on the roof of its depot.**
The beam of `Schwebebahn_p_ground` is a front image
(`hex_schwebebahn.scene.Beam`),
and in the game it is drawn over `MonorailDepot`,
which should have it inside under the roof, 0.46 to 0.55 high.
The depot's roof is a front image already, so the art can't help:
`objlist_t::display_obj_fg` (`dataobj/objlist.cc`) draws the front images
of a tile from the last object to the first, and a way comes first.
Next move, in the engine: draw the front image of the way
before that of a depot on the same tile.

**`tools/threed/blocks.py` holds one tuple.**
The kit of boxes that used it is gone, and four scenes import `FACES`.
Next move: move it to `building_kit.py` and delete the module.

**What the measured city buildings miss.**
`cityhouses/measure.py` piles up boxes, drums, trees and fences,
and `facade.py` paints windows and plain rectangles on them.
A house that needs more is drawn by hand as `bodies` (`city_bodies.py`).
What is left, the most seen first:
- glass over most of a wall is taken for the wall (`RES_06_60`);
- among the older houses these are the weakest:
  the towered villa `RES_02_21`, the timbered `RES_02_28` and `RES_11_21`,
  the terraces of `RES_10_19`, the balconies of `RES_11_30` and `RES_12_30`,
  and `RES_01_18`, `RES_02_10`, `RES_06_13`, `RES_07_19`;
- the statues and fountains of the small parks are piles of drums
  (`RES_00_52`, `RES_01_23`, `RES_02_39`);
- the rounded wing and the black railings of `RES_15_15` and its kin
  (`RES_14_15`, `RES_14_19`, `RES_15_19`);
- a ramp and lamps are missing on the parking decks (`COM_07_18`);
- the scaffolds and diagonal braces of the building sites are missing
  (`COM_11_57`, `COM_06_52`);
- picket and wire fences are low walls but for two
  (`RES_07_19`, `RES_00_16`),
  forklifts and some hidden cars are missing (`IND_10_24`, `RES_06_03`);
- each of these has one building or two:
  the notched plan of `COM_06_47`, the sloping top of `COM_06_42`,
  the two boxes on the glass slope of `COM_11_59`,
  misread from the lines between its panes,
  the burger of `COM_07_02`, the lattice mast and dish of `COM_10_12`,
  the open sides and struts of the hall `IND_10_12`;
- the corn of `IND_00_03` is darker in the release bake, where its rows
  shade each other;
- signs that cannot be read in the original stay rectangles
  (`COM_00_05`, `COM_00_21`, `COM_01_21`, `COM_06_04`, `IND_07_18`).

Next move: draw the ten weak houses as `bodies`, then go through the yards
with a `fence` on a sheet of originals
and give those with posts a `picket`, as `IND_05_21` has.

**The game crashes when a town grows and a factory's origin is empty.**
`stadt_t::check_bau_factory` calls `increase_industry_density(true)`
each time a town reaches 5000 · 2^n inhabitants
(`industry_increase_every` in `simuconf.tab`).
To name the new factory in a message, `builder/fabrikbauer.cc` calls
`fabrik_t::get_fab( pos.get_2d() )` with the origin of its footprint,
and dereferences the result.
A factory whose footprint leaves that tile out (`tools/threed/sites.py`),
such as `oilkraftwerk` or `bakery` in layouts 0, 2, 4 and 5,
is not found there: a null pointer.
Next move, in the engine: look the factory up on the first tile of
`get_building()->get_footprint( rotation )` instead.

**Seventeen buildings name a climate that does not exist.**
`climates` of `RES_00_14`, twelve more houses and two works says `artic`,
as in pak128 since 58276aff,
and `get_climate_bits` in the engine skips words it does not know,
so these are never built in the arctic.
`COM_00_01` and `COM_01_47` say `climates=climates=…`,
so the first word is lost:
the one is never built in the mediterranean climate,
the other never in the tropics.
Next move: write `arctic` (`git grep -lw artic -- '*.dat'` finds them),
drop the second `climates=`,
and offer it upstream.

**The corner blocks of flats are not drawn.**
Layouts 4 to 7 of the 504 blocks in `cityhouses/res/blocks`
were corner buildings in pak128, and the measuring leaves them out:
on a hex layouts 4 and 5 are two of the six sides, and 6 and 7 repeat 0 and 1.
Next move: find out whether the engine could ask for a corner building
where two roads meet, before anything is drawn.

**Many factories follow only the kind of their original.**
`python3 -m tools.threed.square_diff` ranks every scene;
at the bottom are the ones not read off their sheets.
Most of the factories also pave all of their hexes,
where the original has a square plot or no ground of its own.
Next move: remodel the worst, each in a module of its own
as in `factories/hex_shops`, on the plot of its original;
`Site.shrink` fits one that is too large for the hexes.

**pak128 is lit from lower than our buildings.**
Measured on 199 views of the originals, faces of one paint against each other:
a flat top is as bright as the lower left wall (ours is 1.24 times it),
the lower right wall 0.7 of it (ours 0.67).
That is a sun 45° up over an ambient light of 0.63,
where `SUN_DIR` is 60° up and `building_kit.AMBIENT` 0.5.
Our colours were chosen under the present light and make up for it:
with one factor a scene for its walls and one for its roofs
every light tried comes to the same `colour` in `square_diff`,
0.395 to 0.399 on average.
Only every paint chosen anew would gain, 0.449 to 0.465,
0.467 to 0.501 on the 74 pale buildings.
Next move: when a tool reads the paints off the originals for all scenes,
as `cityhouses/measure.py` does for the houses, change the light with it.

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

**The far platform of a double subway station lies too low.**
pak128 drew it about 6 px above the ground,
and `subway.py` of `rail_stations/hex_platforms` has both at one height,
so its views score lowest of the platforms in `square_diff`.
The gravel, kerbs and stairwells of the platforms
are also a shade browner and darker than the originals.
Next move: raise the far platform by 0.1 there
and look in the game whether the two still join over a row.

**A pale line runs between two platforms back to back in a lit bake.**
Where the platforms of two parallel tracks meet,
the outer edge of each shows as a faint line along the island.
The joints along a row had the same,
until `Reach.end` in `tools/threed/through_stop.py` let them lap by `LAP`.
Next move: let the outer side of a one-sided platform
go as far past `ROW` where another may stand,
and look at two rows with `PAK_RENDER=fine`.

**The old post office stands without its forecourt.**
`old_post` in `station_buildings/hex_large_stations/posts.py`
is 0.94 as wide as the original and lacks the wall and lawn in front,
since two hexes are 1.0 deep where they meet and the original's tile 1.24;
`ModernPostOfficeLarge` has the same.
Next move: model both at the size of the original
and let `Site.shrink` fit them to the hexes.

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
but 2 more of the objects under `SITES` were drawn in four layouts:
`Corn_Farm` and `cotton_farm_w_fields`.
Next move: look at their layouts 1 to 3 (`square_stitch.canvas`),
correct the sides that were made up,
and list the views with `square_diff.all_sides`.

**The engines and wagons of the steel mill are boxes.**
`locomotive`, `wagon` and `ladle` in `factories/hex_heavy/steel.py`
are blocks on wheels, where pak128 drew bonnets, windows and tipping tubs.
Next move: model them after `vehicles/hex_vehicles/`'s wagons at this size.

**What the measured vehicles miss.**
`tools.threed.sprite_diff` lists them by family, the worst first.
The rear views of pak128 were often drawn from higher up than its side views
(`Bulk_Truck_4`, `mja-Zil130-128set`),
so a cab stands lower behind its load in the model than there.
The cab of a lorry is one block without a bonnet below it
where its colours do not change (`PMNV_50_Mack`),
the stakes of the timber wagons stand too high seen along the train
(`Plank_waggon_0`, `Sentinel_Wood_Trailer`),
and the drum of a concrete mixer is a barrel of one width.
Next move: let `measure.end_walls` raise a section
that the view from behind shows higher than the side view does,
and fit the height of posts that stand abreast.

**Lettering and small windows of vehicles.**
A band keeps a stretch of another colour only if it is a few pixels long,
so letters blur into the paint
("COOLED" on the refrigerated A330, the names on the wings of
`SAC-Douglas_DC-3_128_set` and the Constellation)
and some coaches lost their small windows.
Next move: a mark of its own in the spec, as `lamps` are:
a text with its place and colour, drawn a pixel wide,
and for windows a pitch and a width instead of every stretch.

**The houses of ships are boxes.**
`vehicles/hex_vehicles/ship.py` makes every house of a ship as wide as `house`,
one share of the beam for the whole ship,
and derricks stand in the plane amidships,
where those of `New_Zealand_Star` and `Edmund_Fitzgerald` reach across.
A bridge that is short and has a funnel in one section with it
is a red block on `RVg-Steam_Passanger_Ship_0`,
the tank barges have no tank on their deck,
and the hatch amidships of `Black_Osprey` stands a little high.
Next move: read from the `se` view how wide each house is,
where nothing before it hides it.

**What the trees miss.**
`landscape/trees/hex_trees` reads clumps, stems and boughs off one view.
The white boughs that arch through `tree021`,
the forks of `tree030` and `tree081`,
the gaps in the crown of `tree061`
and the white specks of bark all over the crown of `tree082`
are not in the model,
and the twigs of the bare trees are more regular than pak128's
(`tree122`, `tree072`), which is where they score lowest.
Next move: trace the thin dark or white pixels of a winter image
as a tree of strokes in `measure.py`, and let `bare` grow along them.

**Four ladders.**
`plot.ladder` and those of `hex_mines`, `hex_power` and `hex_food_plants`
draw the same rungs between two rails.
Next move: use `plot.ladder` in the three scenes.

**Two tipped heaps.**
`props.pile` and `factory_kit.heap` draw the same loose heap,
the first as uneven ground, the other as stacked cones.
Next move: use `props.pile` in the scenes with the other.

**Steel parts of `factory_kit` carry a brick grain.**
Tanks, silos and steel chimneys are painted by `speckle_shader`,
so under lighting they read as brick, not metal.
Next move: `material=METAL` in place of the grain on those parts.

**Two sets of parts for the steel tiers.**
The walls, arches, parapets and slabs of the bridges are `viaduct.py`'s,
through `road_bridge.RoadDeck`,
but the rail bridges of open steel up to rail_120b still stand on
`bridge.Truss`, `Portals`, `TwinPillar` and `OpenDeck`,
beside `viaduct.Lattice`, `Portals`, `Legs` and `Floor`.
Next move: build rail_100 and rail_120b from the parts of their
elevated tiers (`hex_rail_elevated.scene`) as `road_bridge.arches` does,
then the others, and delete the bridge's own.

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

**The heights of the tunnels are set by eye.**
`infrastructure/measure_tunnel.py` marks the top of a portal with the
steps of its crown on it, and has no marks for
rail_060, road_070 and highway_110;
`tunnel_params.py` splits what it reads into the wall and the `crown`
by eye.
Next move: a mark for the top of the wall under the crown,
and the three missing tunnels.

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

**Smaller things missing from bridges and tunnels.**
- `road_050_tunnel`: the sunk panels beside the arch and in the sides;
- `water_bridge`: the lock keeper's house and yard on the ramps;
- `Schwebebahn_p_bridge`: the legs at the upper end of a ramp;
- the monorail's beam, a front image, is drawn over the wall of its depot;
- the pillars stand in the middle of a tile, pak128's on its edge,
  and those of rail_060b lack the pointed tops;
- the drawbridges: on a NW-SE canal the bow of a passing ship is drawn
  over the left back tower, which is in the back image.

Next move: `viaduct.Arcade`'s sunk spandrels as a shader for a portal,
then a yard beside the lock, which is as wide as the canal.

**The owner's colours are missing from the way objects.**
pak128 paints the catenaries, power lines, transformers, bollards,
railway gates and the plates of rail_400 in the owner's colours;
the remakes have blues that the engine does not swap.
Next move: `special_colours.PLAYER` for those blues.
`way_bake` renders through `livery.render_owned` already,
the signs, signals and transformers would have to.

**Rail_080's high span is the low one.**
pak128 draws it with a deeper girder two steps over the ground (`Image2`),
as it does the taller arches, which `road_bridge.arches` has.
Next move: `high` parts and `BridgeParams.high` for rail_080.

**The steel tiers stop short at the bridge's ends.**
pak128 stands a pier under the bridge edge of a start and a ramp,
as its piers stand on the tile edges;
ours stand at the tile centres, so an end has none.
It also ties the two girders of rail_060b and rail_080 at the bottom,
and stands the ramp's posts on concrete feet.
Next move: the cross ties in `Truss`,
then decide in game whether an end wants a pier of its own.

**Bridges have no winter images.**
Every tier bakes a single season, on road, rail and water.
The pak128 snow cells of each `rail_*_bridge.png`
sit in the rows after its summer block,
in the summer block's order
(the pre-hex `.dat`s, git history).
Next move: a winter colour for each material of `BridgeParams`
(snow on decks, walls and girders),
a second bake to `<name>_hex_winter.png`,
and the `[1]` season keys from `hex_entries`.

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

**The kits hold two palms.**
`props.palm` stands in the oasis and the palace gardens,
`factory_kit.palm` in `special_buildings/hex_landmarks/city.py` alone.
Next move: draw the landmarks' palm with `props.palm`,
compare it with the original, and delete the other.
