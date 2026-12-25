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

**Unused pak128 sheets lie in `infrastructure/`.**
`tools/threed/icons.py` cuts the icons and cursors from the hex sheets,
so no `.dat` names 238 of the PNGs left there, 47 MB of them.
Next move: let the scripts that still open one,
`rail_tracks/measure_tier.py` and `tools/threed/way_preview.py`,
read it from the history (`tools/threed/old_sheets.py`), then delete them.

**The transformers keep a square icon.**
The images of `infrastructure/powerlines/Trafo_128.png` are lists
that hold the icon and the cursor among the others,
so `icons.bake`, which goes by the keys `icon` and `cursor`, passes them by.
Next move: write both cells in `hex_transformers`' own bake
with `icons.icon` and `icons.cursor`.

**Some icons say less than pak128's.**
Its signals of both eras show the two posts on one plate,
its subway stops an `M` and whether they have one track or two;
`icons.py` knows only what the `.dat` says, so it shows one post
and the platform.
On the airfield `AirStop` is its yellow lines on the bare plate
and `airport_oneway` its white arrow, where pak128 had a paved square
and a warning sign, and on the plates of `old_runway` and `old_taxiway`
the marker is cut off at the corner.
Next move: see in play whether anyone mistakes them;
then take the post from the images of the second era,
and lay `AirStop` over the cell of the taxiway it is built on.

**Signal arms point away from the track on the left.**
With `signals_on_left` the engine moves the right-hand images over,
so a semaphore arm and the bracket of a light reach outwards.
Next move: bake `image_left` in `hex_rail_signals` and `hex_early_signals`
with `stand(left=True)` and the model mirrored across its post,
as `hex_road_signs` does for its arrows.

**The ramp buttons share one tooltip.**
All of them say "Build artificial slopes",
the text of `tool_setslope_t::get_tooltip` in the engine's `simtool.h`.
Next move: name the edge and the height there, from the tool's parameter.

**Slopes that face away from the sun are darker than pak128's.**
Against flat ground the darkest slope of one step has 0.24 of the light here
(behind a single raised south-west corner), and 0.51 with an edge raised;
in pak128 it was 0.80, and 0.51 for a slope of two steps.
The engine only multiplies by the `LightTexture` cell,
so this is a choice of the bake:
`GROUND_SUN`, `GROUND_AMBIENT`, `RELIEF` and `SLOPE_DARKENING`
in `tools/threed/hex_synth.py`, set so that every slope shows.
Next move: raise `GROUND_AMBIENT` until the darkest face has about 0.5,
keep `_check_slopes_show` in `texture_lightmap/render.py` true,
and judge it on hilly ground in the game.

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
- the worst by shape and colour together
  are the building sites `RES_06_15`, `RES_06_09`,
  the wooden house `RES_20_01`, the L of `RES_00_12`, the cottage `RES_00_07`,
  the fair `COM_06_03`, the watermill `IND_03_05`;
- pak128 drew the second side of the villas (`RES_15_15`, `RES_14_19`)
  as the mirror image of the first, and both sides of `RES_06_60` alike,
  so no model is close to both and `square_diff` keeps them near the top;
- the woman of `RES_00_52` is the `goddess` of the landmark `denkforum`,
  drawn better there (`special_buildings/hex_landmarks/monuments.py`);
  she is one function with her beds and trees,
  so first split her off into a kit, `tools/threed/sights.py` say;
- the vans in the yards of the masts (`IND_07_01`) are a fifth too small;
- `COM_11_48` and `COM_11_49` have a dome that cuts into the glass slab
  behind it, since the three towers do not fit the tile as they were drawn;
- the scaffolds and diagonal braces of the building sites are missing
  (`COM_11_57`, `COM_06_52`);
- forklifts and some hidden cars are missing (`IND_10_24`, `RES_06_03`),
  and the tanks `IND_05_04` and `IND_07_04`
  are still piles of boxes and drums;
- 53 of the 352 houses and 30 of the 331 workplaces
  are still boxes with window rows read off the picture
  (`solids` other than `by hand` in `specs.json`), blurred where
  the window finder failed (`RES_08_12`, `RES_12_09`),
  and another 46 and 69 are boxes by hand without `bodies`;
- ten of those were tried as `bodies` and scored lower than their boxes,
  so the boxes stayed: the windmill `IND_01_16`,
  the building site `RES_06_16`, the mast and dish of `COM_10_12`,
  the hotels `RES_01_50` and `RES_09_35`,
  `RES_06_52`, `COM_00_08`, `COM_00_19`, `COM_07_05` and `IND_05_19`:
  next measure the outline on the original before the details;
- six workplaces have no window at the back (`IND_08_16`);
- the towers `COM_06_32` and those like it are smooth
  where pak128 has stained panels;
- the loggias of the slabs `RES_08_38` and those like them are painted flat,
  where pak128 shows another side of the recess in each view:
  next a window of `city_bodies.py` that is as deep as it says;
- the vines on their posts beside `RES_05_02` are missing,
  and the tree in front of `RES_02_15`;
- the two boxes on the glass slope of `COM_11_59`
  are misread from the lines between its panes;
- the crowns of the trees are round and dense,
  where pak128 drew forked, airy ones (`RES_06_32`, `COM_11_33`):
  next a crown of several clumps in `tools/threed/trees.py`;
- pictures and lettering on walls are plain patches
  (the mural of `COM_10_19`, `MOVIE DROME` on `COM_05_17`,
  the face on `COM_09_22`),
  and the legs of `IND_06_27` stand upright instead of splayed;
- the corn of `IND_00_03` is darker in the release bake, where its rows
  shade each other;
- signs that cannot be read in the original stay rectangles
  (`COM_00_05`, `COM_00_21`, `COM_01_21`, `COM_06_04`, `IND_07_18`).

Next move: the tanks with the `silo` of `city_things.py`,
as `IND_05_25` has it, then `RES_08_12` and `RES_12_09`
in the `bodies` of `RES_12_12` with paints of their own,
as `RES_11_40` and `RES_06_47` are.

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

**A few factories are still squeezed onto the hexes.**
`grain_mill` and `cow_farm` were narrowed by hand,
before `Site.shrink` could make a whole model smaller,
so their yards are too narrow for what stands in them.
Next move: measure the plots again on the originals,
and set `shrink=True`, as for `waste_disposal`.

**The streak on curved metal is weak.**
In the flat bake `Material.sheen` goes by the cosine to the sun,
one curve between the refinery's tanks and the mast of `wind_kraftwerk`.
pak128's mast is white where the cosine is 0.5
and the foot of the lean-to at `Geothermal powerplant_kraftwerk` dark:
its streak lies where a surface comes nearest to the sun,
whatever the cosine is there.
So the mast darkens to 97 of 255 where pak128's falls to 3,
and the vault and the lean-to of the power plant show no streak at all.
On the hexes the sun stands behind what one sees,
and an upright drum shows only the darker half of the curve.
Next move: a curve by the share of the largest cosine the drum or vault has,
known where `add_frustum`, `vaulted` and `lying_tank` build it,
and a look at the hexes, where the front of a mast must not turn black.

**Two factories miss a detail of their original.**
`cotton_farm_w_fields`: the chimney stands on the ground outside the wall
in pak128, and the grass along the barn grows in rows;
the ladles of `steel_mill` are too neat,
and the glow in its casting hall is a ball without a halo.
Next move: the chimney and the tufts in `factories/hex_farms/scene.py`,
measured on layouts 2 and 3 with `square_diff`.

**pak128 is lit from lower than our buildings.**
Measured on 598 views of the originals, faces of one paint against each other:
a flat top is 1.06 times as bright as the lower left wall (ours 1.21),
the lower right wall 0.70 of it (ours 0.71),
half of the originals between 0.60 and 0.81: there is no one light.
`SUN_DIR` is 60° up; a sun at 45° would come closer to the tops.
Our colours were chosen under the present light and make up for it:
with them as they are, `colour` in `square_diff` loses by a lower sun,
and with every paint chosen anew it gains 0.001.
So leave the sun where it is.
What does count is paint, up to `building_kit.WHITEST`,
and the palest walls have theirs.
The one light is kept for all buildings, though `hex_houses` loses a little:
the houses that lose have a side wall of 0.55 of the front, not our 0.71,
and one painted darker would turn away with the building.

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

**What the measured vehicles miss.**
`tools.threed.sprite_diff` lists them by family, the worst first.
The rear views of pak128 were often drawn from higher up than its side views
(`Bulk_Truck_4`, `mja-Zil130-128set`),
so a cab stands lower behind its load in the model than there.
The cab of a lorry is one block without a bonnet below it
where its colours do not change (`PMNV_50_Mack`),
the drum of a concrete mixer is a barrel of one width,
and a single stake (`Sentinel_Wood_Lorry`) stands in the middle of the deck.
The two decks of a car transporter (`Car_Transporter_0`)
hide what stands between them in half of the views.
Some diamond pantographs are read as single arms,
all of those too short to show four (`measure.DIAMOND`).
An open body that is cut into sections of two heights (`MHz_Grain_Trailer_0`)
is open in one of them only.
The domes on a boiler are boxes of one colour (`Ceres`).
Each coach is lit as its own drawing (`measure.daylight`),
so one may be a little brighter in the sun than the next.
The private cars were not measured again since `measure.py` reads the light:
`specs/citycars.json` is of the reader before that.
Next move: let `measure.end_walls` raise a section
that the view from behind shows higher than the side view does.

**Lettering on vehicles.**
A band keeps a stretch of another colour from one pixel on,
so large letters can be read from the side ("IORE" on the ore train),
but in the slanted headings of the hex view, of 64 px to a unit,
the strokes fall between the pixels.
The `marks` of an aircraft, read off its sides, fin and wings, do the same:
"COOLED", "TWA" and "AIRBUS" read in the headings along the rows
and are a line of specks in the steep ones.
A mark is kept if a second view shows it too (`measure_plane.marked`),
so the star on the fin of the IL-76 is on one side only.
Next move: a mark of its own in the spec, as `lamps` are:
a text with its place and colour, drawn a pixel wide in every heading.

**What the aircraft miss.**
The engines of the 747s stand a little too far out and look too large,
and the hump ends in a step
(`SAC-Boeing_747-200P_128_set`).
The tailplane of `SAC-Airbus_A380-800C_128_set`
is as deep at its tip as at its root, where pak128's tapers.
Next move: read the edges of the tailplane from the view behind too,
where the wing does not hide them.

**The walls at the ends of a vehicle are read in two ways.**
For ships `measure.walls_and_roofs` asks the drawing with the model over it
what lies on a wall (`reading.Laid`);
for land vehicles `measure.end_walls` counts the rows of the picture.
Both write the same `front` and `back`.
Next move: read the land vehicles with `Laid` too and drop `end_walls`,
if what they lose in score is small.

**The houses of ships are boxes.**
`vehicles/hex_vehicles/ship.py` gives each house a width
and paints its ends and its roof as the views along the ship show them,
but its walls go straight up from the deck, one step to a section,
so the bridge of `MHz-R2A_Push-Tug` is a block to the deck
where pak128's stands on posts.
(A house open up to some height was tried and never lay better,
for the reader takes the bridge and what is under it for one section.)
A derrick reaches across the ship where it stands clear (`ship.gantry`),
but those of `New_Zealand_Star` that touch a house are left as fragments
in the plane amidships.
The hatch amidships of `Black_Osprey` stands too high,
for what lies on its far edge is drawn over its middle.
The funnels of five ships, which the reader takes for a part of the house,
the tanks of two barges and the holds of four
are placed by hand (`ship.FUNNELS`, `ship.TANKS`, `goods.HOLDS`).
Next move: a derrick as a kind of its own in `measure.rigging`,
with its foot amidships and its boom to a side, as `arms` are for trains.

**Sailing ships are rigged by hand.**
`vehicles/hex_vehicles/sail.py` holds the masts, sails and yards of five ships
as a table, for no one view shows how a yard stands.
pak128's sails have a slight texture, ours are flat,
and the staysails of `Sail_Post_Ship_0` are fewer than pak128's.
Next move: shade each sail in two or three cloths.

**Vehicles whose thin parts are plain.**
`ship.gantry` draws two posts and a beam, or a wall,
where pak128's gantries are open frames with braces.
The monorail hangs from a rod up to the beam that pak128 did not draw,
which costs it in the score and is right.
The horses (`team.py`) are modelled by hand,
their legs and shafts near a pixel wide.
Next move: a braced frame as a third kind in `other_rigs`,
tried on `Edmund_Fitzgerald` first.

**What the trees miss.**
The strokes of `landscape/trees/hex_trees` are never smaller
than a few pixels of pak128,
so what it strewed in single pixels is not in the model:
the haze of twigs round the bare `tree024` and `tree032`,
the white specks of bark all over the crown of `tree082`.
Next move: measure how many single pixels a layer has and their colour,
and let `plants.grow` strew as many.

**Shadows left in the measurements of the trees.**
`measure.shadow` tells pak128's shadow from the tree
by its colour and its place,
which fails where the two touch or look alike:
`tree042` keeps a scrap of it left of its foot,
`tree062` one under the right of its bare crown,
the seedlings of `tree022` and `tree081` a piece on the ground,
and the dead `tree072`, `tree122` and `tree133`, black themselves,
some of its boughs.
Next move: cut the part that is the tree itself slid along pak128's
sunlight, whose slope the free shadows of `tree042` and `tree131` show.

**Four ladders.**
`plot.ladder` and those of `hex_mines`, `hex_power` and `hex_food_plants`
draw the same rungs between two rails.
Next move: use `plot.ladder` in the three scenes.

**Two sets of parts for the steel tiers.**
The rail bridges of open steel up to rail_120b stand on
`bridge.Truss`, `TwinPillar` and `OpenDeck`,
beside `viaduct.Lattice`, `Legs` and `Floor` of the elevated tracks.
The bridge's are the truer ones:
with the viaduct's the spans of rail_080, rail_100 and rail_120b
fall from 0.8 to 0.7 in shape (`square_diff`),
and the leaning ends of a truss and the ramps on posts are missing.
The elevated tracks have the bridge's wide stringers now, as bands of the bed
(`hex_rail_elevated/scene.py`).
Next move: see which of `bridge.OpenDeck` and `viaduct.Floor`
can draw both.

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

**The highway_110 tunnel has an upright mouth.**
pak128's leans back with the raking walls beside it,
and its arch reaches down to their feet.
Next move: `lean`, which only a tube has in `tunnel_params.py`,
for the head wall too.

**What the stops and depots still miss.**
The worst views of `square_diff` after the shared causes are gone:
- the platforms (`hex_platforms`) have one post per joint of a row,
  pak128 one at both ends of every tile,
  which only the comparison of a lone tile shows;
- `TrainDepot` has lilac panes on the gables and grey ones on the long walls,
  pak128 lilac ones on whatever side catches the sky;
- the cranes of `Crate_Goods_Dock` and `Long_Goods_Dock` point one way,
  pak128's differ from view to view;
- `Bulk_Dock` lacks the pipe from the silo to the tower.

Next move: choose the panes of `hex_depots/train.py`
by the side of the screen their wall faces, in every layout,
then the pipe of the dock (`hex_water/bulk.py`).

**The button of the wide canal shows only water.**
`icons.icon` lays the middle of a way on the middle of the plate,
and the wall of `canal_030` falls outside it.
Next move: lay a way that wide lower,
so that its far edge is on the plate, and see what that does to the highways.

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
- the monorail's beam, a front image, is drawn over the wall of its depot;
- the pillars stand in the middle of a tile, pak128's on its edge,
  and those of rail_060b lack the pointed tops;
- the struts of rail_200 lean on every pillar, pak128's on one side only;
- the drawbridges: on a NW-SE canal the bow of a passing ship is drawn
  over the left back tower, which is in the back image.

Next move: the pointed tops of rail_060b's pillars.

**render.py projection vs canonical engine math.** Rasterizer uses
`YAW=45°`, `ELEV=29.5°` hardcoded, both empirically calibrated
against the flat tile. The canonical math is
`screen_x = (tile_x-tile_y)*W/2`, `screen_y = (tile_x+tile_y)*W/4`
(`viewport.cc::get_screen_coord`); a 30° elevation gives a 2:1
dimetric exactly. Cross-check that the rasterizer reproduces the
engine projection bit-for-bit, not just close enough — pick this
up before scaling to many assets where rounding errors compound.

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

**What the remodelled sights still miss.**
Against the pak128 originals:
the pool of `sh_oasis_seasons` mirrors nothing,
where pak128 drew its palms and boulders upside down in the water;
the stairs of `Pagoda01` are straight, not arched bridges.
Next move: the bridges in `special_buildings/hex_landmarks/landscape.py`,
from `sights.arch_curve`.

**What pak128 cleared of snow lies under it in ours.**
In its winter views cars leave tracks (`HIGH_SCHOOL_1`,
`hall_extended_station`, `TRIUMPH`),
and paths are swept to the cobbles
(`rmax_clock_tower`, `CUR_01_128_JH`, `CHURCH_02`, `ELEMENTARY_SCHOOL_2`).
Next move: give the `yard` of each a `textures.thawed` along its lines,
as `factories/hex_shops/builders.py` does.

**Small things of pak128's winter are missing.**
Stumps with a white cap (`ForestPlantation`),
the heap of cleared snow of `Simutrans_Fried_Chicken`,
icicles, and the frozen pool and the snowed shrubs of `RES_13_16`.
The roofs of `station_03_02` and `station_03_03` keep a wide bare eave there,
and the spires of `Russian_Cathedral` and `CHURCH_06` are white in part,
where ours are all white or all bare.
Next move: the stumps and the heap, in the scenes' own `winter`,
as `factories/hex_heavy/electronics.py` heaps up its `banks`.

**pak128 shifted some views of a building on its plot.**
Layouts 2 and 3 of `meat_packing_plant`,
all four of `old_fish_cannery` and layout 2 of `PostOfficeOldLarge`
lie 3 to 5 px off where layout 0 puts the same model,
so no place on the plot fits all of them, and `square_diff` counts it
as a wrong shape.
Next move: let `square_diff.measured` try shifts of a few pixels
and report the best one beside the score.
