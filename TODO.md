# TODO

Open debt for the pak 3D-modelling work;
`CLAUDE.md`, "Open debt registry", says how entries are kept.

## Open

**Some houses are still darker at night than pak128's.**
About 65 have less than half the light of their originals,
a few lit pixels in all,
such as the stair of `COM_01_60` with a string of green lamps
or the shop windows under the awnings of `COM_07_05`.
Next move: none for them all; light what one misses when its house is next
worked on.

**Some icons say less than pak128's.**
Its subway stops show an `M` and whether they have one track or two;
`icons.py` knows only what the `.dat` says, so it shows the platform.
On the airfield `AirStop` is its yellow lines on the bare plate
and `airport_oneway` its white arrow, where pak128 had a paved square
and a warning sign.
Next move: see in play whether anyone mistakes them;
then lay `AirStop` over the cell of the taxiway it is built on.

**The ramp buttons share one tooltip.**
All of them say "Build artificial slopes",
the text of `tool_setslope_t::get_tooltip` in the engine's `simtool.h`.
Next move: name the edge and the height there, from the tool's parameter.

**The suspended monorail lies on the roof of its depot.**
The beam of `Schwebebahn_p_ground` is a front image
(`hex_schwebebahn.scene.Beam`),
and the game draws it over `MonorailDepot`,
which should have it inside under the roof.
`objlist_t::display_obj_fg` (`dataobj/objlist.cc`) draws the front images
of a tile from the last object to the first, and the way is the first.
The art can't help: the way has the same image in a depot
as at any other end of the line,
where the beam has to hide the top of a train.
Next move, in the engine: draw the front image of a depot last.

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

**An elevated way keeps its summer look when the climate changes.**
The climate tool redraws the ground of a tile and what stands on it
(`surface_t::recalc_transitions`, `world/surface.cc`),
but not a way on the deck above, whose `.dat` does have winter images.
It shows after a slope is raised in the arctic,
for the slope takes the climate of its height:
`python3 -m tools.ingame_check --place hill Rail_400_Elevated - --snow
--any-year`.
Next move, in the engine: redraw all grounds of the tile there.

**The corner blocks of flats are not drawn.**
Layouts 4 to 7 of the 504 blocks in `cityhouses/res/blocks`
were corner buildings in pak128, and the measuring leaves them out.
The hex engine never asks for a corner:
`stadt_t::orient_city_building` (`world/simcity.cc`) turns a house
to the one of its six sides that has the most road before it,
and to the first of them where two roads meet.
Layouts 4 and 5 are two of those sides, so a corner drawn there
would stand in the middle of a street,
and 6 and 7, which repeat 0 and 1, are never chosen.
They are not worth drawing before that changes.
Next move, in the engine: a layout for a house
with roads on two neighbouring sides, which meet at 120° on a hex.

**Three names blur where their wall runs steeply across the screen.**
In those layouts a dot of SIMUTRANS on the hut of `HQ2` and `HQ3`,
of Swift on `meat_packing_plant` and of SERVICE on `car_dealer`
is little more than half a pixel wide,
and the walls have no room for wider letters.
The flat bake, one sample per pixel, also drops strokes of thin letters
elsewhere, such as POWER PLANT on `old_powerplant_kraftwerk`.
A face three dots wide was tried and read no better:
M and N lose their strokes, and it has no small letters.
Next move: shorter words there, if anyone minds.

**The carved fronts of two town houses are plain.**
The upper floors of `RES_01_38` and `RES_01_35` are carved from sill to hood,
ours have a frame and a plain wall between.
Next move: panels and garlands under the sills,
once a third house or a landmark needs them too.

**Some houses are still far from their originals.**
The stairs to the door of `COM_00_19` were tried and do not show.
The shaded side of `IND_06_27` is nearly black there and grey in the model,
its trusses are wide plates with round holes,
and its walk sags along two sides.
`RES_00_07` is drawn from a photo, in another perspective.
The bust of `RES_02_33` is another head,
and the machine behind the board of `COM_07_02` a plain cylinder.
The open terrace high up in `COM_11_33` and `COM_11_41` is missing.
Next move: a truss of plates among the words,
once a second building needs one too.

**Private cars were seen in a game only by a trick.**
`tools.ingame_check --place cars` sets them on a road,
but the engine's `-flatmap`, which makes its map, starts from bare settings
instead of the pakset's `default_citycar_life`,
so each car lives for one step; a debugger gave them the life to look at them.
They then drove in their lane on the straights,
and beside the narrowest roads and in some bends on the kerb.
Next move: let `-flatmap` in the engine's `simmain.cc` take the value over,
and look at the lane in the bends there.

**What the trees miss.**
In `landscape/trees/hex_trees/` the twigs of the bare `tree024` and `tree032`
are strokes where pak128 has a haze of single pixels,
and the sprays of `tree121`, `tree130` and `tree140`
do not alternate between light and dark.
Next move: a light and a dark side for each bough's leaves in `plants.py`,
tried on those three.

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

**Ten monuments, two level crossings, two floors of the monorail,
two menus and the tool cursors don't say who drew the original.**
Their `copyright` is `unknown & hextrans`
(`git grep -l "unknown & hextrans"`).
One monument `.dat` has the comment "created by: Hj.Malthaner",
which may mean only the file.
Next move: ask on the pak128 forum, and write the names in.

**The pool of `sh_oasis_seasons` mirrors no palms.**
A shader sees the plan of the unturned model,
so it does not know which way the camera looks.
Next move: give the pool a dark upside-down palm per layout,
if `Site.build` ever learns its layout.

**Some paints are off in tone, one object at a time.**
Laid over pak128 and split by the way each face looks,
the models show no error common to all:
a shaded wall has 0.71 of the light of the sunny one, pak128's median is 0.70,
though from object to object it goes from 0.6 to 0.8,
and a roof turned from the sun has 0.86 of the other in both.
So the light stays, and what is left are single paints.
The cobbles before the 504 blocks of flats are 11 of 255 too dark,
but lighter ones score no better.
Furthest off are the quay and the posts of `canal_ChannelStop`
and `canal_ware_stop`, which are too dark,
and the lighter walls of `COM_06_32`, `COM_08_39` and `COM_06_54`,
which pak128 has much darker on the shaded side only.
Next move: lighten the quay and the posts in `hex_water/canal.py`
and look at them beside pak128;
leave the walls, for one paint can't suit both sides.

**Boards and plaster are still written more than once.**
`fort.py`, `hex_hq/tower.py` and `keep.py` have shaders of their own
for what `laid.boards`, `sheeting` and `speckle_shader` draw elsewhere.
Next move: put the shared ones in and keep what does not lose its look.

**A bake that warns looks like a clean one.**
`tools.bake_all` prints what a baker said only if it fails,
so a division by zero in the catenary passed unseen.
Next move: print the lines with `Warning` of a baker that succeeds too,
or let numpy's warnings be errors in a bake.
