# TODO

Open debt for the pak 3D-modelling work;
`CLAUDE.md`, "Open debt registry", says how entries are kept.

## Open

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

**Some landmarks still paint their walls by hand.**
Eight draw them with the words of the city houses (`tools/threed/words.py`),
`RADIO_TOWER_0`, `SMALL_MANOR`, `HOUSE_RUINS_0`, the churches
and the other town halls with shaders and plates of their own.
They read well, so a move is for the code's sake and not for the picture's.
Next move: when one of them is changed anyway,
build its walls with `words.built`,
and drop from `plot.py` and `sights.py` what nothing calls then.

**The thin parts of the houses have thirty thicknesses.**
A `post`, `beam` or `panel` in `cityhouses/specs/` is
anything from 0.2 to 2.8 px thick, most of them 0.6, 0.8, 1.2 or 1.4,
measured one by one.
Next move: let `words.block` know a thin, a usual and a stout one,
leave the number out where one of them does,
and look at the 200 or so parts this moves.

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

**The lit side of grey concrete is darker than pak128's.**
There a sunlit wall of a tunnel is twice as bright as a shaded one
(185 against 91), ours 1.4 times (155 against 110),
while brick and field stone match.
A paler colour lights up both sides.
Next move: let a `Material` in `tools/threed/render.py`
say how much of the light on a flat wall is the sun's,
and give concrete more of it than the rest.

**Four yards of `cityhouses/specs/` are plainer than pak128's.**
The wall of `IND_01_35` is blotched like camouflage
where pak128 has rows of sooty stone,
`IND_05_07` has a plain drum for a concrete mixer,
the machines on the roof of `IND_06_14` are boxes,
and `IND_01_16` has fewer pipes.
Next move: a word for stone sooty in rows, in place of `blotches`,
then a mixer drum as a load of `lorry` in `tools/threed/city_things.py`.

**Ten monuments, two level crossings, two menus and the tool cursors
don't say who drew the original.**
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
