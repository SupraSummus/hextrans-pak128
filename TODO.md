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

**Crowns and crane jibs end at the side of their tile.**
A picture shows only what stands over the hex of its tile,
so what leans out over the edge ends there in a straight cut:
the ends of the jibs of `COM_11_57`, `COM_06_53` and `COM_06_52`,
the crowns of trees beside many city buildings,
most of all `RES_06_44`, `RES_10_26`, `RES_11_10` and `IND_03_05`,
and the corners of the front wall of `IND_00_29`.
`cornfield` loses a lantern in two of its layouts.
Next move: set the trees and the wall further in, in `cityhouses/specs`,
and see whether a jib can be drawn past its tile, as an apron is
(`render.py`), without lying over the house next to it.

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
The awning of `COM_06_03` is chequered and its fence full of posters.
The tower of `RES_02_22` and its three sisters has a lantern on its roof,
and stairs lead up to the door of `COM_00_19`.
Of `IND_06_27` only the tank is patched, and its shaded side is too light.
Tried at the size of the model, the lantern and the stairs do not show,
and `textures.chequered` breaks up on a sloping cloth.
Next move: squares for a slope, counted along it and across.

**Some landmarks still paint their walls by hand.**
`CHURCH_06`, `ST_PETER`, `rmax_mosque`, `Russian_Cathedral`,
`Secession_Chapel`, `CHURCH_04` and `CHURCH_05`
have domes, tracery and rounded roofs, for which
the words of the city (`tools/threed/words.py`) have no name,
and the five town halls `01_CITY` to `05_CITY` are built of parts
that they share already (`hex_townhalls/parts.py`),
as the four sizes of the palace are (`hex_palace/palace.py`).
They read well, so a move is for the code's sake and not for the picture's.
Next move: move one when a new word would serve two of them,
such as a dome on its drum,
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
