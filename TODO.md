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

**The workplaces of the city are still described in numbers.**
The flats and the houses are described by their parts
(`cityhouses/hex_blocks/flats.toml`, `cityhouses/specs/`),
a house in 74 values in the median;
a workplace of `cityhouses/hex_work/specs.json` has 197.
Next move: write them in the words of `cityhouses/named.py`,
then drop `tools/threed/city_specs.py` and the reader of the old format
in `tools/threed/city.py`.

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
were corner buildings in pak128, and the measuring leaves them out:
on a hex layouts 4 and 5 are two of the six sides, and 6 and 7 repeat 0 and 1.
Next move: find out whether the engine could ask for a corner building
where two roads meet, before anything is drawn.

**The aircraft and the trees are still drawings, not models.**
A measured aircraft has hundreds of values
in `vehicles/hex_vehicles/specs/airplanes.json`,
and a tree of `trees.json` has 12000, its strokes one by one.
Nobody can read or change them, and they repeat pak128's pixels.
All other vehicles are described by named parts instead
(`named.py`, `afloat.py`, `specs/*.toml`).
Next move for the aircraft: the same words, a fuselage, wings and engines;
`plane.py` and the last `.json` go.
Next move for the trees, after that: a crown of a few named lobes,
each with its place and size, boughs that fork by a rule and fill that crown,
fronds with directions, and snow on the upper side of every layer.
A crown that is one smooth egg, as was tried first,
is less like the tree than what is measured.

**What the measured aircraft miss.**
The small names on some old aircraft (`SAC-Lockheed_Constellation_128_set`)
are specks, and the star on the fin of the IL-76 is on one side only.
Next move: write such a name or star as a part when the aircraft are described.

**What the ships miss.**
The hatch lids of `New_Zealand_Star` stand open in pak128 and are left out,
and so are the thin ropes between the masts of the liners and steamers.
`Rigoletto` has a plainer front, and the net of `Nororn` is a ball.
Next move: `lid` as a word of `hatches`, a slab standing on one edge,
and `lines` for the liners if a rope a third of a pixel thick can be seen.

**Written sides look plain.**
Pak128 shades their pixels one by one, and no rule gives that back:
a factor by height, by turn or by the place in a part
lifts the share of pixels with the right colour from 54 to 55 % at most.
Next move: add the missing parts to a vehicle that looks bare.

**The two sides of a drawing lie apart.**
pak128 drew the views `ne` and `sw` of most vehicles
up to 13 pixels from where the other says the vehicle is.
Trains are placed by `sw`, so that they couple,
the private cars by `ne`.
Next move: place each by its front, a quarter of an edge ahead,
as the engine wants it.

**What the trees miss.**
The strokes of `landscape/trees/hex_trees` are never smaller
than a few pixels of pak128,
so what it strewed in single pixels is not in the model:
the haze of twigs round the bare `tree024`,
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

**A ship passes over a tower of its drawbridge.**
On a NW-SE canal the bow of a passing ship is drawn
over the left back tower (`road_water_crossings/hex_drawbridges/`),
which is in the back image.
Next move: draw that tower in the front image,
and see in game whether it then hides what drives over the bridge.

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
