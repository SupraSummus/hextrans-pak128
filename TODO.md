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
were corner buildings in pak128, and the measuring leaves them out:
on a hex layouts 4 and 5 are two of the six sides, and 6 and 7 repeat 0 and 1.
Next move: find out whether the engine could ask for a corner building
where two roads meet, before anything is drawn.

**The walls of `RES_06_48` are darker towards a corner in pak128.**
`stain` darkens a wall evenly all over.
Next move: see how many houses have such a corner before giving it a word.

**The track shows behind `TramDepot`.**
In the game the dead end it stands on runs on past its back wall,
beside the lower wing, for a few pixels.
The outline is pak128's, so the wing should not grow to hide it.
The other depots hide it, or let it out at a gate.
A dead end that stops earlier would do so at every tram stop too.
Next move: set the depot further back and see whether the track still fits it.

**Private cars were seen in a game only by a trick.**
`tools.ingame_check --place cars` sets them on a road,
but the engine's `-flatmap`, which makes its map, starts from bare settings
instead of the pakset's `default_citycar_life`,
so each car lives for one step; a debugger gave them the life to look at them.
They then drove in their lane on the straights,
and beside the narrowest roads and in some bends on the kerb.
Next move: let `-flatmap` in the engine's `simmain.cc` take the value over,
and look at the lane in the bends there.

**Lorries fit their drawings worst of the larger land groups.**
An empty bulk bed shows some five rows of its inside from above,
where pak128 drew one or two,
and in about 21 of 86 lorries the top stands a pixel higher than drawn.
Next move: compare the depth of `bed` in `specs/lorries*.toml`
with the side views, for all lorries at once.

**The houses of ships are flatter than drawn.**
pak128 set dark decks and lit walls side by side,
and painted the sunny side of a hull and a fin paler towards the top;
ours have one shade a face.
Next move: try the light of `aloft.sunlight` on ships
and look at `Nordic_Heron` and `RMS_Baltic`.

**Some firs are still closed cones.**
`props.fir` draws a conifer as pak128 does,
light ragged skirts before a dark inside,
but the headquarters (`hex_hq/yard.py`), `central_park.py`
and the plots of `cityhouses/named.py` still plant a plain `tree`
in the outline `SKIRTS`.
Next move: plant `fir` there and look at each beside its drawing.

**What the trees miss.**
In `landscape/trees/hex_trees/` the twigs of the bare `tree024`, `tree032`
and `tree062` are short strokes where pak128 has a haze of single pixels,
and the bare `tree023` has no long boughs that arch out to the rim.
The fallen `tree060` and `tree061` show a thin stem and a thin crown,
where pak128 draws a thick stem that one can follow into the twigs.
The needles of `tree121`, `tree130` and `tree140` do not lie in sprays
that climb outwards, and `tree122` and `tree133` lack the dark heart.
`tree025` is five round heads where it is one ragged screen.
Next move: let a bough bend upwards on its way (`Tree.bough`),
which `tree023` and the sprays both need.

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
