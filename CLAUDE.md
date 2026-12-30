# CLAUDE.md

This fork exists to port Simutrans to a **hex grid** (`SupraSummus/hextrans`).
The pak128 sprites are drawn for the square-tile dimetric projection
and can't be reused on hexes,
so assets are remade as **3D models** in code
and rendered through the hex camera.
The goal is a structurally correct model that reads well from hex angles
and stays recognisably pak128.

Where pak128 has hand-drawn art of an asset, that art is the reference:
a remake keeps the outline, the parts and the colours of that one object,
not only its kind.
It departs from them where the hexes force it:
in the bends and junctions of ways, in the directions pak128 did not draw,
and in the ground of a building ("Buildings and their ground").
Ground tiles have no such art,
but their silhouettes must match `LightTexture`.

## Engine facts

Orientation, camera, slope encoding, sun direction and sheet layout
are facts of the engine and the pakset: look them up rather than fit them.

The engine repo is `SupraSummus/hextrans`,
expected beside this checkout (`../hextrans`);
its `simutrans` branch is the square-grid upstream.

- tile to screen: `display/viewport.cc`
- compass directions: `dataobj/koord_hex.cc`
- slopes and ribis: `dataobj/ribi.h`
- hex camera and lighting: `display/hex_proj.h`,
  mirrored by `tools/threed/hex_synth.py`
- `.dat` keys: the matching `descriptor/writer/*_writer.cc`
- pak128 art conventions: `devdocs/128painting.txt`

Facts that are easy to get wrong:

- **Hex way axes pair opposite edges, not corners.**
  A way enters at one edge midpoint and leaves at the opposite one,
  along `(0, 1)` for NS, `(√3/2, 1/2)` for NE-SW
  and `(√3/2, -1/2)` for NW-SE.
- **A `.dat` offset such as `…,0,32` is applied when drawing**,
  not baked into the cell.
  It differs per asset, and `SquareCamera.screen_center_y` compensates for it.
- **The world unit is the tile's edge.**
  A square tile spans `[-0.5, +0.5]`,
  a hex has circumradius 1 and is √3 between opposite edges.
- **World z=0 is the plane the engine draws the image on**,
  usually the ground.
  For a bridge span it is the deck top, on every tier,
  so an upgraded bridge doesn't tilt;
  `bridge.TILES` says where the ground lies under it.
- **Two ramps of eight colours are the owner's** (`special_colours.py`):
  the engine swaps them by exact RGB, which shading would change.
  pak128 paints the blue steel of its ways in them.
  Painting a model in them is enough: `render` keeps them exact.
- **A window shines at night only in one of a few exact colours**
  (`special_colours.SPECIAL`; its greys stay pale at night).
  Painting it in one is enough here too,
  and nothing else comes out in one.
  Where pak128 lit only some windows, the glass is `panes.SomeLit`.

## Modelling

One scene serves the square and the hex projection and every sheet entry:
camera, layer and lighting are arguments of the renderer
(`tools/threed/render.py`), not part of the scene.

A model says what the thing is, not which pixels it had.
Its description names the parts a person would name,
in numbers and a few paints that a person could have written:
a row of windows is a count and a spacing, not a colour per strip.
Shade comes from the light, wear from a grain,
and things of one series share a description.
A key that only one cluster of pixels needs is left out,
even if the diff score falls for it;
the object still has to be recognisable as that one of pak128.

Winter is the summer model under snow (`tools/threed/snow.py`),
baked for what pak128 drew in winter;
`square_diff --winter` compares the two.

The views of an original were painted by hand and may contradict each other,
in length, in light or in what stands where,
so that no one model can match them all.
Take what most of them agree on, under one light,
and where they differ the simpler shape;
don't bend a model to fit a single view.

An asset's source never reads its reference PNG.
Pakset textures, such as the climate ground, may be used as materials.

Compare each layer of an object as pak128 drew it, whole and on its own:
a composite of layers hides errors in them,
and a single tile of a building shows only a piece.
The square view does not tell how far back a part stands:
look at the hex sheet too,
where a part with a wrong depth or `foot` hangs in the air.
The square view also draws ways, and what stands beside them, √2 larger,
so judge the thickness of wires and posts on the hex sheet.
`tools/threed/crop_ref.py` crops a cell,
`tools/threed/square_stitch.py` stitches a building from the history.
`tools/threed/square_diff.py` lays the models of a scene, or of all,
over the views pak128 drew and lists the worst first,
to choose what to work on;
`tools/threed/sprite_diff.py` does it for vehicles, people and trees.
The diff score (also of `tools/threed/diff.py`)
catches regressions and shifts;
it is not the goal, and a better structure may lower it.
Of the way axes, only N-S and NW-SE have a square counterpart to diff.

The measure of a design is C. A. R. Hoare's
("The Emperor's Old Clothes", Turing Award lecture, 1980):

> There are two ways of constructing a software design:
> One way is to make it so simple that there are obviously no deficiencies,
> and the other way is to make it so complicated
> that there are no obvious deficiencies.
> The first method is far more difficult.

Aim for the first:
one rule that treats like things alike,
rather than a rule and its special cases.

## Authorship and licence

`copyright` in a `.dat` lists the authors of what is drawn,
joined by ` & `, the original's first:
`Fabio Gonella & hextrans` for a remake, `hextrans` for a new object.
An original author stays after their PNG is deleted,
and one nobody recorded is `unknown`.
`tools.bake_all` adds `hextrans` to whatever draws from a `*_hex*` sheet.

A remake follows one particular object, not only the style,
so it is a derivative work and keeps the licence of its original:
the Artistic License 2.0 unless the `.dat` names another.
A model counts as graphics, not as a script (`README.txt`, "License matters").

## Open debt registry

`TODO.md` holds the open debt, a paragraph per item with a concrete next move.
Something wrong you notice and leave for later goes there;
a resolved item is deleted.
The rules here are stated without their exceptions:
where the tree breaks one, that is debt.

## Repo layout

- A model lives in a directory of its own next to the asset it generates,
  its bake in `scene.py`, or `build_pakset.py` for the ground tiles.
  `python3 -m tools.bake_all` runs them all.
  The tiers of a way, bridge or tunnel are one table in one `scene.py`.
- Rendering, projection, kits of parts and diffing are in `tools/threed/`.
- `devdocs/reviews.tsv` records which objects were reviewed and when.
  `python3 -m tools.reviews` suggests what to look at next
  and adds a review with `--add`;
  what is wrong with the object goes in `TODO.md`.
- `devdocs/likeness.md` says how a change to a model is checked and reviewed,
  which low scores are right, and what was tried without gain.
- The Makefile's `DIRS64`, `DIRS128`, `DIRS176` and `DIRS250`
  list every directory with a `.dat` to pack:
  the size of a cell belongs to the whole directory.
- A bake that replaces a pak128 deliverable keeps its `.dat`.
- Legacy art stays while something is compared against it or drawn from it,
  and is then deleted.
- **Generated outputs are committed**, flat, one shade per quad;
  the release build bakes them again lit per pixel
  (`PAK_RENDER=fine`, see `render.LIGHTING`).
  A PR rebakes the scenes it changes,
  and CI's `rebake-constant` job checks for the same bytes.
  So a baker uses `render.dot` and `render.unit`,
  not `np.dot` or `np.linalg.norm`, whose last bit depends on the CPU.
  Edges may run through the middle of a pixel:
  `raster.c` decides which side shows, so a model rounds nothing against it.
  `PAK_REDRAW=true` draws every picture again with shaken vertices
  and fails at one that hangs on rounding.
- **Unchanged models are not rendered again** (`tools/threed/render_cache.py`).
  An edit to a function renders again only the models that use it,
  so split modules by subject, not for the cache.
  A shader must not read a file or a changing global, but capture the value.
- **A scene opens no processes of its own**
  but hands its objects to `tools/threed/jobs.py`,
  which also keeps two of them from writing one `.dat` at once.
- **The loops over triangles and samples are in C** (`tools/threed/raster.c`),
  compiled when first needed, so a bake needs `gcc` or `clang`.
  Models, shaders and lighting are Python.
  A shader gets the points of all its quads in one call,
  so it must colour each point by itself,
  and quads that look alike should share one shader, not each have a copy.

## Where to start

| Asset | Look at | Shared code |
| --- | --- | --- |
| ground tile | `landscape/grounds/texture_lightmap/` | `hex_synth.py` |
| track | `infrastructure/rail_tracks/hex_rail_tracks/`, `rail_params.py` | `way_topology.py`, `way_bake.py` |
| road, canal, river | `infrastructure/roads/hex_roads/`, `road_params.py`, `devdocs/hex-road-style.md` | `way_surface.py`, `way_bake.py`, `way_preview.py` |
| elevated road or track | `infrastructure/road_elevated/hex_road_elevated/` | `viaduct.py`, `piers.py`, `girders.py`, `parapets.py`, `stonework.py` |
| bridge | `infrastructure/rail_bridges/hex_rail_bridges/`, `infrastructure/road_bridges/hex_road_bridges/` | `bridge.py`, `viaduct.py`, `piers.py`, `girders.py` |
| tunnel | `infrastructure/rail_tunnels/hex_rail_tunnels/`, `infrastructure/tunnel_params.py` | `stonework.py`, `viaduct.py`, `parapets.py` |
| way object, power line | `infrastructure/catenary_all/hex_catenary/`, `infrastructure/powerlines/hex_powerlines/` (176 px cells) | `wires.py`, `way_bake.py`, `way_topology.py` |
| sign, signal | `infrastructure/road_signs/hex_road_signs/`, `infrastructure/rail_signals/hex_rail_signals/` | `signs.py`, `building_kit.bake_keyed` |
| crossing | `infrastructure/road_rail_crossings/hex_crossings/`, `infrastructure/road_water_crossings/hex_drawbridges/` | `crossing.py` |
| stop, platform, parking | `infrastructure/road_stops/hex_stops/`, `infrastructure/rail_stations/hex_platforms/` | `through_stop.py`, `shelter.py`, `plot.py` |
| terminal, depot | `infrastructure/road_stops/hex_terminals/`, `infrastructure/depots_rail_road_tram/hex_depots/` | `plot.py`, `shelter.py` |
| harbour | `infrastructure/water_all/hex_water/` | `plot.py` |
| house, workplace | `cityhouses/specs/*.toml` | `words.py`, `bodies.py`, `city.py`, `city_things.py` |
| block of flats | `cityhouses/hex_blocks/flats.toml` (rows and liveries), `flats.py` (the kit) | `city.py`, `named.py` |
| one-tile attraction | `special_buildings/hex_landmarks/` | `words.py`, `sites.py`, `plot.py`, `props.py`, `sights.py`, `sculpture.py` (statues) |
| one-tile station building | `infrastructure/station_buildings/hex_station_buildings/` | `plot.py`, `props.py` |
| town hall | `special_buildings/townhalls/hex_townhalls/`, `…/hex_palace/` | `sites.py`, `plot.py`, `drawn.py` |
| headquarters | `infrastructure/headquarters/hex_hq/` | `sites.py`, `plot.py`, `trees.py` |
| factory | `factories/hex_mines/`, `factories/hex_oil/` (3x3) | `sites.py`, `props.py`, `factory_kit.py` |
| attraction, large station | `special_buildings/hex_city_sights/`, `infrastructure/station_buildings/hex_large_stations/` | `sites.py`, `props.py`, `sights.py`, `textures.py` |
| vehicle, private car, ship, aircraft | `vehicles/hex_vehicles/` | `sprite_kit.py`, `riders.py` |
| pedestrian | `base/pedestrians/hex_pedestrians/` | `sprite_kit.py`, `riders.py` |
| tree, cactus | `landscape/trees/hex_trees/`, `landscape/groundobj_static/hex_cacti/` | `plants.py`, `sprite_kit.py` |
| tree by a building | `special_buildings/hex_city_parks/` | `trees.py`, called through `props.py` and `plot.py` |
| menu button, tool cursor | `base/misc_GUI_64/hex_terraform/` | `hex_synth.py` |

The docstring of a one-tile building says which layouts the engine expects.
The bake of a way or a building also writes the image block of its `.dat`.
What a wall, a roof or a yard is laid with is in `tools/threed/laid.py`.

A house or a workplace is a table in `cityhouses/specs/*.toml`,
in the words that the docstring of `tools/threed/words.py` explains;
one that differs from another only in colour or height is `like` it.
A landmark says its walls and roofs in the same words, with `words.built`.

### Things that move

- The engine sets the standard:
  twelve headings, drawn on the way's axis with z=0 its surface
  (`documentation/moving-object-art.md` there).
  The engine moves a sprite to its lane or sidewalk, the art does not.
- Everything keeps pak128's proportions:
  `length` counts sixteenths of the tile's edge, the world unit,
  and the front lies a quarter of an edge ahead of the origin.
- Player colours and lights are exact RGB values (`special_colours.py`),
  so these sprites are flat in the release bake too.
- A vehicle is described by its parts in `hex_vehicles/specs/*.toml`,
  in the words of `named.py`, `afloat.py` for ships and `aloft.py` for aircraft:
  a body, a row of windows, a stripe, bogies, a hull, a wing,
  and `like` for the sisters of a series and for a livery.
- The trees are described in `landscape/trees/hex_trees/trees.toml`,
  in the words of `plants.py` beside it:
  the lobes of a crown, boughs, whorls, fronds, and named paints.
  An age is the tree with some words changed.
- A description says what a person would say of the thing.
  Don't read numbers off the pak128 sheets, which are in the history only,
  to fit a model to their pixels.

### Buildings and their ground

The engine draws the climate's ground under every building,
so paint only what the building brings along, and decide how far it goes:

- a plot of its own, a churchyard or a fenced square, is a rectangle
  with the engine's ground outside it;
- the paving of a building on a town square,
  and a platform that joins the next one, go on to the edges of the hex;
- one that stands in the open, such as a tower, paints nothing.

In the city `lay` of `tools/threed/words.py` decides this
for the houses and workplaces; a block of flats is always paved.

A building is modelled on the square plot of its original,
and `square_diff` compares that.
Ground that goes on to the edges of the hexes is laid twice:
`building_kit.ground` on the plot and `building_kit.apron` past it,
which `square_diff` leaves out
(on one tile, `plot.paved(to_hex=True)` lays both).

### Multi-tile buildings

- **Footprint.**
  `BackImage[layout][y][x][h]` lands on axial tile `pos + (x, y)`,
  +x SE and +y S, so `Dims=w,h` is a rhombus of hexes.
  Stand the building on the plot of its original,
  a rectangle inside the rhombus (`props.plot_of`).
  Where that is too large for the hexes, as a square of 3x3 or 4x4 is,
  `Site.shrink` bakes the whole model smaller.
  `sites.py` leaves the tiles outside the hexagon round the drawn ones
  out of a factory's footprint, free for roads and other buildings;
  the engine stops at load when any other building has such tiles.
- **Layouts.**
  Bake all six, one per side:
  a turn of the map by 60° turns every building with it,
  and with fewer the engine shows a folded layout's images
  on the turned footprint, its tiles in the wrong places
  (`building_desc_t::adjust_layout`).
- **Fence.**
  A straight fence round the plot
  leaves the engine's own ground outside it;
  the plot goes in the `Site` entry too,
  so that the engine lets the ground move at the tile corners outside it.
- **Pits.**
  A model may reach below z=0, into the ground, with `Site(dug=True)`:
  each tile then shows what is seen through its own ground.
  `factories/hex_quarries/ground.py` builds such ground.
- **Lighting.**
  `render_tiles` darkens the engine's ground round a building.
  Pass `ground=False` where that ground is not flat at z=0, as the docks do.
- **Orientation.**
  A wall parallel to a hex edge (0°, ±60°) shows as a horizontal or 45° line,
  the lines of the tile grid.
  A wall along a road direction (90°, ±30°) shows as a vertical or ~18° line.
  A frame aligned with the rhombus's long diagonal gets one of each,
  and shows two faces to the camera, like pak128's square view.
- `SupraSummus/hextrans-pak128.britain` tried the other route,
  `pak/remap_2d_building.py`: square pixels re-cut onto the rhombus.
  It is cheap, but the square ground stays a diamond
  and the camera does not match.

### Checking in game

A scene's `--preview` draws it on grass and shows only what the scene assumes.
The engine's layout choice and draw order show up in a screenshot of the game
(the script's docstring lists the KINDs):

```
python3 -m tools.ingame_check --place terminal road CarDepot \
    --place through track Depot_train_1936 \
    --place building - Saegewerk --any-year
```

`--night` shows which windows are lit.
It builds the pakset from the art in the tree,
flat unless `PAK_RENDER=fine python3 -m tools.bake_all` ran first.

## Prose line breaks

Markdown here uses [Semantic Line Breaks](https://sembr.org/),
under 80 characters a line.
Apply them to paragraphs you write or change; don't reformat the rest.

## Commits

Subjects are scope-prefixed (`water_ani:`, `ci:`); the body says why.
Commit small and push often; no PRs unless the user asks.

## Syncing with upstream pak128

This fork shares its history with `simutrans/pak128` (branch `master`),
so upstream releases merge in normally.
Merge one when upstream releases,
and when the engine takes an upstream change
whose pakset half lives here:
renamed text files, a new dialog in `menuconf.tab`, a new `.dat` key.

```sh
git fetch --depth=1000 origin main   # a shallow clone has no merge base
git fetch https://github.com/simutrans/pak128 master
git merge FETCH_HEAD
```

Conflicts land in the `.dat` files the hex port rewrote,
and are resolved by keeping the hex side.
First check that upstream changed only keys with no hex meaning,
such as the square-grid `Diagonal[]` and `FrontDiagonal[]` of ways;
a change that is not geometric, like a date, cost or speed,
is carried into the hex file by hand.
In a `.dat` not yet ported such keys merge cleanly
and go when the file is ported.
A hex `.dat` that repoints legacy cells finds them by position,
so an upstream PNG change under one has to be checked as well:
`git diff --stat <merge-base> FETCH_HEAD -- '*.png'` lists them.
