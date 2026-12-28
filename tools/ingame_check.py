"""See baked assets in the running game, in one command.

Builds the pakset, lays out the asked placements on an empty flat map
through a throwaway scenario, starts the engine on a virtual display,
jumps to them and saves a screenshot:

    python3 -m tools.ingame_check --place through track Depot_train_1936 \\
        --place building - Saegewerk --any-year

`--place KIND WAY BUILDING` (repeatable) puts one group per call in a
row, W to E:

- `terminal`: six dead ends round a junction, the building on each,
  so every hex side is faced once.
- `through`: three straight ways, one per hex axis, the building on
  the middle tile of each (stops on the middle three).
- `island`: as `through`, with a second way beside each and stops on
  its middle three too, so one-sided platforms meet between the two.
- `dock`: a harbour on each of the six faces a dock is built on,
  each on a shore slope with a pond in front;
  WAY is ignored (`-`).
- `network`: the way alone, laid as `tools/threed/way_preview.py`'s
  network of straights, both bend angles, junctions and dead ends;
  BUILDING is ignored (`-`).
- `sign`: the way laid as `network`, BUILDING a sign or signal
  built on each corner and junction of it that takes one,
  so a traffic light stands on every junction.
- `wire`: the way laid as `network`, BUILDING a way object, such as
  a catenary, along all of it.
- `cars`: the way laid as `network`, BUILDING a private car, or several
  joined by `+`, set on it by turns and driving about.
- `bridge`: BUILDING is a bridge, built along each hex axis.
  WAY is the ground its ends stand on: `flat` shows the ramps,
  `road` too, over a road that makes them climb two steps,
  and `water`, over a river;
  `narrow` the starts, `double` start2 and two pillars a tile.
  On the first three, vehicles joined to it by `+` run over it.
- `crossing`: WAY is a road and BUILDING a track,
  crossing on each of the six ordered pairs of hex axes,
  so the level crossing the engine picks for their speeds
  shows its open images on every pair,
  and its closed ones where a vehicle joined to the track by `+` passes;
  over a canal, with a ship, it is a drawbridge;
  `--any-year` needs the .dat files named.
- `convoy`: BUILDING is a vehicle, or several of a convoy joined by `+`,
  running along each hex axis and along a zigzag of 120-degree bends,
  whose chords lie between the axes;
  `--shots N` takes N screenshots, so that it is seen both ways.
- `flight`: BUILDING is an aircraft, flying between two airports whose
  runways lie on different axes; WAY is the taxiway, `air`.
- `hill`: the way along each hex axis over a hill one step high,
  with the vehicles BUILDING names on it as for `convoy`, or `-`.
- `tunnel`: hills two steps high with a tunnel through each;
  BUILDING is the tunnel, joined by `+` to the vehicles if any.
- `building`: one copy per layout, W to E.
  WAY, unless `-`, is laid along the four sides of each copy,
  on the tiles next to it, to show how the building meets a road.
  Factories are built with the factory tool, station extensions with
  the station tool next to a bus stop on a short road S of them,
  anything else with the house tool, which wants a city on the map:
  one is founded in a corner, away from the screenshots.
  A factory shows no smoke and no animation here:
  it lacks its goods, or its store is full.

WAY is a way's .dat name or one of `WAYS` (the first flat way of that
type the timeline offers).  Depots are built with the depot tool,
stops with the station tool.

`--snow` lays it all out in the arctic climate, so the ways show their
winter images, and `--night` turns the lights of the windows on.

`--any-year` rebuilds the pak of each placed object's and way's directory with
the `intro_*` / `retire_*` lines of its .dat dropped, so an object
outside the map's starting year can be placed; `--any-year DAT...`
does that for the given .dat files instead.
The engine checkout is taken from `--engine`
(default: `../hextrans` next to this repo),
the game from its graphical build `build-sdl/`, as `tools/a11y.py` there
says how to make it, and makeobj from `build/`.
Each run has a display and a user directory of its own,
so several checkouts can run theirs at once.
Needs Xvfb, xdotool and ImageMagick's `import`.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from tools.threed.building import LAYOUT_EDGE, NEIGHBOURS
from tools.threed.way_preview import NETWORK

REPO = Path(__file__).resolve().parents[1]
PAKDIR = REPO / "simutrans" / "pak128"
CACHE = REPO / "build-ingame"
SCENARIO = "ingame_check"
NIGHT_KEY = "F11"
SCREEN = (1280, 800)
STEP = 6                # tiles between groups
# Width in tiles of a group of each kind but `building`, which is as wide
# as its copies.
KINDS = {"terminal": STEP, "through": STEP, "island": STEP, "dock": 2 * STEP,
         "network": 10, "sign": 10, "wire": 10,
         "cars": 10,
         "convoy": 3 * STEP, "flight": 3 * STEP, "hill": 3 * STEP, "tunnel": 3 * STEP,
         "bridge": 3 * STEP, "crossing": 3 * STEP}

WAYS = {
    "road": "way_desc_x.get_available_ways(wt_road, st_flat)[0]",
    "track": "way_desc_x.get_available_ways(wt_rail, st_flat)[0]",
    "tram": "way_desc_x.get_available_ways(wt_rail, st_tram)[0]",
    "monorail": "way_desc_x.get_available_ways(wt_monorail, st_flat)[0]",
    "maglev": "way_desc_x.get_available_ways(wt_maglev, st_flat)[0]",
    "narrowgauge": "way_desc_x.get_available_ways(wt_narrowgauge, st_flat)[0]",
    "air": "way_desc_x.get_available_ways(wt_air, st_flat)[0]",
    "water": "way_desc_x.get_available_ways(wt_water, st_flat)[0]",
}

SCENARIO_NUT = r'''// Written by tools/ingame_check.py.
map.file = "flat.sve"
scenario.short_description = "ingame_check"
scenario.author = "tools/ingame_check.py"
scenario.version = "1"

function get_rule_text(pl) { return "" }
function get_goal_text(pl) { return "" }
function get_info_text(pl) { return "" }
function get_result_text(pl) { return "" }
function is_tool_allowed(pl, tool_id, wt, name) { return true }
function is_scenario_completed(pl) { return 0 }

function report(what, e)
{
	if (e != null) print("ingame_check: error: " + what + ": " + e)
}

function clear(pl, c, r)
{
	for (local dx = -r; dx <= r; dx++) for (local dy = -r; dy <= r; dy++) {
		local t = square_x(c.x + dx, c.y + dy).get_ground_tile()
		for (local k = 0; k < 8 && t.find_object(mo_tree) != null; k++) {
			t.remove_object(pl, mo_tree)
		}
	}
}

function place(pl, at, desc)
{
	if (desc.get_type() == building_desc_x.depot) {
		report(desc.get_name() + " at " + at, command_x.build_depot(pl, at, desc))
	}
	else {
		report(desc.get_name() + " at " + at, command_x.build_station(pl, at, desc))
	}
}

function terminal(pl, c, way, desc)
{
	for (local i = 0; i < 6; i++) {
		local d = dir.to_coord(1 << i)
		local tip = coord3d(c.x + d.x, c.y + d.y, c.z)
		report("way", command_x.build_way(pl, c, tip, way, true))
		place(pl, tip, desc)
	}
}

function through(pl, c, way, desc)
{
	// the three axes side by side, three tiles apart along y
	foreach (i, d in [dir.south, dir.southeast, dir.southwest]) {
		local v = dir.to_coord(d)
		local m = coord3d(c.x, c.y + 3 * (i - 1), c.z)
		report("way", command_x.build_way(pl, m - v - v, m + v + v, way, true))
		local tiles = desc.get_type() == building_desc_x.depot ? [m] : [m - v, m, m + v]
		foreach (t in tiles) place(pl, t, desc)
	}
}

function island(pl, c, way, desc)
{
	// w is 60 degrees from v: the parallel way's tiles touch the first's,
	// on the side a lone stop's platform takes (left looking from the
	// S, SE or SW end), so the second way's stops mirror it into an island
	foreach (i, d in [[dir.south, dir.southwest], [dir.southeast, dir.south], [dir.southwest, dir.northwest]]) {
		local v = dir.to_coord(d[0])
		local m = coord3d(c.x, c.y + 4 * (i - 1), c.z)
		foreach (o in [m, m + dir.to_coord(d[1])]) {
			report("way", command_x.build_way(pl, o - v - v, o + v + v, way, true))
			foreach (t in [o - v, o, o + v]) place(pl, t, desc)
		}
	}
}

function dock(pl, c, way, desc)
{
	local faces = [[dir.south, slope.south_narrow], [dir.southeast, slope.southeast_narrow],
	               [dir.north, slope.north_narrow], [dir.northwest, slope.northwest_narrow],
	               [dir.northeast, slope.northeast_narrow], [dir.southwest, slope.southwest_narrow]]
	foreach (i, f in faces) {
		local k = coord3d(c.x + (i % 2) * 6 - 3, c.y + (i / 2) * 6 - 6, c.z)
		local v = dir.to_coord(f[0])
		local m = coord3d(k.x + 2 * v.x, k.y + 2 * v.y, k.z)
		// the pond: the tile two out from the shore and its six neighbours
		local pond = [m]
		for (local j = 0; j < 6; j++) pond.append(m + dir.to_coord(1 << j))
		foreach (t in pond) report("water", command_x(tool_set_climate).work(pl, t, t, "" + cl_water))
		report("slope", command_x.set_slope(pl, k, f[1]))
		place(pl, k, desc)
	}
}

function each_leg(c, build)
{
	foreach (path in NETWORK) {
		for (local i = 0; i + 1 < path.len(); i++) {
			build(coord3d(c.x + path[i][0], c.y + path[i][1], c.z),
			      coord3d(c.x + path[i + 1][0], c.y + path[i + 1][1], c.z))
		}
	}
}

function network(pl, c, way, desc)
{
	each_leg(c, function(a, b) {
		report("way", command_x.build_way(pl, a, b, way, true))
	})
}

function wire(pl, c, way, desc)
{
	network(pl, c, way, null)
	each_leg(c, function(a, b) {
		report("wire", command_x.build_wayobj(pl, a, b, desc))
	})
}

function sign(pl, c, way, desc)
{
	network(pl, c, way, null)
	local done = {}
	foreach (path in NETWORK) foreach (p in path) {
		local key = p[0] + "," + p[1]
		if (key in done) continue
		done[key] <- true
		// a tile that does not take the sign is no error
		try {
			command_x.build_sign_at(pl, coord3d(c.x + p[0], c.y + p[1], c.z), desc)
		}
		catch (e) {}
	}
}

function cars(pl, c, way, names)
{
	network(pl, c, way, null)
	local n = 0
	foreach (path in NETWORK) foreach (p in path) {
		// a dead end or a junction does not take one, which is no error
		local at = coord3d(c.x + p[0], c.y + p[1], c.z)
		if (command_x(tool_add_citycar).work(pl, at, names[n % names.len()]) == null) n++
	}
	for (local i = 0; i < 9; i++) sleep()
	if (world.get_citycars()[0] == 0) report("cars", "none stays on the road")
}

function bridge(pl, c, ground, names)
{
	local desc = bridge_desc_x(names[0]), wt = desc.get_waytype()
	local axes = [dir.south, dir.southeast, dir.southwest]
	local edges = [["south", "north"], ["southeast", "northwest"],
	               ["southwest", "northeast"]]
	// the bridge takes tiles 2 to 6 of each path, and none hides another's
	// ends or pillars
	foreach (i, at in [[-4, -3], [-2, -4], [7, -4]]) {
		local path = steps(c, at[0], at[1], [axes[i]], 8)
		if (ground == "road") {
			local w = dir.to_coord(axes[(i + 1) % 3])
			local road = way_desc_x.get_available_ways(wt_road, st_flat)[0]
			report("road", command_x.build_way(pl, path[4] - w, path[4] + w, road, true))
		}
		else if (ground == "water") {
			foreach (t in path.slice(3, 6)) report("water", command_x(tool_set_climate).work(pl, t, t, "" + cl_water))
		}
		else if (ground != "flat") {
			// each end a slope down towards the other
			foreach (k, e in [path[2], path[6]]) {
				report("slope", command_x.set_slope(pl, e, slope[edges[i][k] + "_" + ground]))
			}
		}
		report("bridge", command_x.build_bridge(pl, path[2], path[6], desc))
		if (names.len() == 1) continue
		local way = way_desc_x.get_available_ways(wt, st_flat)[0]
		foreach (k in [0, 1, 6, 7]) report("way", command_x.build_way(pl, path[k], path[k + 1], way, true))
		run(pl, path, way, names.slice(1))
	}
}

function crossing(pl, c, road, track, names)
{
	// a road on one axis and a track on another, for each ordered pair
	local axes = [dir.south, dir.southeast, dir.southwest]
	local k = 0
	foreach (i, a in axes) foreach (j, b in axes) {
		if (i == j) continue
		local v = dir.to_coord(a), w = dir.to_coord(b)
		local m = coord3d(c.x + 5 * (k % 3) - 5, c.y + 5 * (k / 3) - 2, c.z)
		report("road", command_x.build_way(pl, m - v - v, m + v + v, road, true))
		report("track", command_x.build_way(pl, m - w - w, m + w + w, track, true))
		if (names.len() > 0) run(pl, [m - w - w, m - w, m, m + w, m + w + w], track, names)
		k++
	}
}

// the first building of the type for the waytype, one of today if there is any
function stop_or_depot(type, wt)
{
	local now = building_desc_x.get_available_stations(type, wt, {})
	if (now.len() > 0) return now[0]
	foreach (b in building_desc_x.get_building_list(type)) {
		if (b.get_waytype() == wt) return b
	}
	throw "no station or depot for waytype " + wt
}

// `n` steps from (x, y) off `c`, the first two along dirs[0], then in turn
function steps(c, x, y, dirs, n)
{
	local path = [coord3d(c.x + x, c.y + y, c.z)]
	for (local i = 0; i < n; i++) path.append(path[i] + dir.to_coord(dirs[i < 2 ? 0 : i % dirs.len()]))
	return path
}

// a depot at the start of the path, a stop next to it and one at the end,
// and a convoy between them
function run(pl, path, way, names)
{
	shuttle(pl, path[0], [path.top(), path[1]], path, way, names)
}

// a convoy from the depot at `home` that goes between the stops at `ends`
function shuttle(pl, home, ends, path, way, names)
{
	local wt = vehicle_desc_x(names[0]).get_waytype()   // a tram way says rail
	local stop = stop_or_depot(building_desc_x.station, way.get_waytype())
	if (names.filter(@(i, n) vehicle_desc_x(n).needs_electrification()).len() > 0) {
		local wire = wayobj_desc_x.get_available_wayobjs(wt).filter(@(i, w) w.is_overhead_line())[0]
		for (local i = 0; i + 1 < path.len(); i++) report("wire", command_x.build_wayobj(pl, path[i], path[i + 1], wire))
	}
	foreach (t in ends) report("stop", command_x.build_station(pl, t, stop))
	report("depot", command_x.build_depot(pl, home, stop_or_depot(building_desc_x.depot, wt)))
	local d = depot_x(home.x, home.y, home.z)
	foreach (i, name in names) {
		// the depot sells a tender with its engine
		if (i > 0  &&  d.get_convoy_list()[0].get_vehicles().len() > i) continue
		d.append_vehicle(pl, i == 0 ? convoy_x(0) : d.get_convoy_list()[0], vehicle_desc_x(name))
	}
	if (d.get_convoy_list().len() == 0) {
		report("convoy", "not bought")
		return
	}
	d.get_convoy_list()[0].change_schedule(pl, schedule_x(wt, ends.map(@(t) schedule_entry_x(t, 0, 0))))
	d.start_all_convoys(pl)
	if (d.get_convoy_list().len() > 0) report("convoy", "stays in the depot")
}

function convoy(pl, c, way, names)
{
	local s = dir.south, se = dir.southeast, sw = dir.southwest
	foreach (line in [[-5, -3, [s]], [-2, -4, [se]], [5, -2, [sw]], [-4, -1, [se, s]]]) {
		// a stop stands on a straight
		local path = steps(c, line[0], line[1], line[2], 7)
		for (local i = 0; i < 7; i++) report("way", command_x.build_way(pl, path[i], path[i + 1], way, true))
		run(pl, path, way, names)
	}
}

// a taxiway across the middle of each runway, a depot and a stop at its ends
function flight(pl, c, way, names)
{
	local runway = way_desc_x.get_available_ways(wt_air, st_runway)[0]
	local w = dir.to_coord(dir.southeast)
	local mids = [coord3d(c.x - 3, c.y + 2, c.z), coord3d(c.x + 3, c.y - 2, c.z)]
	foreach (i, m in mids) {
		local v = dir.to_coord([dir.south, dir.southwest][i])
		report("taxiway", command_x.build_way(pl, m - w - w, m + w + w, way, true))
		report("runway", command_x.build_way(pl, m - v - v - v, m + v + v + v, runway, true))
	}
	shuttle(pl, mids[0] - w - w, mids.map(@(m) m + w + w), [], way, names)
}

// the hill takes tiles 2 to 5 of each path
function hill(pl, c, way, names, tunnel = null)
{
	local high = tunnel == null ? 1 : 2
	local ramp = tunnel == null ? "_narrow" : "_double"
	foreach (line in [[-4, -3, "south", "north"], [-2, -4, "southeast", "northwest"], [6, -4, "southwest", "northeast"]]) {
		local path = steps(c, line[0], line[1], [dir[line[2]]], 7)
		report("slope", command_x.set_slope(pl, path[2], slope[line[3] + ramp]))
		foreach (t in [path[3], path[4]]) for (local i = 0; i < high; i++) {
			report("slope", command_x.set_slope(pl, square_x(t.x, t.y).get_ground_tile(), slope.all_up_slope))
		}
		report("slope", command_x.set_slope(pl, path[5], slope[line[2] + ramp]))
		path = path.map(@(t) square_x(t.x, t.y).get_ground_tile())
		for (local i = 0; i < 7; i++) {
			if (tunnel == null  ||  i < 1  ||  i > 5) report("way", command_x.build_way(pl, path[i], path[i + 1], way, true))
		}
		if (tunnel != null) report("tunnel", command_x(tool_build_tunnel).work(pl, path[2], tunnel))
		if (names.len() > 0) run(pl, path, way, names)
	}
}

function tunnel(pl, c, way, names)
{
	hill(pl, c, way, names.slice(1), names[0])
}

function building(pl, c, layouts, name, factory, way, size)
{
	for (local l = 0; l < layouts.len(); l++) {
		local at = coord3d(c.x + layouts[l], c.y, c.z)
		local e = factory ? command_x(tool_build_factory).work(pl, at, "1" + l + "100," + name)
		                  : command_x(tool_build_house).work(pl, at, "1" + l + name)
		report(name + " layout " + l, e)
		if (way == null) continue
		// the rows and columns just outside the footprint, corner to corner
		local x0 = at.x - 1, y0 = at.y - 1, x1 = at.x + size[0], y1 = at.y + size[1]
		foreach (side in [[x0, y0, x1, y0], [x1, y0, x1, y1], [x0, y1, x1, y1], [x0, y0, x0, y1]]) {
			report("way", command_x.build_way(pl, coord3d(side[0], side[1], at.z),
			                                  coord3d(side[2], side[3], at.z), way, true))
		}
	}
}

// `behind` holds the stop's place and the way its road goes on, for each layout.
function extension(pl, c, layouts, name, behind)
{
	local stop = building_desc_x.get_available_stations(building_desc_x.station, wt_road, good_desc_x.passenger)[0]
	local road = way_desc_x.get_available_ways(wt_road, st_flat)[0]
	for (local l = 0; l < layouts.len(); l++) {
		local at = coord3d(c.x + layouts[l], c.y, c.z)
		local b = behind[l][0], on = behind[l][1]
		local s = coord3d(at.x + b[0], at.y + b[1], at.z)
		report("road", command_x.build_way(pl, s, coord3d(s.x + on[0], s.y + on[1], s.z), road, true))
		report("stop", command_x.build_station(pl, s, stop))
		report(name + " layout " + l, command_x.build_station(pl, at, building_desc_x(name), l))
	}
}
'''


def engine_paths(engine: Path):
    # build/ may be headless, and a headless game screenshots black
    return (engine / "build-sdl" / "simutrans" / "simutrans",
            engine / "build" / "src" / "makeobj" / "makeobj",
            engine / "simutrans")


def make_pakset(makeobj: Path) -> None:
    subprocess.run(["make", "-j4", "pakset", f"MAKEOBJ={makeobj}"], cwd=REPO,
                   check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)


def night_key() -> None:
    """Give the built pakset a key that turns full night on; the engine
    has the tool, but no key for it."""
    menu = PAKDIR / "config" / "menuconf.tab"
    menu.write_text(menu.read_text().replace(
        "toolbar[1][13]=simple_tool[42]\n",
        f"toolbar[1][13]=simple_tool[19],,{NIGHT_KEY},4\n"))


def cell_size(folder: Path) -> str:
    """The Makefile's cell size of the art in `folder`."""
    m = re.search(rf"(?m)^DIRS(\d+) \+= {re.escape(str(folder))}$",
                  (REPO / "Makefile").read_text())
    return m.group(1)


def any_year(dats: list[Path], makeobj: Path) -> None:
    """Rebuild each DAT's directory pak with its timeline lines dropped."""
    for folder in sorted({d.resolve().parent for d in dats}):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "src"
            shutil.copytree(folder, copy)
            for d in dats:
                if d.resolve().parent == folder:
                    f = copy / d.name
                    f.write_text(re.sub(r"(?im)^\s*(intro|retire)_\w+\s*=.*\n",
                                        "", f.read_text(errors="replace")))
            path = folder.relative_to(REPO)
            pak = PAKDIR / (".".join(path.parts) + ".all.pak")
            subprocess.run([str(makeobj), "quiet", f"PAK{cell_size(path)}",
                            str(pak), "./"], cwd=copy, check=True,
                           stdout=subprocess.DEVNULL)


def game(binary: Path, user: str, *args) -> list[str]:
    """The command that runs this pakset with `user` as its user directory."""
    return [str(binary), "-set_userdir", f"{user}/", "-objects", str(PAKDIR),
            "-nosound", "-nomidi", *args]


def flat_map(binary: Path, workdir: Path, size: int) -> Path:
    """An empty flat map, generated once per size and cached."""
    cached = CACHE / f"flat-{size}.sve"
    if cached.exists():
        return cached
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    with tempfile.TemporaryDirectory() as user:
        save = Path(user) / "autosave-pak128.sve"
        proc = subprocess.Popen(
            game(binary, user, "-flatmap", str(size)), cwd=workdir,
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # It saves, then can hang in the headless teardown.
        for _ in range(600):
            if save.exists() and time.time() - save.stat().st_mtime > 2:
                break
            time.sleep(0.5)
        proc.kill()
        proc.wait()
        CACHE.mkdir(exist_ok=True)
        shutil.copy(save, cached)
    return cached


OBJ_BLOCK = re.compile(r"(?im)^\s*obj\s*=")


def find_object(name: str):
    """The .dat defining the building, factory, bridge, sign or way object
    `name`:
    `(path, kind, (x, y, layouts))`, kind `building`, `extension`,
    `factory`, `bridge`, `roadsign`, `way`, `tunnel`, `vehicle` or
    `citycar`."""
    for dat in sorted(REPO.rglob("*.dat")):
        if dat.is_relative_to(PAKDIR) or "src" in dat.parts:
            continue
        text = dat.read_text(errors="replace")
        for block in OBJ_BLOCK.split(text):
            if not re.search(rf"(?im)^\s*name\s*=\s*{re.escape(name)}\s*$",
                             block):
                continue
            obj = re.match(r"\s*(\w+)", block).group(1).lower()
            if obj not in ("building", "factory", "bridge", "roadsign", "way",
                           "tunnel", "vehicle", "citycar"):
                continue
            if obj == "building" and re.search(
                    r"(?im)^\s*type\s*=\s*extension\s*$", block):
                obj = "extension"
            m = re.search(r"(?im)^\s*dims\s*=\s*(\d+)\s*,\s*(\d+)"
                          r"(?:\s*,\s*(\d+))?", block)
            dims = (int(m.group(1)), int(m.group(2)),
                    int(m.group(3) or 1)) if m else (1, 1, 1)
            return dat, obj, dims
    raise SystemExit(f"no .dat defines {name}")


def plan(places):
    """Each group's kind, way, name, width in tiles and, for `building`,
    `(pitch, layouts, is_factory)`."""
    groups = []
    for kind, way, name in places:
        if kind == "building":
            _, obj, (dx, dy, layouts) = find_object(name)
            # a layout may reach dy tiles W of its place; and room for
            # the ways round each copy
            alone = way == "-" and obj != "extension"
            pitch = dx + dy + (0 if alone else 2)
            groups.append((kind, way, name, pitch * layouts,
                           (pitch, layouts, obj, (dx, dy))))
        else:
            groups.append((kind, way, name, KINDS[kind], None))
    return groups


def stop_behind(layout: int, depth: int):
    """The tile behind an extension `depth` tiles deep, and the step away
    from it.  One that faces NW, N or NE has its place at its front and
    the rest of itself behind that."""
    edge = LAYOUT_EDGE[layout]
    dx, dy = NEIGHBOURS[(edge + 3) % 6]
    k = depth if edge >= 3 else 1
    return [[k * dx, k * dy], [dx, dy]]


def write_scenario(groups, flat: Path, size: int,
                   snow: bool) -> list[tuple[int, int]]:
    """Write the scenario; return the centre tile of each group."""
    y = size // 2
    x = (size - sum(g[3] for g in groups)) // 2
    calls, centres = [], []
    for kind, way, name, width, extra in groups:
        if kind == "building":
            pitch, layouts, obj, (dx, dy) = extra
            offsets = ", ".join(str(pitch * k) for k in range(layouts))
            centre = (x + width // 2, y)
            calls.append(f"\tclear(pl, coord3d({centre[0]}, {y}, z), "
                         f"{width // 2 + 2})")
            if obj == "extension":
                behind = [stop_behind(k, dy) for k in range(layouts)]
                calls.append(f'\textension(pl, coord3d({x}, {y}, z), '
                             f'[{offsets}], "{name}", {behind})')
            else:
                way_expr = ("null" if way == "-"
                            else WAYS.get(way, f'way_desc_x("{way}")'))
                calls.append(f'\tbuilding(pl, coord3d({x}, {y}, z), '
                             f'[{offsets}], "{name}", '
                             f'{str(obj == "factory").lower()}, '
                             f'{way_expr}, [{dx}, {dy}])')
        else:
            centre = (x + width // 2, y)
            c = f"coord3d({centre[0]}, {y}, z)"
            way_expr = (f'"{way}"' if kind == "bridge"
                        else WAYS.get(way, f'way_desc_x("{way}")'))
            calls.append(f"\tclear(pl, {c}, {max(5, width // 2)})")
            desc_cls = {"sign": "sign_desc_x", "wire": "wayobj_desc_x"
                        }.get(kind, "building_desc_x")
            if name == "-":
                desc_expr = "[]" if kind == "hill" else "null"
            elif kind in ("bridge", "cars", "convoy", "flight", "hill",
                          "tunnel"):
                desc_expr = "[" + ", ".join(
                    f'"{n}"' for n in name.split("+")) + "]"
            elif kind == "crossing":
                track, *vehicles = name.split("+")
                desc_expr = (WAYS.get(track, f'way_desc_x("{track}")') + ", ["
                             + ", ".join(f'"{n}"' for n in vehicles) + "]")
            else:
                desc_expr = f'{desc_cls}("{name}")'
            calls.append(f'\t{kind}(pl, {c}, {way_expr}, {desc_expr})')
        centres.append(centre)
        x += width
    if snow:
        # First, for the spans of bridges, which the tool does not redraw,
        # and last, since a slope takes the climate of its height.
        climate = (f'\treport("snow", command_x(tool_set_climate).work(pl, '
                   f'coord3d(1, {y - 14}, z), '
                   f'coord3d({size - 2}, {y + 14}, z), "" + cl_arctic))')
        calls = [climate, *calls, climate]
    d = PAKDIR / "scenario" / SCENARIO
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(flat, d / "flat.sve")
    houses = any(g[0] == "building" and g[4][2] == "building"
                 for g in groups)
    city = ['\treport("city", command_x(tool_add_city).work(player_x(1), '
            'coord3d(3, 3, z), ""))'] if houses else []
    start = ["function start()", "{", "\tlocal pl = player_x(0)",
             "\tpl.book_cash(2000000000)",
             f"\tlocal z = square_x({centres[0][0]}, {y}).get_ground_tile().z",
             *city, *calls, '\tprint("ingame_check: done")', "}"]
    # the network round its middle tile
    qs = [q for path in NETWORK for q, _ in path]
    rs = [r for path in NETWORK for _, r in path]
    mq, mr = (min(qs) + max(qs)) // 2, (min(rs) + max(rs)) // 2
    network = "NETWORK <- [" + ", ".join(
        "[" + ", ".join(f"[{q - mq}, {r - mr}]" for q, r in path) + "]"
        for path in NETWORK) + "]"
    (d / "scenario.nut").write_text(
        f"{SCENARIO_NUT}{network}\n\n"
        + "\n".join(start) + "\n")
    return centres


@contextmanager
def virtual_display():
    """A display of the size of `SCREEN` that no other program uses."""
    proc = subprocess.Popen(["Xvfb", "-displayfd", "1", "-screen", "0",
                             f"{SCREEN[0]}x{SCREEN[1]}x24"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        yield ":" + proc.stdout.readline().strip()
    finally:
        proc.terminate()
        proc.wait()


def xdo(env, *args):
    subprocess.run(["xdotool", *args], env=env, check=True)


def screenshot(env, jump, out: Path, crop: int, scale: int) -> None:
    """Centre the view on tile `jump` through the jump dialog and save
    the screen round it."""
    xdo(env, "key", "shift+j")
    time.sleep(0.8)
    xdo(env, "key", "ctrl+a")
    xdo(env, "type", f"{jump[0]},{jump[1]}")
    xdo(env, "key", "Return")
    time.sleep(0.5)
    xdo(env, "key", "Escape")
    # the tile under the mouse is highlighted: park it outside the crop
    xdo(env, "mousemove", "4", str(SCREEN[1] - 40))
    xdo(env, "mousemove_relative", "--", "2", "2")
    time.sleep(1.5)
    shot = out.with_suffix(".full.png")
    subprocess.run(["import", "-window", "root", str(shot)],
                   env=env, check=True)
    im = Image.open(shot)
    if crop:
        cx, cy = SCREEN[0] // 2, SCREEN[1] // 2
        w, h = crop, crop * 5 // 8
        im = im.crop((cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2))
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    im.save(out)
    shot.unlink()


def run_game(binary: Path, workdir: Path, jumps, outs, log: Path,
             crop: int, scale: int, night: bool) -> list[str]:
    with virtual_display() as display, \
            tempfile.TemporaryDirectory() as user, log.open("w") as f:
        env = dict(os.environ, DISPLAY=display, SDL_AUDIODRIVER="dummy")
        proc = subprocess.Popen(
            game(binary, user, "-screensize",
                 f"{SCREEN[0]}x{SCREEN[1]}", "-scenario", SCENARIO,
                 "-debug", "2"),
            cwd=workdir, env=env, stdout=f, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                text = log.read_text(errors="replace")
                if "ingame_check: done" in text or proc.poll() is not None:
                    break
                time.sleep(0.5)
            else:
                raise SystemExit(f"timed out; see {log}")
            if proc.poll() is not None:
                raise SystemExit(f"the game quit; see {log}")
            time.sleep(2)
            xdo(env, "mousemove", str(SCREEN[0] // 2), str(SCREEN[1] // 2),
                "click", "1")
            for _ in range(3):
                xdo(env, "key", "Escape")
                time.sleep(0.2)
            if night:
                xdo(env, "key", NIGHT_KEY)
            for jump, out in zip(jumps, outs):
                screenshot(env, jump, out, crop, scale)
        finally:
            proc.kill()
            proc.wait()
    return re.findall(r"ingame_check: error: .*",
                      log.read_text(errors="replace"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--place", nargs=3, action="append", required=True,
                    metavar=("KIND", "WAY", "BUILDING"))
    ap.add_argument("--any-year", nargs="*", type=Path, metavar="DAT")
    ap.add_argument("--out", type=Path, default=CACHE / "shot.png",
                    help="screenshot of the first group; the others get "
                         "-1, -2, ... before the suffix")
    ap.add_argument("--crop", type=int, default=800,
                    help="width in screen pixels round the group; "
                         "0 keeps the whole screen")
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--shots", type=int, default=1,
                    help="screenshots of each group, one after another")
    ap.add_argument("--snow", action="store_true",
                    help="in the arctic climate")
    ap.add_argument("--night", action="store_true",
                    help="in the dark, with the windows lit")
    ap.add_argument("--no-make", action="store_true",
                    help="use the pakset as last built")
    ap.add_argument("--engine", type=Path, default=REPO.parent / "hextrans")
    a = ap.parse_args()
    for kind, _, _ in a.place:
        if kind not in KINDS and kind != "building":
            ap.error(f"unknown KIND {kind}")

    binary, makeobj, workdir = engine_paths(a.engine)
    if not binary.is_file():
        raise SystemExit(f"no graphical engine at {binary}; "
                         "`tools/a11y.py` in the engine says how to build it")
    if not a.no_make:
        make_pakset(makeobj)
    if a.any_year is not None:
        any_year(a.any_year or [
            find_object(n)[0] for kind, way, names in a.place
            for n in names.split("+") + [way] * (kind != "bridge")
            if n != "-" and n not in WAYS], makeobj)
    if a.night:
        night_key()
    groups = plan(a.place)
    size = max(32, sum(g[3] for g in groups) + 24)
    jumps = write_scenario(groups, flat_map(binary, workdir, size), size,
                           a.snow)
    jumps = [j for j in jumps for _ in range(a.shots)]
    CACHE.mkdir(exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    outs = [a.out if i == 0 else a.out.with_stem(f"{a.out.stem}-{i}")
            for i in range(len(jumps))]
    errors = run_game(binary, workdir, jumps, outs, CACHE / "game.log",
                      a.crop, a.scale, a.night)
    for out in outs:
        print(f"wrote {out}")
    for e in errors:
        print(e)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
