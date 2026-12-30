# Bringing models nearer to pak128

How changes to models are checked,
and which differences from pak128 were looked into already.
The rules of modelling are in `CLAUDE.md`.

## A portion of work

- Choose by `square_diff` or `sprite_diff`,
  but decide by eye: pak128, before and after, side by side and enlarged.
- Look also at the hex sheet, and place a few of the changed objects
  in the game with `tools.ingame_check`.
- After the last change bake everything,
  compare the scores before and after, and record the reviews again.
- Tidy the commits before the push, one per topic with its fixes folded in,
  so that CI runs once.
- The text of the PR names the scores that fell
  and what was not checked.

## Review

Read the change with fresh eyes, and ask:

- Is it in the right direction? Push further, wrap up, or revert?
- Is the mechanism elegant in Hoare's sense:
  symmetric, as simple as possible, without needless special cases?
- Is it honest? Will it confuse whoever works here next?
- Is each test of high value? No test is better than a trivial one.
- Is there too much comment or prose?
- Does it open a refactoring? Do it, or put it in `TODO.md`.
- Do `TODO.md`, `CLAUDE.md` or other docs need a change?

## Low scores that are right

- Wires, catenaries, third rails, monorail tracks:
  a line one pixel wide scores nothing when it is a pixel off.
- Signs, bollards, `fish_swarm`: a few pixels each.
- Signals: the shift that would score best differs by direction and by kind,
  so it is the painter's hand and not a rule.
- `tramway_classic_2`: pak128's straight leaves its near gantry
  to the next tile.
- Pillars of bridges: pak128's run on behind the pillar above and the span
  and stand by the edge of the tile, ours in the middle of the hex.
- Trees and firs: twigs cannot coincide.
- Solar and thermal trackers: pak128 scatters the four on a tile.
- `RES_00_07`, `old_fish_cannery`: drawn in another perspective,
  or lit from the other side.
- `train_big_station_early_ext`: pak128 glazes only the near half.

## Tried, and no gain

- The ribs of `textures.seams` on the roofs of the flats
  and on the `sheets` of the house specs: the colours came out further off.
- One shader for `seams` and `sheeting`, or for `render_coat`
  and `speckle_shader`: each would be a switch between two.
- `lattice` for the truss of the drawbridges and the power pylons:
  options that nothing else uses.
- Lighter cobbles before the flats, and a lighter coat for the solar trackers.
