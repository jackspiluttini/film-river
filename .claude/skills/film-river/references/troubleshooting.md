# What goes wrong
Most of these happened while the film was made.

| You see | Cause | Fix |
|---|---|---|
| The river slowly runs dry or floods | level not held | look at "water lacks" in the log. Steady is good, growing is bad. Lower `speed`, longer `warm_seconds`, check that `level` lies above the bed and the river can leave at the lower end |
| Water stands too high over all rocks | running water stands higher than still water | lower `level` in scene.json by the amount in the log |
| Water leaks into rocks | rocks thinner than two cells | thicker rocks or smaller cells. Do not remove the test in `openness` that closes faces beside stone |
| Fine box explodes, speeds go to the maximum | jerks of the animal, often hidden under water; feet moving 5 m/s in one frame; water trapped between leg and ground | smooth the animation under water, `least=6`, lift the feet 2 cm off the ground |
| Fine box gains or loses water | border fed wrongly | the edge must be cleared and set anew in every step (`thin`, `refill`). Never only top it up |
| Animal has no effect | mesh is open or inside out, or in another place | close it, normals outwards, compare `animal.npz` with `lo` and `hi` |
| Line or step round the fine box | the two waters stand at different heights | that is what `gap` in join.py is for; wider `band`; bigger box |
| Skin looks like jelly or has lumps in the air | single particles meshed as balls | `loose` in render_blender.py turns them into drops; finer cells |
| Skin is grainy | too little smoothing for the cell size | `soft` and `R` up |
| Holes and air pockets in the water | gaps between particles | `fill` in surf.py closes them, keep it |
| Foam looks like snow or sugar | drops are white and opaque | drops are clear glass; foam is the map with the torn net, not balls |
| Everything is milky | too many foam births, mostly from braking | thresholds `b0`, `t0` up, `brake` down |
| Foam lies still while water moves | pattern fixed to the world | the pattern must use `flow_a` and `flow_b` |
| Foam pulses all at once | every place renewed at the same time | each place has its own phase, keep it |
| Foam smears on steep water | map seen from above | `foam_in_space` takes over there |
| Foam never changes in a longer render | Cycles keeps the first image when persistent data is on | make a NEW image for every frame, as `picture` does |
| Foam vanishes at once | life ends hard | fade with the remaining life |
| Drops as long needles | motion blur of fast drops | `dropblur=.45` or shorter shutter |
| Water has no blur | attribute missing | the skin needs a point attribute called `velocity` in metres per second |
| Out of memory at the start | cells too small | cell x 1.25 halves the particles |
| Works, but very slow | card is full and swaps to normal memory | keep 2 GB free on the card, close other programs |

## How to look for a fault
1. Repeat it small: large cells, few frames, `save=0`.
2. Switch things off one by one: `animal=0`, then render `w_` files instead of `j_` (move the `j_` files away).
3. Compare numbers of the log over time: particles, fastest speed, solver rounds (4 to 8 is healthy, 40 means it does not converge).
4. Only then change the solver, and run `scripts/check.py` afterwards.
