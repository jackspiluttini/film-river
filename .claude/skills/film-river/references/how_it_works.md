# How it works
- **flip.py, the water.** FLIP: particles carry the water, a grid makes sure it cannot be squeezed. Each small step: particles to grid, gravity, pressure, new speeds back to the particles, move them. Pressure is solved with conjugate gradients helped by a multigrid. Ground and animal cut cells partly (face fractions), so stones are smooth and not stairs. A small extra term pushes crowded particles apart, so no volume is lost.
- **Keeping a river going.** The upper end lets water in, the lower end is open with the pressure of still water. `current` calculates once how the large flow goes through the real depths; the simulation is pulled softly towards it (`guide_time`). Small movement stays free.
- **white.py, the foam.** After Ihmsen, Akinci, Becker and Teschner, "Unified spray, foam and air bubbles for particle-based fluids" (2012), born from the grid: strong strain, breaking crests, hard braking, movement against the animal. Spray flies, foam rides on the skin, bubbles rise. Thin foam dies first.
- **surf.py, the skin.** Averaged particle positions (Zhu and Bridson 2005), a little smoothing, air pockets closed, marching cubes in slabs so that it fits on the card.
- **finebox.py.** The same solver with smaller cells. Its four sides are set from the saved river in every step. One way only: the box does not change the river.
- **join.py.** Both waters as distance fields, brought to the same height, mixed over a soft band, one mesh.
- **drips.py.** Drops born on the moving skin of the animal: where it hangs down, and where it is pulled hard in a shake.
- **render_blender.py.** One mesh for the water, two maps for foam and bubbles, a torn net that is carried by the speed, point clouds for spray.

## Names in the code
`X` places, `V` / `W` speeds, `N` number of particles, `u v w` speeds on the cell faces, `a b c` the same before the step, `rho` fullness of a cell (1 = full), `phi` distance to solid things (negative inside), `sv` speed of the solid, `fu fv fw` how open a face is, `p` pressure, `d x y z` the equations, `lev` levels of the multigrid, `dx` cell, `o` corner, `K` kind of white water (0 spray, 1 foam, 2 bubbles), `L` life left in seconds, `I` number of a particle, `M` how much foam it stands for.

One film frame is 1/24 s, fixed in `Flip.picture` and `common.Animal`.
