# Your own scene
1. **Work in metres**, z up, and let the river flow towards -y. If it flows another way, turn the whole scene or put it under an empty.
2. Make a folder, copy `scene.json` of the example into it and change:
   - `lo`, `hi`: the part of the river the camera sees plus 1.5 m upstream. Smaller is faster
   - `level`, `speed`, `first`, `last`, `camera`, `fine` (see settings.md)
3. **Ground:** everything solid under or beside the water: bed, banks, rocks. It becomes a height map, so overhangs are filled down to the ground. Leave plants and thin things out.
4. **Animal, person or thing:** one or more closed meshes with the same number of points in every frame. Give the simulation a simple body without fur, clothes or eyes; a few thousand triangles are enough. Animation 24 frames a second.
5. `blender -b your.blend --python scripts/export_from_blender.py -- SCENE ground=Rocks,Bed animal=Body first=1 last=100`
6. `river.py SCENE cell=.08 save=0` and look at `SCENE/preview`. Animal and rocks must stand where they should before you go on.
7. Render: `blender -b your.blend --python scripts/render_blender.py -- SCENE`. The water is added to your scene, with your camera and lamps.

No animal: leave `animal.npz` away, run only `river.py`.
No Blender scene: write `ground.npz` (`H` heights [x, y], `corner`, `cell`) and `animal.npz` (`first`, `v` [frames, points, 3], `t` [triangles, 3]) with any script; `make_example.py` shows how.

## Light and composition
Water shows what it mirrors. A low sun behind or beside the water gives glitter and lights the drops; an even grey sky makes it dull. Dark surroundings make foam and spray visible. Wet the stones along the water line, or the water looks pasted in.
