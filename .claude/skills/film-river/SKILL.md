---
name: film-river
description: Simulate and render realistic flowing water (rivers, streams, rapids) with foam, spray and a moving animal, person or object in it, using NVIDIA Warp and Blender. Use when the user wants river or stream water, a character wading, swimming or climbing out of water, white water round rocks, or wants to change, fix or speed up water made with the scripts of this repository.
---

# Film river

The scripts in `scripts/` are the tools. This skill is the experience of using them: what to do in which order, what to change, and what went wrong before. They made a finished film shot with about 100 million particles in 34 minutes on one RTX 3090.

**Good for:** water that flows over ground, round rocks and round one moving, closed mesh.
**Not made for:** open sea, a glass of water, high waterfalls, several separate moving objects (join them into one mesh), rivers that overhang (the ground is a height map).

## First: ask and look
1. Ask what the shot is (what moves in the water, how close is the camera, how long) and whether they have a .blend file. If they only want to try it, use the example.
2. Check the card: `nvidia-smi`. An NVIDIA card is needed. Memory decides the cell size, see `references/settings.md`.
3. Ask before installing anything or starting a run of more than about ten minutes, and say how long it will take.

## Set up
`python -m pip install warp-lang numpy` in any Python 3.10 or newer, and Blender 4.2 or newer. The first run compiles for some seconds.

## The order (always small first)
```
python scripts/make_example.py  SCENE                 # or your own scene, see references/your_scene.md
python scripts/river.py    SCENE cell=.08 save=0      # 1. rough: does the river run where it should? seconds
python scripts/river.py    SCENE                      # 2. the real river
python scripts/finebox.py  SCENE                      # 3. finer water round the animal
python scripts/join.py     SCENE                      # 4. both become one surface
python scripts/drips.py    SCENE                      # 5. water running and flying off the animal (optional)
blender -b --python scripts/render_blender.py -- SCENE example=1          # the example
blender -b shot.blend --python scripts/render_blender.py -- SCENE         # your own scene
```
Without an animal: only `river.py`, then render. Change **one thing at a time** and look at the pictures after every step; the grey pictures in `SCENE/preview` show movement and shape in seconds. Judge movement in at least 24 frames in a row, never in one still.

Do not go to the next step before this one is right:
- **river:** water lies in its bed, does not climb or run dry ("water lacks" in the log stays steady), waves stand behind rocks, white only where water breaks
- **fine box:** its number of particles stays close to "the river would have"
- **join:** no line, step or change of foam at the border of the box
- **render:** foam tears into a net and moves with the water, water is darker than you expect

## Rules that saved the most time
- One heavy program at a time. Close Blender while simulating.
- Halving the cell size means 8 times the particles and about 16 times the work. Make the box finer, not the river.
- Real metres. A river in the wrong scale never looks right.
- Look at real footage of a similar river first and compare every render with it.
- Render with motion blur when judging foam. Without it the net looks like a drawing.
- Keep numbers that worked. Write them into `scene.json` or a note beside it.
- Be honest about the result: say what still looks wrong, and show the picture.

## Where to read on
- `references/settings.md`: cell sizes, memory, and which number changes what
- `references/troubleshooting.md`: what goes wrong, how to see it, how to fix it. **Read it before changing the solver.**
- `references/your_scene.md`: using your own landscape and animal
- `references/how_it_works.md`: how the solver, foam and surface work, and the names in the code
