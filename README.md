# Film River

![The river shot of our film](media/shot_8.webp)

**A Claude skill and the scripts behind this shot.** Give them to Claude, tell it what you want, and it can build a similar river in your own scene: millions of particles, foam, spray, finer water round a moving animal, and the finished water in Blender. Everything runs on one gaming graphics card with [NVIDIA Warp](https://github.com/NVIDIA/warp).

About 100 million particles, simulated in 34 minutes on an RTX 3090. [Watch the shot in 1080p](media/shot_8.mp4).

## How to use it
1. Download this repository (green **Code** button, then **Download ZIP**) and unpack it.
2. Open the folder in Claude Code.
3. Say what you want, for example: *"Run the example on my graphics card"* or *"Make a river with a bear walking through it"*.

Claude finds the skill by itself. It knows the order of the steps, the settings, what fits your card, and the mistakes we already made. It asks before it installs something.

**You need:** an NVIDIA graphics card, Blender 4.2 or newer, Python 3.10 or newer, and some GB of free disk space.

## The example that comes with it

![The example scene](media/example.gif)

[Watch the example as a video](media/example.mp4).

*The example scene of this repository, simulated in about 3 minutes and rendered in about 8 minutes on a laptop with 8 GB of graphics memory. Boulders and figure are simple stand-ins.*

## What your graphics card needs

| Run | Particles | Graphics memory | Simulation |
|---|---|---|---|
| Example, 2 s, `cell=.045` | 2 million river + 3.6 million fine | about 1 GB | under 2 min, RTX 4060 laptop |
| Example, 3 s, `cell=.035` | 4 million river + 11 million fine | about 2.3 GB | about 3 min, RTX 4060 laptop |
| Our film shot: finer water at the animal | about 50 million | 15.5 GB | 13.5 min, RTX 3090 |
| Our film shot: whole river, 12 s | about 100 million | 18 GB | 34 min, RTX 3090 |

An NVIDIA card is needed. Rule of thumb: 0.2 GB for every million particles, and keep 2 GB free. Too much for your card? Raise `cell` a little: 25 % larger cells need half the particles. Rendering in Blender needs memory of its own, so do not simulate and render at the same time.

Disk space: at `cell=.035` the example needs **12 GB** while it runs. The simulated water in `example/water` can be deleted afterwards.

## What is inside

The skill is in [.claude/skills/film-river](.claude/skills/film-river), the scripts are in [scripts](scripts):

| Script | What it does |
|---|---|
| `river.py` | the whole river with foam |
| `finebox.py` | finer water round the animal |
| `join.py` | both become one surface |
| `drips.py` | water running and flying off the animal |
| `render_blender.py` | water, foam and drops in Blender |
| `export_from_blender.py` | your own ground and animal |
| `flip.py` `white.py` `surf.py` | the solver, the foam, the surface |
| `check.py` | a short test that everything works |

## Good to know
- Made for **flowing water over ground**, with one moving object in it. Not for the open sea, a glass of water or high waterfalls.
- It gives you the method and a working start, not our exact shot. The animals, scans and scene of the film are not part of it.
- It was written for one shot and then cleaned up. Expect rough edges.
- Tested on Windows with an RTX 4060 laptop (Blender 5.0, Warp 1.20).

## Credits
Directed by Jack Spiluttini, built with Claude (Anthropic).
Methods: FLIP; Zhu and Bridson 2005 (surface); Ihmsen, Akinci, Becker, Teschner 2012 (white water). NVIDIA Warp and Blender are projects of their own with their own licences.

## License
MIT: free for everyone, also for paid work. Just keep the [LICENSE](LICENSE) file with it. It covers the scripts and the skill, not the film.
