# Settings
All scripts take `SCENE key=value ...`. Lasting values belong into `scene.json`.

## scene.json
| Key | Meaning |
|---|---|
| `lo`, `hi` | corners of the simulated space in metres. Leave 0.7 m of air above the water and 1.5 m of river before the part the camera sees |
| `cell` | size of a cell. The most important number |
| `speed` | usual speed in the middle, m/s. Calm stream 0.5, river 1 to 2, rapids 2 to 3 |
| `level` | still water level. A running river stands higher because rocks hold it back: look at "water lacks" in the log and lower `level` by about that much |
| `drop` | how much the water rises upstream, metres per metre |
| `warm_seconds` | time to settle before the first frame, 6 to 12 |
| `fine` | `lo`, `hi`, `cell` of the finer box. At least 0.6 m of water round the animal on every frame |
| `camera` | only for quick pictures and the example |

## Cell size and memory
8 particles a cell. Particles of the river = water volume in m3 x 8 / cell^3.

| Run | Card memory | Time |
|---|---|---|
| Example: 20 m3 of water, 0.04 cell, 2.7 million particles, 2 s of film | about 1 GB | 20 s |
| Example: fine box, 0.0225 cell, 3.7 million | about 1 GB | 25 s |
| Film: large river, 0.035 cell, about 100 million, 12 s of film | 18 GB | 34 min |
| Film: fine box, 0.014 cell, about 50 million | 15.5 GB | 13.5 min |
| Film: splash box, 0.010 cell, about 41 million | 16 GB | 9 min |

Film numbers: RTX 3090. Example numbers: RTX 4060 laptop with 8 GB. Rule of thumb: 0.2 GB for every million particles, and leave 2 GB free. Files are large: the film needed about 200 MB a frame.

Good first sizes: rough look 0.08; stream seen from some metres 0.03 to 0.04; fine box a third to a half of the river's cell.

## River and box
| Want | Change |
|---|---|
| Faster, wilder | `speed` up; boulders just under the surface make rapids better than speed alone |
| Bigger splash of the animal | `finebox.py hit=3` (up to 5) and a finer box |
| Calmer surface | `flip=.95`, or a lower `speed` |
| Smoother skin | `soft` up (river 3, box 7), `R` up (2.4 and 2.9) |

## Foam
| Want | Change |
|---|---|
| More or less foam in the picture | `render_blender.py foam=2.5` first: no new simulation |
| More foam from hard braking / crests / strain | `brake`, `crest`, `strain` in `river.py` and `finebox.py` |
| Foam only in rough places | thresholds up: `b0 b1` (braking), `t0 t1` (strain) |
| More particles | `white=` in millions |

## Picture (render_blender.py)
`deep` and `milk` colours of still and bubbly water, `green` how cloudy it is (0 clear, 1 opaque), `white` brightness of the foam, `cut` how much foam is needed to show, `lace` how torn it is, `ripple` fine ripples, `turn` frames after which the pattern is renewed, `blur=1`, `samples`, `width`, `frames=10-40`.
River water is dark: olive to nearly black, with the sky in it. Light blue water looks fake. In our film foam covered 5 to 25 % of the surface.

## Drips
`run` amount running off, `throw` amount thrown in a shake, `size`. Too much is the usual mistake: 400,000 drops looked like a fountain, about 100,000 looked right for a large stag shaking.
