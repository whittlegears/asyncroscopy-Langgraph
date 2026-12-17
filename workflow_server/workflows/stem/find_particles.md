## When to use
To list every particle of a given size and shape within 3 um of the present position, with positions in the frame of the TEM camera image. One camera image and one STEM scan cover the whole square, so the stage does not move.

Gemma 4 31B wired this workflow in the factory (`benchmarks/factory.py --from-scratch --only-roles-and-steps`) from the step-by-step brief in `benchmarks/requests_tasks.json`, with every workflow written by a person hidden from it. The method in the brief is Aidan's: take a camera image first, then line up the STEM scan against it (his `register_views`, ported to the general step `view_offset`). Candidate 2 passed development seeds 1-5 and holdout seeds 101-105 on the EDMORE twin. Gemma itself lowered the `trust` of `view_offset` from 10 to 5 after its first test run failed at a match quality of 6.7; nobody edited the graph.

## How it works
A TEM image and a STEM scan of one place are seldom centred alike. The workflow takes a TEM camera image (intensity 0.6, 1024 px, 0.8 s), then a dark-field STEM scan (2048 px, 2 us dwell) that covers the 6 um square plus three of the largest particles. `view_offset` finds where the scan centre lies against the camera centre. `size_particles` measures the particles in the scan, `to_stage` turns them into stage positions at the stage reading plus that offset, and `keep` keeps those of the right shape within 3 um.

## Settings
- `smallest_m` and `largest_m` are diameters of a sphere with the same volume.
- `aspect_low` and `aspect_high` are length over width. Use 1 to 1.6 for compact particles and 3 or more for rods. With `aspect_low` above 1.6 it accepts a picture aspect down to 0.55 of it, because a rod that leans looks shorter.
- Everything else (intensity, image sizes, exposure, dwell, trust) is fixed in the graph, as the factory wrote it.

## Pitfalls
- A quality of 5 is a weak match. On an empty or uniform field `view_offset` can still pass and give a wrong offset; look at `angle_deg` and `quality` in the run's trace.
- The intensity of 0.6 is the twin's. On another microscope choose one that lights the camera image without saturation.
- The scan pixel is about 3 nm. Particles below about 10 nm are not found; use `find_particles_single_scan`, which refuses a pixel that is too large.
- Positions are only as good as the stage reading at the start.

## Verification
- `count` should be well below the number of all particles on a mixed powder.
- Scan one found particle again at a small field of view and compare its size and shape.
