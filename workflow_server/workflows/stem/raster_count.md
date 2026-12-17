## When to use
To count the particles in a rectangle of up to about 2.8 by 2.8 um, each once, with sizes from 3 to 30 nm. For larger areas use `raster_count_tiled`, which covers the area with overlapping images placed by what they share.

Gemma 4 31B wired this workflow in the factory (`benchmarks/factory.py --from-scratch --only-roles-and-steps`) from the step-by-step brief in `benchmarks/requests_tasks.json`, with every workflow written by a person hidden from it. Candidate 2 passed development seeds 1-5 and holdout seeds 101-105 on the EDMORE twin; nobody edited the graph.

## How it works
It unblanks the beam, moves the stage to the centre of the rectangle and reads where the stage went. One STEM scan of 2048 pixels, 4% wider than the rectangle, covers it; its pixels (about 1 nm) still resolve 3 nm particles. `size_particles` finds the particles, and `keep` counts those whose centres lie inside the rectangle, measured from where the stage really is.

## Settings
- `x_m`, `y_m`: centre of the rectangle in stage coordinates.
- `width_m`, `height_m`: its size.

## Pitfalls
- The sizes (3 to 30 nm), the dwell time (2 us) and the 2048 pixels are the challenge's. A larger rectangle gives larger pixels, and small particles are lost.
- It assumes that the image axes are the stage axes. A rotated image cuts the corners of the rectangle wrongly.
- It puts back the field of view and the blanker, but leaves the stage at the rectangle's centre.

## Verification
`count` is the number of particles inside. On the twin it is within 5% of the truth.
