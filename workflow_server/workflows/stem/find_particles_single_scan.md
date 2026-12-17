## When to use
To list every particle of a given size and shape in a square around the present position. One STEM scan covers the whole square, so the stage does not move. Its positions are in the frame of the stage reading. For positions in the frame of the TEM camera image, run `find_particles`.

## Settings
- `smallest_m` and `largest_m` are diameters of a sphere with the same volume. A cube of side a counts as 1.24 a. A rod of width d and length L counts as (1.5 d d L) to the power 1/3.
- `aspect_low` and `aspect_high` are length over width. Use 1 to 1.6 for compact particles and 3 or more for rods.
- `half_m` is half the width of the square. `size` must give a pixel of at most `smallest_m` / 2.5; the workflow refuses a coarser one.
- `turn` comes from calibrate_stage. The default is right when the scan is parallel to the stage axes.

## Pitfalls
- Positions are the stage reading plus the true offset measured in the image. When the stage has a scale error, divide the offset from the start by the `scale` of calibrate_stage before moving to a particle.
- A stage that has already moved can be hundreds of nanometres from its reading. An image cannot show that, so absolute positions are only as good as the stage reading at the start.
- A noisy scan gives poor sizes and shapes, and the wrong particles are then kept. Positions stay right. Use a longer `dwell_s` or more beam current.
- A rod that leans looks shorter. With `aspect_low` above 1.6 the workflow accepts a picture aspect down to 0.55 of it, and takes the length as at least `aspect_low` widths.
- A rod that points along the beam looks round and is counted as compact.
- Particles near the size limits can fall on either side; the size error is about 5 percent, and more below 4 pixels.
- TEM images in focus hide most light particles. That is why this workflow scans with the dark-field detector.

## Verification
- `seen` is the number of all particles before the choice by size. It should be well above `count` on a mixed powder.
- Scan one found particle again at a small field of view and compare its size and shape.
- Run again with `strength` 4 and 7. The count should change by a few percent at most.
