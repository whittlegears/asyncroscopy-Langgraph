## When to use
To count particles in a rectangle, or to measure a number density.

## Settings
- `x_m`, `y_m`, `width_m` and `height_m` give the rectangle in stage coordinates.
- `smallest_m` and `largest_m` bound what is counted. Keep `smallest_m` at two pixels or more.
- `fov_m` is the widest tile. A rectangle that fits in one tile is taken as one scan. Larger ones are tiled with map_region.

## Pitfalls
- Tiles are never stitched pixel by pixel. Each particle gets a position and counts once when its centre is inside the rectangle.
- With more than one tile the same particle is seen twice in the shared part. Objects closer than 1.5 times `smallest_m` are taken as one.
- The rectangle starts from the stage reading. When the stage is off, the count is right for where the scan really was.
- A tile that matched no other tile is not counted. `missed` says how many; above 0 the count is too low, unless those tiles were empty.

## Verification
- `missed` should be 0.
- Run again with a smaller `fov_m`. The count should agree within the counting noise, which is the square root of the count.
- Look at the sizes in `found`. A pile-up at `smallest_m` means noise is being counted; raise `strength`.
