## When to use
To learn how picture directions and distances relate to the stage, before moving to something seen in an image or before a map.

## Settings
- `move_m` should be a tenth to a quarter of the field.
- It calibrates STEM scans. The TEM camera has another rotation, so do not use the result for camera images.
- `least_quality` refuses images that do not match. With `must_match` false it ends with `matched` false and no `turn`, in place of an error.

## Pitfalls
- Every stage move has its own error, often 10 percent. The directions in `turn` are good to a fraction of a degree, but `scale` is only as good as two moves.
- The scale says how far the picture moves for a stage move of 1. Below 1 the stage falls short.
- An empty area or a regular lattice gives a wrong match.

## Verification
- `quality` should be above 10.
- The columns of `matrix` should be nearly at right angles and of similar length.
- Run it twice. `turn` should repeat; `scale` may differ by about 10 percent.
