## When to use
To focus the objective on a specimen that is up to about 10 um out of focus. For larger errors run `eucentric_height` first.

## Settings
- `magnification`: used for measuring only; the old value comes back at the end. 46000 shows enough detail on holey carbon even when the field at high magnification is empty.
- `target_m`: final defocus, for example -5e-8 for a little underfocus.
- `tolerance_m`: the workflow repeats until the last correction is smaller than this.
- `focus_limit_m`: end of the objective range.

## Pitfalls
- Real microscopes can have a small focus change between magnifications. Choose a magnification near the one used for the final image when that matters.
- The specimen must not be a grid bar or an empty hole.
- It measures along two tilt directions, so plain astigmatism cancels. It does not correct astigmatism.

## Verification
`last_correction_m` is what the last measurement still found. `astigmatism_hint_m` is half the difference between the two directions.
Tested on the simulator from 0.5 to 3 um defocus, also with a misaligned gun, beam and aperture. Take an image at the final magnification to confirm on another microscope.
