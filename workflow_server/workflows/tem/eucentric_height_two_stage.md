## When to use
After loading or moving far on the grid, before focusing, tilting or aligning. It sets the objective to zero defocus and then moves the stage height until the specimen is in focus.

## Settings
- `magnification`: used for measuring only; the old value comes back at the end.
- `tolerance_m`: the workflow repeats until the last correction is smaller than this.

## Pitfalls
- Zero on the focus dial must be the eucentric focus. Set that on the microscope first; the workflow cannot check it.
- The objective stays at zero defocus afterwards.
- It stops if moving the stage made the focus worse, which would mean that the height axis has the other sign.
- Errors above about 90 um have not been tested. The search starts with a small tilt so that the picture does not leave the field.
- After a large first move one picture pair can fall in focus, where there is no contrast. The workflow then measures again with a larger focus offset, up to three times.

## Verification
`last_correction_m` is the error that the last measurement found, and it has been corrected. `moved_m` is the whole height change.
