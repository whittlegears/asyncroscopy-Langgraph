## When to use
To focus the objective on a specimen that is up to about 3 um out of focus, at about 200000x. For larger errors run `tem_autofocus_two_axes` or `eucentric_height` first.

Gemma 4 31B wired this workflow in the factory (`benchmarks/factory.py --from-scratch --only-roles-and-steps`) from the step-by-step brief in `benchmarks/requests_tasks.json`, with every workflow written by a person hidden from it. Candidate 5 passed development seeds 1-5 and holdout seeds 101-105 on the EDMORE twin; nobody edited the graph.

## How it works
Tilting the beam moves the picture sideways in proportion to the defocus. At 46000x it takes one image with the beam tilted -6 mrad in x and one at +6 mrad, at a focus 8 um below the present one and again 8 um above. `image_shift` measures the two shifts and `tilt_focus` turns them into the defocus at the present setting, which is then subtracted. It measures and corrects three times.

## Settings
None. The magnification (46000x), tilt (6 mrad), focus offsets (8 um), image size (512) and exposure (0.2 s) are fixed in the graph, as the factory wrote them.

## Pitfalls
- It tilts along x only, so astigmatism along x biases the result. `tem_autofocus_two_axes` measures along x and y.
- It does not check the quality of the image match. On a grid bar or an empty hole the correction can be wrong; check the result with an image.
- It sets the C2 intensity to 0.7 to light the field. That value is the twin's; on another microscope choose one that lights the whole image.
- Real microscopes can have a small focus change between magnifications.

## Verification
`defocus_m` is what the last measurement found before its correction. A second run should find almost nothing.
