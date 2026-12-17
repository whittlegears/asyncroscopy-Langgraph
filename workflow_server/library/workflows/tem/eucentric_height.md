## When to use
To set the stage height Z to the eucentric height when it is wrong by up to about 80 um. It moves the stage, not the lens, and leaves the objective focus at zero.

Gemma 4 31B wired this workflow in the factory (`benchmarks/factory.py --from-scratch --only-roles-and-steps`) from the step-by-step brief in `benchmarks/requests_tasks.json`, with every workflow written by a person hidden from it. Candidate 5 passed development seeds 1-5 and holdout seeds 101-105 on the EDMORE twin; nobody edited the graph.

## How it works
With the objective focus at zero, a specimen that is too high or too low is out of focus by its height error. At 46000x the workflow measures that defocus from the picture shift between opposite beam tilts at focus -10 um and +10 um (`image_shift`, then `tilt_focus`), and moves the stage Z by minus the defocus. The first pass tilts by 1 mrad, because a large height error makes large shifts; the next three tilt by 3 mrad for precision.

## Settings
None. The magnification (46000x), tilts (1 then 3 mrad), focus offsets (10 um), image size (512) and exposure (0.2 s) are fixed in the graph, as the factory wrote them.

## Pitfalls
- It does not check the quality of the image match. On a grid bar or an empty hole the move can be wrong; `eucentric_height_two_stage` checks quality and that each move brings the specimen closer.
- It assumes that a positive stage Z change lowers the defocus by the same amount, as on the twin. Check the sign on a new microscope with one small move first.
- It sets the C2 intensity to 0.7, the twin's value for a lit field.

## Verification
`final_defocus` is the height error that the last measurement found before its correction. A second run should move the stage by less than 0.5 um.
