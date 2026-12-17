## When to use
After the C2 aperture was changed or bumped, when the beam walks sideways as it is spread and converged. It needs a TEM camera that sees the illuminated disc. Align the gun first: the method assumes the beam goes down the C2 lens axis (see Pitfalls).

## How it works
Through crossover the illuminated disc walks sideways unless the aperture is centred, so the walk measures the aperture error.
1. A sweep of 9 C2 intensities from 0.40 to 0.56 finds crossover: the image where `disc_centre` finds the smallest disc.
2. The walk is the disc centre at crossover − 0.05 minus the centre at crossover + 0.05. Both settings are approached from crossover − 0.08, so that lens hysteresis is the same each time.
3. The walk is measured at the start, after a 3 µm aperture move in x and after one in y. `zero_setting` fits the linear response and gives the aperture position with no walk.
4. It moves there, measures again and solves again, three times in all.

The C2 intensity is put back at the end.

Gemma 4 31B wired this workflow in the challenge 3.13 factory (`benchmarks/factory.py`, candidate `factory_center_c2_aperture_v5`), from a task brief that gave the method as plain steps. The method is the one in the hand-written skill of our teammate (GitHub `Darel-Pates`). Nobody edited the graph.

## Settings
There are none. The sweep range, the ± 0.05 offset and the 3 µm test moves are fixed in the graph and suit the EDMORE twin.

## Pitfalls
- A condenser lens that is off axis also makes the beam walk. If the beam does not come down the C2 lens axis, this workflow moves the aperture to cancel that walk instead, and the aperture ends off centre. On a real microscope align the gun tilt and shift first, or use `center_c2_by_diffraction`, which separates the two.
- The intensity range 0.40–0.56 must contain crossover. On another microscope or another spot size, check where crossover is first.
- Each 3 µm test move must keep the disc in the image. With a large aperture error, centre it roughly by hand first.

## Verification
`move` is the size of the last correction. On the EDMORE twin the misalignment ended at about 1e-4 (pass limit 0.01) on every seed tried, development seeds 1–5, holdout seeds 101–105 and seeds 100–104, in 9–37 s. On a real microscope, spread and converge the beam: it should expand and shrink about one point.
