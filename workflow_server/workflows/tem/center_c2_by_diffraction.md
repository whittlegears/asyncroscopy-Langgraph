## When to use
After the C2 aperture was changed or bumped, or when the beam swings sideways while it is spread. The workflow needs a scanning (STEM) mode and a camera that sees the diffraction disc.

## How it works
In the picture of the beam, an aperture that is off centre looks the same as a condenser lens that is off axis: both make the beam walk with the intensity. The walk alone cannot centre the aperture.
The diffraction disc of the focused probe is an image of the aperture. Its distance from the optic axis is the aperture error plus the beam tilt error. The workflow removes the tilt error first with `rotation_centre`. Then it takes the disc at two camera lengths. A change of camera length turns the pattern about the axis, so the part of the disc offset that turns comes from the aperture, and the part that stays comes from the projector. Two small aperture moves show how the disc answers, so no rotation or scale has to be known.

## Settings
- `first_length_m`, `second_length_m`: two camera lengths that show the whole disc and turn the pattern by clearly different angles.
- `spread`: raises C2 so that the disc averages over a wider area.
- `probe_m`: size of the two test moves.
- `tolerance_m`: the workflow stops with an error when the last correction is larger than this.

## Pitfalls
- The stage height changes to the eucentric height and the objective goes to zero defocus. This is needed for the alignment and is not undone. Beam tilt, magnification and intensity are put back.
- The method assumes that the projector offset is the same angle at both camera lengths. On a real microscope check the camera-length alignment first, or an error there appears as an aperture error.
- With the beam tilt back at its old value, only the aperture is centred. Use `rotation_centre` to align the tilt as well.

## Verification
`last_move_m` and `misfit_m` should be about 0.01 um. On the simulator the aperture usually ended within 0.06 um of the centre of its hole; in about one run in twenty it was 0.16 um off. `misfit_m` does not include an error of the rotation centre, which moves the result by about 3 um per mrad. Those larger errors fit a rotation centre that was about 0.05 mrad off; the cause is not known, and specimen drift between the two focus pictures is one possibility. On a real microscope, spread and converge the beam: it should stay concentric once the condenser lens is aligned too.
