# Spectra 300 test plan (draft, 17 December)

**Goal:** run workflows that were proven on the EDMORE twin, unchanged, on a real ThermoFisher Spectra 300, and record what happens, failures included. Nothing in this repository has run on a real microscope yet.

## What runs where today (checked in the code, 16 December)

| Path to the Spectra 300 | What it can run now | Why not more |
|---|---|---|
| AutoScript directly (`--backend direct`) | **Nothing.** `DirectScope` refuses any server whose version does not say "Twin" (`workflow_server/scope.py:176`). This is a deliberate safety guard. | Needs an explicit opt-in for a real instrument. |
| asyncroscopy MCP, fork `main` | Only `optics.focus` and `stage.move`. | No intensity, magnification, C2 aperture or scan-settings commands on `main`; the blanker can't be read (the code looks for `beam_blanked`, asyncroscopy reports `beam_blanker`). |
| asyncroscopy MCP, branch `port/scan-commands` | The STEM workflows (`find_particles`, `map_region`, `spectrum_at_point`, …), with scan settings and the blanker. It also adds server-side approval of held calls. | — |
| asyncroscopy MCP, branch `add-intensity-magnification-diffraction` | Adds `optics.intensity`, `optics.magnification`, `acquire.diffraction`, beam-tilt units. | Not merged with `port/scan-commands`. |
| asyncroscopy MCP, [pycroscopy/asyncroscopy#197](https://github.com/pycroscopy/asyncroscopy/pull/197) (Dominick's PR, to be pulled to the microscope) | `acquire.image` (TEM camera), `acquire.scan`, `optics.focus`, `optics.intensity`, `optics.magnification`, `optics.beam_tilt`, `optics.fov`, `stage.move`, `beam.blank`. So `tem_autofocus`, `eucentric_height` and `raster_count` can run, **if the camera image states its pixel size** (see below). | No `aperture.c2`: the C2 aperture is a Tango attribute, not a command, so **neither C2 workflow runs over MCP**. No `acquire.spectrum`, `place_beam` or shifts. |

Camera support for #197 is in `McpScope` (commit `23efd76`, tested against a fake server with #197's tool names, not yet against a running one). It:
- sets the camera's size and exposure through `CAMERA_set_imsize` and `CAMERA_set_exposure_time`, checks them in `get_parameters()["camera"]`, and refuses to acquire if they did not take;
- keeps SCAN's `set_imsize` for scans and CAMERA's for the camera (both devices have one in #197);
- reads the blanker as `beam_blanker`.

**One gap in #197 blocks the TEM workflows:** `acquire_camera_image` saves the image without a `pixel_size_m` value, and autofocus and eucentric height measure picture shifts in metres. `McpScope` refuses such an image with a clear message rather than guess. The fix is a few lines in asyncroscopy's `_acquire_camera_image`: store `adorned.metadata.binary_result.pixel_size.x` as `pixel_size_m`. Ask Dominick before the session.

## Rules for the session

- An instrument scientist is at the microscope for every step and can stop any run (Ctrl-C) or take the column back at any time. A stop cancels on the client; a scan already sent finishes.
- Use specimens the twin also models: gold particles on holey carbon (TEM tasks) and a particle sample (STEM tasks).
- Go up the stages in order, and do not start a stage before the one before it is clean.
- Save every run with `--json`. Write down the time, specimen, mode, spot size and magnification.

## Stage 0: connect and read only (about 15 min)

Nothing moves. First see which roles the backend offers and why the others are missing (`scope.info()`; the workflow server's GUI also shows it). Then:

```bash
python -m workflow_server run read_settings --backend mcp --address http://HOST:PORT/mcp --json
```

`read_settings` reads defocus, magnification, C2 intensity, beam tilt, C2 aperture, stage and blanker once, and sets nothing (on the twin: 7 reads in 0.2 s). A backend without one of these roles refuses the run before anything is read, and names the role. Check each value against the microscope's own interface. Over #197 `read_settings` is refused, because it reads `aperture.c2`; there, use `scope.info()` and the GUI's readings instead.

## Stage 1: one small action at a time, with readback (about 30 min)

Change one setting by a small amount, read it back, put it back. Pass if the readback agrees and the image responds as expected. Focus, intensity, tilt, shifts, aperture and FOV are read back by the library after every set; **stage, blanker and magnification are not**, so check those on the microscope's interface.

| Role | Change | Back |
|---|---|---|
| `optics.focus` | +100 nm, then −100 nm | yes |
| `stage.move` | z +1 µm; x +0.5 µm | yes |
| `beam.blank` | blank, unblank | |
| `acquire.scan` (STEM) | 256 px, short dwell | |
| `optics.magnification` | one step up | yes |
| `optics.intensity` | +0.01 | yes |
| `optics.beam_tilt` | 1 mrad in x | yes |
| `aperture.c2` | 1 µm in x, only with the operator's OK | yes |

## Stage 2: whole workflows, safest first (about 2 h)

| Order | Workflow | Moves | What to record |
|---|---|---|---|
| 1 | `spectrum_at_point` (STEM), if Stage 0 lists `acquire.spectrum` and `optics.fov` | beam position, blanker | spectrum; beam blanked at the end? |
| 2 | `find_particles` (TEM camera, then STEM) | stage (small), camera, scan | count and sizes vs. a manual count on the same scan; check that `view_offset` quality is well above 5 and compare positions on the camera image by eye. Its intensity of 0.6 is the twin's: set a safe one first |
| 3 | `raster_count` (STEM), 2 × 2 tiles | stage, scan | count vs. manual; tile overlap |
| 4 | `measure_defocus` (TEM) | beam tilt, put back | reported defocus after a known +500 nm change |
| 5 | `tem_autofocus` (TEM) | focus | start/end defocus; diffractogram before and after |
| 6 | `eucentric_height` (TEM) | stage z | start/end z; image shift under ± α tilt by hand |
| 7 | `center_c2_by_diffraction` (TEM) | C2 aperture | spread/converge: is the beam concentric? **Direct AutoScript only**; not over #197. |
| 8 | `center_c2_aperture`, factory-built (TEM) | C2 aperture | only after 7, and only after the checks below. Direct AutoScript only. |

Run each twice. A second run should move almost nothing; that is the cheapest check that the first one worked.

## Known risks

- **Range limits are wide.** Every value is checked for type, range and finiteness, but stage x/y may go to ± 2 mm, stage tilt to ± 80° and the aperture to ± 1 mm. There is no limit on the size of one step. Only the firmware and the operator stop a bad move.
- **No dry run.** `draft_workflow check` only checks the graph.
- **Restore puts back what it found.** If the beam was unblanked at the start, it is left unblanked.
- **Units.** When a server publishes no units, the library assumes its defaults (metres; degrees for stage tilt). Check the first readings.
- **The factory C2 workflow is tuned to the twin.** Its intensity sweep (0.40–0.56) matches the twin's crossover; on the Spectra 300 read crossover first and skip it if it lies outside. It also assumes the gun is aligned (beam on the C2 lens axis), and its 3 µm test moves are large for a real column.

## What to bring back for the write-up

- The run records (`--json`) and the `outputs/` logs.
- Before/after images for each workflow.
- A table: workflow, backend, passed by the operator's check, time, notes.
