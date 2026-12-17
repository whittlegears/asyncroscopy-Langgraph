# A skill factory that wires workflows, not code

*ML in Microscopy Hackathon 3, challenge 3.13: AI skill factory. Team: [name and members].*

## Problem

Write five microscope skills, each one Python file with `run(microscope, **params)`, that use only AutoScript calls with numpy, scipy and scikit-image. The skills are tem_autofocus, eucentric_height, center_c2_aperture, find_particles and raster_count. The organisers score each task on unseen seeds of the EDMORE digital twin: success rate ÷ (1 + mean time / 300 s). The jury also judges the factory that made the skills.

## Idea

The model never writes Python. It wires a **workflow**: a small JSON graph of instrument **roles** (`optics.intensity`, `aperture.c2`, `acquire.image`, …) and tested **steps** (`disc_centre`, `pick`, `zero_setting`, …). A validator checks the graph before anything runs. `workflow_server export` then turns the workflow into the one standalone file the rules ask for, with no LLM and no network. The same workflow also runs live on any backend that offers its roles (below).

<img src="figures/factory.png" width="64%" alt="The factory: gather, author, validate, develop, freeze, holdout">

The factory (`benchmarks/factory.py`) is one LangGraph. The model sees the task brief, the library's guides and search tools, and its development results on seeds 1–5. When all five pass, the file is frozen by hash and scored once on holdout seeds 101–105, with no feedback. At most 8 candidates; every call, token and twin second is logged.

## What the factory found hard

- **Inventing the method.** Given only the goal, Gemma 4 31B passed tem_autofocus (holdout 5 of 5) but none of the four harder tasks within 8 candidates each. For C2 it mostly left the aperture where it was, and for eucentric height it moved the stage by a fixed step. So every brief now gives the method as numbered steps (below), and every workflow a person wrote is hidden from the model (`--from-scratch --only-roles-and-steps`): it must find the roles and steps itself, wire them, and debug the graph.
- **Writing a valid graph.** 14 of the 19 candidates in the five final campaigns did not pass. The most common faults were a tool call too long to be valid JSON, and graphs the validator refused: a loop edge without `otherwise`, a condition on the edge from start, a list written as a string. Every refusal named the fault; the same fault sometimes came back in the next candidate.
- **The model host.** Google AI Studio timed out or was busy (503) often enough to cost four whole candidates, and the free quota (429) ran out once. A successful call took about 2–3 minutes, so the five campaigns took 11.5 hours of author time for 89 model calls and 17 minutes of twin time.

## center_c2_aperture: the method in the brief, the wiring by the model

The illuminated disc walks sideways as the C2 intensity crosses over, unless the aperture is on the lens axis. Our teammate [Daryl's full name] (GitHub `Darel-Pates`) found that this walk measures the aperture error directly, now that the twin starts with the beam on the C2 lens axis (an organisers' change of 16 December). His hand-written skill solves a 2 × 2 response from two 3 µm test moves.

We did not ship his file. We added one general step, `disc_centre` (the centre and area of the disc, even when it is cut off by the image edge), and wrote his method into the task brief as six plain steps. With the team's own C2 workflow hidden from it, Gemma wired the workflow itself: a 9-point intensity sweep to find crossover, the walk at crossover ± 0.05 approached from below (for hysteresis), two test moves, then `zero_setting` for three rounds. Candidate 5 passed all five development seeds and all five holdout seeds. Nobody edited it.

<img src="figures/c2.png" width="58%" alt="C2 campaign and comparison of three C2 skills">

## Autofocus, eucentric height and raster count: the same way

The briefs give each method as numbered steps, and the model wires it. **Autofocus:** two images at opposite 6 mrad beam tilts, at focus −8 µm and +8 µm; `image_shift` and `tilt_focus` turn the four images into the defocus, which is subtracted, three times (candidate 5 of 5). **Eucentric height:** the same measurement with the objective at zero focus, but the correction moves the stage Z, with a 1 mrad tilt first and 3 mrad after (candidate 5). **Raster count:** one 2048-pixel scan, 4% wider than the 2 × 2 µm rectangle, `size_particles`, then `keep` for the particles whose centres are inside (candidate 2). All three passed development seeds 1–5 and holdout seeds 101–105, and nobody edited them. The team's hand-wired versions stay in the library (`tem_autofocus_two_axes`, `eucentric_height_two_stage`, `raster_count_tiled`) for larger errors and areas.

## find_particles: Aidan's method, wired by the model

The grader places particles in the frame of the TEM camera image at the start, and a STEM scan of the same place is centred elsewhere. Our teammate Aidan Swanger's hand-written skill (GitHub `aswanger011`) takes a camera image first and lines the scan up against it. We ported that alignment into one general step, `view_offset` (where a scan lies against a camera image, allowing for rotation and scale), and wrote his method into the brief as nine steps. Gemma wired it; when its first test run failed at a match quality of 6.7, it lowered the step's `trust` to 5 itself. Candidate 2 passed development and holdout (F1 0.69–0.97). The team's single-scan version stays as `find_particles_single_scan`.

## Results

Organisers' scorer (`mlm3.skills`, MLM3_Challenges commit `2286959`), seeds 100–104 (`submission/results/factory_skills_seeds100-104.log`):

| Task | Shipped skill made by | Passed | Mean time | Task score |
|---|---|---|---|---|
| tem_autofocus | **the factory (Gemma 4 31B)** | 5 / 5 | 12.5 s | 0.960 |
| eucentric_height | **the factory** | 5 / 5 | 16.5 s | 0.948 |
| center_c2_aperture | **the factory** | 5 / 5 | 14.4 s | 0.954 |
| find_particles | **the factory** | 5 / 5 | 19.6 s | 0.939 |
| raster_count | **the factory** | 5 / 5 | 24.7 s | 0.924 |
| **Overall** (mean of five) | | **25 / 25** | | **0.945** |

All scores are on the simulated twin. With the team's earlier find_particles, which failed every seed, the overall was 0.760. The team's hand-wired autofocus, eucentric height and raster count scored 0.967, 0.970 and 0.952, and Aidan's hand-written find_particles 0.945: the factory's skills pass as often and are a few seconds slower. The C2 skill went from 0.878 (the team's earlier workflow, 41 s, ending about 1e-3 off) to 0.954 (14 s, about 1e-4 off), level with Daryl's hand-written file (0.950).

## One workflow, any microscope

Workflows name roles in SI units (metres, radians, seconds), never a vendor's API. Three backends provide the roles: AutoScript directly, EDMORE's MCP server and asyncroscopy's MCP server. Each reports which roles it offers and why the others are missing. A run that needs a missing role, or a value out of range, is refused before anything moves, and the settings in `restore` are put back after an error or a stop. The shipped workflows ran unchanged on the EDMORE twin, directly and over MCP, and on asyncroscopy's twins; 221 of 224 live tests passed on the first run.

This has not yet run on a real microscope. Direct AutoScript refuses any server that is not a twin, by design. On asyncroscopy, Dominick's open pull request ([pycroscopy/asyncroscopy#197](https://github.com/pycroscopy/asyncroscopy/pull/197)) adds the camera, intensity and magnification commands, and our MCP backend now uses them (tested against a fake server with its tool names). With it, autofocus, eucentric height and raster count can run on the Spectra 300 over MCP once camera images carry their pixel size. Neither C2 workflow can: the C2 aperture is not a command there.

## Spectra 300, 17 December

[Results to add: workflow, backend, passed by the operator's check, time, notes.] The staged plan, read-only first, is in `submission/SPECTRA300_PLAN.md`.

## What this shows, and what it does not

- A mid-sized open model can build skills that match careful hand-written ones, **if a person supplies the method** and the library supplies tested steps. The factory's value is in the checks around the model, not in the model.
- All five shipped skills are fully factory-built, and none was edited after the factory froze it. For each, a teammate or the team supplied the method in the brief; two needed one new general library step (`disc_centre`, `view_offset`) ported from a teammate's hand-written code.

**Model:** Gemma 4 31B (`gemma-4-31b-it`, Google AI Studio, temperature 0). **Prompts:** `benchmarks/requests_tasks.json` and the library guides. **Logs:** `submission/factory_c2/`, `submission/factory_autofocus/`, `submission/factory_eucentric_raster/`, `submission/factory_find_particles/`. **Code:** [public link]
