# A skill factory that wires workflows, not code

*ML in Microscopy Hackathon 3, challenge 3.13: AI skill factory. Team: [name and members].*

## Problem

Write five microscope skills, each one Python file with `run(microscope, **params)`, that use only AutoScript calls with numpy, scipy and scikit-image. The skills are tem_autofocus, eucentric_height, center_c2_aperture, find_particles and raster_count. The organisers score each task on unseen seeds of the EDMORE digital twin: success rate ÷ (1 + mean time / 300 s). The jury also judges the factory that made the skills.

## Idea

The model never writes Python. It wires a **workflow**: a small JSON graph of instrument **roles** (`optics.intensity`, `aperture.c2`, `acquire.image`, …) and tested **steps** (`disc_centre`, `pick`, `zero_setting`, …). A validator checks the graph before anything runs. `workflow_server export` then turns the workflow into the one standalone file the rules ask for, with no LLM and no network. The same workflow also runs live on any backend that offers its roles (below).

<img src="figures/factory.png" width="100%" alt="The factory: gather, author, validate, develop, freeze, holdout">

The factory (`benchmarks/factory.py`) is one LangGraph. The model sees the task brief, the library's guides and search tools, and its development results on seeds 1–5. When all five pass, the file is frozen by hash and scored once on holdout seeds 101–105, with no feedback. A campaign has at most 8 candidates. Every model call, tool call, token count and twin second is logged.

## What the factory found hard

- **Inventing the method.** Given only the goal, Gemma 4 31B passed tem_autofocus (holdout 5 of 5) but none of the four harder tasks within 8 candidates each. For C2 it mostly left the aperture where it was, and for eucentric height it moved the stage by a fixed step.
- **Graph syntax.** In the C2 campaign below, three of five candidates were refused by the validator: loop edges without `otherwise`, two edges leaving one node, and a loop with no `max_visits`. Every refusal named the fault, but the `otherwise` error came back in two candidates in a row before Gemma got it right.
- **The model host.** 15 of 46 calls to Google AI Studio failed with "high demand" (503) or quota (429) errors. A successful call took 160 s on average, so the campaign took 2.5 hours for 289 s of twin time.

## center_c2_aperture: the method in the brief, the wiring by the model

The illuminated disc walks sideways as the C2 intensity crosses over, unless the aperture is on the lens axis. Our teammate [Daryl's full name] (GitHub `Darel-Pates`) found that this walk measures the aperture error directly, now that the twin starts with the beam on the C2 lens axis (an organisers' change of 16 December). His hand-written skill solves a 2 × 2 response from two 3 µm test moves.

We did not ship his file. We added one general step, `disc_centre` (the centre and area of the disc, even when it is cut off by the image edge), and wrote his method into the task brief as six plain steps. With the team's own C2 workflow hidden from it, Gemma wired the workflow itself: a 9-point intensity sweep to find crossover, the walk at crossover ± 0.05 approached from below (for hysteresis), two test moves, then `zero_setting` for three rounds. Candidate 5 passed all five development seeds and all five holdout seeds. Nobody edited it.

<img src="figures/c2.png" width="100%" alt="C2 campaign and comparison of three C2 skills">

## Results

Organisers' scorer (`mlm3.skills`, MLM3_Challenges commit `2286959`, 17 December), seeds 100–104, one twin:

| Task | Shipped skill made by | Passed | Mean time | Task score |
|---|---|---|---|---|
| tem_autofocus | team-wired library workflow | 5 / 5 | 10.1 s | 0.967 |
| eucentric_height | team-wired library workflow | 5 / 5 | 9.3 s | 0.970 |
| center_c2_aperture | **the factory (Gemma 4 31B)** | 5 / 5 | 11.3 s | 0.964 |
| find_particles | team-wired library workflow | 0 / 5 | 11.9 s | 0 |
| raster_count | team-wired library workflow | 5 / 5 | 15.3 s | 0.952 |
| **Overall** (mean of five) | | | | **0.771** |

The C2 skill alone went from 0.878 (the team's earlier workflow, 41 s, ending about 1e-3 off) to 0.964 (11 s, about 1e-4 off), better than Daryl's hand-written file (0.950). Gemma's own tem_autofocus also passed its holdout, but at 34–43 s, so the faster team workflow ships.

## One workflow, any microscope

Workflows name roles in SI units (metres, radians, seconds), never a vendor's API. Three backends provide the roles: AutoScript directly, EDMORE's MCP server and asyncroscopy's MCP server. On connecting, each one reports which roles it offers and why the others are missing, and converts or refuses units. A run that needs a missing role is refused before anything moves, values outside a role's range are refused, and the settings a workflow names in `restore` are put back after an error or a stop. The shipped workflows ran unchanged on the EDMORE twin, directly and over MCP, and on asyncroscopy's twins; 221 of 224 live tests passed on the first run.

This has not yet run on a real microscope. Direct AutoScript refuses any server that is not a twin, by design, and asyncroscopy's main branch lacks the camera, C2 and scan-setting commands the TEM workflows need; they sit on two unmerged branches.

## Spectra 300, 17 December

[Results to add: workflow, backend, passed by the operator's check, time, notes.] The staged plan, read-only first, is in `submission/SPECTRA300_PLAN.md`.

## What this shows, and what it does not

- A mid-sized open model can build a skill that beats a careful hand-written one, **if a person supplies the method** and the library supplies tested steps. The factory's value is in the checks around the model, not in the model.
- Only one of five shipped skills is fully factory-built. The other four come from the same library, wired by us.
- find_particles still fails: [status from the teammate working on it].
- All scores are on the simulated twin.

**Model:** Gemma 4 31B (`gemma-4-31b-it`, Google AI Studio, temperature 0). **Prompts:** `benchmarks/requests_tasks.json` and the library guides. **Logs:** `submission/factory_c2/`. **Code:** [public link]
