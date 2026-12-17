# Video outline, 2 minutes (draft)

Figures come from `make_figures.py`. Every number is in `SUMMARY.md` and the logs it names. Shots marked **rec** are screen recordings; **S300** shots are from the Spectra 300 session and are kept only if that session gives results (otherwise use the fallback line).

| Time | On screen | Narration (about 280 words in total) |
|---|---|---|
| 0:00–0:12 | The EDMORE twin's TEM view; the C2 disc off centre, walking as the intensity changes (**rec**) | "Challenge 3.13 asks for a factory: a system that writes microscope skills by itself. Each skill is one Python file with no AI inside, scored on seeds it has never seen." |
| 0:12–0:30 | `figures/factory.png` | "Our factory never lets the model write Python. Gemma 4 31B, an open model, wires a small workflow graph from tested instrument actions and analysis steps. A validator checks the graph, an exporter turns it into the one file the rules ask for, and the organisers' scorer tests it. When it passes, the file is frozen and scored once on holdout seeds." |
| 0:30–0:45 | The validator refusing a draft, then the fix (`submission/factory_c2/run.log`) | "Given only a goal, the model invented no working method for the harder tasks, and three of its five C2 drafts were refused before they ran. Each refusal said exactly what to fix." |
| 0:45–1:05 | The disc below and above crossover, with an arrow for the walk (**rec**) | "So we split the work. Our teammate found the physics: through crossover the disc walks sideways unless the C2 aperture is centred, so the walk measures the error. We wrote that method into the brief as six plain steps and added one step that finds the disc's centre. The model did the wiring." |
| 1:05–1:20 | `figures/c2.png` | "Candidate five passed all five development seeds, then all five holdout seeds, with nobody editing it. It centres the aperture ten times closer than our earlier workflow, in eleven seconds." |
| 1:20–1:38 | The workflow server's window listing the roles of three backends: AutoScript, EDMORE MCP, asyncroscopy MCP; then `read_settings` running (**rec**) | "Workflows name roles in SI units, not a vendor's API. Each backend, AutoScript or an MCP server, says which roles it offers. A run that needs a missing role is refused before anything moves, and settings are put back after an error." |
| 1:38–1:52 | **S300**: the run on the Spectra 300, before/after image | "On the seventeenth we ran [workflows] on a real Spectra 300 through [backend]: [result]." *Fallback:* "Next is a real Spectra 300, read-only first; the plan is in the repository." |
| 1:52–2:00 | Results table (0.771), then the limits | "One of five skills is fully factory-built. The factory's strength is in its checks, not its model." |

Figures: `figures/factory.png` (0:12), `figures/c2.png` (1:05). The results table is in `SUMMARY.md`.
