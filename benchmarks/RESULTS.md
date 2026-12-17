# Results, 15 to 17 December 2026

All runs used simulators. No real microscope was used.

## 17 December: four skills written by the factory

Gemma 4 31B wrote tem_autofocus, eucentric_height, center_c2_aperture and raster_count in `benchmarks/factory.py` with every workflow from a person hidden (`--from-scratch --only-roles-and-steps`). It worked from the step-by-step requests in `benchmarks/requests_tasks.json`. Each workflow passed development seeds 1 to 5 and holdout seeds 101 to 105 with no edits. The organisers' scorer on seeds 100 to 104 gave tem_autofocus 0.960, eucentric_height 0.948, center_c2_aperture 0.954 and raster_count 0.924. The C2 workflow measures how far the lit disc moves on each side of crossover, with the new step `disc_centre`. This is the method of Darel-Pates' skill. The run logs are on branch feat/c2-disc-walk under `submission/`. The workflows that people wrote keep their methods under new names: `tem_autofocus_two_axes`, `eucentric_height_two_stage`, `center_c2_by_diffraction` and `raster_count_tiled`.

## 17 December: all five skills pass

find_particles now uses Aidan Swanger's workflow from pycroscopy/asyncroscopy-Langgraph#7. The organisers' scorer ran `skills/` from commit c0f526d on a fresh twin, on seeds 100 to 104. All 25 runs passed. The score was 0.940.

| Task | Passed | Time | Result |
|---|---|---|---|
| tem_autofocus | 5 of 5 | 11 to 18 s | end defocus within 4 nm |
| eucentric_height | 5 of 5 | 11 to 28 s | end error within 0.010 um |
| center_c2_aperture | 5 of 5 | 23 to 36 s | end metric 0.0003 to 0.002 |
| find_particles | 5 of 5 | 16 to 25 s | F1 0.79 to 0.95 |
| raster_count | 5 of 5 | 15 to 29 s | count error 0.4 to 7.8 % |

A model writing these workflows from an empty library passed none of 100 trials. See FACTORY.md.

## Exported skill files on the EDMORE twin

`workflow_server export skills` writes one standalone file per task. The organisers' scorer (`python -m mlm3.skills`) ran those files directly, with no adapter, on seeds the files were never tuned on.

| Seeds | tem_autofocus | eucentric_height | center_c2_aperture | raster_count | find_particles | Score |
|---|---|---|---|---|---|---|
| 3001–3010, before the typing pass | 10 of 10 | 10 of 10 | 10 of 10 | 9 of 10 | 0 of 10 | 0.748 |
| 3101–3110 | 10 of 10, 10.8 s | 10 of 10, 9.5 s | 10 of 10, 19.9 s | 8 of 10, 13.1 s | 0 of 10 | 0.728 |
| 3301–3305, final files, fresh twin | 5 of 5, 10.7 s | 5 of 5, 8.8 s | 5 of 5, 19.1 s | 5 of 5, 13.0 s | 0 of 5 | 0.767 |

The files scored in this table had these hashes: tem_autofocus 007b6037974b, eucentric_height ff66f6861d2f, center_c2_aperture 1f820712505a, find_particles e1f978cdcac5, raster_count 92808c485324.

On 16 December the files were exported again, because one run can now change between TEM and STEM in both directions. They scored 0.762 on development seeds 1–3 on a fresh twin: every seed passed except the three of find_particles. Their hashes (`skills/export.json`): tem_autofocus ffcc8a919705, eucentric_height 6e2a9f2e637c, center_c2_aperture f96ef94bcd54, find_particles 0ac8d9a0afad, raster_count 3c1bef19b666.

On 16 December, late, the files were scored again with the organisers' newest scorer (MLM3_Challenges `2286959`: same start for a seed whatever ran before, defocus readback 0 at the start, C2 task with the beam on the C2 lens axis). The files came from `workflow_server export --flat`, one folder as the scorer reads it, and ran on a fresh twin on the seeds the README asks for, 100–104. Score 0.764:

| Task | Passed | Mean time | Result |
|---|---|---|---|
| tem_autofocus | 5 of 5 | 11.4 s | end defocus within 5 nm (limit 50 nm) |
| eucentric_height | 5 of 5 | 9.5 s | end error within 0.023 um (limit 0.5 um) |
| center_c2_aperture | 5 of 5 | 19.4 s | end metric 0.0003–0.002 (limit 0.01) |
| find_particles | 0 of 5 | 12.0 s | F1 0.00–0.07: about the right number found, almost none matched |
| raster_count | 5 of 5 | 16.3 s | count error 0.4–7.8 % (limit 15 %) |

The scorer warned that the local EDMORE twin ignores the stage-calibration reset (EDMORE PR #12 is missing), so the start of find_particles and raster_count depended on the tasks that ran before them. The organisers' twin has the reset. Hashes: tem_autofocus a937472c5b61, eucentric_height 11d0d6584728, center_c2_aperture 54374e53052b, find_particles fc0a9dc88c8e, raster_count 325e6ff01dd7. Seeds 101–104 are also in the factory's holdout range; these files are the shipped workflows, not factory candidates.

The raster_count misses in the table counted 16 and 18 % low; the limit is 15 %. find_particles still fails for the reason below.

`tests/test_export.py` runs every task through LangGraph and through its file, on two copies of a fake microscope. The role calls and outputs are the same. It also checks that `skills/` matches the source.

## Both digital twins, live

- With the asyncroscopy twin (from the Leviasyncroscopy fork), EDMORE's twin and EDMORE's MCP server, 221 of 224 tests passed in the first run. Two of the failures were a real bug: `McpScope` hid the `Scope.tools()` method with an attribute. That is fixed. The third came from twin state that the scorer had left behind; it passed on a freshly started twin. The parity test of MCP against direct AutoScript also needs a specimen loaded first.
- From upstream pycroscopy/asyncroscopy main, nothing ran. Six small ported commits on a local branch, `scopegraph-twin` (not pushed), made 22 live tests pass, and also the command-line runs of spectrum_at_point, map_region and find_particles. Upstream's twin draws particles as 1–2 px dots, so find_particles finds nothing at 10–40 nm there. Porting the fork's twin physics is about 8,400 lines and is not done.

## Gemma 4 31B writes the five challenge workflows

Each request (`benchmarks/requests_tasks.json`) gave the goal, the success limit and the input and output names, but not the method. The model worked through the library's MCP server, one server per twin (`configs/write_with_model_autoscript.yaml`, `configs/write_with_model_asyncroscopy.yaml`). It could use only roles, steps and saved workflows.

- **asyncroscopy twin:** the three TEM tasks were refused before anything ran, because that twin has no camera, beam tilt, magnification, C2 intensity or aperture role. find_particles and raster_count ran after two library fixes (below), but both counted 0. The model used the twin's default 200 nm field instead of the 3 um asked for, and its raster_count passed whole tile objects as stage centres.
- **EDMORE twin, through direct AutoScript:** all five saved workflows ran twice without the model. Scored against ground truth on seeds 3201–3205, all five failed every seed.
  - Its autofocus set the focus to the measured defocus instead of subtracting it.
  - Its eucentric height looked for image shift while changing focus, not tilt. Its check was written as text, so it always passed.
  - find_particles found nothing, and raster_count counted 1 particle.

So a model-written workflow that runs is not yet one that works. The shipped workflows remain the ones to use.

A second round on a fresh library and twin added two facts to the docs: how to use `measure_defocus` to reach focus, and that a height error shows under stage tilt. The model then wrote four workflows again; find_particles was left out because no workflow can pass it. On seeds 3401–3405 all four still failed. Autofocus came closer, ending 0.7 to 2.5 um from focus instead of about 100 um, against a 50 nm limit. The C2 workflow did not move the aperture. raster_count counted 0. Eucentric height was not saved.

Library fixes found this way, each general and tested:
- Expressions accept dicts with text keys.
- `column` can take several names, so tiles become `[x, y]` centres.
- `check` refuses text where an expression was meant.
- Expression errors say what is allowed.

## The factory: Gemma writes tem_autofocus with development feedback

`benchmarks/factory.py` is the seven-stage factory of OUTLINE.md section 10, as one LangGraph:
gather → author → validate → export and evaluate → repair or freeze → holdout → record.

- A candidate is a library workflow the model wires from roles, steps and saved workflows; no generated Python runs.
- Each candidate is exported with `workflow_server export`, and the organisers' scorer runs that file in its own process.
- Only development results (seeds 1–5) go back to the model. The holdout seeds 101–105 are scored once, on the frozen file, with no feedback.
- A campaign has at most 8 candidates.

| Candidate | Development seeds 1–5 | Final defocus (nm) |
|---|---|---|
| factory_tem_autofocus_v1 | 0 of 5 | −215, 2714, −109, 2941, −237 |
| factory_tem_autofocus_v2 | 2 of 5 | 30, −47, 3253, 563, 2084 |
| factory_tem_autofocus_v3 | 5 of 5, frozen | 18, −0.1, −38, −4.6, 50 |
| holdout 101–105, once | **5 of 5** | 1.1, −18.0, −2.5, 2.0, −6.9 (34–43 s each) |

The frozen file's hash is 059b75f0653ca1740003db6ed817d58cad1808ea045bc98cfe25e7bb86c92e6e. Nobody edited the workflow. The model saw the request, the library's guides (including the two facts added after the one-shot rounds) and the development results. The workflow sweeps the focus wide and then fine with `focus_sweep`, measures with `measure_defocus`, sets the focus and measures again. The last setting step is odd, but the result passed ground truth on seeds it never saw.

### The other four tasks: all exhausted

Each of the other four tasks then had a full campaign of 8 candidates. Every development evaluation ran on a twin the factory started fresh, as OUTLINE section 10.2 requires. No candidate passed a development seed, so none was frozen, and the holdout seeds 101–105 are untouched for these four tasks.

| Task | Status | Closest it came |
|---|---|---|
| eucentric_height | exhausted, 8 candidates | candidates 2–6 moved the height by about +26 µm whatever the start, a fixed step instead of a correction |
| center_c2_aperture | exhausted, 8 candidates | candidate 3 cut the misalignment on one seed from 0.55 to 0.34 (limit 0.01); the rest left the aperture where it was |
| raster_count | exhausted, 8 candidates | counts 6–488 against 210–247 true; candidates that counted something either missed most particles or counted about twice the true number |
| find_particles | exhausted, 8 candidates | found 0 on every seed; no honest skill passes this task (see above) |

Two faults in the setup were found and fixed before this round.

- Every early eucentric candidate restored `stage.move`, which also undid its own height correction. The guide now warns that restore puts back every value of a role.
- A candidate stopped mid-run had left the twin's stage far off, and the scorer's setup does not reset it. The factory now starts a fresh twin for each evaluation (`--twin`, `--twin-dir`), and it passes the scorer's per-run errors from `result.json` back to the model.

In short, with feedback Gemma 4 31B wrote a tem_autofocus that passes unseen seeds, but not the four harder tasks within 8 candidates. The hand-written workflows remain the ones that pass them.

## TEM roles on the upstream asyncroscopy twin

The local branch `scopegraph-twin-tem` of pycroscopy/asyncroscopy (4 commits, 773 lines added, never pushed) adds a `DigitalTwinTEM` device. Its TEM column covers:

- camera images, blurred by defocus;
- beam tilt, which shifts the image in proportion to defocus;
- stage tilt, which shifts the image in proportion to the height error;
- C2 intensity and aperture;
- STEM diffraction.

The branch also adds MCP tools with the EDMORE twin's names and units. McpScope then finds acquire.image, optics.beam_tilt, optics.magnification, optics.intensity and aperture.c2 with no change on the workflow_server side.

The shipped workflows ran to completion on it:

| Workflow | Starting error | Ending error |
|---|---|---|
| eucentric_height | 6 µm | 20 nm |
| tem_autofocus | 3 µm defocus | 8 nm |
| center_c2_aperture | 9 µm | 12 nm |

center_c2_aperture also needs `acquire.diffraction`, which McpScope does not map on any MCP server. It ran through a scratch subclass that adds this role (about 25 lines). That mapping is not in `workflow_server/microscopes/mcp_scope.py` yet. The twin's hidden alignment is fixed in its config, not randomized per seed, so these are runs, not scored trials.

## Routing a request: a unit parser in find_nodes

Fifteen library workflows were offered for a plain request. 42 requests, three per workflow with mixed units, were written before the tests. Twelve of them need numbers in metres. A number is right within 1 %.

| Router | Right workflow (of 42) | Numbers right (of 12) | Time per request |
|---|---|---|---|
| `find_nodes` search, as used now | 36 | fills none | 35 ms |
| `find_nodes` + unit parser (below) | 38 | 12 | about 35 ms |
| Gemma 4 31B on Ollama | 39 | 9; the 3 misses were routing misses, every number it gave was right | 3–13 s while the GPU was shared |

### The unit parser

`workflow_server/library/units.py` is a regex parser that reads each length and its unit ("10-30 nm", "2 by 2 micrometre", "x=1e-5 m", "(5 um, -2 um)"), uses the labels x, y, wide, tall, and a "(a, b)" pair, and puts the remaining lengths in the size inputs. A second set of 12 numeric requests was written before the parser, so that it was not tuned on them.

| Test | Known 12 | Fresh 12 |
|---|---|---|
| Parser, given the right workflow | 12 | 12 |
| `find_nodes` top hit + parser | 10 | 7 |
| `find_nodes` top 3, first workflow whose length inputs take exactly the request's lengths, + parser | 12 | 12 |

The parser also fixes routing: a request with four lengths cannot be `find_particles`, and one with lengths cannot be `spectrum_at_best_region`. On all 42 requests the top-3 rule gives 38 exact matches, against 36 for `find_nodes` alone. `find_nodes` now does both: of its top three workflows, it puts first the one whose length inputs fit the request, and it adds `inputs_from_request` (metres) to each card that fits. Gemma still makes the call and can overrule these values. Run through the real code with embeddings on, the result is the same: 38 of 42 and the fresh 12 of 12. `tests/test_units.py` holds all 24 numeric requests. The last rule (reject a workflow that lacks an input that a length is labelled for) was added after seeing one fresh miss, so the fresh 12 of 12 is slightly optimistic. The four remaining misses have no numbers (autofocus, eucentric height, focus sweep), and the parser cannot help with them.

## Agent nodes with skills

An agent node may now name a skill: `{"agent": "coordinator", "skill": "check_defocus"}`. The library ships `coordinator` and `check_defocus`. See the README. A review found that two nodes using one agent with different skills were counted as one. That is fixed and tested.

## Reviews and typing

- Two adversarial review rounds found these verified defects, and all are fixed:
  - Step errors without a node name.
  - Missing-helper and `__builtins__` holes in `check_skill`.
  - A stale `skills/` folder.
  - A `typing.Protocol`, which the rules forbid.
  - Skill-node keying.
  - Self-skills.
  - Unhashable dict keys.
  - `column` edge cases.
  - Skills hidden in views.
  - Several hints.
- Every function in `workflow_server` has type hints. Fixed sets are TextEnums: NodeKind, RunStatus (now with REFUSED), ValueType, Backend, Task, Tone, Extreme, ServerState, Origin, Action, FoundKind and Author.
- `walk_workflow.Runner` holds the run logic; `graph.Job` overrides five small hooks. The offline suite: 216 passed, 11 skipped (the 11 need simulators).

# Results, 14 December 2026 (earlier)

All runs used simulators. No real microscope was used.

## Challenge 3.13 tasks

Scored with the organisers' scorer (`MLM3_Challenges` 7043f1d, `EDMORE` 82263a1) on seeds 2001 to 2020, run once, through `benchmarks/score_before_export.py`. The skills were developed on seeds 1 to 20 and checked on 101 to 110 before this.

| Task | Passed | Mean time | Score | Worst result | Limit |
|---|---|---|---|---|---|
| tem_autofocus | 20 of 20 | 12.0 s | 0.961 | 8.9 nm | 50 nm |
| eucentric_height | 20 of 20 | 10.6 s | 0.966 | 0.037 um | 0.5 um |
| center_c2_aperture | 20 of 20 | 22.0 s | 0.932 | 0.0076 | 0.01 |
| raster_count | 20 of 20 | 9.7 s | 0.969 | 14.3 % | 15 % |
| find_particles | 0 of 20 | 9.7 s | 0.000 | F1 0.038 at best | F1 0.6 at least |

The mean over the five tasks is 0.766.

raster_count was scored in a second run, on its own fresh simulator. In the first run, live tests were started by mistake on the same simulator while it was being scored, so that run was stopped and its raster_count results were not used. The skills did not change in between.

These scores come through an adapter. The organisers accept standalone files that use only numpy, scipy, scikit-image and AutoScript, so the library skills are not a valid submission as they are.

### Why find_particles fails

The simulator's stage moves about 0.84 times as far as asked, and its readback does not show this. The scorer takes the centre from the readback but compares true positions, to within half a particle plus 5 nm. The hidden difference is hundreds of nanometres or more, and an image does not show it. With the difference removed by hand in development, F1 was 0.78 to 0.98.

The same difference affects raster_count and grows while a simulator is used. Development runs on a simulator that had been used for hours passed 14 of 20. Score on a freshly started simulator.

## Gemma 4 31B

`gemma4:31b` (Q4_K_M) ran in Ollama with a 32768 token context and used only the library server's tools, through `benchmarks/write_workflows_with_model.py`.

| Request | Backend | What happened |
|---|---|---|
| Write an autofocus skill, with no skills in the library | direct | Valid at the first check. The run ended 1.9 um from focus because the simulator silently stopped at the end of its focus range. Settings are now read back, and such a run fails. |
| The same, with the shipped skills | direct | It found `tem_autofocus` and wrapped it. The runs failed on a misaligned column, and Gemma said so. `tem_autofocus` was fixed afterwards. |
| dwell_ladder: scans at several dwell times, then a spectrum on the brightest region | asyncroscopy MCP | Valid at the first check and ran in 26 s in total. The spectrum shows the gold lines. The beam was lit again at the end, although the report said it was blanked. |
| Find out why the beam was lit again, and fix it | asyncroscopy MCP | It found the cause, patched the skill and ran it. A separate reading showed the beam blanked. |
| focused_tilt_series: autofocus, then an image at each stage tilt | direct | Valid at the first check. It used `tem_autofocus` as a part. The simulator was 3 nm from focus afterwards, and the tilt was back. The images were dim (about 3 counts), so the contrast values are mostly noise. |

dwell_ladder was also run again from the command line, without a model.

Each request was tried once or twice. This shows that the path works, and is not a success rate.

## Gemma 4 31B writes five workflows by itself

`benchmarks/write_workflows_with_model.py` gave `gemma4:31b` each of ten requests (five are in `benchmarks/requests.json`) and only the tools of the workflow_server MCP server. The twin was EDMORE's, through its MCP server, with its `twin_*` answer tools hidden. Nothing in the library was written for these requests. Each saved workflow was then run twice more with no model. All ten were written, saved, and gave the same result in both reruns. Reading each one against its request:

| Request | Workflow | Verdict |
|---|---|---|
| magnification_series | mag_contrast_sweep | Correct. Contrast rises from 0.041 to 0.41; magnification put back. |
| defocus_series | defocus_contrast_report | Correct. Focus put back. |
| exposure_search | find_clean_exposure | Correct rule. It chose 0.8 s from a 0.05 s start. |
| drift_watch | measure_drift_6_images | Correct method, with the new wait step. The image match quality was about 7, which is noise level on this twin, so the drift value is not a measurement. |
| tilt_series | tilt_shift_sweep | Compares the right images. It gives image_shift a pixel size of its own (1 nm), not the camera's, so the shifts in metres are wrong; the shifts in pixels are not. Match quality about 7. |
| stage_repeatability | test_stage_return | Same wrong pixel size; match quality about 7. |
| brightest_intensity | c2_intensity_sweep | Wrong output: it reports the whole result row of the best image, not the intensity. |
| focus_then_grid | grid_particle_count_v2 | Wrong: it sets the focus to 0 and then counts 0 particles. |
| particle_census | particle_count_mag_100k | Wrong: counts 0 at focus. |
| image_shift_check | check_image_shift_deflector | Not verifiable: a direct probe of the twin's image shift gave match quality 6.7 to 8.3 at 50000x to 200000x. |

Three of the first five are fully correct. The others are deterministic but not right, and the table says why. In the first batch the model server refused three tool calls for two requests because Gemma wrote broken JSON; the script now tells the model and lets it try again, and the second batch had no refusals.

## The shipped workflows after tonight's changes

Seeds 1 to 5 with the organisers' scorer, on a twin that had been used for hours: tem_autofocus 5 of 5, eucentric_height 5 of 5, center_c2_aperture 5 of 5, raster_count 4 of 5, find_particles 0 of 5. The mean is 0.725. This matches the earlier scores; raster_count drifts on a long-used twin, as before.

## Reviews

Two adversarial reviews reproduced 17 faults: 9 in the workflow engine and 8 in the servers. All were fixed in general code, not for one workflow, and each has a test:

- Expressions: a field asked of a value that has none, slice steps, computed negative indices, list indices on arrays, and named arguments are refused.
- Non-finite numbers in node outputs fail the node.
- A nested workflow or agent keeps its own time limit.
- Checking deep nesting no longer takes exponential time.
- Input rules: min, max and choices are checked.
- Agents: two tools with the same name, or a tool called answer or give_up, are refused.
- Servers: a second instrument that failed to load offers no tools. Bad addresses from the app are skipped and named, not dropped all together. An address with a password is refused, and addresses are shown without passwords or queries. Every tool reply with ok false is a failure. A run reconnects only the servers it uses. Bad rows in the app's server list, wrong config types and a bad port are refused.

The notebooks found one more fault: a misspelt role hid every other problem in the same draft. The check now reports them all at once.

## Tests

- All 130 tests passed: 119 need no simulator, 8 ran on the asyncroscopy twin and EDMORE's MCP server, and 3 ran on freshly started EDMORE twins.
- On a simulator that had been used for hours, the gold-line test failed once because the scans were poor.
- With the asyncroscopy digital twin: 8 roles work. It has no camera image, beam tilt, beam shift, intensity, magnification or aperture role, so the TEM skills do not run there.
- With EDMORE's MCP server: no scan or spectrum role, because it returns only pictures and not raw counts.
- Angstrom's own role and parser code accepted the server's real replies. The server was not tried inside the running app.
