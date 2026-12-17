# Skill factory for challenge 3.13

## What we hand in

| Item | Where |
|---|---|
| The skills, one file per task | `skills/`, written by `python -m workflow_server export skills` |
| The factory loop | `benchmarks/blank_trials.py` (from nothing), `benchmarks/factory.py` (seven stages, from the library), `workflow_server/authoring/proving.py` |
| Its prompts | `rules` and `draft_rules` in `workflow_server/authoring/model_writes_workflows.py`, the repair prompt in `proving.improve`, the guide `workflow_server/authoring/guides/write_a_workflow.md`, the requests in `blank_trials.py` |
| The LLMs | gemma4:31b, local on Ollama. gpt-4.1-mini, through the OpenAI API, stood in when the GPU was busy |
| Run logs | `benchmarks/logs/blank_*.jsonl`, one line per trial, and `benchmarks/RESULTS.md` |

## How the factory works

A skill is a workflow: a graph of roles (`stage.move`, `optics.focus`), steps (`image_shift`, `tilt_focus`) and other workflows. A model writes the graph through the library's MCP tools. It never writes Python. The loop has four parts:

1. **Draft.** The model searches the library with `find_nodes`, reads the guide and saves a draft with `draft_workflow`. The draft check refuses a graph that cannot run. Examples are a missing input, an output wired to the wrong type, a reference without braces, or a list that is too short for its step. The refusal says what to change.
2. **Run.** `workflow_server export` turns the draft into a plain Python file. The organisers' scorer runs that file on the EDMORE twin on development seeds 1 to 3.
3. **Read.** The scorer's result for each seed goes back to the model, together with its best draft so far and the nodes of other drafts that did no better.
4. **Repair or stop.** The model patches the draft. The loop stops when every seed passes, or after the last round. A workflow that passes every seed gets a proof, and only proven workflows go into the library and into `skills/`.

The delivered files use no LLM, no network and no `twin.*` call.

## Results

The five shipped skills on a fresh twin, seeds 100 to 104: **25 of 25 passed**, score 0.940 at commit c0f526d, 0.952 at 020e4f3 and 0.956 at d1b6c91. find_particles is Aidan Swanger's (pycroscopy/asyncroscopy-Langgraph#7), with F1 0.79 to 0.95.

Since 17 December the model writes four of the five shipped workflows: tem_autofocus, eucentric_height, center_c2_aperture and raster_count. Gemma 4 31B wired each one in `benchmarks/factory.py --from-scratch --only-roles-and-steps`, which hides every workflow that a person wrote. The model could use only roles and steps. Each request in `benchmarks/requests_tasks.json` gives the method step by step, so the model wired the graph but did not find the method. Each workflow passed development seeds 1 to 5 and holdout seeds 101 to 105, and nobody edited it. On seeds 100 to 104 the scores were 0.960 (autofocus), 0.948 (height), 0.954 (C2) and 0.924 (raster count). The workflows that people wrote stay in the library as `tem_autofocus_two_axes`, `eucentric_height_two_stage`, `center_c2_by_diffraction` and `raster_count_tiled`. They are not proven under those names. People still write find_particles.

Without the method in the request, a model wrote none of the five from an empty library. We tested that with gpt-4.1-mini, 10 trials per task, with no workflows, no hints and no help:

| Task | Before the draft checks | After the draft checks | After, with 6 rounds |
|---|---|---|---|
| tem_autofocus | 0 of 10 | 0 of 10, 294 LLM calls, 131 s a trial | 0 of 3, 208 calls, 330 s |
| eucentric_height | 0 of 10 | 0 of 10, 351 calls, 119 s | 0 of 3, 180 calls, 285 s |
| center_c2_aperture | 0 of 10 | 0 of 10, 188 calls, 88 s | 0 of 3, 191 calls, 261 s |
| find_particles | 0 of 10 | 0 of 10, 235 calls, 211 s | not run |
| raster_count | 0 of 10 | 0 of 10, 370 calls, 166 s | not run |

Each trial before and after the checks had two rounds: a draft and one repair. Tokens, scorer time and the reason for every failed seed are in the logs. The run "before" ended on mixed code, because its exported skills read source files that changed during the run. "After" ran from a frozen copy of commit 9551165, and "6 rounds" from c0f526d.

### Final run, on the code we hand in

The same loop ran on commit 84b1629, with gpt-4.1-mini, 3 trials per task and up to 4 drafts per trial. The log is `benchmarks/logs/blank_final_84b1629.jsonl`.

| Task | Trials | Proven | Iterations | LLM calls | Tokens in / out | Twin time, all trials | Wall time per trial |
|---|---|---|---|---|---|---|---|
| tem_autofocus | 3 | 0 | 12 | 148 | 1210k / 52k | 54 s | 360 s |
| eucentric_height | 3 | 0 | 12 | 129 | 732k / 25k | 85 s | 256 s |
| center_c2_aperture | 3 | 0 | 12 | 184 | 1978k / 81k | 36 s | 541 s |
| find_particles | 3 | 0 | 12 | 91 | 417k / 10k | 567 s | 281 s |
| raster_count | 3 | 0 | 12 | 161 | 1166k / 32k | 724 s | 500 s |

Every one of the 60 drafts was saved. 41 failed on the twin with an error, and 19 ran but missed the limit.

### The factory with the shipped library

The challenge lets the factory use what it already has. With `--library`, each trial starts from the shipped workflows. The model gets the same plain request and no other help. This ran on commit d61a631 with gpt-4.1-mini, 3 trials per task and up to 4 drafts per trial, each task on a fresh twin. The log is `benchmarks/logs/library_d61a631.jsonl`.

| Task | Trials | Proven | Iterations | LLM calls | Tokens in / out | Twin time, all trials | Wall time per trial |
|---|---|---|---|---|---|---|---|
| tem_autofocus | 3 | 3 | 3 | 16 | 68k / 4k | 262 s | 117 s |
| eucentric_height | 3 | 3 | 3 | 20 | 99k / 2k | 152 s | 72 s |
| center_c2_aperture | 3 | 3 | 3 | 15 | 57k / 1k | 210 s | 83 s |
| find_particles | 3 | 1 | 10 | 73 | 286k / 15k | 339 s | 223 s |
| raster_count | 3 | 3 | 3 | 14 | 48k / 2k | 214 s | 87 s |

13 of 15 trials proved. Every proven trial but one passed on its first draft. The model wrapped a library workflow, or built its own graph around library parts: one autofocus draft wired `measure_defocus` and `optics.focus` itself and ended 0.4 nm from focus. Two general fixes came from a first run, which proved 3 of 5. A draft that passes an input on to a library workflow now takes that workflow's default for it (b94159e). A "no output yet" error keeps its own words (5f8ef11). The two find_particles misses were the model's own choices: an input the scorer never gives, and a search square too wide for the scan size.

## What was hard

- **Wiring.** Most early drafts failed on mistakes that a check can catch before any twin time. We moved those checks into the draft check. They are general, and none names a task. The share of drafts that crashed did not fall (65 of 100 before, 69 of 100 after), because the crashes moved to later mistakes. Of those later mistakes, 11 had a pattern a check can catch, text inside a list. Commit 44301da now refuses it.
- **Method.** After the fixes, the drafts that ran still missed. An autofocus that never corrects, a C2 sweep that moves both lens settings together, an eucentric height that measures nothing: the model does not know the measurement. Six rounds did not help: late drafts ran clean on every seed and still failed. With gemma4:31b and the full library, the seven-stage factory wrote a tem_autofocus that passed 5 of 5 holdout seeds (RESULTS.md). The method came from the library, not from the model.
- **Structure.** The end-to-end session then changed how the model sees a workflow (commit c20f428). Nodes run in the order listed, view_workflow shows the JSON that draft_workflow takes, and each card gives a node to copy. The twin's ground truth judged six requests, from an empty library: gpt-4.1-mini met 9 of 18 goals (0 of 18 before) and gemma4:31b 8 of 8 (6 of 8 before). Autofocus and eucentric height stayed at 0. Those runs are in that session's notes, not in benchmarks/logs.
- **The twin.** Our EDMORE copy lacks its PR #12, so a seed's start depends on what ran before. We scored only on a freshly started twin with no other client.

## What the numbers show

The architecture runs and checks workflows well: tested workflows pass every seed, and a draft that cannot run is refused with a reason. It does not yet let a small model find a measurement method from nothing. The factory works when the library already holds a method to copy or improve. With the shipped library, the same factory proves 13 of 15 trials. That is why the Spectra 300 runs use proven workflows only.
