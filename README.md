# workflow_server

A library of microscope workflows, served to agents over MCP.

A workflow is a graph of steps. It is stored as JSON in a SQLite database and runs as a LangGraph. A node of the graph is one of these:

- `act` or `read`: a microscope role, such as `optics.focus` or `acquire.image`. Roles use metres, radians and seconds, check their limits, and check that a setting arrived.
- `step`: a tested calculation, such as `contrast`, `image_shift` or `size_particles`.
- `tool`: any tool of a connected MCP server, named `server.tool`.
- `agent`: a language model with one skill, a short list of tools and an answer with fixed names and types. Edges can branch on the answer.
- `workflow`: another whole workflow.

A workflow without agents runs the same steps every time, without a language model.

The library holds only workflows that have been proven: each passed a task's judge on every seed without an error. Agents write drafts, which use the proven workflows as parts, and a draft joins the library only when it proves itself. See [The library holds only proven workflows](#the-library-holds-only-proven-workflows).

## Install

```
pip install -e ".[test]"
pip install -e ".[gui]"
pip install -e ".[notebooks]"
```

The second line adds the workflow server window. The third adds what the notebooks need. The EDMORE twin's AutoScript client comes with EDMORE. Do not add it to this repository.

## Configure

A YAML file names the servers to connect to, which one is the microscope, and the models. `configs/autoscript.yaml` is an example:

```yaml
mcp: {name: workflow_server, http_host: 127.0.0.1, http_port: 8006}
microscope: autoscript
servers:
  autoscript: {autoscript: "127.0.0.1:7524"}
  edmore_mcp: {url: "http://127.0.0.1:8010/mcp", exclude: ["twin_*"]}
  asyncroscopy_mcp: {url: "http://127.0.0.1:8200/mcp"}
  pytemlib: {url: "http://127.0.0.1:8003/mcp"}
app: ""
agent: {model: gemma4:31b}
search: {model: nomic-embed-text}
```

- `servers`: an AutoScript microscope or simulator by `autoscript: HOST:PORT`, or MCP servers by `url`. A server that refuses streamable HTTP, such as pyTEMlib serving SSE at `/mcp`, is tried again over SSE. AutoScript directly is the fastest, because each role is one call. The MCP servers of EDMORE and asyncroscopy give the same workflows through their tools. Every server listed is connected when it is running and skipped when it is not, and the next call tries again; `enabled: false` leaves one out. `exclude` hides tools by name. `token_env` names an environment variable that holds a token.
- `microscope`: the server whose tools become the roles. The tools of a second microscope are not offered, so one workflow cannot drive two instruments.
- `app`: the Angstrom database. When it is set, the servers saved in Angstrom are connected too.
- `agent`: the model for agent nodes. A `url` that ends in `/v1` is an OpenAI-compatible server; the default is Ollama on this computer. `key_env` names the variable that holds a key.
- `search`: the embedding model for `find_nodes`. Without it, the search uses words only and says so.

## Start the workflow server

Start the microscope first, from its own repository: the EDMORE twin (`python -m tem_twin3` in EDMORE's `vendor/talos-twin`, AutoScript on port 7524), a real instrument, or asyncroscopy's MCP server. This repository does not start them. Then:

```
python startup_scripts/workflow_server.py --yaml configs/autoscript.yaml
```

It starts the workflow MCP server at `http://127.0.0.1:8006/mcp`. `startup_guis/workflow_server.py` does the same in a window: it edits the config, starts and stops the server, and shows the connected servers and their roles.

## Use it from the GUI

The coordination agent in the GUI calls these tools:

- `find_nodes`: search workflows, agents, roles, steps and tools by meaning and by words.
- `view_workflow`: read a workflow, or the manual `write_a_workflow`.
- `draft_workflow`: check, create, patch or delete a workflow or an agent.
- `run_workflow`, `workflow_status`, `stop_workflow`, `list_runs`.
- `connected_servers`: the servers in use, and which one is the microscope.
- `use_server`: choose the connected server to draft and test on. A server with roles becomes the microscope; the tools of any other instrument become nodes.
- `test_workflow`: run a draft several times on that server. Each run gets a reason from `expect`, a condition on the outputs, and a trace. Patch the draft and test again.

Angstrom also calls `set_connected_servers` with the servers that are connected in it, so their tools become nodes. Its model cannot call that tool.

## Use it from Python or the command line

```python
from workflow_server import Connected, Library, read_settings

settings = read_settings("configs/autoscript.yaml")
library = Library()
scope = Connected(settings, library)
record = library.workflow("tem_autofocus").run(scope)
print(record["status"], record["outputs"], record["error"])
scope.close()
```

```
workflow_server --config configs/autoscript.yaml find bring the image into focus
workflow_server --config configs/autoscript.yaml run tem_autofocus
workflow_server --config configs/autoscript.yaml serve
```

The database is `~/.workflow_server/library/workflows.db`, or `WORKFLOW_SERVER_DB`. It keeps every proven version of every workflow, every run, the fixes that worked and the tries that failed. `run`, `export`, `receipt` and `prove` also see the workflows in `workflow_server/library/workflows/` that are not proven yet. `serve` keeps the agents' drafts in `workflows.drafts.db`, next to the library.

## The library holds only proven workflows

A workflow is proven for a task when a judge runs it as the task's skill on at least 3 seeds, and every seed passes without a skill error. The scorer of challenge 3.13 passes a seed by the microscope's end state alone, so a skill that raised an error can still pass there. It cannot pass here.

```
workflow_server prove tem_autofocus --challenges ../MLM3_Challenges --port 7524
workflow_server prove tem_autofocus --file my_autofocus.json --challenges ../MLM3_Challenges
```

- A clean pass admits the workflow and every workflow it uses, with the proof. The proof names the judge's bench, such as `edmore-twin`.
- Any other result is kept as a failed try: what the workflow's nodes were and the errors the judge saw. `find_nodes` shows the failed tries that match the search, and the notebooks give them to the model, so the next try does not repeat them. A failed try is a note, not a workflow.
- A proven workflow that fails when it is proved again loses its proof, and the library stops serving it.
- A proven workflow that other proven workflows use keeps its version, because their proofs were for that version. A change to it must take a new name.
- A new library admits each shipped workflow whose proof in `workflow_server/library/proofs.json` still matches it. `prove --ship` writes that proof, for a shipped workflow that passed unchanged. A shipped workflow whose JSON changed must be proved again.

In Python, `Drafts(library)` is the place to write; `library.admit`, `library.demote` and `workflow_server.authoring.proving.prove` do the rest. The judge in `workflow_server/authoring/proving.py` is the organisers' scorer on the EDMORE twin. A judge for another twin or microscope, such as an asyncroscopy twin, needs only the same call: it takes the task, the drafts and the workflow's name, and returns a `Verdict` with one run per seed.

## Give an agent node a skill

An agent is a language model with one task, a few tools and a fixed answer. Any agent in the library can also be a skill for another agent. Name it in the node:

```json
"check": {"agent": "coordinator", "skill": "check_defocus", "with": {"defocus_m": "{measure.defocus_m}"}}
```

The node takes the skill's inputs and answer, so edges can branch on `check.accepted`. The agent runs with its own model and rules, then the skill's instructions, and it may use the tools of both. One general `coordinator` agent can then do many small checks, each written once as a skill.

The library ships `coordinator` and one skill, `check_defocus`. That skill measures the defocus again with `measure_defocus` and accepts the first value only when the two agree within 50 nm. A node that names its own agent as its skill is refused. So is a skill that is a workflow. The run is refused up front when the microscope lacks a role that the skill needs.

## Export skill files for challenge 3.13

Challenge 3.13 takes one Python file per task, which may use only AutoScript, numpy, scipy and scikit-image. `workflow_server export` writes them:

```
workflow_server export skills
python -m mlm3.skills skills --seeds 5
```

The second line is the organisers' scorer; run it in their repository. Each file holds the workflow's JSON, the library's roles, expressions and steps, the direct AutoScript scope and `walk_workflow.Runner`, which runs a workflow without LangGraph. The files are copied together in a fixed order, and nothing in them is written by a model. `skills/export.json` lists the hash of each file and of each source.

- Agents and tools of other servers are refused, because a skill file runs alone.
- Only a microscope whose server calls itself a twin is accepted.
- The task's units are converted in `workflow_server/export/challenge.py` only. The scorer gives nanometres; the workflows use metres.
- `tests/test_export.py` runs each workflow through LangGraph and through its file, on two copies of a fake microscope, and checks that both make the same calls and give the same outputs. It also loads a file with workflow_server and LangGraph blocked.

Do not edit the files in `skills/`. Change the workflow or the source and export again.

## Write a checked result receipt

A receipt is the proof behind a score. It holds the organisers' scorer output unchanged, the exact skill file that ran,
and where both came from. Use the development seeds only: the command refuses 101-105.

```bash
python -m workflow_server receipt tem_autofocus results/tem_autofocus --challenges ../MLM3_Challenges --seeds 1 2 3 --port 7524
python -m workflow_server verify-receipt results/tem_autofocus
```

The folder has `scorer_output.json`, `skill.py`, `provenance.json`, `README.md` and `ro-crate-metadata.json`
(a Workflow Run RO-Crate with the SHA-256 of every file). The README is made from the two JSON files, never typed.
`verify-receipt` fails if any of these is true:
- a file changed after the receipt was written;
- `skill.py` is not the exported skill named by its hash;
- the score does not follow from the runs;
- the README differs from what the JSON files give.

`provenance.json` also records the git commit of both repositories, and whether either had changes that were not committed.

## Let a model write a task workflow

`benchmarks/factory.py` runs the seven-stage factory of OUTLINE.md for a challenge task. A model writes a workflow through the library server, and the factory exports it. The organisers' scorer then checks the file on development seeds, and the factory sends the results back for repair, up to 8 candidates. A candidate that passes every development seed is frozen and scored once on the holdout seeds 101–105. On 15 December the factory's tem_autofocus, written by Gemma 4 31B, passed all five holdout seeds; see `benchmarks/RESULTS.md`.

Each run of the factory writes the development log that the challenge asks for to `benchmarks/logs/factory/<run id>/` (`--log-dir`); this folder is meant to be committed:

- `run.json`: the model (name, URL, API or local), the scorer, the seeds and the budget.
- `events.jsonl`: one line per stage as it happens, with the exact prompt of each attempt.
- `<task>.json` and `<task>.md`: every attempt, with its LLM calls, tokens, model time, twin time, development result, and why it failed.
- `SUMMARY.md`: one row per task, with its iterations, LLM calls, tokens, twin time and final success rate.
- `calls/`: every model and tool call, from the log described in [The log](#the-log).

The Markdown is made from the JSON only. `python benchmarks/development_log.py outputs/factory/*.json --out benchmarks/logs/factory/<name>` makes it again from the campaign records of an earlier run.

## Notebooks

`notebooks/` goes end to end for the challenge tasks, one notebook per task: `01_tem_autofocus`, `02_eucentric_height`, `03_center_c2_aperture`, `04_find_particles` and `05_raster_count`. In each, a model (Ollama, as in the Angstrom setup, or any OpenAI-compatible API with a key) gets the task in plain words and only the workflow server's tools, writes and runs the workflow, and the organisers' scorer scores the exported skill file on the EDMORE twin. The notebooks share one library, `outputs/library.db`, that lasts between runs. If it has a workflow proven for the task, the notebook proves it again and uses it. If not, the model writes one, with the failed tries of earlier runs in its request, for up to 3 tries; a clean pass on every seed admits it. Set `FROM_SCRATCH = True`, or the environment variable `WORKFLOW_SERVER_FROM_SCRATCH=1`, to hide the proven workflows for the task, so the model must build its own. Each notebook saves a record to `outputs/notebooks/`.

Choose the model in the first code cell. Set `TWIN_AUTOSCRIPT` (default `127.0.0.1:7524`) and `MLM3_CHALLENGES` (default `../../MLM3_Challenges`) before you start Jupyter, or edit the same cell.

Each task also has an MCP notebook, such as `01_tem_autofocus_mcp`. It runs the task's shipped workflow unchanged on each server in its list: AutoScript direct, EDMORE MCP and asyncroscopy MCP. It is not scored. It shows that a workflow does not depend on how the microscope is reached. A server that lacks a role the workflow needs is named with the missing roles, and the workflow does not start there.

## Safety

Workflows written by agents run on the microscope without a separate approval here. An instrument's own server still applies its approvals and limits. The server has no login and listens on this computer only. A workflow checks its settings after it sets them, has a limit on every loop and on its time, and puts back the settings listed under `restore`, also after an error or a stop.

## Test

```
pytest
```

Tests that need a simulator are skipped, and say so, until you give an address:

- `WORKFLOW_SERVER_TEST_MCP`: the MCP address of an asyncroscopy digital twin.
- `WORKFLOW_SERVER_TWIN`: the AutoScript address of an EDMORE twin, such as `127.0.0.1:7524`.
- `WORKFLOW_SERVER_TEST_EDMORE`: the MCP address and the AutoScript address of an EDMORE twin, separated by a comma.

`benchmarks/score_before_export.py` scores workflows with the organisers' scorer for hackathon challenge 3.13. `benchmarks/write_workflows_with_model.py` lets a model (Ollama, or an OpenAI-compatible API with `--url` and `--key-env`) write and run workflows from the requests in `benchmarks/requests*.json`. Results are in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).
