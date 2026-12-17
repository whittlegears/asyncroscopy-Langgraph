# Write a microscope workflow

A workflow is a small graph that drives instruments. You write it once as JSON. After that it runs by itself, without a language model, unless you put an agent in it.

## Steps to follow

1. Call find_nodes with the task in plain words. If a workflow fits, run it. Do not write a second one.
2. Each role, step and tool card gives node: the node to copy, with the values it must be given as <type unit>. A role that can be read also gives read_node. Copy the node and fill in each value. Leave out the optional values unless the request names them: their defaults suit this microscope. Call find_nodes with the exact name of a node for its units and docs.
3. Call draft_workflow with action check. Fix every problem it lists.
4. Call draft_workflow with action create. Put the user's own words in reason.
5. Call test_workflow with expect, the goal as a test of the outputs.
6. If it fails, call draft_workflow with action patch, and say in reason what was wrong. A patch that adds a node also sends edges, the whole list, with the new node in its place. Test again with the same inputs. A fix that passes is kept as a lesson.

## The parts of a workflow

- name: lowercase letters, digits and underscores.
- description: what it does and when to use it.
- inputs: values the user may change. Each one has a type (number, integer, string, boolean, list or object) and may have default, unit, min, max and doc. An input without a default must be given at every run.
- nodes: the steps, by name.
- edges: the order the nodes run in, from "start" to "end" (see Order).
- outputs: the results, each one an expression.
- restore: optional. A list of roles to put back when the run ends, also after an error, for example ["optics.focus"]. Use it for every setting that must come back. draft_workflow names the settings that a workflow leaves changed. It cannot undo a connected tool. It puts back every value of a role: ["stage.move"] also undoes a height the workflow set. Leave out a role the workflow must leave changed; set a tilt back with a node.
- max_seconds: optional time limit. It is 600 when you leave it out.

Lengths are in metres, angles in radians, times in seconds. 50 nm is 5e-8. A workflow can mix TEM and STEM.

## Nodes

A node has exactly one of these:

- {"act": "optics.focus", "with": {"defocus_m": 1e-7}} sets something or takes an image.
- {"read": "optics.focus"} reads a setting. It takes no inputs.
- {"step": "contrast", "with": {"image": "{shot.image}"}} calculates. It does not touch the microscope.
- {"tool": "server.tool_name", "with": {...}} calls a tool of a connected server. It gives value, what the tool returned, and images. {node.value.field} is one field. The pictures are drawn for the eye, so measure on images from acquire.image.
- {"workflow": "other_workflow", "with": {"its_input": 3}} runs another whole workflow as one step.
- {"agent": "agent_name", "with": {...}} asks an agent. It gives the values named in the agent's answer.
- "skill": "check_defocus" in an agent node gives it that agent's task.

Prefer act and read to a tool when a role does the same: they use metres, radians and seconds on every microscope, and they check that the setting arrived. Use an agent only where a person would have to look and judge. A workflow without agents does the same thing every time.

Add "collect": true to keep the result of every visit in a loop. Then {node.all} is the list of results.

## Expressions

Text in curly braces is calculated. The whole value must be the expression: "{shot.image}", not "image {shot.image}".

- {inputs.size} is an input of the workflow.
- {shot.image} is an output of the node shot. The node must have run before.
- {visits.shot} is how many times the node shot has finished. It is 0 before the first time, so {plan.values[visits.focus]} takes the next value at each visit.
- {shot.used.exposure_s} is the value that the node shot last ran with. Report used values; do not work them out again from visits.
- {first(best.x, inputs.start_m)} takes the first value that exists. Use it in a loop when a node may not have run yet.
- You can use + - * / and or not, comparisons, a if b else c, abs, min, max, len, round, sum, sqrt, sin, cos, log, hypot, radians and degrees.

There is no Python. If you need a calculation, look for a step with find_nodes.

## Order

Give the run order as edges: ["start", "a"], ["a", "b"], ["b", "end"]. Some apps sort node names before they reach the server, so the listed order can be lost. Edges keep their order.

- {"from": "a", "when": "a.value > 3", "to": "b", "otherwise": "c"} chooses. The when text has no braces.
- ["a", "b"] sends a to b instead of to the next node. ["a", "end"] ends the run after a.
- An edge that goes back makes a loop. It needs "max_visits": the most times the target node may run. At the limit the run fails, so the when text must end the loop first.

## Complete example

This workflow takes one image and measures its contrast. Send it as spec, exactly like this.

```json
{
  "name": "measure_contrast",
  "description": "Take one TEM image and measure its contrast. Use it to check the image quality.",
  "inputs": {
    "size": {"type": "integer", "default": 512, "min": 64, "max": 4096, "unit": "px", "doc": "image width and height"}
  },
  "nodes": {
    "shot": {"act": "acquire.image", "with": {"size": "{inputs.size}"}},
    "score": {"step": "contrast", "with": {"image": "{shot.image}"}}
  },
  "edges": [["start", "shot"], ["shot", "score"], ["score", "end"]],
  "outputs": {"contrast": "{score.contrast}", "mean": "{score.mean}"}
}
```

## Change a workflow

With action patch, spec holds only what changes. Nodes, inputs and outputs are matched by name. A node you send replaces the whole old node, so send it complete. null removes one. Edges are replaced as a whole list, so send all of them.

```json
{"nodes": {"shot": {"act": "acquire.image", "with": {"size": 1024, "exposure_s": 0.5}}}}
```

## The guide

Send guide as short Markdown: when to use the workflow, what each input means in practice, how to judge the result, and what can go wrong.

## More parts

Read a part when the task needs it: view_workflow with name write_a_workflow and part loop (a whole loop that tries focus values), prove (make a run fail when its result is wrong), images (compare images, image_shift, particles, waits) or agents (write an agent and use it in a node).

<!-- The parts below are read one at a time. -->

## Loop example

This workflow tries several focus values, finds the one with the lowest contrast and sets it. The edge after score goes back to focus until every value was tried.

```json
{
  "name": "sweep_focus",
  "description": "Try focus values around the present one and set the one with the lowest contrast. Use it on a thin specimen.",
  "inputs": {
    "span_m": {"type": "number", "default": 4e-6, "min": 0, "max": 1e-4, "unit": "m", "doc": "distance from the first to the last focus"},
    "count": {"type": "integer", "default": 9, "min": 3, "max": 50, "doc": "how many focus values"}
  },
  "nodes": {
    "begin": {"read": "optics.focus"},
    "plan": {"step": "spread", "with": {"centre": "{begin.defocus_m}", "span": "{inputs.span_m}", "count": "{inputs.count}"}},
    "focus": {"act": "optics.focus", "with": {"defocus_m": "{plan.values[visits.focus]}"}},
    "shot": {"act": "acquire.image", "with": {"size": 512}},
    "score": {"step": "contrast", "with": {"image": "{shot.image}"}, "collect": true},
    "scores": {"step": "column", "with": {"rows": "{score.all}", "name": "contrast"}},
    "best": {"step": "turning_point", "with": {"x": "{plan.values}", "y": "{scores.value}"}},
    "inside": {"step": "check", "with": {"ok": "{not best.at_edge}", "message": "the best focus is at the end of the sweep; use a larger span_m"}},
    "settle": {"act": "optics.focus", "with": {"defocus_m": "{best.x}"}}
  },
  "edges": [
    ["start", "begin"], ["begin", "plan"], ["plan", "focus"], ["focus", "shot"], ["shot", "score"],
    {"from": "score", "when": "visits.score < inputs.count", "to": "focus", "otherwise": "scores", "max_visits": 50},
    ["scores", "best"], ["best", "inside"], ["inside", "settle"], ["settle", "end"]
  ],
  "outputs": {"defocus_m": "{best.x}"}
}
```

## Make the workflow prove its result

A run that finishes must mean that the task worked. Put a check node before the end, or after each result that can be wrong. The run then fails with your message and does not report a bad value. In the loop example, the node inside does this.

A sweep only finds a value about as well as the distance between its samples. For a fine result, sweep twice: first wide, then a short range around the first result.

## Measuring with images

- To compare two images, take both with the same settings, and take the second one after the change. Each comparison needs two different images: {shot.all[0].image} and {shot.image} after the loop, not one image with itself.
- Give image_shift the pixel_m output of the node that took the image, not a number you choose.
- image_shift fails when its match quality is below trust, 10 when you leave it out. Images of two unrelated areas match with quality 5 to 8, so a lower trust only lets noise through. When it fails, give the images more detail: more defocus or a lower magnification.
- Particles on a thin film show only out of focus: 8 nm gold needs about 2 micrometres of underfocus. Do not set the focus to 0 before you count or size particles.
- size_particles gives found and count for the particles in the size range, and everything for all of them.
- A pause between images is {"step": "wait", "with": {"seconds": 2}}. A stop or the time limit ends it.

## Agents

An agent is a language model that does one narrow task with its own skill and only the tools you list. Its answer has fixed names and types, so an edge can branch on it. Save it with draft_workflow, then use it in a node.

```json
{
  "name": "focus_judge",
  "description": "Look at one TEM image and say if the focus is good enough to go on.",
  "inputs": {"image": {"type": "image", "doc": "the image to judge"}},
  "skill": "Near focus, a thin film shows little contrast and edges have no bright or dark fringes. Wide fringes or a blurred image mean that the focus is not good enough.",
  "tools": [],
  "answer": {
    "good_enough": {"type": "boolean", "doc": "true when the focus is good enough"},
    "why": {"type": "string", "doc": "one short sentence"}
  }
}
```

Use it as {"agent": "focus_judge", "with": {"image": "{shot.image}"}}, then {"from": "judge", "when": "judge.good_enough", "to": "end", "otherwise": "focus", "max_visits": 5}. skill is the know-how, in Markdown. tools may hold roles, connected tools, workflows and agents. model can name another model, such as a fine-tuned one.
