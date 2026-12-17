"""One notebook experiment. Only EDMORE's scorer sees private measurements.

NotebookJudge makes this scoring the judge of proving.prove, so a verified pass admits the workflow to the library."""

import difflib
import hashlib
import json
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.walk_workflow import same_spec
from ..export.challenge import Task
from ..export.export import assemble
from ..library.library import Library, Verdict
from .proving import limits, miss

GUIDANCE = {
    "tem_autofocus": (
        "Measure the signed residual with measure_defocus, subtract it from the current setting, "
        "then measure again. A lens setting is not residual defocus. Check corrections against the "
        "focus limits. Improve image detail when matching fails. Require |defocus| < 50 nm."
    ),
    "eucentric_height": (
        "Use calibrated defocus or image motion under opposite stage tilts to estimate signed Z error. "
        "Verify convergence after moving Z. Restore tilt and XY individually, preserving corrected Z. "
        "Require |height error| < 0.5 um. A trial already inside tolerance cannot prove correction."
    ),
    "center_c2_aperture": (
        "Check height and rotation centre first. Measure the focused diffraction disc with "
        "acquire.diffraction and disc_edge at several aperture settings. Fit zero_setting and verify "
        "the residual. Avoid accepting noise by lowering trust. Require misalignment < 0.01."
    ),
    "find_particles": (
        "Use the selected find_particles workflow for the full 6 um square. Use raw pixel scale "
        "and to_stage with a list of detection lists. For overlapping scans use movement_factor with "
        "stage_m from the readback, image and pixel_m. Carry its reference, use centre_m for placement "
        "and stage_matrix.turn for orientation. The first readback anchors the map. Never infer an "
        "absolute correction from a single image or rescale particle distances. Check size/aspect "
        "filters. Count alone cannot prove localization. F1 must reach 0.6 with one-to-one matches "
        "within half the reference diameter plus 5 nm. Never hardcode a seed-specific offset."
    ),
    "raster_count": (
        "Bound tile count and time using the requested dimensions. Use map_region and measured "
        "overlap to place tiles. Detect with size_particles, transform to common stage coordinates, "
        "deduplicate across overlaps and clip to the rectangle before counting. Require error <= 15%."
    ),
}

ALIGN = {
    "tem_autofocus": ("defocus_nm", "nm"),
    "eucentric_height": ("start_um", "um"),
    "center_c2_aperture": ("start", ""),
}


def explain(task: str, initial: dict[str, Any], details: dict[str, Any]) -> tuple[str, bool, bool]:
    """The reason for one seed's result, whether its metric is within the limit, and whether it started outside it."""
    if task in ALIGN:
        return explain_alignment(task, initial, details)
    if task == "find_particles":
        return explain_particles(details)
    if task != "raster_count":
        raise ValueError(task)
    return explain_count(details)


def explain_alignment(task: str, initial: dict[str, Any], details: dict[str, Any]) -> tuple[str, bool, bool]:
    """explain for a task that corrects one error, such as defocus."""
    (key, limit), (start, unit) = limits[Task(task)], ALIGN[task]
    before, after = initial[start], details[key]
    inside = abs(before) < limit
    message = f"{key} {before:.6g} to {after:.6g} {unit}. Required absolute value < {limit} {unit}."
    if inside:
        message += " Started within tolerance. This trial only tests preservation."
    elif abs(after) >= limit:
        if after == before:
            message += " No net correction was measured."
        elif before and after * before > 0 and abs(after - 2 * before) < 0.35 * abs(before):
            message += (
                " The correction had about the right size but the wrong sign: the error doubled."
                " Reverse the sign of the correction."
            )
        elif abs(after) < abs(before):
            message += " The error decreased but is still outside tolerance."
        else:
            message += " The correction did not reduce the absolute error."
    return message, abs(after) < limit, not inside


def explain_particles(details: dict[str, Any]) -> tuple[str, bool, bool]:
    """explain for find_particles, which is judged by F1."""
    text = (
        f"{details['matched']} matches from {details['found']} predictions and {details['true']} references. "
        f"F1 {details['f1']:.4f}, required >= 0.6."
    )
    if details["f1"] < 0.6:
        text += (
            " Check field coverage and detection filters."
            if details["found"] == 0
            else " Compare detection coverage, scale and coordinate registration separately."
        )
    return text, details["f1"] >= 0.6, True


def explain_count(details: dict[str, Any]) -> tuple[str, bool, bool]:
    """explain for raster_count, which is judged by the relative error of the count."""
    text = (
        f"Count {details['count']} versus {details['true']}. "
        f"Relative error {details['relative_error']:.2%}, required <= 15%."
    )
    if details["relative_error"] > 0.15:
        text += (
            " Inspect duplicate detections in overlaps."
            if details["count"] > details["true"]
            else " Inspect missed tiles, segmentation and region boundaries."
        )
    return text, details["relative_error"] <= 0.15, True


@dataclass
class Trial:
    """One candidate scored on the development seeds, with one run per seed."""

    task: str
    seeds: tuple[int, ...]
    code: bytes = b""
    runs: list = field(default_factory=list)
    problem: str = ""
    name: str = ""

    @property
    def complete(self) -> bool:
        """Every seed has a run, in order, and nothing stopped the trial."""
        return bool(self.seeds) and [r["seed"] for r in self.runs] == list(self.seeds) and not self.problem

    @property
    def executed(self) -> bool:
        """Complete, and the skill raised no error on any seed."""
        return self.complete and all(not r["error"] for r in self.runs)

    @property
    def passed(self) -> bool:
        """Executed, every seed passed and is within the limit, and at least one seed started outside it."""
        return (
            self.executed
            and all(r["official"] and r["within"] for r in self.runs)
            and any(r["challenging"] for r in self.runs)
        )

    def reasons(self) -> list[str]:
        """One line per seed, then the problems and the outcome."""
        lines = [f"Seed {r['seed']} | {r['reason']}" for r in self.runs]
        if self.problem:
            lines.append(self.problem)
        if self.complete and not any(r["challenging"] for r in self.runs):
            lines.append("All starts were within tolerance. Correction remains unverified.")
        lines.append("All development seeds passed." if self.passed else "Development pass not verified.")
        return lines

    @property
    def proven(self) -> bool:
        """Passed as the library judges it, which also needs enough seeds."""
        return verdict(self).proven

    def report(self, folder: Path) -> None:
        """Print the reasons and the score. A proven candidate is frozen in folder/frozen."""
        print(*self.reasons(), sep="\n")
        if self.proven:
            frozen = folder / "frozen"
            frozen.mkdir(exist_ok=True)
            target = frozen / f"{self.task}.py"
            if target.exists():
                if target.read_bytes() != self.code:
                    raise FileExistsError("A different candidate is already frozen here.")
            else:
                with target.open("xb") as stream:
                    stream.write(self.code)
            print("Frozen SHA-256", hashlib.sha256(self.code).hexdigest())
        if self.complete:
            rate = sum(r["official"] for r in self.runs) / len(self.runs)
            mean = sum(r["seconds"] for r in self.runs) / len(self.runs)
            print(
                f"Scorer flags {rate:.0%}. Time-adjusted score {rate / (1 + mean / 300):.4f}. "
                f"Verified pass: {self.proven}"
            )
        else:
            print("No complete score.")


def select_particle_mode(library: Library, mode: str) -> str:
    """Pin the survey mode in the notebook's in-memory particle workflow before export."""
    mode = mode.strip().upper()
    if mode not in ("STEM", "TEM", "TEM_STEM"):
        raise ValueError("Choose TEM_STEM, STEM or TEM.")
    if library.path != ":memory:":
        raise ValueError("Select a survey mode in a fresh notebook library.")
    spec = library.spec("find_particles")
    guide = library.latest("find_particles")["guide"]
    spec["inputs"]["mode"].update(default=mode, choices=[mode])
    if mode == "TEM":
        keys = ("smallest_m", "largest_m", "aspect_low", "aspect_high")
        spec["description"] = "TEM camera only. Moves X and Y for calibration and requests a return."
        spec["inputs"] = {k: spec["inputs"][k] for k in (*keys, "mode")}
        spec["nodes"] = {
            "camera": {"act": "acquire.tem_particles", "with": {k: "{inputs." + k + "}" for k in keys}}
        }
        spec["edges"] = [["start", "camera"], ["camera", "end"]]
        spec["outputs"] = {k: "{camera." + k + "}" for k in ("found", "count", "illumination")}
        spec["restore"] = []
    library.delete("find_particles")
    library.create(spec, guide)
    return mode


def evaluate(
    bench: Any,
    twin: Any,
    library: Library,
    task: str,
    name: str,
    seeds: Sequence[int],
    previous: Trial | None = None,
) -> Trial:
    """Use mlm3's prepare/check on the exact exported bytes. Never reuse a score file."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 1 or s >= 101 for s in seeds):
        raise ValueError("Choose distinct development seeds from 1 to 100.")
    trial = Trial(task, seeds)
    if not library.latest(name):
        trial.problem = "No candidate was saved. Check model access and draft errors."
        return trial
    try:
        text = export_candidate(library, task, name)
    except (ValueError, KeyError, RuntimeError) as exc:
        trial.problem = f"Export failed: {exc}"
        return trial
    trial.code = text.encode()
    if previous and (task != previous.task or seeds != previous.seeds):
        raise ValueError("Repairs must use the original task and seeds.")
    if previous and trial.code == previous.code and not previous.passed:
        trial.problem = "Repair did not change the exported candidate. No new score."
        return trial
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{task}.py"
        path.write_bytes(trial.code)
        skill = bench.load_skills(tmp)[task]
        for seed in seeds:
            run = score_seed(bench, twin, skill, task, seed)
            trial.runs.append(run)
            print(
                f"Seed {seed} | {run['seconds']}s | scorer {run['official']} | execution {not run['error']}"
            )
    return trial


def export_candidate(library: Library, task: str, name: str) -> str:
    """The skill file of the candidate. A find_particles draft must call the find_particles workflow when a mode is pinned."""
    text, report = assemble(task, library, name)
    if task == "find_particles" and report and library.latest(task):
        choices = library.spec(task)["inputs"]["mode"]["choices"]
        if len(choices) == 1 and task not in report.workflows:
            raise ValueError("The draft must call the selected find_particles workflow.")
    return text


def score_seed(bench: Any, twin: Any, skill: Any, task: str, seed: int) -> dict[str, Any]:
    """Prepare one seed on the twin, run the skill, check the result and explain it."""
    params, truth = bench.prepare(twin, task, seed)
    initial = dict(params) if task == "find_particles" else {**params, **truth}
    if task == "tem_autofocus":
        initial["defocus_nm"] = bench.metrics(twin)["defocus_nm"]
    error = ""
    began = time.perf_counter()
    try:
        output = skill.run(twin, **params)
    except Exception as exc:  # noqa: BLE001 - match the challenge scorer for failed skills
        output, error = {}, repr(exc)
    seconds = round(time.perf_counter() - began, 1)
    ok, details = bench.check(twin, task, params, truth, output)
    reason, within, challenging = explain(task, initial, details)
    if not ok and within:
        reason += " The official checker rejected this result despite the displayed metric."
    if error:
        reason += f" Execution failed ({error}). Any scorer pass is excluded from validation."
    return {
        "seed": seed,
        "initial": initial,
        "official": bool(ok),
        "within": within,
        "challenging": challenging,
        "seconds": seconds,
        "error": error,
        "reason": reason,
        "measured": details,
    }


def save(folder: Path, first: Trial, repair: Trial | None = None, **more: Any) -> Path:
    """Write record.json: the verdicts and reasons of the first trial and the repair, and anything in more."""
    final = repair or first
    attempts = {"initial": first}
    if repair:
        attempts["repair"] = repair
    record = {
        "task": first.task,
        "execution_success": final.executed,
        "initial_values": {k: {str(r["seed"]): r["initial"] for r in t.runs} for k, t in attempts.items()},
        "repair_used": repair is not None,
        "scientific_reasoning": {k: t.reasons() for k, t in attempts.items()},
        **more,
    }
    path = folder / "record.json"
    path.write_text(json.dumps(record, indent=2, default=float, allow_nan=False), encoding="utf-8")
    return path


def changes(before: dict[str, Any] | None, after: dict[str, Any] | None) -> str:
    """Describe the saved changes independently of the author's claims."""
    if not after:
        return "No candidate saved."
    if not before:
        return "Draft saved. Scientific outcome pending."
    if same_spec(before, after):
        return "No changes to the saved graph."

    def lines(spec: dict[str, Any]) -> list[str]:
        return json.dumps(spec, indent=2).splitlines()

    return "\n".join(difflib.unified_diff(lines(before), lines(after), "initial", "repair", lineterm=""))


def run_candidate(
    bench: Any,
    port: int,
    library: Library,
    task: str,
    name: str,
    seeds: Sequence[int],
    previous: Trial | None = None,
) -> Trial:
    """Release the AutoScript client on every exit, including a failed scorer."""
    twin = bench.connect(port)
    try:
        if "Twin" not in str(twin.service.autoscript.server.version):
            raise RuntimeError("Select an EDMORE simulator before preparing a seed.")
        return evaluate(bench, twin, library, task, name, seeds, previous)
    finally:
        twin.disconnect()


def verdict(trial: Trial, bench: str = "edmore-twin") -> Verdict:
    """The trial as proving.prove reads it. A seed is clean only when the scorer passed it, its metric is within the
    limit and the skill raised no error; a trial whose seeds all started within tolerance proves nothing."""
    runs = [
        {
            "seed": r["seed"],
            "passed": r["official"],
            "clean": r["official"] and r["within"] and not r["error"],
            "seconds": r["seconds"],
            "error": r["error"],
            "miss": miss(trial.task, r["measured"]),
            "measured": r["measured"],
        }
        for r in trial.runs
    ]
    problems = [trial.problem] if trial.problem else []
    if trial.complete and not any(r["challenging"] for r in trial.runs):
        problems.append("every seed started within tolerance, so no correction was shown")
    mean = sum(r["seconds"] for r in runs) / len(runs) if runs else 0.0
    score = sum(r["passed"] for r in runs) / len(runs) / (1 + mean / 300) if runs else 0.0
    return Verdict(trial.task, bench, runs, score, problems)


@dataclass
class NotebookJudge:
    """The judge for proving.prove: scores the exact exported file with evaluate and keeps each Trial in trials."""

    bench_module: object
    port: int
    seeds: tuple[int, ...]
    bench: str = "edmore-twin"
    trials: list = field(default_factory=list)

    def __call__(self, task: Task | str, library: Library, name: str) -> Verdict:
        """Score the latest draft of name, as a repair of the last trial of the same name."""
        last = next((t for t in reversed(self.trials) if t.name == name), None)
        trial = run_candidate(self.bench_module, self.port, library, str(task), name, self.seeds, last)
        trial.name = name
        self.trials.append(trial)
        return verdict(trial, self.bench)
