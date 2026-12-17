"""The boundary between challenge 3.13's scorer and the library's workflows.

The scorer (MLM3_Challenges/mlm3/skills.py, commit 7043f1d) calls run(microscope, **params) with lengths in
nanometres, and reads positions back in nanometres. The workflows use metres. Every conversion happens here and
nowhere else. The exporter copies a task's two conversion functions, and the helpers they use, into its skill
file, so those functions may use only plain Python.

Positions: the scorer compares returned positions with particle positions in the same frame as
m.specimen.stage.position, in nm. find_particles returns stage coordinates, so positions are absolute.
"""

from dataclasses import dataclass, field
from typing import Any, Callable

from .roles import TextEnum


class Task(TextEnum):
    TEM_AUTOFOCUS = "tem_autofocus"
    EUCENTRIC_HEIGHT = "eucentric_height"
    CENTER_C2_APERTURE = "center_c2_aperture"
    FIND_PARTICLES = "find_particles"
    RASTER_COUNT = "raster_count"


def number_list(params: dict[str, Any], name: str, count: int = 2) -> list[float]:
    value = params.get(name)
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError(f"{name} must be a list of {count} numbers")
    out = []
    for one in value:
        if (
            isinstance(one, bool)
            or not isinstance(one, (int, float))
            or one != one
            or one in (float("inf"), float("-inf"))
        ):
            raise ValueError(f"{name} must hold finite numbers")
        out.append(float(one))
    return out


def only(params: dict[str, Any], names: list[str]) -> None:
    unknown = sorted(set(params) - set(names))
    if unknown:
        raise ValueError(
            f"unknown parameters {', '.join(unknown)}; this skill takes {', '.join(names) or 'none'}"
        )


def no_inputs(params: dict[str, Any]) -> dict[str, Any]:
    only(params, [])
    return {}


def no_result(outputs: dict[str, Any]) -> dict[str, Any]:
    return {}


def find_particles_inputs(params: dict[str, Any]) -> dict[str, Any]:
    only(params, ["size_nm", "aspect"])
    size, aspect = number_list(params, "size_nm"), number_list(params, "aspect")
    if not 0 < size[0] <= size[1] or not 0 < aspect[0] <= aspect[1]:
        raise ValueError("size_nm and aspect must be positive, smallest first")
    return {
        "smallest_m": size[0] * 1e-9,
        "largest_m": size[1] * 1e-9,
        "aspect_low": aspect[0],
        "aspect_high": aspect[1],
    }


def find_particles_result(outputs: dict[str, Any]) -> dict[str, Any]:
    return {"positions_nm": [[one["stage_x_m"] * 1e9, one["stage_y_m"] * 1e9] for one in outputs["found"]]}


def raster_count_inputs(params: dict[str, Any]) -> dict[str, Any]:
    only(params, ["region_nm"])
    x0, y0, x1, y1 = number_list(params, "region_nm", 4)
    if not (x1 > x0 and y1 > y0):
        raise ValueError("region_nm must be [x0, y0, x1, y1] with x1 > x0 and y1 > y0")
    return {
        "x_m": (x0 + x1) / 2e9,
        "y_m": (y0 + y1) / 2e9,
        "width_m": (x1 - x0) * 1e-9,
        "height_m": (y1 - y0) * 1e-9,
    }


def raster_count_result(outputs: dict[str, Any]) -> dict[str, Any]:
    return {"count": int(outputs["count"])}


@dataclass(frozen=True)
class TaskBoundary:
    workflow: str
    description: str
    inputs: Callable[[dict[str, Any]], dict[str, Any]] = no_inputs
    result: Callable[[dict[str, Any]], dict[str, Any]] = no_result
    parameters: dict[str, str] = field(default_factory=dict)
    helpers: tuple[Callable, ...] = (only,)


TASKS: dict[Task, TaskBoundary] = {
    Task.TEM_AUTOFOCUS: TaskBoundary(
        "tem_autofocus",
        "Bring the objective to focus at 200 kx on gold on holey carbon, by beam-tilt image shifts.",
    ),
    Task.EUCENTRIC_HEIGHT: TaskBoundary(
        "eucentric_height", "Set stage Z to the eucentric height, from the image shift under beam tilt."
    ),
    Task.CENTER_C2_APERTURE: TaskBoundary(
        "center_c2_aperture",
        "Centre the C2 aperture, so that the beam stays put while it is spread and converged.",
    ),
    Task.FIND_PARTICLES: TaskBoundary(
        "find_particles",
        "Find the particles of a size and aspect range within 3 um of the start, from a TEM camera image and one STEM scan.",
        find_particles_inputs,
        find_particles_result,
        {"size_nm": "[min, max] equivalent diameter in nm", "aspect": "[min, max] long axis over short axis"},
        (only, number_list),
    ),
    Task.RASTER_COUNT: TaskBoundary(
        "raster_count",
        "Tile a region with STEM scans, place the tiles by matching, and count each particle once.",
        raster_count_inputs,
        raster_count_result,
        {"region_nm": "[x0, y0, x1, y1] in stage coordinates, nm"},
        (only, number_list),
    ),
}
