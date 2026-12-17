"""The calculations that a workflow can use as step nodes.

Each one is a plain function under @step, which gives its name, what it does, and the rules for its inputs and outputs.
A model chooses steps by those texts. Lengths are in metres, with x to the right and y up from the centre of an image.
"""

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np
from scipy import ndimage
from skimage import measure, morphology, segmentation

from .roles import Rule, Rules, TextEnum, number, text, whole

Outputs = dict[str, Any]


class Tone(TextEnum):
    DARK = "dark"
    BRIGHT = "bright"


class Extreme(TextEnum):
    LOWEST = "lowest"
    HIGHEST = "highest"


steps: dict[str, "Step"] = {}


def image(doc: str = "raw pixels", **more: Any) -> Rule:
    return {"type": "image", "unit": "counts", "doc": doc, **more}


def items(doc: str = "", unit: str = "", **more: Any) -> Rule:
    return {"type": "list", "unit": unit, "doc": doc, **more}


@dataclass(frozen=True)
class Step:
    """A calculation, with the texts and rules that a model and the checks read."""

    name: str
    doc: str
    inputs: Rules
    outputs: Rules
    work: Callable[..., Outputs]

    def run(self, args: dict[str, Any]) -> Outputs:
        return self.work(**args)


def step(
    name: str, doc: str, inputs: Rules, outputs: Rules
) -> Callable[[Callable[..., Outputs]], Callable[..., Outputs]]:
    """Register the function below as the step called name."""

    def keep(work: Callable[..., Outputs]) -> Callable[..., Outputs]:
        if name in steps:
            raise ValueError(f"there are two steps named {name}")
        steps[name] = Step(name, doc, inputs, outputs, work)
        return work

    return keep


def pixels(value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2:
        raise ValueError("this step needs one grey image")
    return array


@step(
    "calculate",
    "Work out one value from an expression over other nodes. Put the expression in value.",
    {"value": {"type": "any", "unit": "", "doc": "an expression such as {focus.defocus_m - 5e-8}"}},
    {"value": {"type": "any", "unit": "", "doc": "the result"}},
)
def calculate(value: Any) -> Outputs:
    return {"value": value}


@step(
    "wait",
    "Wait for a number of seconds, for example between images of a time series. A stop ends the wait.",
    {"seconds": number("s", "how long to wait", min=0, max=3600)},
    {"seconds": number("s", "how long it waited")},
)
def wait(seconds: float, pause: Callable[[float], None] = time.sleep) -> Outputs:
    started = time.monotonic()
    pause(seconds)
    return {"seconds": time.monotonic() - started}


@step(
    "check",
    "Stop the workflow with a message when ok is false. Use it to refuse a bad result.",
    {
        "ok": {"type": "any", "unit": "", "doc": "an expression that must be true"},
        "message": text("what went wrong"),
    },
    {"ok": {"type": "boolean", "unit": "", "doc": "always true when the workflow goes on"}},
)
def check(ok: Any, message: str) -> Outputs:
    if isinstance(ok, str):
        raise ValueError(
            f'ok is the text {ok[:80]!r}, which is always true; write it as an expression in braces, such as "{{x < 1}}"'
        )
    if not ok:
        raise ValueError(message)
    return {"ok": True}


@step(
    "column",
    "Take values out of every object in a list, for example every contrast from a collecting node, "
    "or [stage_x_m, stage_y_m] of every tile with names.",
    {
        "rows": items("objects, such as {score.all}"),
        "name": text("which value to take; empty when names is given", default=""),
        "names": items("several values to take; each result is then a list of them", default=[]),
    },
    {"value": items("the values in order")},
)
def column(rows: list[dict], name: str, names: list[str]) -> Outputs:
    if bool(name) == bool(names):
        raise ValueError("give name for one value, or names for several, not both")
    wanted = [str(one) for one in names] or [name]
    missing = sorted({one for row in rows for one in wanted if not isinstance(row, dict) or one not in row})
    if missing:
        raise ValueError(
            f"some objects have no {', '.join(missing)}; the first has {', '.join(map(str, rows[0])) if isinstance(rows[0], dict) else 'no names'}"
        )
    return {"value": [[row[one] for one in names] if names else row[name] for row in rows]}


@step(
    "spread",
    "Evenly spaced numbers around a centre, for a sweep.",
    {
        "centre": number("", "middle value"),
        "span": number("", "distance from the first to the last value", min=0),
        "count": whole("", "how many values", min=2, max=200),
    },
    {"values": items("the values in order"), "step": number("", "distance between neighbours")},
)
def spread(centre: float, span: float, count: int) -> Outputs:
    values = np.linspace(centre - span / 2, centre + span / 2, count)
    return {"values": values.tolist(), "step": float(values[1] - values[0])}


@step(
    "grid",
    "Centres of image tiles that cover a rectangle, in a back-and-forth order.",
    {
        "x_m": number("m", "centre of the rectangle"),
        "y_m": number("m", "centre of the rectangle"),
        "width_m": number("m", "width of the rectangle", min=0),
        "height_m": number("m", "height of the rectangle", min=0),
        "fov_m": number("m", "width of one image", min=1e-10),
        "overlap": number("", "shared part of neighbouring tiles", default=0.1, min=0, max=0.9),
    },
    {
        "points": items("tile centres [x, y]", "m"),
        "count": whole("", "number of tiles"),
        "pitch_m": number("m", "distance between tile centres"),
    },
)
def grid(x_m: float, y_m: float, width_m: float, height_m: float, fov_m: float, overlap: float) -> Outputs:
    pitch = fov_m * (1 - overlap)

    def line(centre: float, length: float) -> list[float]:
        count = max(1, math.ceil((length - fov_m) / pitch - 1e-9) + 1) if length > fov_m else 1
        return [centre + (i - (count - 1) / 2) * pitch for i in range(count)]

    columns, rows = line(x_m, width_m), line(y_m, height_m)
    if len(columns) * len(rows) > 900:
        raise ValueError(
            f"this needs {len(columns) * len(rows)} tiles; use a larger field of view or a smaller area"
        )
    points = [[x, y] for j, y in enumerate(rows) for x in (columns if j % 2 == 0 else columns[::-1])]
    return {"points": points, "count": len(points), "pitch_m": pitch}


@step(
    "contrast",
    "Contrast and brightness of an image. Thin specimens show the least contrast in focus.",
    {
        "image": image(counts=True),
        "border": number("", "part of each side to ignore", default=0.125, min=0, max=0.45),
    },
    {
        "contrast": number("", "standard deviation divided by mean"),
        "mean": number("counts", "mean"),
        "std": number("counts", "standard deviation"),
        "sharpness": number("", "strength of fine detail; larger is sharper in STEM"),
    },
)
def contrast(image: np.ndarray, border: float) -> Outputs:
    a = pixels(image)
    cut = int(min(a.shape) * border)
    a = a[cut : a.shape[0] - cut, cut : a.shape[1] - cut]
    mean = max(abs(float(a.mean())), 1e-12)
    fine = ndimage.gaussian_filter(a, 1) - ndimage.gaussian_filter(a, 3)
    return {
        "contrast": float(a.std()) / mean,
        "mean": float(a.mean()),
        "std": float(a.std()),
        "sharpness": float(fine.std()) / mean,
    }


@step(
    "turning_point",
    "Find where a swept curve is lowest or highest, between the samples when possible.",
    {
        "x": items("settings that were tried"),
        "y": items("what was measured at each"),
        "kind": text("", default="lowest", choices=list(Extreme)),
    },
    {
        "x": number("", "best setting"),
        "at_edge": {
            "type": "boolean",
            "unit": "",
            "doc": "true when the best sample is the first or last, so the sweep should move",
        },
    },
)
def turning_point(x: list[float], y: list[float], kind: str) -> Outputs:
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("x and y need the same length, 3 or more")
    order = np.argsort(x)
    xs, ys = (
        np.asarray(x, float)[order],
        np.asarray(y, float)[order] * (1 if Extreme(kind) is Extreme.LOWEST else -1),
    )
    i = int(np.argmin(ys))
    if i in (0, len(xs) - 1):
        return {"x": float(xs[i]), "at_edge": True}
    a, b, _ = np.polyfit(xs[i - 1 : i + 2] - xs[i], ys[i - 1 : i + 2], 2)
    best = xs[i] - b / (2 * a) if a > 0 else xs[i]
    return {"x": float(np.clip(best, xs[i - 1], xs[i + 1])), "at_edge": False}


def flat(a: np.ndarray, size: float) -> np.ndarray:
    blurred = ndimage.gaussian_filter(a, size)
    return a / np.maximum(blurred, 1e-6 * max(float(np.abs(blurred).max()), 1e-12)) - 1


def detail(a: np.ndarray) -> np.ndarray:
    small = min(a.shape) / 512
    level = (
        ndimage.gaussian_filter(a, max(1.0, small))
        / np.maximum(ndimage.gaussian_filter(a, 12 * small), 1e-6 * max(float(a.max()), 1e-12))
        - 1
    )
    energy = ndimage.gaussian_filter(level * level, 4 * small)
    return np.sqrt(np.maximum(energy - np.median(energy), 0))


def correlation(a: np.ndarray, b: np.ndarray, reversed: bool) -> np.ndarray:
    """How well b matches a at every shift, with no shift in the middle. reversed is for images of opposite contrast."""
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    if reversed:
        a, b = detail(a), detail(b)
    else:
        a, b = (ndimage.gaussian_filter(flat(v, min(v.shape) / 8), 1.0) for v in (a, b))
    fa, fb = (np.fft.rfft2((v - v.mean()) * window) for v in (a, b))
    cross = fb * np.conj(fa)
    if not reversed:  # weaken the strong frequencies, so that fine detail counts too
        cross = cross / np.maximum(np.abs(cross), 1e-12) ** 0.5
    return np.fft.fftshift(np.fft.irfft2(cross, s=a.shape))


def peak_offset(line: np.ndarray, i: int) -> float:
    """How far the top of a peak is from its highest sample i, from a parabola through three samples."""
    if not 0 < i < len(line) - 1:
        return 0.0
    left, middle, right = line[i - 1], line[i], line[i + 1]
    bend = left - 2 * middle + right
    return float(np.clip(0.5 * (left - right) / bend, -0.5, 0.5)) if bend < 0 else 0.0


@step(
    "image_shift",
    "How far the picture moved between two images of the same area.",
    {
        "before": image(),
        "after": image(),
        "pixel_m": number(
            "m", "pixel size of this image: the pixel_m output of the node that took it", min=1e-13
        ),
        "reversed": {
            "type": "boolean",
            "unit": "",
            "doc": "true when dark may have become bright, as between underfocus and overfocus",
            "default": False,
        },
        "trust": number(
            "",
            "the least quality to accept; below it the step fails. Two images of different areas reach about 8, so use 10 or more. 0 accepts every match, for a workflow that checks quality itself",
            default=10.0,
            min=0,
        ),
    },
    {
        "x_m": number("m", "shift to the right"),
        "y_m": number("m", "shift upwards"),
        "x_px": number("px", "shift to the right"),
        "y_px": number("px", "shift upwards"),
        "quality": number("", "height of the match above the noise"),
    },
)
def image_shift(
    before: np.ndarray, after: np.ndarray, pixel_m: float, reversed: bool = False, trust: float = 0.0
) -> Outputs:
    a, b = pixels(before), pixels(after)
    if a.shape != b.shape:
        raise ValueError("both images need the same size")
    if 0 < trust < 8:
        raise ValueError(
            f"trust {trust:g} lets noise through: two images of different areas reach a quality of about 8. "
            "Use 10, or 0 when the workflow checks quality itself, "
            "and give the images more detail, for example with more defocus or a lower magnification"
        )
    if np.array_equal(a, b):
        raise ValueError(
            "before and after are the same image, so there is nothing to compare; "
            "check which image each one names, for example .all[-1] is the newest of a collecting node"
        )
    match = correlation(a, b, reversed)
    row, column = np.unravel_index(int(np.argmax(match)), match.shape)
    x = column + peak_offset(match[row], column) - a.shape[1] // 2
    y = -(row + peak_offset(match[:, column], row) - a.shape[0] // 2)
    quality = float((match.max() - match.mean()) / max(match.std(), 1e-12))
    if quality < trust:
        raise ValueError(
            f"the two images do not match well enough (quality {quality:.1f}, less than trust {trust:g}); "
            "they may show different areas, or too little detail. "
            "A lower trust does not make the shift right: give the images more detail, "
            "for example with more defocus or a lower magnification"
        )
    return {
        "x_m": float(x * pixel_m),
        "y_m": float(y * pixel_m),
        "x_px": float(x),
        "y_px": float(y),
        "quality": quality,
    }


@step(
    "lighting",
    "Tell whether the beam lights the whole image evenly.",
    {
        "image": image(counts=True),
        "border": number("", "part of each side to ignore", default=0.0, min=0, max=0.45),
    },
    {
        "lit": {
            "type": "boolean",
            "unit": "",
            "doc": "true when no part is dark and the signal is above the noise",
        },
        "evenness": number("", "darkest part divided by brightest part"),
        "grain": number("", "noise of one pixel divided by the mean"),
        "mean": number("counts", "mean"),
    },
)
def lighting(image: np.ndarray, border: float) -> Outputs:
    a = pixels(image)
    cut = int(min(a.shape) * border)
    a = a[cut : a.shape[0] - cut, cut : a.shape[1] - cut]
    mean = max(float(a.mean()), 1e-12)
    wide = ndimage.gaussian_filter(a, min(a.shape) / 25)
    evenness = float(np.percentile(wide, 0.5) / max(np.percentile(wide, 99.5), 1e-12))
    grain = 1.4826 * float(np.median(np.abs(np.diff(a, axis=1)))) / math.sqrt(2) / mean
    return {"lit": bool(evenness > 0.5 and grain < 0.6), "evenness": evenness, "grain": grain, "mean": mean}


@step(
    "tilt_focus",
    "Find focus from how far the picture moved between two opposite beam tilts, measured at two focus settings.",
    {
        "now_m": number("m", "focus setting the answer is for"),
        "low_m": number("m", "first focus setting"),
        "high_m": number("m", "second focus setting"),
        "shift_low": items("picture shift [x, y] at the first setting", "m"),
        "shift_high": items("picture shift [x, y] at the second setting", "m"),
        "tilt_rad": number("rad", "half the difference between the two beam tilts", min=1e-6),
    },
    {
        "defocus_m": number("m", "defocus at now_m"),
        "scale": number("", "measured response over the expected one; about 1 when the matches are right"),
        "across_m": number(
            "m", "part of the result that does not fit defocus; small when the measurement is good"
        ),
    },
)
def tilt_focus(
    now_m: float,
    low_m: float,
    high_m: float,
    shift_low: list[float],
    shift_high: list[float],
    tilt_rad: float,
) -> Outputs:
    if abs(high_m - low_m) < 1e-9:
        raise ValueError("the two focus settings are the same; the focus may be at the end of its range")
    low, high = complex(*shift_low), complex(*shift_high)
    slope = (high - low) / (high_m - low_m)
    if abs(slope) < 1e-9:
        return {"defocus_m": 0.0, "scale": 0.0, "across_m": 0.0}
    middle = (low + high) / 2 / slope
    return {
        "defocus_m": float(middle.real + now_m - (low_m + high_m) / 2),
        "scale": float(abs(slope) / (2 * tilt_rad)),
        "across_m": float(middle.imag),
    }


def largest_bright_area(a: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(a > 0.35 * np.percentile(a, 99.5))
    if not count:
        raise ValueError("there is no disc in the image")
    areas = ndimage.sum(labels > 0, labels, range(1, count + 1))
    return ndimage.binary_fill_holes(labels == int(np.argmax(areas)) + 1)


def edge_points(
    a: np.ndarray, row: float, column: float, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the edge of a disc is along 720 rays from its middle: x, y, and which of them are near the usual radius.

    The edge is where the brightness falls to halfway between the inside and the outside of the disc."""
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    reach = np.arange(0.75 * radius, 1.25 * radius, 0.25)
    if len(reach) < 12:
        raise ValueError("the disc is too small to measure")
    along = [row + np.outer(np.sin(angles), reach), column + np.outer(np.cos(angles), reach)]
    rays = ndimage.map_coordinates(a, along, order=1)
    inside = np.median(rays[:, : int(0.4 * len(reach))], 1)
    outside = np.median(rays[:, -int(0.3 * len(reach)) :], 1)
    half = (inside + outside) / 2
    outer = np.clip(np.argmax(rays < half[:, None], axis=1), 1, None)
    high, low = rays[np.arange(720), outer - 1], rays[np.arange(720), outer]
    edge = reach[outer - 1] + 0.25 * (high - half) / np.maximum(high - low, 1e-9)
    good = np.abs(edge - np.median(edge)) < 0.15 * radius
    return column + edge * np.cos(angles), row + edge * np.sin(angles), good


def fit_circle(x: np.ndarray, y: np.ndarray, good: np.ndarray) -> tuple[float, float, float, float]:
    """The circle through the good points by least squares, three times, each time without the points far from it.

    Returns the centre x and y, the radius, and how far the points are from the circle."""
    for _ in range(3):
        if good.sum() < 180:
            raise ValueError("the edge of the disc is not a circle")
        terms = np.column_stack([x[good], y[good], np.ones(good.sum())])
        fit = np.linalg.lstsq(terms, x[good] ** 2 + y[good] ** 2, rcond=None)[0]
        centre_x, centre_y = fit[0] / 2, fit[1] / 2
        radius = math.sqrt(fit[2] + centre_x**2 + centre_y**2)
        off = np.hypot(x - centre_x, y - centre_y) - radius
        good = np.abs(off) < 3 * max(float(off[good].std()), 0.05)
    return centre_x, centre_y, radius, float(off[good].std())


@step(
    "disc_edge",
    "Centre of an evenly lit round disc to a small part of a pixel, from a circle through its edge.",
    {"image": image(), "pixel": number("", "size of one pixel, in any unit", default=1.0, min=1e-15)},
    {
        "x": number("", "centre, right of the middle"),
        "y": number("", "centre, above the middle"),
        "radius": number("", "radius of the disc"),
        "roughness_px": number("px", "how far the edge is from a circle; under about 0.2 is good"),
    },
)
def disc_edge(image: np.ndarray, pixel: float) -> Outputs:
    a = ndimage.gaussian_filter(pixels(image), 1)
    disc = largest_bright_area(a)
    rows, columns = np.nonzero(disc)
    last_row, last_column = a.shape[0] - 1, a.shape[1] - 1
    if rows.min() == 0 or columns.min() == 0 or rows.max() == last_row or columns.max() == last_column:
        raise ValueError("the disc is cut off by the edge of the image; use a smaller camera length")
    radius = math.sqrt(disc.sum() / math.pi)
    x, y, good = edge_points(a, rows.mean(), columns.mean(), radius)
    column, row, radius, roughness = fit_circle(x, y, good)
    return {
        "x": float((column - last_column / 2) * pixel),
        "y": float((last_row / 2 - row) * pixel),
        "radius": float(radius * pixel),
        "roughness_px": roughness,
    }


@step(
    "disc_centre",
    "Size and centre of the illuminated disc in a TEM camera image of the beam, even when the disc is larger than "
    "the image or cut off by its edge. Use it to watch the beam while the C2 intensity changes: the area is smallest "
    "at crossover, and the centre tells how far the beam walks.",
    {
        "image": image("TEM camera image of the beam"),
        "smoothing_px": number("px", "blur before the disc is found", default=4.0, min=0.5, max=50),
    },
    {
        "area": number(
            "", "lit part of the image, 0 to 1; 1 when the image is dark, so it never looks smallest"
        ),
        "x": number("", "centre right of the middle, as a part of the image width"),
        "y": number("", "centre above the middle, as a part of the image height"),
        "lit": {"type": "boolean", "unit": "", "doc": "false when the image is dark"},
    },
)
def disc_centre(image: np.ndarray, smoothing_px: float) -> Outputs:
    a = pixels(image)
    envelope = ndimage.gaussian_filter(a, smoothing_px)
    weight = np.clip(envelope - 0.5 * envelope.max(), 0, None)
    if a.mean() < 1 or weight.sum() == 0:
        return {"area": 1.0, "x": 0.0, "y": 0.0, "lit": False}
    rows, columns = np.indices(a.shape)
    total = weight.sum()
    return {
        "area": float((weight > 0).mean()),
        "x": float((weight * columns).sum() / total / a.shape[1] - 0.5),
        "y": float(0.5 - (weight * rows).sum() / total / a.shape[0]),
        "lit": True,
    }


@step(
    "zero_setting",
    "Find the two settings [x, y] that bring a measured pair to zero, from three or more tries that were not all on one line.",
    {
        "settings": items("the [x, y] that were tried, in order"),
        "measured": items("the pair that was measured at each"),
    },
    {
        "x": number("", "first setting for zero"),
        "y": number("", "second setting for zero"),
        "move": number("", "distance from the last try"),
        "response": number("", "change of the measured pair for one unit of setting"),
        "evenness": number("", "weakest response divided by strongest; far below 1 is doubtful"),
        "misfit": number("", "spread of the measurements around the fit, in units of the settings"),
    },
)
def zero_setting(settings: list[list[float]], measured: list[list[float]]) -> Outputs:
    tried, seen = np.asarray(settings, float), np.asarray(measured, float)
    if tried.shape != seen.shape or tried.ndim != 2 or tried.shape[0] < 3 or tried.shape[1] != 2:
        raise ValueError("settings and measured need the same length, 3 or more pairs")
    size = float(np.abs(tried - tried.mean(0)).max())
    table = np.column_stack([(tried - tried[-1]) / max(size, 1e-30), np.ones(len(tried))])
    if size <= 0 or np.linalg.matrix_rank(table, tol=1e-6) < 3:
        raise ValueError("the tried settings lie on one line; change both settings")
    fit = np.linalg.lstsq(table, seen, rcond=None)[0]
    slope = fit[:2].T / size
    strong, weak = np.linalg.svd(slope, compute_uv=False)
    if weak < 1e-3 * strong or strong == 0:
        raise ValueError("the measured pair does not answer to both settings")
    best = tried[-1] - np.linalg.solve(slope, seen[-1])
    misfit = np.linalg.solve(slope, (table @ fit - seen).T)
    return {
        "x": float(best[0]),
        "y": float(best[1]),
        "move": float(np.hypot(*(best - tried[-1]))),
        "response": float(math.sqrt(strong * weak)),
        "evenness": float(weak / strong),
        "misfit": float(np.sqrt((misfit**2).sum(0).mean())),
    }


@step(
    "stage_matrix",
    "Learn how image directions map to stage directions from two known stage moves.",
    {
        "stage_x_m": number("m", "size of the move along stage x"),
        "stage_y_m": number("m", "size of the move along stage y"),
        "shift_x": items("picture shift [x, y] after the x move", "m"),
        "shift_y": items("picture shift [x, y] after the y move", "m"),
    },
    {
        "matrix": items("2 by 2; image offset times this is the stage offset"),
        "scale": number("", "about 1 when the calibration is good"),
        "turn": items(
            "the matrix without its scale: image offset times this is the true offset along the stage axes"
        ),
    },
)
def stage_matrix(stage_x_m: float, stage_y_m: float, shift_x: list[float], shift_y: list[float]) -> Outputs:
    if not stage_x_m or not stage_y_m:
        raise ValueError("both moves must be different from zero")
    picture = -np.array(
        [[shift_x[0] / stage_x_m, shift_y[0] / stage_y_m], [shift_x[1] / stage_x_m, shift_y[1] / stage_y_m]]
    )
    size = abs(float(np.linalg.det(picture)))
    if not 0.25 < size < 4:
        raise ValueError(
            f"the picture did not follow the stage (scale {size:.2f}); check focus and the size of the moves"
        )
    left, _, right = np.linalg.svd(np.linalg.inv(picture))
    return {
        "matrix": np.linalg.inv(picture).tolist(),
        "scale": math.sqrt(size),
        "turn": (left @ right).tolist(),
    }


@step(
    "to_stage",
    "Turn positions found in images into stage positions and drop the ones seen twice.",
    {
        "tiles": items("one list of found objects per image"),
        "centres": items(
            "stage position [x, y] of each image; from map tiles use column with names [stage_x_m, stage_y_m]",
            "m",
        ),
        "matrix": items("from stage_matrix", default=[[1.0, 0.0], [0.0, 1.0]]),
        "merge_m": number("m", "closer objects are the same one", default=0.0, min=0),
    },
    {"found": items("objects with stage_x_m and stage_y_m added"), "count": whole("", "number of objects")},
)
def to_stage(
    tiles: list[list[dict]], centres: list[list[float]], matrix: list[list[float]], merge_m: float
) -> Outputs:
    if len(tiles) != len(centres):
        raise ValueError("there must be one centre for each tile")
    turn, kept = np.asarray(matrix, float), []
    for tile, centre in zip(tiles, centres):
        for spot in tile:
            x, y = np.asarray(centre, float) + turn @ [spot["x_m"], spot["y_m"]]
            if all(math.hypot(x - k["stage_x_m"], y - k["stage_y_m"]) > merge_m for k in kept):
                kept.append({**spot, "stage_x_m": float(x), "stage_y_m": float(y)})
    return {"found": kept, "count": len(kept)}


@step(
    "keep",
    "Keep the objects whose values lie in given ranges.",
    {
        "found": items("objects from size_particles or to_stage"),
        "ranges": {
            "type": "object",
            "unit": "",
            "doc": 'for example {"aspect": [3, 50], "diameter_m": [1e-8, 3e-8]}',
        },
    },
    {"found": items("the objects that fit"), "count": whole("", "how many fit")},
)
def keep(found: list[dict], ranges: dict[str, list[float]]) -> Outputs:
    for name in ranges:
        if found and name not in found[0]:
            raise ValueError(f"the objects have no {name}; they have {', '.join(found[0])}")
    fits = [spot for spot in found if all(low <= spot[name] <= high for name, (low, high) in ranges.items())]
    return {"found": fits, "count": len(fits)}


@step(
    "brightest_region",
    "The square of an image with the highest mean.",
    {
        "image": image(counts=True),
        "pixel_m": number(
            "m", "pixel size of this image: the pixel_m output of the node that took it", min=1e-13
        ),
        "width_m": number("m", "width of the square", min=1e-12),
    },
    {
        "x_m": number("m", "centre, right of the middle"),
        "y_m": number("m", "centre, above the middle"),
        "x": number("", "centre, 0 left to 1 right"),
        "y": number("", "centre, 0 top to 1 bottom"),
        "mean": number("counts", "mean inside the square"),
    },
)
def brightest_region(image: np.ndarray, pixel_m: float, width_m: float) -> Outputs:
    a = pixels(image)
    side = int(np.clip(round(width_m / pixel_m), 1, min(a.shape)))
    means = ndimage.uniform_filter(a, side, mode="constant")
    half = side // 2
    inside = (
        means[half : a.shape[0] - half, half : a.shape[1] - half]
        if a.shape[0] > side
        else means[half : half + 1, half : half + 1]
    )
    row, column = np.array(np.unravel_index(int(np.argmax(inside)), inside.shape)) + half
    return {
        "x_m": float((column - (a.shape[1] - 1) / 2) * pixel_m),
        "y_m": float(((a.shape[0] - 1) / 2 - row) * pixel_m),
        "x": float((column + 0.5) / a.shape[1]),
        "y": float((row + 0.5) / a.shape[0]),
        "mean": float(means[row, column]),
    }


def squareness(points: np.ndarray) -> float:
    z = (points - points.mean(0)) @ np.array([1, 1j])
    return float(abs((z**4).mean()) / max((abs(z) ** 2).mean() ** 2, 1e-12))


def split_touching(body: np.ndarray, level: np.ndarray, cut: float) -> Iterator[Any]:
    for spot in measure.regionprops(measure.label(body, connectivity=1)):
        if spot.area >= 30 and spot.solidity < 0.95:
            mine = np.zeros(body.shape, bool)
            mine[tuple(spot.coords.T)] = True
            finer = 1 + 2 * (spot.area < 2000)
            shape = (
                ndimage.zoom(
                    np.where(ndimage.binary_dilation(mine), level, 0.0),
                    finer,
                    order=1,
                    grid_mode=True,
                    mode="nearest",
                )
                > cut
            )
            depth = ndimage.distance_transform_edt(np.pad(shape, 1))[1:-1, 1:-1]
            rise = max(0.4 * finer, 0.35 * float(depth.max()))
            domes = depth - morphology.reconstruction(np.maximum(depth - rise, 0), depth)
            marks = measure.label(domes > 1e-6)
            tall = ndimage.maximum(domes, marks, np.arange(marks.max() + 1)) > 0.99 * rise
            marks = measure.label(tall[marks] & (marks > 0))
            if marks.max() > 1:
                parts = segmentation.watershed(-depth, marks, mask=shape)[
                    finer // 2 :: finer, finer // 2 :: finer
                ]
                yield from measure.regionprops(np.where(mine, parts, 0))
                continue
        yield spot


def above_background(a: np.ndarray, smallest: float, largest: float) -> tuple[np.ndarray, float]:
    """How far each pixel is above the film round it, and the noise of the film. smallest and largest are in pixels."""
    smooth = ndimage.gaussian_filter(a, float(np.clip(0.12 * smallest, 0.6, 1.0)))
    calm = ndimage.gaussian_filter(a, 2.0)
    wider_than_particles = int(np.clip(round(1.6 * largest), 5, max(5, min(a.shape) // 3)))
    ground = ndimage.grey_opening(calm, size=wider_than_particles)
    over = smooth - ndimage.maximum_filter(ground, 7)
    film = calm > 0.5 * float(np.median(calm))
    middle = float(np.median(over[film]))
    noise = max(1.4826 * float(np.median(np.abs(over[film] - middle))), 1e-12)
    return over - middle, noise


def spot_size(points: np.ndarray, area: float, least_aspect: float) -> tuple[float, float, float]:
    """The size of a particle from its pixels, its width, and its length over its width. All lengths are in pixels.

    The size is the diameter of the ball with the volume of the particle. A long particle counts as a rod. The factors
    for a compact one depend on whether it looks like a cube or a ball, or is too small to tell."""
    spread_out = np.linalg.eigvalsh(np.cov(points.T, bias=True) + np.eye(2) / 12)
    aspect = math.sqrt(spread_out[1] / spread_out[0])
    width = math.sqrt(area / aspect)
    if aspect > 1.5:
        return (1.5 * width**3 * max(aspect, least_aspect)) ** (1 / 3), width, aspect
    factor = 1.18 if width < 8 else 1.24 if squareness(points) > 0.3 else 1.128
    return math.sqrt(area) * factor, width, aspect


@step(
    "size_particles",
    "Find particles on an uneven film with holes and give each the diameter of a sphere of the same volume. Touching particles are separated.",
    {
        "image": image(),
        "pixel_m": number(
            "m", "pixel size of this image: the pixel_m output of the node that took it", min=1e-13
        ),
        "smallest_m": number("m", "smallest diameter of interest", min=0),
        "largest_m": number("m", "largest diameter of interest", min=0),
        "tone": text("", default="bright", choices=list(Tone)),
        "strength": number("", "how many noise levels a particle must stand out", default=5.0, min=1, max=50),
        "least_aspect": number(
            "",
            "known smallest length over width of rods; a rod that leans looks shorter than it is",
            default=1.0,
            min=1,
            max=100,
        ),
    },
    {
        "found": items(
            "the particles from smallest_m to largest_m: x_m, y_m (from the centre, x right, y up), x, y (0 to 1 from the top left), size_m, "
            "length_m, width_m, aspect, strength, sum"
        ),
        "count": whole("", "number of particles in found"),
        "everything": items("every particle, also those outside the sizes of interest, with the same values"),
    },
)
def size_particles(
    image: np.ndarray,
    pixel_m: float,
    smallest_m: float,
    largest_m: float,
    tone: str,
    strength: float,
    least_aspect: float,
) -> Outputs:
    a = pixels(image) * (-1 if Tone(tone) is Tone.DARK else 1)
    over, noise = above_background(a - a.min(), smallest_m / pixel_m, largest_m / pixel_m)
    labels = measure.label(over > strength * noise, connectivity=1)
    found = []
    for n, box in enumerate(ndimage.find_objects(labels), 1):
        box = tuple(slice(max(side.start - 1, 0), side.stop + 1) for side in box)
        mine, level = labels[box] == n, over[box]
        if mine.sum() < 3:
            continue
        top = float(np.percentile(level[mine], 90))
        for spot in split_touching(mine & (level > 0.5 * top), level, 0.5 * top):
            if spot.area < 3:
                continue
            points = spot.coords.astype(float)
            size, width, aspect = spot_size(points, spot.area, least_aspect)
            row, column = points.mean(0) + [box[0].start, box[1].start]
            found.append(
                {
                    "x_m": float((column - (a.shape[1] - 1) / 2) * pixel_m),
                    "y_m": float(((a.shape[0] - 1) / 2 - row) * pixel_m),
                    "x": float((column + 0.5) / a.shape[1]),
                    "y": float((row + 0.5) / a.shape[0]),
                    "size_m": float(size * pixel_m),
                    "length_m": float(width * aspect * pixel_m),
                    "width_m": float(width * pixel_m),
                    "aspect": float(aspect),
                    "strength": float(top / noise),
                    "sum": float(level[tuple(spot.coords.T)].sum()),
                }
            )
    fits = [one for one in found if smallest_m <= one["size_m"] <= largest_m]
    return {"found": fits, "count": len(fits), "everything": found}


def best_match(
    a: np.ndarray, b: np.ndarray, expected: tuple[float, float], reach: float, least: float
) -> tuple[int, int] | None:
    """The shift, in whole pixels down and right, at which the shared parts of a and b correlate best.

    Only shifts within reach of the expected one count, and those that share at least the part least of a tile."""
    size = [2 * n for n in a.shape]
    one = np.fft.rfft2(np.ones(a.shape), size)
    fa, fb = np.fft.rfft2(a, size), np.fft.rfft2(b, size)

    def over(f: np.ndarray, g: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(f * np.conj(g), size)

    count = np.maximum(np.round(over(one, one)), 1)
    sum_a, sum_b = over(fa, one), over(one, fb)
    spread_a = np.maximum(over(np.fft.rfft2(a * a, size), one) - sum_a**2 / count, 0)
    spread_b = np.maximum(over(one, np.fft.rfft2(b * b, size)) - sum_b**2 / count, 0)
    alike = (over(fa, fb) - sum_a * sum_b / count) / np.maximum(
        np.sqrt(spread_a * spread_b), 1e-9 * float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-30
    )
    down, right = (np.fft.fftfreq(n, 1 / n) for n in size)
    near = np.hypot(down[:, None] - expected[0], right[None, :] - expected[1]) <= reach
    score = np.where(near & (count >= least * a.size), alike * np.sqrt(count), -np.inf)
    row, column = np.unravel_index(int(np.argmax(score)), score.shape)
    return (int(down[row]), int(right[column])) if np.isfinite(score[row, column]) else None


def coarseness(a: np.ndarray) -> int:
    """How many pixels become one for a first, quick match of tiles."""
    return max(1, round(max(a.shape) / 256))


def shrink(a: np.ndarray, coarse: int) -> np.ndarray:
    """The tile with fewer pixels and an even background."""
    a = ndimage.uniform_filter(a, coarse)[coarse // 2 :: coarse, coarse // 2 :: coarse]
    return a - ndimage.gaussian_filter(a, 12)


def match_tile(
    a: np.ndarray, b: np.ndarray, expected: tuple[float, float], reach: float
) -> tuple[float, float, float, int] | None:
    """How far tile b lies down and to the right of tile a, how well their shared part agrees, and its size in pixels.

    A coarse match comes first, then a fine one of the shared part. None means that they do not match."""
    if a.shape != b.shape:
        raise ValueError("every tile needs the same size")
    coarse, (height, width) = coarseness(b), b.shape
    small = shrink(b, coarse)
    down, right = expected
    match = best_match(
        shrink(a, coarse), small, (down / coarse, right / coarse), reach * max(small.shape), 0.05
    )
    if match is None:
        return None
    down, right = match[0] * coarse, match[1] * coarse
    part_a = a[max(down, 0) : height + min(down, 0), max(right, 0) : width + min(right, 0)]
    part_b = b[max(-down, 0) : height + min(-down, 0), max(-right, 0) : width + min(-right, 0)]
    if min(part_a.shape) >= 32:
        fine = image_shift(part_b, part_a, 1.0)
        if abs(fine["x_px"]) < 3 * coarse and abs(fine["y_px"]) < 3 * coarse:
            down, right = down - fine["y_px"], right + fine["x_px"]
    alike = np.corrcoef(shrink(part_a, coarse).ravel(), shrink(part_b, coarse).ravel())[0, 1]
    agree = float(np.nan_to_num(alike))
    return (down, right, agree, part_a.size) if agree > 0.3 else None


@step(
    "place_tile",
    "Find where a new tile lies from what it shares with the tiles before it. Stage readings are often wrong by more than a pixel.",
    {
        "image": image("the new tile"),
        "before": items("the tiles taken before, objects with image, from a collecting node"),
        "places": items(
            "where those tiles are, objects with x_m, y_m and quality, in the same order; tiles with quality 0 are not used"
        ),
        "pixel_m": number(
            "m", "pixel size of this image: the pixel_m output of the node that took it", min=1e-13
        ),
        "x_m": number("m", "where the new tile should be"),
        "y_m": number("m", "where the new tile should be"),
        "turn": items(
            "2 by 2; image offset times this is the offset along the stage axes",
            default=[[1.0, 0.0], [0.0, 1.0]],
        ),
        "reach": number(
            "",
            "largest distance from the expected place, as part of the tile width",
            default=0.45,
            min=0.01,
            max=1.0,
        ),
    },
    {
        "x_m": number("m", "where it is"),
        "y_m": number("m", "where it is"),
        "quality": number(
            "",
            "how well the shared parts agree, 0 to 1; 1 for the first tile, 0 when nothing matched and the expected place is given",
        ),
    },
)
def place_tile(
    image: np.ndarray,
    before: list[dict],
    places: list[dict],
    pixel_m: float,
    x_m: float,
    y_m: float,
    turn: list[list[float]],
    reach: float,
) -> Outputs:
    b, turn, guess = pixels(image), np.asarray(turn, float), np.array([x_m, y_m], float)
    if not places:
        return {"x_m": float(x_m), "y_m": float(y_m), "quality": 1.0}
    height, width = b.shape
    near = []  # the tiles that may share something with this one: how much, which, and its expected offset
    for i, place in enumerate(places):
        x, y = np.linalg.solve(turn, guess - [place["x_m"], place["y_m"]]) / pixel_m
        shared = max(0.0, 1 - abs(x) / width) * max(0.0, 1 - abs(y) / height)
        if place["quality"] > 0 and abs(x) < 1.1 * width and abs(y) < 1.1 * height:
            near.append((shared, i, -y, x))
    spots, weights, agreement = [], [], []
    for _, i, down, right in sorted(near, reverse=True)[:3]:
        found = match_tile(pixels(before[i]["image"]), b, (down, right), reach)
        if found is None:
            continue
        down, right, agree, shared_pixels = found
        offset = turn @ [right * pixel_m, -down * pixel_m]
        spots.append(np.array([places[i]["x_m"], places[i]["y_m"]]) + offset)
        weights.append(agree * shared_pixels)
        agreement.append(agree)
    if not spots:
        return {"x_m": float(x_m), "y_m": float(y_m), "quality": 0.0}
    middle = spots[int(np.argmax(weights))]
    close = 4 * coarseness(b) * pixel_m
    agreeing = [i for i, spot in enumerate(spots) if math.dist(spot, middle) < close]
    x, y = np.average([spots[i] for i in agreeing], axis=0, weights=[weights[i] for i in agreeing])
    return {"x_m": float(x), "y_m": float(y), "quality": max(agreement[i] for i in agreeing)}


@step(
    "next_tile",
    "Say where the next tile of a map should be. After a tile that matched nothing it first asks for a bridging tile halfway back.",
    {
        "points": items("tile centres from grid", "m"),
        "before": items("what this node gave before, from its own .all", default=[]),
        "places": items("where those tiles were found, objects with x_m, y_m and quality", default=[]),
    },
    {
        "x_m": number("m", "target"),
        "y_m": number("m", "target"),
        "goal": whole("", "which point this is for, from 0"),
        "bridge": {"type": "boolean", "unit": "", "doc": "true for a bridging tile"},
    },
)
def next_tile(points: list[list[float]], before: list[dict], places: list[dict]) -> Outputs:
    if not before:
        return {"x_m": points[0][0], "y_m": points[0][1], "goal": 0, "bridge": False}
    last, goal = before[-1], before[-1]["goal"]
    lost = places[-1]["quality"] == 0
    if last["bridge"]:
        return {"x_m": points[goal][0], "y_m": points[goal][1], "goal": goal, "bridge": False}
    tried = any(tile["bridge"] and tile["goal"] == goal for tile in before)
    if lost and not tried:
        good = next(place for place in reversed(places) if place["quality"] > 0)
        return {
            "x_m": (good["x_m"] + points[goal][0]) / 2,
            "y_m": (good["y_m"] + points[goal][1]) / 2,
            "goal": goal,
            "bridge": True,
        }
    goal = min(goal + 1, len(points) - 1)
    return {"x_m": points[goal][0], "y_m": points[goal][1], "goal": goal, "bridge": False}


@step(
    "valley",
    "Find the middle of a symmetric dip, such as contrast against defocus, by fitting all samples at once. It stands more noise than turning_point.",
    {"x": items("settings that were tried"), "y": items("what was measured at each, above 0")},
    {
        "x": number("", "middle of the dip, at most the end of the sweep"),
        "centred": {
            "type": "boolean",
            "unit": "",
            "doc": "true when the dip is near the middle of the sweep; false means sweep again around x",
        },
        "depth": number(
            "",
            "rise from the dip to the ends of the sweep, in noise levels of the fit; under about 5 is doubtful",
        ),
    },
)
def valley(x: list[float], y: list[float]) -> Outputs:
    if len(x) != len(y) or len(x) < 5:
        raise ValueError("x and y need the same length, 5 or more")
    xs, ys = np.asarray(x, float), np.asarray(y, float) ** 2
    middle, half = (xs.max() + xs.min()) / 2, (xs.max() - xs.min()) / 2
    if half <= 0:
        raise ValueError("the settings must differ")
    u = (xs - middle) / half
    weights = np.ones(len(u))
    for _ in range(5):
        bend, slope, ground = np.polyfit(u, ys, 2, w=np.sqrt(weights))
        miss = np.abs(ys - np.polyval([bend, slope, ground], u))
        usual = max(1.4826 * float(np.median(miss)), 1e-12 * float(ys.max()))
        weights = 1 / np.maximum(1, miss / (2 * usual))
    best = -slope / (2 * bend) if bend > 0 else float(u[int(np.argmin(ys))])
    best = float(np.clip(best, -1, 1))
    return {
        "x": float(middle + half * best),
        "centred": bool(bend > 0 and abs(best) < 0.2),
        "depth": float(max(bend, 0) / usual),
    }


@step(
    "pick",
    "Take the object with the largest or smallest value out of a list. Stops when the list is empty.",
    {
        "rows": items("objects, such as {sizes.found} or {score.all}"),
        "name": text("the value to compare"),
        "kind": text("", default="highest", choices=list(Extreme)),
    },
    {
        "best": {"type": "object", "unit": "", "doc": "the chosen object"},
        "index": whole("", "its place in the list, from 0"),
        "value": number("", "its value"),
    },
)
def pick(rows: list[dict], name: str, kind: str) -> Outputs:
    if not rows:
        raise ValueError("there is nothing to choose from")
    if name not in rows[0]:
        raise ValueError(f"the objects have no {name}; they have {', '.join(rows[0])}")
    index = (max if Extreme(kind) is Extreme.HIGHEST else min)(range(len(rows)), key=lambda i: rows[i][name])
    return {"best": dict(rows[index]), "index": index, "value": float(rows[index][name])}


@step(
    "sort",
    "Put the objects of a list in order of one value, the largest first, and keep the first few.",
    {
        "rows": items("objects, such as {sizes.found}"),
        "name": text("the value to order by"),
        "most": whole("", "how many to keep", default=1000, min=1, max=100000),
    },
    {"rows": items("the objects in order"), "count": whole("", "how many there are")},
)
def sort(rows: list[dict], name: str, most: int) -> Outputs:
    if rows and name not in rows[0]:
        raise ValueError(f"the objects have no {name}; they have {', '.join(rows[0])}")
    kept = sorted(rows, key=lambda row: -row[name])[:most]
    return {"rows": kept, "count": len(kept)}


x_ray_lines = {
    "C K": 277,
    "N K": 392,
    "O K": 525,
    "F K": 677,
    "Na K": 1041,
    "Mg K": 1254,
    "Al K": 1487,
    "Si K": 1740,
    "P K": 2013,
    "S K": 2307,
    "Cl K": 2622,
    "K K": 3313,
    "Ca K": 3691,
    "Ti K": 4509,
    "V K": 4950,
    "Cr K": 5412,
    "Mn K": 5895,
    "Fe K": 6399,
    "Co K": 6925,
    "Ni K": 7472,
    "Cu K": 8041,
    "Zn K": 8631,
    "Ga K": 9243,
    "Ge K": 9876,
    "As K": 10532,
    "Se K": 11208,
    "Sr K": 14142,
    "Zr K": 15747,
    "Mo K": 17443,
    "Cu L": 930,
    "Zn L": 1012,
    "Sr L": 1807,
    "Zr L": 2042,
    "Mo L": 2293,
    "Ru L": 2559,
    "Pd L": 2839,
    "Ag L": 2984,
    "Sn L": 3444,
    "Ba L": 4466,
    "La L": 4651,
    "Ce L": 4839,
    "W L": 8398,
    "W M": 1775,
    "Pt L": 9442,
    "Pt M": 2051,
    "Au L": 9713,
    "Au M": 2123,
    "Pb L": 10551,
    "Pb M": 2346,
}


@step(
    "line_counts",
    "Counts of the main x-ray lines in a spectrum above the background beside them. Lines closer than about 100 eV cannot be told apart.",
    {
        "counts": {"type": "array", "unit": "counts", "doc": "spectrum"},
        "channel_ev": number("eV", "width of one channel", min=1e-6),
        "offset_ev": number("eV", "energy of channel 0", default=0.0),
        "window_ev": number("eV", "width of the window on each line", default=140.0, min=20, max=1000),
        "sigmas": number("", "how far above the noise a line must be", default=4.0, min=1, max=50),
    },
    {
        "lines": items(
            "line, energy_ev, counts and sigmas, strongest first; only lines that are clearly there"
        ),
        "elements": items("elements of those lines, strongest first"),
        "table": {"type": "object", "unit": "counts", "doc": "net counts of every line that was looked for"},
        "total": number("counts", "all counts"),
    },
)
def line_counts(
    counts: np.ndarray, channel_ev: float, offset_ev: float, window_ev: float, sigmas: float
) -> Outputs:
    a = np.clip(np.asarray(counts, float).ravel(), 0, None)
    energy = offset_ev + (np.arange(a.size) + 0.5) * channel_ev
    lines, table = [], {}
    for name, centre in x_ray_lines.items():
        inside = np.abs(energy - centre) <= window_ev / 2
        beside = (np.abs(energy - centre) > window_ev * 0.75) & (np.abs(energy - centre) <= window_ev * 1.25)
        if (
            centre + 1.25 * window_ev > energy[-1]
            or centre - 1.25 * window_ev < max(energy[0], 0)
            or not inside.any()
            or not beside.any()
        ):
            continue
        ground = float(a[beside].mean()) * int(inside.sum())
        gross = float(a[inside].sum())
        net, noise = gross - ground, math.sqrt(max(gross + ground * inside.sum() / beside.sum(), 1.0))
        table[name] = net
        local = a[np.abs(energy - centre) <= window_ev]
        top = float(
            energy[np.abs(energy - centre) <= window_ev][
                int(np.argmax(ndimage.gaussian_filter1d(local, max(1.0, 30 / channel_ev))))
            ]
        )
        if net > sigmas * noise and abs(top - centre) <= 0.3 * window_ev:
            lines.append({"line": name, "energy_ev": float(centre), "counts": net, "sigmas": net / noise})
    lines.sort(key=lambda line: -line["counts"])
    return {
        "lines": lines,
        "elements": list(dict.fromkeys(line["line"].split()[0] for line in lines)),
        "table": table,
        "total": float(a.sum()),
    }


def view_features(a: np.ndarray, camera: bool) -> np.ndarray:
    """The detail two kinds of image share: edges in a TEM camera image, bright mass in a STEM scan."""
    high = a - ndimage.gaussian_filter(a, 5 if camera else 12)
    return ndimage.gaussian_filter(np.abs(high), 1.5) if camera else np.maximum(high, 0)


def view_search(
    source: np.ndarray, target: np.ndarray, source_m: float, target_m: float, n: int, angles: Any
) -> tuple[float, float, list[float]]:
    pitch = max(source_m * len(source), target_m * len(target) / 2) / n

    def sample(a: np.ndarray, pixel: float, size: int) -> np.ndarray:
        scale = pitch / pixel
        v = ndimage.gaussian_filter(a, 0.4 * scale)
        v = ndimage.affine_transform(
            v, np.eye(2) * scale, (len(v) - 1 - (size - 1) * scale) / 2, output_shape=(size, size), order=1
        )
        v = np.clip((v - np.median(v)) / max(v.std(), 1e-12), -2, 3)
        return v - v.mean()

    x, y = sample(source, source_m, n), sample(target, target_m, 2 * n)
    spectrum = np.fft.rfft2(y)
    best: tuple[float, float, list[float]] | None = None
    for angle in angles:
        u = ndimage.rotate(x, angle, reshape=False, order=1)
        cross = spectrum * np.fft.rfft2(u, s=y.shape).conj()
        cross /= np.sqrt(np.maximum(np.abs(cross), 1e-12))
        c = np.fft.irfft2(cross, s=y.shape)
        row, col = np.unravel_index(c.argmax(), c.shape)
        quality = float((c.max() - c.mean()) / max(c.std(), 1e-12))
        if best is None or quality > best[0]:
            best = quality, float(angle), [(n / 2 - col) * pitch, (row - n / 2) * pitch]
    assert best is not None
    return best


@step(
    "view_offset",
    "Where a STEM scan lies against a TEM camera image of the same place, which may be turned and of another size. "
    "TEM and STEM images of one place are seldom centred alike, so use it to put what a scan finds in the frame of "
    "the camera image.",
    {
        "camera": image("TEM camera image"),
        "camera_pixel_m": number("m", "pixel size of the camera image", min=1e-13),
        "scan": image("STEM scan that covers the camera image"),
        "scan_pixel_m": number("m", "pixel size of the scan", min=1e-13),
        "trust": number("", "the least quality to accept; below it the step fails", default=10.0, min=0),
    },
    {
        "x_m": number("m", "centre of the scan to the right of the centre of the camera image"),
        "y_m": number("m", "centre of the scan above the centre of the camera image"),
        "angle_deg": number("deg", "turn of the camera image against the scan"),
        "quality": number("", "height of the match above the noise"),
    },
)
def view_offset(
    camera: np.ndarray, camera_pixel_m: float, scan: np.ndarray, scan_pixel_m: float, trust: float
) -> Outputs:
    a, b = pixels(camera), pixels(scan)
    if any(v.ndim != 2 or v.shape[0] != v.shape[1] for v in (a, b)):
        raise ValueError("both images must be square")
    source, target = view_features(a, True), view_features(b, False)
    _, angle, _ = view_search(source, target, camera_pixel_m, scan_pixel_m, 128, range(-180, 180, 3))
    _, angle, _ = view_search(
        source, target, camera_pixel_m, scan_pixel_m, 256, angle + np.arange(-2, 2.01, 0.5)
    )
    quality, angle, shift = view_search(
        source, target, camera_pixel_m, scan_pixel_m, 512, angle + np.arange(-0.5, 0.51, 0.25)
    )
    if not math.isfinite(quality) or quality < trust:
        raise ValueError(
            f"the images do not match well (quality {quality:.1f}); check the lighting and the overlap"
        )
    if max(map(abs, shift)) >= scan_pixel_m * len(b) / 2:
        raise ValueError("the camera image lies outside the scan; take a larger scan")
    return {"x_m": float(shift[0]), "y_m": float(shift[1]), "angle_deg": angle, "quality": quality}
