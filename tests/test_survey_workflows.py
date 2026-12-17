import json
import os
import time

import numpy as np
import pytest
from conftest import workbench
from scipy import ndimage

from workflow_server.core.scope import Scope, connect
from workflow_server.core.steps import steps

names = [
    "calibrate_stage",
    "find_particles",
    "focus_sweep",
    "map_region",
    "particle_spectra",
    "raster_count",
    "raster_count_tiled",
    "spectrum_at_best_region",
    "spectrum_at_point",
    "spectrum_on_feature",
]


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    book = workbench(tmp_path_factory.mktemp("survey") / "library.db")
    yield book
    book.close()


class WanderingScope(Scope):
    kind = "bench"
    angle = 0.3

    def __init__(self, spots, scales=(0.84,)):
        super().__init__()
        self.spots, self.scales, self.moves = spots, scales, 0
        self.read_at, self.true = np.zeros(2), np.zeros(2)
        self.state = {
            "optics.fov": {"fov_m": 1e-6},
            "beam.blank": {"blanked": True},
            "beam.place": {"x": 0.5, "y": 0.5},
        }
        self.beams = []

    def available(self):
        return {"stage.move", "acquire.scan", "acquire.spectrum", *self.state}

    def _do(self, role, args):
        if role == "stage.move":
            wanted = np.array(
                [old if new is None else new for old, new in zip(self.read_at, (args["x_m"], args["y_m"]))]
            )
            self.true = self.true + (wanted - self.read_at) * self.scales[self.moves % len(self.scales)]
            self.read_at, self.moves = wanted, self.moves + 1
        elif role == "acquire.scan":
            return self.scan(args["size"], args["fov_m"] or self.state["optics.fov"]["fov_m"])
        elif role == "acquire.spectrum":
            self.beams.append(
                (
                    self.state["beam.place"]["x"],
                    self.state["beam.place"]["y"],
                    self.state["beam.blank"]["blanked"],
                )
            )
            counts = np.random.default_rng(0).poisson(20.0, 1500).astype(float)
            energy = (np.arange(1500) + 0.5) * 10
            return {
                "counts": counts + 400 * np.exp(-(((energy - 8631) / 60) ** 2) / 2),
                "channel_ev": 10.0,
                "offset_ev": 0.0,
                "key": "spectrum",
            }
        elif role in self.state:
            self.state[role].update(args)
        return {}

    def scan(self, size, fov):
        if self.state["beam.blank"]["blanked"]:
            return {"image": np.zeros((size, size)), "pixel_m": fov / size, "key": "dark"}
        pixel = fov / size
        c, s = np.cos(self.angle), np.sin(self.angle)
        across = (self.spots[:, :2] - self.true) @ np.array([[c, -s], [s, c]])
        image = np.random.default_rng(self.moves).normal(1000, 40, (size, size))
        yy, xx = np.mgrid[:size, :size]
        for (x, y), width in zip(across, self.spots[:, 2]):
            column, row, r = x / pixel + (size - 1) / 2, (size - 1) / 2 - y / pixel, width / 2 / pixel
            if -r < column < size + r and -r < row < size + r:
                image[(yy - row) ** 2 + (xx - column) ** 2 <= r * r] = 3000
        return {"image": image, "pixel_m": pixel, "key": "scan"}

    def _get(self, role):
        if role == "stage.move":
            return {"x_m": self.read_at[0], "y_m": self.read_at[1], "z_m": 0.0, "a_rad": 0.0, "b_rad": 0.0}
        return dict(self.state[role])


def scattered(count, half, seed=3, apart=8e-8):
    rng, spots = np.random.default_rng(seed), []
    while len(spots) < count:
        x, y = rng.uniform(-half, half, 2)
        if all(np.hypot(x - a, y - b) > apart for a, b, _ in spots):
            spots.append((x, y, rng.uniform(2e-8, 4e-8)))
    return np.array(spots)


@pytest.mark.parametrize("name", names)
def test_the_workflow_is_sound_and_has_a_guide(shipped, name):
    assert shipped.workflow(name).problems() == []
    guide = shipped.latest(name)["guide"]
    assert all(
        heading in guide for heading in ("## When to use", "## Settings", "## Pitfalls", "## Verification")
    )


def test_particles_get_the_size_of_a_sphere_with_the_same_volume():
    image = np.random.default_rng(0).normal(1000, 30, (400, 400))
    yy, xx = np.mgrid[:400, :400]
    image[(yy - 80) ** 2 + (xx - 80) ** 2 <= 15**2] = 4000
    u, v = (xx - 250) * 0.8 + (yy - 90) * 0.6, -(xx - 250) * 0.6 + (yy - 90) * 0.8
    image[(abs(u) <= 12) & (abs(v) <= 12)] = 4000
    u, v = (xx - 120) * 0.9 + (yy - 250) * 0.436, -(xx - 120) * 0.436 + (yy - 250) * 0.9
    image[(abs(u) <= 40) & (abs(v) <= 6)] = 4000
    for column in (280, 298):
        image[(yy - 260) ** 2 + (xx - column) ** 2 <= 10**2] = 4000
    image[340:, 200:] = 100
    found = steps["size_particles"].run(
        {
            "image": image,
            "pixel_m": 1e-9,
            "smallest_m": 1.5e-8,
            "largest_m": 4.5e-8,
            "tone": "bright",
            "strength": 5.0,
            "least_aspect": 1.0,
        }
    )["found"]
    seen = {(round(199.5 + f["x_m"] * 1e9), round(199.5 - f["y_m"] * 1e9)): f for f in found}

    def at(x, y):
        return next(f for (a, b), f in seen.items() if abs(a - x) <= 1 and abs(b - y) <= 1)

    assert len(found) == 5
    assert at(80, 80)["size_m"] == pytest.approx(30e-9, rel=0.05)
    assert at(250, 90)["size_m"] == pytest.approx(1.24 * 25e-9, rel=0.05)
    rod = at(120, 250)
    assert rod["aspect"] == pytest.approx(80 / 12.5, rel=0.12) and rod["size_m"] == pytest.approx(
        (1.5 * 12.5**2 * 80) ** (1 / 3) * 1e-9, rel=0.06
    )
    assert at(280, 260)["size_m"] == pytest.approx(20e-9, rel=0.1) and at(298, 260)


def test_a_map_is_placed_from_its_images_and_not_from_the_stage(shipped):
    scope = WanderingScope(scattered(500, 2.6e-6), scales=(0.84, 0.95, 0.7, 1.1))
    true = []
    record = shipped.workflow("map_region").run(
        scope,
        {"width_m": 2.5e-6, "height_m": 2.5e-6, "fov_m": 1.2e-6, "size": 512},
        on_event=lambda entry: true.append(scope.true.copy()) if entry["node"] == "scan" else None,
    )
    assert record["status"] == "done", record["error"]
    tiles = record["outputs"]["tiles"]
    places = np.array([[tile["x_m"], tile["y_m"]] for tile in tiles])
    off = (places - places[0]) - (np.array(true) - true[0])
    placed = np.array([tile["quality"] > 0 for tile in tiles])
    assert record["outputs"]["missed"] <= 1 and placed.sum() >= 9
    assert np.abs(off[placed]).max() < 2e-8
    stage = np.array([[tile["stage_x_m"], tile["stage_y_m"]] for tile in tiles])
    assert np.abs((stage - stage[0]) - (np.array(true) - true[0])).max() > 1e-7
    assert scope.read_at == pytest.approx([0, 0], abs=1e-12) and scope.state["beam.blank"]["blanked"]


def test_a_count_over_several_tiles_counts_each_particle_once(shipped):
    spots = scattered(400, 2.2e-6)
    scope = WanderingScope(spots, scales=(1.0,))
    scope.angle = 0.0
    record = shipped.workflow("raster_count_tiled").run(
        scope,
        {
            "x_m": 0.0,
            "y_m": 0.0,
            "width_m": 2.5e-6,
            "height_m": 2.5e-6,
            "fov_m": 1.2e-6,
            "size": 512,
            "smallest_m": 1e-8,
            "largest_m": 6e-8,
        },
    )
    assert record["status"] == "done", record["error"]
    inside = int((np.abs(spots[:, :2]) <= 1.25e-6).all(1).sum())
    assert record["outputs"]["tiles"] >= 9 and abs(record["outputs"]["count"] - inside) <= 2


def test_a_pixel_that_is_too_large_is_refused_before_anything_moves(shipped):
    scope = WanderingScope(scattered(5, 1e-6))
    record = shipped.workflow("find_particles").run(
        scope, {"smallest_m": 1e-9, "largest_m": 5e-9, "size": 512}
    )
    assert record["status"] == "failed" and "one pixel would be too large" in record["error"]
    assert {
        call["how"] for call in scope.calls if call["role"] != "optics.fov" and call["role"] != "beam.blank"
    } <= {"read"}


def test_the_beam_is_parked_on_each_particle_and_unblanked(shipped):
    scope = WanderingScope(np.array([[2e-7, 1e-7, 6e-8], [-2e-7, -3e-7, 3e-8]]))
    scope.angle = 0.0
    record = shipped.workflow("particle_spectra").run(scope, {"fov_m": 1e-6, "size": 512})
    assert record["status"] == "done", record["error"]
    assert scope.beams == [
        (pytest.approx(0.7, abs=3e-3), pytest.approx(0.4, abs=3e-3), False),
        (pytest.approx(0.3, abs=3e-3), pytest.approx(0.8, abs=3e-3), False),
    ]
    assert [particle["elements"] for particle in record["outputs"]["particles"]] == [["Zn"], ["Zn"]]
    assert scope.state["beam.blank"]["blanked"] and scope.state["beam.place"] == {"x": 0.5, "y": 0.5}


def test_an_empty_field_stops_before_the_beam_is_parked(shipped):
    scope = WanderingScope(np.array([[5e-5, 5e-5, 3e-8]]))
    record = shipped.workflow("spectrum_on_feature").run(scope, {"fov_m": 1e-6, "size": 512})
    assert record["status"] == "failed" and "nothing to choose from" in record["error"] and scope.beams == []


@pytest.fixture(scope="module")
def twin():
    address = os.environ.get("WORKFLOW_SERVER_TWIN")
    if not address:
        pytest.skip("set WORKFLOW_SERVER_TWIN to the host:port of a running twin")
    scope = connect(address)

    def load(sample, x, y):
        microscope = scope.m
        configuration = microscope.service.autoscript.server.configuration
        configuration.get_value("twin.holder=in")
        deadline = time.monotonic() + 180
        while microscope.vacuum.state != "Ready" and time.monotonic() < deadline:
            time.sleep(1)
        configuration.get_value(sample)
        microscope.vacuum.column_valves.open()
        scope.act("stage.move", x_m=x, y_m=y, z_m=0.0, a_rad=0.0)
        return scope, configuration

    yield load
    scope.close()


@pytest.mark.twin
def test_twin_calibration_and_map(shipped, twin):
    scope, configuration = twin("twin.msample=Au_on_holey_carbon", 1e-6, 5e-7)
    learned = shipped.workflow("calibrate_stage").run(scope)
    assert learned["status"] == "done", learned["error"]
    assert learned["outputs"]["quality"] > 10 and 0.4 < learned["outputs"]["scale"] < 1.4
    true = []
    record = shipped.workflow("map_region").run(
        scope,
        {"width_m": 4e-6, "height_m": 2e-6, "fov_m": 2e-6, "size": 1024},
        on_event=lambda entry: (
            true.append(json.loads(configuration.get_value("twin.mtruth"))["last"]["centre_nm"])
            if entry["node"] == "scan"
            else None
        ),
    )
    assert record["status"] == "done", record["error"]
    places = np.array([[tile["x_m"], tile["y_m"]] for tile in record["outputs"]["tiles"]]) * 1e9
    placed = [tile["quality"] > 0 for tile in record["outputs"]["tiles"]]
    assert sum(placed) >= len(placed) - 1 >= 1
    assert np.abs((places - places[0]) - (np.array(true) - true[0]))[placed].max() < 10


@pytest.mark.twin
def test_twin_gold_lines_come_from_the_particles(shipped, twin):
    scope, _ = twin("twin.sample=default", 1.2e-6, 5e-7)
    field = {"fov_m": 2e-7, "smallest_m": 5e-9, "largest_m": 3e-8, "exposure_s": 5.0}
    scope.act("beam.blank", blanked=False)
    for x in np.arange(1.2e-6, 4.8e-6, 4e-7):
        scope.act("stage.move", x_m=float(x), y_m=5e-7, z_m=0.0, a_rad=0.0)
        view = scope.act("acquire.scan", size=1024, dwell_s=2e-6, fov_m=2e-7)
        if (
            steps["size_particles"].run(
                {
                    "image": view["image"],
                    "pixel_m": view["pixel_m"],
                    "smallest_m": 5e-9,
                    "largest_m": 3e-8,
                    "tone": "bright",
                    "strength": 5.0,
                    "least_aspect": 1.0,
                }
            )["count"]
            >= 20
        ):
            break
    else:
        pytest.fail("no field with particles was found")
    one = shipped.workflow("spectrum_on_feature").run(scope, field)
    many = shipped.workflow("particle_spectra").run(scope, {**field, "most": 4})
    assert one["status"] == many["status"] == "done", one["error"] + many["error"]
    scope.act("beam.blank", blanked=False)
    image = scope.act("acquire.scan", size=1024, dwell_s=2e-6, fov_m=2e-7)["image"].astype(float)
    level = ndimage.uniform_filter(image, 61)[100:-100, 100:-100]
    row, column = np.unravel_index(int(np.argmin(level)), level.shape)
    scope.act("beam.place", x=(column + 100.5) / 1024, y=(row + 100.5) / 1024)
    bare = scope.act("acquire.spectrum", exposure_s=5.0)
    off = steps["line_counts"].run(
        {
            "counts": bare["counts"],
            "channel_ev": bare["channel_ev"],
            "offset_ev": bare["offset_ev"],
            "window_ev": 140.0,
            "sigmas": 4.0,
        }
    )
    on = [one["outputs"], *many["outputs"]["particles"]]
    assert len(on) == 5 and all("Au" in spectrum["elements"] for spectrum in on)
    assert min(spectrum["table"]["Au M"] for spectrum in on) > 20 * max(abs(off["table"]["Au M"]), 10)
    assert "Au" not in off["elements"] and "C" in off["elements"]
    scope.finish()


def test_the_folders_sort_the_workflows_and_limit_nothing(shipped):
    from workflow_server.library.library import shipped as folder

    files = list(folder.rglob("*.json"))
    assert {file.parent.name for file in files} == {"tem", "stem", "shared"} and len(
        {file.stem for file in files}
    ) == len(files)
    shipped.create(
        {
            "name": "both",
            "description": "Use a workflow of each folder.",
            "nodes": {
                "focus": {"workflow": "tem_autofocus"},
                "count": {
                    "workflow": "raster_count",
                    "with": {"x_m": 0.0, "y_m": 0.0, "width_m": 2e-6, "height_m": 2e-6},
                },
            },
            "edges": [["start", "focus"], ["focus", "count"], ["count", "end"]],
        }
    )
    assert shipped.workflow("both").problems() == []
    shipped.delete("both")


def test_relative_particle_centres_follow_rotated_overlapping_scans(shipped):
    scope = WanderingScope(scattered(75, 0.85e-6), scales=(0.68, 0.91))
    scope.read_at = np.array([2e-6, -3e-6])
    anchor = scope.read_at.copy()  # deliberately unrelated to the physical origin
    c, s = np.cos(scope.angle), np.sin(scope.angle)
    options = dict(smallest_m=15e-9, largest_m=60e-9, half_m=0.91e-6, size=512, turn=[[c, -s], [s, c]])
    wf = shipped.workflow("find_particles")
    for axis, expected in [(None, None), ("x_m", 0.68), ("y_m", 0.91)]:
        if axis:
            scope.act("stage.move", **{axis: scope.read("stage.move")[axis] + 200e-9})
        record = wf.run(scope, options)
        assert record["status"] == "done", record["error"]
        out = record["outputs"]
        assert out["centre_m"] == pytest.approx(anchor + scope.true, abs=2e-9)
        assert out["offset_m"] == pytest.approx(anchor + scope.true - scope.read_at, abs=2e-9)
        if expected is None:
            assert out["factor"] is None and out["quality"] is None
        else:
            assert out["factor"] == pytest.approx(expected, abs=0.01)
            assert out["quality"] >= 10
        assert out["count"] > 25
        for particle in out["found"]:
            xy = [particle["stage_x_m"], particle["stage_y_m"]]
            assert np.min(np.linalg.norm(scope.spots[:, :2] + anchor - xy, axis=1)) < 5e-9
        options["reference"] = out["reference"]


def test_motion_rejects_changed_pitch_or_bad_overlap():
    from workflow_server.core.particle_survey import movement_factor

    rng = np.random.default_rng(92)
    a = dict(stage_m=[0, 0], image=rng.normal(size=(256, 256)), pixel_m=1e-9)
    b = dict(a, image=rng.normal(size=(256, 256)), stage_m=[30e-9, 0])
    with pytest.raises(ValueError, match="same pixel size"):
        movement_factor(a, dict(b, pixel_m=2e-9))
    with pytest.raises(ValueError, match="do not match"):
        movement_factor(a, b)
    with pytest.raises(ValueError, match="without scale"):
        movement_factor(a, b, [[2, 0], [0, 2]])


def test_registration_refuses_rotated_scan_and_drops_private_metadata():
    from types import SimpleNamespace

    from workflow_server.core.particle_scope import scan_metadata
    from workflow_server.core.particle_survey import movement_factor

    settings = SimpleNamespace(scan_rotation=0.0, dwell_time=2e-6, frame_time=8.4)
    result = SimpleNamespace(pixel_size=SimpleNamespace(x=3e-9, y=3e-9), detector="HAADF")
    md = scan_metadata(SimpleNamespace(binary_result=result, scan_settings=settings, private_truth="secret"))
    assert md == dict(detector="HAADF", rotation_rad=0.0, dwell_s=2e-6, frame_s=8.4)
    a = dict(stage_m=[0, 0], image=np.ones((32, 32)), pixel_m=3e-9, metadata=md)
    with pytest.raises(ValueError, match="rotation_rad"):
        movement_factor(a, dict(a, metadata=dict(md, rotation_rad=0.3)))


def test_tem_survey_recovers_rotation_and_centre():
    from scipy import ndimage

    from workflow_server.core.particle_survey import align_survey

    rng = np.random.default_rng(76)
    scan = np.zeros((512, 512))
    scan[tuple(rng.integers(0, 512, (2, 360)))] = 1
    scan = ndimage.gaussian_filter(scan, 2)
    camera = -np.rot90(scan[104:360, 145:401])
    quality, angle, shift = align_survey(camera, scan, 2e-9, 2e-9)
    assert quality >= 10
    assert angle == pytest.approx(-90, abs=0.5)
    assert shift == pytest.approx([-34e-9, -48e-9], abs=2e-9)
    with pytest.raises(ValueError, match="Unreliable TEM/STEM"):
        align_survey(np.zeros_like(camera), scan, 2e-9, 2e-9)



def test_a_map_over_a_blank_area_goes_on_without_the_calibration(shipped):
    scope = WanderingScope(np.array([[5e-5, 5e-5, 3e-8]]))
    learned = shipped.workflow("calibrate_stage").run(scope, {"fov_m": 1e-6, "size": 512, "must_match": False})
    assert learned["status"] == "done" and learned["outputs"]["matched"] is False and learned["outputs"]["turn"] is None
    record = shipped.workflow("map_region").run(
        scope, {"width_m": 1.6e-6, "height_m": 1e-6, "fov_m": 1e-6, "size": 512, "scale": 0.9}
    )
    assert record["status"] == "done", record["error"]
    assert record["outputs"]["calibrated"] is False and record["outputs"]["scale"] == 0.9
