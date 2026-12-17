import math
import os

import numpy as np
import pytest
from conftest import workbench
from scipy import ndimage

from workflow_server.core.scope import Scope
from workflow_server.core.steps import steps


class OpticsScope(Scope):
    kind = "optics"

    def __init__(self, height=0.0, tilt_error=(0.0, 0.0), gain=1.0, lift=1.0):
        super().__init__()
        self.state = {
            "optics.focus": {"defocus_m": 0.0},
            "optics.magnification": {"magnification": 1e5},
            "optics.intensity": {"intensity": 0.45},
            "optics.beam_tilt": {"x_rad": 0.0, "y_rad": 0.0},
            "stage.move": {"x_m": 0.0, "y_m": 0.0, "z_m": height, "a_rad": 0.0, "b_rad": 0.0},
        }
        self.tilt_error, self.gain, self.lift, self.images = tilt_error, gain, lift, 0
        rng = np.random.default_rng(3)
        self.spots = rng.uniform(-9e-7, 9e-7, (90, 2))
        self.noise = rng

    def available(self):
        return {"acquire.image", *self.state}

    def defocus(self):
        return self.state["optics.focus"]["defocus_m"] + self.lift * self.state["stage.move"]["z_m"]

    def _get(self, role):
        return dict(self.state[role])

    def _do(self, role, args):
        if role != "acquire.image":
            self.state[role].update({k: v for k, v in args.items() if v is not None})
            return {}
        self.images += 1
        size, pixel, defocus = args["size"], 2.5e-9, self.defocus()
        tilt = self.state["optics.beam_tilt"]
        x, y = tilt["x_rad"] - self.tilt_error[0], tilt["y_rad"] - self.tilt_error[1]
        turn = math.radians(70)
        shift = (
            self.gain
            * defocus
            * np.array([x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)])
        )
        picture = np.zeros((size, size))
        for spot in self.spots + shift:
            row, column = size / 2 - spot[1] / pixel, size / 2 + spot[0] / pixel
            if 1 <= row < size - 2 and 1 <= column < size - 2:
                i, j = int(row), int(column)
                for a, b, part in (
                    (i, j, (1 - row + i) * (1 - column + j)),
                    (i, j + 1, (1 - row + i) * (column - j)),
                    (i + 1, j, (row - i) * (1 - column + j)),
                    (i + 1, j + 1, (row - i) * (column - j)),
                ):
                    picture[a, b] += part
        ring = ndimage.gaussian_filter(picture, 1.5) - ndimage.gaussian_filter(picture, 4)
        strength = 12 * max(-1.0, min(1.0, defocus / 3e-6))
        light = 5.0 if self.state["optics.intensity"]["intensity"] < 0.6 else 1000.0
        return {
            "image": self.noise.poisson(light * np.clip(1 + strength * ring, 0, None)).astype(float),
            "pixel_m": pixel,
            "key": "",
        }


@pytest.fixture
def shelf():
    book = workbench()
    yield book
    book.close()


def test_measure_defocus_needs_no_calibration_and_changes_nothing(shelf):
    scope = OpticsScope(height=2.2e-6)
    scope.state["optics.intensity"]["intensity"] = 0.65
    record = shelf.workflow("measure_defocus").run(scope)
    assert record["status"] == "done", record["error"]
    assert record["outputs"]["defocus_m"] == pytest.approx(2.2e-6, abs=5e-8)
    assert scope.state["optics.focus"]["defocus_m"] == 0 and scope.state["optics.beam_tilt"] == {
        "x_rad": 0,
        "y_rad": 0,
    }


@pytest.mark.parametrize("gain, light", [(2.0, 0.65), (1.0, 0.45)])
def test_measure_defocus_refuses_what_it_cannot_trust(shelf, gain, light):
    scope = OpticsScope(height=2.2e-6, gain=gain)
    scope.state["optics.intensity"]["intensity"] = light
    record = shelf.workflow("measure_defocus").run(scope)
    assert record["status"] == "failed" and "did not match well enough" in record["error"]
    assert shelf.workflow("measure_defocus").run(scope, {"strict": False})["outputs"]["trusted"] is False


@pytest.mark.parametrize("height", [-2.9e-6, 5e-7, 8e-6, 2.6e-5])
def test_autofocus_ends_in_focus_and_puts_the_rest_back(shelf, height):
    scope = OpticsScope(height=height)
    scope.state["optics.focus"]["defocus_m"] = 1.5e-6 - height
    record = shelf.workflow("tem_autofocus_two_axes").run(scope)
    assert record["status"] == "done", record["error"]
    assert abs(scope.defocus()) < 3e-8
    assert (
        scope.state["optics.magnification"]["magnification"] == 1e5
        and scope.state["optics.intensity"]["intensity"] == 0.45
    )


@pytest.mark.parametrize("defocus", [-3e-6, -5e-7, 5e-7, 3e-6])
def test_the_factory_autofocus_ends_in_focus_and_puts_the_rest_back(shelf, defocus):
    scope = OpticsScope(height=0.0)
    scope.state["optics.focus"]["defocus_m"] = defocus
    record = shelf.workflow("tem_autofocus").run(scope)
    assert record["status"] == "done", record["error"]
    assert abs(scope.defocus()) < 5e-8
    assert (
        scope.state["optics.magnification"]["magnification"] == 1e5
        and scope.state["optics.intensity"]["intensity"] == 0.45
    )


@pytest.mark.parametrize("height", [-8e-5, 9e-6, 4e-5])
def test_eucentric_height_moves_the_stage_and_not_the_lens(shelf, height):
    scope = OpticsScope(height=height)
    record = shelf.workflow("eucentric_height_two_stage").run(scope)
    assert record["status"] == "done", record["error"]
    assert abs(scope.state["stage.move"]["z_m"]) < 1e-7 and scope.state["optics.focus"]["defocus_m"] == 0


def test_eucentric_height_recovers_when_the_first_move_lands_one_offset_from_focus(shelf):
    scope = OpticsScope(height=8e-5, lift=0.8873)
    record = shelf.workflow("eucentric_height_two_stage").run(scope)
    assert record["status"] == "done", record["error"]
    assert abs(scope.defocus()) < 1e-7 and any(entry["node"] == "wider" for entry in record["trace"])


def test_rotation_centre_finds_the_axis_when_contrast_turns_over(shelf):
    scope = OpticsScope(tilt_error=(1.2e-3, -2.1e-3))
    record = shelf.workflow("rotation_centre").run(scope)
    assert record["status"] == "done", record["error"]
    assert scope.state["optics.beam_tilt"]["x_rad"] == pytest.approx(1.2e-3, abs=2e-5)
    assert scope.state["optics.beam_tilt"]["y_rad"] == pytest.approx(-2.1e-3, abs=2e-5)


def test_light_field_stops_on_a_dark_field(shelf):
    scope = OpticsScope()
    scope._do, real = (
        (
            lambda role, args: (
                {"image": np.random.default_rng(1).normal(3, 5, (512, 512)), "pixel_m": 1e-9, "key": ""}
                if role == "acquire.image"
                else real(role, args)
            )
        ),
        scope._do,
    )
    record = shelf.workflow("light_field").run(scope)
    assert record["status"] == "failed" and "does not light the field" in record["error"]


def test_disc_edge_is_better_than_a_tenth_of_a_pixel():
    yy, xx = np.mgrid[:512, :512]
    disc = 900 / (1 + np.exp((np.hypot(xx - 301.37, yy - 190.81) - 73.2) / 0.6)) + 3
    found = steps["disc_edge"].run({"image": np.random.default_rng(2).poisson(disc), "pixel": 1.0})
    assert found["x"] == pytest.approx(301.37 - 255.5, abs=0.05) and found["y"] == pytest.approx(
        255.5 - 190.81, abs=0.05
    )
    assert found["radius"] == pytest.approx(73.2, abs=0.2) and found["roughness_px"] < 0.2
    with pytest.raises(ValueError, match="cut off"):
        steps["disc_edge"].run({"image": np.roll(disc, 170, 1) * (xx > 200), "pixel": 1.0})


def test_disc_centre_follows_a_disc_that_is_cut_off_and_calls_a_dark_image_largest():
    yy, xx = np.mgrid[:512, :512]
    rng = np.random.default_rng(4)

    def disc(x, y, radius):
        return rng.poisson(800 / (1 + np.exp((np.hypot(xx - x, yy - y) - radius) / 2)) + 5)

    small, large = (
        steps["disc_centre"].run({"image": disc(300, 200, 60), "smoothing_px": 4.0}),
        steps["disc_centre"].run({"image": disc(300, 200, 150), "smoothing_px": 4.0}),
    )
    assert small["lit"] and small["area"] < large["area"]
    assert small["x"] == pytest.approx((300 - 0) / 512 - 0.5, abs=0.01)
    assert small["y"] == pytest.approx(0.5 - 200 / 512, abs=0.01)
    left, right = (
        steps["disc_centre"].run({"image": disc(x, 256, 400), "smoothing_px": 4.0}) for x in (200, 320)
    )
    assert right["x"] > left["x"]  # a disc larger than the image still moves its centre the right way
    dark = steps["disc_centre"].run({"image": np.zeros((128, 128)), "smoothing_px": 4.0})
    assert dark == {"area": 1.0, "x": 0.0, "y": 0.0, "lit": False}


def test_zero_setting_solves_a_turned_pair_and_refuses_a_line():
    answer = np.array([[0.2, -0.9], [0.8, 0.3]])
    tried = [[0, 0], [1, 0], [0, 1], [2, 2]]
    seen = [(answer @ (np.array(p) - [3, -2])).tolist() for p in tried]
    found = steps["zero_setting"].run({"settings": tried, "measured": seen})
    assert [found["x"], found["y"]] == pytest.approx([3, -2]) and found["misfit"] < 1e-9
    with pytest.raises(ValueError, match="one line"):
        steps["zero_setting"].run({"settings": [[0, 0], [1, 1], [2, 2]], "measured": seen[:3]})


@pytest.fixture(scope="module")
def twin():
    address = os.environ.get("WORKFLOW_SERVER_TWIN")
    if not address:
        pytest.skip("set WORKFLOW_SERVER_TWIN, for example 127.0.0.1:7524")
    from workflow_server.core.scope import connect

    scope = connect(address)
    yield scope
    scope.close()


def truth(scope, text="twin.metrics"):
    return scope.m.service.autoscript.server.configuration.get_value(text)


@pytest.mark.twin
def test_the_alignment_chain_works_on_a_misaligned_column(shelf, twin):
    import json
    import time

    truth(twin, "twin.holder=in")
    for _ in range(90):
        if twin.m.vacuum.state == "Ready":
            break
        time.sleep(2)
    truth(twin, "twin.msample=Au_on_holey_carbon")
    twin.m.vacuum.column_valves.open()
    twin.m.optics.unblank()
    truth(twin, "twin.randomize=4")
    spot = twin.m.optics.spot_size_index
    record = shelf.workflow("center_c2_by_diffraction").run(twin)
    assert record["status"] == "done", record["error"]
    now = json.loads(truth(twin))
    assert now["c2Aperture"] < 0.01 and abs(now["eucentricZ_um"]) < 0.5
    assert twin.m.optics.spot_size_index == spot
    twin.act("optics.focus", defocus_m=twin.read("optics.focus")["defocus_m"] + 2.5e-6)
    record = shelf.workflow("tem_autofocus").run(twin)
    assert record["status"] == "done", record["error"]
    assert abs(json.loads(truth(twin))["defocus_nm"]) < 50
