"""Each retry of the coarse search lowers the magnification, and tem_autofocus_two_axes reports where the lens ends."""

import numpy as np
import pytest
from test_optics_workflows import OpticsScope

from workflow_server.library.library import Drafts, Library


@pytest.fixture
def shelf():
    book = Drafts(Library(":memory:", seed=False), shipped=True)
    yield book
    book.close()


@pytest.mark.parametrize("workflow", ["tem_autofocus_two_axes", "eucentric_height_two_stage"])
def test_each_retry_lowers_the_magnification(shelf, workflow):
    scope = OpticsScope()
    scope.spots = np.empty((0, 2))
    scope.state["optics.intensity"]["intensity"] = 0.65
    shelf.workflow(workflow).run(scope)
    tries = [
        c["args"]["magnification"]
        for c in scope.calls
        if c["role"] == "optics.magnification" and c["how"] == "act"
    ][:3]
    assert tries == pytest.approx([46000, 23000, 46000 / 3])


@pytest.mark.parametrize("target", [0.0, -5e-7, 2e-6])
def test_autofocus_reports_where_the_lens_ends(shelf, target):
    scope = OpticsScope()
    scope.state["optics.focus"]["defocus_m"] = 1.5e-6
    record = shelf.workflow("tem_autofocus_two_axes").run(scope, {"target_m": target})
    assert record["status"] == "done", record["error"]
    assert record["outputs"]["focus_m"] == pytest.approx(scope.state["optics.focus"]["defocus_m"], abs=1e-12)
    assert scope.defocus() == pytest.approx(target, abs=3e-8)
