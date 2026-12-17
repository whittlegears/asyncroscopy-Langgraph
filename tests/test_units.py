import pytest

from workflow_server import authoring
from workflow_server.library import Drafts, Library
from workflow_server.search import Finder
from workflow_server.settings import SearchSettings
from workflow_server.units import fill, fit

BOX = ["x_m", "y_m", "width_m", "height_m"]
SIZES = ["smallest_m", "largest_m"]
POINT = ["x_m", "y_m"]
MAP = ["width_m", "height_m"]

# The 24 numeric requests of the router benchmark in benchmarks/RESULTS.md.
REQUESTS = [
    ("Locate particles between 20 and 60 nm across with aspect ratio 1 to 1.6.", SIZES, [2e-8, 6e-8]),
    ("Find round particles of diameter 10-30 nm, aspect between 1.0 and 1.2.", SIZES, [1e-8, 3e-8]),
    (
        "Give me the stage positions of all particles from 5e-9 m to 2e-8 m, aspect ratio 1 to 2.",
        SIZES,
        [5e-9, 2e-8],
    ),
    ("How many particles are in a 2 by 2 micrometre square centred at x 0, y 0?", BOX, [0, 0, 2e-6, 2e-6]),
    ("Count particles over 3 um x 1 um around stage (5 um, -2 um).", BOX, [5e-6, -2e-6, 3e-6, 1e-6]),
    (
        "Number density please: rectangle 4e-6 m wide, 2e-6 m high, centre x=1e-5 m y=0 m.",
        BOX,
        [1e-5, 0, 4e-6, 2e-6],
    ),
    ("Survey a 10 by 10 micrometre area centred at x 0, y 0.", MAP, [1e-5, 1e-5]),
    ("Tile a region 6 um wide and 3 um tall at stage (2 um, 2 um).", MAP, [6e-6, 3e-6]),
    ("Make a map 5e-6 m by 5e-6 m around x=-1e-6 m, y=4e-6 m.", MAP, [5e-6, 5e-6]),
    ("Take an EDS spectrum at stage x 3 um, y -1 um.", POINT, [3e-6, -1e-6]),
    ("Park the beam at (0.5 micrometres, 0.25 micrometres) and record x-rays.", POINT, [5e-7, 2.5e-7]),
    ("Get a spectrum at x=1.2e-5 m, y=-3e-6 m.", POINT, [1.2e-5, -3e-6]),
    ("Pick out particles sized 15 nm up to 45 nm.", SIZES, [1.5e-8, 4.5e-8]),
    ("Find particles no smaller than 0.1 um and no larger than 0.4 um.", SIZES, [1e-7, 4e-7]),
    ("Particles from 8 to 25 nanometres, please list where they are.", SIZES, [8e-9, 2.5e-8]),
    ("Count the particles in a 500 nm x 500 nm box at x = 1 um, y = 1 um.", BOX, [1e-6, 1e-6, 5e-7, 5e-7]),
    ("Particle count for a field 2 um wide by 4 um high, centre (-3 um, 0 um).", BOX, [-3e-6, 0, 2e-6, 4e-6]),
    (
        "How many particles sit inside 1.5 x 1.5 micrometres centred on stage x -0.5 um, y 2 um?",
        BOX,
        [-5e-7, 2e-6, 1.5e-6, 1.5e-6],
    ),
    ("Map an area 20 um across and 8 um high.", MAP, [2e-5, 8e-6]),
    ("Build a tiled overview 3 mm by 2 mm.", MAP, [3e-3, 2e-3]),
    ("Survey 750 nm wide, 1.25 um tall around the current position.", MAP, [7.5e-7, 1.25e-6]),
    ("Record an EDS spectrum with the beam at x -4 um and y 6 um.", POINT, [-4e-6, 6e-6]),
    ("Spectrum at the stage point (250 nm, -750 nm).", POINT, [2.5e-7, -7.5e-7]),
    ("X-ray spectrum at y = 2e-6 m, x = 7e-6 m.", POINT, [7e-6, 2e-6]),
]


@pytest.mark.parametrize("text, slots, want", REQUESTS)
def test_lengths_land_in_metres(text, slots, want):
    got = fill(text, slots)
    assert set(got) == set(slots)
    assert [got[slot] for slot in slots] == pytest.approx(want, rel=1e-9, abs=1e-15)


def test_fit_needs_every_length_used():
    four = "Count particles over 3 um x 1 um around stage (5 um, -2 um)."
    box = {name: {"unit": "m"} for name in BOX}
    sizes = {name: {"unit": "m"} for name in SIZES}
    mapping = {
        "width_m": {"unit": "m"},
        "height_m": {"unit": "m"},
        "x_m": {"unit": "m", "default": 0},
        "y_m": {"unit": "m", "default": 0},
    }
    assert fit(four, box) == pytest.approx({"x_m": 5e-6, "y_m": -2e-6, "width_m": 3e-6, "height_m": 1e-6})
    assert fit(four, sizes) is None  # two inputs cannot take four lengths
    assert fit(four, {}) is None  # nor can none
    assert fit("Autofocus please.", box) is None  # no lengths, no fit
    assert fit("Survey 750 nm wide, 1.25 um tall.", sizes) is None  # labelled wide and tall, not sizes
    assert fit("Particles between 20 and 60 nm across.", sizes) == pytest.approx(
        {"smallest_m": 2e-8, "largest_m": 6e-8}
    )
    assert fit("Tile 6 um wide and 3 um tall at stage (2 um, 2 um).", mapping)["x_m"] == pytest.approx(2e-6)
    assert fit("Count in a 2 by 2 um square at x 0, y 0.", box)["height_m"] == pytest.approx(2e-6)


def test_find_puts_the_fitting_workflow_first_with_its_inputs():
    library = Drafts(Library(":memory:"), shipped=True)  # every shipped workflow, proven or not
    finder = Finder(library, SearchSettings(model=""))
    found = authoring.find(
        library,
        finder,
        "Count particles over 3 um x 1 um around stage (5 um, -2 um), with overlapping tiles.",
        "workflow",
    )
    filled = {
        card["name"]: card["inputs_from_request"]
        for card in found["workflows"]
        if "inputs_from_request" in card
    }
    assert set(filled) == {"raster_count_tiled", "map_region"} and found["workflows"][0]["name"] in filled
    assert filled["raster_count_tiled"] == pytest.approx(
        {"x_m": 5e-6, "y_m": -2e-6, "width_m": 3e-6, "height_m": 1e-6}
    )
    found = authoring.find(library, finder, "Map an area 20 um across and 8 um high.", "workflow")
    assert found["workflows"][0]["name"] == "map_region"
    assert found["workflows"][0]["inputs_from_request"] == pytest.approx({"width_m": 2e-5, "height_m": 8e-6})
