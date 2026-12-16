"""Centre the C2 aperture from the walk of the illuminated disc through crossover.

Physics: with the beam on the C2 lens axis, an off-centre C2 aperture makes the illuminated disc move
sideways as the intensity changes. On opposite sides of crossover it moves opposite ways, so the
difference of the disc centres at one intensity below and one above crossover is proportional to the
aperture offset. A centred aperture gives a disc that grows and shrinks about one point.

The aperture-to-walk response (a 2 x 2 matrix: direction and scale) is measured in place with two
small test moves of the aperture, so the drive's orientation and units need not be known. Beam shift
moves the disc equally at both intensities and cancels in the difference. Both intensities are
approached from the same side, so C2 lens hysteresis cancels too: without that, the hysteresis offset
leaves the aperture about 0.3 um off centre.

Keeps the aperture size and never retracts it (each hole and each insertion has its own error).
Restores the starting intensity at the end.
"""
import numpy as np
from scipy import ndimage
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

TEST_MOVE_M = 3e-6
SIDE_STEP = 0.05


def _frame(m, exposure=0.1):
    return m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exposure).data.astype(float)


def disc_centre(img):
    """Lit area (fraction of frame) and intensity-weighted centre of the smoothed disc (x, y as fractions of the frame from its middle)."""
    env = ndimage.gaussian_filter(img, 4)
    w = np.clip(env - 0.5 * env.max(), 0, None)
    area = float((w > 0).mean())
    if w.sum() == 0:
        return 0.0, np.zeros(2)
    n = img.shape[0]
    yy, xx = np.indices(img.shape)
    return area, np.array([(w * xx).sum() / w.sum() / n - 0.5, (w * yy).sum() / w.sum() / n - 0.5])


def find_crossover(m, lo=0.40, hi=0.56, step=0.02):
    """Intensity at which the disc is smallest."""
    best = None
    for i in np.arange(lo, hi + 1e-9, step):
        m.optics.intensity = float(i)
        img = _frame(m)
        if img.mean() < 1:
            continue
        area, _ = disc_centre(img)
        if best is None or area < best[1]:
            best = (float(i), area)
    return best[0]


def walk(m, low, high, approach=0.03):
    """Disc centre below crossover minus disc centre above it.

    Both intensities are approached from below (from low - approach), so C2 lens hysteresis adds the
    same offset to both readings and cancels in the difference.
    """
    centres, areas = [], []
    for target in (low, high):
        m.optics.intensity = low - approach
        m.optics.intensity = target
        a, c = disc_centre(_frame(m))
        centres.append(c)
        areas.append(a)
    return centres[0] - centres[1], tuple(areas)


def centre_c2(m, rounds=3, side_step=SIDE_STEP, log=None):
    start_intensity = m.optics.intensity
    ap = m.optics.aperture_mechanisms.C2
    cross = find_crossover(m)

    low, high = cross - side_step, cross + side_step
    p = ap.position
    p0 = np.array([p.x, p.y])
    w0, areas = walk(m, low, high)
    if log:
        log(f"crossover {cross:.2f}, intensities {low:.2f}/{high:.2f}, disc areas {areas[0]:.2f}/{areas[1]:.2f}, walk {w0}")
    columns = []
    for d in (np.array([TEST_MOVE_M, 0.0]), np.array([0.0, TEST_MOVE_M])):
        ap.position = Point(*(p0 + d))
        columns.append((walk(m, low, high)[0] - w0) / TEST_MOVE_M)
    response = np.column_stack(columns)
    pos, w = p0, w0
    for r in range(rounds):
        pos = pos - np.linalg.solve(response, w)
        ap.position = Point(*pos)
        w, _ = walk(m, low, high)
        if log:
            log(f"round {r + 1}: aperture {pos * 1e6} um, walk {w}")
    m.optics.intensity = start_intensity
    return {"aperture_m": pos.tolist(), "walk": w.tolist()}


SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture so the illuminated disc does not walk between intensities below and above crossover.",
         "parameters": {"rounds": 3}}


def run(m, rounds=3):
    return centre_c2(m, rounds=rounds)
