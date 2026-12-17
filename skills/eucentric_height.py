"""Eucentric height: spread the illumination, then set stage Z from the image shift under small stage tilts.

Built from illumination_centred.py and eucentric_basic.py by build_eucentric_skill.py; edit those, not this file.

1. Objective 2 um under eucentric focus, so a thin film has contrast to correlate.
2. At 50 kx: centre the beam as a disc, then spread it until the field is evenly lit (corners included).
3. Tilt pair at +-0.15 deg, step Z by 5 um, tilt pair again: the change gives the sign, the shift gives
   the error through (sin a+ - sin a-) / pixel size. If the two readings disagree by more than 1 um, the
   illumination is redone and a third reading decides. Move Z once.
4. Objective back to eucentric focus.
"""
import math
import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Spread the beam, then set eucentric height from the image shift under +-0.15 deg stage tilt at 50 kx.",
         "parameters": {"coarse_mag": 50000}}


START = 0.30
STEP = 0.025
STOP = 0.45
DISC_MAX_AREA = 0.8
DISC_MIN_AREA = 0.02
TEST_SHIFT_M = 1.5e-7
MIN_EVENNESS = 0.93
MIN_MEAN_COUNTS = 50.0


def _frame(m, size=256, exposure=0.2):
    return m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exposure).data.astype(float)


def _envelope(img):
    return ndimage.gaussian_filter(img, img.shape[0] / 24)


def disc(img):
    """Lit area (fraction of frame) and centre (x, y as fractions of the frame from its middle)."""
    if img.mean() < MIN_MEAN_COUNTS:
        return 0.0, np.zeros(2)
    env = _envelope(img)
    mask = env > 0.5 * env.max()
    area = float(mask.mean())
    if area == 0:
        return 0.0, np.zeros(2)
    yy, xx = np.nonzero(mask)
    n = img.shape[0]
    return area, np.array([xx.mean() / n - 0.5, yy.mean() / n - 0.5])


def evenness(img):
    """Dimmest point of a 5 x 5 grid across the smoothed field divided by the brightest."""
    env = _envelope(img)
    n = img.shape[0]
    idx = np.linspace(n // 50, n - 1 - n // 50, 5).astype(int)
    grid = env[np.ix_(idx, idx)]
    return float(grid.min() / max(grid.max(), 1e-9))


def centre_beam(m, log=None):
    """Condense to a disc smaller than the field, measure the beam-shift response, move the disc to the centre."""
    def look(i):
        m.optics.intensity = float(i)
        area, c = disc(_frame(m))
        if log:
            log(f"centre: intensity {i:.4f}  disc area {area:.2f}  centre ({c[0]:+.3f},{c[1]:+.3f})")
        return area, c

    i, found = START, False
    while i <= STOP + 1e-9:
        area, c = look(i)
        if DISC_MIN_AREA <= area <= DISC_MAX_AREA:
            found = True
            break
        if area < DISC_MIN_AREA and i > START:
            i -= STEP / 2
            area, c = look(i)
            found = DISC_MIN_AREA <= area <= DISC_MAX_AREA
            break
        i += STEP
    if not found:
        raise RuntimeError("Beam never condensed to a visible disc; it may be off the camera")

    bs = m.optics.deflectors.beam_shift
    b0 = np.array([bs.x, bs.y])
    best = (float(np.hypot(*c)), b0, c)
    columns = []
    for d in (np.array([TEST_SHIFT_M, 0.0]), np.array([0.0, TEST_SHIFT_M])):
        m.optics.deflectors.beam_shift = Point(*(b0 + d))
        a_test, c_test = disc(_frame(m))
        if a_test < DISC_MIN_AREA:
            m.optics.deflectors.beam_shift = Point(*b0)
            if log:
                log("centre: test move lost the beam; keeping the starting beam shift")
            return {"intensity": i, "beam_shift_m": b0.tolist(), "residual": c.tolist()}
        columns.append((c_test - c) / TEST_SHIFT_M)
    response = np.column_stack(columns)

    b = b0
    for _ in range(2):
        b = b - np.linalg.solve(response, c)
        m.optics.deflectors.beam_shift = Point(*b)
        area, c = disc(_frame(m))
        if log:
            log(f"centre: corrected  disc area {area:.2f}  centre ({c[0]:+.3f},{c[1]:+.3f})")
        if area < DISC_MIN_AREA:
            break
        if np.hypot(*c) < best[0]:
            best = (float(np.hypot(*c)), b, c)
    m.optics.deflectors.beam_shift = Point(*best[1])
    return {"intensity": i, "beam_shift_m": best[1].tolist(), "residual": best[2].tolist()}


def spread_illumination(m, log=None):
    """Set the intensity to the most condensed value that still lights the field evenly."""
    best = None
    i = START
    while i <= STOP + 1e-9:
        m.optics.intensity = float(i)
        img = _frame(m)
        ev, mean = evenness(img), float(img.mean())
        if log:
            log(f"spread: intensity {i:.3f}  evenness {ev:.2f}  mean {mean:.0f}")
        if ev >= MIN_EVENNESS and mean >= MIN_MEAN_COUNTS:
            best = (i, ev, mean)
        elif best is not None:
            break
        i += STEP
    if best is None:
        raise RuntimeError("No intensity in range lights the field evenly")
    m.optics.intensity = float(best[0])
    return {"intensity": best[0], "evenness": best[1], "mean_counts": best[2]}


def spread_from(m, intensity, log=None):
    """Step down from a condensed intensity and keep the first setting that lights the field evenly."""
    i = intensity - STEP
    while i >= START - 1e-9:
        m.optics.intensity = float(i)
        img = _frame(m)
        ev, mean = evenness(img), float(img.mean())
        if log:
            log(f"spread: intensity {i:.3f}  evenness {ev:.2f}  mean {mean:.0f}")
        if ev >= MIN_EVENNESS and mean >= MIN_MEAN_COUNTS:
            return {"intensity": i, "evenness": ev, "mean_counts": mean}
        i -= STEP
    raise RuntimeError("No intensity in range lights the field evenly")


def prepare_illumination(m, log=None):
    """Centre the beam while it is a disc, then spread it just enough to light the field evenly."""
    try:
        centre = centre_beam(m, log)
    except RuntimeError as exc:
        if log:
            log(f"centre: skipped ({exc})")
        return {"centre": None, "spread": spread_illumination(m, log)}
    spread = spread_from(m, centre["intensity"], log)
    return {"centre": centre, "spread": spread}



def _tilt_frame(m, exposure=0.3):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exposure)
    return img.data.astype(float), img.metadata.binary_result.pixel_size.x


def _features(img):
    flat = img / np.maximum(ndimage.gaussian_filter(img, 40), 1e-9)
    return ndimage.gaussian_filter(flat, 1.5) - ndimage.gaussian_filter(flat, 25)


def tilt_pair(m, alpha_deg):
    """Shift vector (pixels) between stage tilts +alpha and -alpha, and pixels per metre of height error."""
    images, sines = [], []
    for sign in (1, -1):
        m.specimen.stage.absolute_move(StagePosition(a=math.radians(sign * alpha_deg)))
        sines.append(math.sin(m.specimen.stage.position.a))
        img, pixel = _tilt_frame(m)
        images.append(_features(img))
    m.specimen.stage.absolute_move(StagePosition(a=0.0))
    shift = phase_cross_correlation(images[1], images[0], upsample_factor=10, normalization=None)[0]
    return shift, (sines[0] - sines[1]) / pixel


def _move_z(m, dz):
    z = m.specimen.stage.position.z
    m.specimen.stage.absolute_move(StagePosition(z=z + dz))


def correct_once(m, alpha_deg, step_m, relight=None, agree_m=1e-6, log=None):
    """Measure, step Z to learn the sign, measure again, and move Z to remove the error.

    The error at the current position is the mean of the reading here and the reading before the step
    plus the step, so both measurements count. If the two disagree by more than agree_m, one reading is
    bad (usually the one after the step: the Z move also moves where the beam lands, and an unevenly lit
    frame reads near zero). The illumination is then redone with relight(m), a third reading taken, and
    the two readings that agree are averaged.
    """
    s0, k0 = tilt_pair(m, alpha_deg)
    _move_z(m, step_m)
    s1, k = tilt_pair(m, alpha_deg)
    d = s1 - s0
    if np.hypot(*s1) > 5 * np.hypot(*d):
        d = s1 * np.sign(np.dot(s1, d))
    direction = d / max(np.hypot(*d), 1e-9)
    after = float(np.dot(s1, direction)) / k
    before = float(np.dot(s0, direction)) / k0 + step_m
    if abs(after - before) <= agree_m:
        err = (after + before) / 2
    else:
        if relight:
            relight(m)
        s2, k2 = tilt_pair(m, alpha_deg)
        third = float(np.dot(s2, direction)) / k2
        err = (third + (after if abs(third - after) < abs(third - before) else before)) / 2
        if log:
            log(f"alpha {alpha_deg} deg: readings disagree ({after * 1e6:+.2f}, {before * 1e6:+.2f} um); third {third * 1e6:+.2f} um")
    if log:
        log(f"alpha {alpha_deg} deg: shift {s0} -> {s1} px after {step_m * 1e6:+.0f} um, error {err * 1e6:+.2f} um")
    _move_z(m, -err)
    return err


def eucentric_height(m, set_mag, prepare_illumination, coarse_mag=50000, fine_mag=None,
                     coarse_alpha=0.15, fine_alpha=0.5, measure_defocus=-2e-6, log=None):
    """Coarse then fine eucentric height. set_mag(m, value) and prepare_illumination(m) are supplied by the caller."""
    m.optics.focusing.tem.defocus = measure_defocus
    set_mag(m, coarse_mag)
    prepare_illumination(m)
    correct_once(m, coarse_alpha, 5e-6, relight=prepare_illumination, log=log)
    if fine_mag:
        set_mag(m, fine_mag)
        prepare_illumination(m)
        correct_once(m, fine_alpha, 1e-6, relight=prepare_illumination, log=log)
    m.optics.focusing.tem.defocus = 0.0
    return {"z_m": m.specimen.stage.position.z}


def _set_mag(m, value):
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / value)))


def _illumination(m):
    try:
        prepare_illumination(m)
    except RuntimeError:
        m.optics.intensity = 0.35


def run(m, coarse_mag=50000):
    eucentric_height(m, _set_mag, _illumination, coarse_mag=coarse_mag)
    return {"z_m": m.specimen.stage.position.z}
