"""Faint protected stars get one measured colour; their brightness stays."""
import numpy as np
import pytest

from indi_allsky import sky_denoise


SKY = np.array([0.20, 0.25, 0.22], np.float32)
USUAL = np.array([0.6, 1.1, 0.95], np.float32)
USUAL /= USUAL @ sky_denoise.WEIGHTS
WARM = USUAL * np.array([0.5, 1.0, 1.5], np.float32)
WARM /= WARM @ sky_denoise.WEIGHTS
FAINT, CLEAR = 0.05, 0.14


def _profile(shape, x, y):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.3 ** 2)).astype(np.float32)


def _scene(stars, shape=(420, 420), noise=0.01, seed=5):
    """Stars as (x, y, peak brightness, colour); returns the noisy frame and its evidence."""
    rng = np.random.default_rng(seed)
    truth = np.broadcast_to(SKY, shape + (3,)).copy()
    for x, y, peak, colour in stars:
        truth += (peak * _profile(shape, x, y))[:, :, None] * colour
    original = truth + rng.normal(0, noise, truth.shape).astype(np.float32)
    points = np.array([(x, y, 5.0) for x, y, _, _ in stars], np.float64).reshape(-1, 3)
    edge = np.zeros(shape, np.float32)
    mask = sky_denoise._weighted_points(edge, points, np.ones(len(points), np.float32))
    evidence = dict(lum=original @ sky_denoise.WEIGHTS, mask=mask, points=points)
    # Outside the protected footprints the filter has removed the noise.
    blended = truth + (original - truth) * mask[:, :, None]
    return original, truth, blended, evidence, edge


def _grid(colour_of=lambda index: USUAL, peak_of=lambda index: CLEAR if index % 3 == 0 else FAINT):
    positions = [(x, y) for y in range(30, 400, 24) for x in range(30, 400, 24)]
    return [(x, y, peak_of(index), colour_of(index)) for index, (x, y) in enumerate(positions)]


def _colour(image):
    return image - (image @ sky_denoise.WEIGHTS)[:, :, None]


def _core(star, radius=3):
    x, y = star[:2]
    return np.s_[y - radius:y + radius + 1, x - radius:x + radius + 1]


def test_faint_stars_lose_their_colour_noise_and_keep_their_brightness():
    stars = _grid()
    original, truth, blended, evidence, edge = _scene(stars)
    before = blended.copy()

    result = sky_denoise._star_colours(original, blended, evidence, edge)

    assert result is blended
    np.testing.assert_allclose(result @ sky_denoise.WEIGHTS, before @ sky_denoise.WEIGHTS, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(result[evidence['mask'] == 0], before[evidence['mask'] == 0])
    faint = [star for star in stars if star[2] == FAINT]
    error_before = np.sqrt(np.mean([(_colour(before - truth)[_core(star)] ** 2).mean() for star in faint]))
    error_after = np.sqrt(np.mean([(_colour(result - truth)[_core(star)] ** 2).mean() for star in faint]))
    assert error_after < 0.5 * error_before


def test_a_clearly_different_star_keeps_its_own_colour():
    stars = _grid(colour_of=lambda index: WARM if index % 6 == 0 else USUAL)
    original, truth, blended, evidence, edge = _scene(stars)

    result = sky_denoise._star_colours(original, blended, evidence, edge)

    def red_share(image, star):
        profile = _profile(image.shape[:2], *star[:2])[_core(star)]
        return float((_colour(image - SKY)[_core(star)][:, :, 2] * profile).sum() / (star[2] * (profile ** 2).sum()))

    warm = np.mean([red_share(result, star) for star in stars if star[3] is WARM])
    usual = np.mean([red_share(result, star) for star in stars if star[3] is USUAL and star[2] == CLEAR])
    expected = WARM[2] - USUAL[2]
    # At least three quarters of the real colour difference remain.
    assert warm - usual > 0.75 * expected


def test_resolved_edges_and_released_stars_stay_exact():
    stars = _grid()
    original, truth, blended, evidence, edge = _scene(stars)
    edge[:140] = 1
    restore = evidence['mask'].copy()
    restore[280:] = 0
    evidence['restore_mask'] = restore
    before = blended.copy()

    result = sky_denoise._star_colours(original, blended, evidence, edge)

    np.testing.assert_array_equal(result[:140], before[:140])
    np.testing.assert_array_equal(result[280:], before[280:])
    assert np.any(result[140:280] != before[140:280])


def test_a_pixel_between_two_stars_changes_once():
    stars = _grid() + [(200, 411, CLEAR, USUAL), (206, 411, CLEAR, USUAL)]
    original, truth, blended, evidence, edge = _scene(stars, noise=0.002)
    # Same distance to both stars, inside both full-protection cores.
    odd = np.array([-0.0299, 0.0, 0.0114], np.float32) * 4
    original[411, 203] += odd
    blended[411, 203] = original[411, 203]
    evidence['lum'] = original @ sky_denoise.WEIGHTS
    assert evidence['mask'][411, 203] == 1

    result = sky_denoise._star_colours(original, blended, evidence, edge)

    # Replaced once the odd colour is gone; applied twice it would return inverted.
    left = _colour(result - truth)[411, 203]
    assert np.abs(left).max() < 0.25 * np.abs(odd).max()


def test_few_clear_stars_fall_back_to_the_sky_colour_and_stay_finite():
    stars = _grid(peak_of=lambda index: FAINT)[:20]
    original, truth, blended, evidence, edge = _scene(stars)
    before = blended.copy()

    result = sky_denoise._star_colours(original, blended, evidence, edge)

    assert np.isfinite(result).all()
    np.testing.assert_allclose(result @ sky_denoise.WEIGHTS, before @ sky_denoise.WEIGHTS, rtol=0, atol=1e-6)
    error_before = np.sqrt(np.mean([(_colour(before - truth)[_core(star)] ** 2).mean() for star in stars]))
    error_after = np.sqrt(np.mean([(_colour(result - truth)[_core(star)] ** 2).mean() for star in stars]))
    assert error_after < 0.7 * error_before


def test_a_result_that_is_not_one_block_of_memory_is_changed_the_same():
    original, truth, blended, evidence, edge = _scene(_grid())
    expected = sky_denoise._star_colours(original, blended.copy(), evidence, edge)
    wide = np.zeros(blended.shape[:2] + (6,), np.float32)
    view = wide[:, :, ::2]
    view[...] = blended

    assert sky_denoise._star_colours(original, view, evidence, edge) is view
    np.testing.assert_array_equal(view, expected)
    assert np.any(view != blended)


@pytest.mark.parametrize('case', ['no points', 'no edge', 'no stars found'])
def test_frames_without_protected_stars_are_left_alone(case):
    original, truth, blended, evidence, edge = _scene(_grid())
    if case == 'no points':
        del evidence['points']
    elif case == 'no edge':
        edge = None
    else:
        evidence['points'] = np.empty((0, 3))
    before = blended.copy()

    result = sky_denoise._star_colours(original, blended, evidence, edge)

    np.testing.assert_array_equal(result, before)


def test_grey_frames_and_invalid_samples_stay_unchanged_and_finite():
    stars = _grid()
    original, truth, blended, evidence, edge = _scene(stars)
    grey = np.repeat((original @ sky_denoise.WEIGHTS)[:, :, None], 3, axis=2)
    before = grey.copy()
    evidence['lum'] = grey @ sky_denoise.WEIGHTS
    np.testing.assert_allclose(sky_denoise._star_colours(grey, grey.copy(), evidence, edge), before, rtol=0, atol=1e-6)

    original, truth, blended, evidence, edge = _scene(stars)
    evidence['lum'][stars[0][1], stars[0][0]] = np.nan
    result = sky_denoise._star_colours(original, blended, evidence, edge)
    assert np.isfinite(result).all()


def test_the_whole_denoise_applies_the_step_at_night_only(monkeypatch):
    rng = np.random.default_rng(9)
    shape = (360, 360)
    frame = np.broadcast_to(SKY * 0.3, shape + (3,)).copy()
    for index, (y, x) in enumerate((y, x) for y in range(40, 330, 20) for x in range(40, 330, 20)):
        frame += ((0.05 if index % 3 else 0.012) * _profile(shape, x, y))[:, :, None] * USUAL
    frame += rng.normal(0, 0.002, frame.shape).astype(np.float32)
    image = np.clip(frame * 65535, 0, 65535).astype(np.uint16)
    config = {'IMAGE_CIRCLE_MASK': {}, 'LENS_OFFSET_X': 0, 'LENS_OFFSET_Y': 0}
    calls = []
    inner = sky_denoise._star_colours

    def counted(original, result, evidence, edge):
        calls.append(edge is not None and evidence.get('points') is not None and len(evidence['points']))
        return inner(original, result, evidence, edge)

    monkeypatch.setattr(sky_denoise, '_star_colours', counted)
    night = sky_denoise.denoise(image, config, sun_altitude=-30.0)
    day = sky_denoise.denoise(image, config, sun_altitude=30.0)

    assert night.dtype == image.dtype and night.shape == image.shape
    assert calls[0] and not calls[1]
    monkeypatch.setattr(sky_denoise, '_star_colours', lambda original, result, evidence, edge: result)
    np.testing.assert_array_equal(sky_denoise.denoise(image, config, sun_altitude=30.0), day)
    assert np.any(sky_denoise.denoise(image, config, sun_altitude=-30.0) != night)
