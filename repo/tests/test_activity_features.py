"""Analytic software checks only; no clinical or held-out accuracy claims."""
import numpy as np
import pytest

from arc.activity import features as baseline_features
from arc.activity_features import NAMES, PROVENANCE, features


def tones():
    t = np.arange(1000) / 2000
    return np.stack([20 * np.sin(2 * np.pi * frequency * t) for frequency in (100, 300)])[:, :, None]


def column(result, name):
    return result[:, NAMES.index('submental.' + name)]


def test_contract_original_features_and_independent_windows():
    x = np.random.default_rng(7).normal(size=(3, 1000, 1))
    actual = features(x)
    assert actual.shape == (3, 50)
    assert len(set(NAMES)) == PROVENANCE['feature_count'] == 50
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual[:, :4], baseline_features(x))
    # FFT batch layout can change rounding at machine precision.
    np.testing.assert_allclose(actual[:1], features(x[:1]), rtol=1e-14, atol=1e-12)
    np.testing.assert_array_equal(actual, features(x))
    # A later window must not alter earlier descriptors.
    changed = x.copy()
    changed[1:] *= 1000
    np.testing.assert_array_equal(actual[:1], features(changed)[:1])
    assert features(np.empty((0, 1000, 1))).shape == (0, 50)


def test_physical_units_and_dimensionless_scale_invariance():
    x = tones()
    actual, amplified = features(x), features(x * 3)
    np.testing.assert_allclose(amplified[:, :8], actual[:, :8] * 3, atol=1e-10)
    np.testing.assert_allclose(amplified[:, 8:], actual[:, 8:], atol=1e-10)
    np.testing.assert_allclose(features(x + 500), actual, atol=1e-9)
    np.testing.assert_allclose(column(actual, 'rms_uV'), 20 / np.sqrt(2), atol=1e-12)


def test_spectral_descriptors_find_known_frequencies_and_conserve_power():
    actual = features(tones())
    np.testing.assert_allclose(column(actual, 'mean_frequency_Hz'), [100, 300], atol=2)
    np.testing.assert_allclose(column(actual, 'median_frequency_Hz'), [100, 300], atol=2)
    np.testing.assert_allclose(column(actual, 'peak_frequency_Hz'), [100, 300], atol=2)
    band_indices = [i for i, name in enumerate(NAMES) if '.relative_power_' in name]
    np.testing.assert_allclose(actual[:, band_indices].sum(axis=1), 1, atol=1e-12)
    assert np.all((column(actual, 'spectral_entropy') >= 0) & (column(actual, 'spectral_entropy') <= 1))
    assert np.all((column(actual, 'spectral_flatness') >= 0) & (column(actual, 'spectral_flatness') <= 1))


def test_burst_timing_follows_signal_within_window():
    x = tones()[:1].repeat(2, axis=0)
    x[0, 500:] = 0
    x[1, :500] = 0
    actual = features(x)
    np.testing.assert_allclose(column(actual, 'late_energy_fraction'), [0, 1], atol=1e-12)
    np.testing.assert_allclose(column(actual, 'energy_centroid_fraction'), [.25, .75], atol=1e-12)
    slopes = column(actual, 'envelope_slope_per_s')
    assert slopes[0] < 0 < slopes[1]
    np.testing.assert_allclose(slopes[0], -slopes[1], atol=1e-12)


def test_zero_constant_nearzero_and_large_inputs_remain_finite():
    np.testing.assert_array_equal(features(np.zeros((2, 1000, 1))), np.zeros((2, 50)))
    np.testing.assert_array_equal(features(np.ones((2, 1000, 1)) * 300), np.zeros((2, 50)))
    for scale in (1e-300, 1e-100, 1e7):
        assert np.isfinite(features(tones() * scale)).all()


@pytest.mark.parametrize('value', [np.zeros((1000, 1)), np.zeros((1, 999, 1)),
    np.zeros((1, 1000, 2)), np.full((1, 1000, 1), np.nan),
    np.full((1, 1000, 1), np.inf), np.full((1, 1000, 1), 1e10),
    np.ones((1, 1000, 1), dtype=complex)])
def test_malformed_input_is_rejected(value):
    with pytest.raises(ValueError):
        features(value)
