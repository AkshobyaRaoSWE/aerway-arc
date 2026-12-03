"""Deterministic window-local EMG descriptors, not pressure or muscle isolation.

Input: one 500 ms, 2000 Hz submental channel in microvolts. Each row uses
only its own window; predictions can be available only after that window ends.
Zero/constant windows return finite descriptors but need upstream quality gates.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

RATE = 2000
WINDOW = 1000
BANDS = (0, 20, 50, 100, 200, 300, 450, 1000)
LAGS = (1, 2, 5, 10, 20)
NAMES = [
    'submental.rms_uV', 'submental.mav_uV', 'submental.waveform_length_uV_per_s',
    'submental.rms_slope_uV_per_s',
    'submental.peak_abs_uV', 'submental.peak_to_peak_uV',
    'submental.median_abs_uV', 'submental.p90_abs_uV',
    'submental.crest_factor', 'submental.form_factor',
    'submental.skewness', 'submental.kurtosis',
    'submental.zero_crossing_fraction', 'submental.slope_change_fraction',
    'submental.willison_fraction', 'submental.normalized_waveform_length',
    *[f'submental.autocorrelation_lag_{lag}' for lag in LAGS],
    *[f'submental.relative_power_{lo}_{hi}_Hz' for lo, hi in zip(BANDS[:-1], BANDS[1:])],
    'submental.mean_frequency_Hz', 'submental.median_frequency_Hz',
    'submental.frequency_std_Hz', 'submental.peak_frequency_Hz',
    'submental.spectral_entropy', 'submental.spectral_flatness',
    *[f'submental.relative_rms_bin_{i}' for i in range(10)],
    'submental.envelope_cv', 'submental.envelope_slope_per_s',
    'submental.energy_centroid_fraction', 'submental.envelope_peak_fraction',
    'submental.late_energy_fraction', 'submental.energy_concentration',
]
PROVENANCE = {
    'kind': 'handcrafted_extended', 'version': 'submental-window-local-v1',
    'sample_rate_hz': RATE, 'window_samples': WINDOW, 'channels': 1,
    'units': 'uV', 'feature_count': len(NAMES),
    'centering': 'per-window mean; no session normalization',
    'spectrum': 'Welch periodic Hann 256, overlap 128, nfft 1024, no segment detrend',
    'envelope': 'ten nonoverlapping 50 ms RMS bins',
    'scope': 'public activity descriptors; no pressure labels or isolated-muscle claim',
}


def _ratio(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def features(windows):
    """Return [N, 50]; physical amplitude features retain microvolt units.

    Dimensionless shape/spectral/envelope descriptors use only within-window
    ratios. Values above 1e9 uV are rejected as unusable numeric input.
    """
    if np.iscomplexobj(windows):
        raise ValueError('real-valued EMG windows required')
    values = np.asarray(windows, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (WINDOW, 1):
        raise ValueError('extended features require [N,1000,1] at 2000 Hz')
    if not np.isfinite(values).all() or np.any(np.abs(values) > 1e9):
        raise ValueError('finite representable microvolt windows required')
    if not len(values):
        return np.empty((0, len(NAMES)), dtype=np.float64)
    x = values[:, :, 0] - values[:, :, 0].mean(axis=1, keepdims=True)
    rms = lambda a: np.sqrt(np.mean(a * a, axis=1))
    absolute = np.abs(x)
    peak = absolute.max(axis=1)
    z = _ratio(x, peak[:, None])
    zrms = rms(z)
    zmav = np.abs(z).mean(axis=1)
    standardized = _ratio(z, zrms[:, None])
    dz = np.diff(z, axis=1)
    nonzero = peak > 0
    # Ignore near-zero samples so numerical rounding at zero cannot add crossings.
    signs = np.where(z > .01 * zrms[:, None], 1, np.where(z < -.01 * zrms[:, None], -1, 0))
    previous = np.maximum.accumulate(np.where(signs != 0, np.arange(WINDOW), 0), axis=1)
    held_signs = np.take_along_axis(signs, previous, axis=1)
    columns = [
        rms(x), absolute.mean(axis=1), np.abs(np.diff(x, axis=1)).mean(axis=1) * RATE,
        (rms(x[:, 500:]) - rms(x[:, :500])) / .25,
        peak, np.ptp(x, axis=1), np.median(absolute, axis=1),
        np.quantile(absolute, .9, axis=1), _ratio(nonzero.astype(float), zrms),
        _ratio(zrms, zmav), np.mean(standardized ** 3, axis=1),
        np.mean(standardized ** 4, axis=1),
        (held_signs[:, :-1] * held_signs[:, 1:] < 0).mean(axis=1),
        ((dz[:, :-1] * dz[:, 1:] < 0)
         & (np.minimum(np.abs(dz[:, :-1]), np.abs(dz[:, 1:])) > .01 * zrms[:, None])).mean(axis=1),
        (np.abs(dz) > .1 * zrms[:, None]).mean(axis=1),
        _ratio(np.abs(dz).mean(axis=1), zrms),
    ]
    for lag in LAGS:
        a, b = z[:, :-lag], z[:, lag:]
        columns.append(_ratio(np.sum(a * b, axis=1),
                              np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))))
    frequency, power = welch(z, fs=RATE, window=np.hanning(257)[:-1], nperseg=256,
                             noverlap=128, nfft=1024, detrend=False, scaling='density', axis=1)
    power = np.ascontiguousarray(power)
    total = power.sum(axis=1)
    fractions = _ratio(power, total[:, None])
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        selected = (frequency >= lo) & ((frequency < hi) if hi < RATE / 2 else (frequency <= hi))
        columns.append(np.ascontiguousarray(fractions[:, selected]).sum(axis=1))
    mean_frequency = np.sum(fractions * frequency, axis=1)
    median_frequency = frequency[np.argmax(np.cumsum(fractions, axis=1) >= .5, axis=1)]
    tiny = np.finfo(float).tiny
    columns.extend([
        mean_frequency, median_frequency,
        np.sqrt(np.sum(fractions * (frequency - mean_frequency[:, None]) ** 2, axis=1)),
        frequency[power.argmax(axis=1)],
        -np.sum(fractions * np.log(np.maximum(fractions, tiny)), axis=1) / np.log(len(frequency)),
        _ratio(np.exp(np.log(np.maximum(power, tiny)).mean(axis=1)), power.mean(axis=1)),
    ])
    energy = np.mean(z.reshape(-1, 10, 100) ** 2, axis=2)
    envelope = np.sqrt(energy)
    relative_envelope = _ratio(envelope, zrms[:, None])
    columns.extend(relative_envelope[:, i] for i in range(10))
    energy_fraction = _ratio(energy, energy.sum(axis=1, keepdims=True))
    centers = (np.arange(10) + .5) / 10
    centered_seconds = (centers - .5) * .5
    columns.extend([
        _ratio(envelope.std(axis=1), envelope.mean(axis=1)),
        np.sum(relative_envelope * centered_seconds, axis=1) / np.sum(centered_seconds ** 2),
        np.sum(energy_fraction * centers, axis=1),
        centers[envelope.argmax(axis=1)] * nonzero,
        energy_fraction[:, 5:].sum(axis=1), np.sum(energy_fraction ** 2, axis=1),
    ])
    result = np.column_stack(columns)
    if result.shape[1] != len(NAMES) or not np.isfinite(result).all():
        raise ValueError('extended feature overflow or contract mismatch')
    return result
