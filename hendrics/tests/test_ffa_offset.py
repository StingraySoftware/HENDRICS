"""Tests for the systematic peak offset of the Fast Folding Algorithm search.

The FFA labels each trial row with a period that is slightly too short when the
true period is not a whole number of bins, so the peak drifts away from the true
frequency in proportion to the number of cycles. These tests use noise-free
sinusoids, so any offset is due to the algorithm and not to Poisson noise.
"""

import numpy as np

from hendrics.ffa import ffa, ffa_search


def _comb_counts(period_bins, n_cycles):
    """Noise-free sinusoid with a given period, in bins of width 1."""
    n = round(n_cycles * period_bins)
    t = np.arange(n) + 0.5
    return 1 + 0.5 * np.cos(2 * np.pi * t / period_bins)


def test_ffa_peak_offset_small_for_long_data():
    """A noise-free sinusoid must be found within 0.2/T, even with 2000 cycles.

    With 16 bins per period and a period of 16.5 bins (the worst case, x = 0.5),
    the uncorrected peak sits about 1.8/T away from the true frequency.
    """
    f_true = 10.0
    t_len = 200.0
    nbin = 16
    sqrt_ratio = 16.5 / nbin
    f_min = f_true / sqrt_ratio
    f_max = f_true * sqrt_ratio
    p_min, p_max = 1 / f_max, 1 / f_min
    dt = p_min / nbin
    n_bins = int(np.rint(t_len / dt))
    dt = t_len / n_bins
    t = (np.arange(n_bins) + 0.5) * dt
    counts = 1 + 0.5 * np.cos(2 * np.pi * f_true * t)

    periods, stats = ffa_search(counts, dt, p_min, p_max, z_n_n=1)
    f_peak = 1 / periods[np.argmax(stats)]
    assert abs((f_peak - f_true) * t_len) < 0.2


def test_ffa_whole_bin_period_is_exact():
    """Trial periods that are whole numbers of bins must keep their exact labels.

    The correction is zero when the fractional part of the period is zero, so
    a noise-free comb with a period of 17 bins must be found at exactly 17.
    """
    counts = _comb_counts(17.0, 200)
    labels, stats = ffa(counts, 17, z_n_n=1)
    assert labels[0] == 17.0
    assert labels[np.argmax(stats)] == 17.0


def test_search_with_ffa_accepts_python_floats():
    """search_with_ffa must accept t0 and t1 given as plain Python floats.

    Before the fix, the length was computed with ``.astype``, which only NumPy
    numbers have, so explicit Python float bounds raised an AttributeError.
    """
    from hendrics.efsearch import search_with_ffa

    times = np.sort(np.random.default_rng(1).uniform(0, 20, 500))
    freqs, stats, _, length = search_with_ffa(times, 9.0, 11.0, nbin=16, t0=0.0, t1=20.0)
    assert np.isclose(length, 20.0)
    assert freqs.size == stats.size > 0
