import numpy as np
import pytest

from hendrics.efsearch import fit, search_with_ffa
from hendrics.ffa import ffa_search


@pytest.mark.parametrize(
    ("pmin", "bins_per_period", "length"),
    [
        (0.0095, 256, 1),  # periods close to the true one
        (0.002789345, 128, 5),  # a wide range: the light curve is rebinned during the search
    ],
)
def test_ffa_finds_the_period(pmin, bins_per_period, length):
    """The highest peak of the search, and the fit starting from it, give the simulated period.

    The error is measured in units of 1 / length, the width of the peak in frequency.
    """
    period = 0.01
    dt = period / bins_per_period
    times = np.arange(0, length, dt)
    rng = np.random.default_rng(1234)
    counts = rng.poisson(10 + np.cos(2 * np.pi * times / period))

    per, st = ffa_search(counts, dt, pmin, 0.0105)
    #  fit_sinc wants frequencies, not periods
    freqs, stats = 1 / per[::-1], st[::-1]
    peak = freqs[np.argmax(stats)]
    model = fit(freqs, stats, peak, obs_length=length)

    assert np.abs(peak - 1 / period) < 0.2 / length
    assert np.abs(model.mean - 1 / period) < 0.2 / length


def test_ffa_vs_folding_search():
    import time

    from stingray.events import EventList
    from stingray.lightcurve import Lightcurve

    from hendrics.efsearch import folding_search

    period = 0.01
    pmin = 0.0095
    pmax = 0.0105
    dt = 10 ** int(np.log10(period)) / 256
    length = 1
    times = np.arange(0, length, dt)

    flux = 5 + 1 * np.cos(2 * np.pi * times / period)

    lc_cont = Lightcurve(times, flux, err_dist="gauss")

    ev = EventList()
    ev.simulate_times(lc_cont)
    lc = Lightcurve.make_lightcurve(ev.time, dt=dt, tstart=0, tseg=length)

    t0 = time.time()
    per, st = ffa_search(lc.counts, dt, pmin, pmax)
    t1 = time.time()
    print(f"FFA completed in {t1 - t0:.1e} s")
    t1 = time.time()
    freqs, stats, _, _ = folding_search(ev, 1 / pmax, 1 / pmin, oversample=3, nbin=128)
    t2 = time.time()
    print(f"Standard search completed in {t2 - t1:.1e} s")

    comparable_stats = np.array([st[idx] for idx in np.searchsorted(per, 1 / freqs)])
    assert (comparable_stats - stats + 127).std() < 127


def test_ffa_search_uses_z_n_n():
    """``z_n_n`` must reach the statistic, not stop at ``ffa_search``.

    The Z^2_n of pure Poisson noise is chi2-distributed with 2n degrees of
    freedom, so its mean over many trial periods is 2n.
    """
    rng = np.random.default_rng(1234)
    counts = rng.poisson(100, 4096)

    means = {}
    for n in (1, 2, 4):
        periods, stats = ffa_search(counts, 1.0, 20.0, 24.0, z_n_n=n)
        assert stats.size > 0
        means[n] = np.mean(stats)

    for n, mean in means.items():
        assert 1.5 * n < mean < 3 * n


def test_search_with_ffa_passes_n_to_the_statistic():
    """``HENzsearch --ffa -N`` used to be accepted and then ignored."""
    rng = np.random.default_rng(4321)
    times = np.sort(rng.uniform(0, 100, 20000))

    means = {}
    for n in (1, 2, 4):
        _, stats, _, _ = search_with_ffa(times, 9.0, 11.0, nbin=16, n=n)
        means[n] = np.mean(stats)

    for n, mean in means.items():
        assert 1.5 * n < mean < 3 * n
