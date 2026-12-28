"""Test the calculation of lags and coherence."""

import numpy as np
import pytest
from stingray import AveragedCrossspectrum, Crossspectrum, EventList, Lightcurve
from stingray.filters import filter_for_deadtime

from astropy.table import Table
from hendrics import rebin, sum_fspec, timelags
from hendrics.io import HEN_FILE_EXTENSION, save_pds

DT = 1 / 32
SEGMENT_SIZE = 16
DELAY = 0.01
COHERENCE = [
    "raw_coherence",
    "raw_coherence_err",
    "intrinsic_coherence",
    "intrinsic_coherence_err",
    "intrinsic_coherence_low",
    "intrinsic_coherence_high",
]


def simulate_spectrum(common=1.0, length=2048, seed=1, cls=AveragedCrossspectrum):
    """Cross spectrum of two light curves, with a fraction of the variability in common.

    The common part is late by ``DELAY`` in the first light curve.
    """
    rng = np.random.default_rng(seed)
    n = int(length / DT)
    freq = np.fft.rfftfreq(n, DT)

    def noise(delay=0):
        fft = rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size)
        fft *= (1 + freq**2) ** -0.25 * np.exp(-2j * np.pi * freq * delay)
        fft[0] = 0
        return np.fft.irfft(fft, n)

    # The same random numbers, with and without the delay
    state = rng.bit_generator.state
    signal = [noise(DELAY)]
    rng.bit_generator.state = state
    signal.append(noise())

    light_curves = []
    for sig in signal:
        sig = np.sqrt(common) * sig / sig.std()
        other = noise()
        sig += np.sqrt(1 - common) * other / other.std()
        counts = rng.poisson(np.clip(1500 * DT * (1 + 0.25 * sig), 0, None))
        light_curves.append(
            Lightcurve(
                (np.arange(n) + 0.5) * DT, counts, dt=DT, gti=[[0, length]], skip_checks=True
            )
        )
    kwargs = {} if cls is Crossspectrum else {"segment_size": SEGMENT_SIZE, "silent": True}
    return cls(*light_curves, norm="frac", **kwargs)


def lags_from_file(cross, filename, rebin_factor=None, options=(), **kwargs):
    """Save a spectrum, rebin it, run HENlags, and return the arrays of the qdp and the table."""
    fname = str(filename) + "_cpds" + HEN_FILE_EXTENSION
    # As in HENfspec
    cross.lag, cross.lag_err = np.broadcast_arrays(*cross.time_lag())
    save_pds(cross, fname, **kwargs)
    if rebin_factor is not None:
        rebin.main([fname, "-r", str(rebin_factor)])
        fname = fname.replace(HEN_FILE_EXTENSION, f"_rebin{rebin_factor}" + HEN_FILE_EXTENSION)
    qdp, ecsv = timelags.main([fname, *options])
    return np.genfromtxt(qdp, comments="READ").T, Table.read(ecsv)


@pytest.mark.parametrize("rebin_factor", [None, 4, 0.3])
def test_same_results_as_stingray(tmp_path, rebin_factor):
    """HENlags on files must give the same numbers as Stingray in memory, rebinned or not."""
    cross = simulate_spectrum(length=1024)
    expected = cross
    if rebin_factor == 4:
        expected = cross.rebin(f=4)
    elif rebin_factor == 0.3:
        expected = cross.rebin_log(0.3)
    phase_lag = expected.phase_lag()
    time_lag = expected.time_lag()
    raw = expected.raw_coherence()
    intrinsic = expected.intrinsic_coherence()
    interval = expected.intrinsic_coherence(return_interval=True)

    qdp, table = lags_from_file(cross, tmp_path / "bu", rebin_factor)

    assert len(qdp) == 3
    assert np.allclose(qdp[:2], [expected.freq, time_lag[0]])
    if rebin_factor is not None:
        assert np.allclose(qdp[2], time_lag[1], equal_nan=True)

    assert np.allclose(table["frequency"], expected.freq)
    assert np.allclose(table["n_averages"], expected.m)
    assert np.allclose(table["time_lag"], time_lag[0])
    assert np.allclose(table["time_lag_err"], time_lag[1], equal_nan=True)
    assert np.allclose(table["phase_lag"], phase_lag[0])
    assert np.allclose(table["phase_lag_err"], phase_lag[1], equal_nan=True)
    for name, values in zip(COHERENCE, [*raw, *intrinsic, *interval[1:]]):
        assert np.allclose(table[name], values, equal_nan=True), name

    # The bins have no holes between them
    edges = table["frequency"] + table["frequency_width"] / 2
    assert np.allclose(np.diff(edges), table["frequency_width"][1:], atol=cross.df / 1000)

    assert table["time_lag"].unit == "s"
    assert all(table[col].description for col in table.colnames)
    assert table.meta["input_file"].startswith("bu_cpds")
    assert table.meta["instruments"] == ["unknown"]


@pytest.mark.parametrize("common,coherence", [(1, 1), (0.5, 0.25)])
def test_known_lag_and_coherence(tmp_path, common, coherence):
    """HENlags must find the delay and the coherence that were put in the simulation.

    If half of the variability is in common, the coherence is 0.5**2.
    """
    _, table = lags_from_file(simulate_spectrum(common=common), tmp_path / "bu", 0.5)
    for column, value in ("intrinsic_coherence", coherence), ("time_lag", DELAY):
        chi_squared = np.sum(((table[column] - value) / table[column + "_err"]) ** 2)
        assert chi_squared < 3 * len(table)
        assert np.all(table[column + "_err"][-5:] < value)


def test_noise_interval_with_dead_time(tmp_path):
    """With dead time, the coherence is right only if the noise is measured from the data."""
    rng = np.random.default_rng(1)
    dt, length = 1 / 64, 1024
    n = int(length / dt)
    freq = np.fft.rfftfreq(n, dt)
    fft = rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size)
    # The source is only variable below 3 Hz
    signal = np.fft.irfft(np.where((freq > 0) & (freq < 3), fft, 0), n)
    events = []
    for _ in range(2):
        counts = rng.poisson(np.clip(200 * dt * (1 + 0.3 * signal / signal.std()), 0, None))
        times = np.sort((np.repeat(np.arange(n), counts) + rng.uniform(size=counts.sum())) * dt)
        times = filter_for_deadtime(times, 0.0025)
        events.append(EventList(times, gti=[[0, length]], mjdref=55000))
    cross = AveragedCrossspectrum(*events, segment_size=16, dt=dt, norm="leahy", silent=True)

    with pytest.warns(UserWarning, match="Try again with --noise-interval"):
        _, table = lags_from_file(cross, tmp_path / "bu", 16)
    assert table["intrinsic_coherence"][0] > 2
    assert table.meta["photon_noise"] == "theoretical"

    options = ["--noise-interval", "5", "15"]
    _, table = lags_from_file(cross, tmp_path / "bu", 16, options=options)
    assert np.allclose(table["intrinsic_coherence"][:2], 1, atol=0.1)
    assert table.meta["noise_interval"] == [5, 15]

    with pytest.raises(ValueError, match="No frequencies between"):
        lags_from_file(cross, tmp_path / "bu", options=["--noise-interval", "50", "60"])


@pytest.mark.parametrize("rebin_factor", [None, 4])
def test_no_channel_spectra(tmp_path, rebin_factor):
    """Without the power spectra of the two channels, there are only lags, without errors."""
    cross = simulate_spectrum(length=1024)
    with pytest.warns(UserWarning, match="power spectra of the two channels"):
        qdp, table = lags_from_file(cross, tmp_path / "bu", rebin_factor, no_auxil=True)
    expected = cross if rebin_factor is None else cross.rebin(f=rebin_factor)
    assert np.allclose(table["time_lag"], expected.time_lag()[0])
    assert np.allclose(qdp[1], table["time_lag"])
    for name in [*COHERENCE, "time_lag_err", "phase_lag_err"]:
        assert np.all(np.isnan(table[name]))


def test_not_averaged(tmp_path):
    """A single cross spectrum has lags, but no coherence, even if it is made by one segment."""
    cross = simulate_spectrum(length=SEGMENT_SIZE, cls=Crossspectrum)
    fname = str(tmp_path / ("single_cpds" + HEN_FILE_EXTENSION))
    save_pds(cross, fname)
    with pytest.warns(UserWarning, match="not an averaged cross spectrum"):
        _, ecsv = timelags.main([fname])
    table = Table.read(ecsv)
    assert np.allclose(table["time_lag"], cross.time_lag())
    assert np.all(np.isnan(table["raw_coherence"]))

    _, table = lags_from_file(simulate_spectrum(length=SEGMENT_SIZE), tmp_path / "one")
    assert np.all(np.isfinite(table["time_lag"]))
    assert np.all(np.isnan(table["raw_coherence"]))


def test_summed_spectra(tmp_path):
    """HENsumfspec only averages the normalized powers: the lags of the sum are not known.

    The other quantities in the file are from the first spectrum.
    """
    files = []
    for seed in 1, 2:
        files.append(str(tmp_path / (f"{seed}_cpds" + HEN_FILE_EXTENSION)))
        save_pds(simulate_spectrum(length=256, seed=seed), files[-1])
    total = str(tmp_path / ("total_cpds" + HEN_FILE_EXTENSION))
    sum_fspec.main([*files, "-o", total])
    with pytest.warns(UserWarning, match="sum of more spectra"):
        _, ecsv = timelags.main([total])
    table = Table.read(ecsv)
    assert np.all(np.isnan(table["time_lag"]))
    assert np.all(np.isnan(table["intrinsic_coherence"]))
