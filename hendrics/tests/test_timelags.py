"""Test the calculation of lags and coherence."""

import os

import numpy as np
import pytest
from stingray import AveragedCrossspectrum, Crossspectrum, EventList, Lightcurve
from stingray.filters import filter_for_deadtime

from astropy.table import Table
from hendrics import rebin, sum_fspec, timelags
from hendrics.fspec import average_periodograms
from hendrics.io import HEN_FILE_EXTENSION, load_pds, save_pds
from hendrics.save_as_xspec import save_as_xspec

DT = 1 / 32
SEGMENT_SIZE = 16
DELAY = 0.01
# Two parts of a light curve of 2048 s, in bins
HALVES = [(0, 800 * 32), (800 * 32, 2048 * 32)]
SUM_COLUMNS = ["time_lag", "time_lag_err", "intrinsic_coherence", "intrinsic_coherence_err"]
COHERENCE = [
    "raw_coherence",
    "raw_coherence_err",
    "intrinsic_coherence",
    "intrinsic_coherence_err",
    "intrinsic_coherence_low",
    "intrinsic_coherence_high",
]


def simulate_light_curves(common=1.0, length=2048, seed=1, rate=1500):
    """Simulate two light curves, with a fraction of the variability in common.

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
        counts = rng.poisson(np.clip(rate * DT * (1 + 0.25 * sig), 0, None))
        light_curves.append(
            Lightcurve(
                (np.arange(n) + 0.5) * DT, counts, dt=DT, gti=[[0, length]], skip_checks=True
            )
        )
    return light_curves


def cross_spectrum(light_curves, cls=AveragedCrossspectrum):
    """Cross spectrum of two light curves."""
    kwargs = {} if cls is Crossspectrum else {"segment_size": SEGMENT_SIZE, "silent": True}
    return cls(*light_curves, norm="frac", **kwargs)


def simulate_spectrum(cls=AveragedCrossspectrum, **kwargs):
    """Cross spectrum of the light curves made by `simulate_light_curves`."""
    return cross_spectrum(simulate_light_curves(**kwargs), cls)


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


def save_spectra(folder, spectra):
    """Save cross spectra to files, and get the names of the files and the name of their sum."""
    files = [str(folder / (f"{i}_cpds" + HEN_FILE_EXTENSION)) for i in range(len(spectra))]
    for spectrum, fname in zip(spectra, files):
        save_pds(spectrum, fname)
    return files, str(folder / ("total_cpds" + HEN_FILE_EXTENSION))


@pytest.mark.parametrize("rebin_factor", [None, 4, 0.3])
def test_sum_of_two_halves(tmp_path, rebin_factor):
    """The sum of two parts of an observation has the same lags and coherence as the whole.

    The sum of rebinned spectra is the same as the rebinned sum.
    """
    light_curves = simulate_light_curves(length=2048)
    spectra = [cross_spectrum([lc.truncate(*bins) for lc in light_curves]) for bins in HALVES]
    files, total = save_spectra(tmp_path, spectra)
    if rebin_factor is not None:
        rebin.main([*files, "-r", str(rebin_factor)])
        suffix = f"_rebin{rebin_factor}" + HEN_FILE_EXTENSION
        files = [fname.replace(HEN_FILE_EXTENSION, suffix) for fname in files]
    sum_fspec.main([*files, "-o", total])
    qdp, ecsv = timelags.main([total])

    whole = cross_spectrum(light_curves)
    expected_qdp, expected = lags_from_file(whole, tmp_path / "whole", rebin_factor)
    assert np.allclose(np.genfromtxt(qdp, comments="READ").T, expected_qdp, equal_nan=True)
    table = Table.read(ecsv)
    for column in expected.colnames:
        assert np.allclose(table[column], expected[column], equal_nan=True), column

    # The numbers of photons, variances etc. are the same too, so we can change the normalization
    summed = load_pds(total)
    for spec, reference in [(summed, whole), (summed.pds1, whole.pds1), (summed.pds2, whole.pds2)]:
        for name in ["nphots", "nphots1", "nphots2", "mean", "countrate1"]:
            assert np.isclose(getattr(spec, name), getattr(reference, name)), name
    if rebin_factor is None:
        assert np.allclose(summed.to_norm("leahy").power, whole.to_norm("leahy").power)
        assert np.allclose(summed.pds1.power, whole.pds1.power, rtol=0.01)


def test_sum_of_sums(tmp_path):
    """We can add a file to a sum. If the files have the spectra of each segment, we get them all."""
    light_curves = simulate_light_curves(length=256)
    kwargs = {"segment_size": SEGMENT_SIZE, "silent": True, "save_all": True}
    spectra = [
        AveragedCrossspectrum(*[lc.truncate(i, i + 2048) for lc in light_curves], **kwargs)
        for i in range(0, 8192, 2048)
    ]
    files, total = save_spectra(tmp_path, spectra)
    once = sum_fspec.sum_fspec(files, total)
    partial = str(tmp_path / ("partial_cpds" + HEN_FILE_EXTENSION))
    sum_fspec.main([*files[:3], "-o", partial])
    sum_fspec.main([partial, files[3], "-o", total])
    twice = load_pds(total)
    for name in ["power", "unnorm_power", "power_err", "nphots", "m_files", "nphots_files"]:
        assert np.allclose(getattr(twice, name), getattr(once, name)), name
    assert np.allclose(twice.nphots_all, once.nphots_all)
    assert len(once.nphots_all) == once.m == 16


def test_errors_of_the_sum():
    """The lags and the coherence of a sum are right, and their errors are equal to the scatter.

    The files have different lengths and count rates.
    """
    results = []
    for seed in range(0, 100, 2):
        spectra = [
            simulate_spectrum(common=0.5, length=length, seed=seed + i, rate=rate).rebin(f=16)
            for i, (length, rate) in enumerate([(1024, 1500), (2048, 1000)])
        ]
        for spectrum in spectra:
            spectrum.fftlen = SEGMENT_SIZE
        tables = [timelags.lag_table(s) for s in [*spectra, average_periodograms(spectra)]]
        results.append([[table[name][:4] for name in SUM_COLUMNS] for table in tables])
    # Indices: simulation, spectrum, column, frequency
    results = np.array(results)
    lag, lag_err, coherence, coherence_err = np.moveaxis(results[:, 2], 1, 0)
    assert np.all(lag_err < results[:, 0, 1])
    assert np.all(lag_err < results[:, 1, 1])
    for value, error, truth in [(lag, lag_err, DELAY), (coherence, coherence_err, 0.25)]:
        deviations = (value - truth) / error
        assert abs(np.mean(deviations)) < 0.3
        assert np.isclose(np.std(deviations), 1, atol=0.2)


def test_sum_of_old_sums(tmp_path):
    """The old sums only averaged the normalized powers: the lags are not known.

    The other quantities in the file are from the first spectrum. A sum that contains such a file is
    not good either.
    """
    first, second = (simulate_spectrum(length=1024, seed=seed) for seed in (1, 2))
    first.power = (first.power + second.power) / 2
    first.m = 2 * first.m
    (old, recent), total = save_spectra(tmp_path, [first, second])
    with pytest.warns(UserWarning, match="old version of HENsumfspec, with wrong error bars"):
        sum_fspec.main([recent, old, "-o", total])
    good, bad = (str(tmp_path / (name + HEN_FILE_EXTENSION)) for name in ("good", "bad"))
    sum_fspec.main([recent, recent, "-o", good])
    with pytest.warns(UserWarning, match="old version of HENsumfspec, with wrong error bars"):
        sum_fspec.main([good, old, "-o", bad])

    for fname in old, total, bad:
        with pytest.warns(UserWarning, match="those of the first spectrum"):
            _, ecsv = timelags.main([fname])
        table = Table.read(ecsv)
        assert np.all(np.isnan(table["time_lag"]))
        assert np.all(np.isnan(table["intrinsic_coherence"]))
        with pytest.warns(UserWarning, match="its lags are not known"):
            save_as_xspec(fname)
        assert not os.path.exists(fname.replace(HEN_FILE_EXTENSION, "_lags_xsp.dat"))


def test_sum_without_channel_spectra(tmp_path):
    """If a file does not have the spectra of the channels, the sum does not have them.

    The lags are right, but without errors.
    """
    spectra = [simulate_spectrum(length=1024, seed=seed, rate=500 * seed) for seed in (1, 2)]
    files, total = save_spectra(tmp_path, spectra)
    # With another name: the power spectra of the first are in a folder that is not deleted
    files[1] = str(tmp_path / ("no_auxil_cpds" + HEN_FILE_EXTENSION))
    save_pds(spectra[1], files[1], no_auxil=True)
    with pytest.warns(UserWarning, match="Some of the files do not contain the power spectra"):
        sum_fspec.main([*files, "-o", total])
    assert not hasattr(load_pds(total), "pds1")
    with pytest.warns(UserWarning, match="does not contain the power spectra"):
        qdp, ecsv = timelags.main([total])
    expected = np.angle(spectra[0].unnorm_power + spectra[1].unnorm_power)
    assert np.allclose(Table.read(ecsv)["phase_lag"], expected)
    assert len(np.genfromtxt(qdp, comments="READ").T) == 2
    with pytest.warns(UserWarning, match="errors on the lags are not known"):
        save_as_xspec(total)


def test_xspec_lags_of_a_sum(tmp_path):
    """HEN2xspec and HENlags get the same lags from a sum of spectra."""
    spectra = [simulate_spectrum(length=1024, seed=seed, rate=500 * seed) for seed in (1, 2)]
    files, total = save_spectra(tmp_path, spectra)
    sum_fspec.main([*files, "-o", total])
    save_as_xspec(total)
    _, ecsv = timelags.main([total])
    table = Table.read(ecsv)
    data = np.genfromtxt(total.replace(HEN_FILE_EXTENSION, "_lags_xsp.dat")).T
    assert np.allclose(data[2], table["time_lag"] * table["frequency_width"])
    assert np.allclose(data[3], table["time_lag_err"] * table["frequency_width"])


def test_sum_with_very_different_count_rates():
    """There is a warning if the errors on the lags are not accurate."""
    spectra = [simulate_spectrum(length=256, rate=rate) for rate in (200, 1000)]
    for spectrum in spectra:
        spectrum.fftlen = SEGMENT_SIZE
    with pytest.warns(UserWarning, match="count rates of the files are very different"):
        average_periodograms(spectra)


def test_sum_with_error_bars():
    """The variance is averaged, if only one of the files has light curves with error bars.

    In the other, that contains photon counts, it is equal to the mean counts per bin.
    """
    counts, other = (simulate_spectrum(length=256, seed=seed) for seed in (1, 2))
    for spectrum in other, other.pds1, other.pds2:
        spectrum.err_dist = "gauss"
        spectrum.variance = spectrum.variance1 = spectrum.variance2 = 7.0
    counts.fftlen = other.fftlen = SEGMENT_SIZE
    total = average_periodograms([counts, other])
    assert total.err_dist == total.pds1.err_dist == "gauss"
    for i in "12":
        expected = (counts.pds1.nphots if i == "1" else counts.pds2.nphots) / counts.n / 2 + 3.5
        assert np.isclose(getattr(total, "variance" + i), expected)
        assert np.isclose(getattr(total, "pds" + i).variance, expected)
    assert np.isclose(total.variance, np.sqrt(total.variance1 * total.variance2))
