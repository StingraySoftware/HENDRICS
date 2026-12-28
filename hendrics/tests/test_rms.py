"""Test the measurement of the r.m.s. from the spectra."""

import numpy as np
import pytest
from stingray import AveragedCrossspectrum, AveragedPowerspectrum, Lightcurve
from stingray.lombscargle import LombScarglePowerspectrum

from astropy.table import Table
from hendrics.io import HEN_FILE_EXTENSION, load_pds, save_lcurve, save_pds
from hendrics.rms import main, measure_rms
from hendrics.sum_fspec import sum_fspec

DT = 1 / 32
SEGMENT = 16
RATE = 100


def simulate_lcs(rng, rms=0.0, sine=0.0, n_lcs=1, n_segments=40, rate=RATE):
    """Light curves with random variability between 2.2 and 3.8 Hz, and a sinusoid at 3 Hz."""
    n = int(n_segments * SEGMENT / DT)
    freq = np.fft.rfftfreq(n, DT)
    good = np.abs(freq - 3) < 0.8
    amplitude = rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size)
    flux = 1 + np.fft.irfft(good * amplitude, n) * rms * n / 2 / np.sqrt(good.sum())
    # The frequency is not at the center of a bin of the spectrum
    flux *= 1 + sine * np.sin(2 * np.pi * 3.02 * np.arange(n) * DT)
    return [
        Lightcurve(
            (np.arange(n) + 0.5) * DT,
            rng.poisson(np.clip(flux, 0, None) * rate * DT),
            dt=DT,
            gti=[[0, n * DT]],
            skip_checks=True,
        )
        for _ in range(n_lcs)
    ]


def spectrum(lcs, norm="leahy"):
    """Power spectrum of a light curve, or cross spectrum of two."""
    cls = AveragedPowerspectrum if len(lcs) == 1 else AveragedCrossspectrum
    return cls(*lcs, segment_size=SEGMENT, norm=norm, silent=True)


@pytest.fixture(scope="module")
def variable_lcs():
    return simulate_lcs(np.random.default_rng(3), rms=0.2, n_lcs=2)


@pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
@pytest.mark.parametrize("n_lcs", [1, 2])
def test_known_rms_in_all_units(variable_lcs, norm, n_lcs):
    """We find the true r.m.s., the same in all units, and with or without rebinning."""
    spec = spectrum(variable_lcs[:n_lcs], norm)
    results = measure_rms(spec, 2, 4)
    assert results["detected"]
    assert np.isnan(results["rms_upper_limit"])
    assert abs(results["rms"] - 0.2) < 4 * results["rms_err"]
    assert np.isclose(results["rms"], measure_rms(spectrum(variable_lcs[:n_lcs]), 2, 4)["rms"])

    for rebinned in (spec.rebin(f=4), spec.rebin_log(0.05)):
        new = measure_rms(rebinned, 2, 4)
        assert np.isclose(new["rms"], results["rms"], rtol=0.02)
        assert np.isclose(new["rms_err"], results["rms_err"], rtol=0.1)

    # As in the files of HENparfspec
    spec.df = None
    assert measure_rms(spec, 2, 4)["rms"] == results["rms"]


def test_same_result_as_stingray(variable_lcs):
    """If the interval starts and ends at the edges of the bins, Stingray gives the same r.m.s."""
    spec = spectrum(variable_lcs[:1])
    half = spec.df / 2
    results = measure_rms(spec, 2 - half, 4 + half)
    rms, rms_err = spec.compute_rms(2, 4)
    assert np.isclose(results["rms"], rms)
    assert np.isclose(results["rms_err"], rms_err, rtol=0.02)


def test_nearby_intervals_add_up(variable_lcs):
    """A bin between two intervals is divided between them: nothing is lost or counted twice."""
    spec = spectrum(variable_lcs[:1]).rebin_log(0.1)
    total, low, high = (
        measure_rms(spec, *f)["rms"] for f in ([2.3, 3.7], [2.3, 3.03], [3.03, 3.7])
    )
    assert np.isclose(low**2 + high**2, total**2)


@pytest.mark.parametrize(
    ("n_lcs", "noise_interval"), [(1, None), (1, (8, 15)), (2, None)], ids=["pds", "noise", "cross"]
)
def test_errors_and_upper_limits(n_lcs, noise_interval):
    """In many simulations, the errors agree with the scatter and the limits with the confidence."""
    rng = np.random.default_rng(1)
    true_rms = 0.06
    # The high threshold gives the upper limit also if the signal is detected
    results = [
        measure_rms(
            spectrum(simulate_lcs(rng, true_rms, n_lcs=n_lcs)), 2, 4, noise_interval, threshold=1e9
        )
        for _ in range(200)
    ]
    rms, err, limit = (
        np.array([r[key] for r in results]) for key in ("rms", "rms_err", "rms_upper_limit")
    )
    assert abs(np.nanmean(rms) - true_rms) < 0.004
    assert 0.8 < np.nanstd(rms) / np.nanmedian(err) < 1.25
    assert 0.9 < np.mean(limit > true_rms) < 0.99


def test_only_noise():
    """With only noise, there is no detection and the significance has standard deviation 1."""
    rng = np.random.default_rng(2)
    results = [measure_rms(spectrum(simulate_lcs(rng)), 2, 4) for _ in range(100)]
    significance = np.array([r["significance"] for r in results])
    assert abs(significance.mean()) < 0.4
    assert 0.8 < significance.std() < 1.2
    assert np.mean([r["detected"] for r in results]) < 0.05
    for r in results:
        assert r["detected"] or r["rms_upper_limit"] > 0


def test_upper_limit_on_a_sinusoid():
    """The limit on a sinusoid is also right if many bins were joined, which dilutes the signal."""
    rng = np.random.default_rng(1)
    amplitude = 0.05
    good = []
    for _ in range(100):
        spec = spectrum(simulate_lcs(rng, sine=amplitude))
        for this_spec in (spec, spec.rebin(f=4), spec.rebin_log(0.05)):
            results = measure_rms(this_spec, 2.9, 3.1, threshold=1e9)
            good.append(results["sine_upper_limit"] > amplitude)
    assert np.mean(good) > 0.9


def test_wrong_noise_level(variable_lcs):
    """If the noise is lower than in theory (dead time), we have to measure it."""
    spec = spectrum(variable_lcs[:1])
    expected = measure_rms(spec, 2, 4, noise_interval=(8, 15))
    spec.power = spec.power * 0.5
    results = measure_rms(spec, 9, 12)
    assert results["significance"] < -3
    assert not results["detected"]
    assert np.isnan(results["rms_upper_limit"])

    results = measure_rms(spec, 2, 4, noise_interval=(8, 15))
    assert np.isclose(results["noise_level"], expected["noise_level"] / 2)
    assert np.isclose(results["rms"], expected["rms"] / np.sqrt(2))


def test_command(variable_lcs, tmp_path):
    """The command saves one row per file and interval, in a table that Astropy can read."""
    files = [str(tmp_path / (name + HEN_FILE_EXTENSION)) for name in ("pds", "cpds")]
    save_pds(spectrum(variable_lcs[:1]).rebin_log(0.05), files[0])
    save_pds(spectrum(variable_lcs), files[1])
    out = str(tmp_path / "out.ecsv")
    intervals = ["-f", "2", "4", "10", "12"]
    assert main([*files, *intervals, "--noise-interval", "8", "15", "-o", out]) is None

    table = Table.read(out)
    assert list(table["file"]) == [files[0]] * 2 + [files[1]] * 2
    assert np.allclose(table["fmin"], [2, 10, 2, 10])
    assert list(table["detected"]) == [True, False, True, False]
    assert np.allclose(table["rms"][[0, 2]], 0.2, atol=0.02)
    assert np.all(np.isfinite(table["rms_upper_limit"][[1, 3]]))
    assert np.allclose(table["noise_level"][2:], 0)
    assert table.meta == {"confidence": 0.95, "threshold": 3.0, "noise_interval": [8.0, 15.0]}


def test_refused_files(variable_lcs, tmp_path):
    """If the calculation would be wrong, there is a message instead of a number."""

    def refused(name, message, interval=("2", "4")):
        out = tmp_path / "out.ecsv"
        with pytest.raises(SystemExit, match=message):
            main([str(tmp_path / (name + HEN_FILE_EXTENSION)), "-f", *interval, "-o", str(out)])
        assert not out.exists()

    def path(name):
        return str(tmp_path / (name + HEN_FILE_EXTENSION))

    save_lcurve(variable_lcs[0], path("lc"))
    refused("lc", "not a power spectrum")

    save_pds(spectrum(variable_lcs[:1]), path("pds"))
    refused("pds", "not a valid frequency interval", ("4", "2"))
    refused("pds", "no data between", ("40", "50"))

    lc = simulate_lcs(np.random.default_rng(1), n_segments=2)[0]
    lomb = LombScarglePowerspectrum(lc, norm="leahy")
    lomb.instr = "unknown"
    save_pds(lomb, path("ls"))
    refused("ls", "Lomb-Scargle")

    cross = spectrum(variable_lcs)
    save_pds(cross, path("cpds"))
    save_pds(cross, path("no_auxil"), no_auxil=True)
    refused("no_auxil", "no-auxil")

    # Old versions of HENsumfspec only averaged the power
    cross.m = 2 * cross.m
    save_pds(cross, path("sum"))
    refused("sum", "old version of HENsumfspec")


@pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
@pytest.mark.parametrize("n_lcs", [1, 2])
def test_sum_of_files_with_different_count_rates(tmp_path, norm, n_lcs):
    """The r.m.s. and the noise level are right in the sum of files with different count rates."""
    rng = np.random.default_rng(5)
    files = [str(tmp_path / (name + HEN_FILE_EXTENSION)) for name in ("a", "b", "sum")]
    for fname, rate, n_segments in zip(files, (50, 200), (240, 80)):
        lcs = simulate_lcs(rng, rms=0.2, n_lcs=n_lcs, n_segments=n_segments, rate=rate)
        save_pds(spectrum(lcs, norm), fname)
    spec = sum_fspec(files[:2], files[2])
    results = measure_rms(load_pds(files[2]), 2, 4)
    assert results["detected"]
    assert abs(results["rms"] - 0.2) < 4 * results["rms_err"]
    assert results["rms_err"] < 0.01

    noise = np.mean(np.real(spec.power)[spec.freq > 5])
    if n_lcs == 1:
        assert np.isclose(results["noise_level"], noise, rtol=0.02)


def test_old_sum_of_power_spectra(variable_lcs, caplog):
    """There is a warning if only the powers were averaged, as in old versions of HENsumfspec."""
    first, second = (spectrum([lc]) for lc in variable_lcs)
    first.power = (first.power + second.power) / 2
    measure_rms(first, 2, 4)
    assert "old version of HENsumfspec" in caplog.text
