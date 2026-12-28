"""Test the fits of frequency spectra with ``HENmodel``."""

import warnings

import numpy as np
import pytest
from stingray import AveragedCrossspectrum, AveragedPowerspectrum, Lightcurve

from hendrics import io, modeling, rebin
from hendrics.io import HEN_FILE_EXTENSION

QPO_FREQUENCY, QPO_WIDTH, QPO_RMS = 3, 0.3, 0.15
NOISE_WIDTH, NOISE_RMS = 1, 0.2
MODEL = """
from astropy.modeling.models import Const1D, Lorentz1D
model = Lorentz1D({}, 0, 1) + Lorentz1D({}, 3, 0.3) + Const1D({})
"""


def _simulate_light_curves(seed=1, length=3200, dt=1 / 32, rate=500):
    """Two detectors that see the same source, with a broad noise and a quasi-periodic
    oscillation (QPO)."""
    rng = np.random.default_rng(seed)
    n = int(length / dt)
    freq = np.fft.rfftfreq(n, dt)
    signal = np.ones(n)
    for center, width, rms in [(0, NOISE_WIDTH, NOISE_RMS), (QPO_FREQUENCY, QPO_WIDTH, QPO_RMS)]:
        shape = 1 / ((freq - center) ** 2 + (width / 2) ** 2)
        noise = rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size)
        component = np.fft.irfft(noise * np.sqrt(shape), n)
        signal += rms * (component - component.mean()) / component.std()
    counts = rng.poisson(np.clip(signal, 0, None) * rate * dt, size=(2, n))
    times = (np.arange(n) + 0.5) * dt
    return [Lightcurve(times, c, dt=dt, gti=[[0, length]], skip_checks=True) for c in counts]


@pytest.fixture(scope="module")
def spectra():
    """A cross spectrum and a power spectrum with a QPO, averaged over 50 segments."""
    lc1, lc2 = _simulate_light_curves()
    options = {"segment_size": 64, "norm": "frac", "silent": True}
    return {
        "cpds": AveragedCrossspectrum(lc1, lc2, **options),
        "pds": AveragedPowerspectrum(lc1, **options),
    }


@pytest.fixture
def workdir(tmp_path, monkeypatch, spectra):
    """A folder with the files of the two spectra."""
    monkeypatch.chdir(tmp_path)
    # Otherwise, Python would load the model files of the same name written by other tests
    monkeypatch.syspath_prepend(tmp_path)
    for name, spectrum in spectra.items():
        io.save_pds(spectrum, name + HEN_FILE_EXTENSION)
    return tmp_path


@pytest.mark.parametrize("factor", [2, 0.03])
def test_errors_of_cross_spectrum_survive_rebinning(workdir, spectra, factor):
    """The fit needs the error bars and the number of averages: rebinning, files and frequency
    selections must keep them right."""
    rebin.rebin_file("cpds" + HEN_FILE_EXTENSION, factor)
    spectrum = io.load_pds(f"cpds_rebin{factor:g}{HEN_FILE_EXTENSION}")
    spectrum = spectrum.apply_mask(spectrum.freq > 1)

    m = np.ones(spectrum.freq.size) * spectrum.m
    assert spectrum.power_err.shape == spectrum.freq.shape
    assert m[-1] >= 2 * spectra["cpds"].m
    # Far from the QPO, the errors decrease as the square root of the number of averages
    noise = spectrum.freq > 6
    original = spectra["cpds"].power_err.real[spectra["cpds"].freq > 6].mean()
    expected = original * np.sqrt(spectra["cpds"].m / m[noise])
    assert np.isclose(np.mean(spectrum.power_err.real[noise] / expected), 1, atol=0.05)


# With the second set of starting values, about one fit out of four ends far from the data
@pytest.mark.parametrize("start", [(0.03, 0.02, 0.001), (0.1, 0.05, 0.01)])
def test_fit_cospectrum(workdir, start):
    """``HENmodel`` finds the broad noise and the QPO in a cospectrum, that also has negative
    values, without complaining about complex numbers."""
    np.random.seed(0)
    rebin.rebin_file("cpds" + HEN_FILE_EXTENSION, 0.03)
    (workdir / "qpo.py").write_text(MODEL.format(*start))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*complex", category=Warning)
        modeling.main_model(["cpds_rebin0.03" + HEN_FILE_EXTENSION, "-m", "qpo.py"])

    model = io.load_model("cpds_rebin0.03_bestfit.p")[0]
    assert np.isclose(np.abs(model.fwhm_0.value), NOISE_WIDTH, atol=0.2)
    assert np.isclose(model.x_0_1.value, QPO_FREQUENCY, atol=0.05)
    assert np.isclose(np.abs(model.fwhm_1.value), QPO_WIDTH, atol=0.1)
    assert np.isclose(model.amplitude_2.value, 0, atol=2e-4)


def test_fit_cross_spectrum_without_errors(workdir, spectra):
    """Lomb-Scargle cross spectra have no error bars: a clear message is better than a bad fit."""
    spectrum = spectra["cpds"].apply_mask(spectra["cpds"].freq > 1)
    spectrum.power_err = None
    io.save_pds(spectrum, "noerr" + HEN_FILE_EXTENSION)
    (workdir / "qpo.py").write_text(MODEL.format(0.03, 0.02, 0.001))
    with pytest.raises(ValueError, match="no valid error bars"):
        modeling.main_model(["noerr" + HEN_FILE_EXTENSION, "-m", "qpo.py"])
