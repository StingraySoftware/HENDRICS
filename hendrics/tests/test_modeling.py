"""Test the fits of frequency spectra with ``HENmodel``."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from stingray import AveragedCrossspectrum, AveragedPowerspectrum, Lightcurve
from stingray.modeling import fit_powerspectrum

from astropy.modeling.models import Const1D, Lorentz1D
from astropy.table import Table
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


@pytest.mark.parametrize("kind", ["cpds", "pds"])
def test_table_of_results(workdir, capsys, kind):
    """``HENmodel`` always prints the results, and saves the same ones in a text file, including
    the r.m.s. amplitude of the simulated components."""
    np.random.seed(1)
    rebin.rebin_file(kind + HEN_FILE_EXTENSION, 0.03)
    constant = 0.001 if kind == "cpds" else 0.004
    (workdir / "qpo.py").write_text(
        MODEL.format(0.03, 0.02, constant) + "model.x_0_0.fixed = True\n"
    )
    root = f"{kind}_rebin0.03"
    modeling.main_model([root + HEN_FILE_EXTENSION, "-m", "qpo.py", "--loglevel", "ERROR"])

    table = Table.read(root + "_bestfit.ecsv")
    rows = {row["name"]: row for row in table}
    # The broad noise is centered at 0, so its quality factor makes no sense
    assert [name for name in rows if name[0] in "Qr"] == ["rms_0", "Q_1", "rms_1"]
    assert rows["x_0_0"]["type"] == "fixed"
    assert np.isnan(rows["x_0_0"]["error"])
    for name, true_value in [
        ("fwhm_0", NOISE_WIDTH),
        ("rms_0", NOISE_RMS),
        ("x_0_1", QPO_FREQUENCY),
        ("Q_1", QPO_FREQUENCY / QPO_WIDTH),
        ("rms_1", QPO_RMS),
    ]:
        assert 0 < rows[name]["error"] < 0.2 * true_value
        assert np.abs(rows[name]["value"] - true_value) < 5 * rows[name]["error"]
    assert table.meta["errors_reliable"]
    assert table.meta["dof"] == table.meta["n_bins"] - 6
    assert np.isclose(table.meta["aic"], table.meta["deviance"] + 12)

    printed = capsys.readouterr().out
    assert all(f"{row['value']:.5g}" in printed for row in table)
    assert f"degrees of freedom: {table.meta['dof']}" in printed
    assert "not reliable" not in printed


@pytest.mark.parametrize(("x_0", "fwhm"), [(0, 1), (0.2, 1), (-0.3, 1), (3, 0.3), (0.5, -2)])
def test_lorentzian_integral(x_0, fwhm):
    """The formula of the area of a Lorentzian above 0 Hz, and its derivatives, agree with
    numerical calculations, also if the peak is broad and close to 0."""
    pars = np.array([0.7, x_0, fwhm])

    def integrate(pars):
        # Below and above the peak, to help the numerical integration
        split = max(pars[1], 0) + 1
        function = Lorentz1D(*pars)
        return quad(function, 0, split, epsabs=1e-11)[0] + quad(function, split, np.inf)[0]

    integral, derivatives = modeling._lorentzian_integral(*pars)
    assert np.isclose(integral, integrate(pars), rtol=1e-6)
    for shift, derivative in zip(1e-3 * np.eye(3), derivatives):
        numerical = (integrate(pars + shift) - integrate(pars - shift)) / 2e-3
        assert np.isclose(derivative, numerical, rtol=1e-3, atol=1e-5)


def test_errors_with_tied_parameters_and_negative_width(spectra):
    """The errors of the calculated quantities take into account the ties and the correlations
    between parameters, and a width with the wrong sign does not matter."""
    np.random.seed(1)
    model = Lorentz1D(0.05, 0, 1, fixed={"x_0": True}) + Lorentz1D(0.05, 3, -0.3) + Const1D(0.004)
    model.fwhm_1.tied = lambda m: -0.1 * m.x_0_1
    pds = spectra["pds"].rebin_log(0.03)
    _, res = fit_powerspectrum(pds, model)

    rows = {row["name"]: row for row in modeling._best_fit_table(res, norm="frac")}
    assert rows["fwhm_1"]["type"] == "tied"
    assert np.isclose(rows["fwhm_1"]["value"], 0.1 * rows["x_0_1"]["value"])
    assert np.isclose(rows["fwhm_1"]["error"], 0.1 * rows["x_0_1"]["error"])
    # The width is always 0.1 times the frequency: the quality factor has no errors
    assert np.isclose(rows["Q_1"]["value"], 10)
    assert np.isclose(rows["Q_1"]["error"], 0, atol=1e-6)

    # The amplitude and the width of the broad noise are correlated
    amplitude, fwhm = np.random.multivariate_normal(res.p_opt[:2], res.cov[:2, :2], 10000).T
    scatter = np.std(np.sqrt(amplitude * fwhm * np.pi / 4))
    assert np.isclose(rows["rms_0"]["error"], scatter, rtol=0.05)

    # The area has a meaning only with the right normalization
    assert "rms_0" not in modeling._best_fit_table(res, norm="leahy")["name"]


def test_unreliable_errors_are_reported(workdir, capsys):
    """With two constants, the data only know their sum: the results say that the errors are
    wrong."""
    (workdir / "two.py").write_text(
        "from astropy.modeling.models import Const1D\nmodel = Const1D(0.002) + Const1D(0.002)\n"
    )
    with pytest.warns(UserWarning, match="errors of the fit are not reliable"):
        modeling.main_model(["pds" + HEN_FILE_EXTENSION, "-m", "two.py"])
    assert "not reliable" in capsys.readouterr().out
    assert not Table.read("pds_bestfit.ecsv").meta["errors_reliable"]
