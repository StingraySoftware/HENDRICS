"""Test ``HENplot`` with the tables written by the other commands."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from stingray import Lightcurve, StingrayTimeseries
from stingray.events import EventList

from astropy.modeling.models import Const1D
from astropy.table import Table
from hendrics import plot
from hendrics.io import save_as_qdp, save_events, save_lcurve, save_model, save_timeseries
from hendrics.varenergy import VarEnergySpectrum, varenergy_to_astropy_table

FREQ = np.array([0.01, 0.1, 1.0, 10.0])
LAG = np.array([-20.0, 0.1, np.nan, 0.01])
LAG_ERR = np.array([30.0, 0.05, np.nan, np.inf])


def make_varenergy(fname, **attributes):
    """Write a table as ``HENvarenergy`` does, with a band without data."""
    spectrum = VarEnergySpectrum()
    # The real spectra do not have the attributes that make no sense for them
    del spectrum.norm
    spectrum.energy_intervals = [[3.0, 5.0], [5.0, 10.0], [10.0, 30.0]]
    spectrum.spectrum = np.array([0.1, 0.2, np.nan])
    spectrum.spectrum_error = np.array([0.01, 0.02, np.nan])
    spectrum.use_pi = False
    for name, value in attributes.items():
        setattr(spectrum, name, value)
    options = {"err_specs": {"serr": [3]}} if fname.endswith(".qdp") else {}
    varenergy_to_astropy_table(spectrum).write(fname, **options)


def make_rms(fname):
    make_varenergy(fname, freq_interval=[0.1, 1], norm="frac")


def make_covariance(fname):
    make_varenergy(fname, freq_interval=[0.1, 1], norm="abs", ref_band=np.array([[3, 5]]))


def make_lag_energy(fname):
    make_varenergy(fname, freq_interval=[0.1, 1], ref_band=np.array([[0, np.inf]]))


def make_count(fname):
    make_varenergy(fname, use_pi=True)


def make_lags_qdp(fname):
    save_as_qdp([FREQ, LAG], [None, LAG_ERR], filename=fname)


def make_lags_ecsv(fname):
    """Write the main columns of the table of ``HENlags``."""
    table = Table({"frequency": FREQ, "frequency_width": FREQ / 2})
    table["time_lag"], table["time_lag_err"] = LAG, LAG_ERR
    for kind in ["raw", "intrinsic"]:
        table[f"{kind}_coherence"] = [0.9, 3.0, np.nan, 0.5]
        table[f"{kind}_coherence_err"] = 0.1
    table["intrinsic_coherence_low"] = table["intrinsic_coherence"] - 0.05
    table["intrinsic_coherence_high"] = table["intrinsic_coherence"] + 0.15
    table.write(fname)


def make_excess_variance(fname):
    time = 4e8 + np.array([100.0, 300.0, 500.0])
    save_as_qdp([time, [0.1, np.nan, 0.2]], [[100] * 3, [0.01, np.nan, 0.01]], filename=fname)


def make_phasetag(fname):
    save_as_qdp([[0.25, 0.75, 1.25, 1.75], [9, 16, 9, 16], [3, 4, 3, 4]], filename=fname)


def make_candidate(fname):
    # HENzsearch writes spaces between the columns, even if the name ends with .csv
    Table({"freq": FREQ, "stat": FREQ}).write(fname, format="ascii")


def make_color(fname):
    color = Lightcurve(
        np.arange(5) + 0.5,
        np.full(5, 0.5),
        err=np.full(5, 0.1),
        input_counts=False,
        err_dist="gauss",
        gti=[[0, 5]],
        dt=1,
    )
    color.e_intervals = np.array([3.0, 5.0, 5.0, 8.0])
    color.use_pi = False
    save_lcurve(color, fname, lctype="Color")


@pytest.mark.parametrize(
    "fname, make_file, xlabel, ylabels",
    [
        ("a_rms.ecsv", make_rms, "Energy (keV)", ["Fractional r.m.s. amplitude"]),
        # No metadata in QDP: we do not know the units
        ("a_rms.qdp", make_rms, "Energy (keV, or PI channel)", ["r.m.s. amplitude"]),
        ("a_cov.ecsv", make_covariance, "Energy (keV)", ["Covariance (counts/s)"]),
        ("a_lag.ecsv", make_lag_energy, "Energy (keV)", ["Time lag (s)"]),
        ("a_count.ecsv", make_count, "PI channel", ["Number of photons"]),
        ("a_renamed.csv", make_rms, "Energy (keV, or PI channel)", ["Spectrum"]),
        ("a_lags.qdp", make_lags_qdp, "Frequency (Hz)", ["Time lag (s)"]),
        ("a_lags.ecsv", make_lags_ecsv, "Frequency (Hz)", ["Time lag (s)", "Coherence"]),
        ("a_fvar.qdp", make_excess_variance, "Time (s from MET 400000000)", None),
        ("a_phasetag.qdp", make_phasetag, "Phase", ["Counts"]),
        ("a_cand_0.csv", make_candidate, "Frequency (Hz)", ["Statistic"]),
        ("a_color.h5", make_color, "Time (s from MET 0)", ["Color 8–5 / 5–3 keV"]),
        ("unknown.qdp", make_lags_qdp, "Column 1", ["Column 2"]),
    ],
)
def test_plot_table(tmp_path, fname, make_file, xlabel, ylabels):
    """Each type of file gives a figure with the right labels, and a file with the same data."""
    path, outfile = str(tmp_path / fname), tmp_path / "out.qdp"
    make_file(path)
    plot.main([path, "--noplot", "-o", str(outfile)])

    # The name of the figure comes from the one of the file
    assert (tmp_path / fname).with_suffix(".png").stat().st_size > 0
    axes = plt.figure(path).axes
    assert axes[-1].get_xlabel() == xlabel
    if ylabels is not None:
        assert [ax.get_ylabel() for ax in axes] == ylabels
    assert len(plot._read_qdp(outfile)) == len(plot._load_for_plot(path)[1][:])
    plt.close("all")


def test_plot_power_colors(tmp_path):
    """The three figures of the power colors are saved (``--figname`` used to do nothing)."""
    names = ["pc1", "pc1_err", "pc2", "pc2_err", "rms", "rms_err", "hue"]
    data = {name: np.array([0.1, 0.2, 0.3]) for name in names}
    colors = StingrayTimeseries(time=np.arange(3), dt=1, gti=[[-0.5, 2.5]], **data)
    fname = str(tmp_path / "a_pc.h5")
    save_timeseries(colors, fname)
    plot.main([fname, "--noplot", "--figname", str(tmp_path / "pc.png")])
    figures = sorted(f.name for f in tmp_path.glob("*.png"))
    assert figures == ["pc.png", "pc_hue.png", "pc_hue_polar.png"]
    plt.close("all")


def test_read_qdp(tmp_path):
    """Read infinite errors and more than one READ line, that Astropy does not understand."""
    fname = tmp_path / "a.qdp"
    save_as_qdp([FREQ, LAG], [FREQ / 2, LAG_ERR], filename=fname)
    table = plot._read_qdp(fname)
    assert table.colnames == ["col1", "col1_err", "col2", "col2_err"]
    for column, expected in zip(table.colnames, [FREQ, FREQ / 2, LAG, LAG_ERR]):
        assert np.array_equal(table[column], expected, equal_nan=True)


def test_robust_limits():
    """A few points with huge errors must not hide the others."""
    errors = np.array([1000, 1, 1, 1, 1])
    low, high = plot._robust_limits(np.array([500.0, 1, -1, 1, -1]), errors)
    assert -4 < low < -2 and 2 < high < 4
    assert plot._robust_limits(np.array([2.0, 1, -1, 1, -1]), errors * 0 + 1) is None


def test_logarithmic_axis_is_refused_for_lags(tmp_path, capsys):
    """Lags can be negative, so ``--ylog`` must give an error and not hide some points."""
    fname = str(tmp_path / "a_lags.qdp")
    make_lags_qdp(fname)
    with pytest.raises(SystemExit) as error:
        plot.main([fname, "--noplot", "--ylog"])
    assert error.value.code == 1


def test_axes_of_a_table(tmp_path):
    """With ``--axes``, HENplot plots any column of any table, and saves the figure."""
    fname, figure = tmp_path / "candidates.csv", tmp_path / "fig.png"
    Table({"f": FREQ, "fdot": FREQ, "power": FREQ}).write(fname)
    plot.main([str(fname), "--noplot", "--axes", "f", "power", "--figname", str(figure)])
    assert figure.exists()
    plt.close("all")


def test_files_that_cannot_be_plotted(tmp_path, caplog):
    """One line with the reason for each bad file; the good ones are plotted anyway."""
    names = [
        "events.h5",
        "model.p",
        "candidates.csv",
        "a_cov.csv",
        "notes.txt",
        "missing.h5",
        "a_rms.csv",
    ]
    files = {name: str(tmp_path / name) for name in names}
    save_events(EventList([1.0, 2.0], gti=[[0, 3]]), files["events.h5"])
    save_model(Const1D(2), files["model.p"])
    Table({"f": FREQ, "fdot": FREQ, "power": FREQ}).write(files["candidates.csv"])
    make_varenergy(files["a_cov.csv"], spectrum=np.full(3, np.nan))
    (tmp_path / "notes.txt").write_text("Hello")
    make_rms(files["a_rms.csv"])

    with pytest.raises(SystemExit) as error:
        plot.main([*files.values(), "--noplot"])
    assert error.value.code == 1

    messages = [r.getMessage() for r in caplog.records if "Cannot plot" in r.getMessage()]
    reasons = [
        "list of events",
        "is a model",
        "list of candidates",
        "are NaN",
        "not recognized",
        "not exist",
    ]
    assert len(messages) == len(reasons)
    for message, name, reason in zip(messages, names, reasons):
        assert name in message and reason in message and "\n" not in message
    assert [f.name for f in tmp_path.glob("*.png")] == ["a_rms.png"]
    plt.close("all")
