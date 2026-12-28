"""Test the dynamical spectra, with a simulated peak that goes from 3 to 5 Hz."""

import os

import numpy as np
import pytest
from stingray import DynamicalCrossspectrum, DynamicalPowerspectrum, EventList

from astropy.table import Table
from hendrics import fspec, lcurve, rebin
from hendrics.dynspec import (
    _image_with_gaps,
    load_dynspec,
    main,
    peaks_of_pure_noise,
    plot_dynspec,
    trace_peak,
)
from hendrics.history import get_history
from hendrics.io import load_events, load_pds, save_events

START, MJDREF = 1e8, 55197.0
LENGTH, SEGMENT = 1600, 32
GTI = np.array([[0, 640], [880, LENGTH]])  # 20 + 22 segments
NSEGMENTS = 42


def true_frequency(time):
    """Frequency of the peak, in Hz, at a given number of seconds from the reference date."""
    return 3 + 2 * (time - START) / LENGTH


def make_events(rng, amplitude, instr):
    """Simulate photons, 200 per second, with a sinusoidal variation whose frequency increases."""
    time = np.sort(rng.uniform(0, LENGTH, rng.poisson(400 * LENGTH)))
    phase = 3 * time + time**2 / LENGTH
    probability = (1 + amplitude * np.cos(2 * np.pi * phase)) / 2
    good = rng.uniform(0, 1, time.size) < probability
    good &= np.any([(time > start) & (time < stop) for start, stop in GTI], axis=0)
    time = time[good]
    energy = rng.uniform(3, 30, time.size)
    return EventList(time + START, energy=energy, gti=GTI + START, mjdref=MJDREF, instr=instr)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Folder with the simulated files."""
    folder = tmp_path_factory.mktemp("dynspec")
    rng = np.random.default_rng(12)
    for name, amplitude in [("peak", 0.17), ("noise", 0)]:
        for detector in "AB":
            events = make_events(rng, amplitude, f"FPM{detector}")
            save_events(events, str(folder / f"{name}{detector}_ev.h5"))
    return folder


@pytest.fixture(autouse=True)
def run_in_folder(folder, monkeypatch):
    """All output files go in the temporary folder."""
    monkeypatch.chdir(folder)
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


OPTIONS = ["-b", "-6", "-f", str(SEGMENT), "--noplot"]


@pytest.mark.parametrize("files", [["peakA_ev.h5"], ["peakA_ev.h5", "peakB_ev.h5"]])
def test_same_as_stingray(files):
    """The powers and the times are those that Stingray calculates."""
    dynspec = load_dynspec(files, bintime=1 / 64, fftlen=SEGMENT, norm="frac")[0][0]
    cls = DynamicalPowerspectrum if len(files) == 1 else DynamicalCrossspectrum
    events = [load_events(f) for f in files]
    expected = cls(*events, segment_size=SEGMENT, sample_time=1 / 64, norm="frac")
    assert isinstance(dynspec, cls)
    assert dynspec.dyn_ps.shape[1] == NSEGMENTS
    for attr in ["dyn_ps", "freq", "time", "df", "dt", "m"]:
        assert np.allclose(getattr(dynspec, attr), getattr(expected, attr))


def test_segments_without_photons():
    """Stingray skips the segments without photons: the times of the others must stay right."""
    events = load_events("peakA_ev.h5")
    empty = (events.time > START + 2 * SEGMENT) & (events.time < START + 3 * SEGMENT)
    save_events(events.apply_mask(~empty), "hole_ev.h5")
    dynspec = load_dynspec(["hole_ev.h5"], bintime=1 / 64, fftlen=SEGMENT)[0][0]
    assert dynspec.dyn_ps.shape[1] == dynspec.time.size == NSEGMENTS - 1
    assert np.allclose(dynspec.time[1:3] - START, [1.5 * SEGMENT, 3.5 * SEGMENT])


@pytest.mark.parametrize("files", [["peakA_ev.h5"], ["peakA_ev.h5", "peakB_ev.h5"]])
def test_trace_and_shift_and_add(files):
    """The trace follows the true frequency, and the shifted sum has a narrow peak with the same
    total power as the average spectrum, that the other commands can read."""
    outroot = f"out{len(files)}"
    kind = "pds" if len(files) == 1 else "cpds"
    args = [*files, *OPTIONS, "--trace", "2", "6", "--shift-and-add", "-o", outroot]
    assert main(args) is None
    assert os.path.exists(f"{outroot}_dynspec.png")

    trace = Table.read(f"{outroot}_trace.ecsv")
    assert len(trace) == NSEGMENTS
    assert np.count_nonzero(trace["detected"]) > 0.9 * NSEGMENTS
    frequency = np.array(trace["frequency"])
    assert np.array_equal(np.isnan(frequency), ~trace["detected"])
    assert np.nanmax(np.abs(frequency - true_frequency(trace["time"]))) < 2 / SEGMENT
    assert np.allclose((trace["mjd"] - MJDREF) * 86400, trace["time"], atol=1e-3)

    summed_file = f"{outroot}_shiftadd_{kind}.h5"
    summed = load_pds(summed_file)
    assert summed.m == NSEGMENTS
    assert summed.norm == "leahy"
    assert np.isclose(summed.df, 1 / SEGMENT)
    assert np.allclose(np.diff(summed.freq), summed.df)

    center = np.mean(trace["peak_frequency"])
    peak = np.abs(summed.freq - center) < 0.1
    assert np.abs(summed.freq[np.argmax(summed.power.real)] - center) < 1.5 * summed.df

    # The error bars are as large as the scatter of the noise
    noise = np.abs(summed.freq - center) > 0.3
    ratio = np.std(summed.power.real[noise]) / np.median(summed.power_err.real[noise])
    assert 0.7 < ratio < 1.3

    # Power above the noise: it is spread from 3 to 5 Hz in the average
    level = 2 if kind == "pds" else 0
    dynspec = load_dynspec(files, bintime=1 / 64, fftlen=SEGMENT)[0][0]
    spread = (dynspec.freq > 2.8) & (dynspec.freq < 5.2)
    total = np.sum(np.mean(dynspec.dyn_ps.real, axis=1)[spread] - level)
    assert np.isclose(np.sum(summed.power.real[peak] - level), total, rtol=0.15)

    rebin.main([summed_file, "-r", "2"])
    assert load_pds(f"{outroot}_shiftadd_{kind}_rebin2.h5").m == 2 * NSEGMENTS


def test_noise_is_not_a_detection(capsys):
    """Pure noise gives almost no detections. Shift-and-add creates a peak, as high as we warn."""
    main(["noiseA_ev.h5", *OPTIONS, "--trace", "2", "6", "--shift-and-add"])
    assert "Shift-and-add aligns the highest peaks" in capsys.readouterr().err
    trace = Table.read("noiseA_trace.ecsv")
    assert np.count_nonzero(trace["detected"]) <= 3
    assert np.count_nonzero(np.isnan(trace["frequency"])) >= NSEGMENTS - 3
    height = np.max(load_pds("noiseA_shiftadd_pds.h5").power) / 2
    assert np.isclose(height, trace.meta["peak_power_of_pure_noise"], rtol=0.2)


@pytest.mark.parametrize("cross", [False, True])
def test_false_alarm_probability(cross):
    """The threshold is right also for averaged powers, and with smoothing."""
    options = {"m": 4, "smooth_bins": 3, "cross": cross}
    threshold, _ = peaks_of_pure_noise(100, **options)
    # Independent simulation, with the tools of the real analysis
    rng = np.random.default_rng(543)
    real, imag = rng.normal(size=(2, 2, 4, 3000, 100)) / np.sqrt(2)
    amplitudes = real + 1j * imag
    other = amplitudes[1] if cross else amplitudes[0]
    powers = np.mean(amplitudes[0] * np.conj(other), axis=0).T
    dynspec = DynamicalCrossspectrum() if cross else DynamicalPowerspectrum()
    dynspec.dyn_ps = powers if cross else powers.real
    dynspec.freq, dynspec.df, dynspec.m = np.arange(1.0, 101), 1.0, 4
    dynspec.time, dynspec.dt, dynspec.norm = np.arange(3000.0), 1.0, "none"
    trace = trace_peak(dynspec, 0, 101, smooth_bins=3)
    assert np.isclose(trace.meta["strength_threshold"], threshold)
    assert 10 <= np.count_nonzero(trace["detected"]) <= 55  # 30 expected


def test_rebin_and_gaps():
    """Averages in time never cross the gap, and the gap is empty in the image."""
    dynspec = load_dynspec(["peakA_ev.h5"], bintime=1 / 64, fftlen=SEGMENT)[0][0]
    rebinned = dynspec.rebin_time(3 * SEGMENT)
    edges, image = _image_with_gaps(rebinned)
    # 20 and 22 segments: 6 and 7 groups of 3, and 2 + 1 segments are left over
    assert image.shape == (dynspec.freq.size, 6 + 1 + 7)
    assert np.all(np.isnan(image[:, 6]))
    assert np.count_nonzero(np.isnan(image[0])) == 1
    assert np.allclose(edges[[0, 6, 7, -1]] - START, [0, 576, 880, 880 + 7 * 96])

    main(["peakA_ev.h5", *OPTIONS, "--rebin-time", "3", "--rebin-freq", "2", "--trace", "2", "6"])
    trace = Table.read("peakA_trace.ecsv")
    assert len(trace) == 13
    assert np.isclose(trace.meta["frequency_resolution"], 2 / SEGMENT)
    assert np.all(trace["detected"])


def test_plot():
    """The plot shows the chosen frequencies, on a logarithmic axis, from the start."""
    dynspec = load_dynspec(["peakA_ev.h5"], bintime=1 / 64, fftlen=SEGMENT)[0][0]
    fig = plot_dynspec(dynspec, mjdref=MJDREF, freq_interval=[1, 8], freq_log=True)
    ax = fig.axes[0]
    assert ax.get_yscale() == "log"
    assert np.allclose(ax.get_ylim(), [1, 8], atol=1 / SEGMENT)
    assert np.allclose(ax.get_xlim(), [0, LENGTH])
    assert f"MJD {MJDREF + START / 86400:.5f}" in ax.get_xlabel()


def test_plot_extended_precision():
    """On Linux times can have extended precision, but old versions of Matplotlib refuse it."""
    dynspec = DynamicalPowerspectrum()
    dynspec.gti = np.array([[0, 30]], dtype=np.longdouble) + START
    dynspec.time = np.array([5, 15, 25], dtype=np.longdouble) + START
    dynspec.freq = np.arange(1.0, 5)
    dynspec.dyn_ps = np.random.default_rng(1).exponential(2, (4, 3))
    dynspec.dt, dynspec.df, dynspec.norm = 10, 1, "leahy"
    fig = plot_dynspec(dynspec)
    image = fig.axes[0].collections[0]
    assert image.get_coordinates().dtype == np.float64
    assert np.allclose(image.get_coordinates()[0, :, 0], [0, 10, 20, 30])


@pytest.mark.parametrize("factor", [1, 2])
def test_input_from_fspec(factor):
    """The files saved by HENfspec --save-dyn, also after HENrebin, give the same results as the events."""
    fspec.main(["peakA_ev.h5", "peakB_ev.h5", "-b", "-4", "-f", str(SEGMENT), "--save-dyn"])
    root = f"_0d0625_{SEGMENT}_leahy_"
    suffix = ""
    if factor > 1:
        rebin.main([f"peakA{root}pds.h5", f"peak{root}cpds.h5", "-r", str(factor)])
        suffix = f"_rebin{factor}"
    options = {"bintime": 1 / 16, "fftlen": SEGMENT}
    for files, spectrum in [
        (["peakA_ev.h5"], f"peakA{root}pds{suffix}.h5"),
        (["peakA_ev.h5", "peakB_ev.h5"], f"peak{root}cpds{suffix}.h5"),
    ]:
        expected = load_dynspec(files, **options)[0][0]
        expected = expected.rebin_frequency(factor / SEGMENT)
        dynspec = load_dynspec([spectrum])[0][0]
        for attr in ["dyn_ps", "freq", "time", "df", "m"]:
            assert np.allclose(getattr(dynspec, attr), getattr(expected, attr))

    trace = ["--noplot", "--trace", "2", "6", "--shift-and-add"]
    main([f"peakA{root}pds{suffix}.h5", *trace, "-o", "saved"])
    summed = load_pds("saved_shiftadd_pds.h5")
    assert summed.m == NSEGMENTS * factor
    # The history of the file starts from the one of the input file
    commands = [line.split(" | ")[-1].split()[0] for line in get_history(summed)]
    rebinned = ["HENrebin"] if factor > 1 else []
    assert commands[1:] == ["HENfspec", *rebinned, "HENdynspec"]
    with pytest.raises(ValueError, match="start from the two event files"):
        main([f"peak{root}cpds{suffix}.h5", *trace])
    with pytest.raises(ValueError, match="already a spectrum"):
        main([f"peakA{root}pds.h5", "--noplot", "--emin", "3"])


def test_input_without_segments():
    """If the file does not have the single spectra, tell what to do."""
    fspec.main(["noiseA_ev.h5", "-b", "-6", "-f", "64"])
    with pytest.raises(ValueError, match="start from the event file"):
        main(["noiseA_0d015625_64_leahy_pds.h5", "--noplot"])


def test_input_light_curve():
    """Light curves give the same results as events."""
    lcurve.main(["peakA_ev.h5", "-b", "-6", "-o", "curve_lc.h5"])
    dynspec = load_dynspec(["curve_lc.h5"], fftlen=SEGMENT)[0][0]
    expected = load_dynspec(["peakA_ev.h5"], bintime=1 / 64, fftlen=SEGMENT)[0][0]
    assert np.allclose(dynspec.time, expected.time)
    assert np.allclose(dynspec.dyn_ps, expected.dyn_ps, rtol=1e-3, atol=1e-2)
    with pytest.raises(ValueError, match="same type"):
        load_dynspec(["curve_lc.h5", "peakA_ev.h5"])


@pytest.mark.parametrize(
    "args",
    [["--shift-and-add"], ["--trace", "5", "2"], ["--rebin-time", "0"], ["-f", "0"], ["b", "c"]],
)
def test_wrong_options(args):
    """Wrong options stop the program with an error exit code."""
    with pytest.raises(SystemExit) as error:
        main(["peakA_ev.h5", *args])
    assert error.value.code == 2


def test_trace_interval_too_narrow():
    """With few frequencies, the noise around the peak cannot be measured."""
    with pytest.raises(ValueError, match="use a wider interval"):
        main(["peakA_ev.h5", *OPTIONS, "--trace", "3", "3.1"])
