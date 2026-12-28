# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Test a full run of the codes from the command line."""

import os

import numpy as np
import pytest
from stingray.events import EventList
from stingray.lightcurve import Lightcurve

from astropy import log
from hendrics import calibrate, colors, io, lcurve, plot, read_events
from hendrics.tests import _dummy_par

from . import cleanup_test_dir

try:
    FileNotFoundError
except NameError:
    FileNotFoundError = IOError

HEN_FILE_EXTENSION = io.HEN_FILE_EXTENSION

log.setLevel("DEBUG")
# log.basicConfig(filename='HEN.log', level=log.DEBUG, filemode='w')


@pytest.mark.parametrize("lc_dt", [10, 50])
def test_plot_hid_with_gaps(tmp_path, lc_dt):
    """The diagram contains ratios and count rates, matched in time also after a gap.

    Color bins restart at each GTI, light curve bins do not. The rate increases linearly, so
    we know its value in each color bin; the light curve is empty in the gap. A color is NaN if
    there are no photons in one of the bands: that bin is not in the diagram.
    """
    gti = np.array([[0.0, 1000], [1530, 2600]])

    color_time = np.concatenate([np.arange(25.0, 1000, 50), np.arange(1555.0, 2570, 50)])
    ratio = 0.4 + color_time / 1e5
    no_photons = 5
    ratio[no_photons] = np.nan
    color = Lightcurve(
        color_time,
        ratio,
        err=ratio / 10,
        input_counts=False,
        err_dist="gauss",
        gti=gti,
        dt=50,
        skip_checks=True,
    )
    color.e_intervals = np.array([3.0, 5, 5, 8])

    lc_time = np.arange(lc_dt / 2, 2600, lc_dt)
    rate = 1 + lc_time / 1000
    rate[(lc_time > 1000) & (lc_time < 1530)] = 0
    lc = Lightcurve(lc_time, rate * lc_dt, err=np.sqrt(rate * lc_dt), gti=gti, dt=lc_dt)

    color_file = str(tmp_path / ("color" + HEN_FILE_EXTENSION))
    lc_file = str(tmp_path / ("lc" + HEN_FILE_EXTENSION))
    qdp_file = str(tmp_path / "hid.qdp")
    io.save_lcurve(color, color_file, lctype="Color")
    io.save_lcurve(lc, lc_file)
    figname = str(tmp_path / "hid.png")
    plot.main([color_file, lc_file, "--HID", "--noplot", "--figname", figname, "-o", qdp_file])

    x, xerr, y, yerr = np.genfromtxt(qdp_file, skip_header=2).T
    color_time, ratio = np.delete(color_time, no_photons), np.delete(ratio, no_photons)
    assert np.allclose(x, ratio)
    assert np.allclose(xerr, ratio / 10)
    # The first color bin after the gap is only in part inside a light curve bin
    assert np.allclose(y, 1 + color_time / 1000, atol=0.026)
    # The error is that of the photons in 50 s, whatever the bins of the light curve
    assert np.allclose(yerr, np.sqrt(y / 50), rtol=0.3)


@pytest.mark.parametrize("second_file", [(5000, 1), (0, np.nan)])
def test_plot_color_no_common_time(tmp_path, second_file):
    """The error is clear if the times are different, or if one file has no valid data."""
    files = []
    for i, (start, value) in enumerate([(0, 1), second_file]):
        files.append(str(tmp_path / f"lc{i}{HEN_FILE_EXTENSION}"))
        time = start + np.arange(5.0, 100, 10)
        lc = Lightcurve(
            time, np.full(10, value), gti=[[start, start + 100]], dt=10, skip_checks=True
        )
        io.save_lcurve(lc, files[-1])
    with pytest.raises(ValueError, match="no good time in common"):
        plot.main([*files, "--HID", "--noplot", "--figname", str(tmp_path / "hid.png")])


def _save_events(fname, soft, hard, gti):
    """Save an event file, with these times of the photons at 4 keV (soft) and at 6 keV (hard)."""
    time = np.concatenate([soft, hard])
    energy = np.repeat([4.0, 6.0], [len(soft), len(hard)])
    order = np.argsort(time)
    events = EventList(time[order], energy=energy[order], gti=gti, mjdref=55197)
    io.save_events(events, str(fname))
    return str(fname)


def _run_colors(event_file, *options):
    """Run HENcolors. Get the color, or None if there is no output."""
    outfile = event_file.replace("_ev", "_color")
    colors.main([event_file, "-e", "3", "5", "5", "10", "-b", "10", "-o", outfile, *options])
    return io.load_lcurve(outfile) if os.path.exists(outfile) else None


def test_colors_bright_source(tmp_path):
    """With enough photons, all bins are as long as the user wants, from the start of each GTI."""
    time = np.arange(0.05, 100, 0.1)
    ev_file = _save_events(
        tmp_path / f"a_ev{HEN_FILE_EXTENSION}", time, time[::2], [[0, 45], [50, 80]]
    )
    color = _run_colors(ev_file)
    assert color.dt == 10
    assert np.allclose(color.time, [5, 15, 25, 35, 55, 65, 75])
    assert np.allclose(color.countrate, 0.5)
    assert np.allclose(color.countrate_err, 0.5 * np.sqrt(1 / 100 + 1 / 50))


def test_colors_join_bins(tmp_path, caplog):
    """Bins are joined until both bands have enough photons, also over a gap if needed.

    There is a soft photon per second. The hard ones are one per second in the first 20 s, and
    then one every 5 s: two bins of 10 s, and then bins of 50 s.
    """
    gti = [[0, 100], [200, 215], [300, 400]]
    soft = np.arange(0.5, 400, 1)
    hard = np.concatenate([np.arange(0.5, 20, 1), np.arange(22, 400, 5)])
    ev_file = _save_events(tmp_path / f"a_ev{HEN_FILE_EXTENSION}", soft, hard, gti)
    color = _run_colors(ev_file, "--min-counts", "10")
    start, stop = color.time - color.dt / 2, color.time + color.dt / 2
    # The last 30 s of the first GTI are part of the bin before. The bin that starts at 200 s
    # needs photons from the next GTI. The last photons are not enough for a bin.
    assert np.allclose(start, [0, 10, 20, 200, 340])
    assert np.allclose(stop, [10, 20, 100, 340, 400])
    n_soft = np.array([10, 10, 80, 55, 60])
    n_hard = np.array([10, 10, 16, 11, 12])
    assert np.allclose(color.countrate, n_hard / n_soft)
    assert "up to 140 s" in caplog.text


@pytest.mark.parametrize("n_hard", [0, 1, 19])
def test_colors_not_enough_photons(tmp_path, caplog, n_hard):
    """There is a warning, and no file, if all the photons are not enough for one bin."""
    ev_file = _save_events(
        tmp_path / f"a_ev{HEN_FILE_EXTENSION}",
        np.arange(0.5, 100),
        np.arange(n_hard) * 5 + 0.2,
        [[0, 100]],
    )
    assert _run_colors(ev_file) is None
    assert "not enough photons" in caplog.text
    assert f"100 at 3-5 keV and {n_hard} at 5-10 keV" in caplog.text


def test_colors_short_intervals(tmp_path, caplog):
    """There is a warning, and no file, if no good time interval is as long as a bin."""
    time = np.arange(0.05, 100, 0.1)
    ev_file = _save_events(tmp_path / f"a_ev{HEN_FILE_EXTENSION}", time, time, [[0, 8], [20, 29]])
    assert _run_colors(ev_file) is None
    assert "no good time interval is as long as 10 s" in caplog.text


def test_colors_fixed_bins(tmp_path, caplog):
    """With --min-counts 0 all bins have the same length, also those without photons."""
    soft, hard = [1.0, 2, 11, 31, 32], [3.0, 33, 34, 35]
    ev_file = _save_events(tmp_path / f"a_ev{HEN_FILE_EXTENSION}", soft, hard, [[0, 45]])
    color = _run_colors(ev_file, "--min-counts", "0")
    assert color.dt == 10
    assert np.allclose(color.time, [5, 15, 25, 35])
    assert np.allclose(color.countrate, [0.5, np.nan, np.nan, 1.5], equal_nan=True)

    ev_file = _save_events(tmp_path / f"b_ev{HEN_FILE_EXTENSION}", soft, [], [[0, 45]])
    assert _run_colors(ev_file, "--min-counts", "0") is None
    assert "not enough photons" in caplog.text


def test_colors_wrong_min_counts(tmp_path, capsys):
    """A negative number of photons makes no sense."""
    with pytest.raises(SystemExit):
        colors.main(["a_ev.h5", "-e", "3", "5", "5", "10", "--min-counts", "-1"])
    assert "--min-counts" in capsys.readouterr().err


def test_colors_errors(tmp_path):
    """The error bars are equal to the scatter of the colors, if the source is constant."""
    rng = np.random.default_rng(1)
    soft, hard = (np.sort(rng.uniform(0, 50000, n)) for n in (500_000, 250_000))
    ev_file = _save_events(tmp_path / f"a_ev{HEN_FILE_EXTENSION}", soft, hard, [[0, 50000]])
    color = _run_colors(ev_file)
    residuals = (color.countrate - 0.5) / color.countrate_err
    assert len(residuals) == 5000
    assert np.isclose(np.std(residuals), 1, atol=0.05)


def test_plot_colors_with_different_bins(tmp_path):
    """Bins of different length, also over a gap, are in the plots against time and count rate."""
    gti = [[0, 100], [200, 215], [300, 400]]
    soft, hard = np.arange(0.5, 400, 1), np.arange(2, 400, 5)
    ev_file = _save_events(tmp_path / f"a_ev{HEN_FILE_EXTENSION}", soft, hard, gti)
    color = _run_colors(ev_file, "--min-counts", "10")
    color_file = ev_file.replace("_ev", "_color")
    lc_file, qdp_file = (str(tmp_path / name) for name in ("lc" + HEN_FILE_EXTENSION, "hid.qdp"))
    lcurve.main([ev_file, "-b", "5", "-o", lc_file])

    plot.main([color_file, "--noplot", "--figname", str(tmp_path / "color.png")])
    assert (tmp_path / "color.png").exists()
    options = ["--HID", "--noplot", "--figname", str(tmp_path / "hid.png"), "-o", qdp_file]
    plot.main([color_file, lc_file, *options])
    x, _, y, yerr = np.genfromtxt(qdp_file, skip_header=2).T
    assert np.allclose(x, color.countrate)
    # The rate is 1.2 photons/s, only from the good times
    assert np.allclose(y, 1.2, atol=0.03)
    # There are 6 photons in each bin of 5 s of the light curve, so the errors are all equal
    bin_error = np.median(io.load_lcurve(lc_file).countrate_err)
    assert np.allclose(yerr, bin_error * np.sqrt(5 / np.array([50, 50, 55, 60])), rtol=0.02)


def test_default_energies(tmp_path):
    """Without -e, use all the energies, divided at the median of the photons of all the files."""
    rng = np.random.default_rng(5)
    files = []
    for i, scale in enumerate([1, 3]):
        energy = 1.5 + scale * rng.exponential(2, 5000)
        events = EventList(np.linspace(0, 1000, 5000), energy=energy, gti=[[0, 1000]], mjdref=55197)
        files.append(str(tmp_path / f"f{i}_ev{HEN_FILE_EXTENSION}"))
        io.save_events(events, files[-1])

    colors.main([*files, "-b", "100"])

    outputs = sorted(tmp_path.glob("*_over_*"))
    assert len(outputs) == 2
    limits = [io.load_lcurve(str(f)).e_intervals for f in outputs]
    assert np.array_equal(*limits)
    energy = np.concatenate([io.load_events(f).energy for f in files])
    lowest, median, same_median, highest = limits[0]
    assert median == same_median
    assert lowest <= energy.min()
    assert highest > energy.max()
    assert np.mean(energy < median) == pytest.approx(0.5, abs=0.01)


def test_default_energies_same_energy(tmp_path):
    """If all the photons have the same energy, we cannot divide them in two."""
    fname = _save_events(tmp_path / f"a{HEN_FILE_EXTENSION}", np.arange(10.0), [], [[0, 10]])
    with pytest.raises(ValueError, match="Cannot divide the photons in two energy bands"):
        colors.main([fname, "-b", "1"])


class TestFullRun:
    """Test how command lines work.

    Usually considered bad practice, but in this
    case I need to test the full run of the codes, and files depend on each
    other.
    Inspired by https://stackoverflow.com/questions/5387299/python-unittest-testcase-execution-order

    When command line is missing, uses some function calls
    """

    @classmethod
    def setup_class(cls):
        curdir = os.path.abspath(os.path.dirname(__file__))
        cls.datadir = os.path.join(curdir, "data")
        cls.ev_fileA = os.path.join(cls.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION)
        cls.par = _dummy_par("bubububu.par")

        cls.ev_fileA = os.path.join(cls.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION)
        cls.ev_fileB = os.path.join(cls.datadir, "monol_testB_nustar_fpmb_ev" + HEN_FILE_EXTENSION)
        cls.ev_fileAcal = os.path.join(
            cls.datadir,
            "monol_testA_nustar_fpma_ev_calib" + HEN_FILE_EXTENSION,
        )
        cls.ev_fileBcal = os.path.join(
            cls.datadir,
            "monol_testB_nustar_fpmb_ev_calib" + HEN_FILE_EXTENSION,
        )
        cls.par = _dummy_par("bubububu.par")
        data_a, data_b = (
            os.path.join(cls.datadir, "monol_testA.evt"),
            os.path.join(cls.datadir, "monol_testB.evt"),
        )
        command = f"{data_a} {data_b} --discard-calibration"
        read_events.main(command.split())

        data_a, data_b, rmf = (
            os.path.join(cls.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION),
            os.path.join(cls.datadir, "monol_testB_nustar_fpmb_ev" + HEN_FILE_EXTENSION),
            os.path.join(cls.datadir, "test.rmf"),
        )
        command = f"{data_a} {data_b} -r {rmf}"
        calibrate.main(command.split())

        cls.lc3_10 = os.path.join(
            os.path.join(cls.datadir, "monol_testA_E3-10_lc" + HEN_FILE_EXTENSION)
        )

        command = f"{cls.ev_fileAcal} -e 3 10 -b 100 -o {cls.lc3_10}"
        lcurve.main(command.split())

        command = f"{cls.ev_fileAcal} -b 100 -e {3} {5} {5} {10}"
        colors.main(command.split())

        cls.colorfile = os.path.join(
            cls.datadir,
            "monol_testA_nustar_fpma_E_10-5_over_5-3" + HEN_FILE_EXTENSION,
        )

    def test_colors_correct_gti(self):
        """Test light curve using PI filtering."""
        # calculate colors

        assert os.path.exists(self.colorfile)
        out_lc = io.load_lcurve(self.colorfile)
        gti_to_test = io.load_events(self.ev_fileA).gti
        assert np.allclose(gti_to_test, out_lc.gti)

    def test_colors_fail_uncalibrated(self):
        """Test light curve using PI filtering."""
        command = f"{self.ev_fileA} -b 100 -e {3} {5} {5} {10}"
        with pytest.raises(ValueError, match="Energy information not found in file"):
            colors.main(command.split())

    def test_plot_color(self):
        """Test plotting with linear axes."""
        lname = self.colorfile
        cname = self.colorfile
        plot.main(
            [
                cname,
                lname,
                "--noplot",
                "--xlog",
                "--ylog",
                "--CCD",
                "-o",
                "dummy.qdp",
            ]
        )

    def test_plot_hid(self):
        """Test plotting with linear axes."""
        # also produce a light curve with the same binning
        command = f"{self.ev_fileAcal} -b 100 --energy-interval {3} {10}"
        lcurve.main(command.split())

        lname = self.lc3_10
        cname = self.colorfile
        plot.main(
            [
                cname,
                lname,
                "--noplot",
                "--xlog",
                "--ylog",
                "--HID",
                "-o",
                "dummy.qdp",
            ]
        )

    @classmethod
    def teardown_class(cls):
        cleanup_test_dir(cls.datadir)
        cleanup_test_dir(".")
