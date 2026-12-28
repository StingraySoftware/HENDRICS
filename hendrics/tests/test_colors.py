# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Test a full run of the codes from the command line."""

import os

import numpy as np
import pytest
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
