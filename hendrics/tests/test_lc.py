# Licensed under a 3-clause BSD style license - see LICENSE.rst

import glob
import os
import re

import numpy as np
import pytest
from stingray.events import EventList
from stingray.io import lcurve_from_fits as stingray_lcurve_from_fits
from stingray.lightcurve import Lightcurve

from astropy import log
from astropy.io import fits
from astropy.logger import AstropyUserWarning
from astropy.table import Table
from hendrics import (
    base,
    calibrate,
    create_gti,
    exposure,
    exvar,
    fspec,
    io,
    lcurve,
    plot,
    read_events,
    rebin,
)
from hendrics.io import HEN_FILE_EXTENSION, get_file_type
from hendrics.lcurve import filter_lc_gtis, lcurve_from_events, scrunch_lightcurve_objs
from hendrics.read_events import treat_event_file
from hendrics.tests import _dummy_par

from . import cleanup_test_dir

try:
    FileNotFoundError
except NameError:
    FileNotFoundError = IOError

log.setLevel("DEBUG")


@pytest.mark.parametrize("e_interval", [None, [3, 6]])
def test_weighted_lcurve_counts_and_errors(tmp_path, e_interval):
    """Each bin contains the sum of the weights, with error ``sqrt(sum(weights**2))``.

    The weights follow the energy, so using those of the wrong events changes the result.
    """
    rng = np.random.default_rng(1234)
    times = np.sort(rng.uniform(0, 100, 5000))
    energy = rng.uniform(3, 10, times.size)
    events = EventList(times, gti=[[0, 100]], energy=energy, mjdref=55000)
    events.prob = energy / 10
    evfile = str(tmp_path / ("weighted_ev" + HEN_FILE_EXTENSION))
    io.save_events(events, evfile)

    (lcfile,) = lcurve_from_events(evfile, bintime=1, e_interval=e_interval, weight_on="prob")
    lc = io.load_lcurve(lcfile)

    good = np.ones(times.size, dtype=bool)
    if e_interval is not None:
        good = (energy > e_interval[0]) & (energy <= e_interval[1])
    expected, _ = np.histogram(times[good], bins=100, range=(0, 100), weights=energy[good] / 10)
    variance, _ = np.histogram(
        times[good], bins=100, range=(0, 100), weights=(energy[good] / 10) ** 2
    )
    assert np.allclose(lc.counts, expected)
    assert np.allclose(lc.counts_err, np.sqrt(variance))


@pytest.mark.parametrize(
    "option, column, limits, tag",
    [("-e", "energy", (0, 10), "_E0-10"), ("--pi-interval", "pi", (0, 100), "_PI0-100")],
)
def test_selection_starting_at_zero_is_applied(tmp_path, option, column, limits, tag):
    """An interval that starts at 0 keeps the photons above 0 and up to the upper limit.

    Photons with a value of exactly 0 are not kept, because the selection is ``value > minimum``.
    """
    rng = np.random.default_rng(42)
    times = np.sort(rng.uniform(0, 100, 5000))
    energy = rng.uniform(0.5, 20, times.size)
    energy[:300] = 0
    pi = rng.integers(1, 300, times.size)
    pi[:300] = 0
    values = {"energy": energy, "pi": pi}[column]
    events = EventList(times, gti=[[0, 100]], energy=energy, pi=pi, mjdref=55000)
    evfile = str(tmp_path / ("zero" + HEN_FILE_EXTENSION))
    io.save_events(events, evfile)

    lcurve.main([evfile, option, *map(str, limits), "-b", "1"])
    lc = io.load_lcurve(str(tmp_path / ("zero" + tag + "_lc" + HEN_FILE_EXTENSION)))

    good = (values > limits[0]) & (values <= limits[1])
    assert good.sum() < times.size
    assert lc.counts.sum() == good.sum()


def test_gti_split_noclobber_only_writes_missing_files(tmp_path):
    """With noclobber, the light curves that exist are kept, and the others are created."""
    times = np.arange(0.5, 300)
    events = EventList(times, gti=[[0, 100], [200, 300]], mjdref=55000)
    evfile = str(tmp_path / ("split_ev" + HEN_FILE_EXTENSION))
    io.save_events(events, evfile)

    outfiles = lcurve_from_events(evfile, bintime=1, gti_split=True)
    assert len(outfiles) == 2
    os.remove(outfiles[1])

    with pytest.warns(UserWarning, match="noclobber option used"):
        new_outfiles = lcurve_from_events(evfile, bintime=5, gti_split=True, noclobber=True)

    assert new_outfiles == outfiles
    assert io.load_lcurve(outfiles[0]).dt == 1
    assert io.load_lcurve(outfiles[1]).dt == 5


def test_filter_lc_gtis_does_not_modify_input():
    """The bins outside GTIs are set to zero in the output, not in the input light curve."""
    lc = Lightcurve(np.arange(100) + 0.5, np.full(100, 5), dt=1, gti=[[0, 40], [60, 100]])
    newlc = filter_lc_gtis(lc, safe_interval=10)
    assert np.all(lc.counts == 5)
    assert np.allclose(lc.gti, [[0, 40], [60, 100]])
    assert np.sum(newlc.counts) == 5 * 40
    assert np.allclose(newlc.gti, [[10, 30], [70, 90]])


@pytest.mark.parametrize("shift", [0.0025, 1])
def test_scrunch_different_reference_times(shift):
    """All the data are summed if the times of the second light curve start from another date."""
    times = np.arange(640) + 0.5
    first, second = (
        Lightcurve(times, times * factor, dt=1, gti=[[0, 640]], mjdref=55000) for factor in (1, 2)
    )
    second = second.change_mjdref(55000 + shift)
    first.instr, second.instr = "a", "b"
    summed = scrunch_lightcurve_objs([first, second])
    assert summed.mjdref == 55000
    assert summed.instr == "a,b"
    assert np.allclose(summed.time, times)
    assert np.allclose(summed.counts, 3 * times)


@pytest.mark.parametrize("nproc", ["1", "2"])
def test_scrunch_and_join_options(tmp_path, monkeypatch, nproc):
    """HENlcurve can sum and join the light curves of files with different reference times."""
    monkeypatch.chdir(tmp_path)
    times = np.arange(6400) / 10 + 0.05
    for name, mjdref in [("a", 55000), ("b", 55001)]:
        events = EventList(times, gti=[[0, 640]], mjdref=55000).change_mjdref(mjdref)
        events.instr = name
        io.save_events(events, f"{name}_ev{HEN_FILE_EXTENSION}")
    files = [f"{name}_ev{HEN_FILE_EXTENSION}" for name in "ab"]
    lcurve.main([*files, "-b", "1", "--scrunch", "--join", "--nproc", nproc])

    summed = io.load_lcurve(f"out_scrlc{HEN_FILE_EXTENSION}")
    assert summed.instr == "a,b"
    assert summed.mjdref == 55000
    assert summed.n == 640
    assert np.allclose(summed.counts, 20)
    for name, mjdref in [("a", 55000), ("b", 55001)]:
        joined = io.load_lcurve(f"{name}out_lc{HEN_FILE_EXTENSION}")
        assert joined.mjdref == mjdref
        assert np.allclose(joined.counts, 10)


class TestLcurve:
    """Real unit tests."""

    @classmethod
    def setup_class(cls):
        curdir = os.path.abspath(os.path.dirname(__file__))
        cls.datadir = os.path.join(curdir, "data")
        cls.fits_fileA = os.path.join(cls.datadir, "monol_testA.evt")
        cls.new_filename = os.path.join(
            cls.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION
        )
        cls.calib_filename = os.path.join(
            cls.datadir,
            "monol_testA_nustar_fpma_ev_calib" + HEN_FILE_EXTENSION,
        )

    def test_treat_event_file_nustar(self):
        from astropy.io.fits import Header

        treat_event_file(self.fits_fileA, discard_calibration=True)
        lcurve_from_events(self.new_filename)
        newfile = os.path.join(self.datadir, "monol_testA_nustar_fpma_lc" + HEN_FILE_EXTENSION)
        assert os.path.exists(newfile)
        type, data = get_file_type(newfile)
        assert type == "lc"
        assert isinstance(data, Lightcurve)
        Header.fromstring(data.header)
        assert hasattr(data, "mjdref")
        assert data.mjdref > 0

    def test_treat_event_file_nustar_energy(self):
        rmf = os.path.join(self.datadir, "test.rmf")
        command = f"{self.new_filename} -r {rmf} --nproc 2"
        calibrate.main(command.split())
        lcurve_from_events(self.calib_filename, e_interval=[3, 50])

        newfile = os.path.join(
            self.datadir,
            "monol_testA_nustar_fpma_E3-50_lc" + HEN_FILE_EXTENSION,
        )
        assert os.path.exists(newfile)
        type, data = get_file_type(newfile)
        assert type == "lc"
        assert isinstance(data, Lightcurve)
        assert hasattr(data, "mjdref")
        assert data.mjdref > 0

    @classmethod
    def teardown_class(cls):
        cleanup_test_dir(cls.datadir)
        cleanup_test_dir(".")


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

    def test_lcurve(self):
        """Test light curve production."""
        from astropy.io.fits import Header

        new_filename = os.path.join(
            os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        )
        command = (
            f"{self.ev_fileAcal} -e {3} {50} --safe-interval "
            f"{100} {300}  --nproc 2 -b 0.5 -o {new_filename}"
        )
        lcurve.main(command.split())

        assert os.path.exists(new_filename)
        lc = io.load_lcurve(new_filename)
        assert hasattr(lc, "header")
        # Test that the header is correctly conserved
        Header.fromstring(lc.header)
        assert hasattr(lc, "gti")
        gti_to_test = io.load_events(self.ev_fileAcal).gti
        assert np.allclose(gti_to_test, lc.gti)

    def test_lcurve_B(self):
        out = os.path.join(self.datadir, "monol_testB_E3-50_lc" + HEN_FILE_EXTENSION)
        command = f"{self.ev_fileBcal} -e 3 50 --safe-interval 100 300 -b 0.5 -o {out}"
        lcurve.main(command.split())
        assert os.path.exists(
            os.path.join(self.datadir, "monol_testB_E3-50_lc" + HEN_FILE_EXTENSION)
        )

    def test_weight_lcurve(self):
        """Test light curve production."""
        from astropy.io.fits import Header

        new_lc = "polar_weightbla_lc" + HEN_FILE_EXTENSION
        new_ev = "polar_ev" + HEN_FILE_EXTENSION

        events = io.load_events(self.ev_fileAcal)
        events.bla = np.random.uniform(0, 1, events.time.size)

        io.save_events(events, new_ev)

        command = f"{new_ev} -b 10 --weight-on bla"
        lcurve.main(command.split())

        assert os.path.exists(new_lc)
        lc = io.load_lcurve(new_lc)
        assert hasattr(lc, "header")

        # Test that the header is correctly conserved
        Header.fromstring(lc.header)
        assert hasattr(lc, "gti")
        gti_to_test = io.load_events(new_ev).gti
        assert np.allclose(gti_to_test, lc.gti)
        assert lc.err_dist == "gauss"

    def test_lcurve_noclobber(self):
        input_file = self.ev_fileAcal
        new_filename = os.path.join(
            os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        )

        with pytest.warns(AstropyUserWarning, match="File exists, and noclobber"):
            command = f"{input_file} -o {new_filename} --noclobber"
            lcurve.main(command.split())

    def test_lcurve_split(self):
        """Test lc with gti-split option."""
        command = f"{self.ev_fileAcal} {self.ev_fileBcal} -g"
        lcurve.main(command.split())
        new_filename = os.path.join(
            self.datadir,
            "monol_testA_nustar_fpma_gti000_lc" + HEN_FILE_EXTENSION,
        )
        assert os.path.exists(new_filename)
        lc = io.load_lcurve(new_filename)
        gti_to_test = io.load_events(self.ev_fileAcal).gti[0]
        assert np.allclose(gti_to_test, lc.gti)

    def test_fits_lcurve0(self):
        """Test light curves from FITS."""
        lcurve_ftools_orig = os.path.join(self.datadir, "lcurveA.fits")

        lcurve_ftools = os.path.join(self.datadir, "lcurve_ftools_lc" + HEN_FILE_EXTENSION)

        out = os.path.join(self.datadir, "lcurve_lc")
        command = f"{self.ev_fileAcal} --outfile {out}"

        lcurve.main(command.split())
        assert os.path.exists(os.path.join(self.datadir, "lcurve_lc") + HEN_FILE_EXTENSION)

        command = f"--fits-input {lcurve_ftools_orig} --outfile {lcurve_ftools}"
        lcurve.main(command.split())
        with pytest.warns(AstropyUserWarning, match="File exists, and noclobber"):
            command = command + " --noclobber"
            lcurve.main(command.split())

    def test_fits_lcurve1(self):
        """Test light curves from FITS."""
        lcurve_ftools = os.path.join(self.datadir, "lcurve_ftools_lc" + HEN_FILE_EXTENSION)

        lcurve_mp = os.path.join(self.datadir, "lcurve_lc" + HEN_FILE_EXTENSION)

        _, lcdata_mp = io.get_file_type(lcurve_mp, raw_data=False)
        _, lcdata_ftools = io.get_file_type(lcurve_ftools, raw_data=False)

        lc_mp = lcdata_mp.counts

        lenmp = len(lc_mp)
        lc_ftools = lcdata_ftools.counts
        lenftools = len(lc_ftools)
        goodlen = min([lenftools, lenmp])

        diff = lc_mp[:goodlen] - lc_ftools[:goodlen]

        assert np.all(np.abs(diff) <= 1e-3), "Light curve data do not coincide between FITS and HEN"

    def _convert_and_get_power(self, tmp_path, columns, dt=0.5):
        """Convert a FITS light curve with HENlcurve; return it and its mean Leahy power."""
        nbin = columns["RATE" if "RATE" in columns else "RATE1"].size
        columns = {"TIME": np.arange(nbin) * dt, **columns}
        hdu = fits.BinTableHDU(Table(columns), name="RATE")
        hdu.header.update(
            TIMEUNIT="s", TSTART=0.0, TSTOP=nbin * dt, TIMEZERO=0.0, TIMEDEL=dt, MJDREF=55000.0
        )
        gti = Table({"START": [-dt / 2], "STOP": [(nbin - 0.5) * dt]})
        gti_hdu = fits.BinTableHDU(gti, name="GTI")
        fits_file = str(tmp_path / "input.fits")
        fits.HDUList([fits.PrimaryHDU(), hdu, gti_hdu]).writeto(fits_file)

        lc_file = str(tmp_path / ("out_lc" + HEN_FILE_EXTENSION))
        lcurve.main(["--fits-input", fits_file, "--outfile", lc_file])
        fspec.main([lc_file, "-f", "64", "-k", "PDS", "--norm", "leahy"])
        (pds_file,) = tmp_path.glob("out_*_pds" + HEN_FILE_EXTENSION)
        pds = io.load_pds(str(pds_file))
        return io.load_lcurve(lc_file), np.mean(pds.power)

    @pytest.mark.parametrize("suffix", ["", "1"])
    def test_fits_lcurve_uses_error_bars(self, tmp_path, suffix):
        """The noise level comes from the error bars in the file, also with empty (NaN) bins.

        In a background-subtracted light curve, the net counts underestimate the noise.
        """
        rng = np.random.default_rng(4321)
        total, background = rng.poisson(40, 8192), rng.poisson(30, 8192)
        rate, error = (total - background) / 0.5, np.sqrt(total + background) / 0.5
        rate[100:103] = error[100:103] = np.nan

        lc, power = self._convert_and_get_power(
            tmp_path, {"RATE" + suffix: rate, "ERROR" + suffix: error}
        )
        assert lc.err_dist == "gauss"
        good = np.isfinite(error)
        assert np.allclose(np.asarray(lc.counts_err, dtype=float)[good], error[good] * 0.5)
        # With 4000 independent powers, the uncertainty on the mean is 0.03
        assert np.isclose(power, 2, atol=0.15)

    @pytest.mark.parametrize("has_errors", [False, True])
    def test_fits_lcurve_of_photon_counts_is_poisson(self, tmp_path, has_errors):
        """Without error bars, or if they are sqrt(counts), the noise is Poisson."""
        counts = np.random.default_rng(4321).poisson(1, 8192)
        columns = {"RATE": counts / 0.5}
        if has_errors:
            columns["ERROR"] = np.sqrt(counts) / 0.5
        lc, power = self._convert_and_get_power(tmp_path, columns)
        assert lc.err_dist == "poisson"
        assert np.allclose(lc.counts, counts)
        assert np.isclose(power, 2, atol=0.15)

    def test_fits_lcurve_negative_without_error_bars(self, tmp_path):
        """Negative rates, from background subtraction, do not stop the conversion."""
        rate = np.random.default_rng(4321).normal(1, 1, 1024)
        lc, _ = self._convert_and_get_power(tmp_path, {"RATE": rate})
        assert np.allclose(lc.counts, rate * 0.5)

    def test_fits_lcurve_exposure_limit(self, tmp_path):
        """By default, bins with low exposure are treated as in Stingray; users can set a limit."""
        columns = {"TIME": np.arange(6.0), "RATE": np.full(6, 100.0), "ERROR": np.full(6, 10.0)}
        columns["FRACEXP"] = [1, 1, 0.5, 1, 0.1, 1]
        hdu = fits.BinTableHDU(Table(columns), name="RATE")
        hdu.header.update(TIMEUNIT="s", TSTART=0.0, TSTOP=6.0, TIMEDEL=1.0, MJDREF=55000.0)
        fits_file = str(tmp_path / "input.fits")
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(fits_file)

        for kwargs in ({}, {"fracexp_limit": 0.05}):
            expected = stingray_lcurve_from_fits(fits_file, **kwargs)["gti"]
            lc = io.load_lcurve(lcurve.lcurve_from_fits(fits_file, **kwargs)[0])
            assert np.allclose(lc.gti.astype(float), expected.astype(float))

    def test_txt_lcurve(self):
        """Test light curves from txt."""
        lcurve_mp = os.path.join(self.datadir, "lcurve_lc" + HEN_FILE_EXTENSION)
        _, lcdata_mp = io.get_file_type(lcurve_mp, raw_data=False)
        lc_mp = lcdata_mp.counts
        time_mp = lcdata_mp.time

        lcurve_txt_orig = os.path.join(self.datadir, "lcurve_txt_lc.txt")

        io.save_as_ascii([time_mp, lc_mp], lcurve_txt_orig)

        lcurve_txt = os.path.join(self.datadir, "lcurve_txt_lc" + HEN_FILE_EXTENSION)
        command = "--txt-input " + lcurve_txt_orig + " --outfile " + lcurve_txt
        lcurve.main(command.split())
        lcdata_txt = io.get_file_type(lcurve_txt, raw_data=False)[1]

        lc_txt = lcdata_txt.counts

        assert np.all(np.abs(lc_mp - lc_txt) <= 1e-3), (
            "Light curve data do not coincide between txt and HEN"
        )

        with pytest.warns(AstropyUserWarning, match="File exists, and noclobber"):
            command = command + " --noclobber"
            lcurve.main(command.split())

    def test_joinlcs(self):
        """Test produce joined light curves."""
        new_filename = os.path.join(self.datadir, "monol_test_joinlc" + HEN_FILE_EXTENSION)
        # because join_lightcurves separates by instrument
        new_actual_filename = os.path.join(
            self.datadir, "fpmamonol_test_joinlc" + HEN_FILE_EXTENSION
        )
        lcA_pattern = "monol_testA_nustar_fpma_gti[0-9][0-9][0-9]_lc*"
        lcB_pattern = "monol_testB_nustar_fpmb_gti[0-9][0-9][0-9]_lc*"
        lcurve.join_lightcurves(
            glob.glob(os.path.join(self.datadir, lcA_pattern + HEN_FILE_EXTENSION))
            + glob.glob(os.path.join(self.datadir, lcB_pattern + HEN_FILE_EXTENSION)),
            new_filename,
        )

        lc = io.load_lcurve(new_actual_filename)
        assert hasattr(lc, "gti")
        gti_to_test = io.load_events(self.ev_fileA).gti
        assert np.allclose(gti_to_test, lc.gti)

    def test_scrunchlcs(self):
        """Test produce scrunched light curves."""
        a_in = os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        b_in = os.path.join(self.datadir, "monol_testB_E3-50_lc" + HEN_FILE_EXTENSION)
        out = os.path.join(self.datadir, "monol_test_scrunchlc" + HEN_FILE_EXTENSION)
        command = f"{a_in} {b_in} -o {out}"

        a_lc = io.load_lcurve(a_in)
        b_lc = io.load_lcurve(b_in)
        a_lc.apply_gtis()
        b_lc.apply_gtis()
        lcurve.scrunch_main(command.split())
        out_lc = io.load_lcurve(out)
        out_lc.apply_gtis()
        assert np.all(out_lc.counts == a_lc.counts + b_lc.counts)
        gti_to_test = io.load_events(self.ev_fileA).gti
        assert np.allclose(gti_to_test, out_lc.gti)

    def testbaselinelc(self):
        """Test produce scrunched light curves."""
        a_in = os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        out = os.path.join(self.datadir, "monol_test_baselc")
        command = f"{a_in} -o {out} -p 0.001 --lam 1e5"

        lcurve.baseline_main(command.split())
        out_lc = io.load_lcurve(out + "_0" + HEN_FILE_EXTENSION)
        assert hasattr(out_lc, "base")
        gti_to_test = io.load_events(self.ev_fileA).gti
        assert np.allclose(gti_to_test, out_lc.gti)

    def testbaselinelc_nooutroot(self):
        """Test produce scrunched light curves."""
        a_in = os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        command = f"{a_in} -p 0.001 --lam 1e5"

        lcurve.baseline_main(command.split())
        out_lc = io.load_lcurve(base.hen_root(a_in) + "_lc_baseline" + HEN_FILE_EXTENSION)
        assert hasattr(out_lc, "base")
        gti_to_test = io.load_events(self.ev_fileA).gti
        assert np.allclose(gti_to_test, out_lc.gti)

    def testbaselinelc_multiple_nooutroot(self):
        """Two inputs and no ``-o`` must give two outputs, not a TypeError.

        ``_baseline_lightcurves`` used to overwrite its ``outroot`` argument on
        the first iteration, so the second file hit ``None + "_1"``.
        """
        a_in = os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        b_in = os.path.join(self.datadir, "monol_testB_E3-50_lc" + HEN_FILE_EXTENSION)
        command = f"{a_in} {b_in} -p 0.001 --lam 1e5"

        lcurve.baseline_main(command.split())
        for fname in (a_in, b_in):
            out_lc = io.load_lcurve(base.hen_root(fname) + "_lc_baseline" + HEN_FILE_EXTENSION)
            assert hasattr(out_lc, "base")

    def test_lcurve_error_uncalibrated(self):
        """Test light curve error from uncalibrated file."""
        data = os.path.join(
            self.datadir,
            "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION,
        )
        command = f"{data} -e 3 50"

        with pytest.raises(ValueError, match=re.escape("Did you run HENcalibrate?")):
            lcurve.main(command.split())

    def test_lcurve_pi_filtering(self):
        """Test light curve using PI filtering."""
        data = os.path.join(
            self.datadir,
            "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION,
        )
        command = f"{data} --pi-interval {10} {300}"

        lcurve.main(command.split())

    def test_rebinlc(self):
        """Test LC rebinning."""
        data = os.path.join(self.datadir, "monol_testA_E3-50_lc") + HEN_FILE_EXTENSION
        command = f"{data} -r 4"
        rebin.main(command.split())

    def test_save_fvar_from_lc(self):
        fname = os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        exvar.main([fname, "-c", "10", "--fraction-step", "0.6", "--norm", "fvar"])
        out = base.hen_root(fname) + "_fvar" + ".qdp"
        os.path.exists(out)

    def test_save_excvar_from_lc(self):
        fname = os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        exvar.main([fname])
        out = base.hen_root(fname) + "_excvar" + ".qdp"
        os.path.exists(out)

    def test_save_excvar_norm_from_lc(self):
        fname = os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        exvar.main([fname, "--norm", "norm_excvar"])
        out = base.hen_root(fname) + "_norm_excvar" + ".qdp"
        os.path.exists(out)

    def test_save_excvar_wrong_norm_from_lc(self):
        fname = os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        with pytest.raises(ValueError, match="Normalization must be fvar,"):
            exvar.main([fname, "--norm", "cicciput"])

    def test_create_gti_lc(self):
        """Test creating a GTI file."""
        fname = os.path.join(self.datadir, "monol_testA_E3-50_lc") + HEN_FILE_EXTENSION
        command = f"{fname} -f counts>0 -c --debug"
        create_gti.main(command.split())

    def test_apply_gti_lc(self):
        """Test applying a GTI file."""
        fname = os.path.join(self.datadir, "monol_testA_E3-50_gti") + HEN_FILE_EXTENSION
        lcfname = os.path.join(self.datadir, "monol_testA_E3-50_lc") + HEN_FILE_EXTENSION
        lcoutname = os.path.join(self.datadir, "monol_testA_E3-50_lc_gtifilt") + HEN_FILE_EXTENSION
        command = f"{lcfname} -a {fname} --debug"
        create_gti.main(command.split())
        io.load_lcurve(lcoutname)

    def test_plot_lcurve_baseline(self):
        a_in = os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        base_file = base.hen_root(a_in) + "_lc_baseline" + HEN_FILE_EXTENSION
        plot.main([base_file, "--noplot", "-o", "dummy_base.qdp"])
        filedata = np.genfromtxt("dummy_base.qdp")

        assert filedata.shape[1] == 3

    def test_pds_fits(self):
        """Test PDS production with light curves obtained from FITS files."""
        lcurve_ftools = os.path.join(self.datadir, "lcurve_ftools_lc" + HEN_FILE_EXTENSION)
        command = f"{lcurve_ftools} --save-all -f 128"
        fspec.main(command.split())

    def test_pds_txt(self):
        """Test PDS production with light curves obtained from txt files."""
        lcurve_txt = os.path.join(self.datadir, "lcurve_txt_lc" + HEN_FILE_EXTENSION)
        command = f"{lcurve_txt} --save-all -f 128"
        fspec.main(command.split())

    def test_exposure(self):
        """Test exposure calculations from unfiltered files."""
        lcname = os.path.join(self.datadir, "monol_testA_E3-50_lc" + HEN_FILE_EXTENSION)
        ufname = os.path.join(self.datadir, "monol_testA_uf.evt")
        command = f"{lcname} {ufname}"

        exposure.main(command.split())
        fname = os.path.join(self.datadir, "monol_testA_E3-50_lccorr" + HEN_FILE_EXTENSION)
        assert os.path.exists(fname)
        ftype, contents = io.get_file_type(fname)

        assert isinstance(contents, Lightcurve)
        assert hasattr(contents, "expo")

    @classmethod
    def teardown_class(cls):
        cleanup_test_dir(cls.datadir)
        cleanup_test_dir(".")


def test_lcurve_exit_code_is_1_when_a_text_input_fails(tmp_path, monkeypatch):
    """A text file that is not a light curve makes ``HENlcurve`` return 1, not ``None``.

    The text reader logs a warning and returns an empty list for the bad file. The
    command must not report success when no light curve was written.
    """
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "bad.txt"
    bad.write_text("this is not a light curve\n")

    assert lcurve.main([str(bad), "--txt-input", "--nproc", "1"]) == 1
