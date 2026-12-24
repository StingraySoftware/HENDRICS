# Licensed under a 3-clause BSD style license - see LICENSE.rst

import os

import numpy as np
import pytest
from stingray import (
    AveragedCrossspectrum,
    Crossspectrum,
    EventList,
    Lightcurve,
    Powerspectrum,
    StingrayTimeseries,
)

from astropy.io.fits import Header
from astropy.logger import AstropyUserWarning
from astropy.modeling import models
from astropy.modeling.core import Model
from hendrics.base import hen_root
from hendrics.io import (
    HAS_C256,
    HAS_H5PY,
    HAS_NETCDF,
    HEN_FILE_EXTENSION,
    _split_high_precision_number,
    find_file_in_allowed_paths,
    get_file_type,
    load_data,
    load_events,
    load_lcurve,
    load_model,
    load_pds,
    load_timeseries,
    main,
    main_filter_events,
    read_from_netcdf,
    read_header_key,
    ref_mjd,
    remove_pds,
    save_as_ascii,
    save_as_netcdf,
    save_as_qdp,
    save_data,
    save_events,
    save_lcurve,
    save_model,
    save_pds,
    save_timeseries,
)

from . import cleanup_test_dir

try:
    FileNotFoundError
except NameError:
    FileNotFoundError = IOError


def _dummy_bad(x, z, y=0):
    return


def _dummy(x, y=0):
    return


def test_find_files_in_allowed_paths(capsys):
    with open("bu", "w") as fobj:
        print("blabla", file=fobj)
    fakepath = os.path.join("directory", "bu")
    realpath = os.path.join(".", "bu")
    foundpath = find_file_in_allowed_paths(fakepath, ["."])
    stdout, stderr = capsys.readouterr()
    assert "Parfile found at different path" in stdout
    assert foundpath == realpath
    assert find_file_in_allowed_paths("bu") == "bu"
    assert not find_file_in_allowed_paths(os.path.join("directory", "bu"))
    assert not find_file_in_allowed_paths(None)

    os.unlink("bu")


def test_high_precision_keyword():
    """Test high precision FITS keyword read."""
    from hendrics.io import high_precision_keyword_read

    hdr = {
        "MJDTESTI": 100,
        "MJDTESTF": np.longdouble(0.5),
        "CIAO": np.longdouble(0.0),
    }
    assert high_precision_keyword_read(hdr, "MJDTEST") == np.longdouble(100.5)
    assert high_precision_keyword_read(hdr, "CIAO") == np.longdouble(0.0)


class TestIO:
    """Real unit tests."""

    @classmethod
    def setup_class(cls):
        cls.dum = "bubu" + HEN_FILE_EXTENSION
        curdir = os.path.abspath(os.path.dirname(__file__))
        cls.datadir = os.path.join(curdir, "data")

    def test_readfile_event(self):
        fname = os.path.join(self.datadir, "monol_testA.evt")
        main([fname])

    def test_read_header_key(self):
        fname = os.path.join(self.datadir, "monol_testA.evt")
        val = read_header_key(fname, "TSTART")
        assert val == 80000000.0

    def test_ref_mjd(self):
        fname = os.path.join(self.datadir, "monol_testA.evt")
        val = ref_mjd([fname])
        assert np.isclose(val, 55197.00076601852, atol=0.00000000001)

    def test_save_dict_data(self):
        struct = {
            "a": 0.1,
            "b": np.longdouble("123.4567890123456789"),
            "c": np.longdouble([[-0.5, 3.5]]),
            "d": 1,
        }
        save_data(struct, self.dum)
        struct2 = load_data(self.dum)
        assert np.allclose(struct["a"], struct2["a"])
        assert np.allclose(struct["b"], struct2["b"])
        assert np.allclose(struct["c"], struct2["c"])
        assert np.allclose(struct["d"], struct2["d"])

    def test_default_format_is_hdf5(self):
        """New HENDRICS products are HDF5 files."""
        import hendrics

        assert HEN_FILE_EXTENSION == hendrics.HEN_FILE_EXTENSION == ".h5"

    @pytest.mark.parametrize("ext", [".h5", ".hdf5"])
    def test_save_dict_data_hdf5(self, ext, tmp_path):
        """Dictionaries (e.g. GTI files, search results) round-trip through HDF5, long doubles included."""
        struct = {
            "__sr__class__type__": "gti",
            "gti": np.longdouble("3e8") + np.longdouble([[0.1, 3.5], [10.25, 20.75]]),
            "pepoch": np.longdouble("55197.000766018518518519"),
            "stat": np.arange(12.0).reshape(3, 4),
            "freq": np.arange(4.0),
            "label": "Z2n",
            "nothing": None,
            "peaks": [1.0, 2.0],
            "n": 3,
        }
        fname = str(tmp_path / ("dict" + ext))
        save_data(struct, fname)
        back = load_data(fname)
        assert np.array_equal(back["gti"], struct["gti"])
        assert back["pepoch"] == struct["pepoch"]
        assert np.array_equal(back["stat"], struct["stat"])
        assert np.array_equal(back["freq"], struct["freq"])
        assert back["label"] == "Z2n" and back["nothing"] is None and back["n"] == 3
        assert list(back["peaks"]) == [1.0, 2.0]
        assert back["__sr__class__type__"] == "gti"

    def test_hdf5_file_holds_no_long_double(self, tmp_path):
        """No value in a HENDRICS HDF5 file is wider than float64, so that any machine can read it."""
        from astropy.table import Table

        fname = str(tmp_path / "dict.h5")
        save_data(
            {
                "__sr__class__type__": "gti",
                "gti": np.longdouble([[3e8, 3.1e8]]),
                "x": np.longdouble(1) / 3,
            },
            fname,
        )
        raw = Table.read(fname)
        for value in [raw[c] for c in raw.colnames] + list(raw.meta.values()):
            dtype = np.asarray(value).dtype
            assert dtype.itemsize <= {"f": 8, "c": 16}.get(dtype.kind, np.inf)

    def test_raw_hdf5_events_have_absolute_times(self, tmp_path):
        """Reading a Stingray HDF5 file as a raw table gives absolute times, not offsets from ``mean_time``."""
        times = np.longdouble("3e8") + np.longdouble([0.1, 2.5, 3.75])
        fname = str(tmp_path / "ev.h5")
        save_events(EventList(times, gti=[[times[0] - 1, times[-1] + 1]]), fname)
        ftype, contents = get_file_type(fname, raw_data=True)
        assert ftype == "events"
        assert np.array_equal(contents["time"], times)

    def test_load_events_sorts_times(self, tmp_path):
        """Events come back time-ordered, as from the old NetCDF files (some event files are not)."""
        events = EventList(skip_checks=True)
        events.time = np.array([3.0, 1.0, 2.0])
        events.pi = np.array([30, 10, 20])
        events.gti = np.array([[0.0, 4.0]])
        fname = str(tmp_path / "ev.h5")
        save_events(events, fname)
        back = load_events(fname)
        assert np.array_equal(back.time, [1.0, 2.0, 3.0])
        assert np.array_equal(back.pi, [10, 20, 30])

    def test_save_empty_gti_hdf5(self, tmp_path):
        """A GTI file with no intervals can be saved and read back."""
        fname = str(tmp_path / "gti.h5")
        save_data({"__sr__class__type__": "gti", "gti": np.zeros((0, 2))}, fname)
        assert load_data(fname)["gti"].shape == (0, 2)

    def test_load_events_fills_missing_names(self, tmp_path):
        """Events without mission or instrument get empty strings, as from the old NetCDF files."""
        fname = str(tmp_path / "ev.h5")
        save_events(EventList([1.0, 2.0, 3.0]), fname)
        back = load_events(fname)
        assert back.mission == back.instr == ""

    def test_lcurve_hdf5_keeps_all_attributes(self, tmp_path):
        """Light curves keep the attributes that Stingray's own writer drops, such as the header."""
        lc = Lightcurve(np.arange(3e8, 3e8 + 10), np.ones(10), dt=1, skip_checks=True)
        lc.header = "SIMPLE  =                    T"
        lc.mission = "nustar"
        fname = str(tmp_path / "lc.h5")
        save_lcurve(lc, fname)
        back = load_lcurve(fname)
        assert back.header == lc.header and back.mission == "nustar"
        assert np.array_equal(back.time, lc.time)

    def test_load_events_from_lcurve_hdf5(self, tmp_path):
        """A light curve file can be loaded as events, as from the old NetCDF files."""
        lc = Lightcurve(np.arange(3e8, 3e8 + 10), np.ones(10), dt=1, skip_checks=True)
        fname = str(tmp_path / "lc.h5")
        save_lcurve(lc, fname)
        assert np.array_equal(load_events(fname).time, lc.time)

    def test_pds_hdf5_keeps_class_and_none_attributes(self, tmp_path):
        """Spectra keep their class and the attributes set to None (Stingray's writer skips both)."""
        cs = Crossspectrum()
        cs.freq = np.arange(1.0, 5.0)
        cs.power = np.arange(4.0)
        cs.variance = None
        fname = str(tmp_path / "cs.h5")
        save_pds(cs, fname, no_auxil=True)
        back = load_pds(fname)
        assert type(back) is Crossspectrum
        assert back.variance is None

    def test_load_pickle_warns(self, tmp_path):
        """Loading a pickle file warns that pickle files can run code."""
        fname = str(tmp_path / "dict.p")
        save_data({"a": 1}, fname)
        with pytest.warns(UserWarning, match="Only read pickle files"):
            load_data(fname)

    def test_load_nc_without_netcdf4(self, tmp_path, monkeypatch):
        """Old NetCDF files need the optional netCDF4 package: say so clearly."""
        import hendrics.io

        monkeypatch.setattr(hendrics.io, "HAS_NETCDF", False)
        with pytest.raises(ImportError, match="netCDF4"):
            load_data(str(tmp_path / "old.nc"))

    @pytest.mark.parametrize("fmt", [".ecsv", ".hdf5"])
    def test_save_data(self, fmt):
        from astropy.table import Table

        if fmt == ".hdf5" and not HAS_H5PY:
            return

        struct = Table(
            {
                "a": [0, 0.1],
                "b": [
                    np.longdouble("123.4567890123456789"),
                    np.longdouble(0),
                ],
            }
        )
        save_data(struct, "bubu" + fmt)
        struct2 = load_data("bubu" + fmt)
        assert np.allclose(struct["a"], struct2["a"])
        assert np.allclose(struct["b"], struct2["b"])

    def test_get_file_type_astropy_format_raw(self):
        events = EventList(
            [0, 2, 3.0],
            pi=[1, 2, 3],
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )
        save_data(events, "bubu.ecsv")
        ftype, newdata = get_file_type("bubu.ecsv", raw_data=True)
        assert ftype == "events"
        assert isinstance(newdata, dict)

    @pytest.mark.parametrize("fmt", [HEN_FILE_EXTENSION, ".ecsv", ".hdf5"])
    def test_load_and_save_events(self, fmt, capsys):
        if fmt == ".hdf5" and not HAS_H5PY:
            return
        events = EventList(
            [0, 2, 3.0],
            pi=[1, 2, 3],
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )
        events.q = [2, 3, 4]
        events.cal_pi = events.pi.copy()
        events.energy = np.array([3.0, 4.0, 5.0])
        events.mission = "nustar"
        events.header = Header().tostring()
        save_events(events, "bubu" + fmt)
        events2 = load_events("bubu" + fmt)
        assert np.allclose(events.time, events2.time)
        assert np.allclose(events.cal_pi, events2.cal_pi)
        assert np.allclose(events.pi, events2.pi)
        assert np.allclose(events.q, events2.q)
        assert np.allclose(events.mjdref, events2.mjdref)
        assert np.allclose(events.gti, events2.gti)
        assert np.allclose(events.energy, events2.energy)
        assert events.header == events2.header
        assert events2.mission == events.mission
        print(events2)
        captured = capsys.readouterr()
        assert "(size 3)" in captured.out
        assert "MJD" in captured.out

    @pytest.mark.parametrize("fmt", [HEN_FILE_EXTENSION, ".ecsv", ".hdf5"])
    def test_load_and_save_timeseries(self, fmt, capsys):
        if fmt == ".hdf5" and not HAS_H5PY:
            return
        events = StingrayTimeseries(
            [0, 2, 3.0],
            pi=[1, 2, 3],
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )
        events.q = [2, 3, 4]
        events.cal_pi = events.pi.copy()
        events.energy = np.array([3.0, 4.0, 5.0])
        events.mission = "nustar"
        events.header = Header().tostring()
        save_timeseries(events, "bubu_ts" + fmt)
        events2 = load_timeseries("bubu_ts" + fmt)
        assert np.allclose(events.time, events2.time)
        assert np.allclose(events.cal_pi, events2.cal_pi)
        assert np.allclose(events.pi, events2.pi)
        assert np.allclose(events.q, events2.q)
        assert np.allclose(events.mjdref, events2.mjdref)
        assert np.allclose(events.gti, events2.gti)
        assert np.allclose(events.energy, events2.energy)
        assert events.header == events2.header
        assert events2.mission == events.mission
        print(events2)
        captured = capsys.readouterr()
        assert "(size 3)" in captured.out
        assert "MJD" in captured.out

    @pytest.mark.parametrize("fmt", [HEN_FILE_EXTENSION, ".ecsv", ".hdf5"])
    def test_filter_events(self, fmt):
        if fmt == ".hdf5" and not HAS_H5PY:
            return
        events = EventList(
            [0, 2, 3.0],
            pi=[1, 2, 3],
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )
        events.q = [2, 3, 4]
        events.cal_pi = events.pi.copy()
        events.energy = np.array([3.0, 4.0, 5.0])
        events.mission = "nustar"
        events.header = Header().tostring()
        outfile = "bubu" + fmt
        save_events(events, outfile)
        main_filter_events([outfile, "--emin", "4", "--emax", "6"])
        outfile_filt = hen_root(outfile) + "_4-6keV" + HEN_FILE_EXTENSION
        events2 = load_events(outfile_filt)
        assert np.allclose(events.time[1:], events2.time)
        assert np.allclose(events.cal_pi[1:], events2.cal_pi)
        assert np.allclose(events.pi[1:], events2.pi)
        assert np.allclose(events.q[1:], events2.q)
        assert np.allclose(events.mjdref, events2.mjdref)
        assert np.allclose(events.gti, events2.gti)
        assert np.allclose(events.energy[1:], events2.energy)
        assert events.header == events2.header
        assert events2.mission == events.mission

    @pytest.mark.parametrize("fmt", [HEN_FILE_EXTENSION, ".ecsv", ".hdf5"])
    def test_load_and_save_lcurve(self, fmt):
        if fmt == ".hdf5" and not HAS_H5PY:
            return
        lcurve = Lightcurve(
            np.linspace(0, 10, 15),
            np.random.poisson(30, 15),
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )
        mask = lcurve.mask
        # Monkeypatch for compatibility with old versions
        lcurve.mission = "bububu"
        lcurve.instr = "bababa"

        save_lcurve(lcurve, "bubu" + fmt)
        lcurve2 = load_lcurve("bubu" + fmt)
        assert np.allclose(lcurve.time[mask], lcurve2.time)
        assert np.allclose(lcurve.counts[mask], lcurve2.counts)
        assert np.allclose(lcurve.mjdref, lcurve2.mjdref)
        assert np.allclose(lcurve.gti, lcurve2.gti)
        assert lcurve.err_dist == lcurve2.err_dist
        assert lcurve.mission == lcurve2.mission
        assert lcurve2.mission == "bububu"
        assert lcurve.instr == lcurve2.instr

    @pytest.mark.parametrize("fmt", [".nc", ".h5", ".p"])
    def test_load_lcurve_with_calculated_attributes(self, fmt):
        """Files listing values that Stingray calculates must load with all versions.

        HENDRICS files made with Stingray < 3.0 contain ``tstart`` and ``tseg``. Stingray
        3.0 calculates them from the times and does not allow setting them. For
        ``meanrate``, this is true in older versions as well.
        """
        if fmt == ".nc" and not HAS_NETCDF:
            pytest.skip("netCDF4 is not installed")
        lcurve = Lightcurve(np.arange(10) + 0.5, np.arange(10), dt=1.0, gti=[[0, 10]])
        lcdict = lcurve.dict()
        lcdict.update({"tstart": 0.0, "tseg": 10.0, "meanrate": 4.5})
        lcdict["__sr__class__type__"] = "Lightcurve"
        fname = "bubu_calculated" + fmt
        save_data(lcdict, fname)

        lcurve2 = load_lcurve(fname)
        assert np.allclose(lcurve2.time, lcurve.time)
        assert np.allclose(lcurve2.counts, lcurve.counts)
        assert np.allclose(lcurve2.gti, lcurve.gti)
        assert np.isclose(lcurve2.tstart, 0)
        assert np.isclose(lcurve2.tseg, 10)
        assert np.isclose(lcurve2.meanrate, 4.5)

    @pytest.mark.parametrize("dtype", ["int32", "int64", "uint32", "uint64"])
    def test_load_and_save_lcurve_integer_counts(self, dtype):
        """Integer arrays must round-trip as plain ndarrays.

        Regression test: netCDF4 applies automatic ``_FillValue``/``valid_range``
        masking to integer variables, which used to make ``load_lcurve`` return
        ``numpy.ma.MaskedArray`` instead of ``numpy.ndarray``. That breaks e.g.
        ``hendrics.binary``, since ``MaskedArray.tofile`` is not implemented.
        """
        counts = np.arange(15, dtype=dtype)
        lcurve = Lightcurve(
            np.linspace(0, 10, 15),
            counts,
            dt=10 / 14,
            mjdref=54385.3254923845,
            gti=[[-0.5, 10.5]],
            skip_checks=True,
        )
        fname = "bubu_int" + HEN_FILE_EXTENSION
        save_lcurve(lcurve, fname)
        lcurve2 = load_lcurve(fname)

        for attr in ["time", "counts", "gti"]:
            value = getattr(lcurve2, attr)
            assert isinstance(value, np.ndarray)
            assert not isinstance(value, np.ma.MaskedArray), f"{attr} is masked"
        assert np.allclose(lcurve.counts, lcurve2.counts)
        # Must be usable where a plain ndarray is expected
        lcurve2.counts.astype("float32").tofile(os.devnull)

    @pytest.mark.parametrize("fmt", [HEN_FILE_EXTENSION, ".ecsv", ".hdf5"])
    def test_load_and_save_pds(self, fmt):
        if fmt == ".hdf5" and not HAS_H5PY:
            return
        pds = Powerspectrum()
        pds.freq = np.linspace(0, 10, 15)
        pds.power = np.random.poisson(30, 15)
        pds.mjdref = 54385.3254923845
        pds.gti = np.longdouble([[-0.5, 3.5]])
        pds.show_progress = True
        pds.amplitude = False

        save_pds(pds, "bubu" + fmt)
        pds2 = load_pds("bubu" + fmt)
        for attr in ["gti", "mjdref", "m", "show_progress", "amplitude"]:
            assert np.allclose(getattr(pds, attr), getattr(pds2, attr))

    @pytest.mark.parametrize("fmt", [HEN_FILE_EXTENSION, ".ecsv", ".hdf5"])
    def test_load_and_save_cpds_only(self, fmt):
        if fmt == ".hdf5" and not HAS_H5PY:
            return
        pds = Crossspectrum()
        pds.freq = np.linspace(0, 10, 15)
        pds.power = np.random.poisson(30, 15) + 1.0j
        pds.mjdref = 54385.3254923845
        pds.gti = np.longdouble([[-0.5, 3.5]])
        pds.show_progress = True
        pds.amplitude = False
        import copy

        pds.cs_all = [copy.deepcopy(pds)]
        pds.subcs = [copy.deepcopy(pds)]
        pds.pds1 = copy.deepcopy(pds)
        pds.unnorm_cs_all = [copy.deepcopy(pds)]
        pds.lc1 = Lightcurve(np.arange(2), [1, 2])

        save_pds(pds, "bubup" + fmt, no_auxil=True)
        pds2 = load_pds("bubup" + fmt)
        for attr in [
            "gti",
            "mjdref",
            "m",
            "show_progress",
            "amplitude",
            "power",
        ]:
            assert np.allclose(getattr(pds, attr), getattr(pds2, attr))

        assert not hasattr(pds2, "pds1")
        assert not hasattr(pds2, "subcs")
        assert not hasattr(pds2, "cs_all")
        assert not hasattr(pds2, "unnorm_cs_all")
        assert not hasattr(pds2, "lc1")

    @pytest.mark.parametrize("fmt", [HEN_FILE_EXTENSION, ".ecsv", ".hdf5"])
    def test_load_and_save_cpds_all(self, fmt):
        if fmt == ".hdf5" and not HAS_H5PY:
            return
        pds = Crossspectrum()
        pds.freq = np.linspace(0, 10, 15)
        pds.power = np.random.poisson(30, 15) + 1.0j
        pds.mjdref = 54385.3254923845
        pds.gti = np.longdouble([[-0.5, 3.5]])
        pds.show_progress = True
        pds.amplitude = False
        pds.cs_all = [pds]
        pds.unnorm_cs_all = [pds]
        pds.subcs = [pds]
        pds.unnorm_subcs = [pds]
        pds.lc1 = Lightcurve(np.arange(2), [1, 2])
        pds.lc2 = [Lightcurve(np.arange(2), [1, 2]), Lightcurve(np.arange(2), [3, 4])]

        with pytest.warns(UserWarning, match="Saving multiple light curves is not supported"):
            save_pds(pds, "bubup" + fmt, save_all=True)
        pds2 = load_pds("bubup" + fmt)
        for attr in [
            "gti",
            "mjdref",
            "m",
            "show_progress",
            "amplitude",
            "power",
        ]:
            assert np.allclose(getattr(pds, attr), getattr(pds2, attr))

        assert hasattr(pds2, "cs_all")
        assert hasattr(pds2, "lc1")
        assert hasattr(pds2, "lc2")
        assert np.allclose(pds2.lc2, pds.lc2[0])
        assert hasattr(pds2, "unnorm_cs_all")
        assert not hasattr(pds2, "unnorm_subcs")
        assert not hasattr(pds2, "subcs")

    def test_load_pds_fails(self):
        pds = EventList([1.0, 2.0, 3.0])
        save_events(pds, self.dum)
        with pytest.raises(ValueError, match="Unrecognized data"):
            load_pds(self.dum)

    def test_load_and_save_xps(self):
        lcurve1 = Lightcurve(
            np.linspace(0, 10, 150),
            np.random.poisson(30, 150),
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )
        lcurve2 = Lightcurve(
            np.linspace(0, 10, 150),
            np.random.poisson(30, 150),
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )

        xps = AveragedCrossspectrum(lcurve1, lcurve2, 1, save_all=True)
        save_pds(xps, self.dum, save_all=True)
        xps2 = load_pds(self.dum)
        assert np.allclose(xps.gti, xps2.gti)
        assert hasattr(xps2, "cs_all")
        if hasattr(xps.cs_all[0], "power"):
            assert np.allclose(xps.cs_all[0].power, xps2.cs_all[0].power)
        else:
            assert np.allclose(xps.cs_all[0], xps2.cs_all[0])
        assert xps.m == xps2.m
        lag, lag_err = xps.time_lag()
        lag2, lag2_err = xps2.time_lag()
        assert np.allclose(lag, lag2)
        assert hasattr(xps2, "pds1")

    def test_load_and_save_xps_no_all(self):
        lcurve1 = Lightcurve(
            np.linspace(0, 10, 150),
            np.random.poisson(30, 150),
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )
        lcurve2 = Lightcurve(
            np.linspace(0, 10, 150),
            np.random.poisson(30, 150),
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )

        xps = AveragedCrossspectrum(lcurve1, lcurve2, 1)

        outfile = "small_xps" + HEN_FILE_EXTENSION

        save_pds(xps, outfile, save_all=False, no_auxil=True)
        xps2 = load_pds(outfile)
        assert np.allclose(xps.gti, xps2.gti)
        assert xps.m == xps2.m
        assert not hasattr(xps2, "pds1")
        remove_pds(outfile)

    def test_load_and_save_xps_quick(self):
        lcurve1 = Lightcurve(
            np.linspace(0, 10, 150),
            np.random.poisson(30, 150),
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )
        lcurve2 = Lightcurve(
            np.linspace(0, 10, 150),
            np.random.poisson(30, 150),
            mjdref=54385.3254923845,
            gti=np.longdouble([[-0.5, 3.5]]),
        )

        xps = AveragedCrossspectrum(lcurve1, lcurve2, 1)

        save_pds(xps, self.dum)
        xps2 = load_pds(self.dum, nosub=True)
        assert np.allclose(xps.gti, xps2.gti)
        assert xps.m == xps2.m

        assert not hasattr(xps2, "pds1")

    def test_high_precision_split1(self):
        C_I, C_F, C_l, k = _split_high_precision_number("C", np.double(0.01), 8)
        assert C_I == 1
        np.testing.assert_almost_equal(C_F, 0, 6)
        assert C_l == -2
        assert k == "double"

    def test_high_precision_split2(self):
        C_I, C_F, C_l, k = _split_high_precision_number("C", np.double(1.01), 8)
        assert C_I == 1
        np.testing.assert_almost_equal(C_F, np.double(0.01), 6)
        assert C_l == 0
        assert k == "double"

    def test_save_longcomplex(self):
        val = np.clongdouble(1.01 + 2.3j)
        data = {"val": val}
        save_data(data, "bubu" + HEN_FILE_EXTENSION)
        data_out = load_data("bubu" + HEN_FILE_EXTENSION)

        assert np.allclose(data["val"], data_out["val"])

    @pytest.mark.skipif("not HAS_C256 or not HAS_NETCDF")
    @pytest.mark.parametrize("shape", ["scalar", "array"])
    def test_save_complex256_keeps_longdouble_precision(self, shape):
        """complex256 survives a round trip at longdouble precision.

        netCDF has no 128-bit float, so the real and the imaginary parts are
        stored separately with the same integer + fraction + exponent split
        used for longdouble floats. The test is that this beats what simply
        casting to complex128 would give -- otherwise the split buys nothing.
        """
        ld = np.longdouble
        if shape == "scalar":
            val = np.clongdouble(ld("123.4567890123456789") + 1j * ld("0.9876543210987654321"))
        else:
            # One power of ten for the whole array, so keep the magnitudes
            # close: the fractional parts are stored as doubles, and their
            # resolution is fixed in absolute terms.
            val = np.array(
                [
                    ld("1234.567890123456789") + 1j * ld("987.6543210987654321"),
                    ld("-2345.678901234567891") + 1j * ld("123.4567890123456789"),
                    ld("1000.000000000000001") + 1j * ld("2500.000000000000003"),
                ],
                dtype=np.clongdouble,
            )

        save_data({"val": val}, "bubu.nc")
        out = np.asarray(load_data("bubu.nc")["val"], dtype=np.clongdouble)

        assert out.dtype == np.dtype(np.clongdouble)
        assert np.shape(out) == np.shape(val)

        error = np.max(np.abs(out - val) / np.abs(val))
        downgraded = np.asarray(np.complex128(val), dtype=np.clongdouble)
        downgrade_error = np.max(np.abs(downgraded - val) / np.abs(val))

        # Better than a complex128 cast, and at longdouble precision
        assert error < downgrade_error
        assert error < 1e-18

    @pytest.mark.skipif("not HAS_NETCDF")
    def test_save_as_netcdf_c32_downgrades_to_complex128(self):
        """The low-level writer can only decrease the precision of a c32.

        The format label is what drives the branch, so this runs everywhere,
        including on the platforms where ``np.complex256`` does not exist.
        """
        fname = "bubu" + HEN_FILE_EXTENSION
        with pytest.warns(AstropyUserWarning, match="complex256 yet unsupported"):
            save_as_netcdf([np.array([1.01 + 2.3j])], ["val"], ["c32"], fname)

        out = read_from_netcdf(fname)["val"]
        assert np.iscomplexobj(out)
        assert np.allclose(out, 1.01 + 2.3j)

    @pytest.mark.skipif("not HAS_NETCDF")
    def test_save_as_netcdf_closes_the_file_on_a_bad_variable(self):
        """A failed write must not leave the netCDF file open.

        A dangling HDF5 handle on a path that is then deleted and recreated
        makes HDF5's file-open cache hand back the stale file, which corrupts
        later reads of it.
        """
        fname = "bubu" + HEN_FILE_EXTENSION
        with pytest.raises(ValueError, match="could not convert string to float"):
            save_as_netcdf([["a", "b"]], ["val"], ["f8"], fname)

        # The real test: the same path can be written and read again
        save_as_netcdf([np.array([1.0, 2.0])], ["val"], ["f8"], fname)
        assert np.allclose(read_from_netcdf(fname)["val"], [1.0, 2.0])

    @pytest.mark.skipif("not HAS_NETCDF")
    def test_read_from_netcdf_bool_roundtrip(self):
        """Booleans saved as ``__bool__True``/``__bool__False`` come back as bools."""
        fname = "bubu" + HEN_FILE_EXTENSION
        save_as_netcdf(["__bool__True", "__bool__False"], ["a", "b"], [str, str], fname)
        out = read_from_netcdf(fname)
        assert out["a"] is True
        assert out["b"] is False

    @pytest.mark.skipif("not HAS_NETCDF")
    def test_netcdf_one_element_array_stays_an_array(self):
        """A one-element array is read back as an array, and a scalar as a scalar (issue 211)."""
        fname = "bubu" + HEN_FILE_EXTENSION
        save_as_netcdf([np.array([1.0]), 2.0], ["arr", "scal"], ["f8", "f8"], fname)
        out = read_from_netcdf(fname)
        assert out["arr"].shape == (1,)
        assert np.ndim(out["scal"]) == 0

        save_events(EventList(time=[1.0], gti=[[0, 5]], mjdref=55000.0), fname)
        assert load_events(fname).time.shape == (1,)

    @pytest.mark.skipif("not HAS_NETCDF")
    def test_read_from_netcdf_never_evaluates_strings(self, tmp_path):
        """A ``__bool__`` string that is not True/False is refused, never executed (issue 207)."""
        fname = "bubu" + HEN_FILE_EXTENSION
        marker = tmp_path / "executed"
        payload = f"__bool__open({str(marker)!r}, 'w').close()"
        save_as_netcdf([payload], ["x"], [str], fname)
        with pytest.raises(ValueError, match="Invalid boolean"):
            read_from_netcdf(fname)
        assert not marker.exists()

    def test_save_as_qdp(self):
        """Test saving arrays in a qdp file."""
        arrays = [np.array([0, 1, 3]), np.array([1, 4, 5])]
        errors = [np.array([1, 1, 1]), np.array([[1, 0.5], [1, 0.5], [1, 1]])]
        save_as_qdp(arrays, errors, filename=os.path.join(self.datadir, "bububu.txt"))
        save_as_qdp(
            arrays,
            errors,
            filename=os.path.join(self.datadir, "bububu.txt"),
            mode="a",
        )

    def test_save_as_ascii(self):
        """Test saving arrays in a ascii file."""
        array = np.array([0, 1, 3])
        errors = np.array([1, 1, 1])
        save_as_ascii(
            [array, errors],
            filename=os.path.join(self.datadir, "bububu.txt"),
            colnames=["array", "err"],
        )

    def test_save_as_ascii_too_many_dims(self):
        """Test saving arrays in a ascii file."""
        array = np.array([0, 1, 3])
        errors = np.array([1, 1, 1])
        dummy_out = "bububu_bad.txt"
        retval = save_as_ascii(
            np.array([[array], [errors]]),
            filename=dummy_out,
            colnames=["array", "err"],
        )
        assert not os.path.exists(dummy_out)
        assert retval == -1

    def test_save_as_ascii_simple_array(self):
        """Test saving arrays in a ascii file."""
        array = np.array([0, 1, 3])
        dummy_out = "bububu_good.txt"
        retval = save_as_ascii(array, filename=dummy_out, colnames=["array"])
        assert os.path.exists(dummy_out)
        os.unlink(dummy_out)

    @classmethod
    def teardown_class(cls):
        cleanup_test_dir(cls.datadir)
        cleanup_test_dir(".")


class TestIOModel:
    """Real unit tests."""

    @classmethod
    def setup_class(cls):
        cls.dum = "bubu" + HEN_FILE_EXTENSION
        cls.model = models.Gaussian1D() + models.Const1D(amplitude=2)

    def test_save_and_load_Astropy_model(self):
        save_model(self.model, "bubu_model.p")
        with pytest.warns(UserWarning, match="Only read pickle files"):
            b, kind, _ = load_model("bubu_model.p")
        assert kind == "Astropy"
        assert isinstance(b, Model)
        assert np.all(self.model.parameters == b.parameters)
        assert np.all(self.model.bounds == b.bounds)
        assert np.all(self.model.fixed == b.fixed)

    def test_save_and_load_callable_model(self):
        constraints0 = {"bounds": ()}
        save_model(_dummy, "bubu_callable.p", constraints=constraints0)
        b, kind, constraints = load_model("bubu_callable.p")
        assert kind == "callable"
        assert callable(b)
        assert np.all(_dummy.__code__.co_argcount == b.__code__.co_argcount)
        assert np.all(_dummy.__defaults__ == b.__defaults__)
        assert np.all(constraints == constraints0)

    def test_save_callable_model_wrong(self):
        with pytest.raises(TypeError, match="Accepted callable models have only"):
            save_model(_dummy_bad, "callable_bad.p")
        assert not os.path.exists("callable_bad.p")

    def test_save_junk_model(self):
        a = "g"
        with pytest.raises(TypeError, match="The model has to be an Astropy model"):
            save_model(a, "bad.p", constraints={"bounds": ()})
        assert not os.path.exists("bad.p")

    def test_load_python_model_callable(self):
        modelstring = """
def model(x, a=2, b=4):
    return x * a + b

constraints = {'fixed': {'a': True}}
"""
        with open("bubu__model__.py", "w") as fobj:
            print(modelstring, file=fobj)
        b, kind, constraints = load_model("bubu__model__.py")
        assert kind == "callable"
        assert callable(b)
        assert b.__code__.co_argcount == 3
        assert b.__defaults__[0] == 2
        assert b.__defaults__[1] == 4
        assert np.all(constraints == {"fixed": {"a": True}})

    def test_load_python_model_Astropy(self):
        modelstring = """
from astropy.modeling import models
model = models.Const1D()
"""
        with open("bubu__model__2__.py", "w") as fobj:
            print(modelstring, file=fobj)
        b, kind, constraints = load_model("bubu__model__2__.py")
        assert isinstance(b, Model)
        assert kind == "Astropy"
        assert b.amplitude == 1

    def test_load_model_input_not_string(self):
        """Input is not a string"""
        with pytest.raises(TypeError, match="modelstring has to be an existing file name"):
            b, kind, _ = load_model(1)

    def test_load_model_input_file_doesnt_exist(self):
        with pytest.raises(FileNotFoundError, match="Model file"):
            b, kind, _ = load_model("dfasjkdaslfj")

    def test_load_model_input_invalid_file_format(self):
        with open("bubu.txt", "w") as fobj:
            print(1, file=fobj)
        with pytest.raises(TypeError, match="Unknown file type"):
            b, kind, _ = load_model("bubu.txt")

    def test_load_data_fails(self):
        with pytest.raises(TypeError, match="The file type is not recognized"):
            load_data("a_file.fits")

    @classmethod
    def teardown_class(cls):
        cleanup_test_dir(".")
