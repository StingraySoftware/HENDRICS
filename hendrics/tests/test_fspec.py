import os
import warnings

import numpy as np

try:
    import numpy.exceptions
    from numpy.exceptions import ComplexWarning
except ImportError:
    from numpy import ComplexWarning

import pytest
import stingray
from stingray import AveragedCrossspectrum, EventList, Lightcurve

from astropy import log
from astropy.modeling import models
from hendrics import (
    base,
    fspec,
    io,
    lcurve,
    modeling,
    plot,
    read_events,
    rebin,
    save_as_xspec,
    sum_fspec,
    timelags,
)
from hendrics.base import HENDRICS_STAR_VALUE, touch
from hendrics.fspec import calc_cpds, calc_pds
from hendrics.tests import _dummy_par

from . import cleanup_test_dir

try:
    FileNotFoundError
except NameError:
    FileNotFoundError = IOError

HEN_FILE_EXTENSION = io.HEN_FILE_EXTENSION

log.setLevel("DEBUG")
# log.basicConfig(filename='HEN.log', level=log.DEBUG, filemode='w')


def test_model_frequency_interval_in_log_rebinned_pds(tmp_path):
    """Fitting a frequency interval works when each bin averages a different number of powers.

    The white noise level of a Leahy-normalized spectrum is 2.
    """
    rng = np.random.default_rng(1234)
    events = EventList(np.sort(rng.uniform(0, 1000, 20000)), gti=[[0, 1000]], mjdref=55000)
    pds = stingray.AveragedPowerspectrum(
        events, segment_size=10, dt=0.01, norm="leahy", silent=True
    ).rebin_log(0.05)
    pdsfile = str(tmp_path / ("log_pds" + HEN_FILE_EXTENSION))
    io.save_pds(pds, pdsfile)
    modelfile = str(tmp_path / "model.p")
    io.save_model(models.Const1D(3.0), modelfile)

    modeling.main_model([pdsfile, "-m", modelfile, "--frequency-interval", "1", "10"])

    model, _, _ = io.load_model(str(tmp_path / "log_pds_bestfit.p"))
    assert np.isclose(model.amplitude.value, 2, atol=0.1)


def test_model_with_fixed_parameters(tmp_path, monkeypatch):
    """``HENmodel`` fits the free parameters, and leaves the fixed ones as they are."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1234)
    freq = np.arange(1, 1001) / 100
    pds = stingray.Powerspectrum()
    pds.freq, pds.df, pds.m, pds.norm = freq, 0.01, 100, "leahy"
    pds.power = (2 + 10 / (1 + (2 * (freq - 3)) ** 2)) * rng.gamma(100, 1 / 100, freq.size)
    pds.power_err = pds.power / 10
    pdsfile = str(tmp_path / ("qpo_pds" + HEN_FILE_EXTENSION))
    io.save_pds(pds, pdsfile)
    (tmp_path / "fixed_model.py").write_text(
        "from astropy.modeling.models import Const1D, Lorentz1D\n"
        "model = Lorentz1D(amplitude=5, x_0=3, fwhm=0.7) + Const1D(1.5)\n"
        "model.x_0_0.fixed = True\n"
    )

    modeling.main_model([pdsfile, "-m", "fixed_model.py"])

    model = io.load_pds(str(tmp_path / ("qpo_pds_fit" + HEN_FILE_EXTENSION))).best_fits[0]
    assert model.x_0_0.value == 3
    assert np.isclose(model.fwhm_0.value, 1, rtol=0.1)
    assert np.isclose(model.amplitude_1.value, 2, rtol=0.05)
    assert np.isclose(model.amplitude_0.value, 10, rtol=0.1)


@pytest.mark.parametrize("options", [[], ["--lombscargle"]])
def test_rebin_joins_this_number_of_bins(options, tmp_path):
    """``HENfspec -r 4`` averages the powers in groups of 4 bins, in all spectra."""
    rng = np.random.default_rng(1234)
    files = []
    for instr in ["fpma", "fpmb"]:
        times = np.sort(rng.uniform(0, 64, 5000))
        files.append(str(tmp_path / (instr + "_ev" + HEN_FILE_EXTENSION)))
        io.save_events(EventList(times, gti=[[0, 64]], mjdref=55000, instr=instr), files[-1])

    results = []
    for rebinning in [[], ["-r", "4"]]:
        fspec.main([*files, "-b", "0.05", "-f", "16", *options, *rebinning])
        results.append(
            [io.load_pds(str(f)) for f in sorted(tmp_path.glob("*pds" + HEN_FILE_EXTENSION))]
        )

    assert len(results[0]) == len(results[1]) == 3
    for original, rebinned in zip(*results):
        n = original.freq.size // 4
        assert rebinned.freq.size == n
        assert np.isclose(rebinned.df, 4 * original.df)
        for attr in ["freq", "power"]:
            groups = getattr(original, attr)[: 4 * n].reshape(n, 4)
            assert np.allclose(getattr(rebinned, attr), groups.mean(axis=1))


def test_pds_fails_noclobber_exists():
    touch("bububu")
    with pytest.warns(UserWarning, match="File exists, and noclobber"):
        calc_pds("bla.p", 512, outname="bububu", noclobber=True)
    os.unlink("bububu")


def test_cpds_fails_noclobber_exists():
    touch("bububu")
    with pytest.warns(UserWarning, match="File exists, and noclobber"):
        calc_cpds("bla.p", "blu.p", 512, outname="bububu", noclobber=True)
    os.unlink("bububu")


def test_distributed_pds():
    events = EventList(np.sort(np.random.uniform(0, 1000, 1000)), gti=np.asarray([[0.0, 1000]]))
    single_periodogram = stingray.AveragedPowerspectrum(
        events,
        segment_size=100,
        dt=0.1,
        norm="leahy",
        use_common_mean=False,
    )
    pds_iterable = fspec._provide_periodograms(events, 100, 0.1, "leahy")
    pds_distr = fspec.average_periodograms(pds_iterable)
    assert np.allclose(pds_distr.power, single_periodogram.power)
    assert np.allclose(pds_distr.freq, single_periodogram.freq)
    assert pds_distr.m == single_periodogram.m


def simulate_noise_spectrum(rng, n_segments, cross=False):
    """Power spectrum, or cross spectrum, of light curves that only contain photon noise."""
    lcs = [
        stingray.Lightcurve(
            np.arange(n_segments * 128) + 0.5,
            rng.poisson(100, n_segments * 128),
            gti=[[0, n_segments * 128]],
            dt=1,
            skip_checks=True,
        )
        for _ in range(1 + cross)
    ]
    cls = AveragedCrossspectrum if cross else stingray.AveragedPowerspectrum
    spectrum = cls(*lcs, segment_size=128, norm="leahy", silent=True)
    spectrum.fftlen = 128
    return spectrum


@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("rebin_factor", [None, 0.2])
def test_errors_of_the_sum(cross, rebin_factor):
    """The error bars of a sum of spectra are equal to the scatter of its powers.

    The files have different lengths. With the geometrical rebinning, each bin averages a different
    number of powers.
    """
    rng = np.random.default_rng(1)
    deviations = []
    for _ in range(20):
        spectra = [simulate_noise_spectrum(rng, n, cross) for n in (20, 60, 100)]
        if rebin_factor is not None:
            spectra = [spectrum.rebin_log(rebin_factor) for spectrum in spectra]
        total = fspec.average_periodograms(spectra)
        power, error = total.power - (0 if cross else 2), total.power_err
        deviations.append(power.real / error.real)
        if cross:
            deviations.append(power.imag / error.imag)
    assert np.isclose(np.std(np.concatenate(deviations)), 1, atol=0.12)


def test_average_periodograms_empty_raises():
    """An empty iterable used to raise ``UnboundLocalError`` on ``tot_contents``."""
    with pytest.raises(ValueError, match="No periodograms to average"):
        fspec.average_periodograms([])


@pytest.mark.parametrize("ftype", ["events", "lc"])
@pytest.mark.parametrize("shift", [0.0025, 1])
def test_cpds_different_reference_times(tmp_path, ftype, shift):
    """All the data are used if the times of the second file start from another date."""
    rng = np.random.default_rng(1)
    files = [str(tmp_path / f"{name}{HEN_FILE_EXTENSION}") for name in ["a", "b", "b_shifted"]]
    data = [EventList(np.sort(rng.uniform(0, 640, 6400)), gti=[[0, 640]], mjdref=55000)]
    data.append(EventList(np.sort(rng.uniform(0, 640, 6400)), gti=[[0, 640]], mjdref=55000))
    if ftype == "lc":
        data = [events.to_lc(dt=1 / 16) for events in data]
    data.append(data[1].change_mjdref(55000 + shift))
    for name, series in zip(files, data):
        series.instr = os.path.basename(name)[0]
        (io.save_events if ftype == "events" else io.save_lcurve)(series, name)

    spectra = []
    for second in files[1:]:
        outname = str(tmp_path / f"out{HEN_FILE_EXTENSION}")
        calc_cpds(files[0], second, 16, bintime=1 / 16, outname=outname)
        spectra.append(io.load_pds(outname))
    assert spectra[0].m == spectra[1].m == 40
    assert np.allclose(spectra[0].power, spectra[1].power, atol=0.05)


def test_distributed_cpds():
    events1 = EventList(np.sort(np.random.uniform(0, 1000, 1000)), gti=np.asarray([[0.0, 1000]]))
    events2 = EventList(np.sort(np.random.uniform(0, 1000, 1000)), gti=np.asarray([[0.0, 1000]]))
    single_periodogram = stingray.AveragedCrossspectrum(
        events1,
        events2,
        segment_size=100,
        dt=0.1,
        norm="leahy",
        use_common_mean=False,
    )

    pds_iterable = fspec._provide_cross_periodograms(events1, events2, 100, 0.1, "leahy")
    pds_distr = fspec.average_periodograms(pds_iterable)
    assert np.allclose(pds_distr.power, single_periodogram.power)
    assert np.allclose(pds_distr.freq, single_periodogram.freq)
    assert pds_distr.m == single_periodogram.m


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

        cls.par = _dummy_par("bubububu.par")

        cls.ev_fileA = os.path.join(cls.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION)
        cls.ev_fileB = os.path.join(cls.datadir, "monol_testB_nustar_fpmb_ev" + HEN_FILE_EXTENSION)
        for fname in [cls.ev_fileA, cls.ev_fileB]:
            if os.path.exists(fname):
                os.unlink(fname)

        cls.par = _dummy_par("bubububu.par")
        data_a, data_b = (
            os.path.join(cls.datadir, "monol_testA.evt"),
            os.path.join(cls.datadir, "monol_testB.evt"),
        )
        command = f"{data_a} {data_b}"
        read_events.main(command.split())

        command = f"{cls.ev_fileA} {cls.ev_fileB}  --nproc 2 -b -1"
        lcurve.main(command.split())
        cls.lcA = cls.ev_fileA.replace("_ev", "_lc")
        cls.lcB = cls.ev_fileB.replace("_ev", "_lc")

        pdsA = os.path.join(
            cls.datadir,
            "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds" + HEN_FILE_EXTENSION,
        )
        pdsB = os.path.join(
            cls.datadir,
            "monol_testB_nustar_fpmb_0d000244141_128_leahy_3-50keV_pds" + HEN_FILE_EXTENSION,
        )
        cpds = os.path.join(
            cls.datadir,
            "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds" + HEN_FILE_EXTENSION,
        )

        command = f"{cls.ev_fileA} {cls.ev_fileB} -f 128 -k PDS --save-all --norm leahy --emin 3 --emax 50"
        fspec.main(command.split())

        command = f"{cls.ev_fileA} {cls.ev_fileB} -f 128 -k CPDS --save-all --norm leahy --emin 3 --emax 50"
        fspec.main(command.split())

        for pds in [pdsA, pdsB, cpds]:
            assert os.path.exists(pds)

    def test_pds_leahy_emax_only(self):
        """Test PDS production."""
        evdata = self.ev_fileA

        command = f"{evdata} -f 128 -k PDS --save-all --norm leahy -b {1} --emax 50"
        fspec.main(command.split())

        out = os.path.join(
            self.datadir,
            f"monol_testA_nustar_fpma_1_128_leahy_{HENDRICS_STAR_VALUE}-50keV_pds"
            + HEN_FILE_EXTENSION,
        )
        assert os.path.exists(out)
        io.remove_pds(out)

    def test_pds_leahy_emin_only(self):
        """Test PDS production."""
        evdata = self.ev_fileA

        command = f"{evdata} -f 128 -k PDS --save-all --norm leahy -b {1} --emin 3"
        fspec.main(command.split())

        out = os.path.join(
            self.datadir,
            f"monol_testA_nustar_fpma_1_128_leahy_3-{HENDRICS_STAR_VALUE}keV_pds"
            + HEN_FILE_EXTENSION,
        )
        assert os.path.exists(out)
        io.remove_pds(out)

    def test_pds_leahy(self):
        """Test PDS production."""
        evdata = self.ev_fileA
        lcdata = self.lcA

        command = f"{evdata} -f 128. -k PDS --norm leahy -b -1"
        fspec.main(command.split())
        evout = evdata.replace("_ev", "_0d5_128_leahy_pds")
        assert os.path.exists(evout)
        evpds = io.load_pds(evout)
        io.remove_pds(evout)

        command = f"{lcdata} -f 128. -k PDS --save-all --norm leahy"
        fspec.main(command.split())
        lcout = lcdata.replace("_lc", "_0d000244141_128_leahy_pds")
        assert os.path.exists(lcout)
        lcpds = io.load_pds(lcout)
        io.remove_pds(lcout)

        assert np.allclose(evpds.power, lcpds.power)

    def test_pds_leahy_lombscargle(self):
        """Test PDS production."""
        evdata = self.ev_fileA
        lcdata = self.lcA

        command = f"{evdata} -k PDS --norm leahy --lombscargle -b -1"
        fspec.main(command.split())
        evout = evdata.replace("_ev", "_0d5_512_leahy_LS_pds")
        assert os.path.exists(evout)
        evpds = io.load_pds(evout)
        io.remove_pds(evout)

        command = f"{lcdata} -k PDS --norm leahy --lombscargle"
        fspec.main(command.split())
        lcout = lcdata.replace("_lc", "_0d000244141_512_leahy_LS_pds")
        assert os.path.exists(lcout)
        lcpds = io.load_pds(lcout)
        io.remove_pds(lcout)

        assert np.allclose(evpds.power, lcpds.power)

    def test_pds_leahy_fillgtis(self):
        """Test PDS production."""
        evdata = self.ev_fileA
        lcdata = self.lcA

        command = f"{evdata} -k PDS --norm leahy --fill-short-btis 1 -b -1"
        fspec.main(command.split())
        evout = evdata.replace("_ev", "_0d5_512_leahy_fill1_pds")
        assert os.path.exists(evout)
        evpds = io.load_pds(evout)
        io.remove_pds(evout)

        command = f"{lcdata} -k PDS --norm leahy --fill-short-btis 1"
        fspec.main(command.split())
        lcout = lcdata.replace("_lc", "_0d000244141_512_leahy_fill1_pds")
        assert os.path.exists(lcout)
        lcpds = io.load_pds(lcout)
        io.remove_pds(lcout)

        assert np.allclose(evpds.power, lcpds.power)

    def test_cpds_leahy_lombscargle(self):
        """Test PDS production."""
        evdata1 = self.ev_fileA
        evdata2 = self.ev_fileB

        command = f"{evdata1} {evdata2} -k CPDS --norm leahy --lombscargle -b -1"
        fspec.main(command.split())
        evout = (
            evdata1.replace("fpma", "fpm")
            .replace("testA", "test")
            .replace("_ev", "_0d5_512_leahy_LS_cpds")
        )
        assert os.path.exists(evout)
        evpds = io.load_pds(evout)
        io.remove_pds(evout)

    def test_cpds_leahy_fillgti(self):
        """Test PDS production."""
        evdata1 = self.ev_fileA
        evdata2 = self.ev_fileB

        command = f"{evdata1} {evdata2} -k CPDS --norm leahy --fill-short-btis 1 -b -1"
        fspec.main(command.split())
        evout = (
            evdata1.replace("fpma", "fpm")
            .replace("testA", "test")
            .replace("_ev", "_0d5_512_leahy_fill1_cpds")
        )
        assert os.path.exists(evout)
        evpds = io.load_pds(evout)
        io.remove_pds(evout)

    def test_pds_save_nothing(self):
        evdata = self.ev_fileA
        lcdata = self.lcA
        evout = evdata.replace("_ev", "_0d5_128_leahy_pds")
        lcout = lcdata.replace("_lc", "_1_128_leahy_pds")

        command = f"{evdata} -f 128 -k PDS --norm leahy --no-auxil -b 0.5"
        fspec.main(command.split())
        assert os.path.exists(evout)
        evpds = io.load_pds(evout)
        assert not os.path.exists(evout.replace(HEN_FILE_EXTENSION, ""))
        io.remove_pds(evout)

        command = f"{lcdata} -f 128 -k PDS --norm leahy --no-auxil -b 1"
        fspec.main(command.split())
        assert os.path.exists(lcout)
        lcpds = io.load_pds(lcout)
        assert not os.path.exists(evout.replace(HEN_FILE_EXTENSION, ""))

        io.remove_pds(lcout)

        assert np.allclose(evpds.power, lcpds.power)

    @pytest.mark.parametrize("data_kind", ["events", "lc"])
    @pytest.mark.parametrize("lombscargle", [False, True])
    def test_pds(self, data_kind, lombscargle):
        """Test PDS production."""
        if data_kind == "events":
            label = "_ev"
        else:
            label = "_lc"

        outA = os.path.join(
            self.datadir, "monol_testA_nustar_fpma_0d5_16_frac_pds" + HEN_FILE_EXTENSION
        )
        outB = os.path.join(
            self.datadir, "monol_testB_nustar_fpmb_0d5_16_frac_pds" + HEN_FILE_EXTENSION
        )
        if lombscargle:
            outA = outA.replace("pds", "LS_pds")
            outB = outB.replace("pds", "LS_pds")

        if os.path.exists(outA):
            io.remove_pds(outA)
        if os.path.exists(outB):
            io.remove_pds(outB)
        opts = "-f 16 --save-all --save-dyn -k PDS -b 0.5 --norm frac"
        if lombscargle:
            opts += " --lombscargle"
        data_a, data_b = (
            os.path.join(self.datadir, f"monol_testA_nustar_fpma{label}") + HEN_FILE_EXTENSION,
            os.path.join(self.datadir, f"monol_testB_nustar_fpmb{label}") + HEN_FILE_EXTENSION,
        )
        command = f"{opts} {data_a} {data_b}"
        fspec.main(command.split())

        assert os.path.exists(outA)
        assert os.path.exists(outB)

        new_pdsA = io.load_pds(outA)
        new_pdsB = io.load_pds(outB)
        for pds in [new_pdsA, new_pdsB]:
            if not lombscargle:
                assert hasattr(pds, "cs_all")
                assert len(pds.cs_all) == pds.m
            assert pds.norm == "frac"

        # The folder with the same name is there only if some file was written in it
        io.remove_pds(outA)
        io.remove_pds(outB)

    @pytest.mark.parametrize("data_kind", ["events", "lc"])
    def test_ignore_gti(self, data_kind):
        """Test PDS production ignoring gti."""
        if data_kind == "events":
            label = "_ev"
        else:
            label = "_lc"

        data_a, data_b = (
            os.path.join(self.datadir, f"monol_testA_nustar_fpma{label}") + HEN_FILE_EXTENSION,
            os.path.join(self.datadir, f"monol_testB_nustar_fpmb{label}") + HEN_FILE_EXTENSION,
        )
        command = f"{data_a} {data_b} -f 128 --ignore-gtis"
        fspec.main(command.split())

        outA = os.path.join(
            self.datadir, "monol_testA_nustar_fpma_0d000244141_128_leahy_pds" + HEN_FILE_EXTENSION
        )
        outB = os.path.join(
            self.datadir, "monol_testB_nustar_fpmb_0d000244141_128_leahy_pds" + HEN_FILE_EXTENSION
        )
        assert os.path.exists(outA)
        assert os.path.exists(outB)
        os.unlink(outA)
        os.unlink(outB)

    @pytest.mark.parametrize("kind", ["PDS", "CPDS"])
    def test_pds_events_big(self, kind):
        """Test PDS production."""
        labelA = "nustar_fpma_ev"
        labelB = "nustar_fpmb_ev"
        data_a, data_b = (
            os.path.join(self.datadir, f"monol_testA_{labelA}") + HEN_FILE_EXTENSION,
            os.path.join(self.datadir, f"monol_testB_{labelB}") + HEN_FILE_EXTENSION,
        )
        command = f"{data_a} {data_b} -f 16 -k {kind} --norm frac"
        fspec.main(command.split())

    def test_cpds_ignore_instr(self):
        """Test CPDS production."""
        out = os.path.join(self.datadir, "ignore_instr") + HEN_FILE_EXTENSION
        command = (
            f"{self.lcA} {self.lcB} -f 128 --save-dyn -k CPDS --save-all --ignore-instr"
            f" -o {out} --debug"
        )

        fspec.main(command.split())

    def test_cpds_rms_norm(self):
        """Test CPDS production."""
        out = os.path.join(self.datadir, "monol_test_3-50keV_rms")
        command = f"{self.lcA} {self.lcB} -f 128 --save-dyn -k CPDS --save-all --norm rms -o {out}"

        fspec.main(command.split())

    def test_cpds_wrong_norm(self):
        """Test CPDS production."""
        out = os.path.join(self.datadir, "monol_test_3-50keV_wrong")
        command = f"{self.lcA} {self.lcB} -f 128 --save-dyn -k CPDS --norm blablabla -o {out}"
        with pytest.warns(UserWarning, match="Beware! Unknown normalization"):
            fspec.main(command.split())

    def test_wrong_kind(self):
        """An unknown -k value must be refused, not silently ignored."""
        command = f"{self.lcA} {self.lcB} -f 128 -k cos"
        with pytest.raises(SystemExit):
            fspec.main(command.split())

    def test_cpds_dtbig(self):
        """Test CPDS production."""
        out = os.path.join(self.datadir, "monol_test_1_128_leahy_3-50keV_dtb")
        command = f"{self.lcA} {self.lcB} -f 128 --save-dyn -k CPDS --save-all --norm frac -o {out}"
        command += " -b 1"
        fspec.main(command.split())

    def test_sumpds(self):
        """Test the sum of pdss."""
        sum_fspec.main(
            [
                os.path.join(
                    self.datadir, "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds"
                )
                + HEN_FILE_EXTENSION,
                os.path.join(
                    self.datadir, "monol_testB_nustar_fpmb_0d000244141_128_leahy_3-50keV_pds"
                )
                + HEN_FILE_EXTENSION,
                "-o",
                os.path.join(self.datadir, "monol_test_sum" + HEN_FILE_EXTENSION),
            ]
        )

    def test_rebinpds(self):
        """Test PDS rebinning 1."""
        data = (
            os.path.join(self.datadir, "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds")
            + HEN_FILE_EXTENSION
        )
        command = f"{data} -r 2"
        rebin.main(command.split())
        os.path.exists(
            os.path.join(
                self.datadir,
                "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds_rebin2"
                + HEN_FILE_EXTENSION,
            )
        )

    def test_rebinpds_geom(self):
        """Test geometrical PDS rebinning."""
        data_a, data_b = (
            os.path.join(self.datadir, "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds")
            + HEN_FILE_EXTENSION,
            os.path.join(self.datadir, "monol_testB_nustar_fpmb_0d000244141_128_leahy_3-50keV_pds")
            + HEN_FILE_EXTENSION,
        )
        command = f"{data_a} {data_b} -r 1.03"
        rebin.main(command.split())
        os.path.exists(
            os.path.join(
                self.datadir,
                "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds_rebin1.03"
                + HEN_FILE_EXTENSION,
            )
        )
        os.path.exists(
            os.path.join(
                self.datadir,
                "monol_testB_nustar_fpmb_0d000244141_128_leahy_3-50keV_pds_rebin1.03"
                + HEN_FILE_EXTENSION,
            )
        )

    def test_rebincpds(self):
        """Test CPDS rebinning."""
        data = (
            os.path.join(self.datadir, "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds")
            + HEN_FILE_EXTENSION
        )
        command = f"{data} -r 2"
        rebin.main(command.split())
        assert os.path.exists(
            os.path.join(
                self.datadir,
                "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds_rebin2"
                + HEN_FILE_EXTENSION,
            )
        )

    def test_rebincpds_geom(self):
        """Test CPDS geometrical rebinning."""
        data = (
            os.path.join(self.datadir, "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds")
            + HEN_FILE_EXTENSION
        )
        command = f"{data} -r 1.03"
        rebin.main(command.split())
        os.path.exists(
            os.path.join(
                self.datadir,
                "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds_rebin1.03"
                + HEN_FILE_EXTENSION,
            )
        )

    def test_save_lags(self):
        fname = os.path.join(
            self.datadir,
            "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds_rebin2" + HEN_FILE_EXTENSION,
        )
        timelags.main([fname])
        out = base.hen_root(fname) + "_lags.qdp"
        assert os.path.exists(out)

    def test_save_lags_lombscargle(self):
        """A Lomb-Scargle cross spectrum returns the lags without error bars.

        ``time_lag`` gives an ``(lag, lag_err)`` tuple for an averaged cross
        spectrum but a bare array here, since there is no ensemble to take the
        errors from. The old check was ``len(lag) == 2``, which happens to work
        only as long as the lag array is not two elements long.
        """
        command = f"{self.ev_fileA} {self.ev_fileB} -k CPDS --norm leahy --lombscargle -b -1"
        fspec.main(command.split())
        fname = (
            self.ev_fileA.replace("fpma", "fpm")
            .replace("testA", "test")
            .replace("_ev", "_0d5_512_leahy_LS_cpds")
        )
        assert os.path.exists(fname)

        timelags.main([fname])
        out = base.hen_root(fname) + "_lags.qdp"
        assert os.path.exists(out)

        # Two columns (freq, lag), not three: there are no error bars
        assert np.genfromtxt(out).shape[1] == 2

    def test_fit_pds(self):
        modelstring = """
from astropy.modeling import models
model = models.Const1D()
        """
        modelfile = "bubu__model__.py"
        with open(modelfile, "w") as fobj:
            print(modelstring, file=fobj)
        pdsfile1 = os.path.join(
            self.datadir,
            "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds" + HEN_FILE_EXTENSION,
        )
        pdsfile2 = os.path.join(
            self.datadir,
            "monol_testB_nustar_fpmb_0d000244141_128_leahy_3-50keV_pds" + HEN_FILE_EXTENSION,
        )

        command = f"{pdsfile1} {pdsfile2} -m {modelfile} --frequency-interval 0 10"
        modeling.main_model(command.split())

        out0 = os.path.join(
            self.datadir, "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds_bestfit.p"
        )
        out1 = os.path.join(
            self.datadir, "monol_testB_nustar_fpmb_0d000244141_128_leahy_3-50keV_pds_bestfit.p"
        )
        assert os.path.exists(out0)
        assert os.path.exists(out1)
        m, k, c = io.load_model(
            os.path.join(
                self.datadir, "monol_testB_nustar_fpmb_0d000244141_128_leahy_3-50keV_pds_bestfit.p"
            )
        )
        assert hasattr(m, "amplitude")
        os.unlink(out0)
        os.unlink(out1)

        out0 = os.path.join(
            self.datadir,
            "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds_fit" + HEN_FILE_EXTENSION,
        )
        out1 = os.path.join(
            self.datadir,
            "monol_testB_nustar_fpmb_0d000244141_128_leahy_3-50keV_pds_fit" + HEN_FILE_EXTENSION,
        )
        assert os.path.exists(out0)
        assert os.path.exists(out1)
        spec = io.load_pds(out0)
        assert hasattr(spec, "best_fits")

    def test_fit_cpds(self):
        modelstring = """
from astropy.modeling import models
model = models.Const1D()
        """
        modelfile = "bubu__model__.py"
        with open(modelfile, "w") as fobj:
            print(modelstring, file=fobj)
        pdsfile1 = os.path.join(
            self.datadir,
            "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds" + HEN_FILE_EXTENSION,
        )

        command = f"{pdsfile1} -m {modelfile} --frequency-interval 0 10"

        with warnings.catch_warnings():
            warnings.simplefilter("error", ComplexWarning)
            modeling.main_model(command.split())

        out0 = os.path.join(
            self.datadir, "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds_bestfit.p"
        )
        assert os.path.exists(out0)
        m, k, c = io.load_model(out0)
        assert hasattr(m, "amplitude")
        os.unlink(out0)

        out0 = os.path.join(
            self.datadir,
            "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds_fit" + HEN_FILE_EXTENSION,
        )
        assert os.path.exists(out0)
        spec = io.load_pds(out0)
        assert hasattr(spec, "best_fits")

    def test_fit_pds_f_no_of_intervals_invalid(self):
        modelstring = """
from astropy.modeling import models
model = models.Const1D()
        """
        modelfile = "bubu__model__.py"
        with open(modelfile, "w") as fobj:
            print(modelstring, file=fobj)
        pdsfile1 = os.path.join(
            self.datadir,
            "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds" + HEN_FILE_EXTENSION,
        )
        pdsfile2 = os.path.join(
            self.datadir,
            "monol_testB_nustar_fpmb_0d000244141_128_leahy_3-50keV_pds" + HEN_FILE_EXTENSION,
        )

        command = f"{pdsfile1} {pdsfile2} -m {modelfile} --frequency-interval 0 1 9"
        with pytest.raises(ValueError, match="Invalid number of frequencies specified"):
            modeling.main_model(command.split())

    def test_savexspec(self, monkeypatch):
        """The text file for Xspec is written also without HEASOFT, needed for the rest."""
        root = os.path.join(
            self.datadir, "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds_rebin2"
        )
        monkeypatch.setenv("PATH", "")
        save_as_xspec.main([root + HEN_FILE_EXTENSION])
        assert os.path.exists(root + "_xsp.dat")
        with pytest.raises(RuntimeError, match="HEASOFT"):
            save_as_xspec.main([root + HEN_FILE_EXTENSION, "--flx2xsp"])

    def test_savexspec_cpds(self, monkeypatch):
        """From a cross spectrum, the lags are also written, and converted (here, without HEASOFT)."""
        converted = []
        monkeypatch.setattr(save_as_xspec, "run_flx2xsp", lambda *args: converted.append(args))
        root = os.path.join(
            self.datadir, "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds_rebin1.03"
        )
        save_as_xspec.main([root + HEN_FILE_EXTENSION, "--flx2xsp"])
        lags_root = root + "_lags"
        assert converted == [(root + "_xsp.dat", root), (lags_root + "_xsp.dat", lags_root)]
        assert all(os.path.exists(infile) for infile, _ in converted)

    def test_plot_lin(self):
        """Test plotting with linear axes."""
        pname = (
            os.path.join(
                self.datadir, "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds_fit"
            )
            + HEN_FILE_EXTENSION
        )
        cname = (
            os.path.join(
                self.datadir, "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds_fit"
            )
            + HEN_FILE_EXTENSION
        )
        lname = os.path.join(self.datadir, "monol_testA_nustar_fpma_lc") + HEN_FILE_EXTENSION
        plot.main(
            [
                pname,
                cname,
                lname,
                "--noplot",
                "--xlin",
                "--ylin",
                "-o",
                "dummy.qdp",
            ]
        )
        plot.main(
            [
                lname,
                "--noplot",
                "--axes",
                "time",
                "counts",
                "--xlin",
                "--ylin",
                "-o",
                "dummy.qdp",
            ]
        )
        io.remove_pds(pname)
        io.remove_pds(cname)

    def test_plot_log(self):
        """Test plotting with log axes."""
        pname = os.path.join(
            self.datadir,
            "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds_rebin1.03"
            + HEN_FILE_EXTENSION,
        )
        cname = os.path.join(
            self.datadir,
            "monol_test_nustar_fpm_0d000244141_128_leahy_3-50keV_cpds_rebin1.03"
            + HEN_FILE_EXTENSION,
        )

        plot.main(
            [
                pname,
                cname,
                "--xlog",
                "--ylog",
                "--noplot",
                "--white-sub",
                "-o",
                "dummy.qdp",
            ]
        )
        plot.main(
            [
                pname,
                "--noplot",
                "--axes",
                "power",
                "power_err",
                "--xlin",
                "--ylin",
                "-o",
                "dummy.qdp",
            ]
        )

    def test_plot_save_figure(self):
        """Test plotting and saving figure."""
        pname = os.path.join(
            self.datadir,
            "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds_rebin1.03"
            + HEN_FILE_EXTENSION,
        )
        plot.main(
            [
                pname,
                "--noplot",
                "--figname",
                os.path.join(
                    self.datadir,
                    "monol_testA_nustar_fpma_0d000244141_128_leahy_3-50keV_pds_rebin1.03.png",
                ),
                "-o",
                "dummy.qdp",
            ]
        )

    @classmethod
    def teardown_class(self):
        """Test a full run of the scripts (command lines)."""

        cleanup_test_dir(self.datadir)
        cleanup_test_dir(".")


@pytest.mark.parametrize("options", [[], ["--no-auxil"]])
def test_errors_of_the_lags(tmp_path, monkeypatch, options):
    """The errors of the lags from files are the same as those that Stingray gives in memory.

    Files made by older versions of HENDRICS contain the error on the time lag, instead of the one on the
    phase lag. They must also give the right errors.
    """
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1234)
    events = []
    for name in ["a", "b"]:
        ev = EventList(np.sort(rng.uniform(0, 256, 20000)), gti=[[0, 256]], mjdref=55000)
        ev.instr = name
        io.save_events(ev, name + "_ev" + HEN_FILE_EXTENSION)
        events.append(ev)
    fspec.calc_cpds(
        "a_ev" + HEN_FILE_EXTENSION,
        "b_ev" + HEN_FILE_EXTENSION,
        fftlen=4,
        bintime=0.125,
        outname="new_cpds" + HEN_FILE_EXTENSION,
        no_auxil="--no-auxil" in options,
    )
    expected = AveragedCrossspectrum(*events, dt=0.125, segment_size=4, norm="leahy", silent=True)
    lag, lag_err = expected.time_lag()

    old = io.load_pds("new_cpds" + HEN_FILE_EXTENSION)
    old.lag, old.lag_err = lag, lag_err
    io.save_pds(old, "old_cpds" + HEN_FILE_EXTENSION, no_auxil="--no-auxil" in options)

    for name in ["new", "old"]:
        timelags.main([f"{name}_cpds{HEN_FILE_EXTENSION}"])
        saved = np.genfromtxt(f"{name}_lags.qdp", skip_header=1)
        assert np.allclose(saved[:, 1], lag)
        assert np.allclose(saved[:, 2], lag_err)


def test_fspec_exit_code_is_1_when_one_input_fails(tmp_path, monkeypatch):
    """A bad input does not stop the good ones, but the command ends with exit code 1.

    The good file must still be written; the bad one (not an event file) is reported
    as a failed input and ``main`` returns 1 instead of ``None``.
    """
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1234)
    events = EventList(np.sort(rng.uniform(0, 1000, 5000)), gti=[[0, 1000]], mjdref=55000)
    good = str(tmp_path / ("good" + HEN_FILE_EXTENSION))
    io.save_events(events, good)
    bad = str(tmp_path / "bad.evt")
    with open(bad, "w") as fobj:
        fobj.write("this is not an event file\n")

    assert fspec.main([good, bad, "-k", "PDS", "-b", "0.01", "-f", "100"]) == 1
    assert any(name.startswith("good_") for name in os.listdir(tmp_path))


def test_fspec_exit_code_is_none_when_all_inputs_work(tmp_path, monkeypatch):
    """When every input is processed, ``main`` returns ``None``, which the shell reads as 0."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1234)
    events = EventList(np.sort(rng.uniform(0, 1000, 5000)), gti=[[0, 1000]], mjdref=55000)
    good = str(tmp_path / ("good" + HEN_FILE_EXTENSION))
    io.save_events(events, good)

    assert fspec.main([good, "-k", "PDS", "-b", "0.01", "-f", "100"]) is None


def _subfolders(folder):
    """Return the names of the folders inside ``folder``."""
    return [name for name in os.listdir(folder) if os.path.isdir(os.path.join(folder, name))]


def _two_event_files(folder):
    """Save two simulated event lists with the same time range, and return their names."""
    rng = np.random.default_rng(1234)
    names = []
    for name in ["a", "b"]:
        events = EventList(np.sort(rng.uniform(0, 1000, 20000)), gti=[[0, 1000]], mjdref=55000)
        events.instr = name
        fname = str(folder / (name + "_ev" + HEN_FILE_EXTENSION))
        io.save_events(events, fname)
        names.append(fname)
    return names


def test_single_spectrum_makes_no_folder(tmp_path, monkeypatch):
    """A power spectrum without auxiliary data is saved as one file, with no empty folder next to it."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1234)
    events = EventList(np.sort(rng.uniform(0, 1000, 5000)), gti=[[0, 1000]], mjdref=55000)
    good = str(tmp_path / ("good" + HEN_FILE_EXTENSION))
    io.save_events(events, good)

    assert fspec.main([good, "-k", "PDS", "-b", "0.01", "-f", "100"]) is None
    assert any(name.startswith("good_") for name in os.listdir(tmp_path))
    assert _subfolders(tmp_path) == []


def test_cross_spectrum_folder_has_the_two_power_spectra(tmp_path, monkeypatch):
    """A cross spectrum keeps its folder with the power spectra of the two channels, and ``load_pds`` reads them."""
    monkeypatch.chdir(tmp_path)
    file_a, file_b = _two_event_files(tmp_path)

    assert (
        fspec.main([file_a, file_b, "-k", "CPDS", "-b", "0.01", "-f", "100", "-o", "cross"]) is None
    )
    assert _subfolders(tmp_path) == ["cross_cpds"]
    spectrum = os.path.join(tmp_path, "cross_cpds" + HEN_FILE_EXTENSION)
    folder = os.path.join(tmp_path, "cross_cpds")
    assert sorted(os.listdir(folder)) == [
        "__pds1__" + HEN_FILE_EXTENSION,
        "__pds2__" + HEN_FILE_EXTENSION,
    ]

    cpds = io.load_pds(spectrum)
    assert cpds.pds1 is not None
    assert cpds.pds2 is not None
    assert np.allclose(cpds.pds1.freq, cpds.freq)


def test_save_all_keeps_light_curves_and_single_spectra(tmp_path, monkeypatch):
    """With ``--save-all``, the folder keeps the light curves and the single spectra, which can be read as before."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1234)
    names = []
    for name in ["a", "b"]:
        lc = Lightcurve(
            np.arange(1000) + 0.5, rng.poisson(20, 1000), dt=1, gti=[[0, 1000]], mjdref=55000
        )
        lc.instr = name
        names.append(str(tmp_path / (name + "_lc" + HEN_FILE_EXTENSION)))
        io.save_lcurve(lc, names[-1])

    fspec.main([*names, "-k", "CPDS", "-f", "100", "-o", "cross", "--save-all"])
    folder = os.path.join(tmp_path, "cross_cpds")
    ext = HEN_FILE_EXTENSION
    for name in ["__lc1__", "__lc2__", "__pds1__", "__pds2__"]:
        assert os.path.exists(os.path.join(folder, name + ext))

    assert isinstance(io.load_lcurve(os.path.join(folder, "__lc1__" + ext)), Lightcurve)
    cpds = io.load_pds(os.path.join(tmp_path, "cross_cpds" + ext))
    assert cpds.lc1 is not None
    assert cpds.lc2 is not None
    assert io.load_pds(os.path.join(folder, "__pds1__" + ext)).freq is not None
