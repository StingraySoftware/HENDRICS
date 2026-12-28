import os

import numpy as np
import pytest
from stingray import EventList
from stingray.mission_support import get_rough_conversion_function

from hendrics import calibrate, fake, io, read_events
from hendrics.calibrate import default_nustar_rmf, read_calibration, read_rmf
from hendrics.io import load_events, save_events
from hendrics.tests import _dummy_par

from . import cleanup_test_dir

HEN_FILE_EXTENSION = io.HEN_FILE_EXTENSION


def test_default_nustar_rmf(caplog):
    caldb_path = "fake_caldb"
    os.environ["CALDB"] = caldb_path
    path_to_rmf = os.path.join(
        caldb_path, "data", "nustar", "fpm", "cpf", "rmf", "nuAdet3_20100101v002.rmf"
    )
    with pytest.warns(UserWarning, match="Using default NuSTAR rmf."):
        newpath = default_nustar_rmf()

    assert newpath == path_to_rmf


def test_default_nustar_rmf_without_caldb_raises(monkeypatch):
    """Without CALDB there is nowhere to look, so say so instead of KeyError."""
    monkeypatch.delenv("CALDB", raising=False)
    with pytest.warns(UserWarning, match="Using default NuSTAR rmf."):
        with pytest.raises(ValueError, match="CALDB environment variable is not set"):
            default_nustar_rmf()


def test_read_calibration_channels_missing_from_rmf():
    """Channels absent from the RMF get no energy, not a neighbour's energy."""
    curdir = os.path.abspath(os.path.dirname(__file__))
    rmf = os.path.join(curdir, "data", "test.rmf")

    # test.rmf covers channels 0-4095
    es = read_calibration([0, 10, 4095, 4096, 100000, -3], rmf)

    assert np.all(es[:3] > 0)
    assert np.all(es[3:] == 0)
    # The energy is the center of the channel
    channels, e_mins, e_maxs = read_rmf(rmf)
    assert channels[10] == 10
    assert np.isclose(es[1], (e_mins[10] + e_maxs[10]) / 2)
    # A single channel also works
    assert np.array_equal(read_calibration(10, rmf), es[1:2])


class TestCalibrate:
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
        cls.rmf = os.path.join(cls.datadir, "test.rmf")
        data_a, data_b = (
            os.path.join(cls.datadir, "monol_testA.evt"),
            os.path.join(cls.datadir, "monol_testB.evt"),
        )
        command = f"{data_a} {data_b} ".format()
        read_events.main(command.split())

        data_a, data_b, rmf = (
            os.path.join(cls.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION),
            os.path.join(cls.datadir, "monol_testB_nustar_fpmb_ev" + HEN_FILE_EXTENSION),
            cls.rmf,
        )
        command = f"{data_a} {data_b} -r {rmf} --nproc 2"
        calibrate.main(command.split())
        cls.xmm_fits_file = os.path.join(cls.datadir, "monol_test_fake_lc_xmm.evt")
        # Note that I don't specify the instrument. This is because
        # I want the internal machinery to understand that this is
        # XMM and this has to be given EPIC-pn by default.
        fake.main(
            [
                "--deadtime",
                "1e-4",
                "-m",
                "XMM",
                "--ctrate",
                "2000",
                "--mjdref",
                "50814.0",
                "-o",
                cls.xmm_fits_file,
            ]
        )
        command = f"{cls.xmm_fits_file}  --discard-calibration"
        read_events.main(command.split())
        cls.xmm_ev_file = os.path.join(
            cls.datadir,
            "monol_test_fake_lc_xmm_xmm_epn_det01_ev" + HEN_FILE_EXTENSION,
        )

    def test_calibrate(self):
        """Test event file calibration."""
        from astropy.io.fits import Header

        ev = io.load_events(self.ev_fileAcal)
        assert hasattr(ev, "header")

        Header.fromstring(ev.header)
        assert hasattr(ev, "gti")
        gti_to_test = io.load_events(self.ev_fileA).gti
        assert np.allclose(gti_to_test, ev.gti)

    def test_rough_calibration_gives_channel_centers(self):
        """Channel 0 of NuSTAR goes from 1.60 to 1.64 keV, and we want its center."""
        calibrate.main([self.ev_fileA, "--rough"])
        ev = load_events(self.ev_fileA.replace("_ev", "_ev_rough_calib"))
        assert np.allclose(ev.energy, 0.04 * ev.pi + 1.62)

    def test_rough_calibration_uses_date_and_detector(self, tmp_path):
        """In RXTE, the energy also depends on the date and on the detector."""
        infile, outfile = (str(tmp_path / (name + HEN_FILE_EXTENSION)) for name in ("in", "out"))
        pi, detector_id = np.array([25, 25, 100]), np.array([0, 3, 3])
        ev = EventList([1.0, 2.0, 3.0], pi=pi, gti=[[0, 4]], mjdref=54478, detector_id=detector_id)
        ev.mission, ev.instr = "xte", "pca"
        save_events(ev, infile)
        calibrate.calibrate(infile, outfile, rough=True)
        energy = load_events(outfile).energy
        assert energy[0] > energy[1]
        func = get_rough_conversion_function("xte", instrument="pca", epoch=54478)
        assert np.allclose(energy, func(pi, detector_id=detector_id))

    def test_calibrate_xmm_raises(self):
        """Test event file calibration."""

        command = f"{self.xmm_ev_file} -r {self.rmf}"

        with pytest.raises(RuntimeError, match="Calibration for XMM should work"):
            calibrate.main(command.split())

    def test_default_rmf_is_only_for_nustar(self, tmp_path, monkeypatch):
        """Without --rmf, we must not use the energies of NuSTAR for another mission."""
        infile, outfile = (str(tmp_path / (name + HEN_FILE_EXTENSION)) for name in ("in", "out"))
        monkeypatch.setattr(calibrate, "default_nustar_rmf", lambda: self.rmf)
        ev = EventList([1.0, 2.0], pi=[100, 200], gti=[[0, 3]], mjdref=55197)
        ev.mission, ev.instr = "nicer", "xti"
        save_events(ev, infile)
        with pytest.raises(ValueError, match=r"only NuSTAR has a default rmf file.*'nicer'"):
            calibrate.calibrate(infile, outfile)
        assert not os.path.exists(outfile)

        ev.mission, ev.instr = "nustar", "fpma"
        save_events(ev, infile)
        calibrate.calibrate(infile, outfile)
        assert np.array_equal(load_events(outfile).energy, read_calibration(ev.pi, self.rmf))

    def test_calibrate_raises_missing_mission(self):
        """Test event file calibration."""

        ev = load_events(self.ev_fileB)
        ev.mission = None
        bubu_fname = "budidum" + HEN_FILE_EXTENSION
        save_events(ev, bubu_fname)

        command = f"{bubu_fname} --rough"

        with pytest.raises(ValueError):
            calibrate.main(command.split())
        os.unlink(bubu_fname)

    @classmethod
    def teardown_class(cls):
        cleanup_test_dir(cls.datadir)
        cleanup_test_dir(".")
