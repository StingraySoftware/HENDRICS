# Licensed under a 3-clause BSD style license - see LICENSE.rst

import os
import re
import shutil

import numpy as np
import pytest
from stingray.events import EventList

from astropy.utils import minversion
from hendrics import io, lcurve, read_events
from hendrics.fake import main
from hendrics.io import (
    HEN_FILE_EXTENSION,
    get_file_type,
    load_events,
    ref_mjd,
    save_events,
)
from hendrics.io import main as main_readfile
from hendrics.read_events import treat_event_file

from . import cleanup_test_dir

STINGRAY_LT_2_0 = not minversion(np, "2.0.0.dev")


def test_split_at_mjd_keeps_all_events(tmp_path):
    """Splitting at an MJD must not lose events, in particular the last one."""
    times = np.arange(10) + 0.5
    evfile = str(tmp_path / ("split_ev" + HEN_FILE_EXTENSION))
    save_events(EventList(times, gti=[[0, 10]], mjdref=55000), evfile)

    before, after = read_events.split_eventlist_at_mjd(evfile, 55000 + 4 / 86400)
    assert np.allclose(load_events(before).time, times[:4])
    assert np.allclose(load_events(after).time, times[4:])


@pytest.mark.parametrize("options", [{}, {"length_split": 500}])
def test_noclobber_only_writes_missing_files(tmp_path, options):
    """With noclobber, the event files that exist are kept, and the others are created."""
    fits_file = str(tmp_path / "xmm.evt")
    main(["-o", fits_file, "-m", "xmm", "-i", "epn", "--ctrate", "10"])
    outfiles = treat_event_file(fits_file, **options)
    assert len(outfiles) > 1
    os.remove(outfiles[-1])
    modified = [os.stat(fname).st_mtime_ns for fname in outfiles[:-1]]

    with pytest.warns(UserWarning, match="noclobber"):
        new_outfiles = treat_event_file(fits_file, noclobber=True, **options)

    assert new_outfiles == outfiles[-1:]
    assert os.path.exists(outfiles[-1])
    assert [os.stat(fname).st_mtime_ns for fname in outfiles[:-1]] == modified


def _save_event_lists(tmp_path, *event_lists):
    fnames = [str(tmp_path / f"in{i}_ev{HEN_FILE_EXTENSION}") for i in range(len(event_lists))]
    for ev, fname in zip(event_lists, fnames):
        save_events(ev, fname)
    return fnames


@pytest.mark.parametrize("starts", [(0, 0, 200), (0, 200, 0)])
def test_join_many_events_with_only_some_overlapping(tmp_path, starts):
    """Joining works whichever files overlap, not only by looking at the first two."""
    evs = [
        EventList(np.arange(10.0) + t0 + 0.1 * i, gti=[[t0, t0 + 100]], mjdref=55000)
        for i, t0 in enumerate(starts)
    ]
    out = str(tmp_path / ("out_ev" + HEN_FILE_EXTENSION))
    read_events.join_many_eventlists(_save_event_lists(tmp_path, *evs), out)
    joined = load_events(out)
    assert np.allclose(joined.gti, [[0, 100], [200, 300]])
    assert np.allclose(joined.time, np.sort(np.concatenate([ev.time for ev in evs])))


def test_join_many_events_changes_mjdref(tmp_path):
    """Times are referred to the MJDREF of the first file, even for small differences."""
    evs = [
        EventList([t], gti=[[t - 1, t + 1]], mjdref=mjdref)
        for t, mjdref in [(10, 55000), (20, 55000.25), (30, 55000)]
    ]
    out = str(tmp_path / ("out_ev" + HEN_FILE_EXTENSION))
    with pytest.warns(UserWarning, match="changing MJDREF"):
        read_events.join_many_eventlists(_save_event_lists(tmp_path, *evs), out)
    joined = load_events(out)
    assert np.allclose(joined.time, [10, 30, 21620])
    assert np.allclose(joined.gti, [[9, 11], [29, 31], [21619, 21621]])


def test_join_many_events_only_one_good(tmp_path):
    """If only the first file is good, the output contains its events."""
    evs = [EventList([1, 2], gti=[[0, 3]], mjdref=55000)]
    evs += [EventList([1, 2], gti=[[5, 6]], mjdref=55000) for _ in range(2)]
    out = str(tmp_path / ("out_ev" + HEN_FILE_EXTENSION))
    with pytest.warns(UserWarning, match="has no good events"):
        read_events.join_many_eventlists(_save_event_lists(tmp_path, *evs), out)
    assert np.allclose(load_events(out).time, [1, 2])


def test_split_events_keeps_all_columns(tmp_path):
    """Each part of a split event list keeps all the columns, for example the detector."""
    ev = EventList(np.arange(10) + 0.5, gti=[[0, 10]], mjdref=55000, detector_id=np.arange(10))
    files = read_events.split_eventlist(*_save_event_lists(tmp_path, ev), max_length=5)
    assert [list(load_events(f).detector_id) for f in files] == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]


class TestMergeEvents:
    @classmethod
    def setup_class(cls):
        curdir = os.path.abspath(os.path.dirname(__file__))
        cls.datadir = os.path.join(curdir, "data")

        ev0 = EventList(
            time=np.sort(np.random.uniform(0, 100, 10)),
            gti=np.array([[0.0, 100]]),
            mjdref=1,
        )
        ev1 = EventList(
            time=np.sort(np.random.uniform(200, 300, 10)),
            gti=np.array([[200.0, 300]]),
            mjdref=2,
        )
        ev2 = EventList(
            time=np.sort(np.random.uniform(400, 500, 10)),
            gti=np.array([[400.0, 500]]),
            mjdref=1,
        )
        ev3 = EventList(
            time=np.sort(np.random.uniform(600, 700, 10)),
            gti=np.array([[600.0, 700]]),
            mjdref=1,
        )
        ev4 = EventList(
            time=np.sort(np.random.uniform(0, 100, 10)),
            gti=np.array([[600.0, 700]]),
            mjdref=1,
        )

        for ev in [ev0, ev1, ev2, ev3]:
            ev.pi = np.random.randint(0, 10, ev.time.size)
            ev.energy = np.random.uniform(3, 79, ev.time.size)

        ev0.instr = ev1.instr = ev2.instr = ev4.instr = "BA"
        ev3.instr = "BU"
        f0 = os.path.join(cls.datadir, "ev0_ev" + HEN_FILE_EXTENSION)
        f1 = os.path.join(cls.datadir, "ev1_ev" + HEN_FILE_EXTENSION)
        f2 = os.path.join(cls.datadir, "ev2_ev" + HEN_FILE_EXTENSION)
        f3 = os.path.join(cls.datadir, "ev3_ev" + HEN_FILE_EXTENSION)
        f4 = os.path.join(cls.datadir, "ev4_ev" + HEN_FILE_EXTENSION)

        save_events(ev0, f0)
        save_events(ev1, f1)
        save_events(ev2, f2)
        save_events(ev3, f3)
        save_events(ev4, f4)

        cls.f0, cls.f1, cls.f2, cls.f3, cls.f4 = f0, f1, f2, f3, f4

    def test_merge_events(self):
        with pytest.warns(UserWarning, match="changing MJDREF"):
            read_events.main_join(
                [
                    self.f0,
                    self.f1,
                    "-o",
                    os.path.join(self.datadir, "monol_merg_ev" + HEN_FILE_EXTENSION),
                ]
            )

        out = os.path.join(self.datadir, "monol_merg_ev" + HEN_FILE_EXTENSION)
        assert os.path.exists(out)
        os.unlink(out)

    @pytest.mark.parametrize("others", [["f3"], ["f2", "f3"]])
    def test_merge_events_different_instr(self, others):
        """Two or more files of different instruments give an error, and no output file."""
        out = os.path.join(self.datadir, "monol_merg13_ev" + HEN_FILE_EXTENSION)
        files = [self.f0, *(getattr(self, name) for name in others)]
        with pytest.raises(ValueError, match=r"ev3_ev.*different instrument.*--ignore-instr"):
            read_events.main_join([*files, "-o", out])
        assert not os.path.exists(out)

    def test_merge_events_different_instr_ignore(self):
        read_events.main_join(
            [
                self.f0,
                self.f2,
                self.f3,
                "--ignore-instr",
                "-o",
                os.path.join(self.datadir, "monol_merg1023_ev" + HEN_FILE_EXTENSION),
            ]
        )

        out = os.path.join(self.datadir, "monol_merg1023_ev" + HEN_FILE_EXTENSION)
        assert os.path.exists(out)
        ev = load_events(out)
        assert ev.instr.lower() == "BA,BA,BU".lower()
        os.unlink(out)

    def test_merge_two_events_different_instr_ignore(self):
        read_events.main_join(
            [
                self.f0,
                self.f3,
                "--ignore-instr",
                "-o",
                os.path.join(self.datadir, "monol_merg13_ev" + HEN_FILE_EXTENSION),
            ]
        )

        out = os.path.join(self.datadir, "monol_merg13_ev" + HEN_FILE_EXTENSION)
        assert os.path.exists(out)
        ev = load_events(out)
        assert ev.instr.lower() == "BA,BU".lower()
        os.unlink(out)

    def test_merge_events_no_out_fname(self):
        with pytest.warns(UserWarning, match="changing MJDREF"):
            read_events.main_join([self.f0, self.f1])
        out = os.path.join(self.datadir, "ev_ev" + HEN_FILE_EXTENSION)
        assert os.path.exists(out)
        os.unlink(out)

    def test_merge_many_events_warnings(self):
        out = os.path.join(self.datadir, "monol_merg_many_ev" + HEN_FILE_EXTENSION)
        with pytest.warns(
            UserWarning,
            match=f"{os.path.split(self.f4)[1]}.* has no good events",
        ):
            read_events.main_join([self.f0, self.f2, self.f4, "-o", out])
        assert os.path.exists(out)
        os.unlink(out)

    def test_merge_many_events(self):
        outfile = "joint_ev" + HEN_FILE_EXTENSION
        # Note that only 0 and 2 are valid
        with pytest.warns(UserWarning, match="has no good events"):
            read_events.main_join([self.f0, self.f2, self.f4])

        assert os.path.exists(outfile)

        data = load_events(outfile)
        assert hasattr(data, "gti")
        assert data.gti is not None
        allgti = []
        # Note that only 0 and 2 are valid
        for evfile in [self.f0, self.f2]:
            ev = load_events(evfile)
            allgti.append(ev.gti)
        allgti = np.sort(np.concatenate(allgti))
        assert np.allclose(data.gti, allgti)
        os.unlink(outfile)

    @classmethod
    def teardown_class(cls):
        cleanup_test_dir(cls.datadir)
        cleanup_test_dir(".")


class TestReadEvents:
    """Real unit tests."""

    @classmethod
    def setup_class(cls):
        curdir = os.path.abspath(os.path.dirname(__file__))
        cls.datadir = os.path.join(curdir, "data")
        cls.fits_file_xte = os.path.join(cls.datadir, "xte_test.evt.gz")
        cls.fits_file_xte_gx = os.path.join(cls.datadir, "xte_gx_test.evt.gz")
        cls.fits_fileA = os.path.join(cls.datadir, "monol_testA.evt")
        cls.fits_fileB = os.path.join(cls.datadir, "monol_testB.evt")
        cls.fits_file = os.path.join(cls.datadir, "monol_test_fake.evt")
        main(
            [
                "--deadtime",
                "1e-4",
                "-m",
                "XMM",
                "-i",
                "epn",
                "--ctrate",
                "2000",
                "--mjdref",
                "50814.0",
                "-o",
                cls.fits_file,
            ]
        )
        cls.ev_fileA = os.path.join(cls.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION)
        cls.ev_fileB = os.path.join(cls.datadir, "monol_testB_nustar_fpmb_ev" + HEN_FILE_EXTENSION)

    def test_start(self):
        """Make any warnings in setup_class be dumped here."""

    def test_treat_event_file_nustar(self):
        treat_event_file(self.fits_fileA)
        new_filename = "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION
        assert os.path.exists(os.path.join(self.datadir, new_filename))
        _, data = get_file_type(os.path.join(self.datadir, new_filename), raw_data=True)
        assert "instr" in data
        assert "gti" in data
        assert "mjdref" in data
        assert np.isclose(data["mjdref"], ref_mjd(self.fits_fileA))

    def test_treat_event_file_xmm(self):
        treat_event_file(self.fits_file)
        new_filename = "monol_test_fake_xmm_epn_det01_ev" + HEN_FILE_EXTENSION
        assert os.path.exists(os.path.join(self.datadir, new_filename))
        _, data = get_file_type(os.path.join(self.datadir, new_filename), raw_data=True)
        assert "instr" in data
        assert "gti" in data
        assert "mjdref" in data
        assert "pi" in data and data["pi"].size > 0

    def test_treat_event_file_xte_se(self):
        treat_event_file(self.fits_file_xte, split_by_detector=False, bin_time_for_occultations=1)
        new_filename = "xte_test_xte_pca_ev" + HEN_FILE_EXTENSION
        assert os.path.exists(os.path.join(self.datadir, new_filename))
        _, data = get_file_type(os.path.join(self.datadir, new_filename), raw_data=True)
        assert "instr" in data and data["instr"].lower() == "pca"
        assert "gti" in data
        assert "mjdref" in data
        assert "pi" in data and data["pi"].size > 0
        if not STINGRAY_LT_2_0:
            assert "detector_id" in data and set(data["detector_id"]) == {2, 4}

    @pytest.mark.skipif(STINGRAY_LT_2_0, reason="Stingray > 2.0.0 required")
    def test_treat_event_file_xte_se_split(self):
        treat_event_file(self.fits_file_xte, split_by_detector=True)
        new_filename = "xte_test_xte_pca_det02_ev" + HEN_FILE_EXTENSION
        assert os.path.exists(os.path.join(self.datadir, new_filename))
        _, data = get_file_type(os.path.join(self.datadir, new_filename), raw_data=True)
        assert "instr" in data and data["instr"].lower() == "pca"
        assert "gti" in data
        assert "mjdref" in data
        assert "pi" in data and data["pi"].size > 0

    def test_treat_event_file_xte_gx(self):
        treat_event_file(
            self.fits_file_xte_gx, split_by_detector=False, bin_time_for_occultations=1
        )
        new_filename = "xte_gx_test_xte_pca_ev" + HEN_FILE_EXTENSION
        assert os.path.exists(os.path.join(self.datadir, new_filename))
        _, data = get_file_type(os.path.join(self.datadir, new_filename), raw_data=True)
        assert "instr" in data and data["instr"].lower() == "pca"
        assert "gti" in data
        assert "mjdref" in data
        assert "pi" in data and data["pi"].size > 0

    def test_treat_event_file_xmm_gtisplit(self):
        treat_event_file(self.fits_file, gti_split=True)
        new_filename = "monol_test_fake_xmm_epn_det01_gti000_ev" + HEN_FILE_EXTENSION
        assert os.path.exists(os.path.join(self.datadir, new_filename))
        _, data = get_file_type(os.path.join(self.datadir, new_filename), raw_data=True)
        assert "instr" in data
        assert "gti" in data
        assert "mjdref" in data

    def test_treat_event_file_xmm_lensplit(self):
        treat_event_file(self.fits_file, length_split=100)
        new_filename = "monol_test_fake_xmm_epn_det01_chunk000_ev" + HEN_FILE_EXTENSION
        assert os.path.exists(os.path.join(self.datadir, new_filename))
        _, data = get_file_type(os.path.join(self.datadir, new_filename), raw_data=True)
        assert "instr" in data
        assert "gti" in data
        assert "mjdref" in data
        gti = data["gti"]
        lengths = np.array([g1 - g0 for (g0, g1) in gti])
        # add an epsilon for numerical error
        assert np.all(lengths <= 100 + 1e-7)

    def test_split_events(self):
        treat_event_file(self.fits_fileA)

        filea = os.path.join(self.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION)

        files = read_events.main_splitevents([filea, "-l", "50"])
        for f in files:
            assert os.path.exists(f)

    def test_split_events_at_mjd(self):
        treat_event_file(self.fits_fileA)

        filea = os.path.join(self.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION)
        data = load_events(filea)
        mean_met = np.mean(data.time)
        mean_mjd = mean_met / 86400 + data.mjdref

        files = read_events.main_splitevents([filea, "--split-at-mjd", f"{mean_mjd}"])
        assert "before" in files[0]
        assert "after" in files[1]

        data = load_events(files[0])
        assert np.isclose(data.gti[-1, 1], mean_met)
        data = load_events(files[1])
        assert np.isclose(data.gti[0, 0], mean_met)

    def test_split_events_bad_overlap_raises(self):
        treat_event_file(self.fits_fileA)

        filea = os.path.join(self.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION)

        with pytest.raises(ValueError, match=re.escape("Overlap cannot be >=1. Exiting.")):
            read_events.split_eventlist(filea, 10, overlap=1.5)

    def test_load_events(self):
        """Test event file reading."""
        command = f"{self.fits_fileA}"
        read_events.main(command.split())
        ev = io.load_events(self.ev_fileA)
        assert hasattr(ev, "header")
        assert hasattr(ev, "gti")

        main_readfile([self.ev_fileA])

    def test_load_events_with_2_cpus(self):
        """Test event file reading."""
        command = "{} {} --nproc 2".format(
            os.path.join(self.datadir, "monol_testB.evt"),
            os.path.join(self.datadir, "monol_testA_timezero.evt"),
        )
        read_events.main(command.split())

    def test_load_events_split(self):
        """Test event file splitting."""
        command = f"{self.fits_fileB} -g --min-length 0"
        read_events.main(command.split())
        new_filename = os.path.join(
            self.datadir,
            "monol_testB_nustar_fpmb_gti000_ev" + HEN_FILE_EXTENSION,
        )
        assert os.path.exists(new_filename)
        with pytest.warns(UserWarning, match=".*exists, and noclobber option"):
            read_events.main(command.split() + ["--noclobber"])

        command = f"{new_filename}"
        lcurve.main(command.split())
        new_filename = os.path.join(
            self.datadir,
            "monol_testB_nustar_fpmb_gti000_lc" + HEN_FILE_EXTENSION,
        )
        assert os.path.exists(new_filename)
        lc = io.load_lcurve(new_filename)
        gti_to_test = io.load_events(self.ev_fileB).gti[0]
        assert np.allclose(gti_to_test, lc.gti)

    def test_load_events_noclobber(self):
        """Test event file reading w. noclobber option."""
        with pytest.warns(UserWarning, match="exists and using noclobber. Skipping"):
            command = f"{self.fits_fileB} --noclobber"
            read_events.main(command.split())

    def test_fix_gaps_events(self):
        """Test event file reading w. noclobber option."""
        command = f"{self.fits_fileB} --fill-small-gaps 4"
        read_events.main(command.split())

    @classmethod
    def teardown_class(cls):
        cleanup_test_dir(cls.datadir)
        cleanup_test_dir(".")


def test_read_events_exit_code_is_1_when_one_input_fails(tmp_path, monkeypatch):
    """A file that cannot be read is reported and ``main`` returns 1; the good file is still written.

    Before the fix, ``main`` always returned ``None``, so the command ended with exit code 0.
    """
    monkeypatch.chdir(tmp_path)
    good = tmp_path / "monol_testA.evt"
    shutil.copy(os.path.join(os.path.dirname(__file__), "data", "monol_testA.evt"), good)
    bad = tmp_path / "bad.evt"
    bad.write_text("this is not an event file\n")

    assert read_events.main([str(bad), str(good), "--nproc", "1"]) == 1
    assert (tmp_path / "monol_testA_nustar_fpma_ev.h5").exists()


TESTA = os.path.join(os.path.dirname(__file__), "data", "monol_testA.evt")
TEST_XTE = os.path.join(os.path.dirname(__file__), "data", "xte_test.evt.gz")


def _copy_input(tmp_path, source=TESTA):
    """Copy an input event file to tmp_path, so that the tests never write into tests/data."""
    dest = tmp_path / os.path.basename(source)
    shutil.copy(source, dest)
    return str(dest)


def test_outfile_is_the_chosen_name(tmp_path):
    """With one input file, the event list is saved with exactly the name the user chose."""
    infile = _copy_input(tmp_path)
    outfile = str(tmp_path / "mine_ev.h5")
    assert treat_event_file(infile, outfile=outfile) == [outfile]
    assert os.path.exists(outfile)
    assert not os.path.exists(str(tmp_path / ("monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION)))
    assert len(load_events(outfile).time) == 1000


def test_outfile_without_known_extension_gets_hen_extension(tmp_path):
    """A name with no extension that HENDRICS knows gets the .h5 extension, as in HENlcurve."""
    infile = _copy_input(tmp_path)
    outfile = str(tmp_path / "mine_ev")
    assert treat_event_file(infile, outfile=outfile) == [outfile + HEN_FILE_EXTENSION]
    assert os.path.exists(outfile + HEN_FILE_EXTENSION)


def test_outfile_same_as_input_is_refused(tmp_path):
    """Choosing the input file as output raises an error and leaves the input untouched."""
    infile = _copy_input(tmp_path)
    with open(infile, "rb") as fobj:
        before = fobj.read()
    with pytest.raises(ValueError, match="same as the input"):
        treat_event_file(infile, outfile=infile)
    with open(infile, "rb") as fobj:
        assert fobj.read() == before


def test_outfile_with_several_detectors_writes_nothing(tmp_path):
    """If the data have more than one detector, an output name raises an error before any file is written."""
    infile = _copy_input(tmp_path, TEST_XTE)
    with pytest.raises(ValueError, match="2 detectors"):
        treat_event_file(infile, outfile=str(tmp_path / "mine_ev.h5"))
    assert sorted(os.listdir(tmp_path)) == [os.path.basename(TEST_XTE)]


def test_outfile_noclobber_keeps_existing_file(tmp_path):
    """With noclobber, an existing file with the chosen name is not overwritten."""
    infile = _copy_input(tmp_path)
    outfile = str(tmp_path / "mine_ev.h5")
    with open(outfile, "w") as fobj:
        fobj.write("old")
    with pytest.warns(UserWarning, match="noclobber"):
        assert treat_event_file(infile, noclobber=True, outfile=outfile) == []
    with open(outfile) as fobj:
        assert fobj.read() == "old"


def test_outfile_with_gti_split_raises(tmp_path):
    """A chosen output name cannot be used with splits, which make several files."""
    infile = _copy_input(tmp_path)
    with pytest.raises(ValueError, match="gti_split or length_split"):
        treat_event_file(infile, gti_split=True, outfile=str(tmp_path / "mine_ev.h5"))
    with pytest.raises(ValueError, match="gti_split or length_split"):
        treat_event_file(infile, length_split=100, outfile=str(tmp_path / "mine_ev.h5"))


def test_main_outfile_is_the_chosen_name(tmp_path):
    """The command line option -o sets the name of the output file."""
    infile = _copy_input(tmp_path)
    outfile = str(tmp_path / "mine_ev.h5")
    read_events.main([infile, "-o", outfile, "--nproc", "1"])
    assert os.path.exists(outfile)
    assert len(load_events(outfile).time) == 1000


def test_main_outfile_with_several_inputs_stops_before_reading(tmp_path):
    """With several input files, -o stops the command at once, even if an input does not exist."""
    infile = _copy_input(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        read_events.main([infile, str(tmp_path / "missing.evt"), "-o", "mine_ev.h5"])
    assert excinfo.value.code == 2
    assert sorted(os.listdir(tmp_path)) == [os.path.basename(TESTA)]


@pytest.mark.parametrize("option", [["--gti-split"], ["-l", "100"]])
def test_main_outfile_with_splits_stops(tmp_path, option):
    """Options that make several output files cannot be combined with -o."""
    infile = _copy_input(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        read_events.main([infile, "-o", str(tmp_path / "mine_ev.h5")] + option)
    assert excinfo.value.code == 2
    assert not os.path.exists(str(tmp_path / "mine_ev.h5"))


def test_main_outfile_several_detectors_exits_with_error(tmp_path):
    """The command returns exit code 1 if the output name would need several files."""
    infile = _copy_input(tmp_path, TEST_XTE)
    assert read_events.main([infile, "-o", str(tmp_path / "mine_ev.h5"), "--nproc", "1"]) == 1
    assert not os.path.exists(str(tmp_path / "mine_ev.h5"))


@pytest.mark.parametrize("option", ["--debug", "--loglevel=WARNING"])
def test_error_tells_the_reason(tmp_path, caplog, option):
    """The error has the name of the file and the reason. With --debug, also the line of code."""
    fname = str(tmp_path / "missing.evt")
    assert read_events.main([fname, option]) == 1
    assert re.search(r"Error in .*missing.evt: .*No such file", caplog.text)
    assert ("Traceback" in caplog.text) == (option == "--debug")
