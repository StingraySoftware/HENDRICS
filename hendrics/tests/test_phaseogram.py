import os
import subprocess as sp
import warnings

import numpy as np
import pytest
from stingray.events import EventList
from stingray.lightcurve import Lightcurve

from astropy.io.fits import Header
from hendrics.base import HAS_PINT, hen_root
from hendrics.efsearch import main_zsearch
from hendrics.io import (
    HEN_FILE_EXTENSION,
    EFPeriodogram,
    load_events,
    load_folding,
    save_events,
    save_folding,
)
from hendrics.phaseogram import (
    BinaryPhaseogram,
    InteractivePhaseogram,
    _best_candidate,
    get_H_label,
    main_phaseogram,
    run_interactive_phaseogram,
)
from hendrics.plot import plot_folding

from . import cleanup_test_dir, hen_script


def create_parfile(parfile, withfX=False, withbt=False, withell1=False):
    with open(parfile, "w") as fobj:
        print("F0  9.9", file=fobj)
        if withfX:
            print("F1  1e-14", file=fobj)
            print("F2  1e-22", file=fobj)

        withorbit = withbt or withell1
        print("PEPOCH 57000", file=fobj)
        if withell1:
            print("BINARY ELL1", file=fobj)
        elif withbt:
            print("BINARY BT", file=fobj)

        if withorbit:
            print("PB  1e20", file=fobj)
            print("A1  0", file=fobj)
        if withell1:
            print("TASC  56000", file=fobj)
            print("EPS1  0", file=fobj)
            print("EPS2  0", file=fobj)
        elif withbt:
            print("T0  56000", file=fobj)

        print("EPHEM  DE200", file=fobj)
        print("RAJ  00:55:01", file=fobj)
        print("DECJ 12:00:40.2", file=fobj)


@pytest.mark.parametrize(
    "amplitude,expected",
    [
        (0, "H test = 0.0 (M=1), p = 1"),
        (10, "H test = 32.0 (M=1), p = 2.8e-06"),
        (100, "H test = 3200.0 (M=1), p < 1e-300"),
    ],
)
def test_h_label_shows_probability(amplitude, expected):
    """The H test comes with the probability, exp(-0.4 H), that it is due to noise."""
    phase = np.arange(0, 2, 1 / 64)
    assert get_H_label(phase, 100 + amplitude * np.sin(2 * np.pi * phase)) == expected


@pytest.fixture
def pulsar_with_fdot(tmp_path, monkeypatch):
    """A pulsar whose frequency is 9.9 Hz at the start of the observation, and then increases."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1)
    length = 1000
    times = np.sort(rng.uniform(0, length, 10000))
    phase = 9.9 * times + 0.5 * 2e-6 * times**2
    times = times[rng.uniform(0, 1, times.size) < 0.5 + 0.4 * np.sin(2 * np.pi * phase)]
    evfile = "pulsar_ev" + HEN_FILE_EXTENSION
    save_events(EventList(times, gti=np.array([[0, length]]), mjdref=55000), evfile)
    return evfile


@pytest.mark.parametrize(
    "search_options, pepoch",
    [
        ("--fdotmin -4e-6 --fdotmax 4e-6", []),
        ("--fast", []),
        ("--fast", ["--pepoch", str(55000 + 1000 / 86400)]),
    ],
)
def test_phaseogram_from_fdot_search(pulsar_with_fdot, monkeypatch, search_options, pepoch):
    """The phaseogram uses the frequency, the derivative and the reference time of the candidate.

    The reference time is the start of the observation, or the middle with ``--fast``. With a
    wrong derivative or reference time, the pulse drifts in phase, and the average pulse is
    weaker.
    """
    command = "-f 9.895 -F 9.907 -n 16 -N 1 --find-candidates " + search_options
    outfile = main_zsearch([pulsar_with_fdot, *command.split()])[0]

    # The command does not return the phaseogram: keep a copy when it is created
    created = []
    monkeypatch.setattr(
        "hendrics.phaseogram.run_interactive_phaseogram",
        lambda *args, **kwargs: (
            created.append(run_interactive_phaseogram(*args, **kwargs)) or created[0]
        ),
    )
    main_phaseogram([pulsar_with_fdot, "--periodogram", outfile, "--test", *pepoch])
    ip = created[0]

    assert np.isclose(ip.fdot, 2e-6, atol=5e-7)
    if pepoch:
        assert np.isclose(ip.pepoch, 1000, atol=1e-3)
    dt = load_events(pulsar_with_fdot).time - ip.pepoch
    phase = ip.freq * dt + 0.5 * ip.fdot * dt**2
    # It is 0.4 for the true solution
    assert np.abs(np.mean(np.exp(2j * np.pi * phase))) > 0.37


class FakeBinaryPulsar:
    """A pulsar in a circular orbit. The peak is far from phase 0 at PEPOCH, and PEPOCH is not at
    the start of the observation."""

    mjdref, freq, peak, pepoch = 57000, 9.9, 0.3, 7000.0
    porb, tasc = 86400.0, 3000.0

    def __init__(self, folder, gti, asini=0.0, fddot=0.0, tzr=""):
        self.asini, self.fddot = asini, fddot
        length = gti[-1][1]
        rng = np.random.default_rng(1)
        times = np.sort(rng.uniform(0, length, int(length * 3)))
        times = times[np.any([(times >= g0) & (times < g1) for g0, g1 in gti], axis=0)]
        probability = 0.5 + 0.4 * np.cos(2 * np.pi * self.phase_from_peak(times))
        times = times[rng.uniform(0, 1, times.size) < probability]
        self.evfile = str(folder / ("pulsar_ev" + HEN_FILE_EXTENSION))
        save_events(
            EventList(times, gti=np.array(gti, dtype=float), mjdref=self.mjdref), self.evfile
        )

        self.pepoch_mjd = self.mjdref + self.pepoch / 86400
        self.parfile = str(folder / "input.par")
        with open(self.parfile, "w") as fobj:
            fobj.write(
                f"PSR FAKE\nRAJ 10:00:00\nDECJ 10:00:00\nEPHEM DE421\nUNITS TDB\n"
                f"F0 {self.freq}\nF1 0\nF2 {fddot}\nPEPOCH {self.pepoch_mjd}\n"
                f"BINARY ELL1\nPB {self.porb / 86400}\nA1 {asini}\n"
                f"TASC {self.mjdref + self.tasc / 86400}\nEPS1 0\nEPS2 0\n{tzr}"
            )

    def phase_from_peak(self, times):
        """Pulse phase for a given arrival time. It is an integer at the peaks."""
        emission = np.arange(np.min(times) - 100, np.max(times) + 100, 5)
        delay = self.asini * np.sin(2 * np.pi * (emission - self.tasc) / self.porb)
        dt = times - np.interp(times, emission + delay, delay) - self.pepoch
        return self.freq * dt + self.fddot * dt**3 / 6 - self.peak

    def calculate_toas(self, nt, deorbit=True):
        """Press the TOA button of the phaseogram."""
        ip = run_interactive_phaseogram(
            self.evfile,
            self.freq,
            fddot=self.fddot,
            test=True,
            nbin=32,
            nt=nt,
            deorbit_par=self.parfile if deorbit else None,
            pepoch=self.pepoch_mjd,
        )
        ip.toa(1)
        return hen_root(self.evfile)


@pytest.mark.remote_data
@pytest.mark.skipif("not HAS_PINT")
@pytest.mark.parametrize(
    "fddot, deorbit, tzr",
    [
        (0, True, "TZRMJD 57000\nTZRSITE @\nTZRFRQ 0\n"),
        (1e-12, True, "TZRMJD 57000\nTZRSITE gbt\nTZRFRQ 1400\nDM 100\n"),
        (0, True, ""),
        (0, False, ""),
    ],
)
def test_toa_writes_the_phase_of_the_pulse_in_the_parfile(tmp_path, fddot, deorbit, tzr):
    """With the files written by the TOA button, PINT gives phase 0 to the arrival times.

    TZRMJD is the arrival time of one pulse. It is always written, also when it is not in the
    input parameter file, or there is no input file. It replaces all the information on the old
    reference pulse, that might come from a radio telescope."""
    from pint.models import get_model
    from pint.toa import get_TOAs, get_TOAs_array

    length = 20000
    pulsar = FakeBinaryPulsar(
        tmp_path, [[0, length]], asini=2 if deorbit else 0, fddot=fddot, tzr=tzr
    )
    root = pulsar.calculate_toas(nt=8, deorbit=deorbit)

    model = get_model(root + ".par")
    toas = get_TOAs(root + ("_corr.tim" if deorbit else ".tim"), ephem="DE421")
    phases = np.asarray(model.phase(toas, abs_phase=True).frac, dtype=float)
    assert np.isclose(np.mean(phases), 0, atol=0.005)

    # Phase 0 is also close to the true peak. The noise moves the highest point of the template a
    # little, by the same amount in TZRMJD and in the arrival times.
    test_times = np.linspace(100, length - 100, 7)
    mjds = test_times / 86400 + pulsar.mjdref
    toas = get_TOAs_array(mjds, obs="@", scale="tdb", ephem="DE421")
    phases = np.asarray(model.phase(toas, abs_phase=True).frac, dtype=float)
    difference = phases - pulsar.phase_from_peak(test_times)
    assert np.allclose(difference - np.rint(difference), 0, atol=0.04)


@pytest.mark.remote_data
@pytest.mark.skipif("not HAS_PINT")
def test_toas_in_gaps_are_correct(tmp_path):
    """The arrival times that fall in a gap are on a real pulse, also for a pulsar in an orbit.

    In the past, the orbital delay in the gap was a straight line between the closest events."""
    gti = [[t0 + dt, t0 + dt + 1500] for t0 in range(0, 48000, 6000) for dt in (0, 4500)]
    pulsar = FakeBinaryPulsar(tmp_path, gti, asini=22)
    root = pulsar.calculate_toas(nt=8)

    mjds, errs = np.genfromtxt(root + "_corr.tim", skip_header=1, usecols=(2, 3), unpack=True)
    times = (mjds - pulsar.mjdref) * 86400
    phases = pulsar.phase_from_peak(times)
    assert times.size == 8
    # All the arrival times are in the gaps
    assert not np.any([(times > g0) & (times < g1) for g0, g1 in gti])
    assert np.allclose(phases - np.rint(phases), 0, atol=0.02)


def test_best_candidate_without_reference_time(tmp_path):
    """If the search did not save the reference time, the phaseogram chooses it."""
    fname = str(tmp_path / ("search" + HEN_FILE_EXTENSION))
    freq = np.array([9.8, 9.9, 10])
    save_folding(EFPeriodogram(freq=freq, stat=np.array([1, 50, 1]), peaks=freq[1:2]), fname)
    assert _best_candidate(fname) == (9.9, 0, None)


def test_phaseogram_periodogram_without_candidates(pulsar_with_fdot):
    """If nobody looked for candidates in the search, the error message says what to do."""
    outfile = main_zsearch(
        [pulsar_with_fdot, *["-f", "9.899", "-F", "9.901", "-n", "16", "-N", "1"]]
    )[0]
    with pytest.raises(ValueError, match="--find-candidates"):
        main_phaseogram([pulsar_with_fdot, "--periodogram", outfile, "--test"])


class TestPhaseogram:
    def setup_class(cls):
        cls.pulse_frequency = 1 / 0.101
        cls.tstart = 0
        cls.tend = 25.25
        cls.tseg = cls.tend - cls.tstart
        cls.dt = 0.00606
        cls.times = np.arange(cls.tstart, cls.tend, cls.dt) + cls.dt / 2
        cls.counts = 100 + 20 * np.cos(2 * np.pi * cls.times * cls.pulse_frequency)
        lc = Lightcurve(cls.times, cls.counts, gti=[[cls.tstart, cls.tend]], dt=cls.dt)
        events = EventList()
        events.simulate_times(lc)
        events.mjdref = 57000.0
        cls.event_times = events.time
        # Prefixed: test_efsearch.py also writes an "events" file into the
        # working directory, and the two would overwrite each other.
        cls.dum = "phaseog_events" + HEN_FILE_EXTENSION
        cls.dum_nohead = "phaseog_events_nohead" + HEN_FILE_EXTENSION
        cls.dum_info = "phaseog_events_info" + HEN_FILE_EXTENSION
        save_events(events, cls.dum_nohead)

        header = Header()
        events.header = header.tostring()

        save_events(events, cls.dum)
        header = Header()
        header["OBJECT"] = "BUBU"
        header["RADECSYS"] = "FK5"
        header["RA_OBJ"] = 0.4
        header["DEC_OBJ"] = 30.4
        events.header = header.tostring()
        save_events(events, cls.dum_info)

        curdir = os.path.abspath(os.path.dirname(__file__))
        cls.datadir = os.path.join(curdir, "data")
        fits_file = os.path.join(cls.datadir, "monol_testA.evt")
        sp.check_call([hen_script("HENreadevents"), fits_file])

        cls.real_event_file = os.path.join(
            cls.datadir, "monol_testA_nustar_fpma_ev" + HEN_FILE_EXTENSION
        )

    def test_zsearch(self):
        evfile = self.dum
        main_zsearch(
            [
                evfile,
                "-f",
                "9.85",
                "-F",
                "9.95",
                "-n",
                "64",
                "--fit-candidates",
                "--fit-frequency",
                str(self.pulse_frequency),
            ]
        )
        outfile = "phaseog_events_Z22_9.85-9.95Hz" + HEN_FILE_EXTENSION
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True)
        efperiod = load_folding(outfile)
        assert np.isclose(efperiod.peaks[0], self.pulse_frequency, atol=1 / 25.25)
        # Defaults to 2 harmonics
        assert efperiod.N == 2

    @pytest.mark.parametrize("label", ("", "_info", "_nohead"))
    def test_phaseogram_input_periodogram(self, label):
        evfile = getattr(self, "dum" + label)
        main_phaseogram(
            [
                evfile,
                "--periodogram",
                "phaseog_events_Z22_9.85-9.95Hz" + HEN_FILE_EXTENSION,
                "--test",
            ]
        )

    @pytest.mark.parametrize("norm", ["to1", "mediansub", "mediannorm", "meansub", "meannorm"])
    def test_phaseogram_input_norm(self, norm):
        evfile = self.dum
        main_phaseogram(
            [
                evfile,
                "--periodogram",
                "phaseog_events_Z22_9.85-9.95Hz" + HEN_FILE_EXTENSION,
                "--test",
                "--norm",
                norm,
            ]
        )

    def test_phaseogram_all_defaults(self):
        times = [0, 3.0, 4.0]
        with pytest.warns(UserWarning, match="MJDREF not set."):
            _ = InteractivePhaseogram(times, 1.0, test=True)

    def test_binary_all_no_orb(self):
        times = [0, 3.0, 4.0]
        with pytest.raises(RuntimeError, match="Please specify all binary parameters"):
            # Missing t0
            _ = BinaryPhaseogram(times, 1.0, orbital_period=3.0, asini=3.0)

    def test_phaseogram_input_norm_invalid(self):
        evfile = self.dum
        with pytest.warns(UserWarning, match="Profile normalization arsdfajl"):
            main_phaseogram(
                [
                    evfile,
                    "--periodogram",
                    "phaseog_events_Z22_9.85-9.95Hz" + HEN_FILE_EXTENSION,
                    "--test",
                    "--norm",
                    "arsdfajl",
                ]
            )

    def test_phaseogram_input_f(self):
        evfile = self.dum
        main_phaseogram([evfile, "-f", "9.9", "--test", "--pepoch", "57000"])

    def test_phaseogram_day_axis(self):
        """The axis in days must convert to seconds and back, in normal precision.

        Matplotlib 3.8 cannot draw numbers in extended precision.
        """
        ip = run_interactive_phaseogram(
            self.real_event_file, 9.9, test=True, nbin=16, nt=8, pepoch=57000
        )
        (day_axis,) = ip.pcolor.axes.child_axes
        days_to_seconds = day_axis.yaxis.get_transform()
        days = np.array([0.0, 1.0])
        seconds = days_to_seconds.transform(days)
        assert seconds.dtype == np.float64
        assert np.allclose(seconds, float(ip.pepoch) + days * 86400, rtol=0, atol=1e-3)
        assert np.allclose(days_to_seconds.inverted().transform(seconds), days)

    def test_phaseogram_input_real_data(self):
        evfile = self.real_event_file
        main_phaseogram([evfile, "-f", "9.9", "--test", "--pepoch", "57000"])

    @pytest.mark.remote_data
    @pytest.mark.skipif("not HAS_PINT")
    def test_phaseogram_input_f_change(self):
        evfile = self.dum
        ip = run_interactive_phaseogram(evfile, 9.9, test=True, nbin=16, nt=8)
        ip.update(1)
        ip.recalculate(1)
        ip.toa(1)
        ip.reset(1)
        ip.fdot = 2
        f, fdot, fddot = ip.get_values()
        assert fdot == 2
        assert f == 9.9
        par = hen_root(evfile) + ".par"
        assert os.path.exists(par)

    @pytest.mark.remote_data
    @pytest.mark.skipif("not HAS_PINT")
    @pytest.mark.parametrize("withfX", [True, False])
    def test_phaseogram_deorbit(self, withfX):
        evfile = self.dum

        par = hen_root(evfile) + ".par"

        withell1 = withfX
        withbt = not withfX
        create_parfile(par, withfX=withfX, withell1=withell1, withbt=withbt)

        ip = run_interactive_phaseogram(evfile, 9.9, test=True, nbin=16, nt=8, deorbit_par=par)
        ip.update(1)
        with warnings.catch_warnings(record=True) as ws:
            ip.recalculate(1)
            if not withfX:
                assert np.any(["Parameter F1" in str(w.message) for w in ws])
                assert np.any(["Parameter F2" in str(w.message) for w in ws])
        ip.toa(1)

        ip.reset(1)
        ip.fdot = 2
        f, fdot, fddot = ip.get_values()
        assert fdot == 2
        assert f == 9.9
        os.unlink(par)

    def test_phaseogram_raises(self):
        evfile = self.dum
        with pytest.raises(ValueError):
            main_phaseogram([evfile, "--test"])

    def test_phaseogram_input_periodogram_binary(self):
        evfile = self.dum
        main_phaseogram(
            [
                evfile,
                "--binary",
                "--periodogram",
                "phaseog_events_Z22_9.85-9.95Hz" + HEN_FILE_EXTENSION,
                "--test",
                "--pepoch",
                "57000",
            ]
        )

    def test_phaseogram_input_f_binary(self):
        evfile = self.dum
        main_phaseogram(
            [
                evfile,
                "--binary",
                "-f",
                "9.9",
                "--test",
                "--binary-parameters",
                "10000",
                "0",
                "0",
            ]
        )

    def test_phaseogram_input_f_change_binary(self):
        evfile = self.dum
        ip = run_interactive_phaseogram(evfile, 9.9, test=True, binary=True)
        ip.update(1)
        ip.recalculate(1)
        ip.reset(1)
        ip.zoom_in(1)
        ip.zoom_out(1)
        with pytest.warns(UserWarning, match="This function was not implemented"):
            ip.toa(1)

        ip.orbital_period = 2
        orbital_period, fdot, fddot = ip.get_values()
        assert orbital_period == 2

    @pytest.mark.remote_data
    @pytest.mark.skipif("not HAS_PINT")
    @pytest.mark.parametrize("use_ell1", [True, False])
    def test_phaseogram_input_f_change_binary_deorbit(self, use_ell1):
        evfile = self.dum
        par = "orbit.par"
        create_parfile(par, withell1=use_ell1, withbt=not use_ell1)
        ip = run_interactive_phaseogram(evfile, 9.9, test=True, binary=True, deorbit_par=par)
        ip.update(1)
        with warnings.catch_warnings(record=True) as ws:
            ip.recalculate(1)
            assert np.any(["Parameter F1" in str(w.message) for w in ws])
            assert np.any(["Parameter F2" in str(w.message) for w in ws])

        ip.reset(1)
        ip.zoom_in(1)
        ip.zoom_out(1)
        with pytest.warns(UserWarning, match="This function was not implemented"):
            ip.toa(1)

        ip.orbital_period = 2
        orbital_period, fdot, fddot = ip.get_values()
        assert orbital_period == 2
        os.unlink(par)

    def test_phaseogram_raises_binary(self):
        evfile = self.dum
        with pytest.raises(ValueError):
            main_phaseogram([evfile, "--binary", "--test"])

    @classmethod
    def teardown_class(cls):
        cleanup_test_dir(".")
