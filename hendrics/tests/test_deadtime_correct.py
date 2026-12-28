"""Test the dead time corrections of ``HENfspec``."""

import os

import numpy as np
import pytest
from stingray import EventList
from stingray.filters import filter_for_deadtime

from hendrics import fspec, history, io, lcurve, rebin

DEADTIME = 2.5e-3
LENGTH = 640
RMS = 0.2
FREQUENCY = 2  # Hz
SEGMENT = 16


def _simulate_detector(rng, delay=0):
    """Photons of a source with a sinusoidal modulation, seen with dead time.

    The incident rate is 150 photons/s, so about 109/s are detected.
    """
    dt = 1 / 256
    times = np.arange(0, LENGTH, dt)
    modulation = 1 + RMS * np.sqrt(2) * np.sin(2 * np.pi * FREQUENCY * (times - delay))
    counts = rng.poisson(150 * dt * modulation)
    events = (np.repeat(times, counts) + rng.uniform(0, dt, counts.sum())).astype(float)
    ev = EventList(np.sort(events), gti=[[0, LENGTH]], mjdref=55000)
    ev.energy = rng.uniform(3, 30, ev.time.size)
    return filter_for_deadtime(ev, DEADTIME)


@pytest.fixture(scope="module")
def simulated_files(tmp_path_factory):
    """Two files, from two identical detectors. The second receives the signal 0.02 s later."""
    folder = tmp_path_factory.mktemp("deadtime")
    rng = np.random.default_rng(76)
    files = []
    for detector, delay in [("a", 0), ("b", 0.02)]:
        events = _simulate_detector(rng, delay=delay)
        events.instr = f"fpm{detector}"
        files.append(str(folder / f"sim{detector.upper()}_ev{io.HEN_FILE_EXTENSION}"))
        io.save_events(events, files[-1])
    return files


@pytest.fixture
def run(simulated_files, tmp_path, monkeypatch):
    """Run HENfspec in an empty folder, and return the spectra by file name."""
    monkeypatch.chdir(tmp_path)
    names = [os.path.basename(f) for f in simulated_files]
    for name, original in zip(names, simulated_files):
        os.symlink(original, name)

    def _run(*args, files=names):
        before = set(os.listdir("."))
        fspec.main([*files, "-b", "-8", "-f", f"{SEGMENT}", *args])
        new = {f for f in set(os.listdir(".")) - before if f.endswith(io.HEN_FILE_EXTENSION)}
        return {f.replace(io.HEN_FILE_EXTENSION, ""): io.load_pds(f) for f in new}

    return _run


def _noise(spec):
    """Average power at high frequency, and its error (the noise of Leahy powers is 2)."""
    good = spec.freq > 10
    return spec.power[good].real.mean(), 2 / np.sqrt(good.sum() * spec.m)


def _rms(spec, noise=0):
    """Fractional r.m.s. of the sinusoid, from a spectrum with ``--norm frac``."""
    index = np.argmin(np.abs(spec.freq - FREQUENCY))
    return np.sqrt((spec.power[index].real - noise) * spec.df)


def test_fad(run):
    """FAD brings the noise back to 2 in all power spectra, and keeps the lags as they were."""
    uncorrected = run()
    corrected = run("--deadtime-correct", "fad")

    root = "0d00390625_16_leahy_fad"
    names = [f"simA_{root}_pds", f"simB_{root}_pds", f"sim_{root}_total_pds"]
    assert set(corrected) == {*names, f"sim_{root}_cpds"}
    for name in names:
        noise, error = _noise(corrected[name])
        # The noise is ~1% too high with segments of 16 s
        assert abs(noise - 2) < 0.02 + 3 * error
    assert _noise(uncorrected["simA_0d00390625_16_leahy_pds"])[0] < 1.5

    cpds = corrected[f"sim_{root}_cpds"]
    noise, error = _noise(cpds)
    assert abs(noise) < 0.02 + 3 * error
    old = uncorrected["sim_0d00390625_16_leahy_cpds"]
    index = np.argmin(np.abs(cpds.freq - FREQUENCY))
    (lag, _), (old_lag, old_err) = (spec.time_lag() for spec in (cpds, old))
    assert np.isclose(lag[index], old_lag[index], atol=3 * old_err[index])
    assert abs(lag[index]) > 0.015
    assert np.all(cpds.power_err.real > 0)


def test_model(run):
    """The model brings the noise back to 2 in the power spectra and leaves 0 in the others."""
    corrected = run("--deadtime-correct", "model", "--deadtime", f"{DEADTIME}")
    root = "0d00390625_16_leahy_dtcorr"
    assert set(corrected) == {f"simA_{root}_pds", f"simB_{root}_pds", f"sim_{root}_cpds"}
    for name, expected in [("simA", 2), ("simB", 2), ("sim", 0)]:
        kind = "cpds" if name == "sim" else "pds"
        noise, error = _noise(corrected[f"{name}_{root}_{kind}"])
        assert abs(noise - expected) < 4 * error


@pytest.mark.parametrize("method", [["fad"], ["model", "--deadtime", f"{DEADTIME}"]])
def test_variability_amplitude(run, method):
    """The correction gives the real r.m.s. amplitude, which dead time makes smaller."""
    old = run("-k", "CPDS", "--norm", "frac")
    new = run("--norm", "frac", "-r", "2", "--deadtime-correct", *method)
    cpds = next(spec for name, spec in new.items() if name.endswith("cpds"))
    # The delay between the two detectors makes the real part smaller
    projection = np.sqrt(np.cos(2 * np.pi * FREQUENCY * 0.02))
    assert _rms(next(iter(old.values()))) < 0.8 * RMS * projection
    # Rebinned by 2, the peak is spread over two bins but its area is the same
    assert np.isclose(_rms(cpds), RMS * projection, rtol=0.07)


def test_model_energy_selection(run):
    """The photons outside the energy band also cause dead time, and the model knows it."""
    options = ["-k", "PDS", "--emin", "3", "--emax", "12", "--deadtime-correct", "model"]
    with pytest.warns(UserWarning, match="variability is still weaker"):
        corrected = run(
            *options, "--deadtime", f"{DEADTIME}", files=[f"simA_ev{io.HEN_FILE_EXTENSION}"]
        )
    (pds,) = corrected.values()
    noise, error = _noise(pds)
    assert abs(noise - 2) < 4 * error
    # A third of the photons are between 3 and 12 keV
    assert np.isclose(pds.deadtime_total_rate / pds.deadtime_rate, 3, rtol=0.02)


def test_information_in_file(run, capsys):
    """HENreadfile shows the correction, also after HENrebin."""
    (name,) = run("-k", "CPDS", "--deadtime-correct", "model", "--deadtime", "0.0025")
    rebin.main([name + io.HEN_FILE_EXTENSION, "-r", "0.1"])
    capsys.readouterr()
    for suffix in ["", "_rebin0.1"]:
        io.main([name + suffix + io.HEN_FILE_EXTENSION])
        text = capsys.readouterr().out
        for word in ["deadtime_correction", "0.0025", "deadtime_rate1"]:
            assert word in text


def test_model_save_dyn(run):
    """The spectra of the single segments are corrected like their average."""
    (pds,) = run(
        *["-k", "PDS", "--save-dyn", "--deadtime-correct", "model", "--deadtime", "0.0025"],
        files=[f"simA_ev{io.HEN_FILE_EXTENSION}"],
    ).values()
    segments = np.asarray(pds.cs_all)
    axis = segments.shape.index(pds.m)
    assert np.allclose(segments.mean(axis=axis), pds.power, rtol=0.02)


def test_model_light_curves(run):
    """A light curve gives the same result as the events, but not if it is for some energies."""
    events = f"simA_ev{io.HEN_FILE_EXTENSION}"
    lcurve.main([events, "-b", "-8"])
    options = ["-k", "PDS", "--deadtime-correct", "model", "--deadtime", "0.0025"]
    (from_events,) = run(*options, files=[events]).values()
    light_curve = events.replace("_ev", "_lc")
    with pytest.warns(UserWarning, match="ALL the photons"):
        fspec.main([light_curve, "-f", f"{SEGMENT}", "-b", "-7", *options])
    from_lc = io.load_pds(f"simA_0d0078125_16_leahy_dtcorr_pds{io.HEN_FILE_EXTENSION}")
    assert np.allclose(from_events.power, from_lc.power, rtol=1e-3)

    lcurve.main([events, "-b", "-8", "-e", "3", "12"])
    selected = f"simA_E3-12_lc{io.HEN_FILE_EXTENSION}"
    with pytest.raises(ValueError, match="only contains part of the energies"):
        fspec.calc_pds(selected, SEGMENT, deadtime_correct="model", deadtime=DEADTIME)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["model"], "needs the dead time"),
        (["fad", "--deadtime", "0.0025"], "does not use --deadtime"),
        (["fad", "--lombscargle"], "cannot be used with --lombscargle"),
        (["fad", "--save-all"], "cannot be used with --save-dyn"),
        (["model", "--deadtime", "0.0025", "--ignore-gtis"], "cannot be used with --ignore-gtis"),
    ],
)
def test_wrong_options(options, message, capsys):
    """Options that do not go together stop the program with a clear message."""
    with pytest.raises(SystemExit):
        fspec.main(["a.h5", "b.h5", "--deadtime-correct", *options])
    assert message in capsys.readouterr().err


def test_fad_needs_pairs(run):
    """FAD stops if there is one file, or if the files are from the same detector."""
    name = f"simA_ev{io.HEN_FILE_EXTENSION}"
    for files in [[name], [name, name]]:
        with pytest.raises(ValueError, match="FAD needs pairs of files"):
            run("--deadtime-correct", "fad", files=files)


def test_fad_history_of_many_pairs(tmp_path, monkeypatch):
    """With two pairs of files, each output file only has the history of its own inputs."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(3)
    files = []
    for pair in ["first", "second"]:
        for detector in "AB":
            events = EventList(np.sort(rng.uniform(0, 64, 3000)), gti=[[0, 64]], mjdref=55000)
            events.hen_history = f"2026-01-01 00:00:00 UTC | HENDRICS | Stingray | {pair}{detector}"
            files.append(f"{pair}{detector}_ev{io.HEN_FILE_EXTENSION}")
            io.save_events(events, files[-1])

    fspec.main(
        [*files, "--ignore-instr", "-b", "-4", "-f", f"{SEGMENT}", "--deadtime-correct", "fad"]
    )

    for pair, other in [("first", "second"), ("second", "first")]:
        output_files = list(tmp_path.glob(f"{pair}*_fad*{io.HEN_FILE_EXTENSION}"))
        assert len(output_files) == 4  # One for each detector, their sum, and the cross spectrum
        for output_file in output_files:
            text = "\n".join(history.get_history(io.load_pds(str(output_file)))[:-1])
            assert f"{pair}A" in text
            assert f"{pair}B" in text
            assert other not in text


def test_fad_warnings(run):
    """FAD warns if the segments are few or short, and if the two rates are different."""
    events = io.load_events(f"simB_ev{io.HEN_FILE_EXTENSION}")
    events = events.apply_mask(np.arange(events.time.size) % 5 != 0)
    faint = f"faint_ev{io.HEN_FILE_EXTENSION}"
    io.save_events(events, faint)
    files = [f"simA_ev{io.HEN_FILE_EXTENSION}", faint]
    with pytest.warns(UserWarning) as record:
        run("--deadtime-correct", "fad", "-f", "32", files=files)
        run("--deadtime-correct", "fad", "-f", "8", files=files)
    messages = " ".join(str(r.message) for r in record)
    for message in ["very different", "Only 20 segments", "segments shorter than"]:
        assert message in messages
