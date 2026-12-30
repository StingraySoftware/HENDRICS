import argparse
import logging
import multiprocessing
import os
import re
import warnings

import numpy as np
import pytest
from stingray.events import EventList
from stingray.loggingconfig import setup_logger

import hendrics
from astropy import log
from hendrics import history
from hendrics.base import (
    HAS_NUMBA,
    HAS_PINT,
    _add_default_args,
    _histogram2d_like_numba,
    _histogram_like_numba,
    deorbit_events,
    find_peaks_in_image,
    histogram,
    histogram2d,
    memmapped_arange,
    normalize_dyn_profile,
    set_log_level,
    set_up_logging,
    simple_orbit_fun_from_parfile,
)
from hendrics.tests import _dummy_par


@pytest.mark.parametrize("peak", [(0, 12), (4, 19), (0, 0), (4, 12)])
def test_find_peaks_in_image_on_the_edge(peak):
    """A peak on the first or last row or column is found, like any other.

    In a search, it can be the best candidate. It used to be ignored.
    """
    image = np.random.default_rng(1).uniform(0, 1, (9, 20))
    image[peak] = 10
    image[6, 5] = 5
    assert np.array_equal(find_peaks_in_image(image, n=2), [peak, (6, 5)])


class TestNormalize:
    @classmethod
    def setup_class(cls):
        cls.mean = 20
        cls.std = 2
        cls.hist = [np.random.normal(cls.mean, cls.std, 100_000) for i in range(4)]

    @pytest.mark.parametrize("kind", ["mean", "median", ""])
    def test_normalize_norm(self, kind):
        norm = kind + "norm"
        nhist = normalize_dyn_profile(self.hist, norm)
        assert np.allclose(nhist.mean(axis=1), 0, atol=0.01)
        assert np.allclose(nhist.std(axis=1), self.std / self.mean, atol=0.01)

    @pytest.mark.parametrize("kind", ["mean", "median", ""])
    def test_normalize_std(self, kind):
        norm = kind + "std"
        nhist = normalize_dyn_profile(self.hist, norm)
        assert np.allclose(nhist.mean(axis=1), 0, atol=0.01)
        assert np.allclose(nhist.std(axis=1), 1, atol=0.01)

    @pytest.mark.parametrize("kind", ["mean", "median", ""])
    def test_normalize_norm_smooth(self, kind):
        norm = kind + "norm" + "_smooth"
        nhist = normalize_dyn_profile(self.hist, norm)
        assert np.allclose(nhist.mean(axis=1), 0, atol=0.01)
        # Smoothing reduces the standard deviation
        assert np.all(nhist.std(axis=1) < self.std / self.mean)

    @pytest.mark.parametrize("kind", ["mean", "median", ""])
    def test_normalize_to1(self, kind):
        norm = kind + "to1"
        nhist = normalize_dyn_profile(self.hist, norm)
        assert np.allclose(nhist.min(axis=1), 0, atol=0.01)
        assert np.allclose(nhist.max(axis=1), 1, atol=0.01)

    @pytest.mark.parametrize("kind", ["mean", "median", ""])
    def test_normalize_ratios(self, kind):
        norm = kind + "ratios"
        nhist = normalize_dyn_profile(self.hist, norm)
        assert np.allclose(nhist.mean(axis=1), 1, atol=0.01)


@pytest.mark.parametrize("use_weights", [False, True])
def test_numpy_histogram_follows_numba_conventions(use_weights):
    # Without Numba, HENDRICS uses these NumPy histograms. As the Numba ones, they drop
    # the values on the upper edge and outside the range, and return float64
    x = np.array([0.0, 0.2, 0.25, 0.5, 0.75, 1.0, -0.1, 1.1])
    weights = np.arange(1.0, 9.0) if use_weights else None
    result = _histogram_like_numba(x, bins=4, ranges=[0, 1], weights=weights)
    expected = [3.0, 3.0, 4.0, 5.0] if use_weights else [2.0, 1.0, 1.0, 1.0]
    assert result.dtype == np.float64
    assert np.array_equal(result, expected)


@pytest.mark.parametrize("use_weights", [False, True])
def test_numpy_histogram2d_follows_numba_conventions(use_weights):
    # Values on the upper edge of either axis are dropped. Unsigned integer counts, or
    # float64 with weights, as the Numba histograms
    x = np.array([0.0, 0.5, 1.0, 0.5])
    y = np.array([2.0, 2.5, 2.5, 3.0])
    weights = np.array([1.0, 2.0, 3.0, 4.0]) if use_weights else None
    result = _histogram2d_like_numba(x, y, bins=(2, 2), ranges=[[0, 1], [2, 3]], weights=weights)
    assert result.dtype == (np.float64 if use_weights else np.uint64)
    assert np.array_equal(result, [[1, 0], [0, 2 if use_weights else 1]])


@pytest.mark.skipif(not HAS_NUMBA, reason="Numba not installed")
@pytest.mark.parametrize("use_weights", [False, True])
def test_numpy_histograms_identical_to_numba(use_weights):
    """With Numba (from Stingray) and without it, the histograms are exactly the same."""
    rng = np.random.default_rng(11)
    # Values on (or next to) many bin edges, and on the upper edge of the range
    x = np.concatenate([rng.uniform(-0.1, 1.1, 10_000), np.arange(0, 1.001, 1 / 91)])
    y = np.concatenate([rng.uniform(2, 3, 10_000), 2 + np.arange(0, 1.001, 1 / 91)])
    weights = rng.uniform(0, 1, x.size) if use_weights else None
    ranges1d, ranges2d, bins = [0.0, 1.0], [[0.0, 1.0], [2.0, 3.0]], (13, 7)
    expected1d = histogram(x, bins=13, ranges=ranges1d, weights=weights)
    expected2d = histogram2d(x, y, bins=bins, ranges=ranges2d, weights=weights)
    result1d = _histogram_like_numba(x, bins=13, ranges=ranges1d, weights=weights)
    result2d = _histogram2d_like_numba(x, y, bins=bins, ranges=ranges2d, weights=weights)
    assert result1d.dtype == expected1d.dtype
    assert result2d.dtype == expected2d.dtype
    assert np.array_equal(result1d, expected1d)
    assert np.array_equal(result2d, expected2d)


@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.longdouble])
def test_histogram_does_not_depend_on_input_type(dtype):
    """Counts are 64-bit numbers for all input types.

    Stingray counts using the type of the input: in 32 bits, a bin cannot go over 2**24.
    """
    x = np.array([0, 1, 2, 2, 4], dtype=dtype)
    hist1d = histogram(x, bins=4, range=[0, 4])
    assert hist1d.dtype == np.float64
    # The last value is on the upper edge
    assert np.array_equal(hist1d, [1, 1, 2, 0])
    hist2d = histogram2d(x, x, bins=(4, 4), range=[[0, 4], [0, 4]])
    assert np.array_equal(hist2d, np.diag([1, 1, 2, 0]))


@pytest.mark.parametrize("args", [(1, 2, 0.25), (0, 10, 3), (5, 0, -1), (-1, 1, 0.5)])
def test_memmapped_arange_matches_arange_when_memory_mapped(args):
    """The memory-mapped branch gives the same array as ``np.arange``."""
    assert np.allclose(memmapped_arange(*args, nbin_threshold=1), np.arange(*args))


def test_deorbit_badpar():
    ev = np.asarray(1)
    with pytest.warns(UserWarning, match="No parameter file specified"):
        ev_deor = deorbit_events(ev, None)
    assert ev_deor == ev


def test_deorbit_non_existing_par():
    ev = np.asarray(1)
    with pytest.raises(
        FileNotFoundError, match=re.escape("Parameter file warjladsfjqpeifjsdk.par")
    ):
        deorbit_events(ev, "warjladsfjqpeifjsdk.par")


@pytest.mark.remote_data
@pytest.mark.skipif("not HAS_PINT")
def test_deorbit_bad_mjdref():
    from hendrics.base import deorbit_events

    ev = EventList(np.arange(100), gti=np.asarray([[0, 2]]))
    ev.mjdref = 2
    par = _dummy_par("bububu.par")
    with pytest.raises(ValueError, match=re.escape("MJDREF is very low (<01-01-1950), ")):
        deorbit_events(ev, par)
    os.remove("bububu.par")


def _orbit_par(path, pb, a1, ecc=0):
    """Parameter file with an orbit that passes at periastron during the observations."""
    par = _dummy_par(str(path), pb=pb, a1=a1)
    text = path.read_text().replace("ECC      0.0", f"ECC      {ecc}")
    path.write_text(text.replace("T0       56000", "T0       55000.1"))
    return par


@pytest.mark.remote_data
@pytest.mark.skipif("not HAS_PINT")
@pytest.mark.parametrize(
    "length, pb, a1, ecc",
    [(1000, 1.0, 22, 0), (20000, 1 / 12, 0.06, 0), (3e5, 1.7, 13, 0), (1e5, 1.0, 22, 0.7)],
)
def test_deorbit_is_precise(tmp_path, length, pb, a1, ecc):
    """The orbital delays are the same that PINT calculates for each photon, within 0.2 us.

    The errors used to reach 25 ms, above all in short observations.
    """
    from pint.models import get_model
    from stingray.pulse.pulsar import load_and_prepare_TOAs

    times = np.sort(np.random.default_rng(3).uniform(0, length, 300))
    ev = EventList(times, gti=[[0, length]], mjdref=55000)
    par = _orbit_par(tmp_path / "orbit.par", pb, a1, ecc)

    delays = get_model(par).delay(load_and_prepare_TOAs(times / 86400 + 55000))
    expected = times - np.asarray(delays.to_value("s"), dtype=float)
    assert np.allclose(deorbit_events(ev, par).time, expected, rtol=0, atol=2e-7)


@pytest.mark.remote_data
@pytest.mark.skipif("not HAS_PINT")
@pytest.mark.parametrize("invert_first", [True, False])
def test_deorbit_inverse(tmp_path, invert_first):
    """Adding an orbit and removing it, or the opposite, gives back the initial times and GTIs.

    The delay to add is the one at the time of arrival, not at the time of emission: ignoring
    the difference makes an error of tens of milliseconds with this orbit.
    """
    times = np.sort(np.random.default_rng(4).uniform(0, 50000, 100))
    ev = EventList(times, gti=[[0, 20000], [21000, 50000]], mjdref=55000)
    par = _orbit_par(tmp_path / "orbit.par", 1.0, 30, 0.3)
    ev2 = deorbit_events(ev, par, invert=invert_first)
    assert np.max(np.abs(ev2.time - ev.time)) > 1
    ev3 = deorbit_events(ev2, par, invert=not invert_first)
    assert np.allclose(ev3.time, ev.time, rtol=0, atol=4e-7)
    assert np.allclose(ev3.gti, ev.gti, rtol=0, atol=4e-7)


@pytest.mark.remote_data
@pytest.mark.skipif("not HAS_PINT")
def test_deorbit_without_orbit(tmp_path):
    """If the parameter file has no orbit, the times do not change and there is a warning."""
    par = tmp_path / "single.par"
    par.write_text("PSR X\nRAJ 0:0:0\nDECJ 0:0:0\nF0 1\nPEPOCH 55000\nEPHEM DE421\nUNITS TDB\n")
    ev = EventList(np.arange(100.0), gti=[[0, 100]], mjdref=55000)
    with pytest.warns(UserWarning, match="no orbit"):
        ev2 = deorbit_events(ev, str(par))
    assert np.array_equal(ev.time, ev2.time)


@pytest.mark.remote_data
@pytest.mark.skipif("not HAS_PINT")
def test_deorbit_run():
    from hendrics.base import deorbit_events

    ev = EventList(np.arange(0, 210000, 1000), gti=np.asarray([[0.0, 210000]]))

    ev.mjdref = 56000.0
    ev.ephem = "de200"
    par = _dummy_par("bububu.par")
    _ = deorbit_events(ev, par)

    os.remove("bububu.par")


@pytest.mark.skipif("not HAS_PINT")
def test_simple_orbit_fun_is_deprecated(tmp_path):
    """The old function warns, and still removes the delay of a circular orbit, or adds it.

    A quarter of an orbit after the ascending node, the delay is A1, here 30 s.
    """
    par = _orbit_par(tmp_path / "orbit.par", 1.0, 30)
    for invert, expected in [(False, -30), (True, 30)]:
        with pytest.warns(DeprecationWarning, match="use deorbit_events instead"):
            correct = simple_orbit_fun_from_parfile(
                55000, 55001, par, ephem="builtin", invert=invert
            )
        mjd = 55000.35
        assert np.isclose((correct(mjd) - mjd) * 86400, expected, atol=0.05)


@pytest.mark.skipif("HAS_PINT")
def test_simple_orbit_fun_without_pint():
    """Without PINT, the old function warns that it is deprecated, and says what to install."""
    with (
        pytest.warns(DeprecationWarning, match="use deorbit_events instead"),
        pytest.raises(ImportError, match="You need the optional dependency PINT"),
    ):
        simple_orbit_fun_from_parfile(55000, 55001, "orbit.par")


@pytest.mark.parametrize(
    ("args", "level"),
    [([], "WARNING"), (["--loglevel", "info"], "INFO"), (["--debug"], "DEBUG")],
)
def test_log_level_of_hendrics_and_stingray(args, level):
    """The options set the level of the messages from both packages, also if in lowercase."""
    parser = _add_default_args(argparse.ArgumentParser(), ["loglevel", "debug"])
    set_up_logging(parser.parse_args(args))
    assert logging.getLevelName(log.level) == level
    assert logging.getLevelName(setup_logger().level) == level


def _get_log_levels(_):
    """Get the log levels of HENDRICS and Stingray in a worker process."""
    return log.level, setup_logger().level


def test_log_level_in_worker_processes():
    """The new processes print the same messages as the main one.

    With "spawn", they start from zero. It is the default on Mac, not on Linux.
    """
    set_log_level("ERROR")
    options = history.for_workers()
    with multiprocessing.get_context("spawn").Pool(1, **options) as pool:
        assert pool.map(_get_log_levels, [0]) == [(logging.ERROR, logging.ERROR)]

    # The same here, because the coverage is not measured in the new processes
    set_log_level("INFO")
    options["initializer"](*options["initargs"])
    assert _get_log_levels(0) == (logging.ERROR, logging.ERROR)


def test_messages_of_commands(capsys):
    """Warnings are a single line, hidden if the log level is ERROR. INFO is not in the output.

    The standard output only contains results, that people can save with ``>``.
    """
    with warnings.catch_warnings():
        # What happens outside pytest, that catches all warnings
        warnings.simplefilter("always")
        warnings.showwarning = log._showwarning
        for level in ("WARNING", "ERROR", "DEBUG"):
            set_up_logging(argparse.Namespace(loglevel=level, debug=False))
            warnings.warn(f"Careful, {level}")
    log.info("Working")
    print("Result")

    output = capsys.readouterr()
    assert output.out == "Result\n"
    assert "INFO: Working" in output.err
    lines = [line for line in output.err.splitlines() if "Careful" in line]
    origin = "[tests.test_base]"
    assert lines == [f"WARNING: Careful, {level} {origin}" for level in ("WARNING", "DEBUG")]
    assert f"DEBUG: UserWarning from {__file__}, line" in output.err
