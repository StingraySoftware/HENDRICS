import os
import re

import numpy as np
import pytest
from stingray.events import EventList

import hendrics
from hendrics.base import (
    HAS_NUMBA,
    HAS_PINT,
    _histogram2d_like_numba,
    _histogram_like_numba,
    deorbit_events,
    find_peaks_in_image,
    histogram,
    histogram2d,
    memmapped_arange,
    normalize_dyn_profile,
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


@pytest.mark.remote_data
@pytest.mark.skipif("not HAS_PINT")
def test_deorbit_inverse():
    from hendrics.base import deorbit_events

    ev = EventList(
        np.sort(np.random.uniform(0, 1000, 10)),
        gti=np.asarray([[0, 1000]]),
        mjdref=55000,
    )
    par = _dummy_par("bububu.par", pb=1.0, a1=30)
    ev2 = deorbit_events(ev, par)
    ev3 = deorbit_events(ev, par, invert=True)
    assert np.allclose(ev.time - ev2.time, -(ev.time - ev3.time), atol=1e-6)
    os.remove("bububu.par")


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
