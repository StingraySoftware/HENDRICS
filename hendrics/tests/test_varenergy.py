"""Test the spectral-timing products of ``HENvarenergy``."""

import numpy as np
import pytest
from stingray.events import EventList

from astropy.table import Table
from hendrics import varenergy
from hendrics.io import HEN_FILE_EXTENSION, save_events


def test_covariance_with_many_photons(tmp_path):
    """The covariance spectrum must be calculated where long doubles have extra precision.

    Bands with few photons skip the calculation that used to crash, so this test
    needs a bright source.
    """
    rng = np.random.default_rng(1234)
    times = np.sort(rng.uniform(0, 200, 20000))
    # A strong oscillation, so that the covariance is well above the noise
    times = times[rng.uniform(0, 2, times.size) < 1 + np.sin(2 * np.pi * times)]
    energy = rng.uniform(3, 10, times.size)
    evfile = str(tmp_path / ("bright_ev" + HEN_FILE_EXTENSION))
    save_events(EventList(times, gti=[[0, 200]], energy=energy, mjdref=55000), evfile)

    options = "--covariance -f 0.5 1.5 --energy-values 3 10 2 lin -b 0.05 --segment-size 20"
    (outfile,) = varenergy.main([evfile, *options.split()])

    table = Table.read(outfile)
    assert len(table) == 2
    assert np.all(table["spectrum"] > 0)
    assert np.all(np.isfinite(table["error"]))


@pytest.mark.parametrize("option", [[], ["--use-pi"]])
def test_default_bands_use_all_the_photons(tmp_path, option):
    """Without --energy-values, all the photons are used, for any mission and also with PI."""
    rng = np.random.default_rng(12)
    times = np.sort(rng.uniform(0, 100, 5000))
    pi = (75 / rng.uniform(0.05, 1, times.size)).astype(int)  # Few photons at high energy
    evfile = str(tmp_path / ("nustar_ev" + HEN_FILE_EXTENSION))
    save_events(EventList(times, gti=[[0, 100]], pi=pi, energy=pi * 0.04, mjdref=55197), evfile)

    (outfile,) = varenergy.main([evfile, "--count", *option])

    table = Table.read(outfile)
    assert len(table) == 5
    assert np.sum(table["spectrum"]) == times.size
    # The bands have similar numbers of photons
    assert np.min(table["spectrum"]) > 0.8 * np.max(table["spectrum"])


def test_default_bands_without_photons(tmp_path):
    """A file without photons gives a clear error, because we cannot choose the bands."""
    evfile = str(tmp_path / ("empty_ev" + HEN_FILE_EXTENSION))
    save_events(EventList([1.0], gti=[[0, 2]], energy=[np.nan], mjdref=55197), evfile)
    with pytest.raises(ValueError, match="There are no photons in the file"):
        varenergy.main([evfile, "--count"])
