"""Test the spectral-timing products of ``HENvarenergy``."""

import numpy as np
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
