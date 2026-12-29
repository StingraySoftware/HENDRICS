# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Tests for the pulse profile template helpers."""

import os

import numpy as np
import pytest

from hendrics.fold import (
    create_template_from_profile,
    create_template_from_profile_harm,
    create_template_from_profile_sins,
    get_TOAs_from_events,
)


@pytest.mark.parametrize(
    "func",
    [
        create_template_from_profile,
        create_template_from_profile_harm,
        create_template_from_profile_sins,
    ],
)
def test_create_template_from_profile_saves_image(func, tmp_path):
    """``imagefile`` writes a diagnostic plot; it defaults to writing nothing.

    The default used to be ``template.png`` in the current directory, which
    scattered files around whenever a template was built.
    """
    phase = np.arange(0.005, 1, 0.01)
    profile = np.cos(2 * np.pi * phase) + 2
    profile_err = profile * 0

    imagefile = str(tmp_path / "template.png")
    template, additional_phase = func(phase, profile, profile_err, imagefile=imagefile)

    assert os.path.exists(imagefile)
    assert template.size > 0
    assert 0 <= additional_phase <= 1

    # ...and no file is written when ``imagefile`` is left alone
    template_noplot, _ = func(phase, profile, profile_err)
    assert not os.path.exists("template.png")
    assert np.allclose(template_noplot, template)


def test_get_TOAs_when_interval_goes_beyond_gtis(tmp_path):
    """The TOAs do not shift if folding intervals start before, or end after, the data.

    The exposure correction must only use the time inside the good time intervals.
    """
    freq, peak_phase = 0.01, 0.2
    # The first folding interval starts at t=0, the last one ends at t=3000
    gti = np.array([[30.0, 2145.0]])
    # Photons with no noise: their number follows exactly the integral of the pulsed rate
    times = np.linspace(gti[0, 0], gti[0, 1], 100000)
    phases = times * freq - peak_phase
    n_photons = 5 * (times + 0.6 * np.sin(2 * np.pi * phases) / (2 * np.pi * freq))
    n_photons -= n_photons[0]
    events = np.interp(np.arange(0.5, n_photons[-1]), n_photons, times)

    nbin = 16
    template = 1 + 0.6 * np.cos(2 * np.pi * np.arange(nbin) / nbin)

    toas, _ = get_TOAs_from_events(
        events,
        1000,
        freq,
        gti=gti,
        template=template,
        pepoch=0,
        timfile=str(tmp_path / "out.tim"),
    )

    # The bins of the template are at the start of the bins of the profile, not at their center
    expected_phase = peak_phase - 0.5 / nbin
    assert len(toas) == 3
    assert np.allclose(toas * freq % 1, expected_phase, atol=0.002)
