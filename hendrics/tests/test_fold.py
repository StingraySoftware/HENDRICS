# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Tests for the pulse profile template helpers."""

import os

import numpy as np
import pytest
from stingray.pulse.pulsar import pulse_phase

from hendrics.fold import (
    _fit_pulse_phase,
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


def _simulate_pulsations(length, rate, *frequency_derivatives, gti=None, pulsed=0.5, seed=1):
    """Simulate a sinusoidal pulsation with its peaks at integer phases (phase 0 at time 0)."""
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0, length, rng.poisson(length * rate * (1 + pulsed))))
    phases = pulse_phase(times, *frequency_derivatives, to_1=False)
    probability = (1 + pulsed * np.cos(2 * np.pi * phases)) / (1 + pulsed)
    times = times[rng.uniform(0, 1, times.size) < probability]
    if gti is not None:
        times = times[np.any([(times >= g0) & (times < g1) for g0, g1 in gti], axis=0)]
    return times


def _distance_from_peaks(toas, toa_errs, *frequency_derivatives):
    """Distance of the arrival times from the closest true peak, divided by their errors."""
    phases = pulse_phase(toas, *frequency_derivatives, to_1=False)
    return (phases - np.rint(phases)) / frequency_derivatives[0] / toa_errs


@pytest.mark.parametrize("nbin", [16, 32])
@pytest.mark.parametrize("use_template", [True, False])
def test_toa_errors_describe_the_scatter(nbin, use_template):
    """With a stable pulsation, the arrival times scatter around the true peaks as much as their
    errors say. In the past, many fits stopped at phase 0 and the errors were unreliable."""
    length, freq = 60000, 7.1
    times = _simulate_pulsations(length, 2, freq)
    # The template has a different number of bins from the profiles, as in HENphaseogram
    template_phases = (np.arange(nbin * 25) + 0.5) / (nbin * 25)
    template = 1 + 0.5 * np.cos(2 * np.pi * template_phases) if use_template else None
    toas, errs = get_TOAs_from_events(
        times, 300, freq, gti=np.array([[0.0, length]]), nbin=nbin, pepoch=0, template=template
    )
    assert toas.size == 200
    distance = _distance_from_peaks(toas, errs, freq)
    assert np.isclose(np.std(distance), 1, atol=0.2)
    assert np.all(np.abs(distance) < 5)
    # All fits are different: none of them is stuck
    assert np.unique(np.round(distance * errs * freq, 9)).size == toas.size


def test_toa_errors_with_uneven_exposure():
    """The errors are also right if the profiles are corrected for the exposure, because the bins
    are not photon counts anymore. Here the gaps are almost synchronous with the pulse."""
    length, freq = 60000, 0.1
    starts = np.arange(0, length, 10.2)
    gti = np.column_stack([starts, starts + 7])
    times = _simulate_pulsations(length, 3, freq, gti=gti)
    toas, errs = get_TOAs_from_events(times, 300, freq, gti=gti, nbin=16, pepoch=0)
    distance = _distance_from_peaks(toas, errs, freq)
    assert np.isclose(np.std(distance), 1, atol=0.2)
    assert np.isclose(np.mean(distance), 0, atol=0.5)


def test_toas_skip_intervals_without_pulse_shape():
    """An interval where all the bins have the same counts gives a warning and no arrival time."""
    flat = np.tile((np.arange(16) + 0.5) / 16, 100) + np.repeat(np.arange(100), 16)
    template = 1 + np.cos(2 * np.pi * (np.arange(16) + 0.5) / 16)
    with pytest.warns(UserWarning, match="Invalid TOA"):
        toas, _ = get_TOAs_from_events(
            np.sort(flat),
            100,
            1.0,
            gti=np.array([[0.0, 100.0]]),
            nbin=16,
            pepoch=0,
            template=template,
        )
    assert toas is None


@pytest.mark.parametrize("case", ["drift", "fddot", "short last interval"])
def test_toas_follow_the_real_pulses(case):
    """If the pulse frequency is slightly wrong, each arrival time still falls on a real pulse.

    The phase measured in an interval is an average. If it is given to the start of the interval,
    all pulses are late or early, and T_asc is shifted by half the folding length."""
    length, true_freqs, fold_freqs = 60000, [7.1], [7.1 + 1e-3]
    if case == "fddot":
        true_freqs = [7.1, 0, 1e-12]
        fold_freqs = [7.1 + 1e-3, 0, 1e-12]
    elif case == "short last interval":
        length = 59830
    times = _simulate_pulsations(length, 4, *true_freqs)
    toas, errs = get_TOAs_from_events(
        times, 300, *fold_freqs, gti=np.array([[0.0, length]]), nbin=16, pepoch=0
    )
    distance = _distance_from_peaks(toas, errs, *true_freqs)
    assert toas.size == 200
    assert np.isclose(np.std(distance), 1, atol=0.2)
    assert np.isclose(np.mean(distance), 0, atol=0.4)
    assert np.all(np.abs(distance) < 5)


def test_toas_with_integer_gtis():
    """Good time intervals stored as integers give the same results, instead of an error."""
    times = _simulate_pulsations(3000, 2, 7.1)
    toas, errs = get_TOAs_from_events(times, 300, 7.1, gti=np.array([[0, 3000]]), pepoch=0)
    toas_float, errs_float = get_TOAs_from_events(
        times, 300, 7.1, gti=np.array([[0.0, 3000.0]]), pepoch=0
    )
    assert np.allclose(toas, toas_float, rtol=0, atol=1e-9)
    assert np.allclose(errs, errs_float)


def test_fit_pulse_phase_without_a_pulse():
    """Some profiles with only noise make fftfit fail: this must not stop the calculation."""
    phases = np.arange(64) / 64
    template = np.exp(-0.5 * (np.minimum(phases, 1 - phases) / 0.05) ** 2)
    for seed in range(300):
        profile = np.random.default_rng(seed).poisson(2, 64)
        # This raised a ValueError, e.g. for seed 15
        phase, error = _fit_pulse_phase(profile, template)
        assert np.isfinite(phase) == np.isfinite(error)

    phase, error = _fit_pulse_phase(np.roll(template, 16) * 100, template)
    assert np.isclose(phase, 0.25, atol=0.001)
