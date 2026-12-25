# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Tests for the targeted-search trials correction."""

import os
import shutil
import tempfile

import numpy as np
import pytest
from stingray.pulse.accelsearch import zvalues

from hendrics.base import HAS_PINT
from hendrics.known_ephemeris import (
    accel_calibrated_ntrial,
    accel_single_trial_probability,
    best_candidate_ntrial,
    create_responses,
    effective_ntrial,
    ephemeris_from_parfile,
    extrapolate_ephemeris,
    extrapolate_ephemeris_uncertainty,
    interbin_stretch,
    prior_corrected_p_value,
    qffa_calibrated_ntrial,
    uncertainty_ntrial,
)


class TestExtrapolateEphemeris:
    def test_no_derivatives_is_a_no_op(self):
        f, fd, fdd = extrapolate_ephemeris(1.5, pepoch=50000, target_epoch=55000)
        assert np.isclose(f, 1.5)
        assert np.isclose(fd, 0)
        assert np.isclose(fdd, 0)

    def test_linear_spindown(self):
        # Losing exactly 1e-5 Hz over ten days
        fdot = -1e-5 / 864000
        f, fd, _ = extrapolate_ephemeris(1.0, fdot=fdot, pepoch=50000, target_epoch=50010)
        assert np.isclose(f, 1.0 - 1e-5)
        assert np.isclose(fd, fdot)

    def test_round_trip_with_fddot(self):
        f0, fdot0, fddot0 = 0.728, -4.45e-11, 3e-22
        f1, fdot1, fddot1 = extrapolate_ephemeris(
            f0, fdot=fdot0, fddot=fddot0, pepoch=56682, target_epoch=50000
        )
        back = extrapolate_ephemeris(f1, fdot=fdot1, fddot=fddot1, pepoch=50000, target_epoch=56682)
        assert np.isclose(back[0], f0)
        assert np.isclose(back[1], fdot0)

    def test_two_epoch_example(self):
        """The worked example from the documentation."""
        # 0.728 Hz at MJD 56682 and 0.711 Hz at MJD 61100
        fdot = (0.711 - 0.728) / ((61100 - 56682) * 86400)
        f, _, _ = extrapolate_ephemeris(0.728, fdot=fdot, pepoch=56682, target_epoch=61100)
        assert np.isclose(f, 0.711)

    def test_missing_epoch_raises(self):
        with pytest.raises(ValueError, match="Both pepoch and target_epoch"):
            extrapolate_ephemeris(1.0, pepoch=50000)


class TestExtrapolateEphemerisUncertainty:
    TEN_DAYS = 864000.0

    def test_frequency_error_alone_is_unchanged(self):
        f_err, fdot_err = extrapolate_ephemeris_uncertainty(1e-6, pepoch=50000, target_epoch=55000)
        assert np.isclose(f_err, 1e-6)
        assert fdot_err == 0

    def test_fdot_error_grows_linearly(self):
        f_err, fdot_err = extrapolate_ephemeris_uncertainty(
            0.0, fdot_err=1e-12, pepoch=50000, target_epoch=50010
        )
        assert np.isclose(f_err, 1e-12 * self.TEN_DAYS)
        assert np.isclose(fdot_err, 1e-12)

    def test_fddot_error_grows_quadratically(self):
        f_err, fdot_err = extrapolate_ephemeris_uncertainty(
            0.0, fddot_err=1e-20, pepoch=50000, target_epoch=50010
        )
        assert np.isclose(f_err, 0.5 * 1e-20 * self.TEN_DAYS**2)
        assert np.isclose(fdot_err, 1e-20 * self.TEN_DAYS)

    def test_terms_add_in_quadrature(self):
        f_err, _ = extrapolate_ephemeris_uncertainty(
            3e-6, fdot_err=4e-6 / self.TEN_DAYS, pepoch=50000, target_epoch=50010
        )
        assert np.isclose(f_err, 5e-6)

    def test_backwards_in_time_is_the_same(self):
        kw = dict(fdot_err=1e-12, fddot_err=1e-20, pepoch=50000)
        forward = extrapolate_ephemeris_uncertainty(1e-6, target_epoch=50010, **kw)
        backward = extrapolate_ephemeris_uncertainty(1e-6, target_epoch=49990, **kw)
        assert np.allclose(forward, backward)

    def test_missing_epoch_raises(self):
        with pytest.raises(ValueError, match="Both pepoch and target_epoch"):
            extrapolate_ephemeris_uncertainty(1e-6, target_epoch=50000)


class TestEffectiveNtrial:
    # A frequency-only search and an f/fdot search, as seen by the formula
    ONE_D = dict(f_step=1e-5, n_grid=1000, ntrial_blind=200, search_fdot=False)
    # 100 frequency cells by 100 fdot cells. By default the fdot axis carries
    # no prior: the secular fdot of an ephemeris predicts where the frequency
    # is, not the fdot measured inside a single observation
    TWO_D = dict(
        f_step=1e-5,
        fdot_step=1e-10,
        n_grid=10000,
        n_fdot=100,
        ntrial_blind=1000,
        search_fdot=True,
    )
    # The same search, told that the predicted fdot can be trusted
    DISC = dict(TWO_D, fdot_prior=True)

    def test_on_the_prediction_is_one_cell(self):
        """The smallest charge is a whole grid cell, never a fraction of one."""
        assert np.isclose(effective_ntrial(0.0, **self.ONE_D), 1)
        assert np.isclose(effective_ntrial(0.0, 0.0, **self.DISC), 1)
        # Without an fdot prior every fdot of the grid is just as close, so the
        # smallest set is one frequency cell across all 100 of them
        assert np.isclose(effective_ntrial(0.0, 0.0, **self.TWO_D), 10)

    def test_frequency_only_counts_an_interval(self):
        # 50 grid steps away: the interval spans 100 of the 1000 grid cells,
        # so a tenth of the 200 blind trials
        assert np.isclose(effective_ntrial(50e-5, **self.ONE_D), 20)

    def test_no_fdot_prior_counts_a_strip(self):
        """Without an fdot prior, the cells closer to the prediction span every fdot."""
        # 10 frequency cells away: 20 of the 100 frequency columns, each of
        # them 100 cells tall, i.e. a fifth of the 1000 blind trials
        assert np.isclose(effective_ntrial(10e-5, 0.0, **self.TWO_D), 200)

    def test_a_strip_is_the_frequency_only_count(self):
        """Paying the whole fdot axis is the same as ignoring it altogether."""
        one_d = dict(f_step=1e-5, n_grid=100, ntrial_blind=1000, search_fdot=False)
        assert np.isclose(
            effective_ntrial(10e-5, 0.0, **self.TWO_D), effective_ntrial(10e-5, **one_d)
        )

    def test_an_fdot_offset_is_free_without_a_prior(self):
        """Nothing is expected of the fdot, so landing away from it costs nothing."""
        assert np.isclose(
            effective_ntrial(10e-5, 30e-10, **self.TWO_D),
            effective_ntrial(10e-5, 0.0, **self.TWO_D),
        )
        assert np.isclose(effective_ntrial(0.0, 30e-10, **self.TWO_D), 10)

    def test_fdot_search_counts_a_disc(self):
        # 10 grid steps away in frequency, right on the predicted fdot
        expected = 1000 * np.pi * 100 / 10000
        assert np.isclose(effective_ntrial(10e-5, 0.0, **self.DISC), expected)

    def test_fdot_offset_counts_too(self):
        # The same distance, but along the fdot axis
        expected = 1000 * np.pi * 100 / 10000
        assert np.isclose(effective_ntrial(0.0, 10e-10, **self.DISC), expected)

    def test_offsets_add_in_quadrature(self):
        one_axis = effective_ntrial(10e-5, 0.0, **self.DISC)
        both = effective_ntrial(10e-5, 10e-10, **self.DISC)
        assert np.isclose(both, 2 * one_axis)

    def test_an_fdot_prior_is_cheaper_near_the_prediction(self):
        """Trusting the fdot buys back the whole fdot axis, and then some."""
        strip = effective_ntrial(10e-5, 0.0, **self.TWO_D)
        disc = effective_ntrial(10e-5, 0.0, **self.DISC)
        # 2 * rho * n_fdot cells against pi * rho^2, with rho = 10 cells
        assert np.isclose(strip / disc, 2 * 10 * 100 / (np.pi * 100))

    def test_sign_does_not_matter(self):
        assert np.isclose(
            effective_ntrial(1e-4, **self.ONE_D), effective_ntrial(-1e-4, **self.ONE_D)
        )

    def test_monotonic_with_offset(self):
        ntrial = effective_ntrial(np.arange(0, 50) * 1e-5, **self.ONE_D)
        assert np.all(np.diff(ntrial) >= 0)

    def test_capped_at_the_blind_search(self):
        # Very far away: we pay exactly what a blind search would have cost
        assert np.isclose(effective_ntrial(1.0, **self.ONE_D), 200)
        assert np.isclose(effective_ntrial(1.0, 1.0, **self.TWO_D), 1000)

    def test_never_below_one(self):
        assert effective_ntrial(1e-12, **self.ONE_D) == 1.0

    def test_covering_the_whole_grid_costs_the_blind_count(self):
        """Half the grid away in a 1-D search, we have paid the full price."""
        assert np.isclose(effective_ntrial(500e-5, **self.ONE_D), 200)
        # Half of the 100 frequency columns, all of them full height
        assert np.isclose(effective_ntrial(50e-5, 0.0, **self.TWO_D), 1000)

    def test_works_on_arrays(self):
        offsets = np.array([0.0, 50e-5, 1.0])
        ntrial = effective_ntrial(offsets, **self.ONE_D)
        assert ntrial.shape == offsets.shape
        assert np.allclose(ntrial, [1, 20, 200])

    def test_missing_arguments_raise(self):
        with pytest.raises(ValueError, match="f_step"):
            effective_ntrial(1e-4, n_grid=10, ntrial_blind=10)
        with pytest.raises(ValueError, match="n_grid and ntrial_blind"):
            effective_ntrial(1e-4, f_step=1e-5)
        with pytest.raises(ValueError, match="fdot_step"):
            effective_ntrial(
                1e-4,
                f_step=1e-5,
                n_grid=10,
                n_fdot=2,
                ntrial_blind=10,
                search_fdot=True,
                fdot_prior=True,
            )
        with pytest.raises(ValueError, match="n_fdot"):
            effective_ntrial(1e-4, f_step=1e-5, n_grid=10, ntrial_blind=10, search_fdot=True)

    def test_floor_applies_near_the_prior(self):
        # On the prediction the rank costs 1 trial, the floor raises it
        assert np.isclose(effective_ntrial(0.0, ntrial_min=12, **self.ONE_D), 12)
        assert np.isclose(effective_ntrial(0.0, 0.0, ntrial_min=12, **self.TWO_D), 12)

    def test_floor_is_irrelevant_far_away(self):
        # 50 grid steps away the rank already costs 20 trials
        assert np.isclose(effective_ntrial(50e-5, ntrial_min=12, **self.ONE_D), 20)

    def test_floor_never_exceeds_the_blind_search(self):
        assert np.isclose(effective_ntrial(0.0, ntrial_min=1e6, **self.ONE_D), 200)

    def test_floor_works_on_arrays(self):
        offsets = np.array([0.0, 50e-5, 1.0])
        ntrial = effective_ntrial(offsets, ntrial_min=12, **self.ONE_D)
        assert np.allclose(ntrial, [12, 20, 200])


class TestUncertaintyNtrial:
    """Trials charged to every cell inside the uncertainty region of the prior."""

    ONE_D = TestEffectiveNtrial.ONE_D
    TWO_D = TestEffectiveNtrial.TWO_D
    DISC = TestEffectiveNtrial.DISC

    def test_no_uncertainty_is_one_trial(self):
        assert np.isclose(uncertainty_ntrial(0.0, **self.ONE_D), 1)
        assert np.isclose(uncertainty_ntrial(0.0, 0.0, **self.TWO_D), 1)

    def test_without_an_fdot_prior_the_floor_spans_every_fdot(self):
        """A perfect frequency still pays for the fdot axis: one column of cells."""
        # Half a cell either side of the prediction, all 100 fdot cells tall:
        # 100 of the 10000 cells, i.e. 10 of the 1000 blind trials
        assert np.isclose(uncertainty_ntrial(0.0, **self.TWO_D), 10)

    def test_frequency_only_counts_the_interval(self):
        # +-3 sigma = +-30 grid steps: 60 of the 1000 cells, i.e. 12 of 200 trials
        assert np.isclose(uncertainty_ntrial(10e-5, **self.ONE_D), 12)

    def test_continuous_with_the_rank_at_the_edge(self):
        """A candidate on the edge of the region costs the same either way."""
        f_err = 10e-5
        assert np.isclose(
            uncertainty_ntrial(f_err, **self.ONE_D), effective_ntrial(3 * f_err, **self.ONE_D)
        )
        # Without an fdot prior both are strips, so this holds for any f_err
        assert np.isclose(
            uncertainty_ntrial(f_err, **self.TWO_D),
            effective_ntrial(3 * f_err, 0.0, **self.TWO_D),
        )
        # With one, the region has to be circular, as before
        fdot_err = 10e-10
        assert np.isclose(
            uncertainty_ntrial(f_err, fdot_err, **self.TWO_D),
            effective_ntrial(3 * f_err, 0.0, **self.DISC),
        )

    def test_fdot_prior_counts_an_ellipse(self):
        # Semi-axes of 6 frequency cells and 12 fdot cells
        expected = 1000 * np.pi * 6 * 12 / 10000
        assert np.isclose(uncertainty_ntrial(2e-5, 4e-10, **self.TWO_D), expected)

    def test_semi_axes_are_at_least_half_a_cell(self):
        # A perfectly known fdot still spans the cell the prediction falls in
        expected = 1000 * np.pi * 30 * 0.5 / 10000
        assert np.isclose(uncertainty_ntrial(10e-5, 0.0, **self.TWO_D), expected)

    def test_a_wide_fdot_prior_is_capped_by_the_grid(self):
        """An fdot prior wider than the search is the same as having none."""
        wide = uncertainty_ntrial(10e-5, 1e-6, **self.TWO_D)
        assert np.isclose(wide, uncertainty_ntrial(10e-5, **self.TWO_D))

    def test_nsigma_scales_the_region(self):
        one = uncertainty_ntrial(10e-5, nsigma=1, **self.ONE_D)
        three = uncertainty_ntrial(10e-5, nsigma=3, **self.ONE_D)
        assert np.isclose(three, 3 * one)

    def test_capped_at_the_blind_search(self):
        assert np.isclose(uncertainty_ntrial(1.0, **self.ONE_D), 200)
        assert np.isclose(uncertainty_ntrial(1.0, 1.0, **self.TWO_D), 1000)

    def test_missing_arguments_raise(self):
        with pytest.raises(ValueError, match="f_step"):
            uncertainty_ntrial(1e-4, n_grid=10, ntrial_blind=10, search_fdot=False)
        with pytest.raises(ValueError, match="n_grid and ntrial_blind"):
            uncertainty_ntrial(1e-4, f_step=1e-5, search_fdot=False)
        with pytest.raises(ValueError, match="fdot_step"):
            uncertainty_ntrial(
                1e-4, 1e-10, f_step=1e-5, n_grid=10, ntrial_blind=10, n_fdot=2, search_fdot=True
            )
        with pytest.raises(ValueError, match="n_fdot"):
            uncertainty_ntrial(1e-4, f_step=1e-5, n_grid=10, ntrial_blind=10, search_fdot=True)


class TestQffaCalibratedNtrial:
    """The Monte Carlo calibration of the trials of ``HENzsearch --fast``."""

    def test_tabulated_frequency_search(self):
        ntrial = qffa_calibrated_ntrial(1000, nharm=2, oversample=4, search_fdot=False)
        assert np.isclose(ntrial, 4700)

    def test_tabulated_fdot_search(self):
        ntrial = qffa_calibrated_ntrial(1000, nharm=2, oversample=4, search_fdot=True)
        assert np.isclose(ntrial, 11000)

    def test_frequency_and_fdot_tables_are_different(self):
        kw = dict(nharm=1, oversample=2)
        assert not np.isclose(
            qffa_calibrated_ntrial(1000, search_fdot=False, **kw),
            qffa_calibrated_ntrial(1000, search_fdot=True, **kw),
        )

    @pytest.mark.parametrize("search_fdot", [False, True])
    def test_between_oversamples_uses_the_next_larger(self, search_fdot):
        kw = dict(nharm=2, search_fdot=search_fdot)
        assert np.isclose(
            qffa_calibrated_ntrial(1000, oversample=3, **kw),
            qffa_calibrated_ntrial(1000, oversample=4, **kw),
        )

    @pytest.mark.parametrize("search_fdot", [False, True])
    def test_between_harmonics_uses_the_next_larger(self, search_fdot):
        kw = dict(oversample=4, search_fdot=search_fdot)
        assert np.isclose(
            qffa_calibrated_ntrial(1000, nharm=3, **kw),
            qffa_calibrated_ntrial(1000, nharm=4, **kw),
        )

    def test_oversample_below_one_uses_the_first_column(self):
        kw = dict(nharm=2, search_fdot=False)
        assert np.isclose(
            qffa_calibrated_ntrial(1000, oversample=0.5, **kw),
            qffa_calibrated_ntrial(1000, oversample=1, **kw),
        )

    @pytest.mark.parametrize(
        "kw, largest",
        [
            (dict(nharm=2, oversample=16, search_fdot=False), dict(nharm=2, oversample=8)),
            (dict(nharm=2, oversample=8, search_fdot=True), dict(nharm=2, oversample=4)),
            (dict(nharm=8, oversample=4, search_fdot=False), dict(nharm=4, oversample=4)),
        ],
    )
    def test_beyond_the_table_warns_and_uses_the_largest(self, kw, largest):
        with pytest.warns(UserWarning, match="not covered by the calibration"):
            ntrial = qffa_calibrated_ntrial(1000, **kw)
        expected = qffa_calibrated_ntrial(1000, search_fdot=kw["search_fdot"], **largest)
        assert np.isclose(ntrial, expected)

    @pytest.mark.parametrize("search_fdot", [False, True])
    def test_monotonic_in_harmonics_and_oversample(self, search_fdot):
        oversamples = (1, 2, 4, 8) if not search_fdot else (1, 2, 4)
        table = np.array(
            [
                [
                    qffa_calibrated_ntrial(1000, nharm=n, oversample=o, search_fdot=search_fdot)
                    for o in oversamples
                ]
                for n in (1, 2, 4)
            ]
        )
        assert np.all(np.diff(table, axis=0) >= 0)
        assert np.all(np.diff(table, axis=1) >= 0)

    def test_never_below_one(self):
        assert qffa_calibrated_ntrial(1, nharm=1, oversample=1, search_fdot=True) >= 1


class TestInterbinStatistics:
    """Probability of the powers of an interbinned, accelerated search."""

    T = 1000.0

    @staticmethod
    def _half_bin_powers(z, n=2**19, seed=42):
        """Interbinned powers of pure noise, after correcting for acceleration z."""
        from stingray.pulse.accelsearch import convolve, interbin_fft

        rng = np.random.default_rng(seed)
        # Leahy-normalized white noise: its powers are chi^2 with 2 d.o.f.
        spectrum = rng.normal(size=n) + 1j * rng.normal(size=n)
        (response,) = create_responses([z])
        if np.size(response) > 1:
            spectrum = convolve(spectrum, response)
        # Stay away from the edges of the convolution
        spectrum = spectrum[2000:-2000]
        _, interbinned = interbin_fft(np.arange(spectrum.size), spectrum)
        powers = (interbinned * interbinned.conj()).real
        return powers[1::2]

    def test_no_acceleration_is_pi_squared_over_eight(self):
        assert np.isclose(interbin_stretch(0.0), np.pi**2 / 8)

    def test_works_on_arrays(self):
        stretch = interbin_stretch(np.array([0.0, 5.0, 100.0]))
        assert stretch.shape == (3,)
        assert np.isclose(stretch[0], np.pi**2 / 8)
        # Neighbouring bins are correlated after the acceleration correction
        assert not np.isclose(stretch[1], np.pi**2 / 8)

    @pytest.mark.parametrize("z", [0, 0.25, 0.5, 1, 5, 10, 100])
    def test_half_bin_probabilities_are_calibrated(self, z):
        from scipy import stats

        powers = self._half_bin_powers(z)
        p = np.exp(-powers / (2 * interbin_stretch(z)))
        # Neighbouring powers are correlated: test the uniformity of distant ones
        assert stats.kstest(p[::256], "uniform").pvalue > 1e-3
        # ...and the tail, where detections live, on all of them
        assert 0.007 < np.mean(p < 0.01) < 0.013

    def test_regular_bins_follow_chi_squared(self):
        power = np.array([10.0, 20.0])
        freq = np.array([100.0, 101.0]) / self.T
        p = accel_single_trial_probability(power, freq, 5 / self.T**2, self.T, interbin=True)
        assert np.allclose(p, np.exp(-power / 2))

    def test_half_bins_are_stretched(self):
        freq = np.array([100.5, 100.5]) / self.T
        fdot = np.array([0.0, 5.0]) / self.T**2
        p = accel_single_trial_probability(20.0, freq, fdot, self.T, interbin=True)
        expected = np.exp(-20 / (2 * interbin_stretch(np.array([0.0, 5.0]))))
        assert np.allclose(p, expected)

    def test_without_interbin_every_bin_follows_chi_squared(self):
        freq = np.array([100.0, 100.5]) / self.T
        p = accel_single_trial_probability(20.0, freq, 5 / self.T**2, self.T, interbin=False)
        assert np.allclose(p, np.exp(-10))


class TestAccelCalibratedNtrial:
    """The Monte Carlo calibration of the trials of ``HENaccelsearch``."""

    def test_plain_fft_is_one_trial_per_bin(self):
        assert np.isclose(accel_calibrated_ntrial(1000, zmax=0, delta_z=1, interbin=False), 1000)

    def test_plain_fft_with_interbin(self):
        assert np.isclose(accel_calibrated_ntrial(1000, zmax=0, delta_z=1, interbin=True), 2100)

    @pytest.mark.parametrize(
        "delta_z, interbin, per_cell",
        [(1, False, 0.9), (1, True, 1.1), (0.5, False, 0.7), (0.5, True, 0.9)],
    )
    def test_tabulated_steps(self, delta_z, interbin, per_cell):
        n_z = zvalues(10, delta_z).size
        ntrial = accel_calibrated_ntrial(1000, zmax=10, delta_z=delta_z, interbin=interbin)
        assert np.isclose(ntrial, 1000 * n_z * per_cell)

    def test_linear_between_tabulated_steps(self):
        n_z = zvalues(10, 0.75).size
        ntrial = accel_calibrated_ntrial(1000, zmax=10, delta_z=0.75, interbin=False)
        assert np.isclose(ntrial, 1000 * n_z * 0.8)

    def test_finer_steps_use_the_finest_calibration(self):
        # Finer steps are more correlated: this overestimates the trials
        n_z = zvalues(10, 0.25).size
        ntrial = accel_calibrated_ntrial(1000, zmax=10, delta_z=0.25, interbin=True)
        assert np.isclose(ntrial, 1000 * n_z * 0.9)

    @pytest.mark.parametrize("interbin, per_cell", [(False, 1.0), (True, 2.1)])
    def test_coarser_steps_count_rows_as_independent(self, interbin, per_cell):
        n_z = zvalues(10, 2).size
        ntrial = accel_calibrated_ntrial(1000, zmax=10, delta_z=2, interbin=interbin)
        assert np.isclose(ntrial, 1000 * n_z * per_cell)

    def test_no_warning_outside_the_simulated_steps(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            accel_calibrated_ntrial(1000, zmax=10, delta_z=0.1, interbin=False)
            accel_calibrated_ntrial(1000, zmax=10, delta_z=3, interbin=True)

    def test_never_below_one(self):
        assert accel_calibrated_ntrial(1, zmax=1, delta_z=0.5, interbin=False) >= 1

    @pytest.mark.parametrize("zmax, delta_z", [(0, 1), (3, 1), (3, 0.5), (2, 0.75)])
    def test_counts_the_rows_stingray_searches(self, monkeypatch, zmax, delta_z):
        """The trials are charged for the same z rows that ``accelsearch`` really searches."""
        from stingray.pulse import accelsearch as accel

        rows = []
        create_responses = accel.create_responses
        monkeypatch.setattr(
            accel, "create_responses", lambda z: rows.extend(z) or create_responses(z)
        )
        times = np.arange(0, 32, 0.125)
        accel.accelsearch(
            times, np.ones_like(times), fmin=1, fmax=2, zmax=zmax, delta_z=delta_z, nproc=1
        )
        independent = accel_calibrated_ntrial(1000, zmax=0, delta_z=1, interbin=False)
        coarse = accel_calibrated_ntrial(1000, zmax=zmax, delta_z=delta_z, interbin=False)
        per_row = 1 if zmax == 0 else np.interp(delta_z, [0.5, 1], [0.7, 0.9])
        assert np.isclose(coarse, independent * len(rows) * per_row)


class TestBestCandidateNtrial:
    """The price of picking the most significant of the corrected candidates."""

    def test_no_charge_when_the_floor_covers_the_search(self):
        n_eff = np.array([100.0, 1000.0])
        ntrial = best_candidate_ntrial(n_eff, ntrial_min=1000, ntrial_blind=1000)
        assert np.allclose(ntrial, n_eff)

    def test_logarithmic_factor(self):
        ntrial = best_candidate_ntrial(1.0, ntrial_min=1, ntrial_blind=1e4)
        assert np.isclose(ntrial, 1 + np.log(1e4))

    def test_the_floor_reduces_the_factor(self):
        ntrial = best_candidate_ntrial(10.0, ntrial_min=10, ntrial_blind=1e4)
        assert np.isclose(ntrial, 10 * (1 + np.log(1e3)))

    def test_never_more_than_blind(self):
        assert np.isclose(best_candidate_ntrial(5000.0, ntrial_min=1, ntrial_blind=1e4), 1e4)

    def test_never_less_than_the_corrected_candidate(self):
        n_eff = np.logspace(0, 4, 20)
        ntrial = best_candidate_ntrial(n_eff, ntrial_min=1, ntrial_blind=1e4)
        assert np.all(ntrial >= n_eff)

    def test_scalar_in_scalar_out(self):
        assert isinstance(best_candidate_ntrial(3.0, ntrial_min=1, ntrial_blind=100), float)


class TestPriorCorrectedPValue:
    def test_single_trial_is_unchanged(self):
        assert np.isclose(prior_corrected_p_value(0.01, 1), 0.01)

    def test_union_bound_for_small_probabilities(self):
        assert np.isclose(prior_corrected_p_value(1e-8, 100), 1e-6, rtol=1e-4)

    def test_bounded_by_one(self):
        assert prior_corrected_p_value(0.5, 1e6) <= 1

    def test_monotonic_in_ntrial(self):
        ntrial = np.arange(1, 100)
        p = prior_corrected_p_value(1e-4, ntrial)
        assert np.all(np.diff(p) >= 0)

    def test_accurate_for_tiny_probabilities(self):
        """The naive 1 - (1 - p)**n would lose all precision here."""
        p = prior_corrected_p_value(1e-17, 10)
        assert np.isclose(p, 1e-16, rtol=1e-6)

    def test_fractional_ntrial_interpolates(self):
        low = prior_corrected_p_value(1e-4, 2)
        mid = prior_corrected_p_value(1e-4, 2.5)
        high = prior_corrected_p_value(1e-4, 3)
        assert low < mid < high


@pytest.mark.skipif("not HAS_PINT")
class TestEphemerisFromParfile:
    def test_read_uncertainties(self, tmp_path):
        parfile = tmp_path / "errors.par"
        with open(parfile, "w") as fobj:
            print("PSR              TEST", file=fobj)
            print("F0               0.728 1 2e-9", file=fobj)
            print("F1               -4.45e-11 1 3e-18", file=fobj)
            print("PEPOCH           56682", file=fobj)
            print("EPHEM            DE421", file=fobj)
            print("UNITS            TDB", file=fobj)

        freq, fdot, fddot, pepoch, errors = ephemeris_from_parfile(parfile, return_errors=True)
        assert np.isclose(freq, 0.728)
        assert np.isclose(pepoch, 56682)
        f_err, fdot_err, fddot_err = errors
        assert np.isclose(f_err, 2e-9)
        assert np.isclose(fdot_err, 3e-18)
        # F2 is not in the file, so it has no uncertainty either
        assert fddot_err == 0

    def test_read_back(self, tmp_path):
        parfile = tmp_path / "test.par"
        parfile.write_text(
            "PSR              TEST\n"
            "F0               0.728\n"
            "F1               -4.45e-11\n"
            "PEPOCH           56682\n"
            "EPHEM            DE421\n"
            "UNITS            TDB\n"
        )
        freq, fdot, fddot, pepoch = ephemeris_from_parfile(str(parfile))
        assert np.isclose(freq, 0.728)
        assert np.isclose(fdot, -4.45e-11)
        assert np.isclose(fddot, 0)
        assert np.isclose(pepoch, 56682)


class TestCalibration:
    """The correction must not produce more false alarms than it promises.

    A fast version of the Monte Carlo used to validate the formula: search
    pure noise, put the prior at the centre of the band (independently of the
    data, as the method requires), and check that the corrected p-value of the
    best candidate inside a window is distributed as advertised.
    """

    T = 200.0
    N_EVENTS = 200
    FMIN, FMAX = 9.0, 9.2
    OVERSAMPLE = 16
    NHARM = 2
    N_REAL = 400
    # The window covers a fifth of the band, centred on the prior
    WINDOW_FRACTION = 0.2

    @classmethod
    def setup_class(cls):
        from stingray.pulse.search import z_n_search
        from stingray.stats import z2_n_probability

        f_step = 1 / cls.T / cls.OVERSAMPLE
        freqs = np.arange(cls.FMIN, cls.FMAX, f_step)
        f_mid = (cls.FMIN + cls.FMAX) / 2
        half_width = (cls.FMAX - cls.FMIN) * cls.WINDOW_FRACTION / 2
        inside = np.abs(freqs - f_mid) <= half_width

        rng = np.random.default_rng(20250912)
        p_blind = np.zeros(cls.N_REAL)
        p_window = np.zeros(cls.N_REAL)
        for i in range(cls.N_REAL):
            times = np.sort(rng.uniform(0, cls.T, cls.N_EVENTS))
            _, stats = z_n_search(times, freqs, nbin=32, nharm=cls.NHARM)
            p_single = z2_n_probability(stats, n=cls.NHARM)
            p_blind[i] = p_single.min()
            p_window[i] = p_single[inside].min()

        cls.p_blind = p_blind
        cls.p_window = p_window
        cls.f_step = f_step
        cls.n_grid = freqs.size
        cls.half_width = half_width

    @staticmethod
    def _trials_from_median(p):
        """Trial count implied by the median of a set of best p-values."""
        return np.log(0.5) / np.log1p(-np.median(p))

    def test_blind_trials_exceed_naive_counting(self):
        """A sanity check on the simulation, and on why we take a ratio.

        The independent trial count of a folding search is several times
        larger than the band width divided by 1/T, which is exactly why
        ``effective_ntrial`` works with ratios instead of resolutions.
        """
        naive = (self.FMAX - self.FMIN) * self.T
        assert self._trials_from_median(self.p_blind) > 2 * naive

    def test_corrected_p_value_is_calibrated(self):
        ntrial_blind = self._trials_from_median(self.p_blind)
        n_eff = effective_ntrial(
            self.half_width,
            f_step=self.f_step,
            n_grid=self.n_grid,
            ntrial_blind=ntrial_blind,
            search_fdot=False,
        )
        # The window is a fifth of the band, so it should cost a fifth of the
        # trials
        assert np.isclose(n_eff / ntrial_blind, self.WINDOW_FRACTION, rtol=1e-6)

        p_corr = prior_corrected_p_value(self.p_window, n_eff)
        for alpha in (0.5, 0.2):
            rate = np.mean(p_corr < alpha) / alpha
            # Generous bounds: this must catch a wrong formula, not police
            # Monte Carlo noise
            assert 0.6 < rate < 1.5, f"false alarm rate {rate:.2f} at alpha={alpha}"

    def test_targeted_search_beats_the_blind_one(self):
        """The whole point: the same peak is more significant with a prior."""
        ntrial_blind = self._trials_from_median(self.p_blind)
        n_eff = effective_ntrial(
            self.half_width,
            f_step=self.f_step,
            n_grid=self.n_grid,
            ntrial_blind=ntrial_blind,
            search_fdot=False,
        )
        assert n_eff < ntrial_blind
        blind = prior_corrected_p_value(self.p_window, ntrial_blind)
        targeted = prior_corrected_p_value(self.p_window, n_eff)
        assert np.all(targeted <= blind)


class TestTargetedZSearch:
    """End-to-end: HENzsearch given a previously known spin solution."""

    T = 1000.0
    MJDREF = 56000
    FTRUE = 9.37
    # A solution measured 1000 days earlier, spinning down steadily
    KNOWN_PEPOCH = 55000
    KNOWN_FDOT = -1e-9

    @classmethod
    def setup_class(cls):
        from stingray.events import EventList

        from hendrics.io import HEN_FILE_EXTENSION, save_events

        cls.datadir = tempfile.mkdtemp()
        cls.cwd = os.getcwd()
        os.chdir(cls.datadir)

        rng = np.random.default_rng(5)
        n = 40000
        times = np.sort(rng.uniform(0, cls.T, n))
        # A weak sinusoidal pulsation on a bright constant background: too
        # weak to stand out in a blind search over the whole band, strong
        # enough to be detected even after paying for picking the best
        # candidate of the targeted search
        keep = rng.uniform(0, 1, n) < 0.5 * (1 + 0.055 * np.cos(2 * np.pi * cls.FTRUE * times))
        events = EventList(time=times[keep], gti=np.array([[0, cls.T]]), mjdref=cls.MJDREF)
        events.instr = "test"
        cls.fname = "ev" + HEN_FILE_EXTENSION
        save_events(events, cls.fname)

        # The search refers everything to the middle of the observation
        pepoch_search = cls.MJDREF + (cls.T / 2) / 86400
        dt = (pepoch_search - cls.KNOWN_PEPOCH) * 86400
        cls.known_freq = cls.FTRUE - cls.KNOWN_FDOT * dt

        cls.common = [
            cls.fname,
            "-f",
            "9.0",
            "-F",
            "10.0",
            "-n",
            "16",
            "--fast",
            "--oversample",
            "4",
            "-N",
            "2",
        ]

    @classmethod
    def teardown_class(cls):
        os.chdir(cls.cwd)
        shutil.rmtree(cls.datadir, ignore_errors=True)

    @staticmethod
    def _candidates(outfiles):
        from hendrics.efsearch import analyze_qffa_results

        _, table = analyze_qffa_results(outfiles[0])
        return table

    def test_blind_search_misses_the_signal(self):
        """The reference point: without a prior this pulsation is not found."""
        from hendrics.efsearch import main_zsearch

        table = self._candidates(main_zsearch(self.common))
        # Every candidate is an upper limit, i.e. nothing was detected
        assert np.all(np.isnan(table["pulse_amp"]))

    def test_every_search_reports_all_significances(self):
        """Single-trial, naive and calibrated probabilities, with or without a prior."""
        from hendrics.efsearch import main_zsearch

        table = self._candidates(main_zsearch(self.common))
        for name in ("p_1trial", "p_ntrial", "p_ntrial_adj"):
            assert name in table.colnames
        assert np.all(table["p_ntrial"] >= table["p_1trial"])
        assert np.all(table["p_ntrial_adj"] >= table["p_ntrial"])

        # The calibrated count multiplies the naive one, for a Z^2_2 search of
        # frequency and fdot with 4 points per resolution element
        meta = table.meta
        assert np.isclose(
            meta["ntrial"],
            qffa_calibrated_ntrial(meta["ntrial_naive"], nharm=2, oversample=4, search_fdot=True),
        )
        assert np.allclose(
            table["p_ntrial_adj"], prior_corrected_p_value(table["p_1trial"], meta["ntrial"])
        )

    def _targeted(self, *extra):
        """Run the targeted search, and return its periodogram and candidates."""
        from hendrics.efsearch import main_zsearch
        from hendrics.io import load_folding

        outfiles = main_zsearch(
            self.common
            + [
                "--known-freq",
                str(self.known_freq),
                "--known-fdot",
                str(self.KNOWN_FDOT),
                "--known-pepoch",
                str(self.KNOWN_PEPOCH),
            ]
            + list(extra)
        )
        return load_folding(outfiles[0]), self._candidates(outfiles)

    def test_targeted_search_finds_it(self):
        """The same data, with the ephemeris extrapolated from 1000 days back."""
        ef, table = self._targeted()
        assert "p_value" in table.colnames

        detected = table[~np.isnan(table["pulse_amp"])]
        assert len(detected) > 0, "the targeted search should detect the pulsation"

        best = detected[np.argmin(detected["p_value"])]
        # It is the real signal, sitting essentially on the prediction
        assert np.isclose(best["f"], self.FTRUE, atol=1e-3)
        assert np.abs(best["f_offset"]) < 1e-3
        # On the predicted frequency, but the secular fdot predicts nothing
        # about the fdot of this observation: the charge is one frequency cell
        # across the whole fdot axis
        n_f = ef.stat.shape[-1]
        assert np.isclose(best["ntrial_eff"], table.meta["ntrial"] / n_f)
        # Still a thousand times cheaper than the blind search
        assert best["ntrial_eff"] < table.meta["ntrial"] / 1000
        assert best["p_value"] < 1e-3
        # Picking the best candidate has a price, but a small one here
        assert np.all(table["p_value_best"] >= table["p_value"])
        assert best["p_value_best"] < 1e-3

    def test_the_fdot_of_a_candidate_costs_nothing(self):
        """Landing far from the secular fdot is not held against a candidate."""
        _, table = self._targeted()
        targeted = table[np.isfinite(table["ntrial_eff"])]
        # The reported candidates sit at very different fdots, and pairs at the
        # same frequency are charged exactly the same
        assert len(np.unique(targeted["fdot"])) > 1
        for f in np.unique(targeted["f"]):
            same_f = targeted[targeted["f"] == f]
            assert np.allclose(same_f["ntrial_eff"], same_f["ntrial_eff"][0])

    def test_a_local_fdot_prior_buys_back_the_fdot_axis(self):
        """Declaring that the fdot is predictable makes the prediction cheaper."""
        _, table = self._targeted()
        _, with_prior = self._targeted("--local-fdot-err", "1e-6")
        best = table[np.argmin(table["p_value"])]
        best_prior = with_prior[np.argmin(with_prior["p_value"])]
        assert np.isclose(best_prior["f"], best["f"])
        assert best_prior["ntrial_eff"] < best["ntrial_eff"]

    def test_targeted_search_with_fdot_fixed(self):
        """With fdot fixed the grid is one-dimensional, and its peak index must be a scalar.

        ``float()`` of a one-element array is a ``TypeError`` from NumPy 2.4 on, so a
        peak index left as an array breaks every fixed-fdot targeted search.
        """
        from hendrics.efsearch import main_zsearch

        table = self._candidates(
            main_zsearch(
                self.common
                + [
                    "--fdotmin",
                    "0",
                    "--fdotmax",
                    "0",
                    "--known-freq",
                    str(self.known_freq),
                    "--known-fdot",
                    str(self.KNOWN_FDOT),
                    "--known-pepoch",
                    str(self.KNOWN_PEPOCH),
                ]
            )
        )
        # One number per candidate, not a one-element array
        assert table["f_idx"].dtype.kind == "i"
        assert table["f_idx"].ndim == 1
        assert np.all(table["fdot"] == 0)

        best = table[np.argmin(table["p_value_best"])]
        assert np.isclose(best["f"], self.FTRUE, atol=1e-3)
        assert best["p_value_best"] < 1e-3

    def test_a_wrong_prior_does_not_invent_a_detection(self):
        """A prior far from the truth must not manufacture significance."""
        from hendrics.efsearch import main_zsearch

        table = self._candidates(
            main_zsearch(self.common + ["--known-freq", "9.8", "--known-pepoch", str(self.MJDREF)])
        )
        # Whatever it picks, the offset is paid for in trials
        assert np.all(table["ntrial_eff"] >= 1)
        for row in table:
            if np.abs(row["f_offset"]) > 0.1:
                assert row["ntrial_eff"] > 100

    def test_pepoch_is_required(self):
        from hendrics.efsearch import main_zsearch

        with pytest.raises(ValueError, match="known-pepoch"):
            main_zsearch(self.common + ["--known-freq", str(self.known_freq)])

    @pytest.mark.skipif("not HAS_PINT")
    def test_par_file_gives_the_same_answer(self):
        from hendrics.efsearch import main_zsearch

        parfile = "known.par"
        with open(parfile, "w") as fobj:
            print("PSR              TEST", file=fobj)
            print(f"F0               {self.known_freq}", file=fobj)
            print(f"F1               {self.KNOWN_FDOT}", file=fobj)
            print(f"PEPOCH           {self.KNOWN_PEPOCH}", file=fobj)
            print("EPHEM            DE421", file=fobj)
            print("UNITS            TDB", file=fobj)

        table = self._candidates(main_zsearch(self.common + ["--known-par", parfile]))
        detected = table[~np.isnan(table["pulse_amp"])]
        assert len(detected) > 0
        best = detected[np.argmin(detected["p_value"])]
        assert np.isclose(best["f"], self.FTRUE, atol=1e-3)

    def test_uncertainty_sets_a_floor_on_the_trials(self):
        """With an uncertain solution, the on-prior candidate pays for the region."""
        from hendrics.efsearch import main_zsearch
        from hendrics.io import load_folding

        f_err = 1e-2
        outfiles = main_zsearch(
            self.common
            + [
                "--known-freq",
                str(self.known_freq),
                "--known-fdot",
                str(self.KNOWN_FDOT),
                "--known-pepoch",
                str(self.KNOWN_PEPOCH),
                "--known-freq-err",
                str(f_err),
            ]
        )
        ef = load_folding(outfiles[0])
        # With no fdot uncertainty, the frequency one is not changed by the
        # extrapolation
        assert np.isclose(ef.known_freq_err, f_err)
        assert ef.known_fdot_err == 0

        expected = uncertainty_ntrial(
            f_err,
            f_step=np.median(np.diff(ef.freq[0, :])),
            n_grid=ef.stat.size,
            n_fdot=ef.stat.shape[0],
            # The calibrated count of the blind search over the same plane
            ntrial_blind=qffa_calibrated_ntrial(
                int(ef.stat.size / ef.oversample**2),
                nharm=2,
                oversample=ef.oversample,
                search_fdot=True,
            ),
            search_fdot=True,
        )
        # A meaningful floor, not the single trial of a precise prior
        assert expected > 5

        table = self._candidates(outfiles)
        assert np.all(table["ntrial_eff"] >= expected * (1 - 1e-6))
        # Paying for the whole region may well push this weak signal below the
        # detection threshold: that is the point. It is still the most
        # significant candidate, though.
        best = table[np.argmin(table["p_value"])]
        assert np.isclose(best["f"], self.FTRUE, atol=1e-3)
        # Sitting on the prediction, it pays exactly for the uncertainty region
        assert np.isclose(best["ntrial_eff"], expected)


class TestKnownEphemerisAt:
    """The known solution, and its uncertainty, at the epoch of the search."""

    TEN_DAYS = 864000.0

    @staticmethod
    def _args(**kwargs):
        from argparse import Namespace

        defaults = dict(
            known_par=None,
            known_freq=None,
            known_fdot=0.0,
            known_fddot=0.0,
            known_pepoch=None,
            known_freq_err=None,
            known_fdot_err=None,
            local_fdot_err=None,
        )
        defaults.update(kwargs)
        return Namespace(**defaults)

    @staticmethod
    def _write_par(path):
        with open(path, "w") as fobj:
            print("PSR              TEST", file=fobj)
            print("F0               1.0 1 2e-9", file=fobj)
            print("F1               -1e-12 1 3e-18", file=fobj)
            print("PEPOCH           50000", file=fobj)
            print("EPHEM            DE421", file=fobj)
            print("UNITS            TDB", file=fobj)
        return str(path)

    def test_blind_search(self):
        from hendrics.efsearch import _known_ephemeris_at

        freq, fdot, f_err, fdot_err, local_fdot_err = _known_ephemeris_at(self._args(), 50000)
        assert np.isnan(freq)
        assert np.isnan(fdot)
        assert f_err == 0
        assert fdot_err == 0
        assert local_fdot_err is None

    def test_no_uncertainty_given(self):
        from hendrics.efsearch import _known_ephemeris_at

        args = self._args(known_freq=1.0, known_pepoch=50000)
        _, _, f_err, fdot_err, local_fdot_err = _known_ephemeris_at(args, 50010)
        assert f_err == 0
        assert fdot_err == 0
        # Nothing is expected of the fdot of this observation
        assert local_fdot_err is None

    def test_command_line_errors_are_propagated(self):
        from hendrics.efsearch import _known_ephemeris_at

        args = self._args(
            known_freq=1.0, known_pepoch=50000, known_freq_err=1e-6, known_fdot_err=1e-12
        )
        _, _, f_err, fdot_err, local_fdot_err = _known_ephemeris_at(args, 50010)
        assert np.isclose(f_err, np.hypot(1e-6, 1e-12 * self.TEN_DAYS))
        assert np.isclose(fdot_err, 1e-12)
        # The secular fdot error widens the frequency prior, and nothing else
        assert local_fdot_err is None

    @pytest.mark.skipif("not HAS_PINT")
    def test_par_file_errors_are_used(self, tmp_path):
        from hendrics.efsearch import _known_ephemeris_at

        args = self._args(known_par=self._write_par(tmp_path / "err.par"))
        _, _, f_err, fdot_err, _ = _known_ephemeris_at(args, 50010)
        assert np.isclose(f_err, np.hypot(2e-9, 3e-18 * self.TEN_DAYS))
        assert np.isclose(fdot_err, 3e-18)

    @pytest.mark.skipif("not HAS_PINT")
    def test_command_line_overrides_the_par_file(self, tmp_path):
        """Formal timing errors are often too optimistic: let the user widen them."""
        from hendrics.efsearch import _known_ephemeris_at

        args = self._args(known_par=self._write_par(tmp_path / "err.par"), known_freq_err=1e-3)
        _, _, f_err, fdot_err, _ = _known_ephemeris_at(args, 50010)
        # The frequency error is replaced, the fdot one still comes from the file
        assert np.isclose(f_err, np.hypot(1e-3, 3e-18 * self.TEN_DAYS))
        assert np.isclose(fdot_err, 3e-18)


class TestTargetedAccelSearch:
    """End-to-end: HENaccelsearch given a previously known spin solution."""

    T = 1000.0
    MJDREF = 56000
    FTRUE = 9.37
    KNOWN_PEPOCH = 55000
    KNOWN_FDOT = -1e-9

    @classmethod
    def setup_class(cls):
        from stingray.events import EventList

        from hendrics.io import HEN_FILE_EXTENSION, save_events

        cls.datadir = tempfile.mkdtemp()
        cls.cwd = os.getcwd()
        os.chdir(cls.datadir)

        rng = np.random.default_rng(7)
        n = 60000
        times = np.sort(rng.uniform(0, cls.T, n))
        keep = rng.uniform(0, 1, n) < 0.5 * (1 + 0.06 * np.cos(2 * np.pi * cls.FTRUE * times))
        events = EventList(time=times[keep], gti=np.array([[0, cls.T]]), mjdref=cls.MJDREF)
        events.instr = "test"
        cls.fname = "ev" + HEN_FILE_EXTENSION
        save_events(events, cls.fname)

        # ``accelsearch`` refers its candidates to the start of the observation
        dt = (cls.MJDREF - cls.KNOWN_PEPOCH) * 86400
        cls.known_freq = cls.FTRUE - cls.KNOWN_FDOT * dt
        cls.prior_args = [
            "--known-freq",
            str(cls.known_freq),
            "--known-fdot",
            str(cls.KNOWN_FDOT),
            "--known-pepoch",
            str(cls.KNOWN_PEPOCH),
        ]

    @classmethod
    def teardown_class(cls):
        os.chdir(cls.cwd)
        shutil.rmtree(cls.datadir, ignore_errors=True)

    def _run(self, outfile, band=("9.3", "9.45"), extra=()):
        from astropy.table import Table
        from hendrics.efsearch import main_accelsearch

        out = main_accelsearch(
            [
                self.fname,
                "--fmin",
                band[0],
                "--fmax",
                band[1],
                "--zmax",
                "10",
                "--outfile",
                outfile,
            ]
            + list(extra)
        )
        return Table.read(out, format="ascii")

    @staticmethod
    def _floor(table, f_err=0.0, interbin=False, **kwargs):
        """Trials charged to a candidate sitting on the predicted frequency."""
        length = table["length"][0]
        # stingray reports the number of frequency bins it searched
        n_freq = int(table["ntrial"][0])
        # --zmax 10, default --delta-z 1
        n_z = zvalues(10, 1).size
        n_f_cells = 2 * n_freq - 1 if interbin else n_freq
        return uncertainty_ntrial(
            f_err,
            f_step=1 / length / (2 if interbin else 1),
            fdot_step=1 / length**2,
            n_grid=n_f_cells * n_z,
            n_fdot=n_z,
            ntrial_blind=accel_calibrated_ntrial(n_freq, zmax=10, delta_z=1, interbin=interbin),
            search_fdot=True,
            **kwargs,
        )

    def test_targeted_search_reports_the_correction(self):
        table = self._run("targeted.csv", extra=self.prior_args)
        for name in ("f_offset", "fdot_offset", "ntrial_eff", "p_value", "p_value_best"):
            assert name in table.colnames

        best = table[np.argmin(table["p_value"])]
        assert np.isclose(best["frequency"], self.FTRUE, atol=2e-3)
        # It lands on the predicted frequency, but the secular fdot says
        # nothing about the fdot of this observation: it pays the whole fdot
        # axis of that frequency bin
        assert np.isclose(best["ntrial_eff"], self._floor(table))
        assert best["p_value"] < 1e-6
        # Picking the best candidate has a price, and sets the order
        assert np.all(table["p_value_best"] >= table["p_value"])
        assert best["p_value_best"] < 1e-6
        assert np.all(np.diff(table["p_value_best"]) >= 0)

    def test_only_surviving_candidates_are_written(self):
        """The corrected p-value is applied before the file is written."""
        table = self._run("filtered.csv", extra=self.prior_args)
        assert len(table) > 0
        assert np.all(table["p_value"] < 0.068)
        # Everything far from the prior has been charged for the distance
        far = table[np.abs(table["f_offset"]) > 0.02]
        assert np.all(far["ntrial_eff"] > 1)

    def test_blind_search_reports_calibrated_significances(self):
        """Without a prior: all the significances, but no prior correction."""
        table = self._run("blind.csv")
        assert len(table) > 0
        assert "p_value" not in table.colnames
        assert "ntrial_eff" not in table.colnames
        for name in ("p_1trial", "p_ntrial", "p_ntrial_adj"):
            assert name in table.colnames

        # --zmax 10, default --delta-z 1
        n_freq = int(table["ntrial"][0])
        ntrial = accel_calibrated_ntrial(n_freq, zmax=10, delta_z=1, interbin=False)
        assert ntrial > n_freq
        assert np.allclose(table["p_ntrial"], prior_corrected_p_value(table["p_1trial"], n_freq))
        assert np.allclose(
            table["p_ntrial_adj"], prior_corrected_p_value(table["p_1trial"], ntrial)
        )
        # Only candidates below the threshold, with the calibrated trials
        assert np.all(table["p_ntrial_adj"] < 0.068)

    def test_wide_band_warns_that_it_buys_little(self):
        with pytest.warns(UserWarning, match="too wide for the known ephemeris"):
            self._run("wide.csv", band=("1.0", "50.0"), extra=self.prior_args)

    def test_targeted_interbin_search(self):
        table = self._run("targeted_interbin.csv", extra=self.prior_args + ["--interbin"])
        best = table[np.argmin(table["p_value"])]
        assert np.isclose(best["frequency"], self.FTRUE, atol=2e-3)
        assert np.isclose(best["ntrial_eff"], self._floor(table, interbin=True))
        assert best["p_value"] < 1e-6

        # The in-between bins pay for their wider noise distribution
        r = table["frequency"] * table["length"][0]
        half_bin = np.abs(r - np.floor(r) - 0.5) < 0.25
        assert np.any(half_bin)
        assert np.all(table["p_1trial"][half_bin] > np.exp(-table["power"][half_bin] / 2))

    def test_uncertainty_sets_a_floor_on_the_trials(self):
        f_err, fdot_err = 1e-2, 2e-6
        table = self._run(
            "uncertain.csv",
            extra=self.prior_args
            + ["--known-freq-err", str(f_err), "--known-fdot-err", str(fdot_err)],
        )
        # The epochs are 1000 days apart: the uncertainty on the secular fdot
        # widens the one on the extrapolated frequency, and that is all it does
        dt = (self.MJDREF - self.KNOWN_PEPOCH) * 86400
        f_err_now = np.hypot(f_err, fdot_err * dt)
        expected = self._floor(table, f_err=f_err_now)
        assert expected > 5

        assert np.all(table["ntrial_eff"] >= expected * (1 - 1e-6))
        best = table[np.argmin(table["p_value"])]
        assert np.isclose(best["frequency"], self.FTRUE, atol=2e-3)
        assert np.isclose(best["ntrial_eff"], expected)

    def test_a_local_fdot_prior_buys_back_the_fdot_axis(self):
        """Declaring that the fdot is predictable makes the prediction cheaper."""
        table = self._run("localfdot.csv", extra=self.prior_args + ["--local-fdot-err", "1e-8"])
        best = table[np.argmin(table["p_value"])]
        assert np.isclose(best["frequency"], self.FTRUE, atol=2e-3)
        # An ellipse half a cell by half a cell: a single trial, against the
        # whole fdot axis it would pay without the prior
        assert np.isclose(best["ntrial_eff"], 1.0)
        assert best["ntrial_eff"] < self._floor(table)


def _fake_periodogram(stat, known_freq, ncounts=20000):
    """A Z^2_2 search plane with a known ephemeris, without running a search."""
    from hendrics.io import EFPeriodogram

    n_fdot, n_freq = stat.shape
    freq, fdots = np.meshgrid(np.linspace(9.0, 10.0, n_freq), np.linspace(-1e-10, 1e-10, n_fdot))
    return EFPeriodogram(
        freq,
        stat,
        "Z2n",
        16,
        2,
        oversample=4,
        M=1,
        fdots=fdots,
        pepoch=55000,
        mjdref=55000,
        filename="",
        ncounts=ncounts,
        known_freq=known_freq,
        known_fdot=0.0,
    )


class TestBestCandidateOfATargetedSearch:
    """Which point of the plane a search with a known ephemeris reports."""

    @classmethod
    def setup_class(cls):
        cls.freqs = np.linspace(9.0, 10.0, 200)
        cls.known_freq = cls.freqs[100]
        cls.noise = np.random.default_rng(1234).chisquare(2, size=(21, 200))

    def test_nothing_detected_reports_the_highest_peak(self):
        """With no detection the tallest peak is reported, not the noise at the prior."""
        from hendrics.efsearch import _analyze_qffa_results

        table = _analyze_qffa_results(_fake_periodogram(self.noise, self.known_freq))
        assert np.all(np.isnan(table["pulse_amp"]))
        assert np.isclose(table["power"][0], self.noise.max())
        # The old ranking would have picked whatever noise sat on the prior
        assert np.abs(table["f_offset"][0]) > 0

    def test_a_detection_still_prefers_the_prior(self):
        """When something is detected, a modest peak on the prior beats a taller one."""
        from hendrics.efsearch import _analyze_qffa_results

        stat = self.noise.copy()
        stat[10, 100] = 60.0
        stat[3, 20] = 68.0
        table = _analyze_qffa_results(_fake_periodogram(stat, self.known_freq))
        assert np.isclose(table["power"][0], 60.0)
        assert np.isclose(table["f_offset"][0], 0.0)
