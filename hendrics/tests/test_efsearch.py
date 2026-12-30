import copy
import importlib
import os
from collections.abc import Iterable

import numpy as np
import pytest
from scipy import stats
from stingray.events import EventList
from stingray.lightcurve import Lightcurve
from stingray.pulse.search import _folding_search

from astropy.table import Table
from hendrics import base, efsearch
from hendrics.base import HAS_PINT, HAS_SKIMAGE, hen_root
from hendrics.efsearch import (
    HAS_IMAGEIO,
    _average_and_z_sub_search,
    _qffa_naive_ntrial,
    _shift_and_sum_loop,
    _shift_and_sum_numpy,
    analyze_qffa_results,
    calculate_shifts,
    decide_binary_parameters,
    dyn_folding_search,
    epoch_folding_search,
    folding_orbital_search,
    folding_search,
    main_accelsearch,
    main_efsearch,
    main_z2vspf,
    main_zsearch,
    search_with_qffa,
    search_with_qffa_step,
    transient_search,
    z_n_search,
)
from hendrics.fold import (
    fit_profile_with_sinusoids,
    get_TOAs_from_events,
    main_deorbit,
    main_fold,
    std_fold_fit_func,
)
from hendrics.io import (
    HEN_FILE_EXTENSION,
    EFPeriodogram,
    get_file_type,
    load_events,
    load_folding,
    load_model,
    save_events,
    save_lcurve,
)
from hendrics.plot import plot_folding
from hendrics.tests import _dummy_par

from . import cleanup_test_dir

HAS_PD = importlib.util.find_spec("pandas") is not None
needs_pint = pytest.mark.skipif(not HAS_PINT, reason="PINT is not installed")


@pytest.mark.parametrize("shift_and_sum", [_shift_and_sum_loop, _shift_and_sum_numpy])
@pytest.mark.parametrize("nprof,nbin", [(256, 16), (33, 64)])
def test_shift_and_sum_versions_agree(shift_and_sum, nprof, nbin):
    """The versions with and without Numba both shift each profile and add them up.

    ``np.roll`` does the same shift in an independent way. Half-integer shifts
    are included because they are where rounding could differ.
    """
    rng = np.random.default_rng(3405)
    profiles = rng.poisson(5, (nprof, nbin)).astype(float)
    repeated_profiles = np.hstack((profiles, profiles))
    linear = calculate_shifts(nprof, nbin, 1, 1)
    quadratic = calculate_shifts(nprof, nbin, 1, 2)
    shifts = [(0.0, 0.0), (0.5, 0.0), (nbin / 2, -1.5), (nbin, nbin)]
    shifts += [tuple(pair) for pair in rng.uniform(-3 * nbin, 3 * nbin, (20, 2))]

    for lshift, qshift in shifts:
        whole_bins = np.rint(linear * lshift + quadratic * qshift).astype(int)
        expected = sum(np.roll(prof, n) for prof, n in zip(profiles, whole_bins))
        # The result must not depend on what the output array contained
        result = shift_and_sum(
            repeated_profiles, lshift, qshift, np.full(nbin, 7.0), linear, quadratic
        )
        assert np.array_equal(result, expected)


@pytest.mark.parametrize("nprof,expected", [(64, 64), (100, 64), (127, 64), (63, 32)])
def test_average_and_z_sub_search_uses_powers_of_two(nprof, expected):
    """The sub-profile search must truncate to the power of two below nprof.

    ``2 ** int(np.log2(nprof))`` is not the same as ``int(2 ** np.log2(nprof))``:
    the latter is a no-op up to floating point noise, and left the trailing,
    never-filled columns of the result array to be interpreted as statistics.
    """
    profiles = np.ones((nprof, 16))
    n_ave, results = _average_and_z_sub_search(profiles, n=2)
    assert results.shape == (int(np.log2(expected)), expected)
    assert n_ave.size == results.shape[0]


def test_qffa_step_gives_row_ordered_profiles_to_fast_step(monkeypatch):
    # _fast_step reads each sub-profile (row) many times: it is about 35% faster when
    # rows are contiguous in memory, rather than a transposed view of the histogram
    orders = []
    fast_step = efsearch._fast_step

    def spy(profiles, *args, **kwargs):
        orders.append(profiles.flags.c_contiguous)
        return fast_step(profiles, *args, **kwargs)

    monkeypatch.setattr(efsearch, "_fast_step", spy)
    times = np.sort(np.random.default_rng(0).uniform(0, 100, 1000))
    search_with_qffa_step(times, 1.0, nbin=16, nprof=32)
    assert orders == [True]


@pytest.mark.parametrize("search", [main_efsearch, main_zsearch])
@pytest.mark.parametrize(
    "options",
    [
        ["--find-candidates"],
        ["--fit-frequency", "9.9"],
        ["--find-candidates", "--curve", "Gaussian"],
    ],
)
def test_fit_candidates_with_fdot(tmp_path, monkeypatch, search, options):
    """Candidates are fitted at their own frequency derivative.

    The fitted curve must have the same height and position as the peak in the grid. If the
    fit used all the derivatives together, the curve would be much lower.
    """
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1)
    length, freq, fdot = 1000, 9.9, 1e-6
    times = np.sort(rng.uniform(0, length, 10000))
    # Without ``--fast``, the reference time of the search is the start of the observation
    phase = freq * times + 0.5 * fdot * times**2
    times = times[rng.uniform(0, 1, times.size) < 0.5 + 0.4 * np.sin(2 * np.pi * phase)]
    events = EventList(times, gti=np.array([[0, length]]), mjdref=55000)
    save_events(events, "pulsar_ev" + HEN_FILE_EXTENSION)

    command = "-f 9.895 -F 9.905 -n 16 -N 1 --fdotmin -2e-6 --fdotmax 2e-6 --fit-candidates"
    outfile = search(["pulsar_ev" + HEN_FILE_EXTENSION, *command.split(), *options])[0]

    result = load_folding(outfile)
    best = np.unravel_index(np.argmax(result.stat), result.stat.shape)
    assert np.isclose(result.fdots[best], fdot, atol=3e-7)
    model = load_model(outfile.replace(HEN_FILE_EXTENSION, "__mod0__.p"))[0]
    assert len(result.best_fits) == len(result.peaks)
    assert np.isclose(model.mean.value, freq, atol=0.1 / length)
    assert np.isclose(model.amplitude.value, result.stat[best], rtol=0.1)


@pytest.mark.parametrize("oversample", [1, 2, 4])
def test_qffa_grid_follows_oversample(oversample):
    """``oversample`` counts grid points per 1/T in frequency.

    Each sub-search used to cover its 4 * npfact / T slice with only
    ``oversample * npfact`` points, including both ends, so the grid step was
    about 4 / (oversample * T) and neighbouring sub-searches repeated a
    frequency. The frequency derivative axis was coarse by the same factor 4.
    """
    rng = np.random.default_rng(1)
    length = 200.0
    times = np.sort(rng.uniform(0, length, 2000))
    times[0], times[-1] = 0.0, length

    freqs, fdots, stats, step, fdotstep, _ = search_with_qffa(
        times, 1.0, 1.5, nbin=8, oversample=oversample, silent=True
    )
    freq_axis = freqs[0]
    assert np.unique(freq_axis).size == freq_axis.size
    assert np.allclose(np.diff(freq_axis), 1 / (oversample * length))
    assert np.isclose(step, 1 / (oversample * length))
    # The same phase error at the edges of the observation as the frequency step
    assert np.allclose(np.diff(fdots[:, 0]), 4 / (oversample * length**2))
    assert np.isclose(fdotstep, 4 / (oversample * length**2))

    freq_only, _, step_only, _ = search_with_qffa(
        times, 1.0, 1.5, nbin=8, oversample=oversample, search_fdot=False, silent=True
    )
    assert np.unique(freq_only).size == freq_only.size
    assert np.allclose(np.diff(freq_only), 1 / (oversample * length))


@pytest.mark.parametrize(
    "shape,oversample,expected",
    [
        ((400,), 4, 100),
        ((1, 400), 4, 100),
        # Both axes are oversampled
        ((16, 400), 4, 400),
        ((16, 400), None, 6400),
        ((2, 3), 8, 1),
    ],
)
def test_qffa_naive_ntrial(shape, oversample, expected):
    """The naive trials of a fast search count resolution elements.

    That is 1/T in frequency and 4/T^2 in frequency derivative, so the grid is
    divided by ``oversample`` once for each searched axis. Dividing only once
    made the count of a search with fdot grow with ``oversample``.
    """
    assert _qffa_naive_ntrial(np.zeros(shape), oversample) == expected


def _two_peaks(x, y, height, width=0.5):
    """A peak of height 100 at (2, 2), and another one at (7, 2)."""
    main = 100 * np.exp(-((x - 2) ** 2 + (y - 2) ** 2) / 2 / width**2)
    return main + height * np.exp(-((x - 7) ** 2 + (y - 2) ** 2) / 2 / width**2)


class TestCandidateErrors:
    """The limits must describe the peak of the candidate, and no other peak."""

    @classmethod
    def setup_class(cls):
        cls.x = np.linspace(0, 10, 101)
        cls.y = np.linspace(0, 4, 41)
        cls.X, cls.Y = np.meshgrid(cls.x, cls.y)

    def _limits(self, image, level, x0, y0):
        return efsearch.get_xy_boundaries_from_level(self.X, self.Y, image, level, x0, y0)

    def test_same_limits_as_the_contour(self):
        """For an isolated, inclined peak, the limits are those of the contour of matplotlib."""
        from matplotlib.figure import Figure

        dx, dy = self.X - 4.03, self.Y - 2.04
        image = 100 * np.exp(-(dx**2) - dy**2 - 1.7 * dx * dy)
        contour = Figure().subplots().contour(self.X, self.Y, image, [60]).allsegs[0]
        assert len(contour) == 1
        (xmin, ymin), (xmax, ymax) = contour[0].min(axis=0), contour[0].max(axis=0)
        assert np.allclose(self._limits(image, 60, 4, 2), [xmin, xmax, ymin, ymax], rtol=1e-12)

    def test_peak_narrower_than_a_cell_near_another_peak(self):
        """The limits are those of the candidate, also if it is a single cell close to a big peak."""
        image = np.where(self.X > 5.05, 90.0, 0.0)
        image[20, 47] = 100
        xmin, xmax, ymin, ymax = self._limits(image, 80, self.x[47], self.y[20])
        assert np.allclose([xmin, xmax], [4.68, 4.72])
        assert np.allclose([ymin, ymax], [1.98, 2.02])

    def test_region_with_a_higher_peak(self):
        """If the region of the candidate also contains a higher peak, there are no limits."""
        image = _two_peaks(self.X, self.Y, 80, width=1.5)
        assert np.all(np.isnan(self._limits(image, 30, 7, 2)))
        # The highest of the two has limits, that include the other
        xmin, xmax, _, _ = self._limits(image, 30, 2, 2)
        assert xmax > 7
        # With a higher level, the two peaks are separate
        xmin, xmax, _, _ = self._limits(image, 70, 7, 2)
        assert 6 < xmin < 7 < xmax < 8

    def test_candidate_close_to_the_top(self):
        """In targeted searches, the candidate can be near the top of its peak, not on it."""
        image = _two_peaks(self.X, self.Y, 80)
        xmin, xmax, ymin, ymax = self._limits(image, 50, 7.2, 2.1)
        assert 6 < xmin < 7 and 7.2 < xmax < 8
        assert 1 < ymin < 2 and 2.1 < ymax < 3

    def test_no_region(self):
        """A level that is not below the candidate gives no limits, not those of other peaks."""
        image = _two_peaks(self.X, self.Y, 40)
        assert np.all(np.isnan(self._limits(image, 50, 7, 2)))

    def test_edge_of_the_grid(self):
        """The limit is not defined only on the side where the peak goes out of the grid."""
        image = 100 * np.exp(-((self.X - 10) ** 2) - (self.Y - 2) ** 2)
        limits = self._limits(image, 50, 10, 2)
        assert np.array_equal(np.isnan(limits), [False, True, False, False])
        limits = self._limits(image[20:], 50, 10, 0)
        assert np.array_equal(np.isnan(limits), [False, True, True, False])

    def test_holes_and_values_equal_to_the_level(self):
        """Holes do not change the limits; cells that are equal to the level are the limit."""
        image = np.zeros_like(self.X)
        image[10:31, 30:51] = 60
        image[9, 30:51] = 50
        image[20, 35] = 0
        image[20, 40] = 100
        xmin, xmax, ymin, ymax = self._limits(image, 50, self.x[40], self.y[20])
        assert np.isclose(ymin, self.y[9])
        assert np.isclose(ymax, self.y[30] + 0.1 / 6)
        assert np.allclose([xmin, xmax], [self.x[30] - 0.1 / 6, self.x[50] + 0.1 / 6])

    @pytest.mark.parametrize(("other", "joined"), [(40, True), (0, False)])
    def test_cells_that_touch_at_the_corner(self, other, joined):
        """Two cells that touch at a corner are one region if the center is above the level."""
        image = np.zeros_like(self.X)
        image[20, 40] = 100
        image[21, 41] = 90
        image[20, 41] = image[21, 40] = other
        xmax = self._limits(image, 50, self.x[40], self.y[20])[1]
        assert (xmax > self.x[41]) == joined

    def test_one_dimension(self):
        """The same rules, when the search is only in frequency."""
        y = _two_peaks(self.x, 2, 80, width=1.5)

        def limits(level, x0, values=y):
            return efsearch.get_boundaries_from_level(self.x, values, level, x0)

        # Normal peaks: the last points above the level
        assert np.allclose(limits(85, 2), [1.2, 2.9])
        assert np.all(np.isnan(limits(30, 7)))
        assert np.all(np.isnan(limits(90, 7)))
        # The left side of the peak at 2 is out of the grid
        xmin, xmax = limits(35, 2)
        assert np.isnan(xmin)
        assert xmax > 7
        # A peak narrower than the step
        spike = np.zeros_like(self.x)
        spike[50] = 100
        assert np.allclose(limits(80, 5, spike), [4.98, 5.02])

    def test_table_of_candidates(self):
        """In the table, the limits are on the two sides of the value, or not defined."""
        x, y = np.meshgrid(np.linspace(0, 10, 101), np.linspace(0, 4, 41))
        # The second peak is on the wing of the first
        stat = _two_peaks(x, y, 80, width=0.7) + 70 * np.exp(-((x - 3.7) ** 2) - (y - 2) ** 2)
        ef = EFPeriodogram(
            x, stat, "Z2n", 16, 2, fdots=y, oversample=4, M=1, pepoch=55000, ncounts=20000
        )
        table = efsearch._analyze_qffa_results(ef)
        defined = ~np.isnan(table["f_err_n"])
        # Without scikit-image, the candidates are the five highest cells, all in the first peak
        assert len(table) == (3 if HAS_SKIMAGE else 5)
        assert np.count_nonzero(defined) == (2 if HAS_SKIMAGE else 5)
        for name in ("f", "fdot"):
            assert np.array_equal(np.isnan(table[f"{name}_err_n"]), ~defined)
            assert np.array_equal(np.isnan(table[f"{name}_err_p"]), ~defined)
            assert np.all(table[f"{name}_err_n"][defined] < 0)
            assert np.all(table[f"{name}_err_p"][defined] > 0)


class TestPulsedAmplitudeLimits:
    """The pulsed amplitudes in the table of candidates, and their limits."""

    ncounts = 20000

    def _table(self, peak, kind="Z2n", nbin=16, n_harm=2, n_ave=1):
        """The best candidate of a search with a single peak of the given height."""
        freq = np.linspace(9, 10, 101)
        stat = np.exp(-(((freq - 9.5) / 0.02) ** 2)) * peak
        ef = EFPeriodogram(
            freq,
            stat,
            kind,
            nbin,
            n_harm,
            oversample=2,
            M=n_ave,
            ncounts=self.ncounts,
            pepoch=55000,
        )
        return efsearch._analyze_qffa_results(ef)[0]

    def _signal_power(self, amplitude):
        """Total power of a sinusoid with this amplitude (in percent)."""
        return self.ncounts / 2 * (amplitude / 100) ** 2

    @pytest.mark.parametrize(
        "kwargs,dof",
        [
            (dict(n_harm=2), 4),
            (dict(n_harm=10, nbin=80), 20),
            (dict(kind="EF", nbin=32), 31),
            (dict(n_harm=2, n_ave=5), 20),
        ],
    )
    def test_intervals(self, kwargs, dof):
        """The measured power is as unlikely as it should be at the ends of the 1- and 3-sigma
        intervals, and right in the middle of the distribution for the best value."""
        peak = 100
        row = self._table(peak, **kwargs)
        total = peak * kwargs.get("n_ave", 1)

        def prob_lower(column):
            return stats.ncx2.cdf(total, dof, self._signal_power(row[column]))

        assert np.isclose(prob_lower("pulse_amp"), 0.5, atol=1e-3)
        for nsigma in (1, 3):
            tail = stats.norm.sf(nsigma)
            assert np.isclose(1 - prob_lower(f"pulse_amp_low_{nsigma}sigma"), tail, rtol=0.01)
            assert np.isclose(prob_lower(f"pulse_amp_high_{nsigma}sigma"), tail, rtol=0.01)
        assert np.isnan(row["pulse_amp_ul_3sigma"])

    @pytest.mark.parametrize("length,segment_size", [(99.9, 20), (100, 1e32), (100, 30), (100, 33)])
    @pytest.mark.parametrize("gap", [False, True])
    def test_number_of_segments(self, length, segment_size, gap):
        """The number of averaged segments is the one that Stingray uses in the search."""
        times = np.linspace(0, length, 1000) + 10
        if gap:
            times = times[(times < 45) | (times > 72)]
        segments = []

        def count_segments(phase):
            segments.append(phase.size)
            return 0.0

        _folding_search(count_segments, times, [1.0], segment_size=segment_size)
        assert efsearch._number_of_segments(times, segment_size) == len(segments)

    def test_upper_limit(self, capsys):
        """Without a detection, there is only a one-sided 3-sigma upper limit."""
        peak = 12
        row = self._table(peak)
        limit = row["pulse_amp_ul_3sigma"]
        prob = stats.ncx2.cdf(peak, 4, self._signal_power(limit))
        assert np.isclose(prob, stats.norm.sf(3), rtol=0.01)
        for column in ("pulse_amp", "pulse_amp_low_1sigma", "pulse_amp_high_3sigma"):
            assert np.isnan(row[column])
        efsearch.print_qffa_results(row.table)
        assert f"<{limit:.2f} (3 sigma)" in capsys.readouterr().out

    def test_printed_interval(self, capsys):
        """The errors printed with the amplitude are the distances from the 1-sigma limits."""
        row = self._table(100)
        capsys.readouterr()
        efsearch.print_qffa_results(row.table)
        amp = row["pulse_amp"]
        low, high = row["pulse_amp_low_1sigma"], row["pulse_amp_high_1sigma"]
        assert f"{amp:.2f} -{amp - low:.2f} +{high - amp:.2f}" in capsys.readouterr().out


@pytest.mark.parametrize("amplitude", [0, 0.5])
def test_pulsed_amplitude_in_counts_per_second(tmp_path, monkeypatch, capsys, amplitude):
    """The pulsed amplitude does not depend on the background, and gaps are not counted."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(12)
    freq, source_rate, background_rate = 1.2345, 10, 20
    gti = np.array([[0, 1000], [3000, 4000]])
    source, background = (
        np.concatenate([rng.uniform(*g, rng.poisson(rate * 1000)) for g in gti])
        for rate in (source_rate * 1.5, background_rate)
    )
    pulse = 1 + amplitude * np.sin(2 * np.pi * freq * source)
    source = source[rng.uniform(0, 1.5, source.size) < pulse]
    times = np.sort(np.concatenate((source, background)))
    fname = "ev" + HEN_FILE_EXTENSION
    save_events(EventList(times, gti=gti, mjdref=55000), fname)
    (outfile,) = main_zsearch([fname, "-f", "1.23", "-F", "1.24", "--fast"])
    assert "Pulsed amplitude (ct/s)" in capsys.readouterr().out

    table = Table.read(outfile + "_best_cands.csv")[0]
    assert table["ncounts"] == times.size
    assert table["exposure"] == 2000
    rate = table["ncounts"] / table["exposure"] / 100
    if amplitude > 0:
        error = table["pulse_amp_err"] * rate
        assert 0 < error < 0.5
        assert np.isclose(table["pulse_amp"] * rate, amplitude * source_rate, atol=3 * error)
    else:
        assert 0 < table["pulse_amp_ul_3sigma"] * rate < 2


class TestEFsearch:
    def setup_class(cls):
        cls.pulse_period = 0.101
        cls.pulse_frequency = 1 / cls.pulse_period
        cls.tstart = 0
        # cls.toa = 0.2 * cls.pulse_period
        cls.tend = 25.25
        cls.tseg = cls.tend - cls.tstart
        cls.dt = 0.00606
        cls.times = np.arange(cls.tstart, cls.tend, cls.dt) + cls.dt / 2
        cls.counts = 400 + 100 * np.cos(2 * np.pi * cls.times * cls.pulse_frequency)
        cls.mjdref = 56000

        lc = Lightcurve(cls.times, cls.counts, gti=[[cls.tstart, cls.tend]], dt=cls.dt)
        cls.lcfile = "lcurve" + HEN_FILE_EXTENSION
        save_lcurve(lc, cls.lcfile)
        events = EventList()
        events.mjdref = cls.mjdref
        events.simulate_times(lc)
        events.mission = "nusboh"
        cls.event_times = events.time
        cls.dum_noe = "events_noe" + HEN_FILE_EXTENSION
        save_events(events, cls.dum_noe)
        events.pi = np.random.uniform(0, 1000, len(events.time))
        cls.dum_pi = "events_pi" + HEN_FILE_EXTENSION
        save_events(events, cls.dum_pi)
        events.energy = np.random.uniform(3, 79, len(events.time))
        cls.dum = "events" + HEN_FILE_EXTENSION
        cls.dum_scramble = "events_scramble" + HEN_FILE_EXTENSION
        save_events(events, cls.dum)
        events_scramble = copy.deepcopy(events)
        events_scramble.time = np.sort(np.random.uniform(cls.tstart, cls.tend, events.time.size))
        save_events(events_scramble, cls.dum_scramble)
        cls.par = "bububububu.par"
        _dummy_par(cls.par)
        events = EventList(time=np.sort(np.random.uniform(0, 100, 200)))
        cls.empty = "empty_ev" + HEN_FILE_EXTENSION
        save_events(events, cls.empty)

    def test_get_TOAs(self):
        events = load_events(self.dum)
        nbin = 32
        toas, toaerrs = get_TOAs_from_events(
            events.time,
            self.tseg,
            self.pulse_frequency,
            gti=events.gti,
            nbin=nbin,
            mjdref=events.mjdref,
            template=None,
        )

        assert toas is not None, toaerrs is not None
        # Distance from the closest pulse
        pulses = (toas[0] - events.mjdref) * 86400 / self.pulse_period
        delta_toa_s = (pulses - np.rint(pulses)) * self.pulse_period
        toa_err_s = max(toaerrs[0] / 1e6, 1 / nbin / self.pulse_frequency)

        assert np.abs(delta_toa_s) < toa_err_s * 4

    def test_get_TOAs_template(self):
        from hendrics.io import load_lcurve

        events = load_events(self.dum)

        nbin = 32
        phases = np.arange(0, 1, 1 / nbin)
        template = np.cos(2 * np.pi * phases)
        toas, toaerrs = get_TOAs_from_events(
            events.time,
            self.tseg,
            self.pulse_frequency,
            gti=events.gti,
            mjdref=events.mjdref,
            template=template,
            nbin=nbin,
        )
        assert toas is not None, toaerrs is not None

        # Distance from the closest pulse. The bins of the template are at the start of the bins of
        # the profile, not at their center
        pulses = (toas[0] - events.mjdref) * 86400 / self.pulse_period + 0.5 / nbin
        delta_toa_s = (pulses - np.rint(pulses)) * self.pulse_period

        assert np.abs(delta_toa_s) < 5 * toaerrs[0] / 1e6

    def test_fit_profile_with_sinusoids(self):
        nbin = 32
        phases = np.arange(0, 1, 1 / nbin)
        prof_smooth = np.cos(2 * np.pi * phases) + 0.5 * np.cos(4 * np.pi * (phases + 0.5))
        prof_smooth = (prof_smooth + 5) * 64
        prof = np.random.poisson(prof_smooth)
        baseline = np.mean(prof)
        proferr = np.sqrt(baseline)
        fit_pars_save, success_save, chisq_save = fit_profile_with_sinusoids(
            prof, proferr, debug=True, baseline=True
        )
        assert np.allclose(
            std_fold_fit_func(fit_pars_save, phases),
            prof_smooth,
            atol=3 * proferr,
        )

    def test_fold(self):
        evfile = self.dum
        evfile_noe = self.dum_noe
        evfile_pi = self.dum_pi

        main_fold(
            [
                evfile,
                "-f",
                str(self.pulse_frequency),
                "-n",
                "64",
                "--test",
                "--norm",
                "ratios",
            ]
        )
        outfile = hen_root(evfile) + "_ratios.png"
        assert os.path.exists(outfile)
        os.unlink(outfile)
        main_fold(
            [
                evfile_noe,
                "-f",
                str(self.pulse_frequency),
                "-n",
                "64",
                "--test",
                "--norm",
                "blablabla",
            ]
        )
        outfile = hen_root(evfile_noe) + ".png"
        assert os.path.exists(outfile)
        os.unlink(outfile)
        main_fold(
            [
                evfile_pi,
                "-f",
                str(self.pulse_frequency),
                "-n",
                "64",
                "--test",
                "--norm",
                "to1",
            ]
        )
        outfile = hen_root(evfile_pi) + "_to1.png"
        assert os.path.exists(outfile)
        os.unlink(outfile)

    def test_fold_invalid(self):
        evfile = self.dum

        with pytest.raises(ValueError, match="Only specify one between "):
            main_fold(
                [
                    evfile,
                    "-f",
                    str(self.pulse_frequency),
                    "-n",
                    "64",
                    "--test",
                    "--norm",
                    "ratios",
                    "--pepoch",
                    str(self.mjdref),
                    "--tref",
                    "0",
                ]
            )

    def test_efsearch(self):
        evfile = self.dum
        main_efsearch(
            [
                evfile,
                "-f",
                "9.85",
                "-F",
                "9.95",
                "-n",
                "64",
                "--emin",
                "3",
                "--emax",
                "79",
                "--fit-candidates",
            ]
        )
        outfile = "events_EF_3-79keV_9.85-9.95Hz" + HEN_FILE_EXTENSION
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True)
        ftype, efperiod = get_file_type(outfile)
        assert ftype == "folding"
        assert np.isclose(efperiod.peaks[0], self.pulse_frequency, atol=1 / 25.25)
        os.unlink(outfile)

    def test_efsearch_bad_freq(self):
        evfile = self.dum_scramble
        with pytest.warns(UserWarning, match="No peaks detected"):
            main_efsearch(
                [
                    evfile,
                    "-f",
                    "100",
                    "-F",
                    "100.01",
                    "-n",
                    "64",
                    "--emin",
                    "3",
                    "--emax",
                    "79",
                    "--fit-candidates",
                    "--conflevel",
                    "99.9999999999",
                ]
            )

    def test_efsearch_from_lc(self):
        evfile = self.lcfile

        main_efsearch(
            [
                evfile,
                "-f",
                "9.85",
                "-F",
                "9.95",
                "-n",
                "64",
                "--fit-candidates",
            ]
        )
        outfile = "lcurve_EF_9.85-9.95Hz" + HEN_FILE_EXTENSION
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True)
        efperiod = load_folding(outfile)
        assert np.isclose(efperiod.peaks[0], self.pulse_frequency, atol=1 / 25.25)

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
                "--emin",
                "3",
                "--emax",
                "79",
                "--fit-candidates",
                "--fit-frequency",
                str(self.pulse_frequency),
                "--dynstep",
                "5",
            ]
        )
        outfile = "events_Z22_3-79keV_9.85-9.95Hz" + HEN_FILE_EXTENSION
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True)
        efperiod = load_folding(outfile)
        assert np.isclose(efperiod.peaks[0], self.pulse_frequency, atol=1 / 25.25)
        # Defaults to 2 harmonics
        assert efperiod.N == 2
        os.unlink(outfile)

    def test_zsearch_from_lc(self):
        evfile = self.lcfile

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
                "--dynstep",
                "5",
            ]
        )
        outfile = "lcurve_Z22_9.85-9.95Hz" + HEN_FILE_EXTENSION
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True)
        efperiod = load_folding(outfile)
        assert np.isclose(efperiod.peaks[0], self.pulse_frequency, atol=1 / 25.25)
        # Defaults to 2 harmonics
        assert efperiod.N == 2
        os.unlink(outfile)

    def test_zsearch_fdots(self):
        evfile = self.dum
        main_zsearch(
            [
                evfile,
                "-f",
                "9.85",
                "-F",
                "9.95",
                "-n",
                "32",
                "--fdotmin",
                " -0.01",
                "--fdotmax",
                "0.01",
                "--fit-candidates",
                "--fit-frequency",
                str(self.pulse_frequency),
            ]
        )
        outfile = "events_Z22_9.85-9.95Hz" + HEN_FILE_EXTENSION
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True, output_data_file="bla.qdp")
        efperiod = load_folding(outfile)
        assert np.isclose(efperiod.peaks[0], self.pulse_frequency, atol=1 / 25.25)
        # Defaults to 2 harmonics
        assert len(efperiod.fdots) > 1
        assert efperiod.N == 2
        os.unlink(outfile)

    @pytest.mark.skipif("not HAS_IMAGEIO")
    @pytest.mark.parametrize("options", [["--force-memmap"], []])
    def test_transient(self, options):
        evfile = self.dum
        main_zsearch(
            [
                evfile,
                "-f",
                "9.85",
                "-F",
                "9.95",
                "-n",
                "32",
                "--fdotmin",
                " -0.1",
                "--fdotmax",
                "0.1",
                "--transient",
                "--n-transient-intervals",
                "16",
            ]
            + options
        )
        outfile = "events_Z22_9.85-9.95Hz_transient.gif"
        assert os.path.exists(outfile)
        os.unlink(outfile)

    @pytest.mark.skipif("HAS_IMAGEIO")
    def test_transient_warn_if_no_imageio(self):
        evfile = self.dum
        with pytest.warns(UserWarning, match="imageio needed"):
            main_zsearch(
                [
                    evfile,
                    "-f",
                    "9.85",
                    "-F",
                    "9.95",
                    "-n",
                    "64",
                    "--fdotmin",
                    " -0.1",
                    "--fdotmax",
                    "0.1",
                    "--transient",
                ]
            )

    def test_zsearch_print_upperlim(self):
        evfile = self.empty

        outfile = main_zsearch([evfile, "-f", "4", "-F", "6", "-N", "1", "--fast"])[0]
        plot_folding([outfile], ylog=True, output_data_file="bla.qdp")

        # assert "Upper limit for sinusoids:" in caplog.text
        os.unlink(outfile)

    def test_fast_search_ignores_segment_size(self):
        """The fast search uses the whole observation: the power is not an average."""
        outfile = main_zsearch(
            [self.dum, "-f", "9.85", "-F", "9.95", "--fast", "--segment-size", "5"]
        )[0]
        assert load_folding(outfile).M == 1
        os.unlink(outfile)

    @pytest.mark.parametrize("options", [["--force-memmap"], []])
    def test_zsearch_fast(self, options):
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
                "--fast",
                "--find-candidates",
                "--oversample",
                "1",
            ]
            + options
        )
        outfile = "events_Z22_9.85-9.95Hz_fast" + HEN_FILE_EXTENSION
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True, output_data_file="bla.qdp")
        efperiod = load_folding(outfile)

        assert len(efperiod.fdots) > 1
        assert efperiod.N == 2
        os.unlink(outfile)

    def test_zsearch_fast_nofdot(self):
        evfile = self.dum
        outfiles = main_zsearch(
            [
                evfile,
                "-f",
                "9.85",
                "-F",
                "9.95",
                "-n",
                "64",
                "--fast",
                "--fdotmin",
                0,
                "--fdotmax",
                "0",
            ]
        )
        outfile = outfiles[0]
        assert os.path.exists(outfile)
        efperiod = load_folding(outfile)

        assert not isinstance(efperiod.fdots, Iterable) or len(efperiod.fdots) <= 1
        assert efperiod.N == 2
        os.unlink(outfile)

    def test_zsearch_fast_nbin_small_warns(self):
        evfile = self.dum
        with pytest.warns(UserWarning, match="The number of bins is too small"):
            _ = main_zsearch(
                [
                    evfile,
                    "-f",
                    "9.85",
                    "-F",
                    "9.95",
                    "-n",
                    "2",
                    "--fast",
                ]
            )

    def test_zsearch_nbin_small_warns(self):
        # All Z searches bin the events: at least 8 bins per harmonic, not only with --fast
        evfile = self.dum
        with pytest.warns(UserWarning, match="The number of bins is too small"):
            main_zsearch([evfile, "-f", "9.85", "-F", "9.95", "-n", "4", "-N", "3"])
        outfile = "events_Z23_9.85-9.95Hz" + HEN_FILE_EXTENSION
        efperiod = load_folding(outfile)
        assert efperiod.nbin == 24
        os.unlink(outfile)

    def test_zsearch_fdots_fast(self):
        evfile = self.dum
        outfiles = main_zsearch(
            [
                evfile,
                "-f",
                "9.85",
                "-F",
                "9.95",
                "-n",
                "64",
                "--fast",
                "--mean-fdot",
                "1e-10",
            ]
        )

        outfile = outfiles[0]
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True, output_data_file="bla.qdp")
        efperiod = load_folding(outfile)

        assert len(efperiod.fdots) > 1
        assert efperiod.N == 2
        os.unlink(outfile)

    def test_zsearch_fddots_fast(self):
        evfile = self.dum
        outfiles = main_zsearch(
            [
                evfile,
                "-f",
                "9.85",
                "-F",
                "9.95",
                "-n",
                "64",
                "--fast",
                "--mean-fdot",
                "0",
                "--mean-fddot",
                "1e-13",
            ]
        )

        outfile = outfiles[0]
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True, output_data_file="bla.qdp")
        efperiod = load_folding(outfile)

        assert len(efperiod.fdots) > 1
        assert efperiod.N == 2
        os.unlink(outfile)

    def test_zsearch_fdots_ffa(self):
        evfile = self.dum
        with pytest.warns(UserWarning, match="Folding Algorithm functionality"):
            main_zsearch(
                [
                    evfile,
                    "-f",
                    "9.89",
                    "-F",
                    "9.92",
                    "-n",
                    "32",
                    "--ffa",
                    "--find-candidates",
                ]
            )

        outfile = "events_Z22_9.89-9.92Hz_ffa" + HEN_FILE_EXTENSION
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True, output_data_file="bla_ffa.qdp")
        efperiod = load_folding(outfile)

        assert efperiod.N == 2
        assert np.isclose(efperiod.peaks[0], self.pulse_frequency, atol=1 / 25.25)
        os.unlink(outfile)

    def test_fold_fast_fails(self):
        evfile = self.dum

        with pytest.raises(ValueError, match="The fast option is only available for z "):
            main_efsearch([evfile, "-f", "9.85", "-F", "9.95", "-n", "64", "--fast"])

    def test_zsearch_fdots_fast_transient(self):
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
                "--fast",
                "--transient",
                "--n-transient-intervals",
                "16",
            ]
        )

    @pytest.mark.skipif("not HAS_PD")
    def test_orbital(self):
        import pandas as pd

        events = load_events(self.dum)
        csv_file = decide_binary_parameters(
            137430,
            [0.03, 0.035],
            [2.0 * 86400, 2.5 * 86400],
            [0.0, 1.0],
            fdot_range=[0, 5e-10],
            reset=False,
            NMAX=10,
        )
        table = pd.read_csv(csv_file)
        assert len(table) == 10
        # A chunk size smaller than the table exercises more than one chunk.
        # Every chunk but the first used to be dropped silently.
        folding_orbital_search(events, csv_file, chunksize=4, outfile="out.csv")
        table = pd.read_csv("out.csv")
        assert len(table) == 10
        assert np.all(table["done"])
        os.unlink(csv_file)
        os.unlink("out.csv")

    @pytest.mark.remote_data
    @pytest.mark.skipif("not HAS_PINT")
    def test_efsearch_deorbit(self):
        evfile = self.dum

        ip = main_zsearch(
            [
                evfile,
                "-f",
                "9.85",
                "-F",
                "9.95",
                "-n",
                "64",
                "--deorbit-par",
                self.par,
            ]
        )

        outfile = "events_Z22_9.85-9.95Hz" + HEN_FILE_EXTENSION
        assert os.path.exists(outfile)
        plot_folding([outfile], ylog=True)

    @pytest.mark.remote_data
    @pytest.mark.skipif("not HAS_PINT")
    def test_fold_deorbit(self):
        evfile = self.dum

        main_fold(
            [
                evfile,
                "-f",
                str(self.pulse_frequency),
                "-n",
                "64",
                "--test",
                "--norm",
                "ratios",
                "--deorbit-par",
                self.par,
                "--pepoch",
                str(self.mjdref),
            ]
        )
        outfile = hen_root(evfile) + "_ratios.png"
        assert os.path.exists(outfile)
        os.unlink(outfile)

    @pytest.mark.remote_data
    @pytest.mark.skipif("not HAS_PINT")
    def test_deorbit(self):
        evfile = self.dum
        main_deorbit([evfile, "--deorbit-par", self.par])
        outfile = hen_root(evfile) + "_deorb" + HEN_FILE_EXTENSION
        assert os.path.exists(outfile)
        os.unlink(outfile)

    def test_efsearch_deorbit_invalid(self):
        evfile = self.dum
        with pytest.raises(FileNotFoundError, match="Parameter file"):
            ip = main_efsearch(
                [
                    evfile,
                    "-f",
                    "9.85",
                    "-F",
                    "9.95",
                    "-n",
                    "64",
                    "--deorbit-par",
                    "nonexistent.par",
                ]
            )

    def test_accelsearch(self):
        evfile = self.dum
        with pytest.warns(UserWarning, match="The accelsearch functionality is "):
            outfile = main_accelsearch(
                [
                    evfile,
                    "--fmin",
                    "1",
                    "--fmax",
                    "10",
                    "--zmax",
                    "1",
                    "--delta-z",
                    "0.5",
                ]
            )

        assert os.path.exists(outfile)
        os.unlink(outfile)

    def test_accelsearch_nodetections(self):
        evfile = self.dum_scramble
        with pytest.warns(UserWarning, match="The accelsearch functionality"):
            outfile = main_accelsearch([evfile, "--fmin", "1", "--fmax", "1.1", "--zmax", "1"])

        assert os.path.exists(outfile)
        os.unlink(outfile)

    def test_accelsearch_detrend(self):
        evfile = self.dum_scramble
        with pytest.warns(UserWarning, match="The accelsearch functionality"):
            outfile = main_accelsearch(
                [
                    evfile,
                    "--fmin",
                    "1",
                    "--fmax",
                    "1.1",
                    "--zmax",
                    "1",
                    "--detrend",
                    "20",
                ]
            )

        assert os.path.exists(outfile)
        os.unlink(outfile)

    def test_accelsearch_rednoise(self):
        evfile = self.dum_scramble
        with pytest.warns(UserWarning, match="The accelsearch functionality"):
            outfile = main_accelsearch(
                [
                    evfile,
                    "--fmin",
                    "1",
                    "--fmax",
                    "1.1",
                    "--zmax",
                    "1",
                    "--red-noise-filter",
                ]
            )

        assert os.path.exists(outfile)
        os.unlink(outfile)

    @pytest.mark.skipif("not HAS_PINT")
    def test_accelsearch_deorbit(self):
        evfile = self.dum_scramble
        with pytest.warns(UserWarning, match="The accelsearch functionality"):
            outfile = main_accelsearch(
                [
                    evfile,
                    "--fmin",
                    "1",
                    "--fmax",
                    "1.1",
                    "--zmax",
                    "1",
                    "--deorbit-par",
                    self.par,
                ]
            )

        assert os.path.exists(outfile)
        os.unlink(outfile)

    @pytest.mark.skipif("HAS_PINT")
    def test_accelsearch_deorbit_fails_no_pint(self):
        evfile = self.dum_scramble
        with pytest.warns(UserWarning, match="The accelsearch functionality"):
            with pytest.raises(ImportError, match="PINT"):
                main_accelsearch(
                    [
                        evfile,
                        "--fmin",
                        "1",
                        "--fmax",
                        "1.1",
                        "--zmax",
                        "1",
                        "--deorbit-par",
                        self.par,
                    ]
                )

    def test_accelsearch_energy_and_freq_filt(self):
        evfile = self.dum
        with pytest.warns(UserWarning, match="The accelsearch functionality"):
            outfile = main_accelsearch(
                [
                    evfile,
                    "--emin",
                    "3",
                    "--emax",
                    "80",
                    "--fmin",
                    "0.1",
                    "--fmax",
                    "1",
                    "--zmax",
                    "5",
                ]
            )

        assert os.path.exists(outfile)
        os.unlink(outfile)

    def test_accelsearch_pad(self):
        evfile = self.dum
        with pytest.warns(UserWarning, match="The accelsearch functionality"):
            outfile = main_accelsearch([evfile, "--pad-to-double", "--zmax", "1"])

        assert os.path.exists(outfile)
        os.unlink(outfile)

    def test_accelsearch_interbin(self):
        evfile = self.dum
        with pytest.warns(UserWarning, match="The accelsearch functionality"):
            outfile = main_accelsearch([evfile, "--interbin", "--zmax", "1"])

        assert os.path.exists(outfile)
        os.unlink(outfile)

    def test_z2vspf(self):
        evfile = self.dum
        ip = main_z2vspf([evfile, "--show-z-values", "30", "--ntrial", "10"])

    @classmethod
    def teardown_class(cls):
        cleanup_test_dir(".")


def test_searches_with_forced_memmap(tmp_path, monkeypatch):
    """The scratch files backing the memory-mapped results are cleaned up.

    They used to be built from ``NamedTemporaryFile(delete=True).name``, which
    left a ``*_hen.npy`` file behind in the system temp directory for every
    call. They now come from ``scratch_file_name``, which puts them all in a
    single directory removed when the interpreter exits.
    """
    from hendrics.base import scratch_file_name

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(20250910)
    times = np.sort(rng.uniform(0, 200, 5000))

    frequencies, fdots, stats = search_with_qffa(
        times, 0.9, 1.1, nbin=8, oversample=2, force_memmap=True
    )[:3]
    assert np.all(np.isfinite(stats))
    assert frequencies.size == fdots.size == stats.size

    results = transient_search(times, 0.9, 1.1, nbin=8, oversample=2, force_memmap=True)
    assert results.stats.size > 0

    # The results really are memory-mapped, and the file backing them lives in
    # the one scratch directory that gets cleaned up at exit
    assert isinstance(results.stats, np.memmap)
    scratch_dir = os.path.dirname(scratch_file_name())
    assert os.path.dirname(results.stats.filename) == scratch_dir

    # Arrays handed back to the caller keep their scratch files: deleting one
    # while it is still mapped is an error on Windows, and elsewhere it leaves
    # the caller holding an array with no file behind it
    assert os.path.exists(results.stats.filename)
    assert os.path.exists(results.freqs.filename)
    assert np.all(np.isfinite(results.freqs))


def _weighted_events(rng, pulsed=True):
    """200 photons from a source, among 5000 of background, with a noisy estimate of which is which.

    ``prob`` is the probability that a photon comes from the source.
    """
    n_src, n_bkg = 200, 5000
    phase = 0.5 + 0.1 * rng.normal(size=n_src) if pulsed else rng.uniform(size=n_src)
    times = np.concatenate([rng.integers(0, 100, n_src) + phase % 1, rng.uniform(0, 100, n_bkg)])
    # The source is concentrated at x=0, the background is uniform in 0-1.
    x = np.concatenate([np.abs(rng.normal(0, 0.05, n_src)), rng.uniform(size=n_bkg)])
    src = n_src * 2 / np.sqrt(2 * np.pi) / 0.05 * np.exp(-0.5 * (x / 0.05) ** 2)
    order = np.argsort(times)
    ev = EventList(times[order], gti=[[0, 100]], mjdref=55000)
    ev.prob = (src / (src + n_bkg))[order]
    return ev


@pytest.mark.parametrize("main,label", [(main_efsearch, "EF"), (main_zsearch, "Z22")])
def test_weighted_search_finds_fainter_pulsations(tmp_path, monkeypatch, main, label):
    """Photon weights reveal a pulsation hidden in the background, also in the dynamical search."""
    monkeypatch.chdir(tmp_path)
    fname = "weighted_ev" + HEN_FILE_EXTENSION
    ev = _weighted_events(np.random.default_rng(1))
    save_events(ev, fname)
    # The default 50-s chunks also run the dynamical search
    command = [fname, "-f", "0.99", "-F", "1.01", "-n", "16", "--dynstep", "50"]
    plain = load_folding(main(command)[0])
    (weighted_file,) = main([*command, "--weight-on", "prob"])
    weighted = load_folding(weighted_file)

    assert weighted_file == f"weighted_{label}_0.99-1.01Hz_weightprob{HEN_FILE_EXTENSION}"
    assert np.max(weighted.stat) > 2 * np.max(plain.stat)
    assert np.isclose(weighted.freq[np.argmax(weighted.stat)], 1, atol=0.005)
    # This is the number of unweighted photons that would give the same noise
    assert np.isclose(weighted.ncounts, np.sum(ev.prob) ** 2 / np.sum(ev.prob**2))


@pytest.mark.parametrize(
    "func,kwargs,mean", [(epoch_folding_search, {}, 15), (z_n_search, {"nharm": 2}, 4)]
)
def test_weighted_search_noise(func, kwargs, mean):
    """Without pulsations, the weighted statistics follow the same distribution as the usual ones."""
    ev = _weighted_events(np.random.default_rng(2), pulsed=False)
    ev.prob *= 0.1
    _, stats, _, _ = folding_search(
        ev, 5, 10, func=func, oversample=1, nbin=16, weights=ev.prob, **kwargs
    )
    # 500 independent trials: the uncertainty on the mean is sqrt(2 * mean / 500)
    assert np.isclose(np.mean(stats), mean, atol=4 * np.sqrt(2 * mean / 500))


@pytest.mark.parametrize("option", ["--fast", "--ffa", "--transient"])
def test_weighted_search_only_standard(option):
    """The fast searches do not support weights, and say it instead of ignoring them."""
    with pytest.raises(ValueError, match="--weight-on is not available"):
        main_zsearch(["bubu.nc", "-f", "1", "-F", "2", option, "--weight-on", "prob"])


@pytest.mark.parametrize("attr", ["bubu", "energy"])
def test_weighted_search_missing_attribute(tmp_path, attr):
    """A missing or empty attribute gives a clear error."""
    fname = str(tmp_path / ("ev" + HEN_FILE_EXTENSION))
    save_events(EventList([1, 2, 3], gti=[[0, 4]], mjdref=55000), fname)
    with pytest.raises(ValueError, match=f"No valid weights called {attr}"):
        main_zsearch([fname, "-f", "1", "-F", "2", "--weight-on", attr])


def _simulate_pulsed_lc(kind, amplitude):
    """Simulate a pulsed light curve: photon counts, counts per second, or without background."""
    rng = np.random.default_rng(1234)
    dt = 0.05
    times = np.arange(0, 600, dt) + dt / 2
    counts = rng.poisson(5 * (1 + amplitude * np.sin(2 * np.pi * 1.2345 * times)))
    err, err_dist = None, "poisson"
    if kind == "rate":
        err, err_dist = np.sqrt(counts) / dt, "gauss"
        counts = counts / dt
    elif kind == "background":
        # The background is measured in a region 10 times larger
        counts = counts + rng.poisson(10, times.size)
        background = rng.poisson(100, times.size) / 10
        err, err_dist = np.sqrt(counts + background / 10), "gauss"
        counts = counts - background
    return Lightcurve(
        times, counts, err=err, err_dist=err_dist, dt=dt, gti=[[0, 600]], mjdref=55000
    )


@pytest.mark.parametrize("kind", ["counts", "rate", "background"])
@pytest.mark.parametrize("search", [main_zsearch, main_efsearch])
def test_pulsed_amplitude_of_light_curves(tmp_path, search, kind):
    """The search finds the right pulsed amplitude in light curves, and nothing in noise."""
    fname = str(tmp_path / ("lc" + HEN_FILE_EXTENSION))
    options = ["-f", "1.22", "-F", "1.25", "-N", "1", "-n", "16"]

    save_lcurve(_simulate_pulsed_lc(kind, 0.3), fname)
    _, table = analyze_qffa_results(search([fname, *options])[0])
    # The time bins smooth the pulsation a little
    expected = 30 * np.sinc(1.2345 * 0.05)
    assert table["pulse_amp_low_3sigma"][0] < expected < table["pulse_amp_high_3sigma"][0]
    assert table["pulse_amp_err"][0] < 2

    save_lcurve(_simulate_pulsed_lc(kind, 0), fname)
    _, table = analyze_qffa_results(search([fname, *options])[0])
    assert np.all(np.isnan(table["pulse_amp"]))
    assert np.all(table["pulse_amp_ul_3sigma"] < 10)


@pytest.mark.parametrize("search", [main_zsearch, main_efsearch])
def test_light_curve_bins_outside_gtis_are_ignored(tmp_path, search):
    """Bad data outside the good time intervals do not change the results of the search."""
    lc = _simulate_pulsed_lc("counts", 0.3)
    lc.gti = np.array([[0, 200], [400, 600]])
    bad = (lc.time > 200) & (lc.time < 400)
    results = []
    for value in (0, 1000):
        lc.counts = np.where(bad, value * (lc.time % 0.8 < 0.4), lc.counts)
        fname = str(tmp_path / (f"lc{value}" + HEN_FILE_EXTENSION))
        save_lcurve(lc, fname)
        outfile = search([fname, "-f", "1.22", "-F", "1.25", "-N", "1", "-n", "16"])[0]
        results.append(load_folding(outfile))
    assert np.allclose(results[0].stat, results[1].stat)
    assert results[0].ncounts == results[1].ncounts == np.sum(lc.counts[~bad])


def test_light_curve_without_error_bars_contains_photon_counts():
    """If the error bars are missing (all 0), the search uses those of photon counts, and warns."""
    lc = _simulate_pulsed_lc("counts", 0.3)
    expected = folding_search(lc, 1.22, 1.25, func=z_n_search)[1]
    lc.err_dist = "gauss"
    lc.counts_err = np.zeros(lc.n)
    with pytest.warns(UserWarning, match="The light curve has no error bars"):
        stats = folding_search(lc, 1.22, 1.25, func=z_n_search)[1]
    assert np.allclose(stats, expected)


def test_dynamical_search_of_light_curves(tmp_path):
    """The search in consecutive intervals uses the counts of the light curve, not only the times."""
    lc = _simulate_pulsed_lc("counts", 0.3)
    _, freqs, stats = dyn_folding_search(
        lc, 1.2, 1.27, func=z_n_search, time_step=200, outfile=str(tmp_path / "dyn.png")
    )
    assert np.allclose(freqs[np.argmax(stats, axis=1)], 1.2345, atol=0.003)


@pytest.mark.parametrize("option", ["--fast", "--ffa"])
def test_fast_searches_need_events(tmp_path, option):
    """The fast searches only use the times: with light curves, they would miss all pulsations."""
    fname = str(tmp_path / ("lc" + HEN_FILE_EXTENSION))
    save_lcurve(_simulate_pulsed_lc("counts", 0.3), fname)
    with pytest.raises(ValueError, match=f"{option} needs an event list"):
        main_zsearch([fname, "-f", "1.22", "-F", "1.25", option])


def test_weighted_search_needs_events(tmp_path):
    """Light curves have no photons to give a weight to."""
    fname = str(tmp_path / ("lc" + HEN_FILE_EXTENSION))
    save_lcurve(Lightcurve(np.arange(10), np.ones(10), gti=[[-0.5, 9.5]], dt=1), fname)
    with pytest.raises(ValueError, match="--weight-on needs an event list"):
        main_zsearch([fname, "-f", "0.1", "-F", "0.2", "--weight-on", "prob"])


def test_write_solution_keeps_the_orbit(tmp_path):
    """The new parameter file has the orbit of the old one, but not its rotation."""
    old, new = str(tmp_path / "old.par"), str(tmp_path / "new.par")
    _dummy_par(old, pb=2.5, a1=22.2, f0=0.7)
    with open(old, "a") as fobj:
        print("F1 -3e-10 1 1e-12\nF3 1e-20\nTZRMJD 55555", file=fobj)
    solution = {"F0": 1.25, "F1": 1e-11, "F2": 0.0, "PEPOCH": 57000.5}
    solution.update({"START": 57000.0, "FINISH": 57001.0, "F0_err": 1e-6})
    efsearch.write_solution_to_parfile(solution, new, old)
    with open(new) as fobj:
        lines = [line.split() for line in fobj]
    names = [line[0] for line in lines]
    values = {line[0]: line[1:] for line in lines}
    assert len(names) == len(set(names))
    assert values["PB"] == ["2.5"]
    assert values["A1"] == ["22.2"]
    assert values["POSEPOCH"] == ["560000.0"]
    assert values["F0"] == ["1.25", "1", "1e-06"]
    assert values["F1"] == ["1e-11"]
    assert "F3" not in names
    assert "TZRMJD" not in names


@pytest.mark.parametrize("orbit", [False, pytest.param(True, marks=needs_pint)])
def test_plot_folding_writes_best_candidate(tmp_path, monkeypatch, orbit):
    """HENplot writes a parameter file, that gives back the simulated pulsation."""
    monkeypatch.chdir(tmp_path)
    freq, length = 1.2345, 5000
    rng = np.random.default_rng(12)
    times = np.sort(rng.uniform(0, length, 50000))
    times = times[rng.uniform(0, 1.5, times.size) < 1 + 0.5 * np.sin(2 * np.pi * freq * times)]
    fname = "ev" + HEN_FILE_EXTENSION
    save_events(EventList(times, gti=[[0, length]], mjdref=55000), fname)
    options = ["--deorbit-par", _dummy_par("orbit.par")] if orbit else []
    (outfile,) = main_zsearch([fname, "-f", "1.23", "-F", "1.24", "--fast", *options])
    plot_folding([outfile])
    parfile = outfile.replace(HEN_FILE_EXTENSION, "_best_cand.par")
    with open(parfile) as fobj:
        values = {line.split()[0]: line.split()[1:] for line in fobj}
    assert np.isclose(float(values["F0"][0]), freq, atol=0.2 / length)
    assert ("PB" in values) is orbit
    if HAS_PINT:
        # PINT reads the same values
        f0, f1, _, pepoch, errors = efsearch.ephemeris_from_parfile(parfile, return_errors=True)
        assert f0 == float(values["F0"][0])
        assert f1 == float(values["F1"][0])
        assert np.isclose(pepoch, 55000 + length / 2 / 86400, atol=1 / 86400)
        assert 0 < errors[0] < 1 / length

    if orbit:
        # Without the orbit, the solution would be wrong
        os.unlink(parfile)
        os.unlink("orbit.par")
        with pytest.warns(UserWarning, match="orbit.par does not exist"):
            plot_folding([outfile])
        assert not os.path.exists(parfile)


def test_accelsearch_detrend_removes_the_mean(tmp_path, monkeypatch):
    """Detrending leaves counts around zero (plus 2), also if Stingray returns integer counts.

    With integers, the smoothed light curve would be rounded down.
    """
    stingray_histogram = base.stingray_histogram
    monkeypatch.setattr(
        base, "stingray_histogram", lambda *args, **kw: stingray_histogram(*args, **kw).astype(int)
    )

    class Stop(Exception):
        pass

    def fake_accelsearch(times, counts, **kwargs):
        # The first bin is outside the GTI
        assert np.isclose(np.mean(counts[1:]), 2, atol=0.02)
        raise Stop

    monkeypatch.setattr("stingray.pulse.accelsearch.accelsearch", fake_accelsearch)
    fname = str(tmp_path / ("ev" + HEN_FILE_EXTENSION))
    times = np.sort(np.random.default_rng(3).uniform(0, 1000, 20000))
    save_events(EventList(times, gti=[[0, 1000]], mjdref=55000), fname)
    with pytest.warns(UserWarning, match="The accelsearch functionality"), pytest.raises(Stop):
        main_accelsearch([fname, "--fmin", "0.5", "--fmax", "1", "--detrend", "20"])


@pytest.mark.parametrize("options", [[], ["--pad-to-double"]])
@pytest.mark.parametrize("position", [0, 0.3])
def test_accelsearch_coarse_time_resolution(tmp_path, position, options):
    """With coarse arrival times, the search finds the pulsation, and nothing in the noise.

    ``position`` is where the photons are, between one multiple of the resolution and the next.
    """
    rng = np.random.default_rng(1)
    resolution, length, freq, start = 0.0734, 2000.0, 1.234, 3e8
    all_times = np.arange(0.5, int(length / resolution)) * resolution
    for amplitude in [0, 0.3]:
        rate = 1.5 * (1 + amplitude * np.sin(2 * np.pi * freq * all_times))
        times = start + np.repeat(all_times + (position - 0.5) * resolution, rng.poisson(rate))
        fname = str(tmp_path / ("ev" + HEN_FILE_EXTENSION))
        gti = [[start, start + length]]
        save_events(EventList(times, gti=gti, mjdref=55000, dt=resolution), fname)
        with pytest.warns(UserWarning, match="The accelsearch functionality"):
            outfile = main_accelsearch(
                [fname, "--fmin", "0.1", "--fmax", "2", "--zmax", "2", *options]
            )
        table = Table.read(outfile)
        if amplitude == 0:
            assert len(table) == 0
        else:
            best = table[np.argmax(table["power"])]
            assert np.isclose(best["frequency"], freq, atol=1 / length)


def test_accelsearch_frequency_too_high_for_the_resolution(tmp_path):
    """The search stops at the highest frequency that the time resolution allows (here, 5 Hz)."""
    fname = str(tmp_path / ("ev" + HEN_FILE_EXTENSION))
    times = np.random.default_rng(1).integers(0, 1000, 1000) * 0.1 + 0.05
    save_events(EventList(np.sort(times), gti=[[0, 100]], mjdref=55000, dt=0.1), fname)
    with pytest.warns(UserWarning, match="below 5 Hz. Changing the maximum frequency"):
        main_accelsearch([fname, "--fmin", "1", "--fmax", "10", "--zmax", "1"])
    with pytest.raises(ValueError, match="below 5 Hz"), pytest.warns(UserWarning):
        main_accelsearch([fname, "--fmin", "6", "--fmax", "10", "--zmax", "1"])


def test_dynamical_search_with_an_empty_interval(tmp_path):
    """An interval without photons is missing data (NaN), not a search that finds nothing (0)."""
    rng = np.random.default_rng(56)
    times = np.sort(np.concatenate([rng.uniform(0, 100, 500), rng.uniform(200, 300, 500)]))
    events = EventList(times, gti=[[0, 300]])
    with pytest.warns(UserWarning, match="search failed in 1 of 3 intervals.*IndexError"):
        _, _, stats = dyn_folding_search(
            events, 1.2, 1.27, func=z_n_search, time_step=100, outfile=str(tmp_path / "dyn.png")
        )
    assert np.all(np.isnan(stats[1]))
    assert np.all(np.isfinite(stats[[0, 2]]))
