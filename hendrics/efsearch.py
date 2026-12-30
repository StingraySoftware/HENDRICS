# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Search for pulsars."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import os
import re
import traceback
import warnings

import numpy as np
from stingray.gti import time_intervals_from_gtis
from stingray.stats import (
    a_from_ssig,
    pds_probability,
    pf_upper_limit,
    power_confidence_limits,
    signal_power_interval,
)
from stingray.utils import assign_value_if_none

from astropy import log
from astropy.logger import AstropyUserWarning
from astropy.table import Table, vstack

from . import history
from .base import (
    HAS_NUMBA,
    HENDRICS_STAR_VALUE,
    adjust_dt_for_power_of_two,
    cached_njit,
    deorbit_events,
    find_peaks_in_image,
    fold_detection_level,
    fold_profile_probability,
    hen_root,
    histogram,
    histogram2d,
    memmapped_arange,
    prange,
    scratch_file_name,
    show_progress,
    z2_n_detection_level,
    z2_n_probability,
)
from .fake import scramble
from .ffa import _z_n_fast_cached, ffa_search, h_test
from .fold import filter_energy
from .gpu import _fast_step_gpu, _get_backend
from .io import (
    HEN_FILE_EXTENSION,
    EFPeriodogram,
    find_file_in_allowed_paths,
    get_file_type,
    load_events,
    load_folding,
    save_folding,
)
from .known_ephemeris import (
    accel_calibrated_ntrial,
    accel_single_trial_probability,
    best_candidate_ntrial,
    effective_ntrial,
    ephemeris_from_parfile,
    extrapolate_ephemeris,
    extrapolate_ephemeris_uncertainty,
    interbin_stretch,
    prior_corrected_p_value,
    qffa_calibrated_ntrial,
    uncertainty_ntrial,
)

HAS_MPL = importlib.util.find_spec("matplotlib") is not None
HAS_IMAGEIO = importlib.util.find_spec("imageio") is not None


# ``stingray.pulse`` is slow to import. These two functions import it only when the search starts
def epoch_folding_search(*args, **kwargs):
    """Run :func:`stingray.pulse.search.epoch_folding_search`."""
    from stingray.pulse import search

    return search.epoch_folding_search(*args, **kwargs)


def z_n_search(*args, **kwargs):
    """Run :func:`stingray.pulse.search.z_n_search`."""
    from stingray.pulse import search

    return search.z_n_search(*args, **kwargs)


D_OMEGA_FACTOR = 2 * np.sqrt(3)
TWOPI = 2 * np.pi


__all__ = [
    "calculate_shifts",
    "check_phase_error_after_casting_to_double",
    "decide_binary_parameters",
    "dyn_folding_search",
    "fit",
    "folding_orbital_search",
    "folding_search",
    "h_test",
    "main_accelsearch",
    "main_efsearch",
    "main_z2vspf",
    "main_zsearch",
    "mod",
    "plot_transient_search",
    "search_with_ffa",
    "search_with_qffa",
    "search_with_qffa_step",
    "shift_and_sum",
    "transient_search",
    "z2_vs_pf",
    "z_n_fast",
]


def _save_df_to_csv(df, csv_file, reset=False):
    if not os.path.exists(csv_file) or reset:
        mode = "w"
        header = True
    else:
        mode = "a"
        header = False
    df.to_csv(csv_file, header=header, index=False, mode=mode)


def check_phase_error_after_casting_to_double(tref, f, fdot=0):
    """Check the maximum error expected in the phase when casting to double."""
    times = np.array(np.random.normal(tref, 0.1, 1000), dtype=np.longdouble)
    times_dbl = times.astype(np.double)
    phase = times * f + 0.5 * times**2 * fdot
    phase_dbl = times_dbl * np.double(f) + 0.5 * times_dbl**2 * np.double(fdot)
    return np.max(np.abs(phase_dbl - phase))


def decide_binary_parameters(
    length,
    freq_range,
    porb_range,
    asini_range,
    fdot_range=[0, 0],
    NMAX=10,
    csv_file="db.csv",
    reset=False,
):
    """Sample a grid of binary parameters into a csv file.

    Experimental, and only reachable from the Python API -- there is no
    command line script for it. Needs ``pandas``.
    """
    import pandas as pd

    count = 0
    omega_range = [1 / porb_range[1], 1 / porb_range[0]]
    columns = [
        "freq",
        "fdot",
        "X",
        "Porb",
        "done",
        "max_stat",
        "min_stat",
        "best_T0",
    ]

    freq_step = 1 / length
    log.info(f"Recommended frequency steps: {int(np.diff(freq_range)[0] // freq_step + 1)}")
    while count < NMAX:
        # In any case, only the first loop deletes the file
        if count > 0:
            reset = False
        block_of_data = []
        freq = np.random.uniform(freq_range[0], freq_range[1])
        fdot = np.random.uniform(fdot_range[0], fdot_range[1])

        dX = 1 / (TWOPI * freq)

        nX = int(np.diff(asini_range)[0] // dX) + 1
        Xs = np.random.uniform(asini_range[0], asini_range[1], nX)

        for X in Xs:
            dOmega = 1 / (TWOPI * freq * X * length) * D_OMEGA_FACTOR
            nOmega = int(np.diff(omega_range)[0] // dOmega) + 1
            Omegas = np.random.uniform(omega_range[0], omega_range[1], nOmega)

            for Omega in Omegas:
                block_of_data.append([freq, fdot, X, TWOPI / Omega, False, 0.0, 0.0, 0.0])

        df = pd.DataFrame(block_of_data, columns=columns)
        _save_df_to_csv(df, csv_file, reset=reset)
        count += 1

    return csv_file


def folding_orbital_search(
    events,
    parameter_csv_file,
    chunksize=100,
    outfile="out.csv",
    fun=epoch_folding_search,
    **fun_kwargs,
):
    """Refine the binary parameters sampled by ``decide_binary_parameters``.

    Experimental, and only reachable from the Python API -- there is no
    command line script for it. Needs ``pandas``.
    """
    import pandas as pd

    times = (events.time - events.gti[0, 0]).astype(np.float64)
    for chunk in pd.read_csv(parameter_csv_file, chunksize=chunksize):
        if "done" not in chunk.columns or len(chunk) == 0:
            continue
        # ``chunk`` keeps the labels it had in the full table, so every lookup
        # inside it has to be positional.
        for i in range(len(chunk)):
            if chunk["done"].iloc[i]:
                continue

            row = chunk.iloc[i]
            freq, fdot, X, Porb = np.array(
                [row["freq"], row["fdot"], row["X"], row["Porb"]],
                dtype=np.float64,
            )

            dT0 = min(1 / (TWOPI**2 * freq) * Porb / X, Porb / 10)
            max_stats = 0
            min_stats = 1e32
            best_T0 = None
            T0s = np.random.uniform(0, Porb, int(Porb // dT0 + 1))
            for T0 in T0s:
                # one iteration
                new_values = times - X * np.sin(2 * np.pi * (times - T0) / Porb)
                new_values = new_values - X * np.sin(2 * np.pi * (new_values - T0) / Porb)
                fgrid, stats = fun(new_values, np.array([freq]), fdots=fdot, **fun_kwargs)
                if stats[0] > max_stats:
                    max_stats = stats[0]
                    best_T0 = T0
                if stats[0] < min_stats:
                    min_stats = stats[0]
            chunk.iloc[i, chunk.columns.get_loc("max_stat")] = max_stats
            chunk.iloc[i, chunk.columns.get_loc("min_stat")] = min_stats
            chunk.iloc[i, chunk.columns.get_loc("best_T0")] = best_T0

            chunk.iloc[i, chunk.columns.get_loc("done")] = True
        _save_df_to_csv(chunk, outfile)


def fit(frequencies, stats, center_freq, width=None, obs_length=None, baseline=0):
    from stingray.pulse.modeling import fit_gaussian, fit_sinc

    estimated_amp = stats[np.argmin(np.abs(frequencies - center_freq))]

    if obs_length is not None:
        s = fit_sinc(
            frequencies,
            stats - baseline,
            obs_length=obs_length,
            amp=estimated_amp,
            mean=center_freq,
        )
    else:
        df = frequencies[1] - frequencies[0]
        if width is None:
            width = 2 * df
        s = fit_gaussian(
            frequencies,
            stats - baseline,
            stddev=width,
            amplitude=estimated_amp,
            mean=center_freq,
        )

    return s


def _stat_vs_frequency(frequencies, fdots, stats, peak, search_width):
    """Get the curve of the statistic versus frequency that contains a candidate.

    Parameters
    ----------
    frequencies, fdots, stats : np.ndarray
        The search grid. If the search is over the frequency only, they have one dimension, and
        ``fdots`` is not used. Otherwise, each row has a different frequency derivative.
    peak : float or ``[freq, fdot]``
        The candidate. If there is no frequency derivative, we choose the one with the
        highest statistic close to the frequency of the candidate.
    search_width : float
        How far from the frequency of the candidate we look for the highest statistic

    Returns
    -------
    freq : float
        Frequency of the candidate
    frequencies, stats : np.ndarray
        One-dimensional arrays, at a single frequency derivative
    """
    freq, *fdot = np.atleast_1d(peak)
    if np.ndim(stats) == 1:
        return freq, frequencies, stats

    if fdot:
        row = np.argmin(np.abs(fdots[:, 0] - fdot[0]))
    else:
        close = np.abs(frequencies - freq) < search_width
        row = np.argmax(np.max(np.where(close, stats, -np.inf), axis=1))
    return freq, frequencies[row], stats[row]


@cached_njit()
def calculate_shifts(nprof: int, nbin: int, nshift: int, order: int = 1) -> np.array:
    shifts = np.linspace(-1.0, 1.0, nprof) ** order
    return nshift * shifts


@cached_njit()
def mod(num, n2):
    return np.mod(num, n2)


@cached_njit()
def _shift_and_sum_loop(repeated_profiles, lshift, qshift, splat_prof, base_shift, quadbaseshift):
    """Shift each profile by a whole number of bins, and add them all up.

    This version is fast when Numba compiles it, and very slow otherwise.
    """
    nprof = repeated_profiles.shape[0]
    nbin = splat_prof.size
    twonbin = nbin * 2
    splat_prof[:] = 0.0
    for k in range(nprof):
        total_shift = base_shift[k] * lshift + quadbaseshift[k] * qshift
        total_shift = mod(np.rint(total_shift), nbin)
        total_shift_int = int(total_shift)

        splat_prof[:] += repeated_profiles[k, nbin - total_shift_int : twonbin - total_shift_int]

    return splat_prof


def _shift_and_sum_numpy(repeated_profiles, lshift, qshift, splat_prof, base_shift, quadbaseshift):
    """Same as `_shift_and_sum_loop`, but fast without Numba.

    It reads all the shifted profiles with a single NumPy operation.
    """
    nprof = repeated_profiles.shape[0]
    nbin = splat_prof.size
    shifts = np.mod(np.rint(base_shift * lshift + quadbaseshift * qshift), nbin).astype(int)
    rows = np.arange(nprof)[:, np.newaxis]
    columns = np.arange(nbin, 2 * nbin) - shifts[:, np.newaxis]
    splat_prof[:] = repeated_profiles[rows, columns].sum(axis=0)

    return splat_prof


shift_and_sum = _shift_and_sum_loop if HAS_NUMBA else _shift_and_sum_numpy


@cached_njit(fastmath=True)
def z_n_fast(phase, norm, n=2):
    """Z^2_n statistics, a` la Buccheri+03, A&A, 128, 245, eq. 2.

    Here in a fast implementation based on numba.
    Assumes that nbin != 0 and norm is an array.

    Parameters
    ----------
    phase : array of floats
        The phases of the events, in terms of 2PI
    norm : float or array of floats
        A normalization factor that gets multiplied as a weight.
    n : int, default 2
        The ``n`` in $Z^2_n$.

    Returns
    -------
    z2_n : float
        The Z^2_n statistics of the events.

    Examples
    --------
    >>> phase = 2 * np.pi * np.arange(0, 1, 0.01)
    >>> norm = np.sin(phase) + 1
    >>> assert np.isclose(z_n_fast(phase, norm, n=4), 50)
    >>> assert np.isclose(z_n_fast(phase, norm, n=2), 50)
    """
    total_norm = np.sum(norm)

    result = 0
    # Instead of calculating k phi each time
    kph = np.zeros_like(phase)

    for k in range(1, n + 1):
        kph += phase
        result += np.sum(np.cos(kph) * norm) ** 2 + np.sum(np.sin(kph) * norm) ** 2

    return 2 / total_norm * result


@cached_njit()
def _average_and_z_sub_search(profiles, n=2):
    """Z^2_n statistics calculated in sub-profiles.

    Parameters
    ----------
    profiles : array of arrays
        a M x N matrix containing a list of pulse profiles
    nbin : int
        The number of bins in the profiles.

    Returns
    -------
    z2_n : float array (MxM)
        The Z^2_n statistics of the events.

    Examples
    --------
    >>> phase = 2 * np.pi * np.arange(0, 1, 0.01)
    >>> norm = np.sin(phase) + 1
    >>> profiles = np.ones((16, len(norm)))
    >>> profiles[8] = norm
    >>> n_ave, results = _average_and_z_sub_search(profiles, n=2)
    >>> assert np.isclose(results[0, 8], 50)
    >>> assert np.isclose(results[1, 8], 50/2)
    >>> assert np.isclose(results[2, 8], 50/4)
    >>> assert np.isclose(results[3, 8], 50/8)
    """
    nprof = len(profiles)
    # Only use powers of two
    nprof = 2 ** int(np.log2(nprof))
    profiles = profiles[:nprof]

    nbin = len(profiles[0])

    n_log_ave_max = int(np.log2(nprof))

    results = np.zeros((n_log_ave_max, nprof))

    twopiphases = 2 * np.pi * np.arange(0, 1, 1 / nbin)

    n_ave = 2 ** np.arange(n_log_ave_max)

    for ave_i in range(len(n_ave)):
        n_ave_i = n_ave[ave_i]
        shape_0 = int(profiles.shape[0] / n_ave_i)
        # new_profiles = np.zeros((shape_0, profiles.shape[1]))
        for i in range(shape_0):
            new_profiles = np.sum(profiles[i * n_ave_i : (i + 1) * n_ave_i], axis=0)

            # Work around strange numba bug. Will reinstate np.max when it's
            # solved
            if np.sum(new_profiles) == 0:
                continue

            z = z_n_fast(twopiphases, norm=new_profiles, n=n)
            results[ave_i, i * n_ave_i : (i + 1) * n_ave_i] = z

    return n_ave, results


def _transient_search_step(
    times: np.double, mean_f: np.double, mean_fdot=0, nbin=16, nprof=64, n=1, use_gpu=False
):
    """Single step of transient search."""
    # Cast to standard double, or Numba's histogram2d will fail
    # horribly.

    phases = _fast_phase_fdot(times, mean_f, mean_fdot)

    profiles = histogram2d(
        phases,
        times,
        range=[[0, 1], [times[0], times[-1]]],
        bins=(nbin, nprof),
        use_gpu=use_gpu,
    ).T

    n_ave, results = _average_and_z_sub_search(profiles, n=n)
    return n_ave, results


class TransientResults:
    oversample: int = None
    f0: float = None
    f1: float = None
    fdot: float = None
    nave: int = None
    freqs: np.array = None
    times: np.array = None
    stats: np.array = None


def transient_search(
    times,
    f0,
    f1,
    fdot=0,
    nbin=16,
    nprof=None,
    n=1,
    t0=None,
    t1=None,
    oversample=4,
    force_memmap=False,
    use_gpu=False,
):
    """Search for transient pulsations.

    Parameters
    ----------
    times : array of floats
        Arrival times of photons
    f0 : float
        Minimum frequency to search
    f1 : float
        Maximum frequency to search

    Other Parameters
    ----------------
    fdot : float, default 0
        Frequency derivative to fold the data with
    nbin : int
        Number of bins to divide the profile into
    nprof : int, default None
        number of slices of the dataset to use. If None, we use 8 times nbin.
        Motivation in the comments.
    n : int, default 1
        Number of harmonics of the Z^2_n statistics
    oversample : int, default 4
        Oversampling wrt the standard FFT delta f = 1/T
    t0 : float, default min(times)
        starting time
    t1 : float, default max(times)
        stop time
    force_memmap : bool, default False
        Force the use of memory-mapped profiles, however small the dataset
    use_gpu : bool, default False
        Compute the histograms on the GPU (requires CuPy and a CUDA device)
    """
    if nprof is None:
        # total_delta_phi = 2 == dnu * T
        # In a single sub interval
        # delta_phi = dnu * t
        # with t = T / nprof
        # so dnu T / nprof < 1 / nbin, and
        # nprof > total_delta_phi * nbin to get all the signal inside one bin
        # in a given sub-integration
        nprof = 4 * 2 * nbin

    times = copy.deepcopy(times)

    if t0 is None:
        t0 = times.min()
    if t1 is None:
        t1 = times.max()
    meantime = (t1 + t0) / 2
    times -= meantime

    maxerr = check_phase_error_after_casting_to_double(np.max(times), f1, fdot)
    log.info(f"Maximum error on the phase expected when casting to double: {maxerr}")
    if maxerr > 1 / nbin / 10:
        warnings.warn(
            "Casting to double produces non-negligible phase errors. "
            "Please use shorter light curves.",
            AstropyUserWarning,
        )

    times = times.astype(np.double)

    length = t1 - t0

    frequency = (f0 + f1) / 2

    # Step: npfact * 1 / T

    step = 1 / length / oversample

    niter = int(np.rint((f1 - f0) / step)) + 2

    allvalues = list(range(-(niter // 2), niter // 2))
    if allvalues == []:
        allvalues = [0]

    dt = (times[-1] - times[0]) / nprof
    all_results = None
    for ii, i in enumerate(show_progress(allvalues)):
        offset = step * i
        fdot_offset = 0

        mean_f = np.double(frequency + offset + 0.12 * step)
        mean_fdot = np.double(fdot + fdot_offset)
        nave, results = _transient_search_step(
            times, mean_f, mean_fdot=mean_fdot, nbin=nbin, nprof=nprof, n=n, use_gpu=use_gpu
        )
        if all_results is None:
            results_shape = (len(allvalues), nave.size, results.shape[1])
            use_memmap = force_memmap
            if np.prod(results_shape) > 1e7 or force_memmap:
                tmp_results = scratch_file_name()
                tmp_f = scratch_file_name()
                log.info(
                    "Transient search results are very large. "
                    f"Using memmapped arrays ({tmp_results}; "
                    f"shape {results_shape}) to reduce memory usage.",
                )
                all_results = np.lib.format.open_memmap(
                    tmp_results, mode="w+", dtype=results.dtype, shape=results_shape
                )
                all_freqs = np.lib.format.open_memmap(
                    tmp_f, mode="w+", dtype=mean_f.dtype, shape=(len(allvalues),)
                )
                use_memmap = True
            else:
                all_results = np.empty(results_shape, dtype=results.dtype)
                all_freqs = np.empty((len(allvalues),), dtype=mean_f.dtype)

        all_results[ii] = results
        all_freqs[ii] = mean_f

    times = dt * np.arange(all_results.shape[2])
    final_results_shape = (nave.size, all_results.shape[2], all_results.shape[0])
    if use_memmap:
        tmp_results_stats = scratch_file_name()
        all_results_stats = np.lib.format.open_memmap(
            tmp_results_stats, mode="w+", dtype=results.dtype, shape=final_results_shape
        )
    else:
        all_results_stats = np.empty(final_results_shape, dtype=results.dtype)
    for i in range(nave.size):
        all_results_stats[i] = all_results[:, i, :].T

    results = TransientResults()
    results.oversample = oversample
    results.f0 = f0
    results.f1 = f1
    results.fdot = fdot
    results.nave = nave
    results.freqs = all_freqs
    results.times = times
    results.stats = all_results_stats

    if use_memmap:
        # ``all_results`` is the large scratch file and nothing else refers to
        # it any more, so free the disk right away. Close the mapping *before*
        # deleting the file: Windows refuses to remove a file that is still
        # memory-mapped. ``all_freqs`` is handed to the caller inside
        # ``results``, so its file has to stay until the scratch directory
        # goes away at exit.
        results_fname = all_results.filename
        del all_results
        os.remove(results_fname)

    return results


def plot_transient_search(results, gif_name=None):
    """Analyze and plot the results of a transient search.

    Parameters
    ----------
    results : TransientResults
        The results of the transient search.
    gif_name : str or None, default None
        The name of the gif file to save the plots to. If None, no gif is saved.
    """
    return _analyze_and_plot_transient_search(results, gif_name=gif_name, force_plotting=True)


def _analyze_and_plot_transient_search(results, gif_name=None, force_plotting=False):
    """Analyze and plot the results of a transient search.

    By default, it will only plot if the results are smaller than 1e7 elements.

    Parameters
    ----------
    results : TransientResults
        The results of the transient search.
    gif_name : str or None, default None
        The name of the gif file to save the plots to. If None, no gif is saved.
    force_plotting : bool, default False
        Whether to force plotting even if the results are too large.
    """
    import matplotlib as mpl

    # The frames are grabbed straight from the canvas buffer, which needs a
    # non-interactive backend. Put it back afterwards: this runs inside the
    # user's process, and a notebook user would otherwise silently lose
    # interactive plotting for everything they do next.
    old_backend = mpl.get_backend()
    mpl.use("Agg")
    try:
        return _plot_transient_search_frames(results, gif_name, force_plotting)
    finally:
        mpl.use(old_backend)


def _plot_transient_search_frames(results, gif_name, force_plotting):
    """Render the transient-search frames.

    Assumes a non-interactive backend.
    """
    import matplotlib.pyplot as plt

    if gif_name is None:
        gif_name = "transients.gif"

    result_name = gif_name.replace(".gif", ".csv")
    max_stats_rows = []
    all_images = []
    import tqdm

    plot_results = (results.stats.size < 1e7) or force_plotting
    if plot_results and not HAS_IMAGEIO:
        warnings.warn("imageio needed to save the transient search results into a gif image.")
        plot_results = False

    if not plot_results:
        log.info("Transient search results are too large to plot. Skipping plots.")
    else:
        log.info("Generating plots for transient search...")

    for i, (ima, nave) in tqdm.tqdm(
        enumerate(zip(results.stats, results.nave)), total=len(results.nave)
    ):
        f = results.freqs
        t = results.times
        nprof = ima.shape[0]
        oversample = results.oversample

        # To calculate ntrial, we need to take into account that
        # 1. the image has nave equal pixels
        # 2. the frequency axis is oversampled by at least nprof / nave
        ntrial = max(int(ima.size / nave / (nprof / nave) / oversample), 1)

        detl = z2_n_detection_level(epsilon=0.0015, n=2, ntrial=ntrial)

        # To calculate ntrial from the summed image, we use the
        # length of the frequency axis, considering oversample by
        # nprof / nave:
        ntrial_sum = max(int(f.size / nave / (nprof / nave) / oversample), 1)

        sum_detl = z2_n_detection_level(
            epsilon=0.0015,
            n=2,
            ntrial=ntrial_sum,
            n_summed_spectra=nprof / nave,
        )

        mean_line = np.mean(ima, axis=0) / sum_detl * 3
        maxidx = np.argmax(mean_line)
        maxline = mean_line[maxidx]
        best_f = f[maxidx]

        for line in ima:
            line = line / detl * 3

            if line[maxidx] > maxline:
                best_f = f[maxidx]
                maxline = line[maxidx]

        max_stats_rows.append({"step": i + 1, "nave": nave, "best_f": best_f, "max_stat": maxline})

        if 3.5 < maxline < 5:  # pragma: no cover
            print(f"{gif_name}: Possible candidate at step {i}: {best_f} Hz (~{maxline:.1f} sigma)")
        elif maxline >= 5:  # pragma: no cover
            print(f"{gif_name}: Candidate at step {i}: {best_f} Hz (~{maxline:.1f} sigma)")

        if not plot_results:
            continue

        fig = plt.figure(figsize=(10, 10), dpi=100)
        plt.clf()
        gs = plt.GridSpec(2, 2, height_ratios=(1, 3))
        for i_f in [0, 1]:
            axf = plt.subplot(gs[0, i_f])
            axima = plt.subplot(gs[1, i_f], sharex=axf)

            axima.pcolormesh(
                f, t, ima, vmax=detl, vmin=detl / 10, shading="nearest", rasterized=True
            )

            mean_line = np.mean(ima, axis=0) / sum_detl * 3
            maxidx = np.argmax(mean_line)
            maxline = mean_line[maxidx]
            best_f = f[maxidx]
            for il, line in enumerate(ima):
                line = line / detl * 3
                axf.plot(
                    f,
                    line,
                    lw=0.2,
                    ls="-",
                    c="grey",
                    alpha=0.5,
                    label=f"{il}",
                    rasterized=True,
                )
                maxidx = np.argmax(mean_line)
                if line[maxidx] > maxline:
                    best_f = f[maxidx]
                    maxline = line[maxidx]

            axf.plot(f, mean_line, lw=1, c="k", zorder=10, label="mean", ls="-")

            axima.set_xlabel("Frequency")
            axima.set_ylabel("Time")
            axf.set_ylabel(r"Significance ($\sigma$)")
            nhigh = len(t)
            df = (f[1] - f[0]) * oversample * nhigh
            xmin = max(best_f - df, results.f0)
            xmax = min(best_f + df, results.f1)
            if i_f == 0:
                axf.set_xlim([results.f0, results.f1])
                axf.axvline(xmin, ls="--", c="b", lw=2)
                axf.axvline(xmax, ls="--", c="b", lw=2)
            else:
                axf.set_xlim([xmin, xmax])

        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.buffer_rgba().cast("B"), dtype="uint8")
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (4,))

        plt.close(fig)
        all_images.append(image)

    vstack(max_stats_rows).write(result_name, overwrite=True)

    if plot_results:
        import imageio

        imageio.v3.imwrite(gif_name, all_images, duration=1000.0)

    return all_images


@cached_njit(nogil=True, parallel=True)
def _fast_step_constants(nprof, nbin, n):
    """Constants of `_fast_step`, shared with its GPU version to get identical results.

    Returns
    -------
    base_shift : array of floats
        Linear shift of each sub-profile, in units of the trial shift
    quad_base_shift : array of floats
        Quadratic shift of each sub-profile, in units of the trial shift
    cached_cos : array of floats
        Cosine of the phase of each bin, repeated ``n`` times
    cached_sin : array of floats
        Sine of the phase of each bin, repeated ``n`` times
    """
    twopiphases = 2 * np.pi * np.arange(0, 1, 1 / nbin)

    cached_cos = np.zeros(n * nbin)
    cached_sin = np.zeros(n * nbin)
    for i in range(n):
        cached_cos[i * nbin : (i + 1) * nbin] = np.cos(twopiphases)
        cached_sin[i * nbin : (i + 1) * nbin] = np.sin(twopiphases)

    base_shift = np.linspace(-1, 1, nprof)
    quad_base_shift = base_shift**2
    return base_shift, quad_base_shift, cached_cos, cached_sin


@cached_njit(nogil=True, parallel=True)
def _fast_step(profiles, L, Q, linbinshifts, quabinshifts, nbin, n=2):
    nprof = profiles.shape[0]
    base_shift, quad_base_shift, cached_cos, cached_sin = _fast_step_constants(nprof, nbin, n)

    stats = np.zeros_like(L)
    repeated_profiles = np.hstack((profiles, profiles, profiles))

    for i in prange(linbinshifts.size):
        # This zeros needs to be here, not outside the parallel loop, or
        # the threads will try to write it all at the same time
        splat_prof = np.zeros(nbin)
        for j in range(quabinshifts.size):
            splat_prof = shift_and_sum(
                repeated_profiles,
                L[i, j],
                Q[i, j],
                splat_prof,
                base_shift,
                quad_base_shift,
            )
            local_stat = _z_n_fast_cached(splat_prof, cached_cos, cached_sin, n=n)
            stats[i, j] = local_stat

    return stats


@cached_njit(parallel=True)
def _fast_phase_fdot(ts, mean_f, mean_fdot=0):
    phases = ts * mean_f + 0.5 * ts * ts * mean_fdot
    return phases - np.floor(phases)


ONE_SIXTH = 1 / 6


@cached_njit(parallel=True)
def _fast_phase_fddot(ts, mean_f, mean_fdot=0, mean_fddot=0):
    tssq = ts * ts
    phases = ts * mean_f + 0.5 * tssq * mean_fdot + ONE_SIXTH * tssq * ts * mean_fddot
    return phases - np.floor(phases)


@cached_njit(parallel=True)
def _fast_phase(ts, mean_f):
    phases = ts * mean_f
    return phases - np.floor(phases)


class _FastSearchOnDevice:
    """Event data of the fast search, kept in the memory of the device for a whole search.

    The times, and the time slice (sub-profile) of each event, are the same at every
    step of `search_with_qffa`: they are copied to the device (e.g. the GPU) only once.
    Each step then computes the phases and the sub-profiles on the device, with the same
    results as the Numba code in `search_with_qffa_step`.

    Parameters
    ----------
    times : array of floats
        Sorted event times, centered as in `search_with_qffa`
    nbin : int
        Number of phase bins
    nprof : int
        Number of sub-profiles (time slices)

    Other Parameters
    ----------------
    use_gpu : bool, default False
        Use the GPU (requires CuPy and a CUDA device). Otherwise, run with NumPy.
    """

    def __init__(self, times, nbin, nprof, use_gpu=False):
        self.xp, self.to_device, self.to_host = _get_backend(use_gpu)
        self.nbin = nbin
        self.nprof = nprof
        times = np.asarray(times, dtype=np.double)
        lo, hi = times[0], times[-1]
        # Same arithmetic as the Numba 2D histogram over [times[0], times[-1]], so that
        # each event falls in the same slice. Events outside the range (i.e. the one on
        # the upper edge) are dropped
        slices = (times - lo) * (1 / ((hi - lo) / nprof))
        good = (slices >= 0) & (slices < nprof)
        self.times = self.to_device(times[good])
        self.slices = self.to_device(slices[good].astype(np.int32))
        # Constants of _fast_step on the device, by number of harmonics
        self._constants = {}

    def profiles(self, mean_f, mean_fdot=0, mean_fddot=0):
        """Compute the sub-profiles on the device.

        Parameters
        ----------
        mean_f : float
            Frequency used to compute the phases

        Other Parameters
        ----------------
        mean_fdot : float, default 0
            First frequency derivative
        mean_fddot : float, default 0
            Second frequency derivative

        Returns
        -------
        profiles : array
            Counts of shape ``(nprof, nbin)``, in the memory of the device
        """
        xp, ts, nbin, nprof = self.xp, self.times, self.nbin, self.nprof
        # Operation by operation as in _fast_phase*, so that rounding is the same
        if mean_fddot != 0:
            tssq = ts * ts
            phases = ts * mean_f + 0.5 * tssq * mean_fdot + ONE_SIXTH * tssq * ts * mean_fddot
        elif mean_fdot != 0:
            phases = ts * mean_f + 0.5 * ts * ts * mean_fdot
        else:
            phases = ts * mean_f
        phases -= xp.floor(phases)
        # A phase just below an integer can round to exactly 1.0, i.e. to phase bin nbin,
        # which the Numba histogram drops. These events go to an extra column of each
        # sub-profile, removed at the end
        phase_bins = (phases * (1 / (1 / nbin))).astype(np.int32)
        counts = xp.bincount(self.slices * (nbin + 1) + phase_bins, minlength=nprof * (nbin + 1))
        return xp.ascontiguousarray(counts.reshape(nprof, nbin + 1)[:, :nbin])

    def stats(self, profiles, L, Q, linbinshifts, quabinshifts, n=1):
        """Compute the Z^2 statistics of all trial shifts, as `_fast_step`.

        On the GPU, only the statistics are copied back to host memory.

        Parameters
        ----------
        profiles : array
            Sub-profiles returned by `profiles`
        L, Q, linbinshifts, quabinshifts : arrays of floats
            Linear and quadratic trial shifts, as in `search_with_qffa_step`

        Other Parameters
        ----------------
        n : int, default 1
            Number of harmonics

        Returns
        -------
        stats : `np.ndarray`
            Z^2 statistics, with the shape of ``L``, in host memory
        """
        if self.xp is np:
            # Numba implementation. Unsigned integers are also what the 2D histogram
            # gives, and make _fast_step fastest
            host_profiles = self.to_host(profiles).astype(np.uint64)
            return _fast_step(host_profiles, L, Q, linbinshifts, quabinshifts, self.nbin, n=n)

        if n not in self._constants:
            constants = _fast_step_constants(self.nprof, self.nbin, n)
            self._constants[n] = [self.to_device(c) for c in constants]
        stats = _fast_step_gpu(
            profiles,
            self.to_device(np.ascontiguousarray(L, dtype=np.double).ravel()),
            self.to_device(np.ascontiguousarray(Q, dtype=np.double).ravel()),
            *self._constants[n],
            n=n,
        )
        return self.to_host(stats).reshape(L.shape)


def search_with_qffa_step(
    times: np.double,
    mean_f: np.double,
    mean_fdot=0,
    mean_fddot=0,
    nbin=16,
    nprof=64,
    npfact=2,
    oversample=2,
    n=1,
    search_fdot=True,
    length=None,
    use_gpu=False,
) -> tuple[np.array, np.array, np.array]:
    """Single step of quasi-fast folding algorithm.

    The sub-profiles are shifted by up to ``npfact`` full cycles at the edges
    of the observation, in either direction. Phases are measured from the
    middle of the observation, so this covers a slice of ``4 * npfact / length``
    in frequency, sampled with ``oversample`` points per ``1 / length``. The
    frequency derivative axis is sampled with the same phase error at the
    edges, i.e. a step of ``4 / (oversample * length**2)``.

    Other Parameters
    ----------------
    length : float, default ``times[-1] - times[0]``
        Length of the observation. Pass the one used to space the sub-searches,
        so that they tile the band exactly.
    use_gpu : bool, default False
        Compute the sub-profiles and the statistics on the GPU (requires CuPy and a
        CUDA device). The results are identical.
    """
    device_search = None
    if use_gpu:
        device_search = _FastSearchOnDevice(times, nbin, nprof, use_gpu=True)
    return _search_with_qffa_step(
        times,
        mean_f,
        mean_fdot=mean_fdot,
        mean_fddot=mean_fddot,
        nbin=nbin,
        nprof=nprof,
        npfact=npfact,
        oversample=oversample,
        n=n,
        search_fdot=search_fdot,
        length=length,
        device_search=device_search,
    )


def _search_with_qffa_step(
    times,
    mean_f,
    mean_fdot=0,
    mean_fddot=0,
    nbin=16,
    nprof=64,
    npfact=2,
    oversample=2,
    n=1,
    search_fdot=True,
    length=None,
    device_search=None,
):
    """Single step of quasi-fast folding algorithm; see `search_with_qffa_step`.

    Other Parameters
    ----------------
    device_search : `_FastSearchOnDevice`, default None
        If given, compute the sub-profiles and the statistics with it (e.g. on the GPU),
        instead of with Numba on the CPU. It must have been created from ``times``.
    """
    # Assume times are sorted
    t1, t0 = times[-1], times[0]

    if length is None:
        length = t1 - t0

    # Without the upper end, which is the lower end of the next sub-search
    nshifts = max(int(np.rint(4 * oversample * npfact)), 1)
    linbinshifts = np.linspace(-nbin * npfact, nbin * npfact, nshifts, endpoint=False)
    if search_fdot:
        quabinshifts = np.linspace(-nbin * npfact, nbin * npfact, nshifts, endpoint=False)
    else:
        quabinshifts = np.array([0])

    dphi = 1 / nbin
    delta_t = length / 2
    bin_to_frequency = dphi / delta_t
    bin_to_fdot = 2 * dphi / delta_t**2

    L, Q = np.meshgrid(linbinshifts, quabinshifts, indexing="ij")

    if device_search is not None:
        profiles = device_search.profiles(mean_f, mean_fdot, mean_fddot)
        stats = device_search.stats(profiles, L, Q, linbinshifts, quabinshifts, n=n)
        return L * bin_to_frequency + mean_f, Q * bin_to_fdot + mean_fdot, stats

    if mean_fddot != 0:
        phases = _fast_phase_fddot(times, mean_f, mean_fdot, mean_fddot)
    elif mean_fdot != 0:
        phases = _fast_phase_fdot(times, mean_f, mean_fdot)
    else:
        phases = _fast_phase(times, mean_f)

    # One row per sub-profile. The copy makes rows contiguous in memory (the transpose
    # alone does not), which makes _fast_step about 35% faster
    profiles = np.ascontiguousarray(
        histogram2d(phases, times, range=[[0, 1], [times[0], times[-1]]], bins=(nbin, nprof)).T
    )

    stats = _fast_step(profiles, L, Q, linbinshifts, quabinshifts, nbin, n=n)

    return L * bin_to_frequency + mean_f, Q * bin_to_fdot + mean_fdot, stats


def search_with_qffa(
    times,
    f0,
    f1,
    fdot=0,
    fddot=0,
    nbin=16,
    nprof=None,
    npfact=2,
    oversample=2,
    n=1,
    search_fdot=True,
    t0=None,
    t1=None,
    silent=False,
    force_memmap=False,
    use_gpu=False,
):
    """'Quite fast folding' algorithm.

    Parameters
    ----------
    times : array of floats
        Arrival times of photons
    f0 : float
        Minimum frequency to search
    f1 : float
        Maximum frequency to search

    Other Parameters
    ----------------
    nbin : int
        Number of bins to divide the profile into
    nprof : int, default None
        number of slices of the dataset to use. If None, we use
        ``8 * nbin * npfact``. Motivation in the comments.
    npfact : int, default 2
        maximum "sliding" of the dataset, in phase.
    oversample : int, default 2
        Oversampling wrt the standard FFT delta f = 1/T: the frequency step is
        ``1 / (oversample * T)``, and the frequency derivative step is
        ``4 / (oversample * T**2)``, which gives the same phase error at the
        edges of the observation
    search_fdot : bool, default True
        Switch fdot search on or off
    t0 : float, default min(times)
        starting time
    t1 : float, default max(times)
        stop time
    use_gpu : bool, default False
        Run the search on the GPU (requires CuPy and a CUDA device). The events are
        copied to the GPU once; each step computes the sub-profiles and the statistics
        there, with results identical to the CPU.
    """
    if nprof is None:
        # total_delta_phi = 2 == dnu * T
        # In a single sub interval
        # delta_phi = dnu * t
        # with t = T / nprof
        # so dnu T / nprof < 1 / nbin, and
        # nprof > total_delta_phi * nbin to get all the signal inside one bin
        # in a given sub-integration
        nprof = 4 * 2 * nbin * npfact

    times = copy.deepcopy(times)

    if t0 is None:
        t0 = times.min()
    if t1 is None:
        t1 = times.max()
    meantime = (t1 + t0) / 2
    times -= meantime

    maxerr = check_phase_error_after_casting_to_double(np.max(times), f1, fdot)
    if maxerr > 1 / nbin / 10:
        warnings.warn(f"Maximum error on the phase expected when casting to double: {maxerr}")
        warnings.warn(
            "Casting to double produces non-negligible phase errors. "
            "Please use shorter light curves.",
            AstropyUserWarning,
        )

    times = times.astype(np.double)

    length = t1 - t0

    frequency = (f0 + f1) / 2

    # Step: npfact * 1 / T

    step = 4 * npfact / length

    niter = int(np.rint((f1 - f0) / step)) + 2

    allvalues = list(range(-(niter // 2), niter // 2))
    if allvalues == []:
        allvalues = [0]

    all_fgrid = None

    local_show_progress = show_progress
    if silent:

        def local_show_progress(x):
            return x

    # With the GPU, the events are copied to it once, for all the steps
    device_search = None
    if use_gpu:
        device_search = _FastSearchOnDevice(times, nbin, nprof, use_gpu=True)

    for ii, i in enumerate(local_show_progress(allvalues)):
        offset = step * i
        fdot_offset = 0

        mean_f = np.double(frequency + offset + 0.12 * step)
        mean_fdot = np.double(fdot + fdot_offset)
        mean_fddot = np.double(fddot)
        fgrid, fdotgrid, stats = _search_with_qffa_step(
            times,
            mean_f,
            mean_fdot=mean_fdot,
            mean_fddot=mean_fddot,
            nbin=nbin,
            nprof=nprof,
            npfact=npfact,
            oversample=oversample,
            n=n,
            search_fdot=search_fdot,
            length=length,
            device_search=device_search,
        )

        if all_fgrid is None:
            fgrid_shape = fgrid.shape
            all_fgrid_shape = (fgrid_shape[0] * len(allvalues), fgrid_shape[1])
            log.info(f"Initializing result arrays of shape {all_fgrid_shape}")
            if all_fgrid_shape[0] * all_fgrid_shape[1] > 1e7 or force_memmap:
                log.info(
                    "Large result arrays detected, using memory-mapped files to reduce "
                    "memory usage."
                )
                tmp_f = scratch_file_name()
                tmp_fdot = scratch_file_name()
                tmp_stat = scratch_file_name()
                all_fgrid = np.lib.format.open_memmap(
                    tmp_f, mode="w+", dtype=fgrid.dtype, shape=all_fgrid_shape
                )
                all_fdotgrid = np.lib.format.open_memmap(
                    tmp_fdot, mode="w+", dtype=fgrid.dtype, shape=all_fgrid_shape
                )
                all_stats = np.lib.format.open_memmap(
                    tmp_stat, mode="w+", dtype=fgrid.dtype, shape=all_fgrid_shape
                )
            else:
                all_fgrid = np.zeros(all_fgrid_shape)
                all_fdotgrid = np.zeros(all_fgrid_shape)
                all_stats = np.zeros(all_fgrid_shape)
        all_fgrid[ii * fgrid_shape[0] : (ii + 1) * fgrid_shape[0], :] = fgrid
        all_fdotgrid[ii * fdotgrid.shape[0] : (ii + 1) * fdotgrid.shape[0], :] = fdotgrid
        all_stats[ii * stats.shape[0] : (ii + 1) * stats.shape[0], :] = stats

    step = np.median(np.diff(all_fgrid[:, 0]))
    fdotstep = np.median(np.diff(all_fdotgrid[0]))
    if search_fdot:
        return (
            all_fgrid.T,
            all_fdotgrid.T,
            all_stats.T,
            step,
            fdotstep,
            length,
        )
    else:
        return all_fgrid.T[0], all_stats.T[0], step, length


def search_with_ffa(times, f0, f1, nbin=16, n=1, t0=None, t1=None, use_gpu=False):
    """Fast Folding Algorithm search over a range of trial periods.

    Parameters
    ----------
    times : array of floats
        Arrival times of photons
    f0 : float
        Minimum frequency to search
    f1 : float
        Maximum frequency to search

    Other Parameters
    ----------------
    nbin : int
        Number of bins to divide the profile into
    n : int, default 1
        The ``n`` in the Z^2_n statistics used to score each trial period
    t0 : float, default min(times)
        starting time
    t1 : float, default max(times)
        stop time
    use_gpu : bool, default False
        Compute the histogram on the GPU (requires CuPy and a CUDA device)
    """
    if t0 is None:
        t0 = times[0]
    if t1 is None:
        t1 = times[-1]

    length = float(t1 - t0)

    p0 = 1 / f1
    p1 = 1 / f0
    dt = p0 / nbin
    counts = histogram(
        (times - t0).astype(np.double),
        range=[0, length],
        bins=int(np.rint(length / dt)),
        use_gpu=use_gpu,
    )
    bin_periods, stats = ffa_search(counts, dt, p0, p1, z_n_n=n)
    return 1 / bin_periods, stats, None, length


def _counts_and_variances(lc):
    """Get the counts in each bin of a light curve, and their variances (squared errors).

    The variances are None if the light curve contains photon counts: then, they are equal to
    the counts. Bins with no valid value or error bar, that can be present outside the good
    time intervals, are set to 0, so that they are ignored.

    Examples
    --------
    >>> from stingray.lightcurve import Lightcurve
    >>> lc = Lightcurve([1, 2], [3, 4], dt=1, gti=[[0.5, 2.5]])
    >>> counts, variances = _counts_and_variances(lc)
    >>> assert np.array_equal(counts, [3, 4]) and variances is None
    >>> lc = Lightcurve([1, 2], [3, np.nan], err=[2, 1], err_dist="gauss", dt=1, gti=[[0.5, 1.5]])
    >>> counts, variances = _counts_and_variances(lc)
    >>> assert np.array_equal(counts, [3, 0]) and np.array_equal(variances, [4, 0])
    """
    counts = np.asarray(lc.counts, dtype=float)
    good = np.isfinite(counts)
    if getattr(lc, "err_dist", "poisson").lower() == "poisson":
        return np.where(good, counts, 0), None

    variances = np.asarray(lc.counts_err, dtype=float) ** 2
    good &= np.isfinite(variances)
    if not np.any(variances[good] > 0):
        warnings.warn("The light curve has no error bars. Assuming that it contains photon counts.")
        return np.where(np.isfinite(counts), counts, 0), None
    return np.where(good, counts, 0), np.where(good, variances, 0)


def folding_search(
    events,
    fmin,
    fmax,
    step=None,
    func=epoch_folding_search,
    oversample=2,
    fdotmin=0,
    fdotmax=0,
    fdotstep=None,
    expocorr=False,
    weights=None,
    **kwargs,
):
    """Search for pulsations around a given frequency, folding the data at each trial value.

    Parameters
    ----------
    events : :class:`stingray.events.EventList` or :class:`stingray.lightcurve.Lightcurve`
        The input data. If it is a light curve with error bars that are not those of photon
        counts, for example because the background was subtracted, the search uses them.
    fmin, fmax : float
        Minimum and maximum frequency to search

    Other Parameters
    ----------------
    step : float
        Frequency step. Default: 1 / ``oversample`` / observation length
    func : function
        The search function: ``epoch_folding_search`` or ``z_n_search``
    oversample : float
        Trial values per independent frequency
    fdotmin, fdotmax, fdotstep : float
        Minimum, maximum and step of the frequency derivative
    expocorr : bool
        Correct for the exposure of the profile bins
    weights : array of floats
        A weight for each photon, for example the probability that it comes from the
        source. The noise in each bin of the profile is the square root of the sum of the
        squared weights (Kerr 2011, ApJ, 732, 38).
    **kwargs : dict
        Other arguments of ``func``
    """
    times = (events.time - events.gti[0, 0]).astype(np.float64)
    if weights is not None:
        kwargs["variances"] = weights**2
    elif hasattr(events, "counts"):
        weights, kwargs["variances"] = _counts_and_variances(events)
    else:
        weights = 1

    length = times[-1]

    if step is None:
        step = 1 / oversample / length
    if fdotstep is None:
        fdotstep = 1 / oversample / length**2
    gti = None
    if expocorr:
        gti = (events.gti - events.gti[0, 0]).astype(np.float64)

    # epsilon is needed if fmin == fmax
    epsilon = 1e-8 * step
    trial_freqs = np.arange(fmin, fmax + epsilon, step)
    fdotepsilon = 1e-2 * fdotstep
    trial_fdots = np.arange(fdotmin, fdotmax + fdotepsilon, fdotstep)
    if len(trial_fdots) > 1:
        log.info(f"Searching {len(trial_freqs)} frequencies and {len(trial_fdots)} fdots")
    else:
        log.info(f"Searching {len(trial_freqs)} frequencies")

    results = func(
        times,
        trial_freqs,
        fdots=trial_fdots,
        expocorr=expocorr,
        gti=gti,
        weights=weights,
        **kwargs,
    )
    if len(results) == 2:
        frequencies, stats = results
        return frequencies, stats, step, length
    elif len(results) == 3:
        frequencies, fdots, stats = results
        return frequencies, fdots, stats, step, fdotstep, length


def _cell_edges(centers, width):
    """Edges of the cells around ``centers``, as ``pcolormesh(shading="nearest")`` would place them.

    With a single center there is no neighbor to place the edges from, so the
    cell gets the given ``width``.

    Examples
    --------
    >>> assert np.allclose(_cell_edges(np.array([1.0, 2.0, 4.0]), 1), [0.5, 1.5, 3, 5])
    >>> assert np.allclose(_cell_edges(np.array([10.0]), 4), [8, 12])
    """
    centers = np.asarray(centers, dtype=float)
    if centers.size == 1:
        return np.array([centers[0] - width / 2, centers[0] + width / 2])
    mids = (centers[1:] + centers[:-1]) / 2
    return np.concatenate([[2 * centers[0] - mids[0]], mids, [2 * centers[-1] - mids[-1]]])


def dyn_folding_search(
    events,
    fmin,
    fmax,
    step=None,
    func=epoch_folding_search,
    oversample=2,
    time_step=128,
    outfile="Dyn.png",
    weights=None,
    **kwargs,
):
    """Run a folding search in consecutive chunks of an observation.

    If the search fails in a chunk, for example because there are no photons, there is a
    warning, and the statistics of this chunk are NaN.

    Other Parameters
    ----------------
    outfile : str
        Where to save the dynamical search image. Defaults to ``Dyn.png`` in
        the current directory.
    weights : array of floats
        A weight for each photon. See :func:`folding_search`.
    """
    import matplotlib.pyplot as plt

    if step is None:
        step = 1 / oversample / time_step

    variances = None
    if weights is not None:
        variances = weights**2
    elif hasattr(events, "counts"):
        weights, variances = _counts_and_variances(events)

    gti = np.copy(events.gti)
    length = np.diff(gti, axis=1)

    if not np.any(length > time_step):
        gti = np.array([[gti[0, 0], gti[-1, 1]]])

    start, stop = time_intervals_from_gtis(gti, time_step)

    stats = []
    failures = []

    # The trial grid is the same for every chunk. Naming it here also means
    # ``frequencies`` is bound even if every single chunk fails below.
    trial_freqs = np.arange(fmin, fmax, step)
    frequencies = trial_freqs

    for st, sp in zip(start, stop):
        good = (events.time >= st) & (events.time < sp)
        times_filt = events.time[good]
        if weights is not None:
            kwargs["weights"] = weights[good]
            kwargs["variances"] = None if variances is None else variances[good]

        try:
            results = func(times_filt, trial_freqs, **kwargs)
            frequencies, stat = results
            stats.append(stat)
        except Exception as e:
            log.debug(traceback.format_exc())
            failures.append(f"{type(e).__name__}: {e}")
            stats.append(np.full(len(trial_freqs), np.nan))
    if failures:
        # The most common reason is that there are no photons
        warnings.warn(
            f"The search failed in {len(failures)} of {len(start)} intervals, that are empty in "
            f"{outfile}. Reasons: {'; '.join(dict.fromkeys(failures))}"
        )
    times = (start + stop) / 2
    fig = plt.figure("Dynamical search")
    # Explicit cell edges: Matplotlib refuses to guess them when there is a
    # single time chunk
    plt.pcolormesh(
        _cell_edges(frequencies, step),
        _cell_edges(times, time_step),
        np.array(stats).astype(float),
        shading="flat",
    )
    plt.xlabel("Frequency")
    plt.ylabel("Time")
    plt.savefig(outfile)
    plt.close(fig)
    return times, frequencies, np.array(stats)


def print_qffa_results(best_cand_table):
    newtable = copy.deepcopy(best_cand_table)
    good = ~np.isnan(newtable["pulse_amp"])
    if len(newtable[good]) == 0:
        print("No pulsations found. Best candidate and upper limit:")
        good = 0
        newtable["Pulsed amplitude (%)"] = [
            f"<{a:.2f} (3 sigma)" for a in newtable["pulse_amp_ul_3sigma"]
        ]
    else:
        print("Best candidate(s):")
        newtable["Pulsed amplitude (%)"] = [
            f"{amp:.2f} -{amp - low:.2f} +{high - amp:.2f}"
            for (amp, low, high) in zip(
                newtable["pulse_amp"],
                newtable["pulse_amp_low_1sigma"],
                newtable["pulse_amp_high_1sigma"],
            )
        ]

    amplitudes = ["Pulsed amplitude (%)"]
    if np.all(np.isfinite(newtable["exposure"])):
        # From percent to counts per second
        factor = newtable["ncounts"] / newtable["exposure"] / 100
        if np.isscalar(good):
            newtable["Pulsed amplitude (ct/s)"] = [
                f"<{a:.3g} (3 sigma)" for a in newtable["pulse_amp_ul_3sigma"] * factor
            ]
        else:
            newtable["Pulsed amplitude (ct/s)"] = [
                f"{amp:.3g} -{amp - low:.2g} +{high - amp:.2g}"
                for (amp, low, high) in zip(
                    newtable["pulse_amp"] * factor,
                    newtable["pulse_amp_low_1sigma"] * factor,
                    newtable["pulse_amp_high_1sigma"] * factor,
                )
            ]
        amplitudes.append("Pulsed amplitude (ct/s)")

    columns = ["mjd", "f", "fdot", "fddot", "power", "p_ntrial_adj", *amplitudes]
    if "p_value" in newtable.colnames:
        # A targeted search: what matters is the distance from the expected
        # solution and the significance once that is paid for
        columns = [
            "mjd",
            "f",
            "f_offset",
            "fdot",
            "power",
            "ntrial_eff",
            "p_value",
            "p_value_best",
            *amplitudes,
        ]
    # ``good`` is a mask when there are detections and the index of the best
    # candidate otherwise; wrap the latter so we always print a Table
    selected = newtable[columns]
    selected = selected[[good]] if np.isscalar(good) else selected[good]
    selected.pprint_all()


def _contains_higher_peak(values, region, idx):
    """Check if a region contains a peak that is higher than the one at ``idx``.

    ``idx`` does not need to be exactly on the top of its peak: in targeted searches,
    the candidate can be a few cells away. So, we first climb to the top.

    Parameters
    ----------
    values : array
        The values, in one or two dimensions
    region : array of bool
        The cells of the region. Same shape as ``values``
    idx : tuple of int
        The position of the candidate. It has to be inside the region

    Examples
    --------
    >>> values = np.array([0, 2, 3, 1, 4, 0])
    >>> assert _contains_higher_peak(values, values > 0, (1,))
    >>> assert not _contains_higher_peak(values, values > 0, (4,))
    >>> assert not _contains_higher_peak(values, np.arange(6) < 4, (1,))
    """
    values = np.where(region, values, -np.inf)
    while True:
        start = [max(i - 1, 0) for i in idx]
        around = values[tuple(slice(s, i + 2) for s, i in zip(start, idx))]
        if around.max() <= values[idx]:
            break
        step = np.unravel_index(np.argmax(around), around.shape)
        idx = tuple(int(s + i) for s, i in zip(start, step))
    return bool(values.max() > values[idx])


def _crop_to_region(mask):
    """Cut the smallest rectangle that contains all the ``True`` cells of a mask.

    Examples
    --------
    >>> mask = np.zeros((5, 6), dtype=bool)
    >>> mask[1, 2] = mask[3, 3] = True
    >>> region, row0, col0 = _crop_to_region(mask)
    >>> assert region.shape == (3, 2)
    >>> assert (row0, col0) == (1, 2)
    """
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    region = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    return region, int(rows[0]), int(cols[0])


def _region_above_level(image, level, row, col):
    """Find the cells above a level that are connected to a given cell.

    Two cells are connected if they have a side in common. If they only touch at a
    corner, they are connected if the mean of the four cells around that corner is above
    the level (the same rule used to draw contours).

    Parameters
    ----------
    image : 2-D array
        The image
    level : float
        The level
    row, col : int
        The position of the starting cell. It has to be above the level

    Returns
    -------
    region : 2-D array of bool
        The cells of the region, in the smallest rectangle that contains them
    row0, col0 : int
        The position in the image of the first cell of the rectangle
    """
    # Slow to import, and only needed here
    from scipy.ndimage import label as label_regions
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    # First, a quick selection that ignores the rule about the corners. The rest of the
    # calculation only uses this part of the image, that is usually very small.
    labels, _ = label_regions(image > level, structure=np.ones((3, 3)))
    mask, row0, col0 = _crop_to_region(labels == labels[row, col])
    image = image[row0 : row0 + mask.shape[0], col0 : col0 + mask.shape[1]]

    labels, n_labels = label_regions(mask)
    if n_labels > 1:
        a, b, c, d = labels[:-1, :-1], labels[1:, 1:], labels[:-1, 1:], labels[1:, :-1]
        mean = (image[:-1, :-1] + image[1:, 1:] + image[:-1, 1:] + image[1:, :-1]) / 4
        joined = mean > level
        first = np.concatenate([p[joined & (p > 0) & (q > 0)] for p, q in ((a, b), (c, d))])
        second = np.concatenate([q[joined & (p > 0) & (q > 0)] for p, q in ((a, b), (c, d))])
        links = coo_array((np.ones(first.size), (first, second)), shape=(n_labels + 1,) * 2)
        _, group = connected_components(links, directed=False)
        # The background (0) is never linked to anything
        labels = group[labels]
    region, row1, col1 = _crop_to_region(labels == labels[row - row0, col - col0])
    return region, row0 + row1, col0 + col1


def get_xy_boundaries_from_level(x, y, image, level, x0, y0):
    """Calculate boundaries of peaks in image.

    The boundaries are the limits of the region above the level that contains the
    peak: the extremes of the contour drawn at that level around the peak.

    They are NaN (not defined) if the peak is not above the level, or if the same region
    also contains a higher peak. If the region arrives at the edge of the image, the limit
    on that side is NaN, because it is somewhere outside the image. The other limits
    are valid for the values of ``x`` and ``y`` in the image.

    Parameters
    ----------
    x, y : array-like
        The coordinates of the image: ``x`` increases along the columns, and ``y`` along
        the rows. They can be one-dimensional, or come from ``np.meshgrid``
    image : 2-D array
        The image containing peaks
    level : float
        The level at which boundaries will be traced
    x0, y0 : float
        The local maximum around which the boundary has to be drawn

    Returns
    -------
    min_x, max_x, min_y, max_y : float
        The boundaries

    Examples
    --------
    >>> x = np.linspace(-10, 10, 1000)
    >>> y = np.linspace(-10, 10, 1000)
    >>> X, Y = np.meshgrid(x, y)
    >>> Z = Z = np.sinc(np.sqrt(X**2 + Y**2))**2 + np.sinc(np.sqrt((X - 5)**2 + Y**2))**2
    >>> vals = get_xy_boundaries_from_level(X, Y, Z, 0.5, 0, 0)
    >>> assert np.allclose(np.abs(vals), 0.44, atol=0.1)
    """
    x, y, image = np.asarray(x), np.asarray(y), np.asarray(image)
    if x.ndim > 1:
        x = x[0]
    if y.ndim > 1:
        y = y[:, 0]
    row, col = int(np.argmin(np.abs(y - y0))), int(np.argmin(np.abs(x - x0)))
    if not image[row, col] > level:
        return (np.nan,) * 4

    region, row0, col0 = _region_above_level(image, level, row, col)
    n_rows, n_cols = region.shape
    box = image[row0 : row0 + n_rows, col0 : col0 + n_cols]
    if _contains_higher_peak(box, region, (row - row0, col - col0)):
        return (np.nan,) * 4

    def limit(coord, along, line, inside, outside):
        """Interpolate between the last cells of the region and the first cells outside."""
        if not 0 <= outside < coord.size:
            return np.nan
        val_in, val_out = along[line, inside], along[line, outside]
        fraction = (val_in - level) / (val_in - val_out)
        crossing = coord[inside] + fraction * (coord[outside] - coord[inside])
        return float(crossing.max() if outside > inside else crossing.min())

    # The extremes of the contour are next to the first and last row and column of the region
    col1, row1 = col0 + n_cols - 1, row0 + n_rows - 1
    first_col, last_col = (row0 + np.flatnonzero(region[:, i]) for i in (0, -1))
    first_row, last_row = (col0 + np.flatnonzero(region[i]) for i in (0, -1))
    return (
        limit(x, image, first_col, col0, col0 - 1),
        limit(x, image, last_col, col1, col1 + 1),
        limit(y, image.T, first_row, row0, row0 - 1),
        limit(y, image.T, last_row, row1, row1 + 1),
    )


def get_boundaries_from_level(x, y, level, x0):
    """Calculate boundaries of peak in x-y plot.

    The boundaries are the last points above the level, on the two sides of the peak. If
    there are none on one side, because the peak is narrower than the distance between
    points, the limit is calculated with a linear interpolation.

    They are NaN (not defined) if the peak is not above the level, or if there is a higher
    peak between the boundaries. If the values are above the level until the first or
    the last point, the limit on that side is NaN.

    Parameters
    ----------
    x, y : array-like
        The x and y values
    level : float
        The level at which boundaries will be traced
    x0 : float
        The local maximum around which the boundary has to be drawn

    Returns
    -------
    min_x, max_x : float
        The boundaries

    Examples
    --------
    >>> x = np.linspace(-10, 10, 1000)
    >>> y = np.sinc(x)**2 + np.sinc((x - 5))**2
    >>> vals = get_boundaries_from_level(x, y, 0.5, 0)
    >>> assert np.allclose(np.abs(vals), 0.44, atol=0.1)
    """
    x, y = np.asarray(x), np.asarray(y)
    max_idx = int(np.argmin(np.abs(x - x0)))
    if not y[max_idx] > level:
        return np.nan, np.nan

    below = np.flatnonzero(~(y > level))
    n_before = np.searchsorted(below, max_idx)
    # The first points that are not above the level, on the two sides
    start = below[n_before - 1] if n_before > 0 else -1
    stop = below[n_before] if n_before < below.size else y.size

    interval = y[start + 1 : stop]
    if _contains_higher_peak(interval, np.ones(interval.size, bool), (max_idx - start - 1,)):
        return np.nan, np.nan

    def limit(outside, last):
        if not 0 <= outside < y.size:
            return np.nan
        if last != max_idx:
            return x[last]
        fraction = (y[last] - level) / (y[last] - y[outside])
        return x[last] + fraction * (x[outside] - x[last])

    return limit(start, start + 1), limit(stop, stop - 1)


def _qffa_naive_ntrial(stat, oversample):
    """Number of resolution elements covered by a fast search plane.

    A resolution element is 1/T in frequency and 4/T^2 in frequency derivative
    (the same phase error at the edges of the observation), and the fast search
    samples both with ``oversample`` points per element.

    Parameters
    ----------
    stat : array
        The statistic plane, of shape ``(n_fdot, n_freq)`` or ``(n_freq,)``
    oversample : float or None
        Grid points per resolution element. ``None`` counts every point

    Returns
    -------
    ntrial : int
        The naive number of trials, at least 1
    """
    stat = np.asarray(stat)
    if oversample is None:
        return max(stat.size, 1)
    search_fdot = stat.ndim > 1 and stat.shape[0] > 1
    n_axes = 2 if search_fdot else 1
    return max(int(stat.size / oversample**n_axes), 1)


def _targeted_best_candidates(input_ef_periodogram, p_corr, p_best, epsilon_det, n_cands):
    """Best candidates of a search that was given a known ephemeris.

    When the search detects something, the most interesting candidate is the
    most significant one *after* the trials correction, which need not be the
    tallest peak: a modest peak sitting on the expected solution beats a taller
    one at the other end of the band.

    When nothing is detected, that same ranking is useless: with no peak
    anywhere, it simply returns whatever noise happens to lie closest to the
    expected frequency, where a single trial is charged. That point can have a
    statistic of 2 or 3, too low to mean anything at all. The tallest peak of
    the plane is reported instead, exactly as a blind search would, so that the
    upper limit quoted with it is the one the data really imply.

    Parameters
    ----------
    input_ef_periodogram : :class:`EFPeriodogram`
        Epoch folding periodogram object
    p_corr : :class:`np.array`
        Corrected p-value of every cell of the search plane
    p_best : :class:`np.array`
        Same, also paying for having picked the best candidate
    epsilon_det : float
        False alarm probability below which a candidate counts as detected
    n_cands : int
        Number of candidates to return

    Returns
    -------
    idxs : list of tuples
        Indices of the candidates, best first
    """
    if np.any(p_best < epsilon_det):
        image = -np.log10(np.clip(p_corr, 1e-300, 1.0))
    else:
        image = np.asarray(input_ef_periodogram.stat)

    return find_peaks_in_image(image, n=n_cands)


def _number_of_segments(times, segment_size):
    """Number of segments averaged by a folding search, given sorted ``times``.

    It follows the same rules as ``stingray.pulse.search``: the last segment can be shorter, and
    the segments where the photons cover less than 20% of the length are ignored.
    """
    times = np.asarray(times - times[0], dtype=float)
    segment_size = min(segment_size, times[-1])
    starts = np.arange(0, times[-1], segment_size)
    first = np.searchsorted(times, starts)
    last = np.append(first[1:], times.size) - 1
    covered = times[last] - times[np.minimum(first, times.size - 1)]
    return max(np.count_nonzero((last >= first) & (covered >= 0.2 * segment_size)), 1)


def _pulsed_amplitude_interval(input_ef_periodogram, power, nsigma):
    """Interval on the pulsed amplitude (in percent), given the power of a candidate.

    The power contains signal and noise. The interval contains the signals that can give this
    power when added to noise: see :func:`stingray.stats.signal_power_interval`, and the page
    "Significance of pulsation searches" of the documentation.

    Parameters
    ----------
    input_ef_periodogram : :class:`EFPeriodogram`
        Epoch folding periodogram object
    power : float
        The value of the statistic

    Other Parameters
    ----------------
    nsigma : float
        The confidence level, in Gaussian standard deviations. The interval is two-sided, and
        its upper end is the one-sided ``nsigma`` upper limit. If 0, the two ends are the same,
        and they are the best estimate of the amplitude.

    Returns
    -------
    low, high : float
        The ends of the interval
    """
    from scipy.stats import norm

    if input_ef_periodogram.kind == "Z2n":
        half_dof = input_ef_periodogram.N
    else:
        half_dof = (input_ef_periodogram.nbin - 1) / 2

    # If the statistic is the average of M segments, their sum is the one that corresponds to the
    # total number of photons.
    n_ave = int(getattr(input_ef_periodogram, "M", 1) or 1)
    interval = signal_power_interval(
        float(power) * n_ave, n=half_dof * n_ave, c=1 - 2 * norm.sf(nsigma)
    )
    return tuple(100 * a_from_ssig(ssig, input_ef_periodogram.ncounts) for ssig in interval)


def _analyze_qffa_results(input_ef_periodogram, fname=None):
    """Search best candidates in a quasi-fast-folding search.

    This function searches the (typically) 2-d search plane from
    a QFFA search and finds the best five candidates.
    For the best candidate, it calculates

    Parameters
    ----------
    input_ef_periodogram : :class:`EFPeriodogram`
        Epoch folding periodogram object
    """
    if not hasattr(input_ef_periodogram, "M") or input_ef_periodogram.M is None:
        input_ef_periodogram.M = 1

    oversample = getattr(input_ef_periodogram, "oversample", None)
    ntrial_naive = _qffa_naive_ntrial(input_ef_periodogram.stat, oversample)
    ntrial = ntrial_naive
    stat_shape = np.shape(input_ef_periodogram.stat)
    if input_ef_periodogram.kind == "Z2n" and oversample is not None:
        # Neighbouring points of an oversampled grid are correlated, but each
        # resolution element still holds more than one trial: use the Monte
        # Carlo calibration
        ntrial = qffa_calibrated_ntrial(
            ntrial_naive,
            nharm=int(input_ef_periodogram.N),
            oversample=oversample,
            search_fdot=len(stat_shape) > 1 and stat_shape[0] > 1,
        )
    epsilon_det = 0.001
    # Stingray wants an integer number of trials: round up, to stay conservative
    ntrial_int = int(np.ceil(ntrial))
    if input_ef_periodogram.kind == "Z2n":
        ndof = input_ef_periodogram.N - 1
        detlev = z2_n_detection_level(
            epsilon=epsilon_det,
            n=int(input_ef_periodogram.N),
            ntrial=ntrial_int,
            n_summed_spectra=int(input_ef_periodogram.M),
        )
        nbin = max(
            16,
            input_ef_periodogram.N * 8,
            input_ef_periodogram.nbin if input_ef_periodogram.nbin is not None else 1,
        )
        label = "$" + "Z^2_{" + f"{input_ef_periodogram.N}" + "}$"
    else:
        ndof = input_ef_periodogram.nbin
        detlev = fold_detection_level(
            nbin=int(input_ef_periodogram.nbin), epsilon=epsilon_det, ntrial=ntrial_int
        )
        nbin = max(16, input_ef_periodogram.nbin)
        label = rf"$\chi^2_{ndof}$ Stat"
    n_cands = 5
    p_corr, n_eff, p_best = _prior_corrected_p_values(input_ef_periodogram, ntrial)
    if p_corr is None:
        best_cands = find_peaks_in_image(input_ef_periodogram.stat, n=n_cands)
    else:
        best_cands = _targeted_best_candidates(
            input_ef_periodogram, p_corr, p_best, epsilon_det, n_cands
        )

    fddot = 0
    if hasattr(input_ef_periodogram, "fddots") and input_ef_periodogram.fddots is not None:
        fddot = input_ef_periodogram.fddots

    names = [
        "fname",
        "mjd",
        "power",
        "f",
        "f_err_n",
        "f_err_p",
        "fdot",
        "fdot_err_n",
        "fdot_err_p",
        "fddot",
        "power_cl_0.9",
        "pulse_amp",
        "pulse_amp_err",
        "pulse_amp_low_1sigma",
        "pulse_amp_high_1sigma",
        "pulse_amp_low_3sigma",
        "pulse_amp_high_3sigma",
        "pulse_amp_ul_3sigma",
        "ncounts",
        "exposure",
        "f_idx",
        "fdot_idx",
        "fddot_idx",
    ]
    dtype = [str] + [float] * 19 + [int] * 3
    # Single-trial probability, and corrected with the naive and calibrated
    # number of trials of the blind search
    names += ["p_1trial", "p_ntrial", "p_ntrial_adj"]
    dtype += [float] * 3
    if p_corr is not None:
        names += ["f_offset", "fdot_offset", "ntrial_eff", "p_value", "p_value_best"]
        dtype += [float] * 5

    # Not defined in files made by old versions, and in searches with weights
    exposure = getattr(input_ef_periodogram, "exposure", None)

    best_cand_table = Table(names=names, dtype=dtype)
    best_cand_table["power"].info.format = ".2f"
    best_cand_table["power_cl_0.9"].info.format = ".2f"
    best_cand_table["fdot"].info.format = ".2e"
    best_cand_table["fddot"].info.format = "g"
    for name in names:
        if name.startswith("pulse_amp"):
            best_cand_table[name].info.format = ".2f"
    for name in ("p_1trial", "p_ntrial", "p_ntrial_adj"):
        best_cand_table[name].info.format = ".2e"
    if p_corr is not None:
        best_cand_table["f_offset"].info.format = ".3e"
        best_cand_table["fdot_offset"].info.format = ".2e"
        best_cand_table["ntrial_eff"].info.format = ".1f"
        best_cand_table["p_value"].info.format = ".2e"
        best_cand_table["p_value_best"].info.format = ".2e"

    for i, idx in enumerate(best_cands):
        f_idx = fdot_idx = fddot_idx = 0
        if len(input_ef_periodogram.stat.shape) > 1 and input_ef_periodogram.stat.shape[0] > 1:
            # ``search_with_qffa`` returns transposed grids: axis 0 runs over
            # fdot, axis 1 over frequency. ``f_idx`` is therefore the row to
            # cut along to get the stat-vs-frequency curve, and ``fdot_idx``
            # the column giving the stat-vs-fdot curve. ``plot.py`` reads the
            # ``f_idx``/``fdot_idx`` table columns with the same convention.
            f_idx, fdot_idx = idx
            allfreqs = input_ef_periodogram.freq[f_idx, :]
            allfdots = input_ef_periodogram.fdots[:, fdot_idx]
            allstats_f = input_ef_periodogram.stat[f_idx, :]
            allstats_fdot = input_ef_periodogram.stat[:, fdot_idx]
            f, fdot = (
                input_ef_periodogram.freq[f_idx, fdot_idx],
                input_ef_periodogram.fdots[f_idx, fdot_idx],
            )
            max_stat = input_ef_periodogram.stat[f_idx, fdot_idx]
            sig_e1_m, _ = power_confidence_limits(max_stat, c=0.68, n=input_ef_periodogram.N)
            if max_stat < sig_e1_m:
                # Only add one candidate
                fmin = fmax = fdotmin = fdotmax = np.nan
            else:
                fmin, fmax, fdotmin, fdotmax = get_xy_boundaries_from_level(
                    input_ef_periodogram.freq,
                    input_ef_periodogram.fdots,
                    input_ef_periodogram.stat,
                    sig_e1_m,
                    f,
                    fdot,
                )
        elif len(input_ef_periodogram.stat.shape) == 1:
            # ``find_peaks_in_image`` gives one index per axis, so a one-dimensional
            # grid yields a one-element array. Everything downstream indexes with it
            # and calls ``float()`` on the result, which NumPy 2.4 refuses unless the
            # index was a scalar in the first place.
            f_idx = int(np.ravel(idx)[0])
            allfreqs = input_ef_periodogram.freq
            allstats_f = input_ef_periodogram.stat
            f = input_ef_periodogram.freq[f_idx]
            max_stat = input_ef_periodogram.stat[f_idx]
            sig_e1_m, _ = power_confidence_limits(max_stat, c=0.68, n=input_ef_periodogram.N)
            fmin, fmax = get_boundaries_from_level(
                input_ef_periodogram.freq, input_ef_periodogram.stat, sig_e1_m, f
            )
            fdot = fdotmin = fdotmax = 0
            allfdots = None
            allstats_fdot = None
        else:
            raise ValueError("Did not understand stats shape.")

        if input_ef_periodogram.ncounts is None:
            continue

        # A targeted search pays fewer trials, so it uses its own, lower
        # threshold: what counts is the corrected p-value, not the blind
        # detection level. The candidate is the best of the plane, so it also
        # pays for having been picked.
        idx_tuple = None
        detected = max_stat >= detlev
        if p_corr is not None:
            idx_tuple = (f_idx, fdot_idx) if p_corr.ndim > 1 else f_idx
            detected = p_best[idx_tuple] < epsilon_det

        # The lower end of a two-sided 90% interval, used by plot.py for the contour
        sig_0, _ = power_confidence_limits(max_stat, c=0.90, n=input_ef_periodogram.N)
        amp = amp_err = amp_ul = np.nan
        amp_1sigma = amp_3sigma = (np.nan, np.nan)
        if not detected:
            _, amp_ul = _pulsed_amplitude_interval(input_ef_periodogram, max_stat, 3)
        else:
            amp, _ = _pulsed_amplitude_interval(input_ef_periodogram, max_stat, 0)
            amp_1sigma = _pulsed_amplitude_interval(input_ef_periodogram, max_stat, 1)
            amp_3sigma = _pulsed_amplitude_interval(input_ef_periodogram, max_stat, 3)
            amp_err = (amp_1sigma[1] - amp_1sigma[0]) / 2

        row = [
            input_ef_periodogram.filename,
            input_ef_periodogram.pepoch,
            max_stat,
            f,
            fmin - f,
            fmax - f,
            fdot,
            fdotmin - fdot,
            fdotmax - fdot,
            fddot,
            sig_0,
            amp,
            amp_err,
            *amp_1sigma,
            *amp_3sigma,
            amp_ul,
            input_ef_periodogram.ncounts,
            np.nan if exposure is None else exposure,
            f_idx,
            fdot_idx,
            fddot_idx,
        ]
        # Stingray may return a one-element array for a scalar statistic
        p_1trial = float(np.ravel(_qffa_single_trial_p(input_ef_periodogram, max_stat))[0])
        row += [
            p_1trial,
            float(prior_corrected_p_value(p_1trial, ntrial_naive)),
            float(prior_corrected_p_value(p_1trial, ntrial)),
        ]
        if p_corr is not None:
            row += [
                f - input_ef_periodogram.known_freq,
                fdot - input_ef_periodogram.known_fdot,
                float(n_eff[idx_tuple]),
                float(p_corr[idx_tuple]),
                float(p_best[idx_tuple]),
            ]
        best_cand_table.add_row(row)

        if not detected:
            # Only add one candidate
            continue

        if fname is not None:
            Table({"freq": allfreqs, "stat": allstats_f}).write(
                f"{fname.replace(HEN_FILE_EXTENSION, '')}_cand_{n_cands - i - 1}_fdot{fdot}.csv",
                overwrite=True,
                format="ascii",
            )
        if allfdots is None:
            continue

        if fname is not None:
            Table({"fdot": allfdots, "stat": allstats_fdot}).write(
                f"{fname.replace(HEN_FILE_EXTENSION, '')}_cand_{n_cands - i - 1}_f{f}.dat",
                overwrite=True,
                format="ascii",
            )

    print_qffa_results(best_cand_table)
    best_cand_table.meta.update(
        dict(
            nbin=nbin,
            ndof=ndof,
            label=label,
            filename=None,
            detlev=detlev,
            ntrial_naive=ntrial_naive,
            ntrial=ntrial,
        )
    )
    if (
        hasattr(input_ef_periodogram, "filename")
        and input_ef_periodogram.filename is not None
        and os.path.exists(input_ef_periodogram.filename)
    ):
        best_cand_table.meta["filename"] = input_ef_periodogram.filename
    return best_cand_table


def analyze_qffa_results(fname):
    """Search best candidates in a quasi-fast-folding search.

    This function searches the (typically) 2-d search plane from
    a QFFA search and finds the best five candidates.
    For the best candidate, it calculates

    Parameters
    ----------
    fname : str or :class:`EFPeriodogram`
        File containing the folding search results, or epoch folding periodogram object
    """
    ef = load_folding(fname)

    best_cand_table = _analyze_qffa_results(ef, fname=fname)

    best_cand_table.write(fname + "_best_cands.csv", overwrite=True)
    return ef, best_cand_table


def load_searched_events(ef, other_paths=None):
    """Load the events used in a pulsation search, with the same selections and corrections.

    Parameters
    ----------
    ef : :class:`EFPeriodogram`
        The results of the search

    Other Parameters
    ----------------
    other_paths : list of str
        Other folders where the parameter file of the orbit can be

    Returns
    -------
    events : :class:`stingray.events.EventList`
        The events, in the energy band of the search and corrected for the orbit
    parfile : str or None
        The parameter file of the orbit, if the search used one and it still exists
    """
    events = load_events(ef.filename)
    if ef.emin is not None or ef.emax is not None:
        events, _ = filter_energy(events, ef.emin, ef.emax)

    parfile = None
    if getattr(ef, "parfile", None) is not None:
        parfile = find_file_in_allowed_paths(ef.parfile, other_paths) or None
        if parfile is None:
            warnings.warn(f"{ef.parfile} does not exist")
        else:
            events = deorbit_events(events, parfile)
    return events, parfile


def fold_best_candidate(ef, best_cand_table, events):
    """Fold the events with the best candidate of a pulsation search.

    Parameters
    ----------
    ef : :class:`EFPeriodogram`
        The results of the search
    best_cand_table : :class:`astropy.table.Table`
        The candidates, from :func:`analyze_qffa_results`
    events : :class:`stingray.events.EventList`
        The events, from :func:`load_searched_events`

    Returns
    -------
    solution : dict
        The values of ``F0``, ``F1``, ``F2``, ``PEPOCH``, ``START`` and ``FINISH``, with the names
        and the units used in parameter files: Hz, Hz/s, Hz/s^2 and MJD. If the search measured
        their errors, also ``F0_err`` and ``F1_err``.
    profile : :class:`astropy.table.Table`
        Two cycles of the pulse profile (columns ``phase``, ``profile`` and ``err``)
    """
    # Slow to import, and only needed here
    from stingray.pulse.pulsar import fold_events

    best = best_cand_table[0]
    if getattr(ef, "pepoch", None) is not None:
        ref_time = (ef.pepoch - events.mjdref) * 86400
    else:
        ref_time = (events.time[0] + events.time[-1]) / 2

    solution = {"F0": best["f"], "F1": best["fdot"], "F2": best["fddot"]}
    phase, profile, profile_err = fold_events(
        copy.deepcopy(events.time),
        *solution.values(),
        ref_time=ref_time,
        expocorr=False,
        nbin=best_cand_table.meta["nbin"],
    )
    table = Table(
        {
            "phase": np.concatenate((phase, phase + 1)),
            "profile": np.concatenate((profile, profile)),
            "err": np.concatenate((profile_err, profile_err)),
        }
    )
    for name, column in (("F0", "f"), ("F1", "fdot")):
        error = max(abs(best[f"{column}_err_n"]), abs(best[f"{column}_err_p"]))
        if np.isfinite(best[f"{column}_err_n"] + best[f"{column}_err_p"]) and error > 0:
            solution[f"{name}_err"] = error
    solution["PEPOCH"] = ref_time / 86400 + events.mjdref
    solution["START"] = events.gti[0, 0] / 86400 + events.mjdref
    solution["FINISH"] = events.gti[-1, 1] / 86400 + events.mjdref
    return {key: float(val) for key, val in solution.items()}, table


# What describes the rotation of the pulsar in a parameter file, and the results of the old fit.
_SPIN_PARAMETERS = re.compile(
    r"F\d*|P[01]?|PDOT|PEPOCH|START|FINISH|TZR\w+|GL\w+_\d+|WAVE\w*|NTOA|TRES|CHI2\w*"
)


def write_solution_to_parfile(solution, outfile, orbit_parfile=None):
    """Write a pulsar solution to a parameter file, in the format of TEMPO2 and PINT.

    Parameters
    ----------
    solution : dict
        The solution, from :func:`fold_best_candidate`
    outfile : str
        The name of the output file

    Other Parameters
    ----------------
    orbit_parfile : str
        The parameter file used to correct the arrival times for the orbit. The new file contains
        everything that is in this file, except what describes the rotation of the pulsar.
    """
    lines = ["PSR source", "UNITS TDB"]
    if orbit_parfile is not None:
        with open(orbit_parfile) as fobj:
            old_lines = [line.rstrip() for line in fobj]
        old = {line.split()[0].upper(): line.split()[1:] for line in old_lines if line.strip()}
        lines = [
            line
            for line in old_lines
            if not line.strip() or not _SPIN_PARAMETERS.fullmatch(line.split()[0].upper())
        ]
        if "POSEPOCH" not in old and "PEPOCH" in old:
            # If it is missing, the position is referred to PEPOCH, that is going to change
            lines.append(f"POSEPOCH {old['PEPOCH'][0]}")

    for name in ("F0", "F1", "F2", "PEPOCH", "START", "FINISH"):
        line = f"{name} {solution[name]!r}"
        if f"{name}_err" in solution:
            line += f" 1 {solution[f'{name}_err']:.3g}"
        lines.append(line)

    with open(outfile, "w") as fobj:
        print("\n".join(lines), file=fobj)


def _add_known_ephemeris_args(parser):
    """Add the options describing a previously known spin solution."""
    parser.add_argument(
        "--known-freq",
        type=float,
        default=None,
        help="Spin frequency (Hz) of a previously known solution. When given, "
        "the search becomes targeted: candidates close to the solution, "
        "extrapolated to the epoch of this observation, are charged far fewer "
        "trials than in a blind search. The solution must be known "
        "*beforehand*: picking it after looking at the periodogram "
        "invalidates the correction",
    )
    parser.add_argument(
        "--known-fdot",
        type=float,
        default=0.0,
        help="First frequency derivative (Hz/s) of the known solution",
    )
    parser.add_argument(
        "--known-fddot",
        type=float,
        default=0.0,
        help="Second frequency derivative (Hz/s^2) of the known solution",
    )
    parser.add_argument(
        "--known-pepoch",
        type=float,
        default=None,
        help="Reference epoch (MJD) of the known solution",
    )
    parser.add_argument(
        "--known-par",
        type=str,
        default=None,
        help="Parameter file in TEMPO2/PINT format containing the known "
        "solution, as an alternative to --known-freq and friends",
    )
    parser.add_argument(
        "--known-freq-err",
        type=float,
        default=None,
        help="Uncertainty (1 sigma, Hz) on the frequency of the known solution, "
        "at its reference epoch. It is propagated to the epoch of this "
        "observation, and every candidate within 3 sigma of the extrapolated "
        "solution is charged the same number of trials, so that a noise peak "
        "close to the prediction is not favoured. Overrides the uncertainty "
        "read from --known-par. Formal timing uncertainties are usually much "
        "smaller than the effect of timing noise: be generous",
    )
    parser.add_argument(
        "--known-fdot-err",
        type=float,
        default=None,
        help="Uncertainty (1 sigma, Hz/s) on the frequency derivative of the "
        "known solution. It is propagated into the uncertainty on the "
        "extrapolated *frequency*, which is usually what dominates it. It says "
        "nothing about the fdot expected in this observation: see "
        "--local-fdot-err. Overrides the uncertainty read from --known-par",
    )
    parser.add_argument(
        "--local-fdot-err",
        type=float,
        default=None,
        help="Uncertainty (1 sigma, Hz/s) on the fdot expected *in this "
        "observation*. Without it, the search assumes that the known fdot is a "
        "secular one, which does not predict the fdot measured over a single "
        "observation: candidates are then ranked by their frequency offset "
        "alone, and the fdot axis of the search is paid for in full. Give it "
        "only when the local fdot really is predictable, e.g. a well timed "
        "isolated pulsar observed a short time after the reference epoch",
    )
    return parser


def _known_ephemeris_at(args, target_epoch):
    """Extrapolate the known solution, if any, to ``target_epoch``.

    Returns the frequency, its derivative and their uncertainties, all at
    ``target_epoch``, and the uncertainty on the fdot expected in this
    observation (``None`` unless ``--local-fdot-err`` was given: a secular fdot
    does not predict it, and it is a property of the observation, so it is not
    extrapolated). The uncertainties come from the parameter file, unless they
    are given on the command line.

    Returns NaNs (and zero uncertainties) when no known solution was given on
    the command line, which is how the rest of the code recognizes a blind
    search.
    """
    local_fdot_err = getattr(args, "local_fdot_err", None)
    f_err = fdot_err = fddot_err = 0.0
    if getattr(args, "known_par", None) is not None:
        freq, fdot, fddot, pepoch, (f_err, fdot_err, fddot_err) = ephemeris_from_parfile(
            args.known_par, return_errors=True
        )
    elif getattr(args, "known_freq", None) is not None:
        freq = args.known_freq
        fdot = args.known_fdot
        fddot = args.known_fddot
        pepoch = args.known_pepoch
    else:
        return np.nan, np.nan, 0.0, 0.0, None

    if getattr(args, "known_freq_err", None) is not None:
        f_err = args.known_freq_err
    if getattr(args, "known_fdot_err", None) is not None:
        fdot_err = args.known_fdot_err

    if pepoch is None:
        raise ValueError("--known-pepoch is needed together with --known-freq")
    if target_epoch is None or not np.isfinite(target_epoch):
        raise ValueError("The search has no valid reference epoch (is MJDREF set?)")

    freq, fdot, _ = extrapolate_ephemeris(
        freq, fdot=fdot, fddot=fddot, pepoch=pepoch, target_epoch=target_epoch
    )
    f_err, fdot_err = extrapolate_ephemeris_uncertainty(
        f_err, fdot_err=fdot_err, fddot_err=fddot_err, pepoch=pepoch, target_epoch=target_epoch
    )
    log.info(
        f"Known ephemeris extrapolated to MJD {target_epoch}: f={freq!r} +- {f_err:.2g} Hz, "
        f"fdot={fdot!r} +- {fdot_err:.2g} Hz/s"
    )
    if local_fdot_err is None:
        log.info(
            "The expected fdot is treated as secular: it sets the expected frequency, "
            "but candidates are ranked by their frequency offset alone"
        )
    return freq, fdot, f_err, fdot_err, local_fdot_err


def _local_fdot_prior(input_ef_periodogram, known_fdot, search_fdot):
    """Uncertainty on the fdot expected in this observation, or None.

    ``None`` -- the usual case -- means that the fdot of the known ephemeris is
    a secular one, which says nothing about the fdot measured inside a single
    observation, so the fdot axis takes no part in the ranking of the cells.
    """
    if not search_fdot:
        return None
    local_fdot_err = getattr(input_ef_periodogram, "local_fdot_err", None)
    if local_fdot_err is None or not np.isfinite(local_fdot_err):
        return None
    if not np.isfinite(known_fdot):
        warnings.warn(
            "A local fdot uncertainty was given, but the known solution has no fdot. "
            "Assuming the pulsation is expected at fdot=0."
        )
    return float(local_fdot_err)


def _prior_corrected_p_values(input_ef_periodogram, ntrial_blind):
    """Corrected p-value of every cell of the search plane.

    Each cell is charged a number of trials proportional to how much of the
    search plane lies closer to the known ephemeris than the cell does, so a
    candidate landing on the expected solution costs a single trial and one at
    the far edge of the band costs the full blind-search count.

    Returns the corrected p-values, the trials charged to each cell, and the
    p-values that also pay for picking the best candidate, or three ``None``
    when no known ephemeris was given.
    """
    known_freq = getattr(input_ef_periodogram, "known_freq", np.nan)
    known_fdot = getattr(input_ef_periodogram, "known_fdot", np.nan)
    if known_freq is None or not np.isfinite(known_freq):
        return None, None, None

    freq = np.asarray(input_ef_periodogram.freq)
    stat = np.asarray(input_ef_periodogram.stat)
    fdots = np.asarray(input_ef_periodogram.fdots)
    search_fdot = fdots.shape == stat.shape and stat.ndim > 1 and stat.shape[0] > 1
    n_fdot = stat.shape[0] if search_fdot else None

    if stat.ndim > 1:
        # ``search_with_qffa`` grids vary in frequency along the last axis and
        # in fdot along the first one
        f_step = np.median(np.diff(freq[0, :]))
        fdot_step = np.median(np.diff(fdots[:, 0])) if search_fdot else None
        delta_fdot = fdots - np.nan_to_num(known_fdot) if search_fdot else 0.0
    else:
        f_step = np.median(np.diff(freq))
        fdot_step = None
        delta_fdot = 0.0

    # Periodograms saved before uncertainties were supported have none
    f_err = float(np.nan_to_num(getattr(input_ef_periodogram, "known_freq_err", 0.0) or 0.0))
    local_fdot_err = _local_fdot_prior(input_ef_periodogram, known_fdot, search_fdot)
    grid = dict(
        f_step=f_step,
        fdot_step=fdot_step,
        n_grid=stat.size,
        n_fdot=n_fdot,
        ntrial_blind=ntrial_blind,
        search_fdot=search_fdot,
    )
    ntrial_min = uncertainty_ntrial(f_err, local_fdot_err, **grid)

    n_eff = effective_ntrial(
        freq - known_freq,
        delta_fdot,
        ntrial_min=ntrial_min,
        fdot_prior=local_fdot_err is not None,
        **grid,
    )

    n_best = best_candidate_ntrial(n_eff, ntrial_min=ntrial_min, ntrial_blind=ntrial_blind)

    p_single = _qffa_single_trial_p(input_ef_periodogram, stat)

    return (
        prior_corrected_p_value(p_single, n_eff),
        n_eff,
        prior_corrected_p_value(p_single, n_best),
    )


def _qffa_single_trial_p(input_ef_periodogram, stat):
    """Single-trial probability of a statistic of the folding periodogram."""
    if input_ef_periodogram.kind == "Z2n":
        return z2_n_probability(
            stat,
            n=int(input_ef_periodogram.N),
            n_summed_spectra=int(getattr(input_ef_periodogram, "M", 1) or 1),
        )
    return fold_profile_probability(stat, int(input_ef_periodogram.nbin))


def _get_photon_weights(events, attr):
    """Get the photon weights from an attribute of the event list.

    Examples
    --------
    >>> from stingray.events import EventList
    >>> ev = EventList([1, 2], gti=[[0, 3]])
    >>> ev.prob = [0, 1]
    >>> assert np.array_equal(_get_photon_weights(ev, "prob"), [0.0, 1.0])
    >>> _get_photon_weights(ev, "energy")
    Traceback (most recent call last):
    ...
    ValueError: No valid weights called energy in the event list...
    """
    weights = getattr(events, attr, None)
    if weights is not None:
        weights = np.asarray(weights)
        if (
            weights.shape == np.shape(events.time)
            and weights.dtype.kind in "biuf"
            and np.all(np.isfinite(weights))
            and np.any(weights != 0)
        ):
            return weights.astype(np.float64)

    raise ValueError(
        f"No valid weights called {attr} in the event list. "
        "There should be one finite number per photon, and not all zeros"
    )


def _common_parser(args=None):
    from .base import _add_default_args, check_negative_numbers_in_args, set_up_logging

    description = "Search for pulsars using the epoch folding or the Z_n^2 algorithm"
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("files", help="List of files", nargs="+")
    parser.add_argument(
        "-f",
        "--fmin",
        type=float,
        required=True,
        help="Minimum frequency to fold",
    )
    parser.add_argument(
        "-F",
        "--fmax",
        type=float,
        required=True,
        help="Maximum frequency to fold",
    )
    parser.add_argument(
        "--emin",
        default=None,
        type=float,
        help="Minimum energy (or PI if uncalibrated) of the events to use",
    )
    parser.add_argument(
        "--emax",
        default=None,
        type=float,
        help="Maximum energy (or PI if uncalibrated) of the events to use",
    )
    parser.add_argument(
        "--mean-fdot",
        type=float,
        required=False,
        help="Mean fdot to fold (only useful when using --fast)",
        default=0,
    )
    parser.add_argument(
        "--mean-fddot",
        type=float,
        required=False,
        help="Mean fddot to fold (only useful when using --fast)",
        default=0,
    )
    parser.add_argument(
        "--fdotmin",
        type=float,
        required=False,
        help="Minimum fdot to fold",
        default=None,
    )
    parser.add_argument(
        "--fdotmax",
        type=float,
        required=False,
        help="Maximum fdot to fold",
        default=None,
    )
    parser.add_argument(
        "--dynstep",
        type=int,
        required=False,
        help="Dynamical EF step",
        default=128,
    )
    parser.add_argument(
        "--npfact",
        type=int,
        required=False,
        help="Size of search parameter space",
        default=2,
    )
    parser.add_argument(
        "--n-transient-intervals",
        type=int,
        required=False,
        help="Number of transient intervals to investigate",
        default=None,
    )
    parser.add_argument(
        "-n",
        "--nbin",
        default=128,
        type=int,
        help="Number of phase bins of the profile",
    )
    parser.add_argument(
        "--segment-size",
        default=1e32,
        type=float,
        help="Size of the event list segment to use (default None, implying the whole observation)",
    )
    parser.add_argument(
        "--step",
        default=None,
        type=float,
        help="Step size of the frequency axis. Defaults to 1/oversample/obs_length. ",
    )
    parser.add_argument(
        "--oversample",
        default=None,
        type=float,
        help="Oversampling factor - frequency resolution "
        "improvement w.r.t. the standard FFT's "
        "1/obs_length. Defaults to 2, or to 2 * N with --fast.",
    )
    parser.add_argument(
        "--fast",
        help="Use a faster folding algorithm. "
        "It automatically searches for the first spin "
        "derivative using an optimized step. "
        "This option ignores expocorr, fdotmin/max, "
        "segment-size, and step",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--ffa",
        help="Use *the* Fast Folding Algorithm by Staelin+69. "
        "No accelerated search allowed at the moment. "
        "Only recommended to search for slow pulsars.",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--transient",
        help="Look for transient emission (produces an animated GIF with the dynamic Z search)",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--expocorr",
        help="Correct for the exposure of the profile bins. "
        "This method is *much* slower, but it is useful "
        "for very slow pulsars, where data gaps due to "
        "occultation or SAA passages can significantly "
        "alter the exposure of different profile bins.",
        default=False,
        action="store_true",
    )

    parser.add_argument(
        "--weight-on",
        default=None,
        type=str,
        help="Use a given attribute of the event list as photon weights, for example the "
        "probability that each photon comes from the source. Not available with --fast, --ffa "
        "and --transient.",
    )
    parser.add_argument(
        "--find-candidates",
        help="Find pulsation candidates using thresholding",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--conflevel",
        default=99,
        type=float,
        help="percent confidence level for thresholding [0-100).",
    )

    parser.add_argument(
        "--fit-candidates",
        help="Fit the candidate peaks in the periodogram",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--curve",
        default="sinc",
        type=str,
        help="Kind of curve to use (sinc or Gaussian)",
    )
    parser.add_argument(
        "--fit-frequency",
        type=float,
        help="Force the candidate frequency to FIT_FREQUENCY",
    )

    # Only relevant to z search
    parser.add_argument(
        "-N",
        default=2,
        type=int,
        help="The number of harmonics to use in the search "
        "(the 'N' in Z^2_N; only relevant to Z search!)",
    )
    parser.add_argument(
        "--force-memmap",
        help="Force the use of memory-mapped files",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--use-gpu",
        help="Compute the histograms of the fast, FFA and transient searches on the GPU "
        "(requires CuPy and a CUDA device)",
        default=False,
        action="store_true",
    )

    _add_known_ephemeris_args(parser)

    args = check_negative_numbers_in_args(args)
    _add_default_args(parser, ["deorbit", "loglevel", "debug"])

    args = parser.parse_args(args)

    set_up_logging(args)
    return args


def _common_main(args, func):
    args = _common_parser(args)
    files = args.files
    if args.fit_candidates and args.fit_frequency is None:
        args.find_candidates = True
    elif args.fit_candidates and args.fit_frequency is not None:
        args.find_candidates = False

    if func != z_n_search and args.fast:
        raise ValueError("The fast option is only available for z searches")

    if args.weight_on is not None and (args.fast or args.ffa or args.transient):
        raise ValueError(
            "--weight-on is not available for the --fast, --ffa and --transient searches"
        )

    if args.use_gpu and not (args.fast or args.ffa or args.transient):
        warnings.warn(
            "--use-gpu only affects the --fast, --ffa and --transient searches; "
            "the standard folding search runs on the CPU."
        )

    # All Z searches compute the statistic from binned profiles: keep at least 8 bins
    # per harmonic
    if func == z_n_search and args.nbin / args.N < 8:
        args.nbin = args.N * 8
        warnings.warn(f"The number of bins is too small for Z search. Increasing to {args.nbin}")

    outfiles = []
    for i_f, fname in enumerate(history.one_at_a_time(files)):
        log.info(f"Treating {fname}")
        mjdref = 0
        kwargs = {}
        baseline = args.nbin
        nbin = args.nbin
        kind = "EF"
        kind_label = kind
        n = 1
        if func == z_n_search:
            n = args.N
            kwargs = {"nharm": args.N}
            baseline = args.N
            kind = "Z2n"
            kind_label = f"Z2{n}"
        ftype, events = get_file_type(fname)

        out_fname = hen_root(fname) + f"_{kind_label}"
        if args.emin is not None or args.emax is not None:
            emin = assign_value_if_none(args.emin, HENDRICS_STAR_VALUE)
            emax = assign_value_if_none(args.emax, HENDRICS_STAR_VALUE)
            out_fname += f"_{emin:g}-{emax:g}keV"
        if args.fmin is not None or args.fmax is not None:
            fmin = assign_value_if_none(args.fmin, HENDRICS_STAR_VALUE)
            fmax = assign_value_if_none(args.fmax, HENDRICS_STAR_VALUE)
            out_fname += f"_{fmin:g}-{fmax:g}Hz"
        if args.fast:
            out_fname += "_fast"
        elif args.ffa:
            out_fname += "_ffa"
        if args.mean_fdot is not None and not np.isclose(args.mean_fdot * 1e10, 0):
            out_fname += f"_fd{args.mean_fdot * 1e10:g}e-10s-2"
        if args.weight_on is not None:
            if ftype != "events":
                raise ValueError("--weight-on needs an event list")
            out_fname += f"_weight{args.weight_on}"
        for option in ("fast", "ffa"):
            if ftype == "lc" and getattr(args, option):
                raise ValueError(
                    f"--{option} needs an event list: it would ignore the counts of the light curve "
                    f"{fname}. Use the original events, or search without --{option}"
                )

        if ftype == "events":
            if hasattr(events, "mjdref"):
                mjdref = events.mjdref
            if args.emin is not None or args.emax is not None:
                events, elabel = filter_energy(events, args.emin, args.emax)

            if args.deorbit_par is not None:
                events = deorbit_events(events, args.deorbit_par)

        if ftype == "lc":
            # Bins outside the good time intervals can contain bad data
            events.apply_gtis()

        weights = None
        ncounts = events.time.size
        if args.weight_on is not None:
            weights = _get_photon_weights(events, args.weight_on)
            # The number of unweighted photons with the same relative noise
            ncounts = np.sum(weights) ** 2 / np.sum(weights**2)
        elif ftype == "lc":
            counts, variances = _counts_and_variances(events)
            ncounts = np.sum(counts)
            if variances is not None:
                # As above: the number of photons with the same relative noise
                ncounts = ncounts**2 / np.sum(variances)

        if args.fast:
            oversample = assign_value_if_none(args.oversample, 2 * n)
        else:
            oversample = assign_value_if_none(args.oversample, 2)

        if args.transient and ftype == "lc":
            log.error("Transient search not yet available for light curves")
        if args.transient and ftype == "events":
            results = transient_search(
                events.time,
                args.fmin,
                args.fmax,
                fdot=0,
                nbin=args.nbin,
                n=n,
                nprof=args.n_transient_intervals,
                oversample=oversample,
                force_memmap=args.force_memmap,
                use_gpu=args.use_gpu,
            )
            _analyze_and_plot_transient_search(results, out_fname + "_transient.gif")
            if not args.fast and not args.ffa:
                continue

        if not args.fast and not args.ffa:
            fdotmin = args.fdotmin if args.fdotmin is not None else 0
            fdotmax = args.fdotmax if args.fdotmax is not None else 0
            results = folding_search(
                events,
                args.fmin,
                args.fmax,
                step=args.step,
                func=func,
                oversample=oversample,
                nbin=args.nbin,
                expocorr=args.expocorr,
                fdotmin=fdotmin,
                fdotmax=fdotmax,
                segment_size=args.segment_size,
                weights=weights,
                **kwargs,
            )
            ref_time = events.gti[0, 0]
        elif args.fast:
            fdotmin = args.fdotmin if args.fdotmin is not None else 0
            fdotmax = args.fdotmax if args.fdotmax is not None else 0
            search_fdot = True
            if args.fdotmax is not None and fdotmax <= fdotmin:
                search_fdot = False
            results = search_with_qffa(
                events.time,
                args.fmin,
                args.fmax,
                fdot=args.mean_fdot,
                fddot=args.mean_fddot,
                nbin=nbin,
                n=n,
                nprof=None,
                npfact=args.npfact,
                oversample=oversample,
                search_fdot=search_fdot,
                force_memmap=args.force_memmap,
                use_gpu=args.use_gpu,
            )

            ref_time = (events.time[-1] + events.time[0]) / 2
        elif args.ffa:
            warnings.warn(
                "The Fast Folding Algorithm functionality is experimental. Use"
                " with care, and feel free to report any issues."
            )
            results = search_with_ffa(
                events.time, args.fmin, args.fmax, nbin=args.nbin, n=n, use_gpu=args.use_gpu
            )
            ref_time = events.time[0]

        length = events.time.max() - events.time.min()
        segment_size = np.min([length, args.segment_size])
        # The fast searches always use the whole observation
        M = 1
        if not (args.fast or args.ffa):
            M = _number_of_segments(events.time, segment_size)

        fdots = 0

        if len(results) == 4:
            frequencies, stats, step, length = results
        elif len(results) == 6:
            frequencies, fdots, stats, step, _, length = results

        if length > args.dynstep and not (args.fast or args.ffa):
            _ = dyn_folding_search(
                events,
                args.fmin,
                args.fmax,
                step=step,
                func=func,
                oversample=oversample,
                time_step=args.dynstep,
                outfile=hen_root(fname) + "_dyn.png",
                weights=weights,
                **kwargs,
            )

        known_freq, known_fdot, known_freq_err, known_fdot_err, local_fdot_err = (
            _known_ephemeris_at(args, mjdref + ref_time / 86400)
        )

        efperiodogram = EFPeriodogram(
            frequencies,
            stats,
            kind,
            nbin,
            args.N,
            fdots=fdots,
            M=M,
            segment_size=segment_size,
            filename=fname,
            parfile=args.deorbit_par,
            emin=args.emin,
            emax=args.emax,
            mjdref=mjdref,
            pepoch=mjdref + ref_time / 86400,
            oversample=args.oversample,
            known_freq=known_freq,
            known_fdot=known_fdot,
            known_freq_err=known_freq_err,
            known_fdot_err=known_fdot_err,
            local_fdot_err=local_fdot_err,
        )
        efperiodogram.upperlim = pf_upper_limit(np.max(stats), ncounts, n=args.N)
        efperiodogram.ncounts = ncounts
        if ftype == "events" and weights is None:
            # Otherwise, ``ncounts`` is not the number of photons
            efperiodogram.exposure = float(np.sum(np.diff(events.gti, axis=1)))
        best_peaks = None
        if args.find_candidates:
            best_peaks, best_stat = efperiodogram.find_peaks(conflevel=args.conflevel)
        elif args.fit_frequency is not None:
            best_peaks = np.array([args.fit_frequency])
            efperiodogram.peaks = best_peaks
            efperiodogram.peak_stat = [0]

        best_models = []
        detected = best_peaks is not None and len(best_peaks) > 0

        if args.fit_candidates and not detected:
            warnings.warn("No peaks detected")
        elif args.fit_candidates and not (args.fast or args.ffa):
            search_width = 5 * oversample * step
            for peak in best_peaks:
                f, freq_curve, stat_curve = _stat_vs_frequency(
                    frequencies, fdots, stats, peak, search_width
                )
                good = np.abs(freq_curve - f) < search_width
                if args.curve.lower() == "sinc":
                    best_fun = fit(
                        freq_curve[good],
                        stat_curve[good],
                        f,
                        obs_length=length,
                        baseline=baseline,
                    )
                elif args.curve.lower() == "gaussian":
                    best_fun = fit(freq_curve[good], stat_curve[good], f, baseline=baseline)
                else:
                    raise ValueError("`--curve` arg must be sinc or gaussian")

                best_models.append(best_fun)

        efperiodogram.best_fits = best_models
        efperiodogram.oversample = oversample

        save_folding(efperiodogram, out_fname + HEN_FILE_EXTENSION)
        if args.fast:
            analyze_qffa_results(out_fname + HEN_FILE_EXTENSION)

        outfiles.append(out_fname + HEN_FILE_EXTENSION)
    return outfiles


@history.command("HENefsearch")
def main_efsearch(args=None):
    """Main function called by the `HENefsearch` command line script."""
    return _common_main(args, epoch_folding_search)


@history.command("HENzsearch")
def main_zsearch(args=None):
    """Main function called by the `HENzsearch` command line script."""
    return _common_main(args, z_n_search)


def z2_vs_pf(event_list, deadtime=0.0, ntrials=100, outfile=None, N=2):
    length = event_list.gti[-1, 1] - event_list.gti[0, 0]
    df = 1 / length

    result_table = Table(names=["pf", "z2"], dtype=[float, float])
    for i in show_progress(range(ntrials)):
        pf = np.random.uniform(0, 1)
        new_event_list = scramble(
            event_list,
            deadtime=deadtime,
            smooth_kind="pulsed",
            pulsed_fraction=pf,
        )
        frequencies, stats, _, _ = search_with_qffa(
            new_event_list.time,
            1 - df * 2,
            1 + df * 2,
            fdot=0,
            # At least 8 bins per harmonic
            nbin=max(32, 8 * N),
            oversample=4,
            search_fdot=False,
            silent=True,
            n=N,
        )
        result_table.add_row([pf, np.max(stats)])
    if outfile is None:
        outfile = "z2_vs_pf.csv"
    result_table.write(outfile, overwrite=True)
    return result_table


def main_z2vspf(args=None):
    from .base import _add_default_args, check_negative_numbers_in_args, set_up_logging

    description = (
        "Get Z2 vs pulsed fraction for a given observation. Takes"
        " the original event list, scrambles the event arrival time,"
        " adds a pulsation with random pulsed fraction, and takes"
        " the maximum value of Z2 in a small interval around the"
        " pulsation. Does this ntrial times, and plots."
    )
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("fname", help="Input file name")
    parser.add_argument(
        "--ntrial",
        default=100,
        type=int,
        help="Number of trial values for the pulsed fraction",
    )
    parser.add_argument("--outfile", default=None, type=str, help="Output table file name")
    parser.add_argument(
        "--show-z-values",
        nargs="+",
        default=None,
        type=float,
        help="Show these Z values in the plot",
    )
    parser.add_argument(
        "--emin",
        default=None,
        type=float,
        help="Minimum energy (or PI if uncalibrated) of the events to use",
    )
    parser.add_argument(
        "--emax",
        default=None,
        type=float,
        help="Maximum energy (or PI if uncalibrated) of the events to use",
    )
    parser.add_argument("-N", default=2, type=int, help="The N in Z^2_N")

    args = check_negative_numbers_in_args(args)
    _add_default_args(parser, ["loglevel", "debug"])

    args = parser.parse_args(args)

    set_up_logging(args)

    outfile = args.outfile
    if outfile is None:
        outfile = hen_root(args.fname) + "_z2vspf.csv"

    events = load_events(args.fname)
    if args.emin is not None or args.emax is not None:
        events, elabel = filter_energy(events, args.emin, args.emax)

    result_table = z2_vs_pf(events, deadtime=0.0, ntrials=args.ntrial, outfile=outfile, N=args.N)
    if HAS_MPL:
        import matplotlib.pyplot as plt

        fig = plt.figure("Results", figsize=(10, 6))
        plt.scatter(result_table["pf"] * 100, result_table["z2"])
        plt.semilogy()
        plt.grid(True)
        plt.xlabel(r"Pulsed fraction (%)")
        plt.ylabel(rf"$Z^2_{args.N}$")
        # plt.show()
        if args.show_z_values is not None:
            for z in args.show_z_values:
                plt.axhline(z, alpha=0.5, color="r", ls="--")
        plt.savefig(outfile.replace(".csv", ".png"))
        plt.close(fig)


def _start_of_time_bins(times, start, resolution):
    """Shift the start of the time bins, so that no photon is at the edge between two bins.

    If the detector only measures times that are multiples of ``resolution``, and the bins start
    at one of them, small rounding errors put each photon in a bin or in the previous one,
    at random. This makes spurious peaks in the power spectrum.

    Parameters
    ----------
    times : array of floats
        The arrival times
    start : float
        The first allowed time
    resolution : float
        The time resolution of the data

    Returns
    -------
    new_start : float
        The start of the bins, at most one ``resolution`` before ``start``

    Examples
    --------
    >>> times = 100 + np.arange(20) * 0.5
    >>> assert np.isclose(_start_of_time_bins(times, 100, 0.5), 99.75)
    >>> assert np.isclose(_start_of_time_bins(times + 0.2, 100, 0.5), 99.95)
    >>> assert np.isclose(_start_of_time_bins(times + 0.1, 100, 0.5), 99.85)
    """
    # Average position of the photons between one multiple of the resolution and the next. It is
    # an angle, so that 0.01 and 0.99 are close to each other.
    angles = 2 * np.pi * np.asarray((times - start) / resolution % 1, dtype=float)
    position = np.angle(np.mean(np.exp(1j * angles))) / (2 * np.pi)
    return start + (position - 0.5) % -1 * resolution


def main_accelsearch(args=None):
    from .base import _add_default_args, check_negative_numbers_in_args, set_up_logging

    warnings.warn(
        "The accelsearch functionality is experimental. Use with care, "
        " and feel free to report any issues."
    )
    description = "Run the accelerated search on pulsar data."
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("fname", help="Input file name")
    parser.add_argument("--outfile", default=None, type=str, help="Output file name")
    parser.add_argument(
        "--emin",
        default=None,
        type=float,
        help="Minimum energy (or PI if uncalibrated) of the events to use",
    )
    parser.add_argument(
        "--emax",
        default=None,
        type=float,
        help="Maximum energy (or PI if uncalibrated) of the events to use",
    )
    parser.add_argument(
        "--fmin",
        default=0.1,
        type=float,
        help="Minimum frequency to search, in Hz",
    )
    parser.add_argument(
        "--fmax",
        default=1000,
        type=float,
        help="Maximum frequency to search, in Hz",
    )
    parser.add_argument("--nproc", default=1, type=int, help="Number of processors to use")
    parser.add_argument(
        "--zmax",
        default=100,
        type=int,
        help="Maximum acceleration (in spectral bins)",
    )
    parser.add_argument(
        "--delta-z",
        default=1,
        type=float,
        help="Fdot step for search (1 is the default resolution)",
    )
    parser.add_argument(
        "--interbin",
        default=False,
        action="store_true",
        help="Use interbinning",
    )
    parser.add_argument(
        "--pad-to-double",
        default=False,
        action="store_true",
        help="Pad to the double of bins (sort-of interbinning)",
    )
    parser.add_argument(
        "--detrend",
        default=None,
        type=float,
        help="Detrending timescale",
    )
    parser.add_argument(
        "--deorbit-par",
        default=None,
        type=str,
        help="Parameter file in TEMPO2/PINT format",
    )
    parser.add_argument(
        "--red-noise-filter",
        default=False,
        action="store_true",
        help="Correct FFT for red noise (use with caution)",
    )

    _add_known_ephemeris_args(parser)

    args = check_negative_numbers_in_args(args)
    _add_default_args(parser, ["loglevel", "debug"])

    args = parser.parse_args(args)

    # Slow to import: not needed to print the help
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    from stingray.pulse.accelsearch import accelsearch, zvalues

    set_up_logging(args)

    outfile = args.outfile
    if outfile is None:
        label = "_accelsearch"
        if args.emin is not None or args.emax is not None:
            emin = assign_value_if_none(args.emin, HENDRICS_STAR_VALUE)
            emax = assign_value_if_none(args.emax, HENDRICS_STAR_VALUE)
            label += f"_{emin:g}-{emax:g}keV"

        if args.interbin:
            label += "_interbin"
        elif args.pad_to_double:
            label += "_pad"

        if args.red_noise_filter:
            label += "_rednoise"
        if args.detrend:
            label += f"_detrend{args.detrend}"

        outfile = hen_root(args.fname) + label + ".csv"

    emin = args.emin
    emax = args.emax
    debug = args.debug
    interbin = args.interbin
    zmax = args.zmax
    fmax = args.fmax
    fmin = args.fmin
    delta_z = args.delta_z
    nproc = args.nproc

    log.info(f"Opening file {args.fname}")
    events = load_events(args.fname)

    if args.deorbit_par is not None:
        events = deorbit_events(events, args.deorbit_par)

    nyq = fmax * 5
    dt = 0.5 / nyq
    log.info(f"Searching using dt={dt}")

    if emin is not None or emax is not None:
        events, elabel = filter_energy(events, emin, emax)

    GTI = events.gti
    event_times = events.time
    t0 = GTI[0, 0]

    resolution = getattr(events, "dt", None) or 0
    if resolution > 0:
        # If the bins are not multiples of the time resolution of the data, some contain more
        # multiples than others, and this makes spurious peaks in the power spectrum.
        dt = events.suggest_compatible_dt(dt)
        t0 = _start_of_time_bins(event_times, t0, resolution)
        if fmin >= 0.5 / dt:
            raise ValueError(
                f"The time resolution of the data ({resolution:g} s) only allows searches "
                f"below {0.5 / dt:g} Hz"
            )
        if fmax > 0.5 / dt:
            warnings.warn(
                f"The time resolution of the data ({resolution:g} s) only allows searches "
                f"below {0.5 / dt:g} Hz. Changing the maximum frequency."
            )
            fmax = 0.5 / dt

    max_length = GTI.max() - t0
    Nbins = int(np.rint(max_length / dt))
    if Nbins > 10**8:
        log.info(f"The number of bins is more than 100 millions: {Nbins}. Using memmap.")

    if resolution <= 0:
        dt = adjust_dt_for_power_of_two(dt, max_length)

    first_time = 0.0
    if args.pad_to_double:
        # A whole number of bins, so that t0 is still at the start of a bin
        first_time = -np.ceil(0.5 * max_length / dt) * dt
    times = memmapped_arange(first_time, max_length - first_time, dt)
    counts = histogram(
        (event_times - t0).astype(np.double),
        bins=times.size,
        range=[np.double(first_time), np.double(first_time + times.size * dt)],
    )

    if args.detrend is not None:
        log.info("Detrending light curve")
        Nsmooth = args.detrend / dt / 3
        plt.figure("Bu")
        plt.plot(times, counts)
        for g in GTI - t0:
            print(g, Nsmooth)
            good = (times > g[0]) & (times <= g[1])
            if (g[1] - g[0]) < args.detrend:
                counts[good] = 0
            else:
                counts[good] -= gaussian_filter(counts[good], Nsmooth, mode="reflect")
        counts += 2
        plt.plot(times, counts)
        plt.show()

    log.info(f"Times and counts have {times.size} bins")
    # Note: det_p_value was calculated as
    # pds_probability(pds_detection_level(0.015) * 0.64) => 0.068
    # where 0.64 indicates the 36% detection level drop at the bin edges.
    # Interbin multiplies the number of candidates, hence use the standard
    # detection level
    det_p_value = 0.068
    if interbin:
        det_p_value = 0.015
    elif args.pad_to_double:
        # Half of the bins are zeros.
        det_p_value = 0.068 * 2

    known_freq, known_fdot, known_freq_err, _, local_fdot_err = _known_ephemeris_at(
        args, events.mjdref + t0 / 86400
    )
    targeted = bool(np.isfinite(known_freq))

    # The frequency bins and z rows that ``accelsearch`` will search
    fft_length = times.size * dt
    n_freq = max(int(np.rint((fmax - fmin) * fft_length)), 1)
    range_z = zvalues(zmax, delta_z)
    ntrial = accel_calibrated_ntrial(n_freq, zmax=zmax, delta_z=delta_z, interbin=interbin)
    # det_p_value is the false alarm probability of the whole blind search,
    # charged the calibrated number of trials. A targeted search instead needs
    # to see every candidate below that probability for a single trial.
    if targeted:
        single_trial_p_value = det_p_value
    else:
        single_trial_p_value = -np.expm1(np.log1p(-det_p_value) / ntrial)
    # ``accelsearch`` thresholds the power as if the search were ``n_freq``
    # regular Fourier bins. In-between bins of interbinning can have a narrower
    # noise distribution (stretch < 1), so lower the power threshold enough to
    # keep them too. The final selection is done below, on the probabilities.
    stretch = 1.0
    if interbin and range_z.size > 0:
        stretch = min(1.0, float(np.min(interbin_stretch(range_z))))
    power_threshold = -2 * stretch * np.log(single_trial_p_value)
    # stingray refuses to invert a multi-trial probability closer than
    # 1e-12 to 1, so stop an order of magnitude short of that
    stingray_p_value = min(float(pds_probability(power_threshold, ntrial=n_freq)), 1 - 1e-9)
    if targeted:
        # Single-trial probability of the weakest candidate stingray can report
        reachable = -(np.expm1(np.log1p(-stingray_p_value) / n_freq) ** (1 / stretch))
        log.info(
            f"Targeted search: single-trial threshold {reachable:.2g} "
            f"over {n_freq:.0f} frequency bins"
        )
        if reachable < single_trial_p_value / 10:
            warnings.warn(
                f"The {fmin}-{fmax} Hz band is too wide for the known ephemeris "
                f"to buy much sensitivity: the search can only reach a "
                f"single-trial probability of {reachable:.2g}, against the "
                f"{single_trial_p_value:.2g} a targeted search would want. "
                "Candidates will be ranked by their corrected significance, but "
                "weak peaks on the expected solution may never be reported. "
                "Narrow --fmin/--fmax around the expected frequency to fix this."
            )

    fft_rescale = None
    if args.red_noise_filter:

        def fft_rescale(fourier_trans):
            pds = (fourier_trans * fourier_trans.conj()).real
            smooth = gaussian_filter(pds, 31)
            rescale = 2 / smooth
            return fourier_trans * rescale**0.5

    results = accelsearch(
        times,
        counts,
        delta_z=delta_z,
        fmin=fmin,
        fmax=fmax,
        gti=GTI - t0,
        zmax=zmax,
        ref_time=t0,
        debug=debug,
        interbin=interbin,
        nproc=nproc,
        det_p_value=stingray_p_value,
        fft_rescale=fft_rescale,
        candidate_file=outfile.replace(".csv", ""),
    )

    bad_pos = (results["frequency"] + results["fdot"] * results["length"]) < results[
        "frequency"
    ] * 0.1
    bad_neg = (results["frequency"] - results["fdot"] * results["length"]) < results[
        "frequency"
    ] * 0.1
    bad = bad_pos | bad_neg
    if np.any(bad):
        warnings.warn(
            "Some candidates would have negative frequency over the length of the observations"
        )
        results = results[~bad]

    # stingray reports the number of frequency bins it covered as ``ntrial``
    length = results["length"][0] if len(results) > 0 else fft_length
    if len(results) > 0:
        n_freq = int(results["ntrial"][0])
        ntrial = accel_calibrated_ntrial(n_freq, zmax=zmax, delta_z=delta_z, interbin=interbin)
    p_1trial = np.asarray(
        accel_single_trial_probability(
            np.asarray(results["power"]),
            np.asarray(results["frequency"]),
            np.asarray(results["fdot"]),
            length,
            interbin=interbin,
        ),
        dtype=float,
    ).reshape(-1)
    results["p_1trial"] = p_1trial
    results["p_ntrial"] = np.asarray(prior_corrected_p_value(p_1trial, n_freq), dtype=float)
    results["p_ntrial_adj"] = np.asarray(prior_corrected_p_value(p_1trial, ntrial), dtype=float)

    if not targeted:
        n_before = len(results)
        results = results[results["p_ntrial_adj"] < det_p_value]
        log.info(
            f"{len(results)} of {n_before} candidates have a false alarm probability "
            f"below {det_p_value} with {ntrial:.0f} calibrated trials"
        )

    if targeted and len(results) > 0:
        # stingray searches a grid of 1/T in frequency (1/2T with interbinning)
        # and delta_z/T^2 in fdot
        n_z = max(range_z.size, 1)
        n_f_cells = 2 * n_freq - 1 if interbin else n_freq
        grid = dict(
            f_step=1 / length / (2 if interbin else 1),
            fdot_step=delta_z / length**2,
            n_grid=n_f_cells * n_z,
            n_fdot=n_z,
            ntrial_blind=ntrial,
            search_fdot=True,
        )
        ntrial_min = uncertainty_ntrial(known_freq_err, local_fdot_err, **grid)
        n_eff = effective_ntrial(
            results["frequency"] - known_freq,
            results["fdot"] - np.nan_to_num(known_fdot),
            ntrial_min=ntrial_min,
            fdot_prior=local_fdot_err is not None,
            **grid,
        )
        p_value = prior_corrected_p_value(np.asarray(results["p_1trial"]), n_eff)
        n_best = best_candidate_ntrial(n_eff, ntrial_min=ntrial_min, ntrial_blind=ntrial)
        p_value_best = prior_corrected_p_value(np.asarray(results["p_1trial"]), n_best)

        results["f_offset"] = results["frequency"] - known_freq
        results["fdot_offset"] = results["fdot"] - known_fdot
        results["ntrial_eff"] = n_eff
        results["p_value"] = p_value
        results["p_value_best"] = p_value_best

        # Filter on the corrected significance, not on raw power: this is what
        # keeps the candidate file small despite the loosened threshold
        n_before = len(results)
        results = results[p_value < single_trial_p_value]
        log.info(
            f"{len(results)} of {n_before} candidates survive the trials "
            "correction around the known ephemeris"
        )

    if len(results) > 0:
        results["emin"] = emin or -1.0
        results["emax"] = emax or -1.0
        results["fmin"] = fmin
        results["fmax"] = fmax
        results["zmax"] = zmax
        if hasattr(events, "mission"):
            results["mission"] = events.mission.replace(",", "+")
        results["instr"] = events.instr.replace(",", "+")
        results["mjdref"] = np.double(events.mjdref)
        results["pepoch"] = events.mjdref + results["time"] / 86400.0

        print("Best candidates:")
        if targeted:
            results.sort("p_value_best")
            results["frequency", "f_offset", "fdot", "power", "ntrial_eff", "p_value_best"][
                :10
            ].pprint_all()
        else:
            results.sort("power")
            results["time", "frequency", "fdot", "power", "p_ntrial_adj", "pepoch"][-10:][
                ::-1
            ].pprint()
        print(f"See all {len(results)} candidates in {outfile}")
    else:
        print("No candidates found")

    log.info("Writing results to file")
    results.write(outfile, overwrite=True)

    return outfile
