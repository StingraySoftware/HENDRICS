# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Functions to calculate, plot and use dynamical spectra (power against time and frequency)."""

import copy

import numpy as np
from scipy.ndimage import uniform_filter1d
from stingray.crossspectrum import AveragedCrossspectrum, DynamicalCrossspectrum
from stingray.gti import time_intervals_from_gtis
from stingray.lightcurve import Lightcurve
from stingray.powerspectrum import AveragedPowerspectrum, DynamicalPowerspectrum

import astropy.units as u
from astropy import log
from astropy.table import Table

from . import history
from .base import common_name, hen_root, interpret_bintime
from .fspec import sync_gtis
from .io import HEN_FILE_EXTENSION, filter_energy, get_file_type, save_pds

# A peak is significant if pure noise makes a peak as strong as this in less than 1% of the spectra
FALSE_ALARM_PROBABILITY = 0.01
# Below this, the noise around the peak cannot be measured
MIN_BINS_FOR_TRACE = 10
# More frequencies than this are not visible in the image, and drawing them takes very long
MAX_BINS_IN_IMAGE = 2000

POWER_UNITS = {
    "leahy": "Leahy normalization",
    "frac": "(rms/mean)$^2$ Hz$^{-1}$",
    "abs": "rms$^2$ Hz$^{-1}$",
    "none": "not normalized",
}


def _has_photons(data, starts, length):
    """Tell which segments of the data have photons.

    Stingray skips the others.
    """
    times = data.time
    if isinstance(data, Lightcurve):
        times = times[data.counts != 0]
    edges = np.searchsorted(times, [starts, starts + length])
    return edges[1] > edges[0]


def _to_dynamical(spectrum, starts, rows=None):
    """Convert an averaged spectrum that contains the single ones to a dynamical spectrum.

    Parameters
    ----------
    spectrum : :class:`stingray.AveragedPowerspectrum` or :class:`stingray.AveragedCrossspectrum`
        The averaged spectrum, with the spectrum of each segment in ``cs_all``
    starts : array
        Start time of each segment

    Other Parameters
    ----------------
    rows : array of bool
        Only use these segments
    """
    is_power = spectrum.type == "powerspectrum"
    dynspec = DynamicalPowerspectrum() if is_power else DynamicalCrossspectrum()
    powers = np.asarray(spectrum.cs_all)
    dynspec.m = max(int(np.rint(np.max(spectrum.m) / powers.shape[0])), 1)
    if rows is not None:
        powers = powers[rows]
    dynspec.dyn_ps = powers.T
    dynspec.freq = np.asarray(spectrum.freq)
    dynspec.time = np.asarray(starts, dtype=float) + spectrum.segment_size / 2
    dynspec.segment_size = dynspec.dt = float(spectrum.segment_size)
    dynspec.df = float(spectrum.df)
    dynspec.norm = spectrum.norm
    dynspec.gti = spectrum.gti
    # The same for all segments: they are all normalized with the same average count rate
    dynspec.unnorm_conversion = np.median(np.real(spectrum.power / spectrum.unnorm_power))
    return dynspec


def _from_spectrum_file(fname, spectrum):
    """Get the dynamical spectrum from the results of ``HENfspec --save-dyn``."""
    start_from_events = "Please start from the event file or the light curve instead."
    if getattr(spectrum, "cs_all", None) is None:
        raise ValueError(
            f"{fname} only contains an average spectrum. Use the --save-dyn option of HENfspec "
            f"to also save the spectrum of each segment. {start_from_events}"
        )
    starts, _ = time_intervals_from_gtis(spectrum.gti, spectrum.segment_size)
    if np.shape(spectrum.cs_all) != (len(starts), len(spectrum.freq)):
        # E.g. if some segments had no photons, or the file is the sum of more observations
        raise ValueError(
            f"{fname} does not tell the time of each segment: it has {len(spectrum.cs_all)} spectra, "
            f"but the good time intervals contain {len(starts)} segments. {start_from_events}"
        )
    return [_to_dynamical(spectrum, starts)], spectrum


def _from_time_series(data, bintime, fftlen, norm):
    """Calculate the dynamical spectrum of one or two event lists or light curves."""
    is_lc = isinstance(data[0], Lightcurve)
    options = {
        "dt": None if is_lc else bintime,
        "segment_size": fftlen,
        "norm": norm,
        "save_all": True,
        "silent": True,
    }
    if len(data) == 1:
        spectra = [AveragedPowerspectrum(data[0], **options)]
        spectra[0].instr = data[0].instr
    else:
        cross = AveragedCrossspectrum(*data, **options)
        cross.instrs = f"{data[0].instr},{data[1].instr}"
        # The power spectra are needed for the error bars of the cross spectrum
        spectra = [cross] + [AveragedPowerspectrum(d, **options) for d in data]

    average = spectra[0]
    average.fftlen = fftlen
    average.back_phots = 0.0
    average.mjdref = data[0].mjdref

    starts, _ = time_intervals_from_gtis(average.gti, average.segment_size)
    filled = [_has_photons(d, starts, average.segment_size) for d in data]
    good = np.all(filled, axis=0)

    results = []
    for spectrum, used in zip(spectra, [good, *filled]):
        if np.count_nonzero(used) != len(spectrum.cs_all):
            raise ValueError(
                "Cannot find the time of each spectrum. Are the good time intervals ok?"
            )
        results.append(_to_dynamical(spectrum, starts[good], rows=good[used]))
    return results, average


def load_dynspec(files, bintime=None, fftlen=None, norm=None, emin=None, emax=None):
    """Calculate a dynamical spectrum, or read it from a file.

    Parameters
    ----------
    files : list of str
        One file for a dynamical power spectrum, two files for a dynamical cross spectrum.
        They can be event lists or light curves. One file can also be a spectrum saved by
        ``HENfspec --save-dyn``; in this case, the other parameters cannot be used.

    Other Parameters
    ----------------
    bintime : float
        The bin time (default 2^-12 s). Light curves are not rebinned
    fftlen : float
        The length of each segment, in seconds (default 512)
    norm : str
        The normalization of the powers: ``leahy`` (default), ``frac``, ``abs``, or ``none``
    emin, emax : float
        Minimum and maximum energy of the photons

    Returns
    -------
    dynspecs : list of :class:`stingray.DynamicalPowerspectrum` or `stingray.DynamicalCrossspectrum`
        The dynamical spectrum. With two files, it is followed by the dynamical power spectra of each
        file, for the same segments.
    average : :class:`stingray.AveragedPowerspectrum` or :class:`stingray.AveragedCrossspectrum`
        The average of all the segments
    """
    ftypes, data = zip(*[get_file_type(fname) for fname in files])

    if len(files) == 1 and ftypes[0] in ("pds", "cpds"):
        if any(value is not None for value in (bintime, fftlen, norm, emin, emax)):
            raise ValueError(
                f"{files[0]} is already a spectrum: it is too late to choose the bin time, the "
                "length of the segments, the normalization, or the energies"
            )
        return _from_spectrum_file(files[0], data[0])
    if len(files) > 2 or len(set(ftypes)) != 1 or ftypes[0] not in ("events", "lc"):
        raise ValueError(
            "HENdynspec needs one or two files of the same type (events or light curves), "
            "or one spectrum saved by HENfspec --save-dyn"
        )

    if emin is not None or emax is not None:
        if ftypes[0] != "events":
            log.warning("Energy selection only makes sense for event lists")
        else:
            data = [filter_energy(d, emin, emax)[0] for d in data]

    if len(data) == 2:
        first, second = data
        if second.mjdref != first.mjdref:
            second = second.change_mjdref(first.mjdref)
        if ftypes[0] == "lc" and first.dt != second.dt:
            raise ValueError("The two light curves have different bin times")
        data = sync_gtis(first, second)

    return _from_time_series(data, bintime or 2**-12, fftlen or 512, norm or "leahy")


def _peak_strength(powers):
    """Difference of the powers from the median of their spectrum, in units of the scatter.

    Frequency is on the last axis. The median absolute deviation,
    multiplied by 1.4826, is equal to the standard deviation if the noise
    is Gaussian, and does not change if there is a narrow peak.
    """
    residuals = powers - np.median(powers, axis=-1, keepdims=True)
    scatter = 1.4826 * np.median(np.abs(residuals), axis=-1, keepdims=True)
    return residuals / np.where(scatter > 0, scatter, 1)


def _smooth(powers, smooth_bins):
    """Average each power with its neighbors.

    Frequency is on the last axis.
    """
    if smooth_bins is None or smooth_bins < 2:
        return powers
    return uniform_filter1d(powers, int(smooth_bins), axis=-1)


def peaks_of_pure_noise(nbins, m=1, smooth_bins=None, cross=False, nsim=3000, seed=1):
    """Simulate how high the highest peak is, in spectra that only contain white noise.

    Parameters
    ----------
    nbins : int
        Number of frequencies where the peak can be

    Other Parameters
    ----------------
    m : int
        Number of powers averaged in each bin
    smooth_bins : int
        Average each power with its neighbors before looking for the peak
    cross : bool
        Simulate the real part of a cross spectrum, instead of a power spectrum
    nsim : int
        Number of simulated spectra
    seed : int
        Seed of the random numbers: the same seed gives the same results

    Returns
    -------
    threshold : float
        Only 1% of the peaks is stronger than this, compared to the scatter of the noise
    height : float
        Average power of the highest peak, divided by the noise level (of the power spectra)

    Examples
    --------
    The average of the maximum of 100 powers is 1 + 1/2 + 1/3 + ... + 1/100 times the noise level

    >>> _, height = peaks_of_pure_noise(100)
    >>> assert np.isclose(height, np.sum(1 / np.arange(1, 101)), rtol=0.03)
    """
    rng = np.random.default_rng(seed)
    strengths, heights = [], []
    # A few spectra at a time, to use less memory
    for _ in range(int(np.ceil(nsim / 100))):
        powers = rng.gamma(m, 1 / m, (100, nbins))
        if cross:
            # The real part of the product of two independent complex Gaussian variables
            powers = (powers - rng.gamma(m, 1 / m, (100, nbins))) / 2
        strength = _peak_strength(_smooth(powers, smooth_bins))
        peak = np.argmax(strength, axis=1)
        rows = np.arange(100)
        strengths.append(strength[rows, peak])
        heights.append(powers[rows, peak])
    return np.quantile(strengths, 1 - FALSE_ALARM_PROBABILITY), np.mean(heights)


def trace_peak(dynspec, fmin, fmax, track=False, smooth_bins=None, remove_continuum=False):
    """Follow the highest peak of a dynamical spectrum.

    Parameters
    ----------
    dynspec : :class:`stingray.DynamicalPowerspectrum` or :class:`stingray.DynamicalCrossspectrum`
        The dynamical spectrum
    fmin, fmax : float
        Look for the peak between these two frequencies

    Other Parameters
    ----------------
    track : bool
        Look for a peak that moves slowly, using all the segments together
    smooth_bins : int
        Average each power with its neighbors before looking for the peak
    remove_continuum : bool
        Before looking for the peak, remove the median spectrum

    Returns
    -------
    table : :class:`astropy.table.Table`
        One row for each segment. ``frequency`` is NaN where the peak is compatible with noise,
        while ``peak_frequency`` is always the position of the highest peak.
    """
    in_band = (dynspec.freq >= fmin) & (dynspec.freq <= fmax)
    nbins = np.count_nonzero(in_band)
    if nbins < MIN_BINS_FOR_TRACE:
        raise ValueError(
            f"There are only {nbins} frequencies between {fmin:g} and {fmax:g} Hz. At least "
            f"{MIN_BINS_FOR_TRACE} are needed: use a wider interval or longer segments"
        )

    position = dynspec.trace_maximum(
        min_freq=fmin,
        max_freq=fmax,
        smooth_bins=smooth_bins,
        interpolate=True,
        track=track,
        continuum="median" if remove_continuum else None,
    )
    frequency = dynspec.freq[0] + position * dynspec.df

    # Compare with the noise. Now time is on the first axis
    powers = np.real(dynspec.dyn_ps[in_band]).T
    if remove_continuum:
        powers = _peak_strength(powers.T).T
    peak_bin = np.rint(position).astype(int)
    segment = np.arange(peak_bin.size)
    strength = _peak_strength(_smooth(powers, smooth_bins))
    strength = strength[segment, peak_bin - np.flatnonzero(in_band)[0]]
    cross = np.iscomplexobj(dynspec.dyn_ps)
    threshold, height = peaks_of_pure_noise(
        nbins, m=dynspec.m, smooth_bins=smooth_bins, cross=cross
    )
    detected = strength > threshold

    table = Table()
    table["time"] = dynspec.time * u.s
    table["frequency"] = np.where(detected, frequency, np.nan) * u.Hz
    table["detected"] = detected
    table["peak_frequency"] = frequency * u.Hz
    table["peak_power"] = np.real(dynspec.dyn_ps)[peak_bin, segment]
    table["peak_strength"] = strength
    table["time"].info.description = "Middle of the segment, in seconds from MJDREF"
    table["frequency"].info.description = "Frequency of the peak. NaN if it can be noise"
    table["detected"].info.description = "True if pure noise makes such a peak in < 1% of segments"
    table["peak_frequency"].info.description = "Frequency of the highest peak, even if it is noise"
    table["peak_power"].info.description = f"Power of this peak ({dynspec.norm} normalization)"
    table["peak_strength"].info.description = "(Power - median) / scatter of the noise"
    table.meta.update(
        {
            "fmin": float(fmin),
            "fmax": float(fmax),
            "segment_length": float(dynspec.dt),
            "frequency_resolution": float(dynspec.df),
            "track": bool(track),
            "smooth_bins": int(smooth_bins or 1),
            "remove_continuum": bool(remove_continuum),
            "strength_threshold": float(threshold),
            "peak_power_of_pure_noise": float(height),
        }
    )
    return table


def shift_and_add(dynspecs, average, frequencies):
    """Move the spectra so that all peaks have the same frequency, and average them.

    Only the frequencies that are covered by all the spectra are kept, so that all the
    powers are the average of the same number of powers.

    Parameters
    ----------
    dynspecs : list of :class:`stingray.DynamicalPowerspectrum` or `stingray.DynamicalCrossspectrum`
        The dynamical spectra, from :func:`load_dynspec`
    average : :class:`stingray.AveragedPowerspectrum` or :class:`stingray.AveragedCrossspectrum`
        The average spectrum, from :func:`load_dynspec`
    frequencies : array
        Frequency of the peak in each segment

    Returns
    -------
    result : :class:`stingray.AveragedPowerspectrum` or :class:`stingray.AveragedCrossspectrum`
        The average of the shifted spectra. The peak is at the average of ``frequencies``.
    """
    dynspec = dynspecs[0]
    cross = np.iscomplexobj(dynspec.dyn_ps)
    if cross and len(dynspecs) < 3:
        raise ValueError(
            "The spectra of the single files, that are needed for the error bars, are not saved by "
            "HENfspec --save-dyn. To use shift-and-add on a cross spectrum, please start from the "
            "two event files or light curves instead."
        )

    # Stingray uses the first bin *after* each frequency, so give the exact center of a bin
    bins = np.rint((np.asarray(frequencies) - dynspec.freq[0]) / dynspec.df).astype(int)
    centers = dynspec.freq[bins]
    nbins = 2 * min(np.min(bins), dynspec.freq.size - 1 - np.max(bins)) + 1

    def shift(dyn, powers):
        """Shift and add real powers (Stingray 3.0rc1 does not accept complex numbers)."""
        dyn = copy.copy(dyn)
        dyn.dyn_ps = powers
        return dyn.shift_and_add(centers, nbins=nbins)

    def fill(spectrum, dyn):
        """Put the shifted powers in the averaged spectrum."""
        shifted = shift(dyn, np.real(dyn.dyn_ps))
        spectrum.freq = shifted.freq
        spectrum.power = shifted.power
        if np.iscomplexobj(dyn.dyn_ps):
            spectrum.power = shifted.power + 1j * shift(dyn, np.imag(dyn.dyn_ps)).power
        spectrum.unnorm_power = spectrum.power / dyn.unnorm_conversion
        spectrum.m = dyn.m * dyn.dyn_ps.shape[1]
        spectrum.df = dyn.df
        spectrum.power_err = spectrum.power / np.sqrt(spectrum.m)
        spectrum.unnorm_power_err = spectrum.unnorm_power / np.sqrt(spectrum.m)

    result = copy.copy(average)
    # These come from the spectra before the shift
    for attr in ["cs_all", "unnorm_cs_all", "nphots_all", "nphots_subcs", "lag", "lag_err"]:
        if hasattr(result, attr):
            delattr(result, attr)
    fill(result, dynspec)
    if cross:
        result.pds1, result.pds2 = copy.copy(average.pds1), copy.copy(average.pds2)
        fill(result.pds1, dynspecs[1])
        fill(result.pds2, dynspecs[2])
        result._calculate_errors()
        del result.lag_err
    return result


def _image_with_gaps(dynspec):
    """Get the edges of the time bins, and the powers, with empty columns in the gaps."""
    start = dynspec.time - dynspec.dt / 2
    stop = dynspec.time + dynspec.dt / 2
    powers = np.real(dynspec.dyn_ps)
    gaps = np.flatnonzero(start[1:] - stop[:-1] > 0.01 * dynspec.dt) + 1
    edges = np.append(np.insert(start, gaps, stop[gaps - 1]), stop[-1])
    return edges, np.insert(powers, gaps, np.nan, axis=1)


def plot_dynspec(
    dynspec, mjdref=0, freq_interval=None, freq_log=False, trace=None, title=None, figname=None
):
    """Plot a dynamical spectrum.

    Parameters
    ----------
    dynspec : :class:`stingray.DynamicalPowerspectrum` or :class:`stingray.DynamicalCrossspectrum`
        The dynamical spectrum. For cross spectra, the real part (the cospectrum) is plotted

    Other Parameters
    ----------------
    mjdref : float
        Reference date of the times, in MJD
    freq_interval : [float, float]
        Minimum and maximum frequency
    freq_log : bool
        Use a logarithmic frequency axis
    trace : :class:`astropy.table.Table`
        The result of :func:`trace_peak`, to be plotted over the dynamical spectrum
    title : str
        Title of the plot
    figname : str
        Save the figure in this file

    Returns
    -------
    fig : :class:`matplotlib.figure.Figure`
        The figure
    """
    import matplotlib.pyplot as plt

    if freq_interval is not None:
        good = (dynspec.freq >= freq_interval[0]) & (dynspec.freq <= freq_interval[1])
        if not np.any(good):
            raise ValueError(
                f"No frequencies between {freq_interval[0]:g} and {freq_interval[1]:g} Hz"
            )
        dynspec = copy.copy(dynspec)
        dynspec.freq, dynspec.dyn_ps = dynspec.freq[good], dynspec.dyn_ps[good]

    if dynspec.freq.size > MAX_BINS_IN_IMAGE:
        factor = int(np.ceil(dynspec.freq.size / MAX_BINS_IN_IMAGE))
        log.warning(
            f"Too many frequencies for an image: only in the plot, I average them in groups of "
            f"{factor}. To see all of them, use a smaller --freq-interval"
        )
        dynspec = dynspec.rebin_frequency(factor * dynspec.df)

    start = dynspec.gti[0, 0]
    time_edges, powers = _image_with_gaps(dynspec)
    freq_edges = np.append(dynspec.freq - dynspec.df / 2, dynspec.freq[-1] + dynspec.df / 2)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    # A few very high powers should not hide all the rest
    vmin, vmax = np.nanpercentile(powers, [1, 99.7])
    image = ax.pcolormesh(
        # Old versions of Matplotlib do not accept the extended precision, used on Linux
        (time_edges - start).astype(float),
        freq_edges,
        powers,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    kind = "Cospectrum" if np.iscomplexobj(dynspec.dyn_ps) else "Power"
    unit = POWER_UNITS.get(dynspec.norm, dynspec.norm)
    fig.colorbar(image, ax=ax, label=f"{kind} ({unit})", extend="both", pad=0.02)

    if trace is not None:
        # Small markers if there are many, not to hide the image
        size = np.clip(1200 / len(trace), 4, 16)
        for selection, marker, label in [
            (trace["detected"], "o", "Peak"),
            (~trace["detected"], "x", "Highest peak, maybe noise"),
        ]:
            if not np.any(selection):
                continue
            x = (np.asarray(trace["time"])[selection] - start).astype(float)
            y = np.asarray(trace["peak_frequency"])[selection]
            # Black below white, to be visible on all colors
            for color, width in [("k", 2), ("w", 0.8)]:
                style = (
                    {"edgecolors": color, "facecolors": "none"} if marker == "o" else {"c": color}
                )
                ax.scatter(
                    x,
                    y,
                    s=size,
                    marker=marker,
                    linewidths=width,
                    label=label if color == "w" else None,
                    **style,
                )
        ax.legend(loc="upper right", fontsize="small", facecolor="0.6", framealpha=0.8)

    if freq_log:
        ax.set_yscale("log")
    ax.set_xlim(0, float(dynspec.gti[-1, 1] - start))
    ax.set_ylim(freq_edges[0], freq_edges[-1])
    ax.set_xlabel(f"Time (s from MJD {mjdref + start / 86400:.5f})")
    ax.set_ylabel("Frequency (Hz)")
    if title is not None:
        ax.set_title(title, fontsize="medium")
    if figname is not None:
        fig.savefig(figname, dpi=200)
    return fig


@history.command("HENdynspec")
def main(args=None):
    """Main function called by the `HENdynspec` command line script."""
    import argparse

    from .base import _add_default_args, check_negative_numbers_in_args

    description = (
        "Calculate a dynamical spectrum: how the power at each frequency changes with time. "
        "It can plot it, follow a peak that changes frequency, and average the spectra after "
        "moving this peak to the same frequency (shift-and-add)"
    )
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument(
        "files",
        help=(
            "One file for a power spectrum, two files for a cross spectrum. They can be event "
            "lists or light curves. One file can also be a spectrum made by HENfspec --save-dyn"
        ),
        nargs="+",
    )
    parser.add_argument(
        "-b",
        "--bintime",
        type=float,
        default=None,
        help=(
            "Light curve bin time; if negative, interpreted as negative power of 2. "
            "Default: 2^-12. Input light curves always keep their bin time"
        ),
    )
    parser.add_argument(
        "-f",
        "--fftlen",
        type=float,
        default=None,
        help="Length of the segments, in seconds. Default: 512 s",
    )
    parser.add_argument(
        "--norm",
        type=str.lower,
        default=None,
        choices=["leahy", "frac", "abs", "none", "rms"],
        help='Normalization to use (rms is an alias for frac; Default: "leahy")',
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
        "--rebin-freq",
        type=int,
        default=1,
        metavar="N",
        help="Average the powers in groups of N frequencies. Default: 1",
    )
    parser.add_argument(
        "--rebin-time",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Average the spectra in groups of N segments, never across a gap. The segments left "
            "over before a gap are not used. Default: 1"
        ),
    )
    parser.add_argument(
        "--freq-interval",
        type=float,
        default=None,
        nargs=2,
        metavar=("FMIN", "FMAX"),
        help="Only plot these frequencies (in Hz). Default: all",
    )
    parser.add_argument(
        "--freq-log",
        help="Use a logarithmic frequency axis in the plot",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--trace",
        type=float,
        default=None,
        nargs=2,
        metavar=("FMIN", "FMAX"),
        help=(
            "Find the highest peak of each spectrum between these two frequencies (in Hz), plot "
            "it, and save a table with its frequency"
        ),
    )
    parser.add_argument(
        "--track",
        help=(
            "With --trace, look for a peak that moves slowly, using all the segments together. "
            "Useful if the peak is too weak to be seen in the single segments"
        ),
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--smooth-bins",
        type=int,
        default=None,
        metavar="N",
        help=(
            "With --trace, average each power with its neighbors, in a window of N bins, before "
            "looking for the peak. The best N is about the width of the peak"
        ),
    )
    parser.add_argument(
        "--remove-continuum",
        help=(
            "With --trace, remove the median spectrum before looking for the peak. Useful if the "
            "power increases towards low frequencies"
        ),
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--shift-and-add",
        help=(
            "With --trace, move the spectra so that the peaks have the same frequency, average "
            "them, and save the result as a normal spectrum. Warning: this creates a "
            "narrow peak even if there is only noise"
        ),
        default=False,
        action="store_true",
    )
    parser.add_argument("-o", "--outroot", type=str, default=None, help="Root of output file names")
    parser.add_argument(
        "--noplot",
        help="Only create images, do not plot",
        default=False,
        action="store_true",
    )
    parser.add_argument("--figname", help="Figure name", default=None, type=str)
    _add_default_args(parser, ["loglevel", "debug"])

    args = check_negative_numbers_in_args(args)
    args = parser.parse_args(args)

    if args.debug:
        args.loglevel = "DEBUG"
    log.setLevel(args.loglevel)

    if len(args.files) > 2:
        parser.error("Too many files: use one for a power spectrum, two for a cross spectrum")
    if args.trace is None and (
        args.shift_and_add or args.track or args.remove_continuum or args.smooth_bins is not None
    ):
        parser.error("--shift-and-add, --track, --smooth-bins, --remove-continuum need --trace")
    for option in ["trace", "freq_interval"]:
        interval = getattr(args, option)
        if interval is not None and interval[0] >= interval[1]:
            parser.error(f"--{option.replace('_', '-')}: FMIN must be smaller than FMAX")
    for option in ["rebin_freq", "rebin_time", "smooth_bins"]:
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be at least 1")
    if args.bintime == 0 or (args.fftlen is not None and args.fftlen <= 0):
        parser.error("The bin time cannot be 0, and the length of the segments must be positive")

    if args.noplot:
        import matplotlib as mpl

        mpl.use("Agg")

    dynspecs, average = load_dynspec(
        args.files,
        bintime=None if args.bintime is None else interpret_bintime(args.bintime),
        fftlen=args.fftlen,
        norm="frac" if args.norm == "rms" else args.norm,
        emin=args.emin,
        emax=args.emax,
    )

    outroot = args.outroot
    if outroot is None:
        outroot = hen_root(args.files[0]) if len(args.files) == 1 else common_name(*args.files)

    if args.rebin_freq > 1:
        dynspecs = [d.rebin_frequency(args.rebin_freq * d.df) for d in dynspecs]
    if args.rebin_time > 1:
        nsegments = dynspecs[0].time.size
        dynspecs = [d.rebin_time(args.rebin_time * d.dt) for d in dynspecs]
        lost = nsegments - args.rebin_time * dynspecs[0].time.size
        if lost > 0:
            log.warning(f"--rebin-time: {lost} segments of {nsegments} are left over, and not used")

    dynspec = dynspecs[0]
    trace = None
    if args.trace is not None:
        trace = trace_peak(
            dynspec,
            *args.trace,
            track=args.track,
            smooth_bins=args.smooth_bins,
            remove_continuum=args.remove_continuum,
        )
        mjd = average.mjdref + np.asarray(trace["time"]) / 86400
        trace.add_column(mjd * u.day, name="mjd", index=0)
        trace.meta["mjdref"] = float(average.mjdref)
        trace_file = outroot + "_trace.ecsv"
        trace.write(trace_file, overwrite=True)
        ndetected = np.count_nonzero(trace["detected"])
        print(f"The peak is significant in {ndetected} of the {len(trace)} spectra")
        print(f"Frequencies saved in {trace_file}")

    if args.shift_and_add:
        result = shift_and_add(dynspecs, average, trace["peak_frequency"])
        kind = "cpds" if np.iscomplexobj(dynspec.dyn_ps) else "pds"
        sum_file = f"{outroot}_shiftadd_{kind}{HEN_FILE_EXTENSION}"
        save_pds(result, sum_file)
        height = trace.meta["peak_power_of_pure_noise"]
        log.warning(
            "Shift-and-add aligns the highest peaks, so it creates a narrow peak even if there is "
            f"only noise. With these options, white noise can make a peak as high as {height:.2g} "
            "times the noise level"
        )
        print(f"Average of the shifted spectra saved in {sum_file}")

    figname = args.figname
    if args.noplot and figname is None:
        figname = outroot + "_dynspec.png"
    plot_dynspec(
        dynspec,
        mjdref=average.mjdref,
        freq_interval=args.freq_interval,
        freq_log=args.freq_log,
        trace=trace,
        title=", ".join(args.files),
        figname=figname,
    )
    if figname is not None:
        print(f"Figure saved in {figname}")

    if not args.noplot:
        import matplotlib.pyplot as plt

        plt.show()
