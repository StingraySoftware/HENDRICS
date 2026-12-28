# Licensed under a 3-clause BSD style license - see LICENSE.rst
r"""Fractional r.m.s. amplitude of the variability, from power spectra and cross spectra.

The power :math:`P_i` of each frequency bin is transformed to the units of
(r.m.s. / mean)\ :sup:`2` per Hz. The square of the r.m.s. is then the area between the spectrum
and the noise level :math:`N`:

.. math:: S = \sum_i (P_i - N) w_i

where :math:`w_i` is the part of the bin inside the frequency interval (a bin that is partly
inside counts for that part only).

**Errors.** Each bin is the average of :math:`m_i` powers, whose standard deviation is equal to
their expected value. So

.. math:: \sigma_S^2 = \sum_i \frac{P_i^2 w_i^2}{m_i + 1} + \sigma_N^2 \Big(\sum_i w_i\Big)^2

(we have :math:`m_i + 1` instead of :math:`m_i` because the average of :math:`P_i^2` is larger
than the square of the true power, by :math:`1 + 1/m_i`). The error on the r.m.s. is
:math:`\sigma_S / (2 \sqrt{S})`.

**Significance.** It is :math:`S` divided by the standard deviation that it would have if there
was only noise.

**Upper limit.** If the total power is the average of :math:`M` powers, it is distributed as the
expected value times :math:`\chi^2_{2M} / 2M`. The upper limit is the signal for which a total
power as low as the measured one, or lower, has a probability of 1 - confidence. It assumes that
the signal is spread over the interval. If the measured power is below the noise, we use the noise
instead, so that the limit is never unreasonably small. But if it is *much* below the noise (the
significance is lower than minus the threshold for detections), the noise level is wrong, and there
is no upper limit.

In simulations, the true value is below the limit in about 95% of the cases (with a confidence of
0.95), if we calculate the limit every time. If we only look at the cases without a detection, a
signal that is strong enough to be detected often (close to the threshold) is above the limit more
often than that.

**Cross spectra.** We use the real part (cospectrum). The noise level is 0, the variance of each
bin is :math:`(P_1 P_2 + {\rm Re}^2 - {\rm Im}^2) / 2m`, where :math:`P_1` and :math:`P_2` are the
power spectra of the two channels (as in ``stingray.fourier.error_on_averaged_cross_spectrum``),
and the upper limit uses a Gaussian distribution.
"""

import sys

import numpy as np
from scipy.stats import chi2, norm
from stingray.fourier import normalize_periodograms, unnormalize_periodograms
from stingray.stats import amplitude_upper_limit

from astropy import log
from astropy.table import Table

from .io import get_file_type
from .timelags import is_consistent

COLUMNS = {
    "file": "Input file",
    "fmin": "Lower frequency (Hz)",
    "fmax": "Upper frequency (Hz)",
    "rms": "Fractional r.m.s. amplitude (nan if the power is below the noise)",
    "rms_err": "Error on rms (1 sigma)",
    "noise_level": "Noise level that was subtracted, in the units of the spectrum in the file",
    "noise_err": "Error on noise_level (0 if it was not measured)",
    "significance": "Power above the noise, divided by the standard deviation of the noise",
    "detected": "True if significance is at least equal to the threshold",
    "rms_upper_limit": (
        "Upper limit on rms, if not detected (nan if the power is much lower than the noise)"
    ),
    "sine_upper_limit": (
        "Upper limit on the amplitude a of a single sinusoid, rate = mean * (1 + a sin(x)), "
        "if not detected. Not valid for a QPO"
    ),
}


def _bin_width(spec):
    """Width of each frequency bin, in Hz."""
    # HENparfspec does not set df
    df = 1 / (spec.n * spec.dt) if spec.df is None else spec.df
    # Geometrical rebinning joins k bins of width df
    return np.broadcast_to(df * np.asarray(spec.k, dtype=float), np.shape(spec.freq))


def _overlap(spec, fmin, fmax):
    """Width of the part of each bin that is inside a frequency interval, in Hz.

    Examples
    --------
    >>> from stingray import Powerspectrum
    >>> spec = Powerspectrum()
    >>> spec.freq, spec.df, spec.k = np.array([1.0, 2.0, 3.5]), 1.0, np.array([1, 1, 2])
    >>> assert np.allclose(_overlap(spec, 1, 3), [0.5, 1, 0.5])
    """
    if not 0 <= fmin < fmax:
        raise ValueError(f"{fmin:g}-{fmax:g} Hz is not a valid frequency interval")
    freq = np.asarray(spec.freq, dtype=float)
    half_width = 0.5 * _bin_width(spec)
    low, high = freq - half_width, freq + half_width
    overlap = np.clip(np.minimum(high, fmax) - np.maximum(low, fmin), 0, None)
    if not np.any(overlap > 0):
        raise ValueError(f"The spectrum has no data between {fmin:g} and {fmax:g} Hz")
    if fmax > high[-1] + half_width[-1]:
        log.warning(f"The spectrum stops at {high[-1]:g} Hz: the interval up to {fmax:g} Hz is cut")
    return overlap


def _change_norm(power, spec, nphots, old=None, new=None):
    """Change the units of a power.

    If ``old`` or ``new`` is None, it means the units of the spectrum.
    """
    variance = getattr(spec, "variance", None)
    unnorm = unnormalize_periodograms(
        power, spec.dt, spec.n, nphots, variance=variance, norm=old or spec.norm
    )
    return normalize_periodograms(
        unnorm,
        spec.dt,
        spec.n,
        nphots / spec.n,
        n_ph=nphots,
        variance=variance,
        norm=new or spec.norm,
    )


def _check_spectrum(spec):
    """Refuse the spectra for which the calculation is not correct."""
    if getattr(spec, "oversampling", None) is not None:
        raise ValueError(
            "Lomb-Scargle spectra are not supported, because their powers are not independent"
        )
    if spec.type == "powerspectrum":
        if not is_consistent(spec):
            log.warning(
                "This is an average of spectra with different count rates, made by an old version "
                "of HENsumfspec. Only the count rate of the first is known, and it is used for all "
                "of them. Please run HENsumfspec again"
            )
        return
    channels = [getattr(spec, attr, None) for attr in ("pds1", "pds2")]
    if any(getattr(pds, "unnorm_power", None) is None for pds in channels):
        raise ValueError(
            "The power spectra of the two channels are missing. Do not use the option --no-auxil "
            "of HENfspec"
        )
    if not is_consistent(spec):
        raise ValueError(
            "This cross spectrum was made by an old version of HENsumfspec, that only averaged a "
            "part of the data. Please run HENsumfspec again"
        )


def _average_units(value, spec, old=None, new=None):
    """Change the units of a power, like `_change_norm`, in sums of spectra too.

    ``HENsumfspec`` averages spectra that were normalized with different count rates. So, we do
    the calculation with the count rate of each file, and we average the results.
    """
    nphots = getattr(spec, "nphots_files", [float(spec.nphots)])
    values = [_change_norm(value, spec, nph, old=old, new=new) for nph in nphots]
    return float(np.average(values, weights=getattr(spec, "m_files", None)))


def _sine_upper_limit(spec, inside, power, noise, confidence):
    """Upper limit on the amplitude of one sinusoid, in any of the bins inside the interval.

    It is the calculation of ``stingray.Powerspectrum.modulation_upper_limit``, with two changes.
    That function assumes that the noise is the theoretical one, and that the bins were not
    rebinned: the signal is in only one of the bins that were joined, so its power is diluted.
    """
    nphots = float(spec.nphots)
    noise_unnorm = _change_norm(noise, spec, nphots, new="none")
    # Same signal-to-noise ratio, but noise level equal to 2
    counts = nphots**2 / noise_unnorm
    m = np.broadcast_to(spec.m, power.shape)
    n_joined = np.rint(_bin_width(spec) * spec.n * spec.dt)
    limits = []
    # With the same number of averaged powers, the highest power gives the highest limit
    for this_m in np.unique(m[inside]):
        candidates = np.flatnonzero(inside & (m == this_m))
        best = candidates[np.argmax(power[candidates])]
        limit = amplitude_upper_limit(
            2 * max(power[best] / noise, 1),
            counts,
            n=float(this_m),
            c=confidence,
            fft_corr=True,
            nyq_ratio=min(spec.freq[best] * 2 * spec.dt, 1),
            summed_flag=False,
        )
        limits.append(limit * np.sqrt(n_joined[best]))
    return float(np.max(limits))


def _measure_powerspectrum(spec, width, noise_interval, confidence):
    """Area of the excess, its error, error with noise only, upper limit, and noise."""
    power = np.asarray(spec.power, dtype=float)
    m = np.asarray(spec.m, dtype=float)

    if noise_interval is None:
        # It is 2 in the Leahy normalization, by definition
        noise, noise_err = _average_units(2.0, spec, old="leahy"), 0.0
    else:
        noise_width = _overlap(spec, *noise_interval)
        noise = np.sum(power * noise_width) / noise_width.sum()
        noise_err = np.sqrt(np.sum((power * noise_width) ** 2 / (m + 1))) / noise_width.sum()

    total_width = width.sum()
    # Number of powers averaged in the interval
    n_powers = total_width**2 / np.sum(width**2 / m)
    mean_power = np.sum(power * width) / total_width
    noise_area_err = noise_err * total_width

    area = (mean_power - noise) * total_width
    area_err = np.hypot(np.sqrt(np.sum((power * width) ** 2 / (m + 1))), noise_area_err)
    null_err = np.hypot(noise * total_width / np.sqrt(n_powers), noise_area_err)

    base = max(mean_power, noise)
    largest = base * 2 * n_powers / chi2.ppf(1 - confidence, 2 * n_powers)
    margin = np.hypot((largest - base) * total_width, norm.ppf(confidence) * noise_area_err)
    limit = max(area, 0) + margin
    return area, area_err, null_err, limit, n_powers, noise, noise_err


def _measure_cospectrum(spec, width, confidence):
    """Like `_measure_powerspectrum`, for the real part of a cross spectrum."""
    nphots = np.sqrt(float(spec.nphots1) * float(spec.nphots2))
    # In units of the noise level of the photons, so that all values are close to 1
    cross = np.asarray(spec.unnorm_power) / nphots
    # The product of the powers of the two channels is what matters
    p1 = np.asarray(spec.pds1.unnorm_power).real / nphots
    p2 = np.asarray(spec.pds2.unnorm_power).real / nphots
    m = np.asarray(spec.m, dtype=float)
    if getattr(spec, "variance1", None) is not None:
        noise1, noise2 = (v * spec.n / nphots for v in (spec.variance1, spec.variance2))
    else:
        noise1, noise2 = float(spec.nphots1) / nphots, float(spec.nphots2) / nphots

    total_width = width.sum()
    n_powers = total_width**2 / np.sum(width**2 / m)
    area = np.sum(cross.real * width)
    variance = np.clip(p1 * p2 + cross.real**2 - cross.imag**2, 0, None) / (2 * m)
    area_err = np.sqrt(np.sum(variance * width**2))
    null_err = np.sqrt(noise1 * noise2 / (2 * n_powers)) * total_width

    # Largest excess d over the measured value c, so that
    # d = z * standard deviation, when all powers are larger by d
    z2 = norm.ppf(confidence) ** 2 / (2 * n_powers)
    p1, p2 = (np.sum(p * width) / total_width for p in (p1, p2))
    c = max(area / total_width, 0)
    a, b, c0 = 1 - 2 * z2, -z2 * (p1 + p2 + 2 * c), -z2 * (p1 * p2 + c**2)
    excess = (-b + np.sqrt(b**2 - 4 * a * c0)) / (2 * a) if a > 0 else np.inf
    limit = (c + excess) * total_width

    to_frac = nphots / _average_units(1.0, spec, old="frac", new="none")
    return *(value * to_frac for value in (area, area_err, null_err, limit)), n_powers


def measure_rms(spec, fmin, fmax, noise_interval=None, confidence=0.95, threshold=3.0):
    """Measure the fractional r.m.s. of a spectrum between two frequencies.

    Parameters
    ----------
    spec : :class:`stingray.Powerspectrum` or :class:`stingray.Crossspectrum`
        The spectrum. Any normalization, rebinned or not
    fmin, fmax : float
        Frequency interval, in Hz

    Other Parameters
    ----------------
    noise_interval : (float, float)
        Interval where there is only noise, to measure its level. By default, use the
        theoretical level for photon noise. Ignored for cross spectra, whose noise level is 0
    confidence : float
        Confidence level of the upper limits
    threshold : float
        Minimum significance of a detection. Below it, calculate the upper limits

    Returns
    -------
    results : dict
        See ``COLUMNS`` for the meaning of the values
    """
    if not 0.5 < confidence < 1:
        raise ValueError("The confidence level has to be between 0.5 and 1")
    _check_spectrum(spec)
    width = _overlap(spec, fmin, fmax)
    is_cross = spec.type != "powerspectrum"

    if is_cross:
        if noise_interval is not None:
            log.info("The noise level of a cross spectrum is 0: the noise interval is not used")
        noise, noise_err = 0.0, 0.0
        area, area_err, null_err, limit, n_powers = _measure_cospectrum(spec, width, confidence)
    else:
        *areas, n_powers, noise, noise_err = _measure_powerspectrum(
            spec, width, noise_interval, confidence
        )
        to_frac = 1 / _average_units(1.0, spec, old="frac")
        area, area_err, null_err, limit = (value * to_frac for value in areas)

    if n_powers < 30:
        log.warning(
            f"Only {n_powers:.0f} powers were averaged between {fmin:g} and {fmax:g} Hz: "
            "the errors and the significance are not accurate"
        )

    rms = np.sqrt(area) if area > 0 else np.nan
    significance = area / null_err
    detected = bool(significance >= threshold)
    rms_limit = sine_limit = np.nan
    if significance < -threshold:
        # A limit calculated with a wrong noise level could be lower than the true amplitude
        log.warning(
            f"The power between {fmin:g} and {fmax:g} Hz is much lower than the noise level, "
            "which must be wrong (dead time?). No upper limits. "
            "Try to measure the noise near this interval, with --noise-interval"
        )
    elif not detected:
        rms_limit = np.sqrt(limit)
        if not is_cross:
            power = np.asarray(spec.power, dtype=float)
            sine_limit = _sine_upper_limit(spec, width > 0, power, noise, confidence)

    return {
        "fmin": float(fmin),
        "fmax": float(fmax),
        "rms": float(rms),
        "rms_err": float(area_err / (2 * rms)),
        "noise_level": float(noise),
        "noise_err": float(noise_err),
        "significance": float(significance),
        "detected": detected,
        "rms_upper_limit": float(rms_limit),
        "sine_upper_limit": float(sine_limit),
    }


def rms_table(files, intervals, noise_interval=None, confidence=0.95, threshold=3.0):
    """Measure the r.m.s. in many files and frequency intervals.

    Parameters
    ----------
    files : list of str
        Files made by ``HENfspec`` or ``HENrebin``
    intervals : list of (float, float)
        Frequency intervals, in Hz

    Other Parameters
    ----------------
    noise_interval, confidence, threshold
        See `measure_rms`

    Returns
    -------
    table : :class:`astropy.table.Table`
        One row per file and interval. The columns are described in ``COLUMNS``
    """
    rows = []
    for fname in files:
        ftype, spec = get_file_type(fname)
        if ftype not in ("pds", "cpds"):
            raise ValueError(f"{fname} is not a power spectrum or a cross spectrum")
        for fmin, fmax in intervals:
            try:
                results = measure_rms(spec, fmin, fmax, noise_interval, confidence, threshold)
            except ValueError as e:
                raise ValueError(f"{fname}: {e}") from e
            rows.append({"file": str(fname), **results})

    table = Table(rows=rows, names=list(COLUMNS))
    for name, description in COLUMNS.items():
        table[name].description = description
        if name not in ("file", "detected"):
            table[name].format = ".4g"
    table.meta["confidence"] = float(confidence)
    table.meta["threshold"] = float(threshold)
    table.meta["noise_interval"] = (
        "none" if noise_interval is None else [float(f) for f in noise_interval]
    )
    return table


def main(args=None):
    """Main function called by the `HENrms` command line script."""
    import argparse

    from .base import _add_default_args, check_negative_numbers_in_args

    description = (
        "Measure the fractional r.m.s. amplitude of the variability between two frequencies, "
        "from power spectra or cross spectra. If there is no detection, calculate upper limits"
    )
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("files", help="List of files made by HENfspec or HENrebin", nargs="+")
    parser.add_argument(
        "-f",
        "--frequency-interval",
        type=float,
        nargs="+",
        required=True,
        metavar="FREQ",
        help=(
            "Minimum and maximum frequency, in Hz. For many intervals, write many pairs: "
            "e.g. 0.1 1 1 10 means 0.1-1 Hz and 1-10 Hz. Write this option after the files"
        ),
    )
    parser.add_argument(
        "--noise-interval",
        type=float,
        nargs=2,
        default=None,
        metavar=("FMIN", "FMAX"),
        help=(
            "Measure the noise level between these frequencies, where the source should not be "
            "variable. Default: use the theoretical level of the photon noise, that is wrong if "
            "there is dead time. Not used for cross spectra, whose noise level is 0"
        ),
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level of the upper limits. Default: 0.95",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=3.0,
        help=(
            "Minimum significance of a detection, in standard deviations of the noise. "
            "Below it, the upper limits are calculated. Default: 3"
        ),
    )
    parser.add_argument(
        "-o",
        "--outfile",
        type=str,
        default="rms.ecsv",
        help="Output file, in ECSV format. Default: rms.ecsv",
    )
    _add_default_args(parser, ["loglevel", "debug"])

    args = check_negative_numbers_in_args(args)
    args = parser.parse_args(args)

    if args.debug:
        args.loglevel = "DEBUG"
    log.setLevel(args.loglevel)

    freqs = args.frequency_interval
    if len(freqs) % 2 != 0:
        parser.error("Frequency intervals need an even number of values")

    try:
        table = rms_table(
            args.files,
            list(zip(freqs[::2], freqs[1::2])),
            noise_interval=args.noise_interval,
            confidence=args.confidence,
            threshold=args.threshold,
        )
    except ValueError as e:
        sys.exit(f"HENrms: {e}")

    table.pprint(max_lines=-1, max_width=-1)
    table.write(args.outfile, format="ascii.ecsv", overwrite=True)
