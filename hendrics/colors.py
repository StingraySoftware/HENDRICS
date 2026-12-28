# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Functions to calculate colors and hardness."""

import numpy as np
from stingray.lightcurve import Lightcurve

from astropy import log

from . import history
from .base import hen_root
from .io import HEN_FILE_EXTENSION, load_events, save_lcurve

# With this number of photons in both bands, the error on the color is about 30%
DEFAULT_MIN_COUNTS = 20


def split_at_median(files, band=None, use_pi=False):
    """Divide the whole energy band in two, at the median energy of the photons.

    In this way, the two bands have about the same number of photons, for any mission and source.

    Parameters
    ----------
    files : list of str
        Event files made by ``HENreadevents``. The bands are the same for all of them

    Other Parameters
    ----------------
    band : ``[emin, emax]``
        Only use the photons in this band. Default: all of them
    use_pi : bool
        Use the PI channels, and not the energies in keV

    Returns
    -------
    limits : list of float or None
        The limits of the two bands: ``[lowest, median, median, highest]``. The median has three
        significant digits. If it is not possible to divide the photons in two, the result is None
    """
    energies = []
    for f in files:
        events = load_events(f)
        values = events.pi if use_pi else events.energy
        if values is None:
            raise ValueError(
                f"{'PI' if use_pi else 'Energy'} information not found in file {f}. "
                + ("" if use_pi else "Use --use-pi if you want to use PI channels instead.")
            )
        values = np.asarray(values, dtype=float)
        good = np.isfinite(values)
        if band is not None:
            good &= (values >= band[0]) & (values < band[1])
        energies.append(values[good])
    energies = np.concatenate(energies)
    if energies.size == 0:
        return None

    # The upper limit of a band is not in the band, so it has to be larger than all the energies
    lowest, highest = band or (np.floor(energies.min()), np.floor(energies.max()) + 1)
    median = float(f"{np.median(energies):.3g}")
    if not (np.any(energies < median) and np.any(energies >= median)):
        return None
    return [float(lowest), median, median, float(highest)]


def _divide_in_bins(gti, bintime):
    """Divide each good time interval in bins, starting from its beginning.

    Returns
    -------
    edges : list of array
        For each good time interval that contains at least one bin, the edges of its bins. The last
        edge is the end of the interval, so the last bin is shorter than the others (or empty)

    Examples
    --------
    >>> edges = _divide_in_bins(np.array([[0, 25], [30, 35], [40, 60]]), 10)
    >>> assert np.array_equal(edges[0], [0, 10, 20, 25])
    >>> assert np.array_equal(edges[1], [40, 50, 60, 60])
    """
    edges = []
    for start, stop in gti:
        # Accept a small difference, that can come from rounding
        n_bins = int((stop - start + 1e-5) // bintime)
        if n_bins > 0:
            edges.append(np.append(start + np.arange(n_bins + 1) * bintime, stop))
            edges[-1][-2:] = np.minimum(edges[-1][-2:], stop)
    return edges


def _join_bins(counts, min_counts):
    """Join consecutive bins, until they have enough photons in both energy bands.

    Parameters
    ----------
    counts : list of array
        For each good time interval, the photons in each bin: an array with two rows, one for each
        energy band. The last bin is the time left at the end of the interval, shorter than a bin
    min_counts : int
        Minimum number of photons in each band

    Returns
    -------
    bins : list of ``[(first_interval, first_bin), (last_interval, last_bin), total]``
        The first and the last of the bins that were joined, and their photons in the two bands

    Examples
    --------
    The third bin needs the photons of the fourth. The last bin has only one photon: it is joined
    to the one before.

    >>> counts = np.array([[5, 5, 2, 3, 1, 0], [6, 7, 9, 9, 0, 0]])
    >>> bins = _join_bins([counts], 5)
    >>> [(first[1], last[1]) for first, last, _ in bins]
    [(0, 0), (1, 1), (2, 5)]
    >>> assert np.array_equal(bins[-1][2], [6, 18])
    """
    bins, current = [], None
    for i, interval in enumerate(counts):
        n_bins = interval.shape[1]
        for j in range(n_bins):
            if current is None:
                if j == n_bins - 1:
                    # The time left at the end is only used if photons are missing
                    break
                current = [(i, j), (i, j), interval[:, j]]
            else:
                current[1:] = [(i, j), current[2] + interval[:, j]]
            if np.all(current[2] >= min_counts):
                bins.append(current)
                current = None
        # Do not go over a gap, if there is a bin just before
        if current is not None and bins and bins[-1][1][0] == i:
            bins[-1][1:] = [current[1], bins[-1][2] + current[2]]
            current = None
    return bins


def calculate_colors(events, energies, bintime, min_counts=DEFAULT_MIN_COUNTS, use_pi=False):
    """Calculate how the ratio between the photons in two energy bands changes with time.

    Parameters
    ----------
    events : :class:`stingray.EventList`
        The events
    energies : ``[[e0, e1], [e2, e3]]``
        The two energy bands, in keV. The color is the number of photons in the second band,
        divided by the number of photons in the first
    bintime : float
        The length of the bins, in seconds. It is the minimum length if ``min_counts`` is not 0

    Other Parameters
    ----------------
    min_counts : int
        Join consecutive bins, until they have at least this number of photons in both bands. If
        0, all the bins have the same length, and the color is NaN if a band has no photons
    use_pi : bool
        The energies are PI channels, not keV

    Returns
    -------
    color : :class:`stingray.Lightcurve` or None
        The color is in ``countrate``, its error in ``countrate_err``. ``dt`` is an array if the bins
        have different lengths. If it is not possible to calculate it, there is a warning and
        the result is None
    """
    edges = _divide_in_bins(events.gti, bintime)
    if len(edges) == 0:
        log.warning(
            f"Cannot calculate the color: no good time interval is as long as {bintime:g} s"
        )
        return None

    times = [events.time[events.get_energy_mask(band, use_pi=use_pi)] for band in energies]
    counts = [np.array([np.diff(np.searchsorted(t, e)) for t in times]) for e in edges]

    if min_counts > 0:
        bins = _join_bins(counts, min_counts)
    else:
        bins = [
            [(i, j), (i, j), interval[:, j]]
            for i, interval in enumerate(counts)
            for j in range(interval.shape[1] - 1)
        ]

    soft, hard = np.array([total for _, _, total in bins]).reshape(-1, 2).T
    if not np.any((soft > 0) & (hard > 0)):
        n_soft, n_hard = np.sum([np.sum(c, axis=1) for c in counts], axis=0)
        unit = "PI" if use_pi else "keV"
        (e0, e1), (e2, e3) = energies
        log.warning(
            f"Cannot calculate the color: not enough photons. There are {n_soft} at {e0:g}-{e1:g} "
            f"{unit} and {n_hard} at {e2:g}-{e3:g} {unit}, and each bin needs at least "
            f"{max(min_counts, 1)} in both bands"
        )
        return None

    starts = np.array([edges[i][j] for (i, j), _, _ in bins])
    stops = np.array([edges[i][j + 1] for _, (i, j), _ in bins])
    lengths = (stops - starts).astype(float)
    longest = np.max(lengths)
    if np.allclose(lengths, float(bintime), rtol=0, atol=2e-5):
        lengths = bintime
    else:
        log.warning(
            f"To have at least {min_counts} photons in both bands, the bins are up to "
            f"{longest:g} s long, instead of {bintime:g} s"
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((soft > 0) & (hard > 0), hard / soft, np.nan)
        # The numbers of photons in the two bands are independent, so we sum the squares of
        # their relative errors
        error = ratio * np.sqrt(1 / soft + 1 / hard)

    return Lightcurve(
        time=(starts + stops) / 2,
        counts=ratio,
        err=error,
        input_counts=False,
        err_dist="gauss",
        gti=events.gti,
        dt=lengths,
        skip_checks=True,
    )


@history.command("HENcolors")
def main(args=None):
    """Main function called by the `HENcolors` command line script."""
    import argparse

    from .base import _add_default_args, check_negative_numbers_in_args

    description = "Calculate color light curves"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("files", help="List of files", nargs="+")
    parser.add_argument(
        "-e",
        "--energies",
        nargs=4,
        default=None,
        type=float,
        help="The energy boundaries in keV used to calculate "
        "the color. E.g. -e 2 3 4 6 means that the "
        "color will be calculated as 4.-6./2.-3. keV. "
        "If --use-pi is specified, these are interpreted "
        "as PI channels. Default: all the energies in the files, "
        "divided in two at the median energy of the photons",
    )

    parser.add_argument(
        "--min-counts",
        type=int,
        default=DEFAULT_MIN_COUNTS,
        help="Minimum number of photons in each bin, in both energy bands. If there are "
        "fewer, consecutive bins are joined. Use 0 to have bins of the same length, "
        f"with any number of photons. Default {DEFAULT_MIN_COUNTS}",
    )

    args = check_negative_numbers_in_args(args)
    _add_default_args(parser, ["bintime", "usepi", "output", "loglevel", "debug"])
    args = parser.parse_args(args)
    files = args.files
    if args.min_counts < 0:
        parser.error("--min-counts cannot be negative")
    if args.debug:
        args.loglevel = "DEBUG"

    log.setLevel(args.loglevel)

    if args.outfile is not None and len(files) > 1:
        raise ValueError("Specify --output only when processing a single file")
    if args.energies is None:
        args.energies = split_at_median(files, use_pi=args.use_pi)
        if args.energies is None:
            raise ValueError(
                "Cannot divide the photons in two energy bands: there are no photons, or they all "
                "have the same energy"
            )
    energies = [
        [args.energies[0], args.energies[1]],
        [args.energies[2], args.energies[3]],
    ]
    for f in history.one_at_a_time(files):
        events = load_events(f)
        if not args.use_pi and events.energy is None:
            raise ValueError(
                f"Energy information not found in file {f}. "
                "Use --use-pi if you want to use PI channels "
                "instead."
            )
        scolor = calculate_colors(
            events, energies, args.bintime, min_counts=args.min_counts, use_pi=args.use_pi
        )
        if scolor is None:
            log.warning(f"{f}: no output file")
            continue

        outfile = args.outfile
        if outfile is None:
            label = "_E_"
            if args.use_pi:
                label = "_PI_"
            label += "{3:g}-{2:g}_over_{1:g}-{0:g}".format(*args.energies)
            outfile = hen_root(f) + label + HEN_FILE_EXTENSION
        scolor.e_intervals = np.asarray([float(k) for k in args.energies])
        scolor.use_pi = args.use_pi
        save_lcurve(scolor, outfile, lctype="Color")
        print(outfile)
