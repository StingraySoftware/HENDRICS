# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Quicklook plots."""

import copy
import os
import re
import sys
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from stingray.gti import create_gti_mask
from stingray.power_colors import plot_hues, plot_power_colors
from stingray.utils import assign_value_if_none

from astropy import log
from astropy.table import Table

from .base import deorbit_events, get_file_extension, splitext_improved
from .base import pds_detection_level as detection_level
from .efsearch import analyze_qffa_results
from .fold import filter_energy
from .io import (
    HEN_FILE_EXTENSION,
    find_file_in_allowed_paths,
    get_file_type,
    is_string,
    load_data,
    load_events,
    load_lcurve,
    load_pds,
    save_as_qdp,
)

# Colors that color-blind people can distinguish (Okabe & Ito palette)
TABLE_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
TABLE_MARKERS = ["o", "s", "^", "D", "v"]

VARENERGY_COLUMNS = ["start_energy", "stop_energy", "spectrum", "error"]
# We do not know if the energies are in keV or PI channels, if this is not written in the file
UNKNOWN_ENERGY_LABEL = "Energy (keV, or PI channel)"

# Old files can have these names for the normalization of the spectra
OLD_NORM_NAMES = {"rms": "frac"}

EXCVAR_LABELS = {
    "fvar": "Fractional r.m.s. amplitude",
    "excvar": "Excess variance (counts$^2$)",
    "norm_excvar": "Normalized excess variance",
}

# Tables that we recognize from the names of their columns
SIMPLE_TABLES = {
    # Pulse profile, from HENplot itself when it plots the results of a search
    ("phase", "profile", "err"): dict(
        x="phase", xlabel="Phase", y="profile", ylabel="Counts", yerr="err"
    ),
    # Statistic around the candidates of HENefsearch and HENzsearch
    ("freq", "stat"): dict(
        x="freq", xlabel="Frequency (Hz)", y="stat", ylabel="Statistic", line=True
    ),
    ("fdot", "stat"): dict(
        x="fdot", xlabel="Frequency derivative (Hz/s)", y="stat", ylabel="Statistic", line=True
    ),
    # HENz2vspf
    ("pf", "z2"): dict(
        x="pf", xlabel="Pulsed fraction (%)", y="z2", ylabel="$Z^2_n$ statistic", ylog=True
    ),
    # HENfold
    ("E", "Ee", "pf", "pfe"): dict(
        x="E",
        xlabel=UNKNOWN_ENERGY_LABEL,
        y="pf",
        ylabel="Pulsed fraction (%)",
        xerr="Ee",
        yerr="pfe",
        xlog=True,
    ),
    # HENzsearch --transient
    ("step", "nave", "best_f", "max_stat"): dict(
        x="best_f", xlabel="Frequency (Hz)", y="max_stat", ylabel=r"Significance ($\sigma$)"
    ),
}

# Files that HENDRICS can read, but contain nothing to plot
NOT_PLOTTABLE = {
    "events": "it is a list of events. Make a light curve with HENlcurve, and plot it",
    "gti": "it is a list of good time intervals",
}


class CannotPlotError(ValueError):
    """The file cannot be plotted.

    The message is the reason, in one line.
    """


@dataclass
class _Panel:
    """What to plot in one panel: ``curves`` is a list of (y, yerr, label)."""

    ylabel: str
    curves: list
    ylog: bool = False
    # Draw a line at zero. These values can be negative: no logarithmic axis.
    zero_line: bool = False
    # Limits of the vertical axis, or "robust" to ignore the points with the largest errors.
    # Triangles mark the points outside the limits.
    ylim: object = None


@dataclass
class _TablePlot:
    """How to plot a table: one or more panels with the same horizontal axis."""

    x: np.ndarray
    xlabel: str
    panels: list = field(default_factory=list)
    xerr: np.ndarray = None
    xlog: bool = False
    title: str = None
    # Join the points with a line
    line: bool = False
    # The horizontal axis shows the difference from this value
    xref: float = 0.0


def _read_qdp(fname):
    """Read a QDP file.

    Astropy cannot read infinite errors, or files with more than one ``READ`` line, as those of
    ``HENlags`` and ``HENexcvar``.

    Returns
    -------
    table : :class:`astropy.table.Table`
        If the file is from ``HENvarenergy``, the columns have the original names. Otherwise, they
        are ``col1``, ``col2``, etc.; the errors are ``col1_err`` if symmetric, or ``col1_perr``
        and ``col1_nerr``.
    """
    errors, rows, has_names = {}, [], False
    with open(fname) as fobj:
        for line in fobj:
            line = line.partition("!")
            words = line[0].split()
            if not words:
                has_names = has_names or line[2].split() == VARENERGY_COLUMNS
                continue
            if words[0].upper() == "READ" and len(words) > 1:
                for column in words[2:]:
                    errors[int(column)] = words[1].upper()
                continue
            try:
                rows.append([np.nan if w.upper() == "NO" else float(w) for w in words])
            except ValueError:
                # Commands for the plot, such as LABEL
                if words[0][0].isalpha() or words[0][0] == "@":
                    continue
                raise

    if len(rows) == 0:
        raise CannotPlotError("there are no data in the file")
    n_columns = len(rows[0])
    if any(len(row) != n_columns for row in rows):
        raise CannotPlotError("the lines of the file have different numbers of columns")

    names, i = [], 1
    while len(names) < n_columns:
        suffixes = {"SERR": ["", "_err"], "TERR": ["", "_perr", "_nerr"]}
        names.extend(f"col{i}{suffix}" for suffix in suffixes.get(errors.get(i), [""]))
        i += 1
    if has_names and n_columns == len(VARENERGY_COLUMNS):
        names = VARENERGY_COLUMNS
    if len(names) != n_columns:
        raise CannotPlotError("the READ lines do not agree with the number of columns")
    return Table(np.array(rows, dtype=float), names=names)


def _load_for_plot(fname):
    """Read any file, and return its type and contents.

    The type is ``"table"`` for generic tables, and the one of `get_file_type` for the rest.
    """
    if not os.path.exists(fname):
        raise CannotPlotError("the file does not exist")

    table = None
    ext = get_file_extension(fname).lower()
    try:
        if ext == ".qdp":
            return "table", _read_qdp(fname)
        if ext in [".csv", ".dat"]:
            # Some of our .csv files have spaces between the columns, not commas
            table = Table.read(fname, format="ascii")
        elif ext == ".ecsv":
            table = Table.read(fname, format="ascii.ecsv")
    except CannotPlotError:
        raise
    except Exception as e:
        raise CannotPlotError(f"it is not a valid {ext} table") from e

    if table is not None and (
        _describe_known_table(table, fname) is not None
        # Lists of candidates. They have a "power" column, but they are not power spectra
        or {"fdot", "power"} <= set(table.colnames)
    ):
        return "table", table

    try:
        return get_file_type(fname)
    except Exception as e:
        if table is None:
            try:
                table = load_data(fname)
            except Exception:
                table = None
        if isinstance(table, Table):
            return "table", table
        raise CannotPlotError("the type of the file is not recognized") from e


def _format_interval(interval, unit):
    return f"{interval[0]:g}–{interval[1]:g} {unit}"


def _describe_varenergy(table, name):
    """Describe the plot of the tables written by ``HENvarenergy``."""
    meta = table.meta
    use_pi = meta.get("use_pi")
    unit = "PI" if use_pi else "keV"

    # The kind of spectrum is not in the file. In part we understand it from the metadata, that are
    # only in ECSV files, and otherwise from the name.
    match = re.search("_(rms|lag|cov|count)$", name)
    kind = match.group(1) if match else None
    if "freq_interval" in meta:
        if meta["freq_interval"] is None:
            kind = "count"
        elif "norm" not in meta:
            kind = "lag"
        elif kind not in ["rms", "cov"]:
            kind = None

    ylabel = {
        "rms": "r.m.s. amplitude",
        "cov": "Covariance",
        "lag": "Time lag (s)",
        "count": "Number of photons",
    }.get(kind, "Spectrum")
    if kind in ["rms", "cov"] and "norm" in meta:
        ylabel = (
            f"Fractional {ylabel.lower()}" if meta["norm"] == "frac" else f"{ylabel} (counts/s)"
        )

    title = None
    if meta.get("freq_interval") is not None:
        title = _format_interval(meta["freq_interval"], "Hz")
        if kind in ["lag", "cov"] and meta.get("ref_band") is not None:
            ref_band = np.ravel(meta["ref_band"])
            title += ", reference: "
            title += _format_interval(ref_band, unit) if np.isfinite(ref_band[1]) else "all photons"

    start, stop = np.asarray(table["start_energy"]), np.asarray(table["stop_energy"])
    return _TablePlot(
        x=(start + stop) / 2,
        xerr=(stop - start) / 2,
        xlabel={True: "PI channel", False: "Energy (keV)"}.get(use_pi, UNKNOWN_ENERGY_LABEL),
        xlog=not use_pi and np.all(start > 0),
        title=title,
        panels=[
            _Panel(ylabel, [(table["spectrum"], table["error"], None)], zero_line=kind == "lag")
        ],
    )


def _describe_lag_table(table):
    """Describe the plot of the table with lags and coherence written by ``HENlags``."""
    panels = [
        _Panel(
            "Time lag (s)",
            [(table["time_lag"], table["time_lag_err"], None)],
            zero_line=True,
            ylim="robust",
        )
    ]
    curves = []
    for kind, label in [("raw", "with photon noise"), ("intrinsic", "without photon noise")]:
        value, error = table[f"{kind}_coherence"], table[f"{kind}_coherence_err"]
        if not np.any(np.isfinite(value)):
            continue
        if kind == "intrinsic":
            error = [
                value - table[f"{kind}_coherence_low"],
                table[f"{kind}_coherence_high"] - value,
            ]
        curves.append((value, error, label))
    if curves:
        panels.append(_Panel("Coherence", curves, ylim=(-0.05, 1.15)))
    return _TablePlot(
        x=table["frequency"],
        xerr=table["frequency_width"] / 2,
        xlabel="Frequency (Hz)",
        xlog=True,
        panels=panels,
    )


def _describe_simple(table, x, xlabel, y, ylabel, xerr=None, yerr=None, ylog=False, **kwargs):
    """Describe a plot with one panel and one curve.

    ``x``, ``y``, etc. are column names.
    """
    return _TablePlot(
        x=table[x],
        xerr=None if xerr is None else table[xerr],
        xlabel=xlabel,
        panels=[_Panel(ylabel, [(table[y], None if yerr is None else table[yerr], None)], ylog)],
        **kwargs,
    )


def _describe_known_qdp(table, name):
    """Describe the plot of the QDP files written by HENDRICS (None if it is not one of them).

    These files do not say what is inside: we need the name that HENDRICS gives to the file.
    We also check that the columns are those that we expect.
    """
    columns = table.colnames
    plot = None
    excvar = re.search("_(norm_excvar|excvar|fvar)$", name)
    if name.endswith("_lags") and columns in (["col1", "col2"], ["col1", "col2", "col2_err"]):
        if np.all(table["col1"] > 0) and np.all(np.diff(table["col1"]) > 0):
            yerr = "col2_err" if "col2_err" in columns else None
            plot = _describe_simple(
                table, "col1", "Frequency (Hz)", "col2", "Time lag (s)", yerr=yerr, xlog=True
            )
            plot.panels[0].zero_line = True
            plot.panels[0].ylim = "robust"
    elif excvar and columns == ["col1", "col1_err", "col2", "col2_err"]:
        start = float(table["col1"][0] - table["col1_err"][0])
        xlabel, ylabel = f"Time (s from MET {start:.12g})", EXCVAR_LABELS[excvar.group(1)]
        plot = _describe_simple(
            table, "col1", xlabel, "col2", ylabel, "col1_err", "col2_err", xref=start
        )
    elif name.endswith("_phasetag") and columns == ["col1", "col2", "col3"]:
        if np.all((table["col1"] >= 0) & (table["col1"] <= 2)):
            plot = _describe_simple(table, "col1", "Phase", "col2", "Counts", yerr="col3")
    return plot


def _describe_known_table(table, fname):
    """Describe how to plot a table written by HENDRICS, or return None if we do not know it."""
    name = os.path.basename(splitext_improved(fname)[0])
    columns = table.colnames

    if columns == VARENERGY_COLUMNS:
        return _describe_varenergy(table, name)
    if {"frequency", "frequency_width", "time_lag", "raw_coherence"} <= set(columns):
        return _describe_lag_table(table)
    if tuple(columns) in SIMPLE_TABLES:
        plot = _describe_simple(table, **SIMPLE_TABLES[tuple(columns)])
        if "z2" in columns:
            # In this file, the pulsed fraction is between 0 and 1
            plot.x = plot.x * 100
        return plot
    return _describe_known_qdp(table, name)


def _describe_generic_qdp(table):
    """Describe the plot of a QDP file when we do not know what it contains."""

    def errors(column):
        if f"{column}_err" in table.colnames:
            return table[f"{column}_err"]
        if f"{column}_perr" in table.colnames:
            return [np.abs(table[f"{column}_nerr"]), np.abs(table[f"{column}_perr"])]
        return None

    values = [name for name in table.colnames if re.fullmatch(r"col\d+", name)]
    if len(values) < 2:
        raise CannotPlotError("it has only one column")
    labels = [name.replace("col", "Column ") for name in values]
    if len(values) == 2:
        ylabel, curves = labels[1], [(table[values[1]], errors(values[1]), None)]
    else:
        ylabel = "Value"
        curves = [(table[v], errors(v), label) for v, label in zip(values[1:], labels[1:])]
    return _TablePlot(
        x=table[values[0]],
        xerr=errors(values[0]),
        xlabel=labels[0],
        panels=[_Panel(ylabel, curves)],
        line=True,
    )


def _describe_table(table, fname):
    """Describe how to plot a table, or explain why it is not possible."""
    plot = _describe_known_table(table, fname)
    if plot is not None:
        return plot
    if "col1" in table.colnames and get_file_extension(fname).lower() == ".qdp":
        return _describe_generic_qdp(table)

    kind = "unknown table"
    if {"fdot", "power"} <= set(table.colnames):
        kind = "it is a list of candidates"
    columns = ", ".join(table.colnames)
    raise CannotPlotError(
        f"{kind}. To plot two of its columns, use --axes X Y. The columns are: {columns}"
    )


def _describe_color(lc):
    """Describe the plot of a file from ``HENcolors``: the color against time."""
    start = float(np.min(lc.gti))
    unit = "PI" if getattr(lc, "use_pi", False) else "keV"
    label = "Color {3:g}–{2:g} / {1:g}–{0:g} ".format(*lc.e_intervals) + unit
    return _TablePlot(
        x=lc.time,
        xerr=np.broadcast_to(lc.dt / 2, len(lc.time)),
        xlabel=f"Time (s from MET {start:.12g})",
        xref=start,
        panels=[_Panel(label, [(lc.countrate, lc.countrate_err, None)])],
    )


def _set_readable_log_ticks(axis, limits):
    """Write numbers such as 5 and 20 instead of powers of ten, if there are few powers of ten."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    decades = np.log10(limits[1] / limits[0])
    if decades < 2:
        axis.set_major_locator(LogLocator(subs=(1, 2, 3, 5) if decades < 1.2 else (1, 2, 5)))
        axis.set_minor_formatter(NullFormatter())
    if limits[0] >= 1e-3 and limits[1] <= 1e4:
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def _robust_limits(y, yerr):
    """Limits of the vertical axis that ignore the points with the largest errors.

    At low frequencies, the errors on the time lags can be thousands of times larger than at
    high frequencies: the good points would all seem equal to zero. Returns None if the usual
    limits are fine.
    """
    size = np.abs(y) if yerr is None else yerr
    good = np.isfinite(y) & np.isfinite(size)
    if not np.any(good):
        return None
    y, size, bar = y[good], size[good], 0 if yerr is None else yerr[good]
    top, bottom = y + bar, y - bar
    use = size <= 10 * np.median(size)
    low, high = min(bottom[use].min(), 0), max(top[use].max(), 0)
    if top.max() - bottom.min() < 5 * (high - low):
        return None
    margin = 0.1 * (high - low)
    return low - margin, high + margin


def _mark_points_outside(ax, x, y, limits, color):
    """Draw a triangle at the edge of the plot for each point outside.

    Return their number.
    """
    n_points = 0
    for outside, edge, marker in [(y > limits[1], 1, "^"), (y < limits[0], 0, "v")]:
        n_points += np.sum(outside)
        ax.plot(
            x[outside],
            np.full(np.sum(outside), 0.03 + 0.94 * edge),
            transform=ax.get_xaxis_transform(),
            color=color,
            marker=marker,
            mfc="none",
            ms=6,
            ls="none",
        )
    return n_points


def plot_table(plot, fname, figname=None, xlog=None, ylog=None, output_data_file=None):
    """Plot the tables written by HENDRICS, with error bars.

    Parameters
    ----------
    plot : :class:`_TablePlot`
        The description of the plot
    fname : str
        The name of the file, used as the name of the figure

    Other Parameters
    ----------------
    figname : str
        Save the figure in this file
    xlog, ylog : bool
        Use logarithmic (if True) or linear (if False) axes. By default, it depends on the data
    output_data_file : str
        Save the plotted data in this file, in QDP format
    """
    import matplotlib.pyplot as plt

    xlog = assign_value_if_none(xlog, plot.xlog)
    if ylog and any(panel.zero_line for panel in plot.panels):
        raise CannotPlotError("the lags can be negative, and --ylog cannot show them")

    def to_float(values):
        return None if values is None else np.asarray(values, dtype=float)

    # Subtract before the conversion, to maintain the precision
    x, xerr = to_float(np.asarray(plot.x) - plot.xref), to_float(plot.xerr)
    if not any(np.any(np.isfinite(to_float(y))) for p in plot.panels for y, _, _ in p.curves):
        raise CannotPlotError("all the values are NaN (not a number)")
    if xlog and not np.any(x > 0):
        raise CannotPlotError("no positive values on the horizontal axis: --xlog cannot show them")

    # At this size, the labels are still readable (7 points) in a column of a journal
    n_panels = len(plot.panels)
    fig, axes = plt.subplots(
        n_panels,
        1,
        num=fname,
        clear=True,
        sharex=True,
        squeeze=False,
        figsize=(5, 3.6 if n_panels == 1 else 5),
        layout="constrained",
    )
    axes = axes[:, 0]

    def errors_for_qdp(errors):
        return errors.T if errors is not None and errors.ndim == 2 else errors

    out, out_err = [np.asarray(plot.x)], [errors_for_qdp(xerr)]
    no_error, n_outside = 0, 0
    for ax, panel in zip(axes, plot.panels):
        panel_ylog = assign_value_if_none(ylog, panel.ylog)
        if xlog:
            ax.set_xscale("log", nonpositive="clip")
        if panel_ylog:
            ax.set_yscale("log", nonpositive="clip")
        if panel.zero_line:
            ax.axhline(0, color="grey", ls=":", lw=1, zorder=0)

        for i, (y, yerr, label) in enumerate(panel.curves):
            y, yerr = to_float(y), to_float(yerr)
            out.append(y)
            out_err.append(errors_for_qdp(yerr))

            hidden = np.isfinite(y) & ((panel_ylog and y <= 0) | (xlog and x <= 0))
            if np.any(hidden):
                log.warning(
                    f"{fname}: {np.sum(hidden)} points are not in the plot: a logarithmic axis "
                    "only shows positive values"
                )

            style = dict(
                color=TABLE_COLORS[i % len(TABLE_COLORS)],
                marker=TABLE_MARKERS[i % len(TABLE_MARKERS)],
                ms=4 if len(x) < 100 else 2,
                ls="-" if plot.line else "none",
                lw=1,
            )
            good = np.isfinite(y)
            if yerr is not None and np.any(np.isfinite(yerr)):
                good = good & np.all(np.isfinite(np.atleast_2d(yerr)), axis=0)
                # Rounding can give very small negative errors
                yerr = np.where(good, np.maximum(yerr, 0), np.nan)
                empty = np.isfinite(y) & ~good
                no_error += np.sum(empty)
                ax.plot(x[empty], y[empty], **{**style, "ls": "none", "mfc": "none", "alpha": 0.5})
            else:
                yerr = None
            ax.errorbar(
                x,
                np.where(good, y, np.nan),
                xerr=xerr,
                yerr=yerr,
                elinewidth=1,
                label=label,
                **style,
            )

            limits = panel.ylim
            if is_string(limits):
                limits = _robust_limits(y, yerr)
            if limits is not None:
                ax.set_ylim(limits)
                n_outside += _mark_points_outside(ax, x, y, limits, style["color"])

        ax.set_ylabel(panel.ylabel)
        if any(label is not None for _, _, label in panel.curves):
            ax.legend(loc="best")

    if no_error > 0:
        log.info(f"{fname}: the empty symbols are {no_error} points without a valid error")
    if n_outside > 0:
        log.info(f"{fname}: the triangles are {n_outside} points outside the plot")
    if xlog:
        # With error bars, Matplotlib's automatic limits are wrong
        width = 0 if xerr is None else xerr
        edges = np.concatenate([np.ravel(x - width), np.ravel(x + width), x])
        edges = edges[np.isfinite(edges) & (edges > 0)]
        margin = (edges.max() / edges.min()) ** 0.04
        axes[-1].set_xlim(edges.min() / margin, edges.max() * margin)
        _set_readable_log_ticks(axes[-1].xaxis, axes[-1].get_xlim())
    axes[-1].set_xlabel(plot.xlabel)
    if plot.title is not None:
        axes[0].set_title(plot.title, fontsize="medium")

    if output_data_file is not None:
        save_as_qdp(out, errors=out_err, filename=output_data_file, mode="a")
    if figname is not None:
        fig.savefig(figname, dpi=200)


def _next_color(ax):
    # Without data, not to change the limits of the axes
    p = ax.plot([], [])
    color = p[0].get_color()
    p[0].remove()
    return color


def _baseline_fun(x, a):
    """A constant function."""
    return a


def _value_or_none(dict_like, key):
    try:
        return dict_like[key]
    except KeyError:
        return None


def rescale_plot_units(values):
    """Rescale the values to an order of magnitude that allows better plotting.

    Subtracts the mean ``mean`` from the values, then rescales the residuals
    to a comfortable order of magnitude ``oom``.
    If ``out`` are the rescaled values, this should always work::

        out * 10**oom + mean == values

    Parameters
    ----------
    values: array-like
        Input values to be rescaled

    Returns
    -------
    mean: float
        The mean of the input values, rounded to the order of magnitude of the data span
    oom : int
        The order of magnitude of the data span
    values : array-like
        The rescaled values

    Examples
    --------
    >>> values = np.arange(-0.003, 0.0032, 0.0002) + 5.0001
    >>> mean, oom, rescaled = rescale_plot_units(values)
    >>> assert mean == 5.0
    >>> oom
    -3
    >>> assert np.allclose(rescaled * 10**oom + mean, values)
    >>> values = np.arange(-3, 3.2, 0.2) + 5.0001
    >>> mean, oom, rescaled = rescale_plot_units(values)
    >>> assert oom == 0
    >>> assert mean == 0.0
    >>> assert np.allclose(rescaled, values)
    """
    span = values.max() - values.min()

    oom = int(np.log10(span)) - 1
    if abs(oom) <= 2:
        return 0.0, 0, values

    mean = round(values.mean(), -oom)
    return mean, oom, (values - mean) / 10**oom


def plot_generic(
    fnames,
    vars,
    errs=None,
    figname=None,
    xlog=None,
    ylog=None,
    output_data_file=None,
):
    """Generic plotting function."""
    import matplotlib.pyplot as plt

    if is_string(fnames):
        fnames = [fnames]
    plt.figure(assign_value_if_none(figname, f"{vars[1]} vs {vars[0]}"))
    ax = plt.gca()
    if xlog:
        ax.set_xscale("log", nonpositive="clip")
    if ylog:
        ax.set_yscale("log", nonpositive="clip")

    xlabel, ylabel = vars
    xlabel_err, ylabel_err = None, None
    if errs is not None:
        xlabel_err, ylabel_err = errs

    for i, fname in enumerate(fnames):
        contents = _load_for_plot(fname)[1]
        if isinstance(contents, Table):
            data = {name: np.asarray(contents[name]) for name in contents.colnames}
        elif hasattr(contents, "dict"):
            data = contents.dict()
        else:
            raise CannotPlotError("--axes does not work with this type of file")
        for label in (xlabel, ylabel):
            if label not in data:
                raise CannotPlotError(f"there is no {label} in it. There are: {', '.join(data)}")
        color = _next_color(ax)
        xdata = data[xlabel]
        ydata = data[ylabel]
        xdata_err = _value_or_none(data, xlabel_err)
        ydata_err = _value_or_none(data, ylabel_err)
        plt.errorbar(
            xdata,
            ydata,
            yerr=ydata_err,
            xerr=xdata_err,
            fmt="-",
            drawstyle="steps-mid",
            color=color,
            label=fname,
        )

        if output_data_file is not None:
            save_as_qdp(
                [xdata, ydata],
                errors=[xdata_err, ydata_err],
                filename=output_data_file,
                mode="a",
            )

    plt.xlabel(vars[0])
    plt.ylabel(vars[1])
    plt.legend()

    if figname is not None:
        plt.savefig(figname)


def _get_const(models):
    """Get constant from Astropy model, list of models or compound model.

    Return None if no Const1D objects are in ``models``.
    Return the value of the first Const1D object found.

    Examples
    --------
    >>> from astropy.modeling.models import Const1D, Gaussian1D
    >>> model = Const1D(2) + Gaussian1D(1, 4, 5)
    >>> assert _get_const(model) == 2.0
    >>> assert _get_const(model[0]) == 2.0
    >>> assert _get_const([model[0]]) == 2.0
    >>> assert _get_const([[model]]) == 2.0
    >>> _get_const(model[1])

    >>> _get_const(None)

    >>> _get_const(1)

    >>> _get_const('avdsfa')
    """
    from astropy.modeling.models import Const1D

    if isinstance(models, Const1D):
        return models.amplitude.value

    if hasattr(models, "submodel_names"):
        for subm in models:
            if isinstance(subm, Const1D):
                return subm.amplitude.value

    if models is None:
        return None

    if isinstance(models, Iterable) and not is_string(models) and len(models) != 0:
        for model in models:
            return _get_const(model)

    return None


def plot_powercolors(fnames, figname=None, output_data_file=None):
    """Plot the power colors, and the r.m.s. against the hue in two ways.

    These are three figures. If ``figname`` is, e.g., ``colors.png``, they are saved in
    ``colors.png``, ``colors_hue_polar.png`` and ``colors_hue.png``. ``output_data_file`` only
    contains the power colors.
    """
    import matplotlib.pyplot as plt

    if isinstance(fnames, Iterable) and not is_string(fnames):
        outs = []
        for fname in fnames:
            outs.append(plot_powercolors(fname, figname, output_data_file))
        return outs

    ts = load_data(fnames)

    def save(label):
        if figname is not None:
            root, ext = os.path.splitext(figname)
            plt.savefig(root + label + ext)

    plot_power_colors(ts["pc1"], ts["pc1_err"], ts["pc2"], ts["pc2_err"], plot_spans=True)
    save("")
    plot_hues(ts["rms"], ts["rms_err"], ts["pc1"], ts["pc2"], polar=True, plot_spans=True)
    save("_hue_polar")
    plot_hues(ts["rms"], ts["rms_err"], ts["pc1"], ts["pc2"], polar=False, plot_spans=True)
    save("_hue")

    if output_data_file is not None:
        save_as_qdp(
            [ts["pc1"], ts["pc2"]],
            errors=[ts["pc1_err"], ts["pc2_err"]],
            filename=output_data_file,
            mode="a",
        )
    return ts


def _power_label(kind, norm, times_frequency=False):
    """Label of the vertical axis of a spectrum, with the units.

    Examples
    --------
    >>> _power_label("Power", "leahy")
    'Power (Leahy normalization)'
    >>> _power_label("Power", "frac", times_frequency=True)
    'Power × frequency ((rms/mean)$^2$)'
    >>> _power_label("Power", "none", times_frequency=True)
    'Power × frequency (not normalized, Hz)'
    """
    from .dynspec import POWER_UNITS

    norm = str(norm).lower()
    unit = POWER_UNITS.get(OLD_NORM_NAMES.get(norm, norm), norm)
    if times_frequency:
        kind += " × frequency"
        per_hz = " Hz$^{-1}$"
        unit = unit.replace(per_hz, "") if per_hz in unit else unit + ", Hz"
    return f"{kind} ({unit})"


def _detection_line(spec):
    """Power that noise alone rarely exceeds, in the units of the spectrum.

    If there is only photon noise, all the powers are below this line in 98.5% of the cases.

    Returns
    -------
    level : float, array or None
        An array if the bins are averages of different numbers of powers. None if the
        spectrum does not contain what we need to calculate the level.
    """
    level = detection_level(epsilon=0.015, n_summed_spectra=spec.m, ntrial=spec.power.size)
    norm = str(spec.norm).lower()
    if norm == "leahy":
        return level

    from .rms import _change_norm

    norm = OLD_NORM_NAMES.get(norm, norm)
    try:
        expected = _change_norm(spec.unnorm_power, spec, spec.nphots, old="none", new=norm)
        # HENsumfspec averages the powers, but keeps the count rate of the first file
        if not np.allclose(spec.power, expected, rtol=1e-3, atol=0, equal_nan=True):
            raise ValueError("the count rate in the file is not the one of these powers")
        return _change_norm(level, spec, spec.nphots, old="leahy", new=norm)
    except (AttributeError, TypeError, ValueError) as e:
        log.warning(f"Cannot calculate the detection line, so it is not in the plot: {e}")
        return None


def plot_pds(
    fnames,
    figname=None,
    xlog=None,
    ylog=None,
    output_data_file=None,
    white_sub=False,
):
    """Plot a list of PDSs, or a single one."""
    import matplotlib.pyplot as plt

    if is_string(fnames):
        fnames = [fnames]

    figlabel = fnames[0]

    for i, fname in enumerate(fnames):
        pds_obj = load_pds(fname, nosub=True)
        if pds_obj.df is None:
            pds_obj.df = pds_obj.freq[1] - pds_obj.freq[0]
        if np.allclose(np.diff(pds_obj.freq), pds_obj.df):
            freq = pds_obj.freq
            xlog = assign_value_if_none(xlog, False)
            ylog = assign_value_if_none(ylog, False)
        else:
            flo = pds_obj.freq - pds_obj.df / 2
            fhi = pds_obj.freq + pds_obj.df / 2
            freq = (fhi + flo) / 2
            xlog = assign_value_if_none(xlog, True)
            ylog = assign_value_if_none(ylog, True)

        models = []
        if hasattr(pds_obj, "best_fits") and pds_obj.best_fits is not None:
            from astropy.modeling import Model

            models = pds_obj.best_fits
            if isinstance(models, Model):
                models = [models]

        pds = pds_obj.power
        epds = pds_obj.power_err
        norm = pds_obj.norm

        level = _detection_line(pds_obj)  # Can be modified below

        if xlog and ylog:
            plt.figure("PDS - Loglog " + figlabel)
        else:
            plt.figure("PDS " + figlabel)
        ax = plt.gca()
        color = _next_color(ax)

        if xlog:
            ax.set_xscale("log", nonpositive="clip")
        if ylog:
            ax.set_yscale("log", nonpositive="clip")

        y = pds[1:]
        yerr = None if epds is None else epds[1:]

        if not white_sub:
            white_sub = norm.lower() in ["rms", "frac"] and xlog and ylog

        if not white_sub:
            plt.plot(freq[1:], y, drawstyle="steps-mid", color=color, label=fname)
            for i, func in enumerate(models):
                plt.plot(
                    freq,
                    func(freq),
                    label=f"Model {i + 1}",
                    zorder=20,
                    color="k",
                )
        else:
            # TODO: Very rough! Use new machinery
            const = _get_const(models)
            if const is None:
                from scipy.optimize import curve_fit

                p, pcov = curve_fit(_baseline_fun, freq, pds, p0=[np.median(pds)], sigma=epds)
                log.info(f"White noise level is {p[0]}")
                const = p[0]

            pds -= const

            y = pds[1:] * freq[1:]
            yerr = None if epds is None else epds[1:] * freq[1:]
            plt.plot(freq[1:], y, drawstyle="steps-mid", color=color, label=fname)
            if level is not None:
                level = (level - const) * freq
            for i, func in enumerate(models):
                const = _get_const(func)
                plt.plot(
                    freq,
                    freq * (func(freq) - const),
                    label=f"Model {i + 1}",
                    zorder=20,
                    color="k",
                )

        if isinstance(level, Iterable):
            # As for the powers, without the first bin
            if np.all(level[1:] >= 0):
                plt.plot(freq[1:], level[1:], ls="--", color=color)
        elif level is not None:
            plt.axhline(level, ls="--", color=color)
        if output_data_file is not None:
            save_as_qdp(
                [freq[1:], y],
                errors=[None, yerr],
                filename=output_data_file,
                mode="a",
            )

    plt.xlabel("Frequency (Hz)")
    kind = "(Power − noise)" if white_sub else "Power"
    plt.ylabel(_power_label(kind, norm, times_frequency=white_sub))

    plt.legend()

    if figname is not None:
        plt.savefig(figname, bbox_inches="tight")


def plot_cospectrum(fnames, figname=None, xlog=None, ylog=None, output_data_file=None):
    """Plot the cospectra from a list of CPDSs, or a single one."""
    import matplotlib.pyplot as plt

    if is_string(fnames):
        fnames = [fnames]

    figlabel = fnames[0]

    for i, fname in enumerate(fnames):
        pds_obj = load_pds(fname, nosub=True)
        models = []
        if hasattr(pds_obj, "best_fits") and pds_obj.best_fits is not None:
            models = pds_obj.best_fits

        if np.allclose(np.diff(pds_obj.freq), pds_obj.df):
            freq = pds_obj.freq
            xlog = assign_value_if_none(xlog, False)
            ylog = assign_value_if_none(ylog, False)
        else:
            flo = pds_obj.freq - pds_obj.df / 2
            fhi = pds_obj.freq + pds_obj.df / 2
            freq = (fhi + flo) / 2
            xlog = assign_value_if_none(xlog, True)
            ylog = assign_value_if_none(ylog, True)

        cpds = pds_obj.power

        cospectrum = cpds.real
        if xlog and ylog:
            plt.figure("Cospectrum - Loglog " + figlabel)
        else:
            plt.figure("Cospectrum " + figlabel)
        ax = plt.gca()
        if xlog:
            ax.set_xscale("log", nonpositive="clip")
        if ylog:
            ax.set_yscale("log", nonpositive="clip")

        plt.xlabel("Frequency (Hz)")
        if xlog and ylog:
            y = freq[1:] * cospectrum[1:]
            plt.plot(freq[1:], y, drawstyle="steps-mid", label=fname)
            for i, func in enumerate(models):
                plt.plot(freq, freq * func(freq), label=f"Model {i + 1}")

            plt.ylabel(_power_label("Cospectrum", pds_obj.norm, times_frequency=True))
        else:
            y = cospectrum[1:]
            plt.plot(freq[1:], cospectrum[1:], drawstyle="steps-mid", label=fname)

            plt.ylabel(_power_label("Cospectrum", pds_obj.norm))
            for i, func in enumerate(models):
                plt.plot(freq, func(freq), label=f"Model {i + 1}")
        if output_data_file is not None:
            save_as_qdp([freq[1:], y], filename=output_data_file, mode="a")

    plt.legend()

    if figname is not None:
        plt.savefig(figname, bbox_inches="tight")


def plot_folding(fnames, figname=None, xlog=None, ylog=None, output_data_file=None):
    import matplotlib.pyplot as plt
    from matplotlib import colors, gridspec
    from stingray.pulse.pulsar import fold_events

    from astropy.stats import poisson_conf_interval

    if is_string(fnames):
        fnames = [fnames]

    for fname in fnames:
        plt.figure(fname, figsize=(7, 7))
        plt.clf()
        ef, best_cand_table = analyze_qffa_results(fname)
        nbin = best_cand_table.meta["nbin"]
        label = best_cand_table.meta["label"]
        detlev = best_cand_table.meta["detlev"]
        ndof = best_cand_table.meta["ndof"]
        # Get these from the first row of the table
        f, fdot, fddot, max_stat, max_stat_cl_90, f_idx, fdot_idx = (
            best_cand_table["f"][0],
            best_cand_table["fdot"][0],
            best_cand_table["fddot"][0],
            best_cand_table["power"][0],
            best_cand_table["power_cl_0.9"][0],
            best_cand_table["f_idx"][0],
            best_cand_table["fdot_idx"][0],
        )

        if (filename := best_cand_table.meta["filename"]) is not None:
            external_gs = gridspec.GridSpec(2, 1)
            search_gs_no = 1

            events = load_events(filename)
            if ef.emin is not None or ef.emax is not None:
                events, elabel = filter_energy(events, ef.emin, ef.emax)

            if hasattr(ef, "parfile") and ef.parfile is not None:
                root = os.path.split(fname)[0]
                parfile = find_file_in_allowed_paths(ef.parfile, [".", root])
                if not parfile:
                    warnings.warn(f"{ef.parfile} does not exist")
                else:
                    ef.parfile = parfile

                if parfile and os.path.exists(parfile):
                    events = deorbit_events(events, parfile)

            if hasattr(ef, "ref_time") and ef.ref_time is not None:
                ref_time = ef.ref_time
            elif hasattr(ef, "pepoch") and ef.pepoch is not None:
                ref_time = (ef.pepoch - events.mjdref) * 86400
            else:
                ref_time = (events.time[0] + events.time[-1]) / 2

            pepoch = ref_time / 86400 + events.mjdref

            phase, profile, profile_err = fold_events(
                copy.deepcopy(events.time),
                f,
                fdot,
                ref_time=ref_time,
                # gti=copy.deepcopy(events.gti),
                expocorr=False,
                nbin=nbin,
            )
            ax = plt.subplot(external_gs[0])
            Table(
                {
                    "phase": np.concatenate((phase, phase + 1)),
                    "profile": np.concatenate((profile, profile)),
                    "err": np.concatenate((profile_err, profile_err)),
                }
            ).write(
                f"{fname.replace(HEN_FILE_EXTENSION, '')}_folded.csv",
                overwrite=True,
                format="ascii",
            )

            ax.plot(
                np.concatenate((phase, phase + 1)),
                np.concatenate((profile, profile)),
                drawstyle="steps-mid",
            )

            mean = np.mean(profile)

            low, high = poisson_conf_interval(mean, interval="frequentist-confidence", sigma=1)

            ax.axhline(mean)
            ax.fill_between(
                [0, 2],
                [low, low],
                [high, high],
                label=r"1-$\sigma c.l.$",
                alpha=0.5,
            )
            low, high = poisson_conf_interval(mean, interval="frequentist-confidence", sigma=3)
            ax.fill_between(
                [0, 2],
                [low, low],
                [high, high],
                label=r"3-$\sigma c.l.$",
                alpha=0.5,
            )
            ax.set_xlabel("Phase")
            ax.set_ylabel("Counts")
            ax.set_xlim([0, 2])
            ax.legend(loc=4)
            ntimes = max(8, np.rint(max_stat / 20).astype(int))
            phascommand = (
                f"HENphaseogram -f {f} "
                f"--fdot {fdot} {ef.filename} -n {nbin} --ntimes {ntimes} --norm meansub"
            )
            if ef.parfile and os.path.exists(ef.parfile):
                phascommand += f" --deorbit-par {parfile}"
            if hasattr(ef, "emin") and ef.emin is not None:
                phascommand += f" --emin {ef.emin}"
            if hasattr(ef, "emin") and ef.emin is not None:
                phascommand += f" --emax {ef.emax}"

            if hasattr(events, "mjdref") and events.mjdref is not None:
                phascommand += f" --pepoch {pepoch}"

            log.info(f"To see the detailed phaseogram, run {phascommand}")

        elif not os.path.exists(ef.filename):
            warnings.warn(ef.filename + " does not exist")
            external_gs = gridspec.GridSpec(1, 1)
            search_gs_no = 0
        else:
            external_gs = gridspec.GridSpec(1, 1)
            search_gs_no = 0

        f_mean, f_oom, f_rescale = rescale_plot_units(ef.freq)

        if f_oom != 0:
            flabel = "Frequency"
            if f_mean != 0.0:
                flabel = "(" + flabel + f"- {f_mean})"
            flabel += rf" ($10^{{{f_oom}}}$ Hz)"
        else:
            flabel = "Frequency (Hz)"

        if len(ef.stat.shape) > 1 and ef.stat.shape[0] > 1:
            fd_mean, fd_oom, fd_rescale = rescale_plot_units(ef.fdots)
            if fd_oom != 0:
                fdlabel = "Fdot"
                if fd_mean != 0.0:
                    fdlabel = "(" + flabel + f" - {fd_mean:g})"
                fdlabel += rf" ($10^{{{fd_oom}}}$ Hz/s)"
            else:
                fdlabel = "Fdot (Hz/s)"

            gs = gridspec.GridSpecFromSubplotSpec(
                2,
                3,
                height_ratios=(1, 3),
                width_ratios=(3, 1, 0.2),
                hspace=0,
                wspace=0,
                subplot_spec=external_gs[search_gs_no],
            )

            axf = plt.subplot(gs[0, 0])
            axfdot = plt.subplot(gs[1, 1])
            axcolor = plt.subplot(gs[:, 2])

            plt.setp(axf.get_xticklabels(), visible=False)
            plt.setp(axfdot.get_yticklabels(), visible=False)

            if detlev is not None and ef.stat.max() < 20 * detlev:
                axf.axhline(detlev, ls="--", label=r"99.9% det. lev.")
                axfdot.axvline(detlev)

            axffdot = plt.subplot(gs[1, 0], sharex=axf, sharey=axfdot)
            vmin = ndof
            vcenter = detlev
            vmax = max(detlev + 1, ef.stat.max())

            divnorm = colors.TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)

            pcol = axffdot.pcolormesh(
                f_rescale,
                fd_rescale,
                ef.stat,
                shading="nearest",
                norm=divnorm,
                cmap="twilight",
            )

            cs = axffdot.contour(
                f_rescale,
                fd_rescale,
                ef.stat,
                [max_stat_cl_90],
                colors="white",
                zorder=20,
            )
            colorticks = list(
                set(
                    np.concatenate(
                        (
                            np.linspace(vmin, vcenter, 3),
                            np.linspace(vcenter, vmax, 3),
                        )
                    ).astype(int)
                )
            )

            cbar = plt.colorbar(pcol, cax=axcolor, ticks=colorticks)

            if len(cs.allsegs[0]) > 1:
                warnings.warn("More than one contour found. Frequency estimates might be wrong")
            else:
                for ax in (axffdot, axf):
                    ax.axvline(cs.allsegs[0][0][:, 0].min(), label="90% conf. lim.")
                    ax.axvline(cs.allsegs[0][0][:, 0].max())

                for ax in (axffdot, axfdot):
                    ax.axhline(cs.allsegs[0][0][:, 1].max())
                    ax.axhline(cs.allsegs[0][0][:, 1].min())

            if detlev is not None:
                axf.plot(
                    f_rescale[f_idx, :],
                    ef.stat[f_idx, :],
                    lw=1,
                    color="k",
                )
            for cand_row in best_cand_table:
                axfdot.plot(
                    ef.stat[:, cand_row["fdot_idx"]],
                    fd_rescale[:, cand_row["fdot_idx"]],
                    alpha=0.5,
                    lw=0.2,
                    color="k",
                )
                axf.plot(
                    np.asarray(f_rescale)[cand_row["f_idx"], :],
                    ef.stat[cand_row["f_idx"], :],
                    alpha=0.5,
                    lw=0.2,
                    color="k",
                )

            if detlev is not None:
                axfdot.plot(
                    ef.stat[:, fdot_idx],
                    fd_rescale[:, fdot_idx],
                    lw=1,
                    color="k",
                )
            axf.set_ylabel(label)
            axfdot.set_xlabel(label)

            # plt.colorbar()
            axffdot.set_xlabel(flabel)
            axffdot.set_ylabel(fdlabel)
            axffdot.set_xlim([np.min(f_rescale), np.max(f_rescale)])
            axffdot.set_ylim([np.min(fd_rescale), np.max(fd_rescale)])
            axffdot.axvline((f - f_mean) / 10**f_oom, ls="--", color="white")
            axffdot.axhline((fdot - fd_mean) / 10**fd_oom, ls="--", color="white")
            axf.legend(loc=4)
        else:
            axf = plt.subplot(external_gs[search_gs_no])
            axf.plot(f_rescale, ef.stat, drawstyle="steps-mid", label=fname)
            axf.set_xlabel(flabel)
            axf.set_ylabel(ef.kind + " stat")
            axf.legend(loc=4)

        if hasattr(ef, "best_fits") and ef.best_fits is not None and not len(ef.stat.shape) > 1:
            for f in ef.best_fits:
                xs = np.linspace(np.min(ef.freq), np.max(ef.freq), len(ef.freq) * 2)
                plt.plot(xs, f(xs))

        if output_data_file is not None:
            fdots = ef.fdots
            if not isinstance(fdots, Iterable) or len(fdots) == 1:
                fdots = fdots + np.zeros_like(ef.freq.flatten())

            out = [ef.freq.flatten(), fdots.flatten(), ef.stat.flatten()]
            out_err = [None, None, None]

            if hasattr(ef, "best_fits") and ef.best_fits is not None and not len(ef.stat.shape) > 1:
                for f in ef.best_fits:
                    out.append(f(ef.freq.flatten()))
                    out_err.append(None)

            save_as_qdp(out, out_err, filename=output_data_file, mode="a")

    ax = plt.gca()
    if xlog:
        ax.set_xscale("log", nonpositive="clip")
    if ylog:
        ax.set_yscale("log", nonpositive="clip")
    try:
        plt.tight_layout()
    except Exception:  # pragma: no cover
        pass

    if figname is not None:
        plt.savefig(figname)


def _average_rate_in_intervals(lc, starts, stops):
    """Average the count rate (or the color) of a light curve in some time intervals.

    The bins of the light curve can have any length and any position with respect to the
    intervals: each bin counts for the fraction of it that is inside the interval. Bins that
    are not completely inside the good time intervals are ignored. This is not needed if the
    bins have different lengths: ``HENcolors`` makes them, and it only uses the photons
    in the good time intervals.

    Parameters
    ----------
    lc : :class:`stingray.Lightcurve`
        The light curve
    starts, stops : np.ndarray
        Start and stop time of the intervals

    Returns
    -------
    rate, rate_err : np.ndarray
        Average rate and its uncertainty in each interval (NaN if there are no data)
    exposure : np.ndarray
        Time covered by good bins in each interval
    """
    good = np.isfinite(lc.countrate)
    if np.ndim(lc.dt) == 0:
        good &= create_gti_mask(lc.time, lc.gti, dt=lc.dt)
    # Subtract a reference time, so that we can use double precision
    tref, dt = starts[0], np.broadcast_to(lc.dt, good.shape)[good].astype(float)
    time = (lc.time[good] - tref).astype(float)
    starts, stops = (starts - tref).astype(float), (stops - tref).astype(float)

    # Start and stop of each bin: start0, stop0, start1, stop1, ... Rounding errors might
    # invert the stop of a bin and the start of the next.
    edges = np.maximum.accumulate(np.ravel(np.column_stack((time - dt / 2, time + dt / 2))))

    def integrate(values):
        """Integral of ``values`` over the good time of each interval."""
        steps = np.zeros(edges.size)
        steps[1::2] = np.asarray(values, dtype=float) * dt
        cumulative = np.cumsum(steps)
        return np.interp(stops, edges, cumulative) - np.interp(starts, edges, cumulative)

    if not np.any(good):
        nans = np.full(starts.size, np.nan)
        return nans, nans, np.zeros(starts.size)

    exposure = integrate(np.ones(time.size))
    exposure[exposure < 1e-6 * np.min(dt)] = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = integrate(lc.countrate[good]) / exposure
        # The variance of an average is inversely proportional to the exposure
        rate_err = np.sqrt(integrate(lc.countrate_err[good] ** 2 * dt)) / exposure
    return rate, rate_err, exposure


def _good_time_in_intervals(gti, starts, stops):
    """Calculate how much good time there is in some time intervals.

    Examples
    --------
    >>> gti = np.array([[0, 10], [20, 30]])
    >>> good_time = _good_time_in_intervals(gti, np.array([0, 5, 12]), np.array([5, 25, 15]))
    >>> assert np.allclose(good_time, [5, 10, 0])
    """
    tref = starts[0]
    borders = np.ravel(gti - tref).astype(float)
    good_time = np.zeros(borders.size)
    good_time[1:] = np.cumsum(np.diff(borders) * (np.arange(borders.size - 1) % 2 == 0))
    starts, stops = (starts - tref).astype(float), (stops - tref).astype(float)
    return np.interp(stops, borders, good_time) - np.interp(starts, borders, good_time)


def _match_light_curves(lc0, lc1):
    """Calculate the rates (or colors) of two light curves in the same time intervals.

    We use the bins of the light curve with the longest bins (the first, if they are equal).
    Two light curves can have different bins even if their length is the same: those of
    ``HENcolors`` restart at each good time interval, those of ``HENlcurve`` do not.
    Bins with less than half of their good time covered by data are ignored.

    Returns
    -------
    rate0, rate0_err, rate1, rate1_err : np.ndarray
        Rates and uncertainties
    """
    reference = lc1 if np.mean(lc1.dt) > np.mean(lc0.dt) else lc0
    starts, stops = reference.time - reference.dt / 2, reference.time + reference.dt / 2
    good_time = _good_time_in_intervals(reference.gti, starts, stops)
    rate0, rate0_err, exposure0 = _average_rate_in_intervals(lc0, starts, stops)
    rate1, rate1_err, exposure1 = _average_rate_in_intervals(lc1, starts, stops)

    good = (good_time > 0) & (exposure0 > good_time / 2) & (exposure1 > good_time / 2)
    if not np.any(good):
        raise ValueError("The two files have no good time in common")
    if not np.all(good):
        log.info(f"Ignoring {np.sum(~good)} bins out of {good.size}, without enough good data")
    return rate0[good], rate0_err[good], rate1[good], rate1_err[good]


def plot_color(file0, file1, xlog=None, ylog=None, figname=None, output_data_file=None):
    """Plot a color against another, or against the count rate.

    The files can have different time bins: see `_match_light_curves`.
    """
    import matplotlib.pyplot as plt

    type0, lc0 = get_file_type(file0)
    type1, lc1 = get_file_type(file1)
    xlabel, ylabel = "Count rate", "Count rate"
    if type0 == "color":
        xlabel = "{3}-{2}/{1}-{0}".format(*lc0.e_intervals)
    if type1 == "color":
        ylabel = "{3}-{2}/{1}-{0}".format(*lc1.e_intervals)
    # In a color light curve, the "count rate" is the ratio between the two bands
    rate0, rate0_err, rate1, rate1_err = _match_light_curves(lc0, lc1)
    plt.errorbar(
        rate0,
        rate1,
        xerr=rate0_err,
        yerr=rate1_err,
        fmt="o",
        color="k",
        alpha=0.5,
    )
    plt.scatter(rate0, rate1, zorder=10)

    if output_data_file is not None:
        save_as_qdp(
            [rate0, rate1],
            errors=[rate0_err, rate1_err],
            filename=output_data_file,
            mode="a",
        )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    ax = plt.gca()
    if xlog:
        ax.set_xscale("log", nonpositive="clip")
    if ylog:
        ax.set_yscale("log", nonpositive="clip")
    if figname is not None:
        plt.savefig(figname)


def plot_lc(
    lcfiles,
    figname=None,
    fromstart=False,
    xlog=None,
    ylog=None,
    output_data_file=None,
):
    """Plot a list of light curve files, or a single one."""
    import matplotlib.pyplot as plt

    if is_string(lcfiles):
        lcfiles = [lcfiles]

    figlabel = lcfiles[0]

    plt.figure("LC " + figlabel)
    for lcfile in lcfiles:
        log.info(f"Loading {lcfile}...")
        lcdata = load_lcurve(lcfile)

        time = lcdata.time
        lc = lcdata.counts
        gti = lcdata.gti
        instr = lcdata.instr
        if not hasattr(lcdata, "mjdref") or lcdata.mjdref is None:
            lcdata.mjdref = 0

        mjd = lcdata.mjdref + np.mean(lcdata.time) / 86400
        mjd = np.round(mjd, 2)

        if fromstart:
            tref = lcdata.gti[0, 0]
            mjd = lcdata.gti[0, 0] / 86400 + lcdata.mjdref
        else:
            tref = (mjd - lcdata.mjdref) * 86400

        time -= tref
        gti -= tref

        if instr == "PCA":
            # If RXTE, plot per PCU count rate
            if hasattr(lcdata, "nPCUs"):
                npcus = lcdata.nPCUs
                lc /= npcus

        bti = list(zip(gti[:-1, 1], gti[1:, 0]))

        for g in bti:
            plt.axvspan(g[0], g[1], color="red", alpha=0.5)

        good = create_gti_mask(time, gti)
        plt.plot(time, lc, drawstyle="steps-mid", color="grey")
        plt.plot(time[good], lc[good], drawstyle="steps-mid", label=lcfile)
        if hasattr(lcdata, "base"):
            plt.plot(time, lcdata.base, color="r")

        if output_data_file is not None:
            outqdpdata = [time[good], lc[good]]
            if hasattr(lcdata, "base"):
                outqdpdata.append(lcdata.base[good])
            save_as_qdp(outqdpdata, filename=output_data_file, mode="a")

    plt.xlabel(f"Time (s from MJD {mjd}, MET {tref})")
    print(f"Time (s from MJD {mjd}, MET {tref})")
    if instr == "PCA":
        plt.ylabel("light curve (Ct/bin/PCU)")
    else:
        plt.ylabel("light curve (Ct/bin)")

    plt.legend()
    if figname is not None:
        plt.savefig(figname)


def _default_figname(fname):
    """Name of the figure when the user does not give it: the one of the file, with ``.png``."""
    if HEN_FILE_EXTENSION in fname:
        return fname.replace(HEN_FILE_EXTENSION, ".png")
    return splitext_improved(fname)[0] + ".png"


def _plot_file(fname, args, figname=None):
    """Plot a file with the options of the command line.

    Raises `CannotPlotError` if it is not possible.
    """
    options = dict(xlog=args.xlog, ylog=args.ylog, figname=figname, output_data_file=args.outfile)
    if args.axes is not None:
        plot_generic(fname, args.axes, **options)
        return

    ftype, contents = _load_for_plot(fname)
    if ftype == "lc":
        plot_lc(fname, fromstart=args.fromstart, **options)
    elif ftype == "table":
        plot_table(_describe_table(contents, fname), fname, **options)
    elif ftype == "color":
        plot_table(_describe_color(contents), fname, **options)
    elif ftype == "powercolor":
        if args.xlog is not None or args.ylog is not None:
            log.warning(f"{fname}: power colors always have the same axes")
        plot_powercolors(fname, figname=figname, output_data_file=args.outfile)
    elif ftype == "folding":
        plot_folding(fname, **options)
    elif ftype[-4:] == "cpds":
        plot_cospectrum(fname, **options)
    elif ftype[-3:] == "pds":
        plot_pds(fname, white_sub=args.white_sub, **options)
    elif isinstance(contents, dict) and "model" in contents:
        raise CannotPlotError(
            "it is a model. To see it with the data, plot the spectrum written by HENmodel"
        )
    else:
        raise CannotPlotError(NOT_PLOTTABLE.get(ftype, "HENplot does not plot this type of file"))


def main(args=None):
    """Main function called by the `HENplot` command line script."""
    import argparse

    from .base import check_negative_numbers_in_args

    description = (
        "Plot the files written by HENDRICS: light curves, colors, frequency spectra, time lags, "
        "variability against energy, excess variance, and searches of pulsations. If a file "
        "cannot be plotted, say why, plot the others, and finish with an error"
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("files", help="List of files", nargs="+")
    parser.add_argument(
        "--noplot",
        help="Only create images, do not plot",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--CCD",
        help="This is a color-color diagram. In this case, the"
        " list of files is expected to be given as "
        "soft0.h5, hard0.h5, soft1.h5, hard1.h5, ...",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--HID",
        help="This is a hardness-intensity diagram. In this "
        "case, the list of files is expected to be given "
        "as color0.h5, intensity0.h5, color1.h5, "
        "intensity1.h5, ...",
        default=False,
        action="store_true",
    )
    parser.add_argument("--figname", help="Figure name", default=None, type=str)
    parser.add_argument(
        "-o",
        "--outfile",
        help="Output data file in QDP format. If the file exists, it is replaced",
        default=None,
        type=str,
    )
    parser.add_argument(
        "--xlog",
        help="Use logarithmic X axis",
        default=None,
        action="store_true",
    )
    parser.add_argument(
        "--ylog",
        help="Use logarithmic Y axis",
        default=None,
        action="store_true",
    )
    parser.add_argument("--xlin", help="Use linear X axis", default=False, action="store_true")
    parser.add_argument("--ylin", help="Use linear Y axis", default=False, action="store_true")
    parser.add_argument(
        "--white-sub",
        help="Subtract Poisson noise (only applies to PDS)",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--fromstart",
        help="Times are measured from the start of the "
        "observation (only relevant for light curves)",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--axes",
        nargs=2,
        type=str,
        help="Plot two variables contained in the file",
        default=None,
    )

    args = check_negative_numbers_in_args(args)
    args = parser.parse_args(args)
    if args.noplot and args.figname is None:
        import matplotlib as mpl

        mpl.use("Agg")
    if args.outfile is not None and os.path.exists(args.outfile):
        if any(os.path.exists(f) and Path(f).samefile(args.outfile) for f in args.files):
            parser.error(f"The output file {args.outfile} is also an input file")
        # The functions below add the data of each input file to the output file. Empty the
        # file now, or it would also keep the data of the previous runs
        with open(args.outfile, "w"):
            pass
    if args.xlin:
        args.xlog = False
    if args.ylin:
        args.ylog = False

    if args.CCD or args.HID:
        if args.noplot and args.figname is None:
            args.figname = _default_figname(args.files[0])
        args.files = zip(args.files[:-1:2], args.files[1::2])

    failed = False
    for fname in args.files:
        if args.CCD or args.HID:
            plot_color(
                fname[0],
                fname[1],
                xlog=args.xlog,
                ylog=args.ylog,
                figname=args.figname,
                output_data_file=args.outfile,
            )
            continue
        figname = args.figname
        if args.noplot and figname is None:
            figname = _default_figname(fname)
        try:
            _plot_file(fname, args, figname=figname)
        except CannotPlotError as e:
            log.error(f"Cannot plot {fname}: {e}")
            failed = True

    if not args.noplot:
        import matplotlib.pyplot as plt

        plt.show()

    if failed:
        sys.exit(1)
