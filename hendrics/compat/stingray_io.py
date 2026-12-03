"""Portable time I/O for Stingray versions that lack it.

Stingray 3.0 adds :func:`stingray.io.to_portable_table` and
:func:`stingray.io.from_portable_table`, which store times in files as
double-precision offsets from a reference time, so that machines without a long
double can read them. With older Stingray versions, :func:`patch_stingray_io` adds
the copies below to :mod:`stingray.io`. Remove this module once HENDRICS requires
Stingray 3.0.
"""

import numpy as np

__all__ = ["patch_stingray_io"]

TIME_LIKE_ATTRS = ("time", "gti", "tstart", "bin_lo", "bin_hi")


def _is_extended(value) -> bool:
    """Whether ``value`` is a float, or complex, with more precision than double."""
    dtype = np.asarray(value).dtype
    return (dtype.kind == "f" and dtype.itemsize > 8) or (dtype.kind == "c" and dtype.itemsize > 16)


def _reduce_to_double(value):
    """Reduce extended-precision values to double precision, also inside lists and dicts."""
    if isinstance(value, dict):
        return {key: _reduce_to_double(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_reduce_to_double(val) for val in value)
    if not _is_extended(value):
        return value
    reduced = np.asarray(value).astype(np.complex128 if np.iscomplexobj(value) else np.float64)
    return reduced if reduced.ndim else reduced[()].item()


def _times_to_offsets(ts):
    """Store times as float64 offsets from ``mean_time``."""

    def _get(attr):
        return ts[attr] if attr in ts.colnames else ts.meta[attr]

    attrs = [
        attr
        for attr in TIME_LIKE_ATTRS
        if (attr in ts.colnames or ts.meta.get(attr) is not None)
        and np.asarray(_get(attr)).dtype.kind == "f"
        and np.size(_get(attr)) > 0
    ]
    if not attrs:
        return ts

    values = [np.asarray(_get(attr)) for attr in attrs]
    ref = np.longdouble(0)
    if any(_is_extended(v) for v in values):
        tmin = min(v.min() for v in values)
        tmax = max(v.max() for v in values)
        ref = np.round((np.longdouble(tmin) + np.longdouble(tmax)) / 2)

    for attr, value in zip(attrs, values):
        offset = (np.asarray(value, dtype=np.longdouble) - ref).astype(np.float64)
        if attr in ts.colnames:
            ts[attr] = offset
        else:
            ts.meta[attr] = offset if offset.ndim else float(offset)

    ts.meta["mean_time"] = np.format_float_positional(ref, unique=True, trim="-")
    ts.meta["mean_time_attrs"] = ",".join(attrs)
    return ts


def _offsets_to_times(ts):
    """Add ``mean_time`` back to the offsets written by ``_times_to_offsets``."""
    if "mean_time" not in ts.meta:
        return ts
    ref = np.longdouble(str(ts.meta.pop("mean_time")))
    attrs = str(ts.meta.pop("mean_time_attrs", ",".join(TIME_LIKE_ATTRS)))
    # Without extended precision, np.longdouble is a distinct type with float64's
    # precision, which some compiled code (e.g. in SciPy) rejects
    dtype = np.longdouble if _is_extended(ref) else np.float64
    ref = ref.astype(dtype)

    def add_ref(stored):
        if ref == 0:
            # Times stored in double precision stay so. Copy them anyway: arrays
            # read from the metadata are read-only
            return np.array(stored)
        return ref + np.asarray(stored, dtype=dtype)

    for attr in filter(None, attrs.split(",")):
        if attr in ts.colnames:
            ts[attr] = add_ref(ts[attr])
        elif ts.meta.get(attr) is not None:
            value = add_ref(ts.meta[attr])
            ts.meta[attr] = value if value.ndim else value[()]
    return ts


def to_portable_table(ts):
    """Prepare a table for writing, so that any machine can read the file.

    Copy of :func:`stingray.io.to_portable_table` (Stingray 3.0).
    """
    ts = _times_to_offsets(ts)
    if _is_extended(ts.meta.get("mjdref")) and np.ndim(ts.meta["mjdref"]) == 0:
        ts.meta["mjdref"] = np.format_float_positional(ts.meta["mjdref"], unique=True)
    for col in ts.colnames:
        if _is_extended(ts[col]):
            ts[col] = _reduce_to_double(np.asarray(ts[col]))
    for key, value in ts.meta.items():
        ts.meta[key] = _reduce_to_double(value)
    return ts


def from_portable_table(ts):
    """Undo :func:`to_portable_table` on a table read from a file.

    Copy of :func:`stingray.io.from_portable_table` (Stingray 3.0).
    """
    ts = _offsets_to_times(ts)
    if isinstance(ts.meta.get("mjdref"), str):
        ts.meta["mjdref"] = np.longdouble(ts.meta["mjdref"])
    return ts


def patch_stingray_io():
    """Add the functions above to :mod:`stingray.io`, if it does not have them.

    Returns
    -------
    patched : bool
        True if :mod:`stingray.io` was patched
    """
    import stingray.io

    if hasattr(stingray.io, "to_portable_table"):
        return False
    stingray.io.TIME_LIKE_ATTRS = TIME_LIKE_ATTRS
    stingray.io.to_portable_table = to_portable_table
    stingray.io.from_portable_table = from_portable_table
    return True
