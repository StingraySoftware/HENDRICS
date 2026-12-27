.. _file-format:

File format
===========

Since version 8.6, HENDRICS saves its products (event lists, light curves,
spectra, searches, GTIs) as HDF5 files, with the ``.h5`` extension, through
Astropy tables. HDF5 is a standard binary format for scientific data: files are
as small as the data they contain, fast to read, and any HDF5 tool (``h5dump``,
HDFView, ``h5py``) can open them. The metadata (mission, MJDREF, GTIs, ...) is
stored as text in Astropy's YAML format, which cannot run code when it is read.

Event lists are written with Stingray's own ``write``, so Stingray reads them
directly. Spectra are written the same way, and the name of their class (e.g.
``AveragedCrossspectrum``) is also stored, because the columns alone do not
always tell. Light curves, GTIs and search results are saved as *all* of
their attributes (Stingray's light-curve writer keeps only a few of them, and
would lose, e.g., the FITS header): every array becomes a column of a table
with a single row, so that arrays of different lengths fit together, and
everything else goes into the metadata.

**Times.** Event times are often held in *extended precision* ("long double",
about 19 significant digits instead of 16), because a time like
3×10\ :sup:`8` s needs nanosecond resolution. Many machines, e.g. Macs with Apple
processors, have no long double and cannot open files that contain one. So
HENDRICS (through Stingray) never writes long doubles. Instead, it subtracts a
reference time, ``mean_time`` (similar to ``TIMEZERO`` in FITS files), and
saves the differences in ordinary double precision; ``mean_time`` itself is
written as decimal text. On reading, it is added back. This is exact for
observations up to about 3 days long; beyond that, the rounding error is about
10\ :sup:`-16` times the length of the observation (about 1 ns after a year).
``MJDREF`` and other single long-double numbers (e.g. ``pepoch``) are also saved
exactly, as decimal text. Other quantities (e.g. powers) are saved in double
precision.

The functions that do this, ``to_portable_table`` and ``from_portable_table``,
are part of ``stingray.io``.

**Older files.** Files from earlier versions are still read: ``.nc`` (NetCDF)
files need the optional ``netCDF4`` package, and ``.p`` (pickle) files give a
warning. Loading a pickle file can run arbitrary code: only read pickle files
that you produced yourself. The best-fit models of searches and fits are still
saved as pickle files (``__mod*__.p``, ``_bestfit.p``) and give the same warning
when loaded.
