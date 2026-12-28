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

**History.** Each file remembers how it was made. For each step, from the first to the
last, the history contains the date (UTC), the versions of HENDRICS and Stingray, and the
command with its options. A file also contains the history of the files that it was made
from. If there is more than one, e.g. in a cross spectrum or after ``HENjoinevents``, the
steps in common appear only once. ``HENreadfile`` prints the history at the end::

    History:
      1. 2026-12-28 10:00:00 UTC, HENDRICS 9.0, Stingray 3.0
         HENreadevents 002A.evt
      2. 2026-12-28 10:05:00 UTC, HENDRICS 9.0, Stingray 3.0
         HENfspec 002A_nustar_fpma_ev.h5 -b -7 -f 128

People share their files, so the history does not contain the name of the user or of the
computer, and the names of the input and output files are written without their folders.
Where an option is the name of a folder, there is only the word ``FOLDER``. Be careful: other
parts of the file, such as the header of the original FITS file, are saved as they are.

If you use the functions of HENDRICS in a Python program or in a notebook, there is no
command to write: that step says ``(called from Python, not with a command)``. In Python, the
history is the attribute ``hen_history`` of the objects that you load, e.g. with
``hendrics.io.load_events`` or with Stingray's ``EventList.read``. Files made by versions
before 9.0 have no history, but they work as before.

The history is in the ``.h5``, ``.nc`` and ``.p`` files. Text files, tables (``.csv``,
``.ecsv``, ``.qdp``) and FITS files do not have it.

To add the history to a new command, write ``@history.command("HENname")`` before its main
function, and save the results with the functions in ``hendrics.io``. If the command makes
one output for each input file, loop over the files with ``history.one_at_a_time(files)``, or
put ``@history.one_product()`` before the function that treats one file. Otherwise, each output
would also contain the history of the files treated before it.

**Older files.** Files from earlier versions are still read: ``.nc`` (NetCDF)
files need the optional ``netCDF4`` package, and ``.p`` (pickle) files give a
warning. Loading a pickle file can run arbitrary code: only read pickle files
that you produced yourself. The best-fit models of searches and fits are still
saved as pickle files (``__mod*__.p``, ``_bestfit.p``) and give the same warning
when loaded.
