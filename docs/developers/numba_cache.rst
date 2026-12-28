.. _numba-cache:

Numba compilation cache
=======================

Numba compiles a function the first time it is called in a Python session. Each
run of a command-line script like ``HENzsearch`` is a new Python session, so
without a cache the same functions are compiled again at every run. The time
this takes does not depend on the number of events: compiling ``_fast_step``
takes about 5 s, the largest part of the fixed cost of a ``--fast`` search.

The compiled functions of HENDRICS are defined with ``cached_njit`` from
``hendrics.base``, a version of ``njit`` with ``cache=True``. Use it as
``@cached_njit(parallel=True)``, with the same options as ``njit``. The first
time, Numba saves the compiled code to disk, and later Python sessions load
it instead of compiling again. The code loaded from the cache is the same, so the
results do not change.

If Numba finds no folder where it can write the cache (see below), it raises an
error when the function is defined. In that case, ``cached_njit`` defines the
function without the cache: the code is compiled again in each Python session,
but HENDRICS still starts and gives the same results. Any other error is not
caught. Before this fallback, ``HENzsearch`` and ``HENefsearch`` did not start
in such a folder (issue #227).

The histograms come from Stingray, which saves its compiled code in the same way.

* **Where.** The cache files (``.nbi`` and ``.nbc``) are written to the
  ``__pycache__`` folders next to the HENDRICS source files. If these folders
  cannot be written (for example, in a system-wide installation), Numba uses a
  folder in the user's cache directory (``~/.cache/numba`` on Linux). The
  ``NUMBA_CACHE_DIR`` environment variable selects another folder. If none of
  these can be written, there is no cache: the compiled code is made again at
  each run, and the time at the start of a search is as without a cache.
* **When Numba compiles again.** The first run after installing or upgrading
  HENDRICS still compiles, and so does the first call with new types of
  arguments. Numba also compiles again when the source file of a function
  changes, or with a different version of Numba or Python.
* **Caveat for developers.** Numba only checks the source file of the function
  it loads from the cache, not the files of the functions it calls. For example,
  ``_fast_step`` in ``efsearch.py`` calls ``_z_n_fast_cached`` in ``ffa.py``:
  after editing only ``ffa.py``, the old compiled ``_fast_step`` would still be
  loaded. After such edits, delete the cache files, e.g. with
  ``find hendrics -name "*.nb[ic]" -delete``.
* ``@vectorize`` functions with a list of signatures are compiled when their
  module is imported, and caching does not help them: for a test copy of
  ``sum_arrays``, caching changed that time from 0.36 s to 0.30 s, because most
  of it is not spent in the part that Numba can cache.

  * ``hendrics.ffa.sum_arrays``, used by the FFA search, was such a function,
    and made ``import hendrics.efsearch`` (and so ``HENzsearch`` and
    ``HENefsearch``) compile it even without an FFA search. It is now a cached
    ``njit`` function, which Numba only compiles when it is first called. The
    import went from 3.04 s to 2.83 s (median of 10 runs), ``ffa_search`` on 1e6
    bins from 1.87 s to 1.79 s, and the FFA results did not change (the same
    values and types, for 64- and 32-bit floats and integers).
    ``hendrics/tests/test_numba_cache.py`` checks that importing
    ``hendrics.efsearch`` compiles no Numba code.
  * ``phases_from_zero_to_one`` and ``phases_around_zero`` in
    ``hendrics.ml_timing`` are still compiled at import (0.25 s), but only
    ``HENphaseogram`` imports that module. Compiling them only when first
    called would change their output types in some cases (e.g. 32-bit input
    giving 64-bit output), so they were left as they are.

``hendrics/tests/test_numba_cache.py`` checks that every compiled function of
HENDRICS has caching turned on, that HENDRICS starts from a read-only copy with no
folder for the cache, and runs a small ``--fast`` search in two
separate Python processes sharing an empty cache folder: in the second process,
the functions of the search are loaded from the cache, and the Z^2 values are
identical to those of the first process.

Measured on 2026-09-16 on the hardware and software described in "Results on real
hardware" above, with ``HENzsearch --fast -f 1.22 -F 1.25 -N 2 --find-candidates
-n NBIN`` on the simulated event files of that section (1e5 or 1e7 events over
1e5 s). Each command was run three times, starting from an empty cache folder:
the first run compiles and fills the cache, the second and third load from it.
Times are in seconds, for the whole command. All periodograms were identical.

=========  =====  ======  ===============  ==============  ==============
Events     Bins   Device  Before (mean)    After: run 1    After: 2 and 3
=========  =====  ======  ===============  ==============  ==============
1e5        16     CPU     10.6             11.0            4.8, 5.0
1e5        16     GPU     5.8              5.8             4.5, 4.5
1e5        128    CPU     44.8             45.8            35.2, 35.4
1e5        128    GPU     14.6             14.6            13.3, 13.3
1e7        16     CPU     27.2             28.1            22.0, 22.0
1e7        16     GPU     7.4              7.2             6.0, 6.0
1e7        128    CPU     67.4             67.8            58.3, 57.5
1e7        128    GPU     16.3             16.3            15.2, 15.0
=========  =====  ======  ===============  ==============  ==============

From the second run on, each run is about 1.3 s faster on the GPU, where only
``_fast_step_constants`` is compiled, and 5 to 6 s faster on the CPU with 16
bins. With 128 bins the CPU saves about 10 s, more than the 5.8 s of compilation
measured with Numba's compilation events: in these runs, the search itself was
also faster with the code loaded from the cache (32.8 s, against 34.8 to 37.5 s
with the code compiled in the same process, 1e5 events). We have not found the
reason.

The savings do not depend on the data. The cache depends on the source code and
on the types of the arguments (e.g. arrays of 64-bit floats), not on their
values. After filling the cache with the 1e5-event file above, we searched three
new simulated event files: 1e6 to 5e6 events, lengths from 5e4 to 2e5 s,
pulsations at 0.7 to 2.1 Hz, 1 to 3 harmonics and 16 to 64 bins. On every file,
the new code ran 5.5 to 6.0 s faster on the CPU and 1.1 to 1.3 s faster on the
GPU. It spent 0.08 s loading the cache, while the old code spent 5.7 to 5.9 s
(CPU) and 1.4 s (GPU) compiling. The periodograms were identical. The first run
with an option that needs a function not yet in the cache compiles that function
once: with ``--mean-fdot``, ``_fast_phase_fdot`` took 0.4 s the first time and was
loaded from the cache afterwards.
