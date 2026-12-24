v8.6.1 (2026-12-24)
-------------------

Bug Fixes
^^^^^^^^^

- ``HENlcurve --fits-input`` now uses the error bars in the file to calculate the noise in the light curve. Before, it ignored them and calculated the noise from the counts. In light curves with the background subtracted, this gave power spectra with too much noise. If you analyzed light curves of this kind, please convert the FITS files again. Also, files with empty bins inside the good time intervals can now be converted. (`#223 <https://github.com/StingraySoftware/hendrics/pull/223>`__)


v8.6 (2026-12-24)
-----------------

Breaking Changes
^^^^^^^^^^^^^^^^

- Removed three things that never did anything: the ``HENdumpdyn`` command, which
  only ever raised ``NotImplementedError`` while being installed on every user's
  ``PATH``; ``HENfspec --nproc``, which was accepted, logged and then ignored
  because the process pool it was meant to size is never created; and
  ``HENfspec``'s ``-k cos``, ``-k cospectrum`` and ``-k lag`` choices, which were
  read into variables nothing looked at. The default for ``-k`` is now
  ``PDS,CPDS`` instead of ``PDS,CPDS,cos``. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- HENDRICS now requires Python 3.11 or later, which is what the test suite has
  actually been covering. ``pyfftw`` was dropped from the dependencies: it is
  not imported anywhere in the package. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- ``--oversample`` in ``HENzsearch --fast`` (and ``oversample`` in
  ``search_with_qffa``) now means what the documentation always said: grid points
  per frequency resolution element 1/T. The grid used to be four times coarser in
  both frequency and frequency derivative, and neighbouring sub-searches repeated
  a frequency. To get the grid of an old ``--oversample 16``, use
  ``--oversample 4``: the grid and the run time are the same. The default for
  ``--fast`` is now ``2 * N`` points per 1/T, for :math:`Z^2_N`, instead of the
  old ``4 * N``, which gave only ``N``. (`#203 <https://github.com/StingraySoftware/hendrics/pull/203>`__)
- HENDRICS products are now HDF5 files (``.h5``), readable on any machine, including those without extended precision (e.g. Apple Silicon); ``h5py`` and ``pyyaml`` are now required, ``netCDF4`` is optional and only needed for old ``.nc`` files. Loading pickle files (``.p``, including best-fit models) now warns that they can run arbitrary code. (`#210 <https://github.com/StingraySoftware/hendrics/pull/210>`__)


New Features
^^^^^^^^^^^^

- ``HENzsearch`` and ``HENaccelsearch`` accept a previously known spin solution
  (``--known-freq``, ``--known-fdot``, ``--known-fddot``, ``--known-pepoch``, or
  ``--known-par`` for a TEMPO2/PINT parameter file). The solution is extrapolated
  to the epoch of the observation, and each candidate is charged a number of
  trials that grows with its distance from it: a peak on the expected solution
  costs a single trial, one at the edge of the band costs exactly what a blind
  search would have. Weak pulsations at a known frequency, invisible to a blind
  search over the same band, become detectable. See
  :ref:`targeted-searches-tutorial`. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Extended-precision complex numbers (``complex256``, where the platform has
  them) are now saved without losing precision. They used to be silently cast
  down to ``complex128``, with a ``complex256 yet unsupported`` warning, because
  netCDF has no 128-bit float type. They are now split into their real and
  imaginary parts, each stored with the same integer + fraction + exponent
  scheme that HENDRICS already uses for ``longdouble`` values, and recombined on
  read. The relative error of a round trip drops from about ``1.4e-17`` to
  ``1.7e-19``, the machine epsilon of a ``longdouble``. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- ``HENphaseogram`` starts up and redraws about twice as fast: it folded the
  event list twice per update, once for the plot and once for its unnormalized
  copy, although the two differ only in post-processing. ``HENcalibrate`` is up
  to ten times faster on large event lists, having replaced a loop over every
  RMF channel with a single sorted lookup. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- With ``--use-gpu``, the whole ``HENzsearch --fast`` search runs on the GPU: the
  events are copied to the GPU once, and the sub-profiles and the Z^2 statistics of
  each step are computed there. The results are identical to those on the CPU. (`#204 <https://github.com/StingraySoftware/hendrics/pull/204>`__)
- Faster ``HENzsearch --fast`` on the CPU: the Numba 2D histograms no longer copy
  the event arrays at each call, and the sub-profiles are stored so that each of them
  is contiguous in memory. (`#204 <https://github.com/StingraySoftware/hendrics/pull/204>`__)
- ``HENzsearch`` and ``HENefsearch`` have a new ``--use-gpu`` option, which uses an
  NVIDIA GPU through CuPy (``pip install "hendrics[gpu]"``) for the ``--fast``,
  ``--ffa`` and ``--transient`` searches. The GPU is never used unless requested,
  and HENDRICS still installs and runs without it. (`#204 <https://github.com/StingraySoftware/hendrics/pull/204>`__)
- The Numba functions of HENDRICS are now cached on disk (``cache=True``), so
  command-line scripts no longer compile them again at every run. From the second
  run on, ``HENzsearch --fast`` is 5 to 10 s faster on the CPU, and about 1.3 s
  faster with ``--use-gpu``. Importing ``hendrics.efsearch`` no longer compiles the
  FFA helper ``sum_arrays``, saving about 0.2 s for every command that imports it. (`#205 <https://github.com/StingraySoftware/hendrics/pull/205>`__)
- New ``--local-fdot-err`` option in ``HENzsearch`` and ``HENaccelsearch``, giving
  the uncertainty on the fdot expected *in this observation*. Without it the fdot
  is treated as unpredicted; with it, candidates are ranked by their distance from
  the predicted solution in both frequency and fdot, as they were before.
  ``--known-fdot-err`` now only propagates into the uncertainty of the
  extrapolated frequency, which is what a secular fdot error actually does. (`#209 <https://github.com/StingraySoftware/hendrics/pull/209>`__)
- When Numba is not installed, the slowest step of ``HENzsearch --fast`` is now 3 (with 128 bins per pulse profile) to 15 times (with 16 bins) faster, with the same results. This also makes the test suite much faster without Numba. (`#220 <https://github.com/StingraySoftware/hendrics/pull/220>`__)


Bug Fixes
^^^^^^^^^

- Fixed file handling in ``hendrics.io`` and ``hendrics.base``: ``common_name()``
  raised ``IndexError`` on two names of different lengths, ``get_file_format()``
  did not recognise uppercase extensions or see through ``.gz``/``.bz2``/``.Z``,
  and integer columns read back from NetCDF came out as masked arrays instead of
  plain ones. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- HENDRICS no longer changes global state behind the caller's back. Plotting a
  transient search switched the whole process to the ``Agg`` matplotlib backend
  and left it there, which cost a notebook user interactive plotting for
  everything they did next; a contour helper drew from — and advanced — numpy's
  global random state; and the dynamical folding search and the profile-template
  builders wrote ``Dyn.png`` and ``template.png`` into the working directory on
  every call. The plot file names are now arguments, and no plot is written
  unless one is asked for. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Fixed three places where data was quietly lost. ``HENexposure`` built a
  ``stingray`` event list purely to read its arrival times, which sorts them, so
  they no longer lined up with the columns they are differenced against; the
  experimental ``folding_orbital_search`` indexed each chunk of its parameter
  table with labels from the full table, so every chunk after the first raised
  inside a bare ``except`` and was discarded; and ``HENpowercolors --cross`` now
  warns about the unpaired last file of an odd-length list instead of dropping it. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Fixed three crashes on documented usage: ``HENbaseline`` with more than one
  input file and no ``-o``; ``HENparfspec --norm rms``, a value its own help text
  advertises but which was passed straight through to stingray, which does not
  know it; and ``HENlags`` on a Lomb-Scargle cross spectrum, which returns the
  lags alone rather than a ``(lag, lag_err)`` pair. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Fixed out-of-bounds writes in the three-dimensional histogram helpers in
  ``hendrics.base``. Both ``hist3d_numba_seq`` and ``hist3d_numba_seq_weight``
  clamped only two of the three axes, so a point beyond the range of the third
  one wrote past the end of the array. Under numba that is silent memory
  corruption, not an error. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Six command-line options were accepted and then silently ignored. ``HENmodel``
  now fits the frequency-filtered spectrum it was asked for; ``HENlcurve``
  applies ``--energy-interval`` and, with several input files, names its outputs
  ``out_0``/``out_1`` rather than ``out.nc_0``; ``HENreadevents`` applies
  ``--safe-interval`` even when ``--bin-time-for-occultations`` is given (the two
  were mutually exclusive branches); ``HENrebin`` raises a clear error for a
  non-integer rebin factor on a light curve instead of ignoring it; and
  ``HENfspec --norm`` accepts ``RMS`` in any case, as its help text promised. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Fixed several correctness problems in the epoch-folding and Z-searches.
  ``HENzsearch --fast`` rounded the number of profiles with an expression that
  was a no-op, leaving never-written zero columns in the result to be read back
  as Z² statistics; the fdot axis of the returned periodogram was filled from the
  frequency array; the transient search dropped its best-candidate comparison and
  could report an unset frequency; and the search summary CSV was skipped
  entirely when ``imageio`` was missing, even though writing it needs no plotting. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- ``HENparfspec`` reports an unsorted input file reliably. Stingray trips one of
  two assertions on such a file, depending on whether it is the start or the stop
  edge of a time range that lands on the wrong side, and HENDRICS recognised only
  the first of the two. The other one escaped as a bare ``AssertionError`` from
  inside a worker process, with no indication of what to do about it. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- ``HENzsearch --ffa`` now honours ``-N``. The number of harmonics was accepted,
  written into the name of the output file and used to label the result, but
  ``search_with_ffa`` never passed it on to ``ffa_search``, which always scored
  trial periods with Z^2_2. A file labelled ``Z24`` therefore contained Z^2_2
  statistics. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Fixed a loss of precision when reading back high-precision (``longdouble``)
  numbers smaller than one from netCDF files. The power of ten used to rescale
  them was divided out in long double precision and multiplied back in double
  precision, and the two are not the same number: the values came back with a
  relative error of about 5e-18 instead of the 1e-19 the format allows. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Fixed a crash on Windows in ``transient_search`` with memory-mapped results.
  The scratch file holding the intermediate results was deleted while it was
  still mapped, which Windows refuses; the file backing the frequency array
  handed back to the caller was deleted too, and is now kept until the scratch
  directory is cleaned up at exit. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- ``HENpowercolors``' Python-level defaults could not produce a result at all —
  its ``segment_size`` and ``bintime`` did not bracket the frequency edges it
  also defaults to — and are now the ones the command line has always used.
  ``HENscramble`` accepts event files containing simultaneous arrival times,
  which it used to reject. ``HENcalibrate`` names ``CALDB`` when that variable is
  unset, instead of raising a bare ``KeyError``. ``HENlcurve`` and ``HENparfspec``
  no longer leak their worker processes. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- The memory-mapped scratch files behind the large searches are now removed when
  the process exits, instead of being left in the system temporary directory.
  They cannot be deleted any earlier: the search returns views onto them. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- ``HENzsearch --fast`` now charges the number of independent trials measured
  with Monte Carlo simulations of pure noise, instead of one trial per resolution
  element: neighbouring points of an oversampled grid are correlated, but not
  completely. Its detection threshold, and the targeted search around a known
  ephemeris, use this calibrated count. The candidate table always reports the
  single-trial probability (``p_1trial``) and the probability corrected with the
  naive (``p_ntrial``) and calibrated (``p_ntrial_adj``) number of trials. (`#203 <https://github.com/StingraySoftware/hendrics/pull/203>`__)
- Picking the most significant candidate after the known-ephemeris correction
  is itself a choice, which inflated the false alarm probability by about
  ``1 + ln(N_blind / ntrial_min)``. Targeted searches of ``HENzsearch`` and
  ``HENaccelsearch`` now also report ``p_value_best``, which pays for it (and is
  never worse than the blind search). ``HENzsearch`` uses it to decide whether
  the candidate is detected, and ``HENaccelsearch`` sorts its candidates by it.
  Monte Carlo simulations show that both tools still report false alarms about
  1.3 times more often than nominal at 1% false alarm probability (against 3-6
  times without it). (`#203 <https://github.com/StingraySoftware/hendrics/pull/203>`__)
- ``HENaccelsearch`` counted one trial per frequency bin, ignoring the
  acceleration (z) axis and interbinning. It now charges the number of trials
  measured with Monte Carlo simulations of pure noise (e.g. 0.9 per frequency bin
  per z row with ``--delta-z 1``), and gives the in-between bins of ``--interbin``
  their own, wider, noise distribution. Every candidate reports its single-trial
  probability (``p_1trial``) and the probability corrected with the naive
  (``p_ntrial``) and calibrated (``p_ntrial_adj``) number of trials. Blind
  searches only write candidates whose ``p_ntrial_adj`` is below the detection
  threshold, which removes many noise candidates that used to be reported. (`#203 <https://github.com/StingraySoftware/hendrics/pull/203>`__)
- The number of trials of ``HENzsearch --fast`` with a frequency derivative search
  divided the grid by ``--oversample`` only once, although both axes are
  oversampled, so it grew with ``--oversample``. It now counts resolution
  elements: 1/T in frequency and 4/T^2 in frequency derivative. (`#203 <https://github.com/StingraySoftware/hendrics/pull/203>`__)
- Without Numba, the CPU histograms of HENDRICS now give the same results as with
  Numba: values on the upper edge of the range are no longer counted, and the output
  types are the same. Before, results could differ slightly depending on whether
  Numba was installed. (`#204 <https://github.com/StingraySoftware/hendrics/pull/204>`__)
- All the Z searches of ``HENzsearch`` (not only ``--fast``) and ``HENz2vspf`` now use
  at least 8 phase bins per harmonic, increasing the number of bins with a warning
  if needed. (`#204 <https://github.com/StingraySoftware/hendrics/pull/204>`__)
- ``hendrics.gpu`` no longer imports CuPy when it is imported itself, only when the GPU is
  actually used. Importing CuPy costs about 0.1 s, which every command line script was
  paying at startup whether or not it went anywhere near a GPU. Whether CuPy is installed
  is now decided with :func:`importlib.util.find_spec`, so ``HAS_CUPY`` means the same
  thing as before. (`#206 <https://github.com/StingraySoftware/hendrics/pull/206>`__)
- A targeted search with ``fdot`` fixed (``--fdotmin``/``--fdotmax`` equal, which gives a
  one-dimensional periodogram) crashed while writing its candidates: the peak index of a
  one-dimensional grid was left as a one-element array, and NumPy 2.4 refuses to convert
  one of those to a scalar. The index is now a plain integer, and the ``f_idx`` column is
  an integer rather than an array. (`#206 <https://github.com/StingraySoftware/hendrics/pull/206>`__)
- Reading a HENDRICS NetCDF (``.nc``) file no longer runs code stored in it.
  Booleans are saved as the strings ``__bool__True`` and ``__bool__False``, and
  ``read_from_netcdf`` used to decode them with ``eval``, so a crafted file could
  execute arbitrary Python on loading. Only these two values are now accepted;
  anything else raises a ``ValueError``. (`#208 <https://github.com/StingraySoftware/hendrics/pull/208>`__)
- When a targeted search detects nothing, the candidate table now reports the highest peak of the search plane instead of the most significant point after the prior correction. With no signal anywhere, the latter is simply the noise closest to the expected frequency, and could have a statistic as low as 2 or 3. (`#209 <https://github.com/StingraySoftware/hendrics/pull/209>`__)
- Targeted searches no longer treat the frequency derivative of a known ephemeris
  as a prediction of the one measurable inside the observation. An ephemeris gives
  a *secular* fdot, the average over the years since its reference epoch; the
  local fdot is dominated by torque noise, accretion torques or an unmodelled
  orbit, and is practically never equal to it. Candidates are now ranked by their
  frequency offset alone, and the fdot axis of the search is paid for in full,
  which raises ``ntrial_eff`` by roughly the number of fdot steps searched. The
  previous counting charged a noise peak landing at the secular fdot far too
  little. (`#209 <https://github.com/StingraySoftware/hendrics/pull/209>`__)
- Single-element arrays (for example an event list with one event, or a light curve with one bin) are read back from NetCDF files as arrays instead of scalars. (`#212 <https://github.com/StingraySoftware/hendrics/pull/212>`__)
- ``memmapped_arange`` now returns the same values as ``numpy.arange`` also when it uses a memory-mapped array: it used to ignore the start value and could drop the last point. (`#214 <https://github.com/StingraySoftware/hendrics/pull/214>`__)
- Light curve files can be loaded with Stingray 3.0, which calculates the start time and the duration from the times and does not allow setting them. (`#215 <https://github.com/StingraySoftware/hendrics/pull/215>`__)
- ``HENsplitevents --split-at-mjd`` no longer loses the last event. (`#215 <https://github.com/StingraySoftware/hendrics/pull/215>`__)
- ``HENlcurve --weight-on`` now calculates the correct error bars, the square root of the sum of the squared weights in each bin. They were wrong by large factors in both directions, and so was the noise level of the power spectra. Energy and PI selections now also apply to the weights: before, photons got the weights of other photons. (`#215 <https://github.com/StingraySoftware/hendrics/pull/215>`__)
- ``filter_lc_gtis`` no longer modifies the light curve it receives. (`#215 <https://github.com/StingraySoftware/hendrics/pull/215>`__)
- ``HENvarenergy --covariance`` no longer crashes on computers with extended-precision numbers (Linux and Intel processors). (`#215 <https://github.com/StingraySoftware/hendrics/pull/215>`__)
- ``HENmodel --frequency-interval`` works with logarithmically rebinned spectra, where each bin averages a different number of powers. (`#215 <https://github.com/StingraySoftware/hendrics/pull/215>`__)
- ``search_with_ffa`` failed with an ``AttributeError`` when ``t0`` and ``t1``
  were given as plain Python floats. It now accepts them, as well as NumPy numbers. (`#218 <https://github.com/StingraySoftware/hendrics/pull/218>`__)
- The fast folding algorithm (``HENzsearch --ffa``, ``search_with_ffa``) put its
  peak at a slightly wrong frequency, and the error grew with the length of the
  data. For 16 bins per period, it was about 9/T away from the true frequency
  after 10,000 cycles (a 1000 s observation of a 0.1 s period), where T is the
  length of the data. The algorithm now adds an empirical correction to the
  period of each trial, which reduces the error about 30-fold. See the "fast
  folding algorithm" section of the technical details for what is left. (`#218 <https://github.com/StingraySoftware/hendrics/pull/218>`__)


Documentation
^^^^^^^^^^^^^

- New tutorial, :ref:`targeted-searches-tutorial`, on searching around a
  previously measured spin solution. It works through an example — a pulsar seen
  at 0.728 Hz at MJD 56682 and 0.711 Hz at MJD 61100, searched at MJD 50000 — and
  explains how the trials are counted, including why the number of independent
  trials of a folding search cannot be taken as the band width divided by
  ``1/T``: the statistic is smooth in frequency, so the effective trial count of
  its maximum depends on the threshold it is evaluated at, and Monte Carlo
  simulations put the true count 3, 5 and 10 times higher than the naive figure
  for :math:`Z^2_1`, :math:`Z^2_2` and :math:`Z^2_4`. Also documents the three
  things that can catch a user out: that the ephemeris must be fixed before the
  data are examined, that ``HENaccelsearch`` needs a narrow ``--fmin``/``--fmax``
  to reach its full sensitivity, and that ``HENzsearch --fast`` and
  ``HENaccelsearch`` refer their candidates to different epochs. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- The command line reference is regenerated on every documentation build. It used
  to be skipped on Read the Docs, so the site everybody reads served a committed
  copy last refreshed in December 2024: it still listed the removed ``HENdumpdyn``,
  had no section for ``HENparfspec``, and did not mention ``HENfspec
  --fill-short-btis``. The scripts are also resolved inside the building
  interpreter's own script directory rather than through ``PATH``.

  Fixed the broken links and commands in the front-page documentation: the
  citation link to stingray rendered as literal text, ``git clone
  git@github.com/...`` needs a colon to be a valid SSH URL, ``pip install ...
  stingray>=2.3`` had the shell create a file called ``=2.3`` instead of pinning
  anything, ``README.rst`` recommended ``python setup.py install``, and the
  copyright line and the changelog's issue links were both built from the wrong
  part of ``pyproject.toml`` — the copyright printed the maintainer's email
  address, and every issue link pointed at ``github.com/https://github.com/...``.
  The installation instructions now mention the ``[recommended]`` and ``[all]``
  extras, no longer suggest ``emcee``, which HENDRICS does not import, and give
  the right Python floor. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Fixed the heading levels in ``CHANGELOG.rst``. The sections for 8.4 and earlier
  used a different underline character from the ones towncrier writes, and
  reStructuredText assigns heading levels in order of first appearance, so the
  entire project history rendered as a subsection of the latest release. Added
  ``docs/changes/README.rst`` explaining how changelog fragments are named and
  written, and referenced it from ``CONTRIBUTING.md``. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Corrected docstrings that described a different function. ``HENmodel``,
  ``HENbaseline`` and ``HENpowercolors`` were named after other commands in their
  own entry points, ``hendrics.fold``'s module docstring described the interactive
  phaseogram, which lives in ``hendrics.phaseogram``, and ``search_with_ffa`` was
  labelled as the "quite fast folding" algorithm. In ``hendrics.efsearch``,
  ``transient_search`` and ``search_with_ffa`` documented parameters they do not
  accept, and ``search_with_qffa`` gave the wrong default for ``nprof`` and stated
  that ``search_fdot`` defaults to ``False`` when it defaults to ``True`` — so a
  user reading it believed no fdot search was happening when one was. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Eight modules were missing from the API reference — ``ffa``, ``fold``,
  ``ml_timing``, ``parallel``, ``phaseogram``, ``phasetag``, ``power_colors`` and
  ``varenergy``, which between them cover folding, phaseograms, time-of-arrival
  fitting, power colours and variability-energy spectra. They are documented now,
  and the modules that had no module docstring, or a leftover editor template
  instead of one, have a real one. Building those new pages
  turned up three docstrings whose reStructuredText did not parse, in
  ``ml_pulsefit``, ``main_mpi`` and ``main_multiprocessing``; they render now. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- New "Technical details" page explaining how ``HENzsearch`` and
  ``HENaccelsearch`` compute the significance of their candidates: the Monte Carlo
  calibration of the number of trials, the noise distribution of interbinned
  powers, and the price of picking the best candidate of a targeted search, with
  the figures and tables of the simulations. (`#203 <https://github.com/StingraySoftware/hendrics/pull/203>`__)


Internal Changes
^^^^^^^^^^^^^^^^

- The test suite no longer leaves untracked files in the source tree, and it
  resolves the ``HEN*`` console scripts inside the running interpreter's own
  script directory. Invoking them by bare name went through ``PATH``, where a
  different HENDRICS installation could shadow them — which had been silently
  skipping the whole interactive-phaseogram test class. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- Packaging and continuous integration brought up to date: a single
  ``setuptools_scm`` version path, a rewritten ``MANIFEST.in``, the dead
  ``requirements.txt`` removed, the tox environment list and dependency floors
  matched to what CI really tests, and the GitHub Actions pins kept current by
  Dependabot. (`#196 <https://github.com/StingraySoftware/hendrics/pull/196>`__)
- The Codecov configuration is valid again, and the coverage checks wait for the results of all test jobs instead of failing until the last one finishes. (`#216 <https://github.com/StingraySoftware/hendrics/pull/216>`__)
- macOS tests now run only after a merge and in the weekly run, not on pull requests. (`#217 <https://github.com/StingraySoftware/hendrics/pull/217>`__)
- The tests of the Fast Folding Algorithm check the period found from the data, instead of starting the fit from the right answer. (`#219 <https://github.com/StingraySoftware/hendrics/pull/219>`__)
- Use the new public names of two Stingray functions when they exist, so that the development version of Stingray gives no deprecation warnings. Older versions still work. (`#219 <https://github.com/StingraySoftware/hendrics/pull/219>`__)
- A new push to a pull request now cancels the automatic tests that are still running for the previous push. (`#220 <https://github.com/StingraySoftware/hendrics/pull/220>`__)


v8.5 (2026-03-20)
-----------------

New Features
^^^^^^^^^^^^

- HENfspec can now use a new parallel implementation using MPI or multiprocessing for the power spectrum (`#180 <https://github.com/StingraySoftware/hendrics/pull/180>`__)
- Add --seed argument to HENfake (`#192 <https://github.com/StingraySoftware/hendrics/pull/192>`__)


Bug Fixes
^^^^^^^^^

- Fix use of locals() which has changed behavior in Python 3.13 (`#195 <https://github.com/StingraySoftware/hendrics/pull/195>`__)


Internal Changes
^^^^^^^^^^^^^^^^

- Use towncrier for changelog (`#193 <https://github.com/StingraySoftware/hendrics/pull/193>`__)
- Eliminate the only direct use of statsmodels, which could be easily avoided (`#194 <https://github.com/StingraySoftware/hendrics/pull/194>`__)

HENDRICS 8.4
------------
+ Fix fast Z2n tutorial command typo
+ Fix parameter passing in _z_n_fast_cached call
+ Update stingray requirements to 2.3.2


HENDRICS 8.3
------------

+ Fix input ogip files
+ Warn about missing imageio; save best detection info
+ Eliminate empty log files by
+ Fix a bug coming up in Z with large n
+ Eliminate empty log files forever
+ Use memmap in zsearch


HENDRICS 8.2
------------

+ Brings all bugfixes coming with `Stingray 2.2.4 <https://github.com/StingraySoftware/stingray/releases/tag/v2.2.4>`__
+ New option for ``HENreadevents``: ``--safe-interval``, allowing to decrease GTI length by fixed amounts at the start and the end (useful, e.g., when observations show artifacts entering and exiting from occultation or SAA)
+ Introduce safe intervals in ``HENreadevents``
+ Filter clearly bad candidates (the ones compatible with 0)
+ Allow to fill short bad time intervals with random data

Internal changes:

+ Improvements with docs creation, in particular to the creation of the cli.rst file.

HENDRICS 8.1
------------

+ Brings all bugfixes coming with `Stingray 2.2 <https://github.com/StingraySoftware/stingray/releases/tag/v2.2>`__
+ New infrastructure, based on `pyproject.toml` as recommended by PEP 621
+ More bug fixes:
    + Fix issue with invalid coordinates
    + Solved an issue with recent Numba versions
    + Solved an issue with the initial values of TOA fitting
    + Make analyze_qffa_results more flexible
    + Fix bug when simulating by count rate in HENfake

HENDRICS 8.0.0
--------------
+ Compatible with `Stingray 2.0.0 <https://github.com/StingraySoftware/stingray/releases/tag/v2.0.0>`__, which introduced:

    + Lomb-Scargle periodograms and cross spectra
    + Power colors
    + Easy filling of small gaps in light curves with random data
    + Generic timeseries (complex data, multi-dimensional data)

+ ``HENaccelsearch`` now has additional options for detrending, denoising and deorbiting
+ An improved Maximum likelihood algorithm as FFTFIT substitute for TOA calculation
+ NASA's IXPE added to supported missions
+ Better support of Stingray's native file formats

HENDRICS 7.0
------------

+ Based on `Stingray 1.0 <https://github.com/StingraySoftware/stingray/releases/tag/v1.0>`__, bringing a huge bump in performance
+ Following Astropy, Numpy and Scipy, HENDRICS 7.0 is only compatible with Python >3.8
+ Accepts many more file formats for round-trip of Stingray objects, thanks to the new functionality of Stingray.
+ Energy-filtered periodograms
+ A wider range of normalizations available for both ``HENfold`` and ``HENphaseogram``, with more options (e.g. smoothing) and higher-contrast color map by default
+ Many fixes to mission-specific files
+ Better info returned by Z/EF searches, including pulse amplitude estimates
+ New upper limit functionality in Z/EF searches with no candidates
+ ``HENplot`` now estimates the error of frequency and frequency derivative searches returned by ``HENzsearch``  and ``HENefsearch`` with option ``--fast``
+ Add ability to split files at a given MJD


HENDRICS 6.0
------------

+ Much Improved mission support
+ Lots of performance improvements with large datasets
+ Improved simulation and upper limit determination for Z searches
+ Improved candidate searching in Z searches
+ Lots of documentation fixes

HENDRICS 5.0
------------

More improvements to pulsar functionalities:

+ The accelerated search from Ransom+2002 is now available, to search the f-fdot space through Fourier analysis. It is highly performant but still needs some work. Please consider it experimental.
+ A much faster folding algorithm (See Bachetti+2020, ApJ) is now available, allowing to reduce the computing time of Z searches by a factor ~10, while simultaneously searching a 2D space of frequency and fdot. Select with ``--fast`` option
+ The classic Fast Folding Algorithm (Staelin 1969) is also available, to allow for extra-fast searches at low frequencies. However, this does not allow for "accelerated" searches on fdot. Also experimental and probably worth of further optimization.

Developed as part of CICLOPS -- Citizen Computing Pulsar Search, a project supported by *POR FESR Sardegna 2014 – 2020 Asse 1 Azione 1.1.3* (code RICERCA_1C-181), call for proposal "Aiuti per Progetti di Ricerca e Sviluppo 2017" managed by Sardegna Ricerche.


HENDRICS 4.0
------------

Lots of improvements to pulsar functionalities;

.. Note ::

    Windows support for Python <3.6 was dropped. Most of the code will still work on old versions,
    but the difficulty of tracking down library versions to test in Appveyor forces me
    to drop the obsolescent versions of Python from testing on that architecture.

HENDRICS 3.0
------------

The API is now rewritten to use
`Stingray <https://github.com/StingraySoftware/stingray>`__ where possible.
All MPxxx scripts are renamed to HENxxx.

Functionality additions:

+ Epoch folding search
+ Z-squared search
+ Color-Color Diagrams and Hardness-Intensity Diagrams
+ Power spectral fitting

(MaLTPyNT) 2.0
--------------
.. Note ::

    MaLTPyNT provisionally accepted as an
    `Astropy affiliated package <https://www.astropy.org/affiliated/index.html>`__


In preparation for the 2.0 release, the API has received some visible changes.
Names do not have the `mp_` prefix anymore, as they were very redundant; the
structure of the code base is now based on the AstroPy structure; tests have
been moved and the documentation improved.

`HENexposure` is a new livetime correction script on sub-second timescales for
NuSTAR. It will be able to replace `nulccorr`, and get results on shorter bin
times, in observations done with a specific observing mode, where the observer
has explicitly requested to telemeter all events (including rejected) and the
user has run `nupipeline` with the `CLEANCOLS = NO` option.
This tool is under testing.

`HENfake` is a new script to create fake observation files in FITS format, for
testing. New functions to create fake data will be added to `hendrics.fake`.
