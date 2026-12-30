Command line reference
======================

This is what each command prints with the ``--help`` option.

.. _HEN2xspec:

HEN2xspec
---------

::

    usage: HEN2xspec [-h] [--flx2xsp] [--loglevel LOGLEVEL] [--debug]
                     files [files ...]

    Save a frequency spectrum in a qdp file that can be read by flx2xsp and
    produce a XSpec-compatible spectrum file

    positional arguments:
      files                List of files

    options:
      -h, --help           show this help message and exit
      --flx2xsp            Also call flx2xsp at the end
      --loglevel LOGLEVEL  use given logging level (one between INFO, WARNING,
                           ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug              set DEBUG logging level


.. _HENaccelsearch:

HENaccelsearch
--------------

::

    usage: HENaccelsearch [-h] [--outfile OUTFILE] [--emin EMIN] [--emax EMAX]
                          [--fmin FMIN] [--fmax FMAX] [--nproc NPROC]
                          [--zmax ZMAX] [--delta-z DELTA_Z] [--interbin]
                          [--pad-to-double] [--detrend DETREND]
                          [--deorbit-par DEORBIT_PAR] [--red-noise-filter]
                          [--known-freq KNOWN_FREQ] [--known-fdot KNOWN_FDOT]
                          [--known-fddot KNOWN_FDDOT]
                          [--known-pepoch KNOWN_PEPOCH] [--known-par KNOWN_PAR]
                          [--known-freq-err KNOWN_FREQ_ERR]
                          [--known-fdot-err KNOWN_FDOT_ERR]
                          [--local-fdot-err LOCAL_FDOT_ERR] [--loglevel LOGLEVEL]
                          [--debug]
                          fname

    Run the accelerated search on pulsar data.

    positional arguments:
      fname                 Input file name

    options:
      -h, --help            show this help message and exit
      --outfile OUTFILE     Output file name
      --emin EMIN           Minimum energy (or PI if uncalibrated) of the events
                            to use
      --emax EMAX           Maximum energy (or PI if uncalibrated) of the events
                            to use
      --fmin FMIN           Minimum frequency to search, in Hz
      --fmax FMAX           Maximum frequency to search, in Hz
      --nproc NPROC         Number of processors to use
      --zmax ZMAX           Maximum acceleration (in spectral bins)
      --delta-z DELTA_Z     Fdot step for search (1 is the default resolution)
      --interbin            Use interbinning
      --pad-to-double       Pad to the double of bins (sort-of interbinning)
      --detrend DETREND     Detrending timescale
      --deorbit-par DEORBIT_PAR
                            Parameter file in TEMPO2/PINT format
      --red-noise-filter    Correct FFT for red noise (use with caution)
      --known-freq KNOWN_FREQ
                            Spin frequency (Hz) of a previously known solution.
                            When given, the search becomes targeted: candidates
                            close to the solution, extrapolated to the epoch of
                            this observation, are charged far fewer trials than in
                            a blind search. The solution must be known
                            *beforehand*: picking it after looking at the
                            periodogram invalidates the correction
      --known-fdot KNOWN_FDOT
                            First frequency derivative (Hz/s) of the known
                            solution
      --known-fddot KNOWN_FDDOT
                            Second frequency derivative (Hz/s^2) of the known
                            solution
      --known-pepoch KNOWN_PEPOCH
                            Reference epoch (MJD) of the known solution
      --known-par KNOWN_PAR
                            Parameter file in TEMPO2/PINT format containing the
                            known solution, as an alternative to --known-freq and
                            friends
      --known-freq-err KNOWN_FREQ_ERR
                            Uncertainty (1 sigma, Hz) on the frequency of the
                            known solution, at its reference epoch. It is
                            propagated to the epoch of this observation, and every
                            candidate within 3 sigma of the extrapolated solution
                            is charged the same number of trials, so that a noise
                            peak close to the prediction is not favoured.
                            Overrides the uncertainty read from --known-par.
                            Formal timing uncertainties are usually much smaller
                            than the effect of timing noise: be generous
      --known-fdot-err KNOWN_FDOT_ERR
                            Uncertainty (1 sigma, Hz/s) on the frequency
                            derivative of the known solution. It is propagated
                            into the uncertainty on the extrapolated *frequency*,
                            which is usually what dominates it. It says nothing
                            about the fdot expected in this observation: see
                            --local-fdot-err. Overrides the uncertainty read from
                            --known-par
      --local-fdot-err LOCAL_FDOT_ERR
                            Uncertainty (1 sigma, Hz/s) on the fdot expected *in
                            this observation*. Without it, the search assumes that
                            the known fdot is a secular one, which does not
                            predict the fdot measured over a single observation:
                            candidates are then ranked by their frequency offset
                            alone, and the fdot axis of the search is paid for in
                            full. Give it only when the local fdot really is
                            predictable, e.g. a well timed isolated pulsar
                            observed a short time after the reference epoch
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENbaseline:

HENbaseline
-----------

::

    usage: HENbaseline [-h] [-o OUT] [-p ASYMMETRY] [-l LAM] [--loglevel LOGLEVEL]
                       [--debug]
                       files [files ...]

    Subtract a baseline from the lightcurve using the Asymmetric Least Squares
    algorithm. The two parameters p and lambda control the asymmetry and
    smoothness of the baseline. See below for details.

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      -o, --out OUT         Output file
      -p, --asymmetry ASYMMETRY
                            "asymmetry" parameter. Smaller values make the
                            baseline more "horizontal". Typically 0.001 < p < 0.1,
                            but not necessarily.
      -l, --lam LAM         lambda, or "smoothness", parameter. Larger values make
                            the baseline stiffer. Typically 1e2 < lam < 1e9
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENbinary:

HENbinary
---------

::

    usage: HENbinary [-h] [-l MAX_LENGTH] [-b BINTIME]
                     [-e ENERGY_INTERVAL ENERGY_INTERVAL] [-p DEORBIT_PAR]
                     [--nproc NPROC] [--loglevel LOGLEVEL] [--debug]
                     files [files ...]

    Save light curves in a format readable to PRESTO

    positional arguments:
      files                 List of input light curves

    options:
      -h, --help            show this help message and exit
      -l, --max-length MAX_LENGTH
                            Maximum length of light curves (split otherwise)
      -b, --bintime BINTIME
                            Bin time
      -e, --energy-interval ENERGY_INTERVAL ENERGY_INTERVAL
                            Energy interval used for filtering
      -p, --deorbit-par DEORBIT_PAR
                            Deorbit data with this parameter file (requires PINT
                            installed)
      --nproc NPROC         Number of processors to use
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENcalibrate:

HENcalibrate
------------

::

    usage: HENcalibrate [-h] [-r RMF] [--rough] [-o] [--nproc NPROC]
                        [--loglevel LOGLEVEL] [--debug]
                        files [files ...]

    Calibrate clean event files by associating the correct energy to each PI
    channel. Uses either a specified rmf file or (for NuSTAR only) an rmf file
    from the CALDB

    positional arguments:
      files                List of files

    options:
      -h, --help           show this help message and exit
      -r, --rmf RMF        rmf file used for calibration. Not working with XMM
                           data. Default: the one in the CALDB for NuSTAR. It is
                           required for the other missions
      --rough              Rough calibration, without rmf file (only for the
                           missions known to Stingray). Only for compatibility
                           purposes. This is done automatically by HENreadevents
      -o, --overwrite      Overwrite; default: no
      --nproc NPROC        Number of processors to use
      --loglevel LOGLEVEL  use given logging level (one between INFO, WARNING,
                           ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug              set DEBUG logging level


.. _HENcolors:

HENcolors
---------

::

    usage: HENcolors [-h] [-e ENERGIES ENERGIES ENERGIES ENERGIES]
                     [--min-counts MIN_COUNTS] [-b BINTIME] [--use-pi]
                     [-o OUTFILE] [--loglevel LOGLEVEL] [--debug]
                     files [files ...]

    Calculate color light curves

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      -e, --energies ENERGIES ENERGIES ENERGIES ENERGIES
                            The energy boundaries in keV used to calculate the
                            color. E.g. -e 2 3 4 6 means that the color will be
                            calculated as 4.-6./2.-3. keV. If --use-pi is
                            specified, these are interpreted as PI channels.
                            Default: all the energies in the files, divided in two
                            at the median energy of the photons
      --min-counts MIN_COUNTS
                            Minimum number of photons in each bin, in both energy
                            bands. If there are fewer, consecutive bins are
                            joined. Use 0 to have bins of the same length, with
                            any number of photons. Default 20
      -b, --bintime BINTIME
                            Bin time
      --use-pi              Use the PI channel instead of energies
      -o, --outfile OUTFILE
                            Output file
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENcreategti:

HENcreategti
------------

::

    usage: HENcreategti [-h] [-f FILTER] [-c] [--overwrite] [-a APPLY_GTI]
                        [-l MINIMUM_LENGTH]
                        [--safe-interval SAFE_INTERVAL SAFE_INTERVAL]
                        [--loglevel LOGLEVEL] [--debug]
                        files [files ...]

    Create GTI files from a filter expression, or applies previously created GTIs
    to a file

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      -f, --filter FILTER   Filter expression, that has to be a valid Python
                            boolean operation on a data variable contained in the
                            files
      -c, --create-only     If specified, creates GTIs without applyingthem to
                            files (Default: False)
      --overwrite           Overwrite original file (Default: False)
      -a, --apply-gti APPLY_GTI
                            Apply a GTI from this file to input files
      -l, --minimum-length MINIMUM_LENGTH
                            Minimum length of GTIs (below this length, they will
                            be discarded)
      --safe-interval SAFE_INTERVAL SAFE_INTERVAL
                            Interval at start and stop of GTIs used for filtering
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENdeorbit:

HENdeorbit
----------

::

    usage: HENdeorbit [-h] [-p DEORBIT_PAR] [--loglevel LOGLEVEL] [--debug]
                      files [files ...]

    Deorbit the event arrival times

    positional arguments:
      files                 Input event file

    options:
      -h, --help            show this help message and exit
      -p, --deorbit-par DEORBIT_PAR
                            Deorbit data with this parameter file (requires PINT
                            installed)
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENdynspec:

HENdynspec
----------

::

    usage: HENdynspec [-h] [-b BINTIME] [-f FFTLEN]
                      [--norm {leahy,frac,abs,none,rms}] [--emin EMIN]
                      [--emax EMAX] [--rebin-freq N] [--rebin-time N]
                      [--freq-interval FMIN FMAX] [--freq-log] [--trace FMIN FMAX]
                      [--track] [--smooth-bins N] [--remove-continuum]
                      [--shift-and-add] [-o OUTROOT] [--noplot]
                      [--figname FIGNAME] [--loglevel LOGLEVEL] [--debug]
                      files [files ...]

    Calculate a dynamical spectrum: how the power at each frequency changes with
    time. It can plot it, follow a peak that changes frequency, and average the
    spectra after moving this peak to the same frequency (shift-and-add)

    positional arguments:
      files                 One file for a power spectrum, two files for a cross
                            spectrum. They can be event lists or light curves. One
                            file can also be a spectrum made by HENfspec --save-
                            dyn

    options:
      -h, --help            show this help message and exit
      -b, --bintime BINTIME
                            Light curve bin time; if negative, interpreted as
                            negative power of 2. Default: 2^-12. Input light
                            curves always keep their bin time
      -f, --fftlen FFTLEN   Length of the segments, in seconds. Default: 512 s
      --norm {leahy,frac,abs,none,rms}
                            Normalization to use (rms is an alias for frac;
                            Default: "leahy")
      --emin EMIN           Minimum energy (or PI if uncalibrated) of the events
                            to use
      --emax EMAX           Maximum energy (or PI if uncalibrated) of the events
                            to use
      --rebin-freq N        Average the powers in groups of N frequencies.
                            Default: 1
      --rebin-time N        Average the spectra in groups of N segments, never
                            across a gap. The segments left over before a gap are
                            not used. Default: 1
      --freq-interval FMIN FMAX
                            Only plot these frequencies (in Hz). Default: all
      --freq-log            Use a logarithmic frequency axis in the plot
      --trace FMIN FMAX     Find the highest peak of each spectrum between these
                            two frequencies (in Hz), plot it, and save a table
                            with its frequency
      --track               With --trace, look for a peak that moves slowly, using
                            all the segments together. Useful if the peak is too
                            weak to be seen in the single segments
      --smooth-bins N       With --trace, average each power with its neighbors,
                            in a window of N bins, before looking for the peak.
                            The best N is about the width of the peak
      --remove-continuum    With --trace, remove the median spectrum before
                            looking for the peak. Useful if the power increases
                            towards low frequencies
      --shift-and-add       With --trace, move the spectra so that the peaks have
                            the same frequency, average them, and save the result
                            as a normal spectrum. Warning: this creates a narrow
                            peak even if there is only noise
      -o, --outroot OUTROOT
                            Root of output file names
      --noplot              Only create images, do not plot
      --figname FIGNAME     Figure name
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENefsearch:

HENefsearch
-----------

::

    usage: HENefsearch [-h] -f FMIN -F FMAX [--emin EMIN] [--emax EMAX]
                       [--mean-fdot MEAN_FDOT] [--mean-fddot MEAN_FDDOT]
                       [--fdotmin FDOTMIN] [--fdotmax FDOTMAX] [--dynstep DYNSTEP]
                       [--npfact NPFACT]
                       [--n-transient-intervals N_TRANSIENT_INTERVALS] [-n NBIN]
                       [--segment-size SEGMENT_SIZE] [--step STEP]
                       [--oversample OVERSAMPLE] [--fast] [--ffa] [--transient]
                       [--expocorr] [--weight-on WEIGHT_ON] [--find-candidates]
                       [--conflevel CONFLEVEL] [--fit-candidates] [--curve CURVE]
                       [--fit-frequency FIT_FREQUENCY] [-N N] [--force-memmap]
                       [--use-gpu] [--known-freq KNOWN_FREQ]
                       [--known-fdot KNOWN_FDOT] [--known-fddot KNOWN_FDDOT]
                       [--known-pepoch KNOWN_PEPOCH] [--known-par KNOWN_PAR]
                       [--known-freq-err KNOWN_FREQ_ERR]
                       [--known-fdot-err KNOWN_FDOT_ERR]
                       [--local-fdot-err LOCAL_FDOT_ERR] [-p DEORBIT_PAR]
                       [--loglevel LOGLEVEL] [--debug]
                       files [files ...]

    Search for pulsars using the epoch folding or the Z_n^2 algorithm

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      -f, --fmin FMIN       Minimum frequency to fold
      -F, --fmax FMAX       Maximum frequency to fold
      --emin EMIN           Minimum energy (or PI if uncalibrated) of the events
                            to use
      --emax EMAX           Maximum energy (or PI if uncalibrated) of the events
                            to use
      --mean-fdot MEAN_FDOT
                            Mean fdot to fold (only useful when using --fast)
      --mean-fddot MEAN_FDDOT
                            Mean fddot to fold (only useful when using --fast)
      --fdotmin FDOTMIN     Minimum fdot to fold
      --fdotmax FDOTMAX     Maximum fdot to fold
      --dynstep DYNSTEP     Dynamical EF step
      --npfact NPFACT       Size of search parameter space
      --n-transient-intervals N_TRANSIENT_INTERVALS
                            Number of transient intervals to investigate
      -n, --nbin NBIN       Number of phase bins of the profile
      --segment-size SEGMENT_SIZE
                            Size of the event list segment to use (default None,
                            implying the whole observation)
      --step STEP           Step size of the frequency axis. Defaults to
                            1/oversample/obs_length.
      --oversample OVERSAMPLE
                            Oversampling factor - frequency resolution improvement
                            w.r.t. the standard FFT's 1/obs_length. Defaults to 2,
                            or to 2 * N with --fast.
      --fast                Use a faster folding algorithm. It automatically
                            searches for the first spin derivative using an
                            optimized step. This option ignores expocorr,
                            fdotmin/max, segment-size, and step
      --ffa                 Use *the* Fast Folding Algorithm by Staelin+69. No
                            accelerated search allowed at the moment. Only
                            recommended to search for slow pulsars.
      --transient           Look for transient emission (produces an animated GIF
                            with the dynamic Z search)
      --expocorr            Correct for the exposure of the profile bins. This
                            method is *much* slower, but it is useful for very
                            slow pulsars, where data gaps due to occultation or
                            SAA passages can significantly alter the exposure of
                            different profile bins.
      --weight-on WEIGHT_ON
                            Use a given attribute of the event list as photon
                            weights, for example the probability that each photon
                            comes from the source. Not available with --fast,
                            --ffa and --transient.
      --find-candidates     Find pulsation candidates using thresholding
      --conflevel CONFLEVEL
                            percent confidence level for thresholding [0-100).
      --fit-candidates      Fit the candidate peaks in the periodogram
      --curve CURVE         Kind of curve to use (sinc or Gaussian)
      --fit-frequency FIT_FREQUENCY
                            Force the candidate frequency to FIT_FREQUENCY
      -N N                  The number of harmonics to use in the search (the 'N'
                            in Z^2_N; only relevant to Z search!)
      --force-memmap        Force the use of memory-mapped files
      --use-gpu             Compute the histograms of the fast, FFA and transient
                            searches on the GPU (requires CuPy and a CUDA device)
      --known-freq KNOWN_FREQ
                            Spin frequency (Hz) of a previously known solution.
                            When given, the search becomes targeted: candidates
                            close to the solution, extrapolated to the epoch of
                            this observation, are charged far fewer trials than in
                            a blind search. The solution must be known
                            *beforehand*: picking it after looking at the
                            periodogram invalidates the correction
      --known-fdot KNOWN_FDOT
                            First frequency derivative (Hz/s) of the known
                            solution
      --known-fddot KNOWN_FDDOT
                            Second frequency derivative (Hz/s^2) of the known
                            solution
      --known-pepoch KNOWN_PEPOCH
                            Reference epoch (MJD) of the known solution
      --known-par KNOWN_PAR
                            Parameter file in TEMPO2/PINT format containing the
                            known solution, as an alternative to --known-freq and
                            friends
      --known-freq-err KNOWN_FREQ_ERR
                            Uncertainty (1 sigma, Hz) on the frequency of the
                            known solution, at its reference epoch. It is
                            propagated to the epoch of this observation, and every
                            candidate within 3 sigma of the extrapolated solution
                            is charged the same number of trials, so that a noise
                            peak close to the prediction is not favoured.
                            Overrides the uncertainty read from --known-par.
                            Formal timing uncertainties are usually much smaller
                            than the effect of timing noise: be generous
      --known-fdot-err KNOWN_FDOT_ERR
                            Uncertainty (1 sigma, Hz/s) on the frequency
                            derivative of the known solution. It is propagated
                            into the uncertainty on the extrapolated *frequency*,
                            which is usually what dominates it. It says nothing
                            about the fdot expected in this observation: see
                            --local-fdot-err. Overrides the uncertainty read from
                            --known-par
      --local-fdot-err LOCAL_FDOT_ERR
                            Uncertainty (1 sigma, Hz/s) on the fdot expected *in
                            this observation*. Without it, the search assumes that
                            the known fdot is a secular one, which does not
                            predict the fdot measured over a single observation:
                            candidates are then ranked by their frequency offset
                            alone, and the fdot axis of the search is paid for in
                            full. Give it only when the local fdot really is
                            predictable, e.g. a well timed isolated pulsar
                            observed a short time after the reference epoch
      -p, --deorbit-par DEORBIT_PAR
                            Deorbit data with this parameter file (requires PINT
                            installed)
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENexcvar:

HENexcvar
---------

::

    usage: HENexcvar [-h] [-c CHUNK_LENGTH] [--fraction-step FRACTION_STEP]
                     [--norm NORM] [--loglevel LOGLEVEL] [--debug]
                     files [files ...]

    Calculate excess variance in light curve chunks

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      -c, --chunk-length CHUNK_LENGTH
                            Length in seconds of the light curve chunks
      --fraction-step FRACTION_STEP
                            If the step is not a full chunk_length but less, this
                            indicates the ratio between step and `chunk_length`
      --norm NORM           Choose between fvar, excvar and norm_excvar
                            normalization, referring to Fvar, excess variance, and
                            normalized excess variance respectively (see Vaughan
                            et al. 2003 for details).
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENexposure:

HENexposure
-----------

::

    usage: HENexposure [-h] [-o OUTROOT] [--plot] [--loglevel LOGLEVEL] [--debug]
                       lcfile uffile

    Create exposure light curve based on unfiltered event files.

    positional arguments:
      lcfile                Light curve file (HENDRICS format)
      uffile                Unfiltered event file (FITS)

    options:
      -h, --help            show this help message and exit
      -o, --outroot OUTROOT
                            Root of output file names
      --plot                Plot on window
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENfake:

HENfake
-------

::

    usage: HENfake [-h] [-e EVENT_LIST] [-l LC] [-c CTRATE] [-o OUTNAME]
                   [-i INSTRUMENT] [-m MISSION] [--tstart TSTART] [--tstop TSTOP]
                   [--mjdref MJDREF] [--seed SEED]
                   [--deadtime DEADTIME [DEADTIME ...]] [--loglevel LOGLEVEL]
                   [--debug]

    Create an event file in FITS format from an event list, or simulating it. If
    input event list is not specified, generates the events randomly

    options:
      -h, --help            show this help message and exit
      -e, --event-list EVENT_LIST
                            File containing event list
      -l, --lc LC           File containing light curve
      -c, --ctrate CTRATE   Count rate for simulated events
      -o, --outname OUTNAME
                            Output file name
      -i, --instrument INSTRUMENT
                            Instrument name
      -m, --mission MISSION
                            Mission name
      --tstart TSTART       Start time of the observation (s from MJDREF)
      --tstop TSTOP         End time of the observation (s from MJDREF)
      --mjdref MJDREF       Reference MJD
      --seed SEED           Random seed for reproducibility.
      --deadtime DEADTIME [DEADTIME ...]
                            Dead time magnitude. Can be specified as a single
                            number, or two. In this last case, the second value is
                            used as sigma of the dead time distribution
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENfiltevents:

HENfiltevents
-------------

::

    usage: HENfiltevents [-h] [--emin EMIN] [--emax EMAX] [--loglevel LOGLEVEL]
                         [--debug] [--test]
                         files [files ...]

    Filter events

    positional arguments:
      files                Input event files

    options:
      -h, --help           show this help message and exit
      --emin EMIN          Minimum energy (or PI if uncalibrated) of the events to
                           use
      --emax EMAX          Maximum energy (or PI if uncalibrated) of the events to
                           use
      --loglevel LOGLEVEL  use given logging level (one between INFO, WARNING,
                           ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug              set DEBUG logging level
      --test               Only used for tests


.. _HENfold:

HENfold
-------

::

    usage: HENfold [-h] [-f FREQ] [--fdot FDOT] [--fddot FDDOT] [--tref TREF]
                   [-n NBIN] [--nebin NEBIN] [--emin EMIN] [--emax EMAX]
                   [--out-file-root OUT_FILE_ROOT] [--pepoch PEPOCH] [--norm NORM]
                   [--colormap COLORMAP] [-p DEORBIT_PAR] [--loglevel LOGLEVEL]
                   [--debug] [--test]
                   file

    Plot a folded profile

    positional arguments:
      file                  Input event file

    options:
      -h, --help            show this help message and exit
      -f, --freq FREQ       Initial frequency to fold
      --fdot FDOT           Initial fdot
      --fddot FDDOT         Initial fddot
      --tref TREF           Reference time (same unit as time array)
      -n, --nbin NBIN       Number of phase bins (X axis) of the profile
      --nebin NEBIN         Number of energy bins (Y axis) of the profile
      --emin EMIN           Minimum energy (or PI if uncalibrated) of the events
                            to use
      --emax EMAX           Maximum energy (or PI if uncalibrated) of the events
                            to use
      --out-file-root OUT_FILE_ROOT
                            Root of the output files (plots and csv tables)
      --pepoch PEPOCH       Reference epoch for timing parameters (MJD)
      --norm NORM           Normalization for the dynamical phase plot. Can be:
                            'to1' (each profile normalized from 0 to 1); 'std'
                            (subtract the mean and divide by the standard
                            deviation); 'sub' (just subtract the mean of each
                            profile); 'ratios' (divide by the average profile, to
                            highlight changes). Prepending 'median' to any of
                            those options uses the median in place of the mean.
                            Appending '_smooth' smooths the 2d array with a
                            Gaussian filter. E.g. mediansub_smooth subtracts the
                            median and smooths the image. Default None
      --colormap COLORMAP   Change the color map of the image. Any matplotlib
                            colormap is valid
      -p, --deorbit-par DEORBIT_PAR
                            Deorbit data with this parameter file (requires PINT
                            installed)
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level
      --test                Only used for tests


.. _HENfspec:

HENfspec
--------

::

    usage: HENfspec [-h] [-b BINTIME] [-r REBIN] [-f FFTLEN]
                    [--fill-short-btis FILL_SHORT_BTIS] [-k KIND] [--norm NORM]
                    [--noclobber] [-o OUTROOT] [--back BACK] [--save-dyn]
                    [--ignore-instr] [--ignore-gtis] [--save-all] [--save-lcs]
                    [--no-auxil] [--emin EMIN] [--emax EMAX] [--lombscargle]
                    [--deadtime-correct {fad,model}] [--deadtime DEADTIME]
                    [--loglevel LOGLEVEL] [--debug]
                    files [files ...]

    Create frequency spectra (PDS, CPDS, cospectrum) starting from light curves or
    event lists. Files are processed one after the other; use HENparfspec to split
    a single long observation over several processors

    positional arguments:
      files                 List of light curve or event files

    options:
      -h, --help            show this help message and exit
      -b, --bintime BINTIME
                            Light curve bin time; if negative, interpreted as
                            negative power of 2. Default: 2^-12, or keep input lc
                            bin time (whatever is larger)
      -r, --rebin REBIN     Number of frequency bins to join together. For other
                            types of rebinning, use HENrebin. Default: 1, no
                            rebinning
      -f, --fftlen FFTLEN   Length of FFTs. Default: 512 s
      --fill-short-btis FILL_SHORT_BTIS
                            Fill bad time intervals shorter than this number of
                            seconds with simulated data. Default: do not fill
      -k, --kind KIND       Spectra to calculate, as comma-separated list
                            (Accepted: PDS and CPDS; Default: "PDS,CPDS"). The
                            cospectrum and the time lags are both properties of
                            the CPDS, and are obtained from it with HENplot and
                            HENlags
      --norm NORM           Normalization to use (Accepted: leahy, frac, abs,
                            none, rms, where rms is an alias for frac; Default:
                            "leahy")
      --noclobber           Do not overwrite existing files
      -o, --outroot OUTROOT
                            Root of output file names for CPDS only
      --back BACK           Estimated background (non-source) count rate
      --save-dyn            save dynamical power spectrum
      --ignore-instr        Ignore instrument names in channels
      --ignore-gtis         Ignore GTIs. USE AT YOUR OWN RISK
      --save-all            Save all information contained in spectra, including
                            light curves and dynamical spectra.
      --save-lcs            Save all information contained in spectra, including
                            light curves.
      --no-auxil            Do not save auxiliary spectra (e.g. pds1 and pds2 of
                            cross spectrum)
      --emin EMIN           Minimum energy (or PI if uncalibrated) of the events
                            to use
      --emax EMAX           Maximum energy (or PI if uncalibrated) of the events
                            to use
      --lombscargle         Use Lomb-Scargle periodogram or cross spectrum (will
                            ignore segment_size)
      --deadtime-correct {fad,model}
                            Correct the spectra for dead time (the short time
                            after each photon when the detector is blind). fad:
                            compare two identical detectors, such as the two of
                            NuSTAR; it needs pairs of files. model: divide by the
                            noise expected from the count rate and the dead time;
                            it needs --deadtime. Default: no correction
      --deadtime DEADTIME   Dead time in seconds, for --deadtime-correct model.
                            E.g. 0.0025 for NuSTAR
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENjoinevents:

HENjoinevents
-------------

::

    usage: HENjoinevents [-h] [-o OUTPUT] [--ignore-instr] [--loglevel LOGLEVEL]
                         [--debug]
                         files [files ...]

    Join two or more event files, in HENDRICS format, into a single one

    positional arguments:
      files                Files to join

    options:
      -h, --help           show this help message and exit
      -o, --output OUTPUT  Name of output file
      --ignore-instr       Join the files even if they are from different
                           instruments
      --loglevel LOGLEVEL  use given logging level (one between INFO, WARNING,
                           ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug              set DEBUG logging level


.. _HENlags:

HENlags
-------

::

    usage: HENlags [-h] [--noise-interval FMIN FMAX] [--loglevel LOGLEVEL]
                   [--debug]
                   files [files ...]

    Calculate the time lags of cross spectra, and save them to a qdp file. Also
    save a table with time lags, phase lags and coherence to a file ending with
    _lags.ecsv. The coherence tells if the lags can be trusted: 1 if the two light
    curves change together, 0 if their changes are not related

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      --noise-interval FMIN FMAX
                            Measure the photon noise between these two frequencies
                            (in Hz), and use it for the coherence. Choose
                            frequencies where the source is not variable. By
                            default, use the theoretical noise, that is wrong if
                            there is dead time. It does not change the lags
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENlcurve:

HENlcurve
---------

::

    usage: HENlcurve [-h] [-b BINTIME]
                     [--safe-interval SAFE_INTERVAL SAFE_INTERVAL]
                     [-e ENERGY_INTERVAL ENERGY_INTERVAL]
                     [--pi-interval PI_INTERVAL PI_INTERVAL] [-s] [-j] [-g]
                     [--minlen MINLEN] [--ignore-gtis] [-d OUTDIR] [--noclobber]
                     [--fits-input] [--txt-input] [--weight-on WEIGHT_ON]
                     [-p DEORBIT_PAR] [-o OUTFILE] [--loglevel LOGLEVEL] [--debug]
                     [--nproc NPROC]
                     files [files ...]

    Create lightcurves starting from event files. It is possible to specify energy
    or channel filtering options

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      -b, --bintime BINTIME
                            Bin time; if negative, negative power of 2
      --safe-interval SAFE_INTERVAL SAFE_INTERVAL
                            Interval at start and stop of GTIs used for filtering
      -e, --energy-interval ENERGY_INTERVAL ENERGY_INTERVAL
                            Energy interval used for filtering
      --pi-interval PI_INTERVAL PI_INTERVAL
                            PI interval used for filtering
      -s, --scrunch         Create scrunched light curve (single channel)
      -j, --join            Create joint light curve (multiple channels)
      -g, --gti-split       Split light curve by GTI
      --minlen MINLEN       Minimum length of acceptable GTIs (default:4)
      --ignore-gtis         Ignore GTIs
      -d, --outdir OUTDIR   Output directory
      --noclobber           Do not overwrite existing files
      --fits-input          Input files are light curves in FITS format
      --txt-input           Input files are light curves in txt format
      --weight-on WEIGHT_ON
                            Use a given attribute of the event list as weights for
                            the light curve
      -p, --deorbit-par DEORBIT_PAR
                            Deorbit data with this parameter file (requires PINT
                            installed)
      -o, --outfile OUTFILE
                            Output file
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level
      --nproc NPROC         Number of processors to use


.. _HENmodel:

HENmodel
--------

::

    usage: HENmodel [-h] [-m MODELFILE] [--fitmethod FITMETHOD]
                    [--frequency-interval FREQUENCY_INTERVAL [FREQUENCY_INTERVAL ...]]
                    [--loglevel LOGLEVEL] [--debug]
                    files [files ...]

    Fit frequency spectra (PDS, CPDS) with user-defined models. Of the cross
    spectra (CPDS), only the real part (the cospectrum) is fitted. The best-fit
    parameters and their errors are printed, and saved in a file ending with
    _bestfit.ecsv

    positional arguments:
      files                 List of (C)PDS files

    options:
      -h, --help            show this help message and exit
      -m, --modelfile MODELFILE
                            File containing an Astropy model with or without
                            constraints
      --fitmethod FITMETHOD
                            Any scipy-compatible fit method
      --frequency-interval FREQUENCY_INTERVAL [FREQUENCY_INTERVAL ...]
                            Select frequency interval(s) to fit. Must be an even
                            number of frequencies in Hz, like "--frequency-
                            interval 0 2" or "--frequency-interval 0 2 5 10",
                            meaning that the spectrum will be fitted between 0 and
                            2 Hz, or using the intervals 0-2 Hz and 5-10 Hz.
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENparfspec:

HENparfspec
-----------

::

    usage: HENparfspec [-h] [-o OUTFNAME] [-b SAMPLE_TIME] [-f SEGMENT_SIZE]
                       [--norm NORM] [--method {mpi,multiprocessing,none}]
                       [--nproc NPROC] [--loglevel LOGLEVEL] [--debug]
                       fname

    Compute the Leahy-normalized power spectrum of an event list in parallel. The
    MPI version needs to be run with mpiexec, as follows: mpiexec -n 10
    HENparfspec filename.fits --method mpi To run the algorithm in parallel using
    multiprocessing, use: HENparfspec filename.fits --method multiprocessing
    --nproc 10 To run the algorithm sequentially, for testing purposes, just
    execute HENparfspec filename.fits

    positional arguments:
      fname                 Input FITS file name

    options:
      -h, --help            show this help message and exit
      -o, --outfname OUTFNAME
                            Output FITS file name. Default: <input root>_pds.fits,
                            next to the input file
      -b, --sample-time SAMPLE_TIME
                            Light curve bin time; if negative, interpreted as
                            negative power of 2. Default: 2^-14 s
      -f, --segment-size SEGMENT_SIZE
                            Length of FFTs. Default: 128 s
      --norm NORM           Normalization to use (Accepted: leahy, frac, abs,
                            none, rms, where rms is an alias for frac; Default:
                            "leahy")
      --method {mpi,multiprocessing,none}
                            Computation distribution method
      --nproc NPROC         Number of processors to use
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENphaseogram:

HENphaseogram
-------------

::

    usage: HENphaseogram [-h] [-f FREQ] [--fdot FDOT] [--fddot FDDOT]
                         [--periodogram PERIODOGRAM] [-n NBIN] [--ntimes NTIMES]
                         [--binary]
                         [--binary-parameters BINARY_PARAMETERS BINARY_PARAMETERS BINARY_PARAMETERS]
                         [--emin EMIN] [--emax EMAX] [--plot-only] [--get-toa]
                         [--pepoch PEPOCH] [--norm NORM] [--colormap COLORMAP]
                         [-p DEORBIT_PAR] [--test] [--loglevel LOGLEVEL] [--debug]
                         file

    Plot an interactive phaseogram

    positional arguments:
      file                  Input event file

    options:
      -h, --help            show this help message and exit
      -f, --freq FREQ       Initial frequency to fold
      --fdot FDOT           Initial fdot
      --fddot FDDOT         Initial fddot
      --periodogram PERIODOGRAM
                            Periodogram file
      -n, --nbin NBIN       Number of phase bins (X axis) of the profile
      --ntimes NTIMES       Number of time bins (Y axis) of the phaseogram
      --binary              Interact on binary parameters instead of frequency
                            derivatives
      --binary-parameters BINARY_PARAMETERS BINARY_PARAMETERS BINARY_PARAMETERS
                            Initial values for binary parameters
      --emin EMIN           Minimum energy (or PI if uncalibrated) of the events
                            to use
      --emax EMAX           Maximum energy (or PI if uncalibrated) of the events
                            to use
      --plot-only           Only plot the phaseogram
      --get-toa             Only calculate TOAs
      --pepoch PEPOCH       Reference epoch for timing parameters (MJD)
      --norm NORM           Normalization for the dynamical phase plot. Can be:
                            'to1' (each profile normalized from 0 to 1); 'std'
                            (subtract the mean and divide by the standard
                            deviation); 'sub' (just subtract the mean of each
                            profile); 'ratios' (divide by the average profile, to
                            highlight changes). Prepending 'median' to any of
                            those options uses the median in place of the mean.
                            Appending '_smooth' smooths the 2d array with a
                            Gaussian filter. E.g. mediansub_smooth subtracts the
                            median and smooths the image. Default None
      --colormap COLORMAP   Change the color map of the image. Any matplotlib
                            colormap is valid
      -p, --deorbit-par DEORBIT_PAR
                            Deorbit data with this parameter file (requires PINT
                            installed)
      --test                Only used for tests
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENphasetag:

HENphasetag
-----------

::

    usage: HENphasetag [-h] [--parfile PARFILE] [-f FREQS [FREQS ...]] [-n NBIN]
                       [--plot] [--tomax] [--test] [--refTOA PULSE_REF_TIME]
                       [--pepoch PEPOCH] [--loglevel LOGLEVEL] [--debug]
                       file

    Calculate the pulse phase of each event of a FITS event file, and save it in
    the Phase column of a copy of the file

    positional arguments:
      file                  Event file, in FITS format

    options:
      -h, --help            show this help message and exit
      --parfile PARFILE     Parameter file
      -f, --freqs FREQS [FREQS ...]
                            Pulse frequency, followed by its derivatives (if any)
      -n, --nbin NBIN       Number of phase bins of the profile
      --plot                Plot profile
      --tomax               Refer phase to pulse max
      --test                Only for unit tests! Do not use
      --refTOA PULSE_REF_TIME
                            Reference TOA in MJD (overrides --tomax) for reference
                            pulse phase
      --pepoch PEPOCH       Reference time for timing solution
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENplot:

HENplot
-------

::

    usage: HENplot [-h] [--noplot] [--CCD] [--HID] [--figname FIGNAME]
                   [-o OUTFILE] [--xlog] [--ylog] [--xlin] [--ylin] [--white-sub]
                   [--fromstart] [--axes AXES AXES] [--loglevel LOGLEVEL]
                   [--debug]
                   files [files ...]

    Plot the files written by HENDRICS: light curves, colors, frequency spectra,
    time lags, variability against energy, excess variance, and searches of
    pulsations. If a file cannot be plotted, say why, plot the others, and finish
    with an error

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      --noplot              Only create images, do not plot
      --CCD                 This is a color-color diagram. In this case, the list
                            of files is expected to be given as soft0.h5,
                            hard0.h5, soft1.h5, hard1.h5, ...
      --HID                 This is a hardness-intensity diagram. In this case,
                            the list of files is expected to be given as
                            color0.h5, intensity0.h5, color1.h5, intensity1.h5,
                            ...
      --figname FIGNAME     Figure name
      -o, --outfile OUTFILE
                            Output data file in QDP format. If the file exists, it
                            is replaced
      --xlog                Use logarithmic X axis
      --ylog                Use logarithmic Y axis
      --xlin                Use linear X axis
      --ylin                Use linear Y axis
      --white-sub           Subtract Poisson noise (only applies to PDS)
      --fromstart           Times are measured from the start of the observation
                            (only relevant for light curves)
      --axes AXES AXES      Plot two variables contained in the file
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENpowercolors:

HENpowercolors
--------------

::

    usage: HENpowercolors [-h]
                          [-f FREQUENCY_EDGES FREQUENCY_EDGES FREQUENCY_EDGES FREQUENCY_EDGES FREQUENCY_EDGES]
                          [-r REBIN] [-s SEGMENT_SIZE]
                          [--poisson-noise POISSON_NOISE] [-b BINTIME] [--cross]
                          [-o OUTFILE] [--loglevel LOGLEVEL] [--debug]
                          files [files ...]

    Calculate power colors of a light curve or event list

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      -f, --frequency-edges FREQUENCY_EDGES FREQUENCY_EDGES FREQUENCY_EDGES FREQUENCY_EDGES FREQUENCY_EDGES
                            Five frequency edges in Hz, delimiting four frequency
                            ranges used to calculate the power colors
      -r, --rebin REBIN     Dynamical power spectrum rebinning (how many nearby
                            segments to average before calculating the colors) to
                            apply. Default: 5
      -s, --segment-size SEGMENT_SIZE
                            Length of FFTs. Default: 512 s
      --poisson-noise POISSON_NOISE
                            Poisson noise level of the periodograms. Default: 2
                            for powerspectrum, 0 for crossspectrum
      -b, --bintime BINTIME
                            Light curve bin time; if negative, interpreted as
                            negative power of 2. Default: 2^-6
      --cross               Use cross spectrum from pairs of files
      -o, --outfile OUTFILE
                            Output file
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENquicklook:

HENquicklook
------------

::

    usage: HENquicklook [-h] [-c FILE] [--write-config FILE] [-o OUTDIR]
                        [--loglevel LOGLEVEL] [--debug]
                        files [files ...]

    A first look at an observation, with one command: light curve, hardness ratio,
    frequency spectra and r.m.s. amplitude. The results are in a web page, that
    also contains the list of the commands to do the same step by step

    positional arguments:
      files                Event files of an observation, one for each detector.
                           With two detectors, also calculate the cross spectrum

    options:
      -h, --help           show this help message and exit
      -c, --config FILE    File with the settings, in YAML format. The settings
                           that are not in the file have the default value, that
                           depends on the mission
      --write-config FILE  Write the default settings for these event files in a
                           new file, and stop
      -o, --outdir OUTDIR  Folder for all the output files. Default: a new folder
                           in the current one, whose name ends with _quicklook
      --loglevel LOGLEVEL  use given logging level (one between INFO, WARNING,
                           ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug              set DEBUG logging level


.. _HENreadevents:

HENreadevents
-------------

::

    usage: HENreadevents [-h] [--noclobber] [-g] [--discard-calibration]
                         [--ignore-detectors] [-l LENGTH_SPLIT]
                         [--min-length MIN_LENGTH]
                         [--bin-time-for-occultations BIN_TIME_FOR_OCCULTATIONS]
                         [--gti-string GTI_STRING] [--randomize-by RANDOMIZE_BY]
                         [--safe-interval SAFE_INTERVAL SAFE_INTERVAL]
                         [--fill-small-gaps FILL_SMALL_GAPS]
                         [--additional ADDITIONAL [ADDITIONAL ...]] [-o OUTFILE]
                         [--loglevel LOGLEVEL] [--debug] [--nproc NPROC]
                         files [files ...]

    Read cleaned event files and save the relevant information in a standard
    format

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      --noclobber           Do not overwrite existing event files
      -g, --gti-split       Split event list by GTI
      --discard-calibration
                            Discard automatic calibration (if any)
      --ignore-detectors    Do not split by detector
      -l, --length-split LENGTH_SPLIT
                            Split event list by length
      --min-length MIN_LENGTH
                            Minimum length of GTIs to consider
      --bin-time-for-occultations BIN_TIME_FOR_OCCULTATIONS
                            Create a light curve with this bin time and infer
                            occultations not recorded in GTIs. (The flux drops to
                            zero and the average count rate is significantly above
                            25 ct/s)
      --gti-string GTI_STRING
                            GTI string
      --randomize-by RANDOMIZE_BY
                            Randomize event arrival times by this amount (e.g. it
                            might be the 0.073-s frame time in XMM)
      --safe-interval SAFE_INTERVAL SAFE_INTERVAL
                            Interval at start and stop of GTIs used for filtering
      --fill-small-gaps FILL_SMALL_GAPS
                            Fill gaps between GTIs with random data, if shorter
                            than this amount
      --additional ADDITIONAL [ADDITIONAL ...]
                            Additional columns to be read from the FITS file
      -o, --outfile OUTFILE
                            Output file (only with one input file, and without
                            --gti-split or --length-split)
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level
      --nproc NPROC         Number of processors to use


.. _HENreadfile:

HENreadfile
-----------

::

    usage: HENreadfile [-h] [--print-header] [--loglevel LOGLEVEL] [--debug]
                       files [files ...]

    Print the content of HENDRICS files

    positional arguments:
      files                List of files

    options:
      -h, --help           show this help message and exit
      --print-header       Print the full FITS header if present in the meta data.
      --loglevel LOGLEVEL  use given logging level (one between INFO, WARNING,
                           ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug              set DEBUG logging level


.. _HENrebin:

HENrebin
--------

::

    usage: HENrebin [-h] [-r REBIN] [--loglevel LOGLEVEL] [--debug]
                    files [files ...]

    Rebin light curves and frequency spectra.

    positional arguments:
      files                List of light curve or (C)PDS files

    options:
      -h, --help           show this help message and exit
      -r, --rebin REBIN    Rebinning to apply. An integer is the number of bins to
                           join together. Only for a (C)PDS, a non-integer number
                           gives geometrical rebinning: each bin is wider than the
                           previous one by this fraction. E.g. 0.03 makes each bin
                           1.03 times wider than the previous one
      --loglevel LOGLEVEL  use given logging level (one between INFO, WARNING,
                           ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug              set DEBUG logging level


.. _HENrms:

HENrms
------

::

    usage: HENrms [-h] -f FREQ [FREQ ...] [--noise-interval FMIN FMAX]
                  [--confidence CONFIDENCE] [--threshold THRESHOLD] [-o OUTFILE]
                  [--loglevel LOGLEVEL] [--debug]
                  files [files ...]

    Measure the fractional r.m.s. amplitude of the variability between two
    frequencies, from power spectra or cross spectra. If there is no detection,
    calculate upper limits

    positional arguments:
      files                 List of files made by HENfspec or HENrebin

    options:
      -h, --help            show this help message and exit
      -f, --frequency-interval FREQ [FREQ ...]
                            Minimum and maximum frequency, in Hz. For many
                            intervals, write many pairs: e.g. 0.1 1 1 10 means
                            0.1-1 Hz and 1-10 Hz. Write this option after the
                            files
      --noise-interval FMIN FMAX
                            Measure the noise level between these frequencies,
                            where the source should not be variable. Default: use
                            the theoretical level of the photon noise, that is
                            wrong if there is dead time. Not used for cross
                            spectra, whose noise level is 0
      --confidence CONFIDENCE
                            Confidence level of the upper limits. Default: 0.95
      --threshold THRESHOLD
                            Minimum significance of a detection, in standard
                            deviations of the noise. Below it, the upper limits
                            are calculated. Default: 3
      -o, --outfile OUTFILE
                            Output file, in ECSV format. Default: rms.ecsv
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENscramble:

HENscramble
-----------

::

    usage: HENscramble [-h] [--smooth-kind {smooth,flat,pulsed}]
                       [--deadtime DEADTIME] [--dt DT]
                       [--pulsed-fraction PULSED_FRACTION] [-f FREQUENCY]
                       [--seed SEED] [--outfile OUTFILE] [-p DEORBIT_PAR]
                       [-e ENERGY_INTERVAL ENERGY_INTERVAL] [--loglevel LOGLEVEL]
                       [--debug]
                       fname

    Scramble the events inside an event list, maintaining the same energies and
    GTIs

    positional arguments:
      fname                 File containing input event list

    options:
      -h, --help            show this help message and exit
      --smooth-kind {smooth,flat,pulsed}
                            Special testing value
      --deadtime DEADTIME   Dead time magnitude. Can be specified as a single
                            number, or two. In this last case, the second value is
                            used as sigma of the dead time distribution
      --dt DT               Time resolution of smoothed light curve
      --pulsed-fraction PULSED_FRACTION
                            Pulsed fraction of simulated pulsations
      -f, --frequency FREQUENCY
                            Frequency of simulated pulsations
      --seed SEED           Random seed for reproducibility.
      --outfile OUTFILE     Output file name
      -p, --deorbit-par DEORBIT_PAR
                            Deorbit data with this parameter file (requires PINT
                            installed)
      -e, --energy-interval ENERGY_INTERVAL ENERGY_INTERVAL
                            Energy interval used for filtering
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENscrunchlc:

HENscrunchlc
------------

::

    usage: HENscrunchlc [-h] [-o OUT] [--loglevel LOGLEVEL] [--debug]
                        files [files ...]

    Sum lightcurves from different instruments or energy ranges

    positional arguments:
      files                List of files

    options:
      -h, --help           show this help message and exit
      -o, --out OUT        Output file
      --loglevel LOGLEVEL  use given logging level (one between INFO, WARNING,
                           ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug              set DEBUG logging level


.. _HENsplitevents:

HENsplitevents
--------------

::

    usage: HENsplitevents [-h] [-l LENGTH_SPLIT] [--overlap OVERLAP]
                          [--split-at-mjd SPLIT_AT_MJD] [--loglevel LOGLEVEL]
                          [--debug]
                          fname

    Split an event file, in HENDRICS format, into chunks of fixed length (that can
    overlap), or into two parts at a given MJD

    positional arguments:
      fname                 File to split

    options:
      -h, --help            show this help message and exit
      -l, --length-split LENGTH_SPLIT
                            Length of the chunks, in seconds
      --overlap OVERLAP     Overlap factor. 0 for no overlap, 0.5 for half-
                            interval overlap, and so on.
      --split-at-mjd SPLIT_AT_MJD
                            Split at this MJD
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENsumfspec:

HENsumfspec
-----------

::

    usage: HENsumfspec [-h] [-o OUTNAME] [--loglevel LOGLEVEL] [--debug]
                       files [files ...]

    Sum (C)PDSs contained in different files

    positional arguments:
      files                 List of (C)PDS files

    options:
      -h, --help            show this help message and exit
      -o, --outname OUTNAME
                            Output file name for summed (C)PDS. Default:
                            tot_(c)pds.h5
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENvarenergy:

HENvarenergy
------------

::

    usage: HENvarenergy [-h] [-f FREQ_INTERVAL FREQ_INTERVAL]
                        [--energy-values ENERGY_VALUES ENERGY_VALUES ENERGY_VALUES ENERGY_VALUES]
                        [--segment-size SEGMENT_SIZE]
                        [--ref-band REF_BAND REF_BAND] [--rms] [--covariance]
                        [--use-pi] [--cross-instr] [--lag] [--count]
                        [--label LABEL] [--norm NORM] [--format FORMAT]
                        [-b BINTIME] [--loglevel LOGLEVEL] [--debug]
                        files [files ...]

    Calculates variability-energy spectra

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      -f, --freq-interval FREQ_INTERVAL FREQ_INTERVAL
                            Frequency interval
      --energy-values ENERGY_VALUES ENERGY_VALUES ENERGY_VALUES ENERGY_VALUES
                            Choose Emin, Emax, number of intervals, interval
                            spacing, lin or log. Default: 5 intervals with the
                            same number of photons, that cover all the energies in
                            each file. To compare different files, choose the
                            values
      --segment-size SEGMENT_SIZE
                            Length of the light curve intervals to be averaged
      --ref-band REF_BAND REF_BAND
                            Reference band when relevant
      --rms                 Calculate rms
      --covariance          Calculate covariance spectrum
      --use-pi              Energy intervals are specified as PI channels
      --cross-instr         Use data files in pairs, for example with the
                            reference band from one and the subbands from the
                            other (useful in NuSTAR and multiple-detector
                            missions)
      --lag                 Calculate lag-energy
      --count               Calculate the energy spectrum in counts
      --label LABEL         Additional label to be added to file names
      --norm NORM           When relevant, the normalization of the spectrum. One
                            of ['abs', 'frac', 'rms', 'leahy', 'none']
      --format FORMAT       Output format for the table. Can be ECSV, QDP, or any
                            other format accepted by astropy
      -b, --bintime BINTIME
                            Bin time
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENz2vspf:

HENz2vspf
---------

::

    usage: HENz2vspf [-h] [--ntrial NTRIAL] [--outfile OUTFILE]
                     [--show-z-values SHOW_Z_VALUES [SHOW_Z_VALUES ...]]
                     [--emin EMIN] [--emax EMAX] [-N N] [--loglevel LOGLEVEL]
                     [--debug]
                     fname

    Get Z2 vs pulsed fraction for a given observation. Takes the original event
    list, scrambles the event arrival time, adds a pulsation with random pulsed
    fraction, and takes the maximum value of Z2 in a small interval around the
    pulsation. Does this ntrial times, and plots.

    positional arguments:
      fname                 Input file name

    options:
      -h, --help            show this help message and exit
      --ntrial NTRIAL       Number of trial values for the pulsed fraction
      --outfile OUTFILE     Output table file name
      --show-z-values SHOW_Z_VALUES [SHOW_Z_VALUES ...]
                            Show these Z values in the plot
      --emin EMIN           Minimum energy (or PI if uncalibrated) of the events
                            to use
      --emax EMAX           Maximum energy (or PI if uncalibrated) of the events
                            to use
      -N N                  The N in Z^2_N
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level


.. _HENzsearch:

HENzsearch
----------

::

    usage: HENzsearch [-h] -f FMIN -F FMAX [--emin EMIN] [--emax EMAX]
                      [--mean-fdot MEAN_FDOT] [--mean-fddot MEAN_FDDOT]
                      [--fdotmin FDOTMIN] [--fdotmax FDOTMAX] [--dynstep DYNSTEP]
                      [--npfact NPFACT]
                      [--n-transient-intervals N_TRANSIENT_INTERVALS] [-n NBIN]
                      [--segment-size SEGMENT_SIZE] [--step STEP]
                      [--oversample OVERSAMPLE] [--fast] [--ffa] [--transient]
                      [--expocorr] [--weight-on WEIGHT_ON] [--find-candidates]
                      [--conflevel CONFLEVEL] [--fit-candidates] [--curve CURVE]
                      [--fit-frequency FIT_FREQUENCY] [-N N] [--force-memmap]
                      [--use-gpu] [--known-freq KNOWN_FREQ]
                      [--known-fdot KNOWN_FDOT] [--known-fddot KNOWN_FDDOT]
                      [--known-pepoch KNOWN_PEPOCH] [--known-par KNOWN_PAR]
                      [--known-freq-err KNOWN_FREQ_ERR]
                      [--known-fdot-err KNOWN_FDOT_ERR]
                      [--local-fdot-err LOCAL_FDOT_ERR] [-p DEORBIT_PAR]
                      [--loglevel LOGLEVEL] [--debug]
                      files [files ...]

    Search for pulsars using the epoch folding or the Z_n^2 algorithm

    positional arguments:
      files                 List of files

    options:
      -h, --help            show this help message and exit
      -f, --fmin FMIN       Minimum frequency to fold
      -F, --fmax FMAX       Maximum frequency to fold
      --emin EMIN           Minimum energy (or PI if uncalibrated) of the events
                            to use
      --emax EMAX           Maximum energy (or PI if uncalibrated) of the events
                            to use
      --mean-fdot MEAN_FDOT
                            Mean fdot to fold (only useful when using --fast)
      --mean-fddot MEAN_FDDOT
                            Mean fddot to fold (only useful when using --fast)
      --fdotmin FDOTMIN     Minimum fdot to fold
      --fdotmax FDOTMAX     Maximum fdot to fold
      --dynstep DYNSTEP     Dynamical EF step
      --npfact NPFACT       Size of search parameter space
      --n-transient-intervals N_TRANSIENT_INTERVALS
                            Number of transient intervals to investigate
      -n, --nbin NBIN       Number of phase bins of the profile
      --segment-size SEGMENT_SIZE
                            Size of the event list segment to use (default None,
                            implying the whole observation)
      --step STEP           Step size of the frequency axis. Defaults to
                            1/oversample/obs_length.
      --oversample OVERSAMPLE
                            Oversampling factor - frequency resolution improvement
                            w.r.t. the standard FFT's 1/obs_length. Defaults to 2,
                            or to 2 * N with --fast.
      --fast                Use a faster folding algorithm. It automatically
                            searches for the first spin derivative using an
                            optimized step. This option ignores expocorr,
                            fdotmin/max, segment-size, and step
      --ffa                 Use *the* Fast Folding Algorithm by Staelin+69. No
                            accelerated search allowed at the moment. Only
                            recommended to search for slow pulsars.
      --transient           Look for transient emission (produces an animated GIF
                            with the dynamic Z search)
      --expocorr            Correct for the exposure of the profile bins. This
                            method is *much* slower, but it is useful for very
                            slow pulsars, where data gaps due to occultation or
                            SAA passages can significantly alter the exposure of
                            different profile bins.
      --weight-on WEIGHT_ON
                            Use a given attribute of the event list as photon
                            weights, for example the probability that each photon
                            comes from the source. Not available with --fast,
                            --ffa and --transient.
      --find-candidates     Find pulsation candidates using thresholding
      --conflevel CONFLEVEL
                            percent confidence level for thresholding [0-100).
      --fit-candidates      Fit the candidate peaks in the periodogram
      --curve CURVE         Kind of curve to use (sinc or Gaussian)
      --fit-frequency FIT_FREQUENCY
                            Force the candidate frequency to FIT_FREQUENCY
      -N N                  The number of harmonics to use in the search (the 'N'
                            in Z^2_N; only relevant to Z search!)
      --force-memmap        Force the use of memory-mapped files
      --use-gpu             Compute the histograms of the fast, FFA and transient
                            searches on the GPU (requires CuPy and a CUDA device)
      --known-freq KNOWN_FREQ
                            Spin frequency (Hz) of a previously known solution.
                            When given, the search becomes targeted: candidates
                            close to the solution, extrapolated to the epoch of
                            this observation, are charged far fewer trials than in
                            a blind search. The solution must be known
                            *beforehand*: picking it after looking at the
                            periodogram invalidates the correction
      --known-fdot KNOWN_FDOT
                            First frequency derivative (Hz/s) of the known
                            solution
      --known-fddot KNOWN_FDDOT
                            Second frequency derivative (Hz/s^2) of the known
                            solution
      --known-pepoch KNOWN_PEPOCH
                            Reference epoch (MJD) of the known solution
      --known-par KNOWN_PAR
                            Parameter file in TEMPO2/PINT format containing the
                            known solution, as an alternative to --known-freq and
                            friends
      --known-freq-err KNOWN_FREQ_ERR
                            Uncertainty (1 sigma, Hz) on the frequency of the
                            known solution, at its reference epoch. It is
                            propagated to the epoch of this observation, and every
                            candidate within 3 sigma of the extrapolated solution
                            is charged the same number of trials, so that a noise
                            peak close to the prediction is not favoured.
                            Overrides the uncertainty read from --known-par.
                            Formal timing uncertainties are usually much smaller
                            than the effect of timing noise: be generous
      --known-fdot-err KNOWN_FDOT_ERR
                            Uncertainty (1 sigma, Hz/s) on the frequency
                            derivative of the known solution. It is propagated
                            into the uncertainty on the extrapolated *frequency*,
                            which is usually what dominates it. It says nothing
                            about the fdot expected in this observation: see
                            --local-fdot-err. Overrides the uncertainty read from
                            --known-par
      --local-fdot-err LOCAL_FDOT_ERR
                            Uncertainty (1 sigma, Hz/s) on the fdot expected *in
                            this observation*. Without it, the search assumes that
                            the known fdot is a secular one, which does not
                            predict the fdot measured over a single observation:
                            candidates are then ranked by their frequency offset
                            alone, and the fdot axis of the search is paid for in
                            full. Give it only when the local fdot really is
                            predictable, e.g. a well timed isolated pulsar
                            observed a short time after the reference epoch
      -p, --deorbit-par DEORBIT_PAR
                            Deorbit data with this parameter file (requires PINT
                            installed)
      --loglevel LOGLEVEL   use given logging level (one between INFO, WARNING,
                            ERROR, CRITICAL, DEBUG; default:WARNING)
      --debug               set DEBUG logging level

