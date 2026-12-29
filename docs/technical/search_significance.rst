.. _search-significance:

Significance of pulsation searches
==================================

This page explains how ``HENzsearch`` and ``HENaccelsearch`` turn the peaks of
a periodogram into probabilities, and how the numbers they use were measured.
The recipes for using them are in the :ref:`pulsation-searches-tutorial` and
:ref:`targeted-searches-tutorial` tutorials.

Every candidate table reports three probabilities:

``p_1trial``
    The probability that pure noise gives a peak at least this high in a
    single, specified point of the search.
``p_ntrial``
    The same, corrected for the naive number of trials: one per resolution
    element of the search.
``p_ntrial_adj``
    The same, corrected for the *calibrated* number of trials described below.
    This is the one to use for a blind search.

The correction for :math:`N` trials is
:math:`p_N = 1 - (1 - p_1)^N`, which is about :math:`N p_1` for small
probabilities.

Measuring the number of trials
------------------------------

The points of a search grid are correlated. Two frequencies closer than the
resolution :math:`1/T` see almost the same noise, but not exactly the same, and
the maximum of the search picks up the fluctuations between them. The number of
*independent* trials is therefore not the number of grid points, nor the number
of resolution elements: it has to be measured.

We simulate many data sets of pure noise, run the search on each, and record
the smallest single-trial probability :math:`p_{\min}` of the whole search. If
the search behaved as :math:`N` independent trials, :math:`p_{\min}` would be
smaller than :math:`p` with probability :math:`1 - (1 - p)^N`. Calling
:math:`p_\alpha` the value that :math:`p_{\min}` falls below in a fraction
:math:`\alpha` of the simulations, the effective number of trials at false alarm
probability :math:`\alpha` is

.. math::

    N_{\rm eff}(\alpha) = \frac{\ln(1 - \alpha)}{\ln(1 - p_\alpha)}.

The simulations use observations of :math:`T = 1000` s with 5000 events of
Poisson noise, and the uncertainties come from bootstrap resampling of the
simulations. They are run by ``notebooks/trials_calibration.py``, for example::

    $ python notebooks/trials_calibration.py qffa --nreal 3000 --outdir calib
    $ python notebooks/trials_calibration.py plot --outdir calib

The summary tables used on this page are in ``docs/images/trials_calibration``.

For every configuration, HENDRICS uses the largest estimate at 10% and 1% false
alarm probability, rounded up to 0.1, and forced not to decrease with the
number of harmonics or the oversampling. Between tabulated values it uses the
next larger one. All these choices overestimate the number of trials, which
makes the significances conservative.

.. figure:: ../images/trials_calibration/trials_calibration.png
    :width: 100%

    Independent trials measured on pure noise at 1% false alarm probability.
    Left: ``HENzsearch --fast``, per resolution element, with the tabulated
    values as horizontal ticks (frequency only) and crosses (frequency and
    frequency derivative). Right: ``HENaccelsearch``, per frequency bin per z
    row, with the tabulated values as black ticks.

.. _fast-folding-search:

The fast folding search (``HENzsearch --fast``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A normal search calculates the phase of each photon again for each trial frequency and
derivative. The fast one does it only once in a while. It cuts the observation in many short
parts, and it calculates a pulse profile for each of them. If the frequency changes a bit, the
profile inside each part stays almost the same, but the profiles move with respect to each
other: a different frequency gives a shift that increases linearly with time, and a different
derivative gives a quadratic shift. So, to try new values, it is enough to shift the profiles
and add them together:

.. figure:: ../images/fast_zsearch.jpeg
    :width: 60%

    Each row is the pulse profile of a part of the observation. With the right shifts
    the pulses are aligned, and the total profile, at the top, has a higher peak.

This only works if the trial values are close to the initial ones. If not, the pulse also
moves inside each part, and we lose signal. HENDRICS decides automatically when to calculate the
profiles again, and which derivatives to try. You can move the center of the derivatives with
``--mean-fdot``. With a larger ``--npfact`` (the default is 2), each calculation of the
profiles is used for more frequencies and derivatives, farther from the initial ones.

The naive number of trials is the number of grid points divided by
``--oversample`` for each searched axis. The resolution elements are
:math:`1/T` in frequency and :math:`4/T^2` in frequency derivative (the latter
gives the same phase error at the edges of the observation as :math:`1/T` in
frequency, with phases measured from its middle). The calibrated number of
trials is the naive one times:

.. list-table:: Trials per resolution element, frequency only
    :header-rows: 1

    * - Harmonics
      - ``--oversample`` 1
      - 2
      - 4
      - 8
    * - 1
      - 1.1
      - 1.9
      - 3.0
      - 3.1
    * - 2
      - 1.1
      - 2.1
      - 4.7
      - 8.0
    * - 4
      - 1.1
      - 2.1
      - 5.0
      - 8.0

.. list-table:: Trials per resolution element, frequency and frequency derivative
    :header-rows: 1

    * - Harmonics
      - ``--oversample`` 1
      - 2
      - 4
    * - 1
      - 0.8
      - 3.7
      - 6.1
    * - 2
      - 0.9
      - 3.7
      - 11.0
    * - 4
      - 1.0
      - 4.3
      - 13.9

Grids beyond the table use its largest value, with a warning: their
significances may be overestimated. On the same grids, the slow folding search
(``HENzsearch`` without ``--fast``) gives the same numbers within the
uncertainties (``summary_folding.ecsv``).

The tables were measured on bands of 0.25 Hz (frequency only) and 0.05 Hz (with
the frequency derivative), with 32 phase bins and 3000 simulations each. Wider
bands (1 and 4 Hz) and 128 phase bins give the same numbers within the
uncertainties, or smaller ones. A run of 20000 simulations of the
:math:`Z^2_2` search with ``--oversample 4`` gives 3.4, 3.7 and 2.9 trials per
resolution element at 10%, 1% and 0.1% false alarm probability, below the
tabulated 4.7: the calibration holds in the tail.

Why oversample, then? Because a signal between two grid points loses power.
The figure below shows the power recovered by the search relative to the power
at the exact frequency, for a :math:`Z^2_2` signal: 80% without oversampling,
95% with ``--oversample 2``, and all of it from ``--oversample 4``. The price is
in trials; the default of ``2 * N`` points per resolution element for
:math:`Z^2_N` is a compromise between the two.

.. figure:: ../images/trials_calibration/sensitivity_vs_oversample.png
    :width: 50%

    Power recovered by the search, relative to the power at the true frequency,
    averaged over signal frequencies. The horizontal lines are the accelerated
    search, with and without interbinning.

The fast folding algorithm (``HENzsearch --ffa``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fast folding algorithm (FFA) searches a range of trial periods by folding
the binned light curve once, then combining partial sums of neighbouring
periods instead of folding from scratch for each one. Each trial period is
scored with :math:`Z^2_n`. The FFA is much faster than a direct search, but
its peak is not exactly at the true period, and the error grows with the
number of cycles in the data.

The cause is the bookkeeping. The algorithm moves the partial sums by whole
bins only. A trial row labelled :math:`b + x` bins, where :math:`b` is the
whole-bin part of the period and :math:`x` the fractional part (between 0
and 1), is therefore best matched by a signal that is longer by about
:math:`x^2 / b` bins. The FFA adds that amount to the label of each row. This
correction is empirical: it was measured on noise-free sinusoids sampled on
exact bins, and it was not derived from the algorithm.

The correction removes most of the error, but not all of it. For 16 bins per
period and a period with :math:`x = 0.5`, the peak was 9.2/:math:`T` away from
the true frequency over :math:`10^4` cycles (a 1000 s observation of a 0.1 s
period; :math:`T` is the length of the data), and 0.29/:math:`T` away with the
correction. Over :math:`10^5` cycles
with :math:`x = 0.53`, the error went from about 90/:math:`T` to about
3/:math:`T`. The leftover error is about 3% of the uncorrected one. With 32,
64 or 128 bins per period, the uncorrected error at :math:`10^5` cycles is
already below 0.25/:math:`T`, and the correction reduces it to about
0.01/:math:`T`. For long observations with only 16 bins per period, use the
FFA only to find candidates, and confirm the frequency with the standard
search on a fine grid.

The accelerated search (``HENaccelsearch``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Stingray searches :math:`n_{\rm freq}` Fourier bins for each of :math:`n_z`
values of :math:`z`, the drift in Fourier bins over the observation. These
values go from ``-zmax`` to ``zmax`` in steps of ``delta_z``, and include zero and
both ends (e.g. 21 values for ``zmax`` 10 and ``delta_z`` 1). HENDRICS gets them
from the same function that the search uses, ``stingray.pulse.accelsearch.zvalues``.
The calibrated number of trials is :math:`n_{\rm freq} \times n_z \times c`,
with :math:`c` from:

.. list-table:: Trials per frequency bin per z row
    :header-rows: 1

    * - Search
      - Without ``--interbin``
      - With ``--interbin``
    * - No z search (``zmax`` 0)
      - 1.0
      - 2.1
    * - ``delta_z`` 1
      - 0.9
      - 1.1
    * - ``delta_z`` 0.5
      - 0.7
      - 0.9

Steps between 0.5 and 1 are interpolated linearly, finer steps use the 0.5
value, and coarser steps count the rows as independent. For the default search
(``zmax`` 100, ``delta_z`` 1) this is 181 trials per frequency bin, which raises
the detection threshold by about 10 in Leahy power compared with the old count
of one trial per frequency bin. The numbers were measured with 10000
simulations, with ``zmax`` 0, 10 and 100. The simulations use Stingray 3.0, which corrects the search for
positive accelerations; before, the numbers were slightly higher, so the table is still safe.

Many detectors only measure times that are multiples of a time resolution, written in the event file.
Then, the time bins of the light curve must contain a whole number of these multiples. Otherwise some
bins contain, for example, two of them and others only one, at regular intervals, and this looks like a
pulsation. So, ``HENaccelsearch`` uses a multiple of the time resolution as bin time, and starts the bins
halfway between two possible arrival times. It cannot look for frequencies higher than one half of the
inverse of the bin time: if you ask for them, it reduces the maximum frequency, with a warning.

``HENaccelsearch`` delegates the search to Stingray, which only returns the
candidates above a power threshold computed with :math:`n_{\rm freq}` trials.
HENDRICS asks instead for the threshold corresponding to the requested false
alarm probability with the calibrated number of trials (lowered, if needed, so
that it also catches the in-between bins of interbinning, see below), and then
keeps the candidates with ``p_ntrial_adj`` below the false alarm probability.
With a known ephemeris it asks for the threshold of a single trial, and keeps the
candidates by their corrected probability.

``--pad-to-double`` was not simulated: its significances are only approximate.

Interbinning
~~~~~~~~~~~~

Interbinning (``--interbin``) recovers part of the power lost between Fourier
bins by adding a bin between each pair,

.. math::

    A_{k+1/2} = \frac{\pi}{4} \left(A_{k+1} - A_k\right).

The regular bins keep the usual noise distribution of Leahy powers, a
:math:`\chi^2` with two degrees of freedom: :math:`p_1 = e^{-P/2}`. The
in-between bins do not. They are the difference of two neighbouring bins, which
after the acceleration correction are correlated. Their noise is still
exponential, but stretched by

.. math::

    s(z) = \frac{\pi^2}{8}\left(1 - {\rm Re}\,\rho_1(z)\right),
    \qquad
    \rho_1(z) = \frac{\sum_q w_{q+1} w_q^*}{\sum_q |w_q|^2},

where :math:`w` is the response used by Stingray to correct for the drift
:math:`z`, and :math:`\rho_1` the correlation between neighbouring bins that it
introduces. The single-trial probability of an in-between bin is
:math:`p_1 = e^{-P/(2 s)}`. For a plain Fourier search (:math:`z = 0`) the bins
are independent and :math:`s = \pi^2/8 \approx 1.23`: without this correction,
a noise power :math:`P` in an in-between bin looked as significant as a power
:math:`1.23\,P` really is.
With the drift correction, :math:`s` is at most 4% larger than this.

HENDRICS recognizes in-between bins from their frequency (Stingray reports
:math:`r/T`, so :math:`r` is a half integer), and computes :math:`s(z)` from
Stingray's responses (``hendrics.known_ephemeris.interbin_stretch``). The tests
check, on simulated white noise passed through Stingray's own convolution and
interbinning, that the resulting probabilities are uniformly distributed for
:math:`z` = 0, 0.25, 0.5, 1, 5, 10 and 100.

.. figure:: ../images/trials_calibration/interbin_stretch.png
    :width: 50%

    Stretch of the noise distribution of the in-between bins as a function of
    z. ``HENaccelsearch`` uses integer z values with the default ``--delta-z``.

.. _pulsed-amplitude-limits:

Pulsed amplitude and its limits
-------------------------------

If the brightness changes as :math:`1 + a \sin\phi`, the *pulsed amplitude* is :math:`a`. Without noise,
the power of :math:`N_{\rm ph}` photons would be :math:`P_s = N_{\rm ph} a^2 / 2`. But noise is always
there, and it changes the power in two ways: it adds something (on average, :math:`2N` for
:math:`Z^2_N`), and it makes the result different each time. If we know :math:`P_s`, the probability of
each measured power :math:`P` is known: it is a *noncentral* :math:`\chi^2` distribution with
:math:`2N` degrees of freedom (`Groth 1975
<https://ui.adsabs.harvard.edu/abs/1975ApJS...29..285G>`__, `Vaughan et al. 1994
<https://ui.adsabs.harvard.edu/abs/1994ApJ...435..362V>`__). If you compare the numbers with Groth (1975),
multiply his powers by 2: his noise has an average power of 1, ours of 2.

We have the opposite problem: we know :math:`P`, and we want :math:`P_s`. So, we try many values of
:math:`P_s`, and we keep the ones for which our :math:`P` is not too strange. The table of candidates
(the file ending with ``_best_cands.csv``) contains, in percent:

``pulse_amp``
    The best value: noise is equally likely to give a power higher or lower than the measured one.
``pulse_amp_low_1sigma``, ``pulse_amp_high_1sigma``
    The interval that contains the true value 68.3% of the times. It is *two-sided*: the true
    value is lower than the interval 15.9% of the times, and higher 15.9% of the times.
    ``pulse_amp_err`` is half of its width.
``pulse_amp_low_3sigma``, ``pulse_amp_high_3sigma``
    The same, but for 99.73% of the times.
``pulse_amp_ul_3sigma``
    If there is no detection, only the upper limit is given. It is *one-sided*: the true value is higher
    than the limit only 0.135% of the times. It is calculated as the upper end of the 3-sigma interval.

These amplitudes are a fraction of *all* the photons, so they are lower if there is more background. To
compare different observations, it is often better to use photons per second, that do not depend on the
background. ``HENzsearch --fast`` and ``HENplot`` print this value too. To calculate it from the numbers in
the table, use ``pulse_amp / 100 * ncounts / exposure``, where ``ncounts`` is the number of photons and
``exposure`` is the total length of the good time intervals, in seconds. It is not corrected for dead time.
It is not available for light curves, for searches with ``--weight-on``, or made with HENDRICS 8 or older.

Detections are also one-sided: only powers that are too *high* for noise are interesting, and not the
ones that are too low.

The number of degrees of freedom is ``nbin - 1`` for epoch folding. With ``--segment-size``, the power is the
average of :math:`M` segments. Then we use the sum of the powers, that has :math:`M` times as many degrees
of freedom.

With a light curve instead of an event list, :math:`N_{\rm ph}` is the sum of the counts in all the time
bins. If the light curve has its own error bars :math:`\sigma_i`, for example because the background was
subtracted or the counts :math:`c_i` were divided by the time, the noise is not the one of photon counts.
Then, the power is calculated using the error bars, and
:math:`N_{\rm ph} = \left(\sum_i c_i\right)^2 / \sum_i \sigma_i^2`: the number of photons that would have the
same relative noise. If the background was subtracted, the pulsed amplitude is relative to the source
alone. The time bins also smooth the pulsation, so use bins much shorter than the period.

We tested the intervals with 1500 simulated powers for each case. The 1-sigma interval should contain
the true value 68.3% of the times. Before version 9.0, HENDRICS calculated the interval around the measured
power, without considering that noise adds to it. This is almost right with one harmonic, and very wrong
with many:

.. list-table:: How often the 1-sigma interval contains the true value
    :header-rows: 1

    * - Harmonics
      - :math:`P_s`
      - Before 9.0
      - Now
    * - 1
      - 40
      - 68%
      - 69%
    * - 2
      - 40
      - 66%
      - 68%
    * - 4
      - 40
      - 45%
      - 68%
    * - 10
      - 40
      - 1%
      - 67%
    * - 10
      - 100
      - 19%
      - 68%

There are two things that these limits do not consider:

- a candidate is the highest of many peaks, and part of its height can be luck. The amplitude of a
  candidate just above the detection level is probably a bit too high;
- some signal is lost if the pulsation is between two points of the search grid, or if the detector has
  dead time. The true amplitude can then be higher.

.. _targeted-search-significance:

Targeted searches
-----------------

With a known ephemeris (see :ref:`targeted-searches-tutorial`), each candidate
is charged a number of trials that grows with its distance from the prediction.
The cells of the search are ranked, before looking at the data, by that
distance. The charge of a candidate, ``ntrial_eff``, is the calibrated number
of trials of the blind search times the fraction of the grid that is at least as
close to the prediction, with a floor ``ntrial_min`` covering the uncertainty
region of the ephemeris (three standard deviations), and never more than the
blind search. Its probability is ``p_value``. This is possible because the order of the
cells is decided in advance: "I would accept a peak in any of the first :math:`k` cells" is a
test with :math:`k` trials, whatever the data are.

Only the frequency enters that distance. An ephemeris predicts a *secular*
fdot, the average over the years since its reference epoch; the fdot measured
inside one observation is set by torque noise, accretion or an unmodelled orbit,
and is practically never equal to it. The cells at least as close to the prior
as a candidate therefore form a strip of frequencies spanning every fdot of the
grid, not a disc around the predicted solution, and the fraction of the grid
reduces to :math:`2|\Delta\nu| / (\Delta\nu_{\rm step} n_\nu)` -- the same
expression as a frequency-only search, evaluated on the frequency axis alone.
Right on the predicted frequency that expression vanishes, but the set does
not: every fdot of the grid is then equally close, and the smallest set there
is one whole frequency cell, :math:`1 / n_\nu` of the grid. Charging less
would hand a whole column of cells the price of one.
A targeted search of an fdot grid thus saves trials in frequency and pays the
fdot axis in full, which costs roughly a factor :math:`n_{\dot\nu}` in trials
against a search that trusted the predicted fdot. ``--local-fdot-err`` declares
that the local fdot *is* predicted, and restores the disc.

Picking the best candidate
~~~~~~~~~~~~~~~~~~~~~~~~~~

``p_value`` is honest for a candidate chosen before looking at the data. But
the reported candidate is the *most significant* one after the correction, and
that choice has a price. Think of the false alarm probability :math:`\alpha` as
a budget: a cell charged :math:`n` trials uses up about :math:`\alpha / n` of
it, and the chance that any cell gives a false alarm is at most the sum over
all cells. For a blind search, :math:`N` cells charged :math:`N` trials each use
exactly :math:`\alpha`. Ranking the cells charges the :math:`r`-th closest cell
about :math:`r` trials, and the sum becomes
:math:`\alpha \sum_r 1/r \approx \alpha \left(1 + \ln(N / n_{\min})\right)`,
where the first :math:`n_{\min}` cells, inside the floor, contribute
:math:`\alpha` together.

``p_value_best`` pays for this, charging
:math:`\min\left(k \times {\tt ntrial\_eff},\ N\right)` trials with
:math:`k = 1 + \ln(N / n_{\min})`. :math:`k` is about 10 for a typical search
and no uncertainty on the ephemeris, and 1 when the uncertainty region covers
the whole search. ``HENzsearch`` uses ``p_value_best`` to decide whether the
candidate is detected, and ``HENaccelsearch`` sorts its candidates by it.

The table below shows the rate of false alarms measured on 10000 simulations of
pure noise, relative to the nominal false alarm probability (1 is exact, less
is conservative), with the calibrated number of trials of each tool:
2 harmonics, ``--oversample 4`` and a frequency derivative search for
``HENzsearch --fast`` (5632 trials), ``zmax`` 10 for ``HENaccelsearch`` (18900
trials).

.. list-table:: False alarms relative to nominal, at 10%, 1% and 0.1%
    :header-rows: 1

    * - Tool
      - Floor ``ntrial_min``
      - ``p_value``
      - ``p_value_best``
      - Blind search
    * - ``HENzsearch --fast``
      - 1
      - 3.1, 4.6, 5.9
      - 0.97, 1.16, 1.3
      - 0.79, 0.85, 1.2
    * - ``HENzsearch --fast``
      - 100
      - 2.6, 3.9, 4.7
      - 1.06, 1.22, 1.7
      - 0.79, 0.85, 1.2
    * - ``HENaccelsearch``
      - 1
      - 3.9, 5.2, 6.6
      - 1.03, 1.28, 1.0
      - 0.79, 0.92, 0.5
    * - ``HENaccelsearch``
      - 100
      - 3.4, 4.5, 5.4
      - 1.12, 1.42, 1.0
      - 0.79, 0.92, 0.5

The figures at 0.1% rest on about ten events each, and are uncertain by
:math:`\pm 0.4`.

A floor of 10 would give exactly the same numbers as a floor of 1. With no
prior on the fdot, the smallest charge available anywhere is a whole frequency
cell across the fdot axis: 22 trials on the ``HENzsearch`` grid above, 19 on
the ``HENaccelsearch`` one. A floor only bites once it exceeds that.

``p_value_best`` removes most of the excess, but not all of it: both tools
still give false alarms up to about 1.2 times too often at 10%, and 1.2-1.4
times at 1%. The reason is the promise that a candidate never costs more than
in a blind search. Most cells of the grid are far enough from the prediction
that
:math:`k \times {\tt ntrial\_eff}` would exceed :math:`N`, so they are charged
exactly :math:`N`: together, they use up almost the whole budget, as a blind
search would. The cells near the prediction, charged less, add their share on
top. For the ``HENaccelsearch`` grid above, the sum of the charges allows up to
1.6 times the nominal rate of false alarms for independent cells (1.7 with a
floor of 100). Splitting the budget in advance between the cells near the
prediction and a blind search would remove this, at the price of charging
distant candidates several times more than a blind search. We chose to keep the
promise and document the residual excess.

.. figure:: ../images/trials_calibration/targeted_false_alarms.png
    :width: 100%

    False alarm rate of the targeted searches relative to nominal, at 10%
    (left) and 1% (right) false alarm probability, as a function of the floor
    on the trials, with and without the price of picking the best candidate.

H test in the phaseogram
------------------------

The window of ``HENphaseogram`` shows the H test of the pulse profile (de Jager et al.
1989), and the probability :math:`p` that noise alone gives a value at least as high,

.. math::

    p = e^{-0.4 H}

(`de Jager & Büsching 2010 <https://ui.adsabs.harvard.edu/abs/2010A%26A...517L...9D>`__).
This is the probability for *one* trial. If you found the pulsation by trying many
frequencies, multiply it by the number of independent frequencies that you tried.

We verified this formula with 60000 to 365000 simulated profiles for each number of
bins, with 100 photons per bin and no pulsation, for :math:`H` up to 15. With 32 bins
or more, the real probability is within about 10% of the formula. With fewer bins, it
is lower: at :math:`H=10`, it is 0.93 times the formula with 16 bins, and 0.6 times
with 8 bins. In these cases, the pulsation is a bit more significant than the window says.
