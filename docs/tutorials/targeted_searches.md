---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(targeted-searches-tutorial)=
# Searches around a known solution

Sometimes we already know the frequency of a pulsar from other observations, and we want to know if the
pulsation is also there in a new one. In this case a normal search is too strict. If we try thousands of
frequencies, noise has thousands of chances to produce a high peak. But we are only interested in those
close to the frequency that we expect.

You should read {ref}`pulsation-searches-tutorial` before. To follow this page on your computer, download
{download}`simulate_observation.py`, or the whole page as a
{nb-download}`notebook <targeted_searches.ipynb>`.

```{code-cell} ipython3
!python simulate_observation.py
!HENreadevents 002A.evt 002B.evt
!HENjoinevents 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 --ignore-instr -o 002_ev.h5
```

## The known solution

A solution (or *ephemeris*) contains the frequency at a given time, called reference epoch, and how
quickly it changes. Let us imagine that, about one month before our observation (MJD 59800), another
satellite measured a frequency of 9.898 Hz, that was increasing by 10⁻⁹ Hz every second.

Our observation starts at MJD 59826.63, so 26.63 days later. The frequency that we expect is

$$
9.898\ \mathrm{Hz} + 10^{-9}\ \mathrm{Hz/s} \times (26.63 \times 86400\ \mathrm{s}) = 9.9003\ \mathrm{Hz}
$$

You do not need to calculate it, because HENDRICS does.

## Search with and without the solution

To make the example more interesting, we only use the photons above 12 keV. They are few, so the pulsation is
weak. First, a normal search:

```{code-cell} ipython3
!HENzsearch 002_ev.h5 -f 9.85 -F 9.95 -N 1 --fast --emin 12 --emax 30
```

Then the same search, with the known solution:

```{code-cell} ipython3
!HENzsearch 002_ev.h5 -f 9.85 -F 9.95 -N 1 --fast --emin 12 --emax 30 --known-freq 9.898 --known-fdot 1e-9 --known-pepoch 59800
```

The best candidate is the same, with the same power. But now it is less probable that it comes from noise,
because it is close to the expected frequency. The new columns are:

- `f_offset`: the distance from the expected frequency, in Hz;
- `ntrial_eff`: the number of attempts (*trials*) that this candidate has to pay for. It is small if the
  candidate is close to the expected frequency, and it increases with the distance. It is never
  larger than in a normal search;
- `p_value`: the probability that noise produces this candidate, with that number of trials;
- `p_value_best`: as above, but it also takes into account that we chose the best candidate of the search.
  **This is the number to use**. Compare it with the `p_ntrial_adj` of the normal search.

So the best candidate is not always the one with the highest power. A lower peak at the expected
frequency can be more significant than a higher one that is far from it.

`HENaccelsearch` accepts the same options. In that case, choose a small range of frequencies around the
expected one with `--fmin` and `--fmax`: over a wide range, it can ignore the weak candidates.

If you have the solution in a parameter file, of the type used by TEMPO2 and PINT, you can use it directly:

    $ HENzsearch 002_ev.h5 -f 9.85 -F 9.95 -N 1 --fast --known-par pulsar.par

HENDRICS reads the frequency and its derivatives (`F0`, `F1`, `F2`), their errors, and the reference
epoch (`PEPOCH`).

## If you know the errors

If you know the errors on the solution, use `--known-freq-err` and `--known-fdot-err`. HENDRICS
calculates the error on the expected frequency at the time of the observation, and all the candidates inside
three times that error have the same number of trials:

    $ HENzsearch 002_ev.h5 -f 9.85 -F 9.95 -N 1 --fast \
        --known-freq 9.898 --known-fdot 1e-9 --known-pepoch 59800 \
        --known-freq-err 1e-5 --known-fdot-err 1e-11

It is better to use large errors than small ones. The rotation of real pulsars is not perfectly regular, so
the true error after months or years is often much larger than the one in the articles. If the error is too
large, you lose a bit of significance. If it is too small, noise close to the expected frequency can look
like a detection.

## The frequency derivative

HENDRICS uses the known derivative to calculate the *frequency* that we expect, but it does not expect to
measure the same derivative in the new observation. The known one is an average over months or years. During
a few hours, a neutron star that receives matter from another star can accelerate much more than that. In our
example, the derivative inside the observation is 100 times larger than the average. So all the
derivatives have the same number of trials.

In a few cases, you can expect the same derivative: for example, a pulsar that is alone, very regular, and was
measured recently. Then you can say how precise it is with `--local-fdot-err`, and you have to pay for fewer
trials.

## Caveats

- **Choose the solution before looking at the data.** If you see a peak and then use its frequency as the
  "known" one, the probabilities are wrong.
- **The solution does not need to be perfect.** If it is a bit wrong, the pulsation is farther from the
  expected frequency, and it has to pay for more trials. You lose significance, but the result is not
  wrong. This includes *glitches*, sudden changes of the frequency between the two observations.
- **Do not use** `--local-fdot-err` if there could be a glitch, or if the neutron star receives matter from
  another star.

{ref}`targeted-search-significance` explains how the trials are counted, with the simulations that we used
to test them.

```{code-cell} ipython3
:tags: [remove-cell]

# Compare the results with the true values (this cell is not shown in the documentation)
import simulate_observation as truth
from astropy.table import Table

best = Table.read("002_Z21_12-30keV_9.85-9.95Hz_fast.h5_best_cands.csv")[0]
elapsed = (best["mjd"] - 59800) * 86400
expected = 9.898 + 1e-9 * elapsed
assert abs(best["f"] - expected - best["f_offset"]) < 1e-6
in_observation = (best["mjd"] - 55197.00076601852) * 86400 - truth.START
true_frequency = truth.PULSE_FREQUENCY + truth.PULSE_FDOT * in_observation
assert abs(best["f"] - true_frequency) < 1 / truth.GTI[-1][1]
assert best["p_value"] <= best["p_value_best"] < 0.1 * best["p_ntrial_adj"]
assert best["p_value_best"] < 1e-5
```
