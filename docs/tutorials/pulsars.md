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

(pulsation-searches-tutorial)=
# Pulsation searches

Many neutron stars send us a pulse at each rotation. In this tutorial we look for pulsations in a
simulated observation, we measure their frequency, and we look at the shape of the pulse.

If you never used HENDRICS, start from {ref}`quicklook-tutorial`. To follow this page on your
computer, download {download}`simulate_observation.py`, or the whole page as a
{nb-download}`notebook <pulsars.ipynb>`.

```{code-cell} ipython3
!python simulate_observation.py
!HENreadevents 002A.evt 002B.evt
!HENjoinevents 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 --ignore-instr -o 002_ev.h5
```

We put the photons of the two detectors together with `HENjoinevents`, because for pulsations we want
as many photons as possible. The option `--ignore-instr` confirms that we want to join files from different
detectors.

With real data, the arrival times must be corrected for the motion of the Earth and of the satellite
*before* reading the events, for example with `barycorr`. If not, the frequency that we measure is
wrong, and the pulsation can even disappear.

## Which search?

| If you...                                                         | use                                  |
| ----------------------------------------------------------------- | ------------------------------------ |
| know about where the frequency is, and want to measure it         | `HENzsearch --fast`                  |
| do not know the frequency at all                                  | `HENaccelsearch` first (experimental) |
| have a solution from other observations                           | a {ref}`targeted search <targeted-searches-tutorial>` |
| look for slow pulsars, with periods of many seconds               | `HENzsearch --ffa`                   |
| need to give different {ref}`weights <weights-and-errors>` to the photons | `HENzsearch --weight-on`, without `--fast` |
| think that the pulsation is only there for a part of the time     | `HENzsearch --transient`             |

`HENefsearch` works as `HENzsearch`, but with another statistic, the epoch folding.

## A wide search

`HENaccelsearch` does an accelerated search, as in [Ransom et al.
(2002)](https://ui.adsabs.harvard.edu/abs/2002AJ....124.1788R/abstract). It calculates a single Fourier
transform of the observation, and looks for peaks that move at a constant speed during it.
It is the quickest way to search many frequencies:

```{code-cell} ipython3
!HENaccelsearch 002_ev.h5 --fmin 5 --fmax 15
```

All the candidates are in the file `002_accelsearch.csv`. We load it in Python, and put the highest powers
at the top:

```{code-cell} ipython3
from astropy.table import Table

candidates = Table.read("002_accelsearch.csv")
candidates.sort("power", reverse=True)
candidates["frequency", "fdot", "power", "p_ntrial_adj"][:4]
```

- `frequency` is in Hz, at the start of the observation;
- `fdot` is the **frequency derivative**: how much the frequency changes in one second, in Hz/s;
- `power` says how strong the pulsation is;
- `p_ntrial_adj` is the probability that noise alone produces a peak like this one, *anywhere* in the
  search. The smaller, the better.

There are many candidates close to 9.9 Hz: they are all the same pulsation. The method is experimental,
so always check its candidates with the next one.

## A precise search

`HENzsearch` measures the strength of the pulsation with the $Z^2_N$ statistic ([Buccheri et al.
1983](https://ui.adsabs.harvard.edu/abs/1983A%26A...128..245B/abstract)). It adds the power of the pulsation to
that of its first *N* harmonics, that are its multiples: 2 times the frequency, 3 times, and so on. Use
`-N 1` if you expect a smooth pulse, similar to a sine, and more if it is narrow.

Let us search between 9.85 and 9.95 Hz:

```{code-cell} ipython3
!HENzsearch 002_ev.h5 -f 9.85 -F 9.95 -N 1 --fast
```

The option `--fast` is almost always a good idea. The search is much faster, and it also tries many
frequency derivatives. {ref}`fast-folding-search` explains how it works. The first candidate is the best one. Its frequency
refers to the middle of the observation, at the time in the column `mjd`. The last two columns
are the amplitude of the pulsation, in percent of the average brightness and in photons per second, with its
1-sigma errors. If there is no detection, they are upper limits at 3 sigma. {ref}`pulsed-amplitude-limits` explains how they are calculated.

`HENplot` shows more:

```{code-cell} ipython3
from IPython.display import Image

!HENplot 002_Z21_9.85-9.95Hz_fast.h5 --figname search.png
Image("search.png")
```

At the top there is the **pulse profile**: how the brightness changes during a rotation. We
plot two rotations to see it better. At the bottom, the colors show the power for each frequency and
derivative. The lines are the 90% confidence limits, i.e. the errors on the best values.

The table of candidates (`..._best_cands.csv`) also contains the errors of each candidate, at 68% confidence. For
the frequency, they are `f_err_n` (negative) and `f_err_p` (positive). For the derivative, `fdot_err_n` and
`fdot_err_p`. They tell how far you can go from the candidate before the power drops too much. An error is `nan`
(not defined) in two cases:

- the candidate is on the side of a higher peak, and is not separate from it: all its errors are `nan`;
- the peak continues outside the range of the search: only the error on that side is `nan`. Repeat the search with
  a wider range.

If there is a detection, `HENplot` also writes the best candidate in a parameter file (`..._best_cand.par`), in the
format of TEMPO2 and PINT. Other programs can use it, for example to calculate the phase of each photon.
If you corrected the times for the orbit with `--deorbit-par`, the new file also contains the orbit.

Do not forget the frequency derivative! In this observation the frequency changes by less than one part
in 10000. But if we ignore it, the pulses are not aligned any more, and we lose a large part of the signal:

```{code-cell} ipython3
!HENzsearch 002_ev.h5 -f 9.89 -F 9.91 -N 1
```

```{code-cell} ipython3
from hendrics.io import load_folding

print("With the derivative:   ", Table.read("002_Z21_9.85-9.95Hz_fast.h5_best_cands.csv")["power"][0])
print("Without the derivative:", load_folding("002_Z21_9.89-9.91Hz.h5").stat.max().round(2))
```

Without `--fast`, `HENzsearch` calculates the phase of each photon for each trial frequency. It is slower, and
it only tries the derivatives if you use `--fdotmin` and `--fdotmax`.

## Is it real?

Two numbers in the table of candidates (`..._best_cands.csv`) help to decide:

- `p_1trial` is the probability that noise gives such a high power in a *single* attempt;
- `p_ntrial_adj` takes into account that we made many attempts. This is the one to use.

If `p_ntrial_adj` is not much smaller than 1%, be careful. {ref}`search-significance` explains how it is
calculated. It assumes that, without pulsations, the source is constant. If instead it is very variable,
the real probability can be larger: you can measure it with simulations, as in
{ref}`data-simulation-tutorial`.

## The phaseogram

A **phaseogram** shows how the pulse arrives during the observation. The horizontal axis is the
phase (the fraction of a rotation), and the vertical axis is time. If the frequency and the derivative are
right, the pulses make a vertical band. If the frequency is wrong the band is inclined, and if the derivative is
wrong it is curved.

`HENplot` prints the command to make it, with the values of the best candidate:

```{code-cell} ipython3
!HENphaseogram 002_ev.h5 -f 9.900422 --fdot 8.94e-8 --pepoch 59826.677803 -n 32 --ntimes 16 --norm meansub --plot-only
Image("002_9.9004220000Hz.png")
```

Here the band is vertical, so the solution is good. The empty part in the middle is the gap in the
observation. Without `--plot-only`, the command opens a window where you can move the sliders to improve the solution:
the frequency (F0), the first derivative (F1), and the second (F2). The button *Recalculate* updates the
figure, and *TOA* calculates the times of arrival of the pulses, to use with programs such as TEMPO2 and
PINT. [This video](https://www.youtube.com/watch?v=irm_S5rlqL8) shows how it works.

## The pulse at different energies

`HENfold` uses the solution to calculate the pulse profile, and how it changes with energy:

```{code-cell} ipython3
!HENfold 002_ev.h5 -f 9.900422 --fdot 8.94e-8 --pepoch 59826.677803 -n 32
Image("002.png")
```

The panel at the top right shows the **pulsed fraction**, the difference between the maximum and the minimum of
the profile, divided by the maximum, at each energy and in percent. For a smooth pulse like this one, it is
about twice the amplitude measured by `HENzsearch`. There are other definitions of the pulsed fraction, so
always say which one you use. When the photons are few, the noise makes the maximum higher and the
minimum lower, and the pulsed fraction seems larger than it is.

```{code-cell} ipython3
:tags: [remove-cell]

# Compare the results with the true values (this cell is not shown in the documentation)
import numpy as np
import simulate_observation as truth

DAY = 86400
start_mjd = 55197.00076601852 + truth.START / DAY
length = truth.GTI[-1][1]

first = candidates[0]
assert abs(first["frequency"] - truth.PULSE_FREQUENCY) < 1.5 / length
assert abs(first["fdot"] - truth.PULSE_FDOT) < 4 / length**2
assert first["p_ntrial_adj"] < 1e-20

best = Table.read("002_Z21_9.85-9.95Hz_fast.h5_best_cands.csv")[0]
elapsed = (best["mjd"] - start_mjd) * DAY
true_frequency = truth.PULSE_FREQUENCY + truth.PULSE_FDOT * elapsed
assert abs(best["f"] - true_frequency) < 0.5 / length
assert abs(best["fdot"] - truth.PULSE_FDOT) < 3e-8
# The dead time, and the steps of the grid, make the pulsation a bit weaker
assert 0.75 < best["pulse_amp"] / 100 / truth.PULSE_AMPLITUDE < 1.05
assert best["p_ntrial_adj"] < 1e-20
assert load_folding("002_Z21_9.89-9.91Hz.h5").stat.max() < 0.6 * best["power"]

# (max - min) / max, for a sine with this amplitude
amplitude = best["pulse_amp"] / 100
expected = 100 * 2 * amplitude / (1 + amplitude)
by_energy = Table.read("002.csv")
assert np.all(np.abs(by_energy["pf"] - expected) < 3 * by_energy["pfe"])
```

## What next?

- {ref}`targeted-searches-tutorial`: if you already have a solution from other observations;
- if the neutron star orbits another star, its frequency changes all the time. If you know the orbit,
  `HENdeorbit` corrects the arrival times, or you can use the option `--deorbit-par` of the searches.
  Both need [PINT](https://nanograv-pint.readthedocs.io/);
- `HENphasetag` writes the pulse phase of each photon in the original event file;
- {ref}`commands`: all the commands.
