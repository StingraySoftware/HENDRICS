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

(power-spectra-tutorial)=
# Power spectra and time lags

{ref}`quicklook-tutorial` shows the shortest way to a frequency spectrum. Here we look at the choices
behind it: the normalization, how to deal with dead time, how to average, how to fit a model. Then we
measure if the photons of high energy arrive later than the others.

To follow this page on your computer, download {download}`simulate_observation.py`, or the whole page
as a {nb-download}`notebook <power_spectra.ipynb>`.

```{code-cell} ipython3
!python simulate_observation.py
!HENreadevents 002A.evt 002B.evt
```

## The normalization

With `-k PDS,CPDS`, `HENfspec` calculates the power spectrum of each file, and the cross spectrum of the
two (PDS stands for power density spectrum, CPDS for cross power density spectrum). The option
`--norm` chooses the units:

- `leahy` (the default): the noise of the photons has an average power of 2. It is the best choice
  to understand if a signal is real;
- `frac`: the area below the spectrum is the square of the *fractional r.m.s. amplitude*, that says how
  much the source changes compared to its average brightness. For example, 0.2 means 20%. It is the
  best choice to compare different observations and different sources. `rms` is another name for it;
- `abs`: as above, but in photons per second instead of a fraction of the average.

```{code-cell} ipython3
!HENfspec 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 -b -8 -f 128 -k PDS,CPDS --norm leahy -o 002
!ls *pds.h5
```

There are three files: the power spectra of the detectors A and B, and the cross spectrum.

## Dead time, and the cospectrum

Let us average the nearby frequencies, and plot the power spectrum together with the real part of the
cross spectrum, called **cospectrum**:

```{code-cell} ipython3
!HENrebin 002A_nustar_fpma_0d00390625_128_leahy_pds.h5 002_cpds.h5 -r 0.05
```

```{code-cell} ipython3
import matplotlib.pyplot as plt
from hendrics.io import load_pds

power = load_pds("002A_nustar_fpma_0d00390625_128_leahy_pds_rebin0.05.h5")
cross = load_pds("002_cpds_rebin0.05.h5")

plt.figure(figsize=(6, 3.5))
plt.semilogx(power.freq, power.power, drawstyle="steps-mid", label="Power spectrum")
plt.semilogx(cross.freq, cross.power.real, drawstyle="steps-mid", label="Cospectrum")
plt.axhline(2, color="k", linestyle="--")
plt.axhline(0, color="k", linestyle=":")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power (Leahy)")
plt.legend();
```

At high frequencies the source is not variable, and the power spectrum should be 2 (dashed line).
It is lower, and it changes with frequency, because of dead time (see {ref}`data-simulation-tutorial`).
The noise in the two detectors is independent, so in the cospectrum it averages to 0 (dotted line),
with or without dead time. The variability of the source is the same in both, so it remains.

So, with NuSTAR and with other satellites with two or more identical detectors:

- use the cospectrum to measure the shape and the amount of the variability;
- remember that dead time also makes the variability *weaker*, in both types of spectrum. The effect is
  larger when the source is brighter. [Bachetti et al.
  (2015)](https://ui.adsabs.harvard.edu/abs/2015ApJ...800..109B/abstract) show how to correct it.
  Or, use one of the corrections below.

## Correct for dead time

`HENfspec` can also correct the spectra. The option `--deadtime-correct` chooses the method:

- `fad` compares two identical detectors, to understand how dead time changes the noise. It
  needs a pair of files, but not the value of the dead time. It is the best choice for NuSTAR;
- `model` calculates the noise from the count rate and the dead time. It also works with one
  detector, but you need to know the dead time, in seconds, and it must be constant. In the real NuSTAR
  it is not exactly constant.

```{code-cell} ipython3
!HENfspec 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 -b -8 -f 128 -o 002 --deadtime-correct fad
!HENfspec 002A_nustar_fpma_ev.h5 -b -8 -f 128 -k PDS --deadtime-correct model --deadtime 0.0025
!ls *fad*pds.h5 *dtcorr*pds.h5
```

The names contain `_fad` or `_dtcorr`, so the uncorrected spectra are still there. FAD also creates the power
spectrum of the sum of the two detectors (`total`), that has the strongest signal.

```{code-cell} ipython3
root = "002A_nustar_fpma_0d00390625_128_leahy"

plt.figure(figsize=(6, 3.5))
for label, correction in [("No correction", ""), ("FAD", "_fad"), ("Model", "_dtcorr")]:
    spectrum = load_pds(f"{root}{correction}_pds.h5").rebin_log(0.05)
    plt.loglog(spectrum.freq, spectrum.power, drawstyle="steps-mid", label=label)
plt.axhline(2, color="k", linestyle="--")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power (Leahy)")
plt.legend();
```

Now the noise is 2 at high frequencies, and the variability is stronger. All the other commands, such as
`HENrebin` and `HENmodel`, can use the corrected files.

The corrections do not always work: for example, they do not correct the time lags, and they are only partial if
you select the energy of the photons. Please read {ref}`dead-time` before you use them.

## How to average

There are two ways to reduce the noise of a spectrum:

- **more segments**. If you choose shorter segments with `-f`, there are more of them to average. But the
  lowest frequency is 1 / (length of the segment), so you lose the slow changes;
- **wider frequency bins**, with `HENrebin`. If the option `-r` is an integer, e.g. `-r 4`, it joins 4 bins
  at a time. If it is not, e.g. `-r 0.05`, each bin is 5% wider than the previous one. This is
  usually better for plots with logarithmic axes. But a narrow peak at high frequency, such as a
  pulsation, can disappear.

## Fit a model

In this spectrum there is a broad noise at low frequencies, and a **quasi-periodic oscillation**
(QPO), the peak at about 3 Hz. To measure them, we describe each with a Lorentzian curve, plus a
constant for the noise of the photons. The model is a small Python file, that uses the models of
[Astropy](https://docs.astropy.org/en/stable/modeling/). The numbers are the starting values of the
parameters: they do not need to be precise, but the fit works better if they are not too far.

```{code-cell} ipython3
%%writefile qpo_model.py
from astropy.modeling.models import Const1D, Lorentz1D

broad_noise = Lorentz1D(amplitude=5, x_0=0, fwhm=1)
qpo = Lorentz1D(amplitude=2, x_0=3, fwhm=0.3)
photon_noise = Const1D(amplitude=1.7)
model = broad_noise + qpo + photon_noise
```

`x_0` is the frequency at the center of the peak, and `fwhm` is its width at half of the height.

We only use the frequencies below 9 Hz, where the effect of dead time is almost constant:

```{code-cell} ipython3
from IPython.display import Image

!HENmodel 002A_nustar_fpma_0d00390625_128_leahy_pds_rebin0.05.h5 -m qpo_model.py --frequency-interval 0 9
!HENplot 002A_nustar_fpma_0d00390625_128_leahy_pds_rebin0.05_fit.h5 --xlog --ylog --figname fit.png
Image("fit.png")
```

The black line is the best model. The dashed line shows how high a bin should be to be a detection, if
the noise was 2 at all frequencies. With the other normalizations, `HENplot` converts this line to the units
of the spectrum. It does not draw the line if the file does not contain the right count rate, as in most
of the spectra made by `HENsumfspec` that are not in Leahy units.

The table contains the best values of the parameters and their errors. The numbers at the end of the
names count the components: 0 is the broad noise, 1 is the QPO, 2 is the constant. In the simulation,
the QPO has a frequency of 3 Hz and a width of 0.3 Hz. For each Lorentzian, `Q` is the *quality
factor*, the frequency divided by the width: the higher it is, the more regular the oscillation. The other
numbers are useful to compare different models: {ref}`spectral-fits` explains them.

The same table is in the text file that ends with `_bestfit.ecsv`. You can read it with any program, for
example with Astropy:

```{code-cell} ipython3
from astropy.table import Table

best_fit = Table.read("002A_nustar_fpma_0d00390625_128_leahy_pds_rebin0.05_bestfit.ecsv")
best_fit
```

### Fit a cospectrum

`HENmodel` also accepts cross spectra. It fits their real part, the cospectrum. This time we use the `frac`
normalization, so that `HENmodel` also calculates the fractional r.m.s. amplitude of each Lorentzian:

```{code-cell} ipython3
%%writefile cospectrum_model.py
from astropy.modeling.models import Const1D, Lorentz1D

broad_noise = Lorentz1D(amplitude=0.03, x_0=0, fwhm=1)
broad_noise.x_0.fixed = True
qpo = Lorentz1D(amplitude=0.02, x_0=3, fwhm=0.3)
constant = Const1D(amplitude=0.001)
model = broad_noise + qpo + constant
```

```{code-cell} ipython3
!HENfspec 002A_nustar_fpma_ev.h5 002B_nustar_fpmb_ev.h5 -b -8 -f 128 -k CPDS --norm frac -o frac
!HENrebin frac_cpds.h5 -r 0.03
!HENmodel frac_cpds_rebin0.03.h5 -m cospectrum_model.py
```

With `x_0.fixed = True`, the center of the broad noise remains at 0. Some things to remember:

- in a cospectrum, the constant is close to 0, so start from a small number;
- the imaginary part is ignored. If the variability in one detector (or energy band) arrives later than in
  the other, part of the signal is in the imaginary part, and the cospectrum is lower;
- the fit uses the error bars of the cross spectrum. They are reliable only if you average many segments or
  many frequencies. The cross spectra made with `HENfspec --lombscargle` do not have error bars, and
  `HENmodel` cannot fit them.

(rms-tutorial)=
## How much does the source vary?

The **fractional r.m.s. amplitude** says how much the brightness changes, compared to its average.
`HENrms` measures it between two frequencies: it is the square root of the area between the spectrum and
the noise level. It accepts the files of `HENfspec` with any normalization, before or after `HENrebin`.
Here we measure all the variability between 0.1 and 9 Hz, the region of the QPO from 2 to 4 Hz, and a region
where we see nothing, from 12 to 14 Hz:

```{code-cell} ipython3
!HENrms 002A_nustar_fpma_0d00390625_128_leahy_pds.h5 002_cpds.h5 -f 0.1 9 2 4 12 14 --noise-interval 14 20 -o rms.ecsv
```

The table is also in the file `rms.ecsv`. The power spectrum and the cross spectrum give similar
values.

**The noise level** is important. In a power spectrum, `HENrms` normally uses the theoretical one (2 in the Leahy
normalization), but this is wrong if there is dead time. With `--noise-interval`, it measures the average
power between two frequencies where the source does not vary. With dead time, the noise also changes with
frequency, so this interval should be as close as possible to the signal. The cross spectrum of two
detectors does not have this problem, because its noise level is 0: when you have it, use it. It
only measures the variability that arrives at the same time in both files.

**Detections and upper limits.** The `significance` is the power above the noise, divided by the standard
deviation of the noise. If it is 3 or more (you can change it with `--threshold`), it is a detection. If
not, there are two upper limits, at a confidence level of 95% (`--confidence`):

- `rms_upper_limit` is for variability spread over the interval, such as a QPO;
- `sine_upper_limit` is only for a pulsation with a constant frequency. It is the limit on the number
  `a`, if the brightness is `mean * (1 + a * sin(x))`. It is not calculated for cross spectra.

If the power is much *lower* than the noise level, the noise level is wrong: there is a warning, and no
upper limit.

Some more details:

- if a bin of the spectrum is only partly inside the interval, only that part of its power is used;
- dead time makes the variability weaker, and `HENrms` does not correct for it;
- the average brightness includes the background. If only a part of the photons comes from the source,
  divide the r.m.s. by that part (e.g. by 0.8 if 20% of the photons are background);
- files made with `HENfspec --lombscargle` are not accepted.

```{code-cell} ipython3
:tags: [remove-cell]

# Compare the results with the true values (this cell is not shown in the documentation)
from astropy.table import Table

rms = Table.read("rms.ecsv")
assert list(rms["detected"]) == [True, True, False] * 2
# The amplitude of the simulated signal in these intervals, after the delays that depend on energy,
# the constant part and the dead time, that makes it 12% weaker
for row, true_rms in zip(rms, [0.197, 0.098, 0] * 2):
    if row["detected"]:
        assert abs(row["rms"] - true_rms) < 4 * row["rms_err"]
```

## Time lags between energies

Do the changes of the source reach us at the same time at all energies? To know it, we calculate the
cross spectrum between two energy bands. We take the high energies from one detector and the low
energies from the other: in the same detector, the photons of a band can hide those of the other
because of dead time, and create false lags.

```{code-cell} ipython3
!HENlcurve 002A_nustar_fpma_ev.h5 -b -6 -e 8 20 -o hard_lc.h5
!HENlcurve 002B_nustar_fpmb_ev.h5 -b -6 -e 3 5 -o soft_lc.h5
!HENfspec hard_lc.h5 soft_lc.h5 -k CPDS -f 100 --norm frac -o lag
!HENrebin lag_cpds.h5 -r 0.3
!HENlags lag_cpds_rebin0.3.h5 --noise-interval 6 9
```

`HENlags` writes two files: a simple one with frequency, lag and error (`_lags.qdp`), and a table with
also the phase lags and the **coherence** (`_lags.ecsv`). The table can be read with Astropy, and it also
contains the units and a description of each column.

The coherence tells if the changes in the two light curves are related. It is 1 if one light curve can be
obtained from the other, for example if they are the same but one is late. It is 0 if they have nothing in
common: in this case, the lag has no meaning. There are two types:

- the **raw** coherence is calculated from the data as they are. The noise of the photons is different in
  the two light curves, so it makes the raw coherence small, even if the source changes in the same
  way. It tells if there is enough signal to measure a lag;
- the **intrinsic** coherence is what remains after subtracting the noise. It tells if the *source*
  changes in the same way in the two bands.

If there is only noise, the raw coherence is about 1/*n*, where *n* is the number of averaged powers, or less.
We only trust the lags where it is at least 6 times larger than this:

```{code-cell} ipython3
import numpy as np
from astropy.table import Table

table = Table.read("lag_cpds_rebin0.3_lags.ecsv")
frequency, lag, lag_error = table["frequency"], table["time_lag"], table["time_lag_err"]
raw, intrinsic = table["raw_coherence"], table["intrinsic_coherence"]
low, high = table["intrinsic_coherence_low"], table["intrinsic_coherence_high"]
good = raw > 6 / table["n_averages"]

fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(6, 7), sharex=True)
top.loglog(frequency, raw, "o", color="0.7")
top.loglog(frequency[good], raw[good], "o")
top.loglog(frequency, 6 / table["n_averages"], "k--")
top.set_ylabel("Raw coherence")

error = [(intrinsic - low)[good], (high - intrinsic)[good]]
middle.errorbar(frequency[good], intrinsic[good], yerr=error, fmt="o")
middle.axhline(1, color="k", linestyle=":")
middle.set_ylim(0, 3)
middle.set_ylabel("Intrinsic coherence")

bottom.errorbar(frequency[~good], lag[~good], yerr=lag_error[~good], fmt="o", color="0.7")
bottom.errorbar(frequency[good], lag[good], yerr=lag_error[good], fmt="o")
bottom.axhline(0, color="k", linestyle=":")
bottom.set_ylim(-0.3, 0.3)
bottom.set_ylabel("Lag (s)")
bottom.set_xlabel("Frequency (Hz)");
```

A **positive** lag means that the *first* file is late: here, the photons with higher energy arrive about
0.05 s after the others. The gray points are below the dashed line: there is too much noise there, and we
should not use them, even if some of them have small errors.

The intrinsic coherence is about 1 in most of the points, as it should be: in our simulation, the same
source changes in the two bands. A few points, for example at about 2.5 Hz, are well above 1. This has no
physical meaning: there the signal is much weaker than the noise, so a small mistake in the level of the
noise has a large effect. The upper end of the error bar is not reliable where it is equal to 2 or to the
value itself: it means that the data cannot say how high the coherence is.

Some advice about the coherence:

- the two light curves **must not have photons in common**. Use different detectors, as here, or
  energy bands that do not overlap. Otherwise, the noise is also in common, and it looks like a signal
  with no lag;
- the noise that is subtracted is the theoretical one, if you do not use `--noise-interval`. With **dead
  time**, the real noise is lower, and the intrinsic coherence is wrong: it can be much larger than 1, or
  not defined (`nan`). The option `--noise-interval 6 9` measures the noise between 6 and 9 Hz, where our
  source is not variable. It is only an approximation, because with dead time the noise changes with
  frequency: choose an interval close to the frequencies that you want to study. The raw coherence and
  the lags almost do not depend on this;
- average many powers, at least 50 in each bin. But do not use very wide bins: if the phase lag
  changes a lot inside a bin, the coherence is lower;
- the spectrum must contain the power spectra of the two light curves. If you used the option
  `--no-auxil` of `HENfspec`, the coherence and the errors in the table are `nan`. The same happens with
  spectra that are not averaged.

To see how the lag changes with energy, see {ref}`variability-energy-tutorial`.

## Many files, and long observations

If the observations are more than one, calculate a spectrum for each, and then average them with
`HENsumfspec`. Here we cut our observation in two parts, as an example:

```{code-cell} ipython3
!HENsplitevents 002A_nustar_fpma_ev.h5 -l 4000
!HENfspec 002A_nustar_fpma_0.h5 002A_nustar_fpma_1.h5 -b -8 -f 128 -k PDS
!HENsumfspec 002A_nustar_fpma_0_*_pds.h5 002A_nustar_fpma_1_*_pds.h5 -o total_pds.h5
```

It also works with cross spectra: `HENlags` and `HENrms` can use their sum. See {ref}`sum-of-spectra`
for the details.

If a single observation is very long, or if you need very short bins, `HENparfspec` uses many
processors at the same time, and it only loads a few photons at a time in the memory. It reads the original
event file, not the one made by `HENreadevents`:

```{code-cell} ipython3
!HENparfspec 002A.evt -b -8 -f 128 --method multiprocessing --nproc 2 -o parallel_pds.h5
```

```{code-cell} ipython3
:tags: [remove-cell]

# Compare the results with the true values (this cell is not shown in the documentation)
import simulate_observation as truth

power = load_pds("002A_nustar_fpma_0d00390625_128_leahy_pds.h5")
cross = load_pds("002_cpds.h5")
high = power.freq > 20
# With dead time, the noise is lower than 2 in the power spectrum, and 0 in the cospectrum
assert 1.5 < power.power[high].mean() < 1.8
cospectrum = cross.power.real[high]
assert abs(cospectrum.mean()) < 4 * cospectrum.std() / np.sqrt(cospectrum.size)

# The corrections bring the noise back to 2, and leave 0 in the cospectrum
for correction in ["_fad", "_dtcorr"]:
    corrected = load_pds(f"{root}{correction}_pds.h5")
    assert abs(corrected.power[high].mean() - 2) < 0.03
corrected = load_pds("002_fad_cpds.h5").power.real[high]
assert abs(corrected.mean()) < 4 * corrected.std() / np.sqrt(corrected.size)

for table in best_fit, Table.read("frac_cpds_rebin0.03_bestfit.ecsv"):
    fit = dict(zip(table["name"], table["value"]))
    assert abs(fit["x_0_1"] - truth.QPO[0]) < 0.1
    assert abs(fit["fwhm_1"] - truth.QPO[1]) < 0.15
    assert abs(fit["fwhm_0"] - truth.BROAD_NOISE[1]) < 0.3


def average_delay(e_min, e_max):
    """Average delay between two energies. The photons are distributed as E^-2."""
    energy = 1 / np.linspace(1 / e_max, 1 / e_min, 10001)
    return truth.LAG * np.log10(energy / 3).mean()


true_lag = average_delay(8, 20) - average_delay(3, 5)
weight = 1 / lag_error[good] ** 2
mean_lag = np.sum(lag[good] * weight) / weight.sum()
assert abs(mean_lag - true_lag) < 4 / np.sqrt(weight.sum())
assert mean_lag > 5 / np.sqrt(weight.sum())

total = load_pds("total_pds.h5")
parallel = load_pds("parallel_pds.h5")
assert total.m == 48  # 25 segments of 128 s in the first part, 23 in the second
assert parallel.m == power.m
# Small differences: one uses the mean count rate of each segment, the other of all of them
assert np.allclose(parallel.power, power.power, rtol=0.02)
```

## What next?

- {ref}`variability-energy-tutorial`: how the variability changes with energy and time;
- {ref}`pulsation-searches-tutorial`: look for pulsations;
- {ref}`commands`: all the commands.
