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

(dynamical-spectra-tutorial)=
# Spectra that change with time

The power spectrum of a source can change during the observation. For example, a **quasi-periodic
oscillation** (QPO) is a peak in the power spectrum, and in many sources the frequency of this peak
moves. If we average all the spectra, as `HENfspec` does, a moving peak becomes a broad bump, and we can
miss it.

A **dynamical spectrum** shows the power against time *and* frequency: we cut the observation in segments,
and we calculate one spectrum for each segment. The command `HENdynspec` does this, and more.

You should know the ideas in {ref}`power-spectra-tutorial`. You can download this page as a
{nb-download}`notebook <dynamical_spectra.ipynb>`.

## A moving QPO

We simulate an observation with two detectors and a gap in the middle. The amplitude of the QPO is 12% of
the flux, and its frequency goes from 3 to 5 Hz. The peak is 0.1 Hz wide.

```{code-cell} ipython3
import numpy as np
from scipy.signal import lfilter
from stingray import EventList

from hendrics.io import save_events

LENGTH, RATE = 6400, 200  # seconds, photons per second
RMS, WIDTH = 0.12, 0.1  # amplitude, width of the peak in Hz
GTI = np.array([[0, 2560], [3520, LENGTH]])  # good time intervals, in seconds
START = 4e8  # seconds from the reference date


def true_frequency(time):
    return 3 + 2 * time / LENGTH


rng = np.random.default_rng(3)
dt = 1 / 64
time = np.arange(0, LENGTH, dt)

# The amplitude and the phase of the oscillation change randomly, in a time ~ 1 / WIDTH
memory = np.exp(-np.pi * WIDTH * dt)
noise = rng.normal(size=(2, time.size)) * np.sqrt((1 - memory**2) / 2)
wave = lfilter([1], [1, -memory], noise[0] + 1j * noise[1])
phase = 2 * np.pi * (3 * time + time**2 / LENGTH)
qpo = RMS * np.sqrt(2) * np.real(wave * np.exp(1j * phase))

for name, flux in [("qpo", 1 + qpo), ("noise", np.ones(time.size))]:
    for detector in "AB":
        counts = rng.poisson(RATE * dt * np.clip(flux, 0, None))
        photons = np.sort(np.repeat(time, counts) + rng.uniform(0, dt, counts.sum()))
        good = np.any([(photons > start) & (photons < stop) for start, stop in GTI], axis=0)
        photons = photons[good]
        events = EventList(
            START + photons,
            energy=rng.uniform(3, 30, photons.size),
            gti=START + GTI,
            mjdref=55197,
            instr=f"FPM{detector}",
        )
        save_events(events, f"{name}{detector}_ev.h5")
```

With a real observation, start from the files made by `HENreadevents`.

## Plot the dynamical spectrum

```{code-cell} ipython3
from IPython.display import Image

!HENdynspec qpoA_ev.h5 -b -6 -f 32 --rebin-time 5 --freq-interval 1 8 --noplot -o image
Image("image_dynspec.png", width=700)
```

- `-b` and `-f` are the length of the bins and of the segments, as in `HENfspec`. With longer segments we
  see smaller details in frequency, but we lose the changes that are faster than a segment;
- `--rebin-time 5` averages the spectra in groups of 5, to reduce the noise. `--rebin-freq` does the same
  with the frequencies. The average never includes segments on the two sides of a gap;
- `--freq-interval 1 8` chooses the frequencies to plot. `--freq-log` makes a logarithmic axis;
- `--noplot` saves the image without opening a window, as in `HENplot`.

The gap is white, because there are no data. The other options `--norm`, `--emin` and `--emax`
are the same as in `HENfspec`.

With two files, e.g. `HENdynspec qpoA_ev.h5 qpoB_ev.h5`, we obtain a **dynamical cross
spectrum**, and the image shows its real part, the cospectrum. This is better if the detector has dead time.

You can also use the spectra saved by `HENfspec --save-dyn`. Each of them is only one file, also for a cross
spectrum. The result is the same, but reading these files can be slower than starting from the events.

## Follow the peak

With `--trace`, we look for the highest peak of each spectrum, between two frequencies:

```{code-cell} ipython3
!HENdynspec qpoA_ev.h5 -b -6 -f 32 --trace 1 8 --track --smooth-bins 3 --freq-interval 1 8 --noplot
Image("qpoA_dynspec.png", width=700)
```

The frequencies are in a text table:

```{code-cell} ipython3
from astropy.table import Table

trace = Table.read("qpoA_trace.ecsv")
trace[:5]
```

- `mjd` and `time` are the middle of each segment, as a date and in seconds from the reference date of the
  mission;
- `peak_frequency` is the frequency of the highest peak. **There is always a highest peak, even if there is only
  noise**;
- `detected` tells if the peak is *significant*: in spectra that only have (white) noise, the highest peak
  is as strong as this in less than 1% of the segments. We calculate this limit with a simulation;
- `frequency` is the same as `peak_frequency`, but it is empty (`nan`) if the peak is not significant. Use this
  column if you are not sure that there is a QPO. In the image, these peaks are crosses instead of circles;
- `peak_power` is the power of the peak, and `peak_strength` is its difference from the median power, divided by
  the scatter of the powers around the median.

There is no error bar on the frequency, because we do not have a reliable way to calculate it for one segment. To
have an idea, look at the scatter of nearby points.

By default, each segment is treated alone. These options help with weak or broad peaks:

- `--track` looks for a peak that moves slowly, using all the segments together. It can jump, but only
  if the signal is much better there. The program prints a warning if the result is not better than chance;
- `--smooth-bins 3` averages each power with its neighbors before looking for the peak. The best value is about
  the width of the QPO, in bins;
- `--remove-continuum` subtracts the median spectrum of the observation. Use it if the power increases towards
  low frequencies, or the highest peak will always be at the lowest frequency. Do not use it if the
  QPO always has the same frequency, because it would remove the QPO, too.

The limit for the detections assumes that the noise is the same at all the frequencies between those given to
`--trace`. So, do not include low frequencies where the source has a strong noise.

## Shift-and-add

Now we know where the peak is. We can move each spectrum, so that all the peaks have the same frequency, and
*then* average them. This method is called **shift-and-add** ([Méndez et al.
1998](https://ui.adsabs.harvard.edu/abs/1998ApJ...494L..65M/abstract)). We also calculate the normal average, to compare:

```{code-cell} ipython3
!HENdynspec qpoA_ev.h5 -b -6 -f 32 --trace 1 8 --track --smooth-bins 3 --shift-and-add --noplot
!HENfspec qpoA_ev.h5 -b -6 -f 32
```

```{code-cell} ipython3
import matplotlib.pyplot as plt

from hendrics.io import load_pds

average = load_pds("qpoA_0d015625_32_leahy_pds.h5")
shifted = load_pds("qpoA_shiftadd_pds.h5")

plt.figure(figsize=(6, 3.5))
plt.plot(average.freq, average.power, drawstyle="steps-mid", label="Average")
plt.plot(shifted.freq, shifted.power, drawstyle="steps-mid", label="Shift-and-add")
plt.xlim(1, 7)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power (Leahy)")
plt.legend();
```

The broad bump is now a narrow peak. The total power above the noise did not change.

The result is a normal spectrum: you can use it with `HENplot`, `HENrebin` and `HENmodel`. But remember that **its
frequencies have a special meaning**. The peak is at the average frequency of the QPO, and all the
other frequencies are distances from the peak: a power at 0.5 Hz more than the peak is the average of the powers that were
0.5 Hz above the QPO in each segment, wherever the QPO was. So, a feature that does not move with the QPO is
spread over many frequencies. The spectrum only contains the frequencies that we can calculate from all the
segments, so that all the powers have the same error bars (in proportion).

```{warning}
Shift-and-add **creates a narrow peak even if there is no QPO**. We choose the highest peak in each segment, even if it
is noise, and we put all of them at the same frequency.
```

Let us try with the other observation that we simulated, that only has noise:

```{code-cell} ipython3
!HENdynspec noiseA_ev.h5 -b -6 -f 32 --trace 1 8 --shift-and-add --noplot
```

```{code-cell} ipython3
fake = load_pds("noiseA_shiftadd_pds.h5")
plt.figure(figsize=(6, 3.5))
plt.plot(fake.freq, fake.power, drawstyle="steps-mid")
plt.axhline(2, color="k", linestyle=":")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power (Leahy)");
```

The noise level is 2, and this fake peak is about 6 times higher! The command prints how high the
peak can be in this case. It depends on how many frequencies are between those given to `--trace`: with more frequencies,
the highest one is higher. With smoothing or averages, the fake peak is lower.
It is also one bin wide, while a QPO is usually broader.

So:

- shift-and-add is not a way to *discover* a QPO. First, be sure that the peak is real, e.g. from the number of
  significant segments in the table;
- if many segments are not significant, the peak in the sum is too high, because of the noise;
- if you have two detectors, or two energy bands, you can follow the QPO in the first and measure it in the second: the noise
  is different, and it does not add up. At the moment you need Python to do this, with the
  [`shift_and_add`](https://docs.stingray.science/) method of Stingray.

```{code-cell} ipython3
:tags: [remove-cell]

# Compare the results with the true values (this cell is not shown in the documentation)
difference = np.array(trace["peak_frequency"]) - true_frequency(np.array(trace["time"]) - START)
assert np.max(np.abs(difference)) < 0.3
assert np.std(difference) < 0.06
assert np.count_nonzero(trace["detected"]) > 100

good = (average.freq > 1.5) & (average.freq < 6.5)
total = np.sum(average.power[good] - 2) * average.df
good = (shifted.freq > 1.5) & (shifted.freq < 6.5)
assert np.isclose(np.sum(shifted.power[good] - 2) * shifted.df, total, rtol=0.1)
assert np.max(shifted.power) > 3 * np.max(average.power)

assert 5 < np.max(fake.power) / 2 < 7
noise_trace = Table.read("noiseA_trace.ecsv")
assert np.count_nonzero(noise_trace["detected"]) < 8
```

## What next?

- {ref}`power-spectra-tutorial`: fit the spectrum with a model;
- {ref}`variability-energy-tutorial`: other ways to see how the variability changes;
- {ref}`commands`: all the commands.
