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

(data-simulation-tutorial)=
# Simulations

With simulated data we know the right answer, so we can test our analysis. For example: could this
peak be produced by noise? How does the detector change the spectrum? This tutorial shows two tools:
`HENfake` creates new data, and `HENscramble` starts from real data and removes the signals.

If you never used HENDRICS, start from {ref}`quicklook-tutorial`. To follow this page on your
computer, download it as a {nb-download}`notebook <simulation.ipynb>`. You also need
{download}`simulate_observation.py`, for the last part.

## A constant source

This command simulates a constant source, that sends on average 200 photons per second for 2048 s.
The new file is an event file, like those of real satellites.

```{code-cell} ipython3
!HENfake --ctrate 200 --tstart 0 --tstop 2048 --seed 1 -o constant.evt
!HENreadevents constant.evt
!ls constant*
```

The *seed* is the starting point of the random numbers. If you use the same one, you always get the
same photons. If you do not use the option, they are different every time.

## Add the dead time

After each photon, a detector needs some time before it can detect another. This is the **dead time**.
In NuSTAR, it is about 2.5 ms:

```{code-cell} ipython3
!HENfake --ctrate 200 --tstart 0 --tstop 2048 --seed 1 --deadtime 0.0025 -o deadtime.evt
!HENreadevents deadtime.evt
```

Let us compare the power spectra. The photons of a constant source are independent, so with the
default normalization (Leahy) the power should be about 2 at all frequencies.

```{code-cell} ipython3
!HENfspec constant_nustar_fpma_ev.h5 deadtime_nustar_fpma_ev.h5 -b -11 -f 16 -k PDS
!HENrebin *_pds.h5 -r 0.05
!ls *_pds*.h5
```

The names of the new files contain the length of the bins (`0d000488281`, where `d` is the decimal
point), the length of the segments, and the normalization.

`HENplot` can plot these spectra, one for each figure. To put them in the same figure, we load them in
Python:

```{code-cell} ipython3
from glob import glob

import matplotlib.pyplot as plt
from hendrics.io import load_pds

plt.figure(figsize=(6, 3.5))
for name in ["constant", "deadtime"]:
    filename = glob(f"{name}*_rebin0.05.h5")[0]
    spectrum = load_pds(filename)
    plt.semilogx(spectrum.freq, spectrum.power, drawstyle="steps-mid", label=name)
plt.axhline(2, color="k", linestyle="--")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power (Leahy)")
plt.legend();
```

With dead time, the power is much lower than 2 at low frequencies, and it makes waves at high
frequencies. This is *not* variability of the source. If you do not know about it, it is easy to
make mistakes. We also lose photons, about one out of three:

```{code-cell} ipython3
from hendrics.io import load_events

for name in ["constant", "deadtime"]:
    events = load_events(f"{name}_nustar_fpma_ev.h5")
    print(name, len(events.time), "photons")
```

```{code-cell} ipython3
:tags: [remove-cell]

# Compare the results with the true values (this cell is not shown in the documentation)
import numpy as np

RATE, LENGTH, DEADTIME = 200, 2048, 0.0025
constant = load_events("constant_nustar_fpma_ev.h5").time
dead = load_events("deadtime_nustar_fpma_ev.h5").time
assert abs(constant.size - RATE * LENGTH) < 4 * np.sqrt(RATE * LENGTH)
assert np.diff(dead).min() > DEADTIME * 0.999
assert abs(dead.size / LENGTH / (RATE / (1 + RATE * DEADTIME)) - 1) < 0.01

power = load_pds(glob("constant*_pds.h5")[0])
assert abs(power.power.mean() - 2) < 0.02
power = load_pds(glob("deadtime*_pds.h5")[0])
# At low frequencies, the expected power is 2 / (1 + rate * dead time)^2 (Zhang et al. 1995)
low = power.power[power.freq < 20]
assert abs(low.mean() - 2 / (1 + RATE * DEADTIME) ** 2) < 0.05
```

## A variable source

`HENfake` can also start from a light curve. In each bin, it simulates about as many photons as there
are in the light curve. Here we write one with a period of 100 s, using
{class}`stingray.lightcurve.Lightcurve`:

```{code-cell} ipython3
import numpy as np
from hendrics.io import save_lcurve
from IPython.display import Image
from stingray import Lightcurve

dt = 0.5  # length of the bins, in s
time = np.arange(dt / 2, 2048, dt)
photons_per_second = 100 * (1 + 0.5 * np.sin(2 * np.pi * time / 100))
lightcurve = Lightcurve(
    time, photons_per_second * dt, dt=dt, gti=[[0, 2048]], mjdref=55197, skip_checks=True
)
save_lcurve(lightcurve, "variable_lc.h5")

!HENfake --lc variable_lc.h5 --seed 2 -o variable.evt
!HENreadevents variable.evt
!HENlcurve variable_nustar_fpma_ev.h5 -b 10 -o simulated_lc.h5
!HENplot simulated_lc.h5 --figname variable.png
Image("variable.png")
```

If you need more complicated signals, such as red noise with a known power spectrum, use the
simulator of Stingray, {class}`stingray.simulator.simulator.Simulator`.

```{code-cell} ipython3
:tags: [remove-cell]

times = load_events("variable_nustar_fpma_ev.h5").time
times = times[times < 2000]  # 20 whole periods
wave = 2 * np.mean(np.exp(2j * np.pi * times / 100))
assert abs(times.size / 2000 - 100) < 2
assert abs(abs(wave) - 0.5) < 0.02
assert abs(np.angle(wave) - np.pi / 2) < 0.05
```

## Remove the signals from real data

Suppose that you found a pulsation. To know how easily noise can produce something similar, you need
data like yours, but without pulsations. `HENscramble` gives new random times to the photons. It keeps
their energies, the GTIs, and the slow changes of the source.

We use the observation of the other tutorials, that contains pulsations with a frequency of about
9.9 Hz:

```{code-cell} ipython3
!python simulate_observation.py
!HENreadevents 002A.evt
!HENscramble 002A_nustar_fpma_ev.h5 --seed 3
!ls 002A*scramble*
```

Now you can repeat the same analysis on the new file. To estimate a probability, you should do it
many times, with different seeds. For example, if only one simulation out of 1000 has a peak as high
as the one in your data, the probability that noise produces it is about 0.1%.

`HENscramble` can also add new pulsations of a known strength, with `--smooth-kind pulsed`,
`--frequency` and `--pulsed-fraction`. This is useful to know which pulsations you would be able to
detect.

```{code-cell} ipython3
:tags: [remove-cell]

import simulate_observation as truth


def pulse_power(filename):
    """Power of the pulsation, at its true frequency (it is about 2 if there is only noise)."""
    t = load_events(filename).time - truth.START
    phase = truth.PULSE_FREQUENCY * t + 0.5 * truth.PULSE_FDOT * t**2
    return 2 / t.size * abs(np.sum(np.exp(2j * np.pi * phase))) ** 2


original = load_events("002A_nustar_fpma_ev.h5")
scrambled = load_events("002A_nustar_fpma_ev_scramble.h5")
assert pulse_power("002A_nustar_fpma_ev.h5") > 200
assert pulse_power("002A_nustar_fpma_ev_scramble.h5") < 20
assert original.time.size == scrambled.time.size
assert np.allclose(original.gti, scrambled.gti)
assert np.allclose(np.sort(original.energy), np.sort(scrambled.energy))
```
