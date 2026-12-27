"""Simulate an observation of an imaginary accreting neutron star, made with NuSTAR.

It writes two event files, ``002A.evt`` and ``002B.evt``, one for each detector (FPMA and
FPMB). The tutorials of HENDRICS use them. The light of the source is made of:

- a constant part, with low energies;
- a part with a power-law spectrum, that changes randomly with time. The photons with
  higher energy arrive later;
- a weak pulsation, whose frequency increases with time.

As in the real NuSTAR, the detectors stop for 2.5 ms after each photon (dead time), and there
is a gap in the observation, when the Earth hides the source.

All the true values are here below, so that you can compare them with the results of the
analysis, or change them and see what happens.
"""

import sys

import numpy as np
from stingray import EventList
from stingray.filters import filter_for_deadtime
from stingray.simulator import Simulator

from hendrics.fake import generate_fake_fits_observation

START = 4e8  # Start of the observation, in seconds from the NuSTAR reference date
GTI = [[0, 3200], [5000, 8192]]  # Good time intervals, in seconds from the start

# Average number of photons per second, in each detector
CONSTANT_RATE = 15
VARIABLE_RATE = 45

# Variability: (frequency in Hz, width in Hz, r.m.s. amplitude)
BROAD_NOISE = (0, 1, 0.3)
QPO = (3, 0.3, 0.15)  # Quasi-periodic oscillation
# The photons of energy E (in keV) arrive LAG * log10(E / 3) seconds later
LAG = 0.1

# Pulsation
PULSE_FREQUENCY = 9.9  # Hz, at the start of the observation
PULSE_FDOT = 1e-7  # Hz/s
PULSE_AMPLITUDE = 0.05

DEADTIME = 0.0025  # s
# Only with the option --flare: in the last 150 s before the gap, the background increases
FLARE_START, FLARE_RATE = 3050, 100


def lorentzian(freq, center, width, rms):
    """Power spectrum with a peak, in units of (rms/mean)^2/Hz."""
    shape = (width / 2) / ((freq - center) ** 2 + (width / 2) ** 2)
    return rms**2 * shape / np.sum(shape * (freq[1] - freq[0]))


def simulate_flux(rng, duration, dt=1 / 64):
    """Simulate how the variable part changes with time (the average is 1)."""
    n = int(duration / dt)
    freq = np.fft.rfftfreq(n, dt)[1:]
    rms = np.sqrt(BROAD_NOISE[2] ** 2 + QPO[2] ** 2)
    simulator = Simulator(dt=dt, N=n, mean=1, rms=rms, random_state=int(rng.integers(2**31)))
    flux = simulator.simulate(lorentzian(freq, *BROAD_NOISE) + lorentzian(freq, *QPO)).counts
    return np.clip(flux, 0, None)


def simulate_detector(rng, flux, flare=False, dt=1 / 64):
    """Simulate the arrival times and the energies of the photons in one detector."""
    duration = flux.size * dt

    # Constant part: random times, low energies
    n = rng.poisson(CONSTANT_RATE * duration)
    constant_times = rng.uniform(0, duration, n)
    constant_energies = 3 + rng.exponential(1, n)

    # Variable part: power-law spectrum between 3 and 30 keV, delays that depend on energy
    counts = rng.poisson(VARIABLE_RATE * flux * dt)
    times = (np.repeat(np.arange(flux.size), counts) + rng.uniform(0, 1, counts.sum())) * dt
    energies = 1 / rng.uniform(1 / 30, 1 / 3, times.size)
    times += LAG * np.log10(energies / 3)

    times = np.concatenate([constant_times, times])
    energies = np.concatenate([constant_energies, energies])

    # Pulsation: remove more photons at some phases than at others
    phase = PULSE_FREQUENCY * times + 0.5 * PULSE_FDOT * times**2
    probability = (1 + PULSE_AMPLITUDE * np.cos(2 * np.pi * phase)) / (1 + PULSE_AMPLITUDE)
    good = rng.uniform(0, 1, times.size) < probability
    times, energies = times[good], energies[good]

    if flare:
        flare_duration = GTI[0][1] - FLARE_START
        n = rng.poisson(FLARE_RATE * flare_duration / 2)
        # The rate increases linearly
        flare_times = FLARE_START + flare_duration * np.sqrt(rng.uniform(0, 1, n))
        times = np.concatenate([times, flare_times])
        energies = np.concatenate([energies, rng.uniform(3, 30, n)])

    order = np.argsort(times)
    return times[order], energies[order]


def main(flare=False, seed=2):
    """Simulate the observation. The same seed always gives the same photons."""
    rng = np.random.default_rng(seed)
    gti = START + np.array(GTI)
    # Both detectors look at the same source, but each of them receives different photons
    flux = simulate_flux(rng, GTI[-1][1])
    for detector in "AB":
        times, energies = simulate_detector(rng, flux, flare=flare)
        events = EventList(
            START + times,
            energy=energies,
            # Channels of NuSTAR: the first is at 1.6 keV, and each of them is 0.04 keV wide
            pi=np.floor((energies - 1.6) / 0.04).astype(int),
            gti=gti,
            mjdref=55197.00076601852,
            mission="nustar",
            instr=f"FPM{detector}",
        )
        good = np.any([(times > start) & (times < stop) for start, stop in GTI], axis=0)
        events = filter_for_deadtime(events.apply_mask(good), DEADTIME)
        filename = f"002{detector}.evt"
        generate_fake_fits_observation(event_list=events, filename=filename)
        print(f"{filename}: {events.time.size} photons")


if __name__ == "__main__":
    main(flare="--flare" in sys.argv[1:])
