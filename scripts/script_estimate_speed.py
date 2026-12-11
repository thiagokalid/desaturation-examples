from framework import file_m2k
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Tuple
from scipy.signal.windows import tukey
from framework.post_proc import envelope

project_root = Path(__file__).resolve().parent.parent
data_dir = project_root / "data" / "desaturation-2026-11-12"

def apply_window(signal, t, t_center, duration):
    n = np.abs(t - t_center) <= duration / 2
    w = np.zeros_like(t)
    w[n] = tukey(n.sum())
    return signal * w


def plot_interval(f, x, fmin=None, fmax=None, title=""):
    plt.figure()

    if fmin is not None and fmax is not None:
        ff = np.fft.fftshift(f)
        xx = np.fft.fftshift(x)

        plt.plot(ff, xx, lw=3, color='k')

        ibeg = np.searchsorted(ff, fmin)
        iend = np.searchsorted(ff, fmax)

        ff = ff[ibeg:iend]
        xx = xx[ibeg:iend]

        plt.plot(ff, xx, color='r', ls="-", lw=1.)
        plt.axhline(np.mean(xx), label=f'média = {np.mean(xx):.2f}', color='r', ls='--')
        plt.xlim([fmin, fmax])
        plt.legend()

    if title != "":
        plt.title(title)

material = "steel" # or aluminium

MIN_FREQ, MAX_FREQ = 1.5E6, 3E6

waterpath = 43.08e-3
specimen_width = 26.08e-3
c0_steel = 5900
rho0_steel = 7850

# This estimation method assumes standard properties of water at a given temperature.
# We will assume that the water is at 25 celsisu, and the properties are:
c0 = 1483 # water propagation speed in [m/s]
alpha0_norm = 4.38e-14 # Normalized attenuation coefficient (i.e., α₀/f²) in [s² Np/ m];
rho0 = 997 # water density in [kg/m^3]

# Gates for the reference experiement (only with water):
window_duration = 10e-6
fs = 125e6 # it is assumed to be a 125 MHz sampling frequency acquisitions

PROBE_PRAMS = {
    "freq_transd": 2e6,
    "bw_transd": .4,
    "tp_transd":"gaussian"
}

GAIN_HW = "40db"

# Reference inspection (only with water):
data_ref = file_m2k.read(str(data_dir / f"water_{GAIN_HW}.m2k"), sel_shots=0, **PROBE_PRAMS)[1]
fc = 2e6

# Extract meaningful signals that will be used on the estimator:
ascan_ref = data_ref.ascan_data[:, 0, 0, 0]
time_grid = data_ref.time_grid[:, 0] * 1e-6
f = np.fft.fftfreq(len(time_grid), d=1 / fs) # frequencies values of each beam in Hz
positive = f > 0

t0 = apply_window(ascan_ref, time_grid, waterpath / c0, window_duration)

# Measurement inspection:
data_insp = file_m2k.read(str(data_dir / f"{material}_{GAIN_HW}.m2k"), sel_shots=0, **PROBE_PRAMS)

# Extract meaningful signals that will be used on the estimator:
ascan_pulse_echo = data_insp[0].ascan_data[:, 0, 0, 0]
ascan_through_transmission = data_insp[1].ascan_data[:, 0, 0, 0]

# # Window each signal according to pre-defined gates:
ra = apply_window(ascan_pulse_echo, time_grid, 16.61e-6, window_duration)
rb = apply_window(ascan_pulse_echo, time_grid,  33.46e-6, window_duration)
t = apply_window(ascan_through_transmission, time_grid, 15.29e-6, window_duration)
tprime = apply_window(ascan_through_transmission, time_grid, 24.32e-6, window_duration/2)


#%%
fig, axs = plt.subplots(nrows=3, ncols=3, figsize=(16, 8))
axs[0, 0].plot(time_grid * 1e6, envelope(ascan_pulse_echo, axis=0))
axs[1, 0].plot(time_grid * 1e6, ra)
axs[2, 0].plot(time_grid * 1e6, rb)

axs[0, 1].plot(time_grid * 1e6, envelope(ascan_through_transmission, axis=0), color='black')
axs[1, 1].plot(time_grid * 1e6, t, color='red')
axs[2, 1].plot(time_grid * 1e6, tprime, color='blue')

axs[0, 2].plot(time_grid * 1e6, t0)
plt.show(block=True)


#%%
# Apply FFT:
Tprime = np.conjugate(np.fft.fft(tprime))
T = np.conjugate(np.fft.fft(t))
T0 = np.conjugate(np.fft.fft(t0))
Ra = np.conjugate(np.fft.fft(ra))
Rb = np.conjugate(np.fft.fft(rb))

#%%
plt.figure()
plt.plot(np.fft.fftshift(f) / 1e6, np.fft.fftshift(np.abs(T0) / np.nanmax(np.abs(T0))), label='T0(f)')
plt.plot(np.fft.fftshift(f) / 1e6, np.fft.fftshift(np.abs(T) / np.nanmax(np.abs(T))), label="T(f)", color='red')
plt.plot(np.fft.fftshift(f) / 1e6, np.fft.fftshift(np.abs(Tprime) / np.nanmax(np.abs(Tprime))), label="Tprime(f)", color='blue')
plt.xlim([MIN_FREQ / 1E6 - 2, MAX_FREQ / 1E6 + 2])
plt.grid()
plt.legend()
plt.show(block=True)
#%%

# Evaluate the reference (water) complex wavenumber:
k0 = (2 * np.pi * f[positive]) / c0 + 1j * (alpha0_norm * f[positive]**2) / 2

# Evaluate the reflection coefficient based on the spectra of each signal:
r10_squared = (Tprime[positive] / T[positive]) / ((Tprime[positive] / T[positive]) - (Rb[positive] / Ra[positive]))
r10 = -np.sqrt(r10_squared)
r01 = -r10

# Estimate the specimen propagation speed:
num = 2 * np.unwrap(np.angle(T[positive] * 1/T0[positive] * 1/(1 - r10_squared)))
den = np.unwrap(np.angle(Tprime[positive] / T[positive] / r10_squared))
c = c0 * (1 - num / den)

# Estimate the specimen width:
l = c/(2 * np.pi * f[positive]) * den * 1/2

# Estimate the specimen medium attenuation coefficient:
alpha = (alpha0_norm * f[positive]**2) - 2/l * (np.log((np.abs(T[positive]) / np.abs(T0[positive]))) - np.log(np.abs(1 - np.square(r01))))

# Evaluate the complex wavenumber concept:
k1 = (2 * np.pi * f[positive]) / c + 1j * alpha/2

# Estimate the specimen medium density:
rho = rho0 * k1 / k0 * (1 + r01) / (1 - r01)

#%%

plt.figure()
plt.plot(f[positive] / 1e6, c, 'o:', ms=2, lw=1, color='k')
plt.axhline(c0_steel, ls='--', label='Expected Propagation Speed')
plt.xlabel("Frequency / (MHz)")
plt.xlim([MIN_FREQ / 1e6, MAX_FREQ / 1e6])
plt.ylim([c0_steel * .8, c0_steel * 1.2])
plt.axvline(fc / 1e6, ls='--', color='r', label="Transducer Central Frequency")
plt.legend()
plt.show()

#%%

plt.figure()
plt.plot(f[positive] / 1e6, l * 1e3, 'o:', ms=2, lw=1, color='k')
plt.axhline(specimen_width * 1e3, ls='--', label='Expected Specimen Width')
plt.xlabel("Frequency / (MHz)")
plt.xlim([MIN_FREQ / 1e6, MAX_FREQ / 1e6])
# plt.ylim([specimen_width * .8e3, specimen_width * 1.6])
plt.axvline(fc / 1e6, ls='--', color='r', label="Transducer Central Frequency")
plt.legend()
plt.title("Estimated Specimen Width")
plt.show()

#%%

plt.figure()
plt.plot(f[positive] / 1e6, alpha, 'o:', ms=2, lw=1, color='k')
plt.xlabel("Frequency / (MHz)")
plt.xlim([MIN_FREQ / 1e6, MAX_FREQ / 1e6])
plt.axvline(fc / 1e6, ls='--', color='r', label="Transducer Central Frequency")
plt.legend()
plt.title("Estimated Material Attenuation")
plt.show()

#%%

plt.figure()
plt.plot(f[positive] / 1e6, rho, 'o:', ms=2, lw=1, color='k')
plt.axhline(rho0_steel, ls='--', label='Expected Density')
plt.xlabel("Frequency / (MHz)")
plt.xlim([MIN_FREQ / 1e6, MAX_FREQ / 1e6])
# plt.ylim([-100, None])
plt.axvline(fc / 1e6, ls='--', color='r', label="Transducer Central Frequency")

# ax2 = plt.gca().twinx()
# ax2.plot((f[positive] / 1e6), (np.abs(Tprime[positive])), color='green')

plt.legend()
plt.title("Estimated Material Density")
plt.show()