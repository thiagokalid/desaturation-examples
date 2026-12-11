from framework import file_m2k
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Tuple
from scipy.signal.windows import tukey
from framework.post_proc import envelope

project_root = Path(__file__).resolve().parent.parent
data_dir = project_root / "data" / "desaturation-2026-12-08"

def apply_window(signal, t, t_center, duration):
    n = np.abs(t - t_center) <= duration / 2
    w = np.zeros_like(t)
    w[n] = tukey(n.sum())
    return signal * w

def apply_window2(signal, t, t_start, t_end):
    mask = (t >= t_start) & (t <= t_end)

    window = np.zeros_like(signal, dtype=float)
    window[mask] = 1.0

    return signal * window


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

MIN_FREQ, MAX_FREQ = 3.5e6 - 1e6, 3.5e6 + 1e6

waterpath = 61.10e-3
specimen_width = 11e-3
c0_est = 1483
rho0_est = 997

# This estimation method assumes standard properties of water at a given temperature.
# We will assume that the water is at 25 celsisu, and the properties are:
c0 = 6414 # water propagation speed in [m/s]
alpha0_water = 4.38e-14 # Normalized attenuation coefficient (i.e., α₀/f²) in [s² Np/ m];
rho0 = 2700 # water density in [kg/m^3]

# Gates for the reference experiement (only with water):
window_duration = 5e-6
fs = 125e6 # it is assumed to be a 125 MHz sampling frequency acquisitions

PROBE_PRAMS = {
    "freq_transd": 3.5e6,
    "bw_transd": .4,
    "tp_transd":"gaussian"
}

GAIN_HW = "40db"

TX_ELEM = 126
RX_ELEM = 124

# Reference inspection (only with water):
data_ref = file_m2k.read(str(data_dir / f"125e127_T0_metal_{GAIN_HW}.m2k"), sel_shots=0, **PROBE_PRAMS)

# Extract meaningful signals that will be used on the estimator:
ascan_ref = data_ref.ascan_data[:, TX_ELEM, RX_ELEM, 0]
time_grid = data_ref.time_grid[:, 0] * 1e-6
f = np.fft.fftfreq(len(time_grid), d=1 / fs) # frequencies values of each beam in Hz
positive = f > 0

# Measurement inspection:
data_insp = file_m2k.read(str(data_dir / f"125e127_water_metal_{GAIN_HW}.m2k"), sel_shots=0, **PROBE_PRAMS)

# Extract meaningful signals that will be used on the estimator:
ascan_pulse_echo = data_insp.ascan_data[:, TX_ELEM, TX_ELEM, 0]
ascan_through_transmission = data_insp.ascan_data[:, TX_ELEM, RX_ELEM, 0]

#%% Apply declipping:
from scipy.signal import butter, sosfiltfilt, sosfilt

# def ideal_band_pass(g, wmin, wmax, order=4):
#     """Zero-phase Butterworth band-pass filter."""
#
#     sos = butter(
#         order,
#         Wn=(fc * (1 - bw/2), fc * (1 + bw/2)),
#         fs=fs,
#         btype='bandpass',
#         output='sos'
#     )
#
#     return sosfilt(sos, g)


def ideal_band_pass(g, Omega, wmin, wmax):
    G = np.fft.fft(g)

    G[np.abs(Omega) <= wmin] = 0.
    G[np.abs(Omega) >= wmax] = 0.

    g_ = np.real(np.fft.ifft(G))
    return g_

def desaturate_pgi(g, decimator, wmin, wmax, niter=10000):
    # g         : clipped signal
    # decimator : mask showing where the signal ig sood (1) or clipped (0)
    # wmin      : minimum frequency [rad/sample] allowed for the reconstructed signal
    # wmin      : maximum frequency [rad/sample] allowed for the reconstructed signal
    # niter     : number of iterations of the Papoulis Gerchberg algorithm
    g0 = np.copy(g)
    Omega = np.fft.fftfreq(len(g))
    decimator = np.array(decimator, dtype=bool)
    deltas = np.zeros(niter)
    g_bp = ideal_band_pass(g, Omega, wmin, wmax)

    g_sub = g_bp
    g_sub[decimator] = g[decimator]
    g = g_sub
    for i in np.arange(1, niter):
        g_bp = ideal_band_pass(g, Omega, wmin, wmax)
        g_sub = g_bp
        g_sub[decimator] = g[decimator]
        deltas[i] = np.sum(g_sub*g0)/(np.linalg.norm(g_sub)*np.linalg.norm(g0))
        g = g_sub
    g_bp = ideal_band_pass(g, Omega, wmin, wmax)
    return [g_bp, deltas]

def apply_desaturation(g, amax, amin, wmax, wmin):
    decimator = (g == amax) | (g == amin)
    return desaturate_pgi(g, decimator, wmin=wmin, wmax=wmax)[0]

fs = 125e6
fc = 3.5e6
bw = .9

# wmax = 8e6 / fs
# wmin = 1.0e6 / fs

wmax = fc * (1 + bw/2) / fs
wmin = fc * (1 - bw/2) / fs
print(f"wmax = {fc * (1 + bw/2) / 1e6} MHz")
print(f"wmin = {fc * (1 - bw/2) / 1e6} MHz")

amax = 2**15 - 1 - 100
amin = 2**15 * (-1) + 100


# Apply desaturation:
# ascan_ref_desat = apply_desaturation(ascan_ref, amax=amax, amin=amin, wmax=wmax, wmin=wmin)
# ascan_through_transmission_desat = apply_desaturation(ascan_through_transmission, amax=amax, amin=amin, wmax=wmax, wmin=wmin)
# ascan_pulse_echo_desat = apply_desaturation(ascan_pulse_echo, amax=amax, amin=amin, wmax=wmax, wmin=wmin)

ascan_ref_saturated = np.copy(ascan_ref)
ascan_pulse_echo_saturated = np.copy(ascan_pulse_echo)
ascan_through_transmission_saturated = np.copy(ascan_through_transmission)

# ascan_ref = ascan_ref_desat
# ascan_pulse_echo = ascan_pulse_echo_desat
# ascan_through_transmission = ascan_through_transmission_desat
#%%

# # Window each signal according to pre-defined gates:
ra = apply_window2(ascan_pulse_echo, time_grid, 5e-6, 8e-6)
rb = apply_window2(ascan_pulse_echo, time_grid,  20.5e-6, 21.5e-6)
t = apply_window2(ascan_through_transmission, time_grid, 15e-6, 18e-6)
tprime = apply_window2(ascan_through_transmission, time_grid, 29.62e-6, 31.5e-6)
t0 = apply_window2(ascan_ref, time_grid, 8e-6, 13e-6)

np.save(f"signal_{GAIN_HW}.npy", t0)

ra_desat = apply_desaturation(ra, amax=amax, amin=amin, wmax=wmax, wmin=wmin)
rb_desat = apply_desaturation(rb, amax=amax, amin=amin, wmax=wmax, wmin=wmin)
t_desat = apply_desaturation(t, amax=amax, amin=amin, wmax=wmax, wmin=wmin)
tprime_desat = apply_desaturation(tprime, amax=amax, amin=amin, wmax=wmax, wmin=wmin)
t0_desat = apply_desaturation(t0, amax=amax, amin=amin, wmax=wmax, wmin=wmin)

#%%
fig, axs = plt.subplots(nrows=3, ncols=3, figsize=(16, 8))
axs[0, 0].plot(time_grid * 1e6, ascan_pulse_echo_saturated)
# axs[0, 0].plot(time_grid * 1e6, ascan_pulse_echo_desat, color='r', lw=.5, alpha=1)
axs[1, 0].plot(time_grid * 1e6, ra)
axs[1, 0].plot(time_grid * 1e6, ra_desat, color='r', lw=.8)
axs[2, 0].plot(time_grid * 1e6, rb)
axs[2, 0].plot(time_grid * 1e6, rb_desat, color='r', lw=.8)

axs[0, 1].plot(time_grid * 1e6, ascan_through_transmission_saturated)
# axs[0, 1].plot(time_grid * 1e6, ascan_through_transmission_desat, color='r', lw=.5, alpha=1)
axs[1, 1].plot(time_grid * 1e6, t)
axs[1, 1].plot(time_grid * 1e6, t_desat, color='r', lw=.8)
axs[2, 1].plot(time_grid * 1e6, tprime)
axs[2, 1].plot(time_grid * 1e6, tprime_desat, color='r', lw=.8)

axs[0, 2].plot(time_grid * 1e6, ascan_ref_saturated)
# axs[0, 2].plot(time_grid * 1e6, ascan_ref_desat, color='r', lw=.5, alpha=1)
axs[1, 2].plot(time_grid * 1e6, t0)
axs[1, 2].plot(time_grid * 1e6, t0_desat, color='r', lw=.8)
plt.show(block=True)

#%%

# ra = ra_desat
# rb_desat = rb_desat
# t_desat = t_desat
# tprime_desat = tprime_desat
# t0_desat = t0_desat

#%%
# Apply FFT:
Tprime = np.fft.fft(tprime)
T = np.fft.fft(t)
T0 = np.fft.fft(t0)
Ra = np.fft.fft(ra)
Rb = np.fft.fft(rb)

#%%
# Tprime = np.conjugate(Tprime)
# T = np.conjugate(T)
# T0 = np.conjugate(T0)
# Ra = np.conjugate(Ra)
# Rb = np.conjugate(Rb)

#%%
plt.figure()
plt.plot(np.fft.fftshift(f) / 1e6, np.fft.fftshift(np.abs(T0) / np.nanmax(np.abs(T0))), label='T0')
plt.plot(np.fft.fftshift(f) / 1e6, np.fft.fftshift(np.abs(T) / np.nanmax(np.abs(T))), label='T')
plt.plot(np.fft.fftshift(f) / 1e6, np.fft.fftshift(np.abs(Tprime) / np.nanmax(np.abs(Tprime))), label='Tprime')
plt.plot(np.fft.fftshift(f) / 1e6, np.fft.fftshift(np.abs(Ra) / np.nanmax(np.abs(Ra))), label='Ra')
plt.plot(np.fft.fftshift(f) / 1e6, np.fft.fftshift(np.abs(Rb) / np.nanmax(np.abs(Rb))), label='Rb')
plt.xlim([MIN_FREQ / 1E6 - 2, MAX_FREQ / 1E6 + 2])
plt.grid()
plt.xticks(np.arange(0, 10, .5))
plt.legend()
plt.show(block=True)
#%%


# Evaluate the reflection coefficient based on the spectra of each signal:
r10_squared = (Tprime[positive] / T[positive]) / ((Tprime[positive] / T[positive]) - (Rb[positive] / Ra[positive]))
r10 = np.sqrt(r10_squared)
r01 = -r10

# Estimate the specimen propagation speed:
num = 2 * np.unwrap(np.angle(T[positive] * 1/T0[positive] * 1/(1 - r10_squared)))
den = np.unwrap(np.angle(Tprime[positive] / T[positive] / r10_squared))
c = c0 * (1 - num / den)

# Estimate the specimen width:
l = c/(2 * np.pi * f[positive]) * den * -1/2

# Estimate the specimen medium attenuation coefficient:
alpha = alpha0_water + 2/l * (np.log((np.abs(T[positive]) / np.abs(T0[positive]))) - np.log(np.abs(1 - np.square(r01))))

# Evaluate the reference (water) complex wavenumber:
k1 = (2 * np.pi * f[positive]) / c0 + 1j * (alpha0_water * f[positive]**2) / 2

# Evaluate the complex wavenumber concept:
k0 = (2 * np.pi * f[positive]) / c + 1j * (alpha * f[positive]**2)/2

# Estimate the specimen medium density:
rho = rho0 * k1 / k0 * (1 + r01) / (1 - r01)

#%%

plt.figure()
plt.plot(f[positive] / 1e6, c, 'o:', ms=2, lw=1, color='k')
plt.axhline(c0_est, ls='--', label='Expected Propagation Speed')
plt.xlabel("Frequency / (MHz)")
plt.xlim([0, 10])
plt.xticks(np.arange(0, 10, 3.5/2))
plt.ylim([0, c0_est * 1.2])
plt.axvline(fc / 1e6, ls='--', color='r', label="Transducer Central Frequency")
plt.legend()
plt.show()

#%%

plt.figure()
plt.plot(f[positive] / 1e6, l * 1e3, 'o:', ms=2, lw=1, color='k')
plt.axhline(specimen_width * 1e3, ls='--', label='Expected Specimen Width')
plt.xlabel("Frequency / (MHz)")
plt.xlim([0, 10])
plt.xticks(np.arange(0, 10, 3.5/2))
plt.ylim([0, 15])
plt.axvline(fc / 1e6, ls='--', color='r', label="Transducer Central Frequency")
plt.legend()
plt.title("Estimated Specimen Width")
plt.show()

#%%

plt.figure()
plt.plot(f[positive] / 1e6, alpha, 'o:', ms=2, lw=1, color='k')
plt.xlabel("Frequency / (MHz)")
plt.xlim([0, 10])
plt.xticks(np.arange(0, 10, 3.5/2))
plt.axvline(fc / 1e6, ls='--', color='r', label="Transducer Central Frequency")
plt.legend()
plt.title("Estimated Material Attenuation")
plt.show()

#%%

plt.figure()
plt.plot(f[positive] / 1e6, rho, 'o:', ms=2, lw=1, color='k')
plt.axhline(rho0_est, ls='--', label='Expected Density')
plt.xlabel("Frequency / (MHz)")
plt.ylim([0, rho0_est * 1.2])
plt.xlim([0, 10])
plt.xticks(np.arange(0, 10, 3.5/2))
plt.axvline(fc / 1e6, ls='--', color='r', label="Transducer Central Frequency")

# ax2 = plt.gca().twinx()
# ax2.plot((f[positive] / 1e6), (np.abs(Tprime[positive])), color='green')

plt.legend()
plt.title("Estimated Material Density")
plt.show()