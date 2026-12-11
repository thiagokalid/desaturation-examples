from framework import file_m2k
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Tuple
from scipy.signal.windows import tukey
from framework.post_proc import envelope
from pipe_lens.transducer import Transducer
from pipe_lens.types import Solid, Fluid
from pipe_lens.simulator.bulkwave_physics import compute_tension_reflection_coefficient, compute_tension_transmission_coefficient

steel = Solid(cp=5911, cs=2950, density=7850)
water = Fluid(cp=1483, density=997)

c0 = 1483
alpha0_norm = 4.38e-14
rho0 = 997
fs = 125e6

#%


time_grid = np.arange(0, 100e-6, 1/fs)

dt = 1/fs
N = len(time_grid)
f = np.fft.fftfreq(N, d=dt)
positive = f > 0
omega = 2 * np.pi * f
domega = 2 * np.pi / (N * dt)



#
transducer = Transducer()
pulse = transducer.compute_freq_domain_response(2 * np.pi * f)

#
R01 = compute_tension_reflection_coefficient(0, 0, water, steel)
R10 = compute_tension_reflection_coefficient(0, 0, steel, water)
T10 = compute_tension_transmission_coefficient(0, 0, steel, water)
T01 = compute_tension_transmission_coefficient(0, 0, water, steel)

h = 5e-3
D = 43.08e-3
l = 37.08e-3


#
c0 = water.cp
c1 = steel.cp
k0 = 2 * np.pi * f / c0
k1 = 2 * np.pi * f / c1

# # Window each signal according to pre-defined gates:
Ra = R01 * np.exp(-1j * k0 * 2 * h) * pulse
Rb = T01 * R10 * T10 * np.exp(-1j * k0 * 2 * h - 1j * k1 * 2 * l) * pulse
T =  T01 * T10 * np.exp(-1j * k0 * (D - l) - 1j * k1 * l) * pulse
T0 = np.exp(-1j * k0 * D) * pulse
Tprime = T01 * R10 * R10 * T10 * np.exp(-1j * k0 * (D - l) - 1j * k1 * 3 * l) * pulse

ra = np.real(np.fft.ifft(Ra))
rb = np.real(np.fft.ifft(Rb))
t = np.real(np.fft.ifft(T))
t0 = np.real(np.fft.ifft(T0))
tprime = np.real(np.fft.ifft(Tprime))

plt.figure()
plt.plot(time_grid * 1e6, ra)
plt.plot(time_grid * 1e6, rb)
plt.show()

plt.figure()
plt.plot(time_grid * 1e6, t, label=r'$T(t)$')
plt.plot(time_grid * 1e6, t0, label=r'$T_0(t)$')
plt.plot(time_grid * 1e6, tprime, label=r'$TT(t)$')
plt.legend()

#%%

r10_squared = (Tprime / T) / ((Tprime / T) - (Rb / Ra))
r10 = -np.sqrt(r10_squared)
r01 = -r10

# Estimate the specimen propagation speed:
num = 2 * np.unwrap(np.angle(T[positive] * 1/T0[positive] * 1/(1 - r10_squared[positive])))
den = np.unwrap(np.angle(Tprime[positive] / T[positive] / r10_squared[positive]))
c = c0 * (1 - num / den)



plt.figure()
plt.plot(f[positive] / 1e6, c)
plt.axhline(c1, color='k', linestyle='--')
plt.ylim([5800, 6000])

# Estimate the specimen width:
    l_est = c / (2 * np.pi * f[positive]) * phase_paper


plt.figure()
plt.plot(f[positive] / 1e6, l_est * 1e3)
plt.axhline(l * 1e3, color='k', linestyle='--')
plt.ylim([0, 50])