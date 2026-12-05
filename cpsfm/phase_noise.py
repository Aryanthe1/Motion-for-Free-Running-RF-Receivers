"""Oscillator phase noise fitted to the published ADALM-PLUTO L(f) measurement.

Source: https://wiki.analog.com/university/tools/pluto/users/phase_noise (page approved 10 Jun 2019).
Spot-noise tables printed on its two R&S FSWP captures, carrier 502.0007 MHz, dBc/Hz.
S_phi(f) = 2*10^(L/10) = sum_i c_i f^-i; scaled to another carrier by (fc/502.0007 MHz)^2 (ASSUMPTION; treat the scaled level as a +-5 dB band, because
noise outside the synthesiser's loop bandwidth need not scale with the multiplication ratio).
"""
import numpy as np
from scipy.optimize import least_squares
import backend as B

SOURCE = "https://wiki.analog.com/university/tools/pluto/users/phase_noise"
FC_MEAS = 502.0007e6
SPOTS_CLOSE = [(0.1, -17.32), (1, -41.50), (10, -70.39), (100, -97.14), (1e3, -109.44), (1e4, -118.22), (1e5, -121.98)]
SPOTS_WIDE = [(100, -97.56), (1e3, -110.01), (1e4, -118.22), (1e5, -121.89), (1e6, -131.90), (1e7, -138.61)]
# printed but not fitted: 50 MHz -158.96, 100 MHz -159.27 (beyond half the 40 MS/s sample rate)
NAMES = {4: "random-walk FM", 3: "flicker FM", 2: "white FM", 1: "flicker PM", 0: "white PM"}

def fit():
    """Least squares in dB with non-negative coefficients (searched as log10)."""
    f, L = np.array(SPOTS_CLOSE + SPOTS_WIDE).T
    A = np.stack([f ** -float(i) for i in range(5)], 1)
    res = lambda x: 10 * np.log10(A @ 10 ** x / 2) - L
    x = least_squares(res, [-13, -8, -6, -5, -8], bounds=(-30, 2)).x
    c = 10 ** x
    return c

COEF = fit()

def S_phi(f, fc, boost_db=0.0):
    """One-sided PSD (rad^2/Hz) of one device's phase noise at carrier fc."""
    f = np.asarray(f, float)
    return sum(c * f ** -float(i) for i, c in enumerate(COEF)) * (fc / FC_MEAS) ** 2 * 10 ** (boost_db / 10)

M = 2 ** 19                                              # grid length: 52 s at 0.1 ms, lowest bin 0.019 Hz
_cache = {}

def grid_spectrum(dt, Tb, fc, boost_db):
    """Two-sided spectrum of the burst-AVERAGED phase (average over Tb) sampled every dt, aliases folded."""
    key = (dt, Tb, fc, boost_db)
    if key not in _cache:
        f = np.fft.fftfreq(M, dt); P = np.zeros(M)
        for k in range(-60, 61):
            g = np.maximum(np.abs(f + k / dt), 1 / (M * dt))
            P += S_phi(g, fc, boost_db) / 2 * np.sinc(g * Tb) ** 2
        _cache[key] = P
    return _cache[key]

def cov_lags(dt, Tb, fc, boost_db):
    """C[m] = covariance of burst-averaged phase at lag m*dt, one device (rad^2)."""
    return np.fft.ifft(grid_spectrum(dt, Tb, fc, boost_db)).real / dt

def sample(g, runs, devices, idx, dt, Tb, fc, boost_db, chunk=16):
    """(runs, devices, len(idx)) burst-averaged phase at grid indices idx. Exact for cov_lags."""
    xp = B.xp
    amp = xp.asarray(np.sqrt(grid_spectrum(dt, Tb, fc, boost_db) / (M * dt)))
    idx = xp.asarray(idx); out = []
    for s in range(0, runs, chunk):
        r = min(chunk, runs - s)
        z = g.standard_normal((r, devices, M)) + 1j * g.standard_normal((r, devices, M))
        out.append((xp.fft.ifft(z * amp, axis=2).real * M)[:, :, idx])
    return xp.concatenate(out)

def burst_bin_amplitude(ntot, fs, fc, boost_db):
    """irfft amplitudes for the zero-mean fluctuation INSIDE a burst (offsets fs/ntot and up)."""
    f = np.fft.rfftfreq(ntot, 1 / fs)
    a = np.zeros_like(f)
    a[1:-1] = np.sqrt(S_phi(f[1:-1], fc, boost_db) * fs / ntot) * ntot / 2
    return a.astype(np.float32)
