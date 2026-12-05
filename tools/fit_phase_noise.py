"""Writes results/wp3/phase_noise_fit.json (fit of the published curve and what it implies)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cpsfm import phase_noise as P

f, L = np.array(P.SPOTS_CLOSE + P.SPOTS_WIDE).T
res = 10 * np.log10(P.S_phi(f, P.FC_MEAS) / 2) - L
g = np.logspace(-2, 4, 200000)
def adev(tau, fc):                                       # sigma_y^2 = int S_y 2 sin^4(pi f tau)/(pi f tau)^2 df
    return float(np.sqrt(np.trapezoid(P.S_phi(g, fc) * (g / fc) ** 2 * 2 * np.sin(np.pi * g * tau) ** 4 / (np.pi * g * tau) ** 2, g)))
d = {"source": P.SOURCE, "carrier_measured_Hz": P.FC_MEAS, "spots_close_dBc_Hz": P.SPOTS_CLOSE, "spots_wide_dBc_Hz": P.SPOTS_WIDE,
     "coefficients_S_phi_at_502MHz": {P.NAMES[i]: float(c) for i, c in enumerate(P.COEF)},
     "residual_dB": [[float(a), float(b)] for a, b in zip(f, res)],
     "rms_residual_dB": float(np.sqrt(np.mean(res ** 2))), "max_abs_residual_dB": float(np.abs(res).max()),
     "fit_L_at_915MHz": {f"{o:g}": float(10 * np.log10(P.S_phi(o, 915e6) / 2)) for o in (10, 100, 1000, 10000, 100000)},
     "implied_adev": {f"{t:g}s": adev(t, 915e6) for t in (0.001, 0.01, 0.1, 1.0)}}
os.makedirs("results/wp3", exist_ok=True)
json.dump(d, open("results/wp3/phase_noise_fit.json", "w"), indent=1)
for k in ("coefficients_S_phi_at_502MHz", "rms_residual_dB", "max_abs_residual_dB", "fit_L_at_915MHz", "implied_adev"):
    print(k, d[k])
print("residuals", [(a, round(b, 1)) for a, b in d["residual_dB"]])
