"""Simulated E1: static double-differenced integer fixing.
2 receivers, 5 emitters (emitter 1 = reference), every receiver-emitter link gets its own multipath draw.
Receiver oscillator terms are common to all emitters at one receiver and cancel exactly in the double
difference here (simultaneous bursts); slot drift is left for stage B.
Integer fix is correct when |fc * DD_delay_error - DD_phase_error / 2pi| < 0.5 cycle.
"""
import numpy as np, json
from sigsim import errors

K, R, T = 5, 2, 2000
MP = {"none": None,
      "mild":   (1, (-20, -12), (3e-9, 30e-9)),
      "strong": (2, (-10, -4),  (3e-9, 50e-9))}
out = []
for mpname, mp in MP.items():
    for B in [2e6, 5e6, 10e6, 20e6]:
        eph, eta = [], []
        for c in range(5):                               # chunks of 400 trials
            p, t, _ = errors(B, 400 * K * R, 20, mp, seed=hash((mpname, B, c)) % 2**32)
            eph.append(p); eta.append(t)
        eph = np.concatenate(eph).reshape(T, K, R); eta = np.concatenate(eta).reshape(T, K, R)
        sd_p = eph[:, :, 0] - eph[:, :, 1]; sd_t = eta[:, :, 0] - eta[:, :, 1]
        dd_p = np.angle(np.exp(1j * (sd_p[:, 1:] - sd_p[:, :1]))).ravel()
        dd_t = (sd_t[:, 1:] - sd_t[:, :1]).ravel()
        row = {"multipath": mpname, "B_MHz": B / 1e6,
               "dd_phase_sd_deg": float(np.rad2deg(dd_p.std())),
               "dd_delay_sd_ps": float(dd_t.std() * 1e12)}
        for fc in [915e6, 433e6]:
            e = fc * dd_t - dd_p / (2 * np.pi)
            row[f"fix_{int(fc/1e6)}"] = float(np.mean(np.abs(e) < 0.5))
        out.append(row)
        print(f"{mpname:6s} B={B/1e6:4.0f} MHz  DD phase sd {row['dd_phase_sd_deg']:6.2f} deg  DD delay sd {row['dd_delay_sd_ps']:8.1f} ps"
              f"  correct fixes: 915 MHz {row['fix_915']*100:6.2f}%   433 MHz {row['fix_433']*100:6.2f}%")
json.dump(out, open("e1_out.json", "w"), indent=1)
