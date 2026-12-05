# How weak must a single reflection (3-30 ns excess delay) be for integer fixing at 20 MHz and 10 MHz?
import numpy as np, json
from sigsim import errors
K, R, T = 5, 2, 1200
out = []
for B in [10e6, 20e6]:
    for g in [-35, -30, -25, -20, -15]:
        p, t, _ = errors(B, T*K*R, 20, (1, (g, g), (3e-9, 30e-9)), seed=abs(hash((B, g))) % 2**32)
        p = p.reshape(T, K, R); t = t.reshape(T, K, R)
        sp = p[:, :, 0]-p[:, :, 1]; st = t[:, :, 0]-t[:, :, 1]
        dp = np.angle(np.exp(1j*(sp[:, 1:]-sp[:, :1]))).ravel(); dt = (st[:, 1:]-st[:, :1]).ravel()
        r = {"B_MHz": B/1e6, "reflection_db": g, "dd_phase_sd_deg": float(np.rad2deg(dp.std())), "dd_delay_sd_ps": float(dt.std()*1e12)}
        for fc in [915e6, 433e6]:
            r[f"fix_{int(fc/1e6)}"] = float(np.mean(np.abs(fc*dt - dp/(2*np.pi)) < 0.5))
        out.append(r)
        print(f"B={B/1e6:3.0f} MHz reflection {g:4d} dB: DD phase {r['dd_phase_sd_deg']:5.2f} deg, DD delay {r['dd_delay_sd_ps']:7.1f} ps, fixes 915 {r['fix_915']*100:6.2f}%  433 {r['fix_433']*100:6.2f}%")
json.dump(out, open("e1_mpsweep.json", "w"), indent=1)
