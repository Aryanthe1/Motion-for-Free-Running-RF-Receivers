"""Inputs to the WP3 slot-spacing and phase-noise decisions (SIMULATION; not the WP3 simulator)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("CPSFM_DEVICE", "gpu")
import numpy as np, backend as B
from cpsfm import stage_a as sa

M, SEED, SNR, BW, FC, K = 100000, 21, 20, 20e6, 915e6, 5
cfo = {}
for name in ["none", "mild"]:
    S, occ = sa.make_preamble(BW, SEED); g = B.rng(SEED); err = []
    for _ in range(M // 5000):
        r, tr = sa.bursts(S, occ, 5000, g, SNR, sa.MP[name])
        err.append(B.asnumpy(sa.estimate(r, S, occ)[2] - tr["cfo"]))
    cfo[name] = float(np.concatenate(err).std())
# residual after correcting slot k=K by the CFO difference averaged over K+1 slots (independent errors assumed)
slot = {f"{n}_{d*1e3:g}ms": float(360 * np.sqrt(2) * s / np.sqrt(K + 1) * K * d) for n, s in cfo.items() for d in [1e-4, 1e-3]}
# relative phase wander between two receivers over lag tau: 360 fc tau sigma_y(tau) sqrt(2)
pn = {}
for kind, expo in [("white_FM", -0.5), ("random_walk_FM", 0.5)]:
    for s1 in [1e-10, 1e-9]:
        for tau in [1e-3, 1e-2]:
            pn[f"{kind}_adev1s={s1:g}_tau={tau*1e3:g}ms"] = float(360 * FC * tau * s1 * tau**expo * np.sqrt(2))
os.makedirs("results/wp3", exist_ok=True)
json.dump({"SIMULATION": True, "bursts": M, "seed": SEED, "snr_db": SNR, "bw_Hz": BW, "fc_Hz": FC, "K": K,
           "burst_cfo_error_sd_Hz": cfo, "slot_correction_residual_deg": slot,
           "phase_wander_deg_analytic_order_of_magnitude": pn},
          open("results/wp3/precheck.json", "w"), indent=1)
print("CFO sd Hz", {k: round(v, 1) for k, v in cfo.items()})
print("slot residual deg", {k: round(v, 1) for k, v in slot.items()})
for k, v in pn.items(): print(k, f"{v:.3g} deg")
