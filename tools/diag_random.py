"""Random trajectory, K = 9: look at runs one by one, including failures that the success flags miss.
SIMULATION. Writes results/wp3/diag_random.json."""
import os, sys, json
os.environ.setdefault("CPSFM_DEVICE", "gpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml, backend as B
from cpsfm import sim, solver, score, wp3
cfg = yaml.safe_load(open("config/wp3.yaml"))
c = {**cfg["base"], "runs": 400, "traj": "random"}
K = 9; seed = cfg["seed"] + K
rel = [a for a in wp3.targets(c) if a != 0]
obs, truth = sim.simulate(c, K, seed, np.deg2rad(rel))
est = solver.solve(obs, seed + 3)
r = score.score(est, truth)
good, ms = r["_good"], r["_run_ms"]
w = ms.max(1)
order = np.argsort(-w * good)[:6]
bnd = np.array([score.crb(c, truth, True, i)[0] for i in range(400)])
U = B.asnumpy(est["windows"][0]["U"]); M = score.gauge_map(truth["u"], U)
dirs = np.einsum("rij,kj->rki", M, truth["u"])
derr = np.rad2deg(np.arccos(np.clip((U * dirs).sum(2), -1, 1)))
print("runs", 400, "good", int(good.sum()), "int_ok&amb or fail:", int((~good).sum()))
for i in order:
    t = int(ms[i].argmax())
    print(f"run {i}: worst rms {np.sqrt(ms[i,t]):.2f} deg at target {rel[t]}, bound there {bnd[i,t]:.2f}, ratio {np.sqrt(ms[i,t])/bnd[i,t]:.1f}, max reference direction error {derr[i].max():.2f} deg")
t60 = rel.index(60); tw = int(np.argmax(np.sqrt((ms[good]).mean(0)) / np.sqrt((bnd[good]**2).mean(0))))
ratio = np.sqrt(ms[good] / bnd[good]**2)
print("per-run, per-target err/bound over good runs: median", round(float(np.median(ratio)), 3), "99th pct", round(float(np.percentile(ratio, 99)), 2), "share of runs with any target > 3x:", round(float((ratio.max(1) > 3).mean()), 4))
bad = np.where(good)[0][ratio.max(1) > 3]
print("runs above 3x:", len(bad), "| their max reference direction error (deg):", np.round(derr[bad].max(1), 2)[:8].tolist())
for tname, tt in (("worst-ratio target", tw), ("60 deg", t60)):
    keep = good.copy(); keep[bad] = False
    print(tname, rel[tt], "cond rms", round(float(np.sqrt(ms[good, tt].mean())), 3), "without those runs", round(float(np.sqrt(ms[keep, tt].mean())), 3), "bound", round(float(np.sqrt((bnd[keep, tt]**2).mean())), 3))

t165 = tw
json.dump({"runs": 400, "good_runs": int(good.sum()), "median_err_over_bound_good": float(np.median(ratio)),
    "p99_err_over_bound_good": float(np.percentile(ratio, 99)), "good_runs_above_3x": int(len(bad)),
    "their_max_reference_direction_error_deg": derr[bad].max(1).tolist(), "their_bound_deg_worst": bnd[bad].max(1).tolist(),
    "typical_run_bound_deg_median_of_worst_target": float(np.median(bnd[good].max(1))),
    "cond_rms_60deg": float(np.sqrt(ms[good, t60].mean())), "cond_rms_60deg_without": float(np.sqrt(ms[keep, t60].mean())),
    "bound_60deg_without": float(np.sqrt((bnd[keep, t60]**2).mean())), "worst_ratio_target": rel[tw],
    "cond_rms_worst": float(np.sqrt(ms[good, tw].mean())), "cond_rms_worst_without": float(np.sqrt(ms[keep, tw].mean())),
    "bound_worst_without": float(np.sqrt((bnd[keep, tw]**2).mean()))}, open("results/wp3/diag_random.json", "w"), indent=1)
