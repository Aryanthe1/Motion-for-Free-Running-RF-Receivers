"""Item 1: candidate detectors for silent failures, all computable WITHOUT truth. Truth is used only to label runs.
SIMULATION. Random trajectory K = 9 (5 seeds x 400 runs) plus multipath cases. Writes results/wp3/detectors.json.
Labels: silent = integers right, not flagged, worst-target RMS > 5 x that run's bound; intfail = integers wrong and
not flagged (silent in hardware too); fine = integers right, not flagged, not silent."""
import os, sys, json
os.environ.setdefault("CPSFM_DEVICE", "gpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml, backend as B
from cpsfm import sim, solver, score, wp3

cfg = yaml.safe_load(open("config/wp3.yaml"))
base = {**cfg["base"], "runs": 400}

def collect(c, K, seed, estimated_geometry=True):
    rel = [a for a in wp3.targets(c) if a != 0]
    obs, truth = sim.simulate(c, K, seed, np.deg2rad(rel))
    est = solver.solve(obs, seed + 3)
    sc = score.score(est, truth)
    w = est["windows"][0]
    U, b = B.asnumpy(w["U"]), B.asnumpy(w["b"])
    good, amb, ms = sc["_good"], sc["_amb"], sc["_run_ms"]
    runs = len(good)
    tb = [score.crb(c, truth, True, r)[0] for r in (range(runs) if c["traj"] == "random" else [0])]
    tb = np.array([[np.inf] * len(rel) if v is None else v for v in tb]); tb = np.broadcast_to(tb, (runs, len(rel)))
    excess = (np.sqrt(ms) / tb).max(1)
    d = b - b.mean(1, keepdims=True); sv = np.linalg.svd(d, compute_uv=False)
    out = {"silent": good & (excess > wp3.SILENT), "intfail": ~good & ~amb, "flagged": amb, "fine": good & (excess <= wp3.SILENT),
           "residual_ratio": B.asnumpy(w["residual_ratio"]), "support": B.asnumpy(w["support"]).astype(float),
           "aspect_estimated": sv[:, 1] / sv[:, 0]}
    if estimated_geometry:                               # bound recomputed from the ESTIMATED directions and motion
        M = score.gauge_map(truth["u"], U)
        vals = []
        for r in range(runs):
            tr = {**truth, "u": U[r], "b": b[r:r + 1], "targets": truth["targets"] @ M[r].T}
            v = score.crb(c, tr, True)[0]
            vals.append(np.inf if v is None else max(v))
        out["bound_estimated"] = np.array(vals)
    return out

parts = [collect({**base, "traj": "random"}, 9, cfg["seed"] + 9 + 1000 * j) for j in range(5)]
R = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
n = len(R["fine"])
res = {"random_K9": {"runs": n, "fine": int(R["fine"].sum()), "silent": int(R["silent"].sum()), "unflagged_integer_failures": int(R["intfail"].sum()),
                     "flagged": int(R["flagged"].sum())}}
print(res["random_K9"])
fine = R["fine"]; bad = R["silent"] | R["intfail"]
res["random_K9"]["distribution_on_fine_runs"] = {k: {"p50": float(np.median(R[k][fine])), "p99": float(np.percentile(R[k][fine], 99)), "p99.9": float(np.percentile(R[k][fine], 99.9))}
                                                 for k in ("residual_ratio", "bound_estimated")}
rules = {"residual_ratio > 1.3": R["residual_ratio"] > 1.3, "residual_ratio > 1.5": R["residual_ratio"] > 1.5, "residual_ratio > 2": R["residual_ratio"] > 2,
         "support < 2 (of 40 starts)": R["support"] < 2, "support < 5": R["support"] < 5,
         "estimated aspect ratio < 0.05": R["aspect_estimated"] < 0.05, "estimated aspect ratio < 0.1": R["aspect_estimated"] < 0.1,
         "estimated bound > 1 deg": R["bound_estimated"] > 1.0, "estimated bound > 2 deg": R["bound_estimated"] > 2.0}
rules["residual_ratio > 1.5 OR estimated bound > 1 deg"] = rules["residual_ratio > 1.5"] | rules["estimated bound > 1 deg"]
res["random_K9"]["rules"] = {}
for name, f in rules.items():
    row = {"silent_caught": f"{int((f & R['silent']).sum())}/{int(R['silent'].sum())}", "intfail_caught": f"{int((f & R['intfail']).sum())}/{int(R['intfail'].sum())}",
           "false_alarm_on_fine": float((f & fine).sum() / fine.sum())}
    res["random_K9"]["rules"][name] = row
    print(f"{name:48s} silent {row['silent_caught']:6s} intfail {row['intfail_caught']:6s} false alarm {row['false_alarm_on_fine']:.4f}")
print("silent runs: residual ratio", np.round(R["residual_ratio"][R["silent"]], 2).tolist(), "support", R["support"][R["silent"]].tolist())
print("             estimated aspect", np.round(R["aspect_estimated"][R["silent"]], 3).tolist(), "estimated bound", np.round(R["bound_estimated"][R["silent"]], 2).tolist())
# does the residual test see multipath and other unmodelled errors?
res["other_cases"] = {}
for name, over in [("nominal", {}), ("stress_minus80", {"noise_boost_db": 21.9}), ("mp_35dB", {"multipath_db": -35}), ("mp_20dB_timing", {"multipath_db": -20}), ("lab_range", {"range_m": "lab"})]:
    for K in (5, 9):
        o = collect({**base, **over}, K, cfg["seed"] + K, estimated_geometry=False)
        row = {"fine": float(o["fine"].mean()), "silent": float(o["silent"].mean()), "unflagged_integer_failures": float(o["intfail"].mean()),
               "residual_ratio_median": float(np.median(o["residual_ratio"])), "residual_over_1.5": float((o["residual_ratio"] > 1.5).mean())}
        res["other_cases"][f"{name}_K{K}"] = row
        print(f"{name:16s} K{K}: silent {row['silent']:.3f} intfail {row['unflagged_integer_failures']:.3f} | residual ratio median {row['residual_ratio_median']:.2f}, > 1.5 in {row['residual_over_1.5']:.3f}")
json.dump(res, open("results/wp3/detectors.json", "w"), indent=1)
