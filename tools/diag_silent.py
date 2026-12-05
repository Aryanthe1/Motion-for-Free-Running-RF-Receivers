"""Item 1: the silent failure in the random-trajectory K = 9 case (run 225 of 400). SIMULATION.
Is it motion degeneracy? A second basin? Which solver stage goes wrong? Writes results/wp3/diag_silent.json."""
import os, sys, json
os.environ.setdefault("CPSFM_DEVICE", "gpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml, backend as B
from cpsfm import sim, solver, score, wp3

cfg = yaml.safe_load(open("config/wp3.yaml"))
c = {**cfg["base"], "runs": 400, "traj": "random"}
K, seed, RUN = 9, cfg["seed"] + 9, 225
rel = [a for a in wp3.targets(c) if a != 0]
obs, truth = sim.simulate(c, K, seed, np.deg2rad(rel))
xp = B.xp
est = solver.solve(obs, seed + 3)
sc = score.score(est, truth)
good = sc["_good"]
out = {"run": RUN, "runs": 400, "good": int(good.sum()), "flagged_ambiguous_run": bool(B.asnumpy(est["windows"][0]["amb"])[RUN]), "run_counted_good": bool(good[RUN])}

# ---- motion of the failing run against the others
def metrics(b):
    d = b - b.mean(0); s = np.linalg.svd(d, compute_uv=False)
    p = s**2 / (s**2).sum()
    ang = np.unwrap(np.arctan2(b[:, 1], b[:, 0]))
    chg = b - b[0]
    return {"aspect_min_over_max": s[1] / s[0], "effective_rank": float(np.exp(-(p * np.log(p + 1e-30)).sum())),
            "angle_subtended_deg": float(np.rad2deg(ang.max() - ang.min())), "extent_minor_m": float(s[1] / np.sqrt(len(b))),
            "extent_major_m": float(s[0] / np.sqrt(len(b))), "radial_variance_fraction": float(((d @ (b.mean(0) / np.linalg.norm(b.mean(0))))**2).sum() / (d**2).sum()),
            "min_separation_m": float(np.linalg.norm(b, axis=1).min())}
M = [metrics(truth["b"][r]) for r in range(400)]
others = np.array([r for r in range(400) if good[r] and r != RUN])
out["motion"] = {}
for k in M[0]:
    v = np.array([M[r][k] for r in others]); x = M[RUN][k]
    out["motion"][k] = {"failing_run": float(x), "others_median": float(np.median(v)), "others_p1": float(np.percentile(v, 1)),
                        "others_p99": float(np.percentile(v, 99)), "percentile_of_failing_run": float(100 * (v < x).mean())}
bnd = np.array([max(score.crb(c, truth, True, r)[0]) for r in range(400)])
out["bound_worst_target_deg"] = {"failing_run": float(bnd[RUN]), "others_median": float(np.median(bnd[others])), "others_p99": float(np.percentile(bnd[others], 99)),
                                 "others_max": float(bnd[others].max()), "rank_of_400_largest_first": int((bnd > bnd[RUN]).sum() + 1)}

# ---- stage by stage
dd, tdd = solver.double_differences(obs)
dd, tdd, flags = solver.unwrap_and_align(dd, tdd, obs)
KAP = 2 * np.pi * obs["fc_Hz"] / 3e8
y = solver._y(dd / KAP)
yc = y - y.mean(1, keepdims=True)
G = yc.swapaxes(1, 2) @ yc
trG = float(xp.trace(G[RUN])); G1 = G[RUN:RUN + 1] / trG
L = solver._sqrt(G1)

def cost_of(U, L_):
    V = solver._V(U); Vt = V.swapaxes(1, 2)
    r = L_ - V @ (xp.linalg.solve(Vt @ V + 1e-12 * xp.eye(3), Vt) @ L_)
    return (r**2).sum((1, 2))
ut = xp.asarray(truth["u"])[None]
U40 = est["windows"][0]
Us, amb, _ = solver.solve_directions(y, 2, 40, 80, seed + 3)
def dirs_err(U):
    M_ = score.gauge_map(truth["u"], B.asnumpy(U))
    d = np.einsum("rij,kj->rki", M_, truth["u"])
    return np.rad2deg(np.arccos(np.clip((B.asnumpy(U) * d).sum(2), -1, 1)))
Ut_fit, ct_fit = solver.lm(xp.asarray(truth["u"])[None], L, 200)
out["stage1_integer_free"] = {"cost_solution": float(cost_of(Us[RUN:RUN + 1], L)[0]), "cost_at_truth": float(cost_of(ut, L)[0]),
    "cost_min_started_at_truth": float(ct_fit[0]), "dir_err_solution_deg": np.round(dirs_err(Us[RUN:RUN + 1])[0], 2).tolist(),
    "dir_err_truth_start_deg": np.round(dirs_err(Ut_fit)[0], 2).tolist()}
out["after_integers_and_refinement"] = {"dir_err_deg": np.round(dirs_err(U40["U"][RUN:RUN + 1])[0], 2).tolist()}

# ---- multi-start on that geometry: 50 starts (several seeds) and 2000 starts
def multistart(starts, s):
    g = np.random.default_rng(s).standard_normal((starts, K, 2))
    U0 = xp.asarray(g / np.linalg.norm(g, axis=2, keepdims=True))
    U, cost = solver.lm(U0, xp.repeat(L, starts, 0), 200)
    cost = B.asnumpy(cost); order = np.argsort(cost)
    gram = B.asnumpy(U @ U.swapaxes(1, 2))
    basins = []                                           # (cost, count, representative index), gauge-invariant clustering
    for i in order:
        for bs in basins:
            if np.abs(gram[i] - gram[bs[2]]).max() < 0.1:
                bs[1] += 1; break
        else:
            basins.append([float(cost[i]), 1, int(i)])
    err = dirs_err(U)
    return {"starts": starts, "n_basins": len(basins), "basins_best_first": [{"cost_over_best": b_[0] / basins[0][0], "starts": b_[1],
            "max_dir_err_deg": float(err[b_[2]].max())} for b_ in basins[:5]], "best_cost": basins[0][0]}
out["multistart"] = [multistart(50, s) for s in range(5)] + [multistart(2000, 99)]
json.dump(out, open("results/wp3/diag_silent.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "multistart"}))
for m in out["multistart"]:
    print(m["starts"], "starts:", m["n_basins"], "basins; ", [(round(b["cost_over_best"], 2), b["starts"], round(b["max_dir_err_deg"], 1)) for b in m["basins_best_first"][:4]], "best cost", m["best_cost"])
