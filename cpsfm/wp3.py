"""One WP3 case: generate, solve (observables only), then score."""
import time, numpy as np, backend as B
from cpsfm import sim, solver, score, bound_raw

def targets(c):
    """Relative target angles from emitter 1 (2D, degrees); index 0.. in the results."""
    return list(range(-165, 181, 15)) if c["D"] == 2 else list(range(8))

def run_case(c, K, seed):
    t0 = time.time()
    rel = targets(c)
    obs, truth = sim.simulate(c, K, seed, np.deg2rad(rel) if c["D"] == 2 else rel)
    if c["D"] == 2:
        keep = [i for i, a in enumerate(rel) if a != 0]
        rel = [rel[i] for i in keep]; truth["targets"] = truth["targets"][keep]; truth["dd_target"] = truth["dd_target"][:, :, keep]
    tape = None
    if c["prior"] == "tape":                             # tape = true start separation, 1 cm measurement error
        tape = np.linalg.norm(truth["b"][:, 0], axis=1) + 0.01 * np.random.default_rng(seed + 7).standard_normal(c["runs"])
    est = solver.solve(obs, seed + 3, prior=c["prior"], tape_len=tape, window=c["window"], half=c["timing_half_m"])
    res = score.score(est, truth, c["timing_half_m"])
    good, run_ms = res.pop("_good"), res.pop("_run_ms")  # (R,), (R,T) mean square error per run, deg^2
    ok_prior = [float(np.median(np.linalg.norm(B.asnumpy(w["b"].mean(1)) - B.asnumpy(w["b_timing"]), axis=1))) for w in est["windows"]]
    ok_mask = good
    for key, wander in (("crb_awgn_deg", False), ("crb_full_deg", True)):
        runs = range(c["runs"]) if c["traj"] == "random" else [0]
        vals = [score.crb(c, truth, wander, r) for r in runs]; sig = vals[0][1]
        fin = [v for v, _ in vals if v is not None]
        res[key] = np.sqrt((np.array(fin)**2).mean(0)).tolist() if fin else None
        if key == "crb_full_deg":
            res["crb_full_ok_deg"] = res[key]            # bound over the successful runs' own geometries
            if c["traj"] == "random":
                ok_ = np.array([v for (v, _), g_ in zip(vals, ok_mask) if g_ and v is not None])
                res["crb_full_ok_deg"] = np.sqrt((ok_**2).mean(0)).tolist()
                have = [r for r, (v, _) in enumerate(vals) if ok_mask[r] and v is not None]
                ratio = run_ms[have] / np.array([vals[r][0] for r in have])**2
                res["normalised_rms_ok"] = float(np.sqrt(ratio.mean()))
                med = lambda sel: float(np.median([np.sqrt(np.mean(np.square(vals[r][0]))) for r in range(len(vals)) if sel[r] and vals[r][0] is not None])) if sel.any() else None
                res["median_run_bound_ok_failed_deg"] = [med(ok_mask), med(~ok_mask)]
    res["budget_deg"] = score.crb(c, truth, True, budget=True)[0] if c["mode"] == "fdma" else None
    res["cdop"] = None if res["crb_awgn_deg"] is None else [v / np.rad2deg(sig) for v in res["crb_awgn_deg"]]
    res["crb_raw_deg"] = None
    if c["D"] == 2 and c["mode"] == "tdma":             # raw-data bound has no clock-offset model
        vals = [bound_raw.crb(c, truth, sig, r) for r in (range(8) if c["traj"] == "random" else [0])]
        good = [v for v in vals if v is not None]
        res["crb_raw_deg"] = np.sqrt((np.array(good)**2).mean(0)).tolist() if good else None
    res.update(K=K, seed=seed, case=c, target_rel_deg=rel, burst_sd_phase_deg=float(np.rad2deg(sig)),
               timing_prior_minus_final_m=float(np.median(ok_prior)), wall_s=time.time() - t0)
    return res
