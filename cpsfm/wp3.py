"""One WP3 case: generate, solve (observables only), then score."""
import time, numpy as np, backend as B
from cpsfm import sim, solver, score, bound_raw

def targets(c):
    """Relative target angles from emitter 1 (2D, degrees); index 0.. in the results."""
    return list(range(-165, 181, 15)) if c["D"] == 2 else list(range(8))

SILENT = 5.0       # a "successful" run is a SILENT FAILURE if its RMS error exceeds this x its own bound at any target

def detector_counts(int_ok, amb, excess, white, aspect):
    """Counts of failures and of what the no-truth detectors catch. A FAILURE is judged against truth: wrong
    integers, or worst-target RMS above SILENT x the run's own bound. The detectors see none of that."""
    wrong_dir = excess > SILENT
    fail = ~int_ok | wrong_dir
    det = {"flag": amb, "prescreen": aspect < solver.PRESCREEN_ASPECT, "whiteness": white > solver.WHITENESS_MAX}
    det["prescreen_or_whiteness"] = det["prescreen"] | det["whiteness"]
    det["any"] = det["prescreen_or_whiteness"] | det["flag"]
    kinds = {"wrong_integers_flagged": ~int_ok & amb, "wrong_integers_unflagged": ~int_ok & ~amb,
             "wrong_directions_flagged": int_ok & amb & wrong_dir, "wrong_directions_silent": int_ok & ~amb & wrong_dir}
    n = lambda a: int(a.sum())
    return {"runs": len(fail), "failures": n(fail), "kinds": {k: n(v) for k, v in kinds.items()},
            "caught": {k: n(v & fail) for k, v in det.items()}, "false_alarms": {k: n(v & ~fail) for k, v in det.items()},
            "caught_by_kind": {k: {j: n(det[k] & kinds[j]) for j in kinds} for k in det}}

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
    est = solver.solve(obs, seed + 3, prior=c["prior"], tape_len=tape, window=c["window"], half=c["timing_half_m"],
                       use_arrival=c.get("use_arrival", True))
    res = score.score(est, truth, c["timing_half_m"])
    good, run_ms = res.pop("_good"), res.pop("_run_ms")  # (R,), (R,T) mean square error per run, deg^2
    amb, int_ok = res.pop("_amb"), res.pop("_intok")
    res["success"] = float(good.mean())                  # integers correct and not flagged
    res["unflagged_integer_failures"] = float((~good & ~amb).mean())     # nothing would tell you in hardware
    ok_prior = [float(np.median(np.linalg.norm(B.asnumpy(w["b"].mean(1)) - B.asnumpy(w["b_timing"]), axis=1))) for w in est["windows"]]
    ok_mask = good
    res["silent"] = res["detectors"] = None
    for key, wander in (("crb_awgn_deg", False), ("crb_full_deg", True)):
        runs = range(c["runs"]) if c["traj"] == "random" else [0]
        vals = [score.crb(c, truth, wander, r) for r in runs]; sig = vals[0][1]
        fin = [v for v, _ in vals if v is not None]
        res[key] = np.sqrt((np.array(fin)**2).mean(0)).tolist() if fin else None
        if key == "crb_full_deg" and fin:
            per_run = np.full((c["runs"], len(truth["targets"])), np.nan)
            for r_, (v, _) in enumerate(vals if len(vals) > 1 else vals * c["runs"]):
                if v is not None:
                    per_run[r_] = v
            excess = np.nan_to_num(np.sqrt(run_ms) / per_run, nan=np.inf).max(1)         # worst target, per run
            res["silent"] = {f"{f:g}x": float((good & (excess > f)).mean()) for f in (3.0, SILENT, 10.0)}
            w = est["windows"]
            white = np.max([B.asnumpy(x["residual_ratio"]) for x in w], axis=0)
            aspect = np.min([B.asnumpy(x["aspect"]) for x in w], axis=0)
            res["detectors"] = detector_counts(int_ok, amb, excess, white, aspect)
            res["detectors"]["residual_ratio_median"] = float(np.median(white))
            res["detectors"]["aspect_median"] = float(np.median(aspect))
            res["detectors"]["effrank_median"] = float(np.median(np.min([B.asnumpy(x["effrank"]) for x in w], axis=0)))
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
