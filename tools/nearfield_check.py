"""Item 1 bounded check before any near-field solver. SIMULATION. Writes results/wp3/nearfield.json.
(a) conditioning of emitter range against cross-range, (b) robustness of the identifiability counts,
(c) held-out error vs bound for the lab geometry, using a TRUTH-STARTED local fit (started near the truth, integers
taken from the truth). No initialisation, integer search or ambiguity handling exists: this is not the solver.

"python tools/nearfield_check.py full" runs only (c), at stage-2 size and seeds, into nearfield_truth_started_full.json."""
import os, sys, json, time
os.environ.setdefault("CPSFM_DEVICE", "gpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml, backend as B
from cpsfm import nearfield as nf, sim, solver, score, wp3

cfg = yaml.safe_load(open("config/wp3.yaml")); base = cfg["base"]
out = {"SIMULATION": True, "estimator": "TRUTH-STARTED local fit, integers from truth; not a solver"}
FULL = "full" in sys.argv[1:]
RUNS = cfg["modes"]["full" if FULL else "quick"]["runs"]
SEED = cfg["modes"]["full"]["seed"] if FULL else cfg["seed"]
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi

if not FULL:
    # ---------------- (b) robustness of the counts
    conds = [("default: 3-15 m, cloud sd 0.35 m", {}), ("ranges 3-5 m", {"ranges": (3, 5)}), ("ranges 10-15 m", {"ranges": (10, 15)}),
             ("ranges 3-50 m", {"ranges": (3, 50)}), ("ranges 50-500 m", {"ranges": (50, 500)}), ("ranges 500-5000 m", {"ranges": (500, 5000)}),
             ("motion sd 0.05 m", {"extent": 0.05}), ("motion sd 0.1 m", {"extent": 0.1}), ("motion sd 1.0 m", {"extent": 1.0}),
             ("directions in 60 deg sector", {"sector": 60}), ("directions in 20 deg sector", {"sector": 20}),
             ("rotary arm r 0.25 m (lab)", {"motion": "rotary", "extent": 0.25}), ("rotary arm r 0.05 m", {"motion": "rotary", "extent": 0.05}),
             ("linear stage 1 m, offset from rx1", {"motion": "linear", "extent": 1.0}), ("radial +-25%", {"motion": "radial", "extent": 0.25})]
    configs = [("rx2 moves, integers known", {}, {2: 4, 3: 5}), ("rx2 moves, phase changes only", {"changes": True}, {2: 4, 3: 5}),
               ("both move, integers known", {"both": True}, {2: 6, 3: 8})]
    out["counts"] = []
    t0 = time.time()
    for cname, kw in conds:
        for gname, gkw, kmin in configs:
            if gkw.get("both") and kw.get("motion", "cloud") != "cloud":
                continue                                     # trajectories are receiver 2's; both-move uses clouds
            for D in (2, 3):
                for K in range(kmin[D] - 1, kmin[D] + 3):
                    r = nf.rank_fraction(D, K, seed=1000 * D + K, **kw, **gkw)
                    out["counts"].append({"condition": cname, "config": gname, "D": D, "K": K, "K_claimed": kmin[D], **r})
            row = [x for x in out["counts"] if x["condition"] == cname and x["config"] == gname]
            print(f"{cname:34s} | {gname:30s} | " + "  ".join(
                f"{D}D " + " ".join(f"K{x['K']}:{x['frac_identifiable']['1e-09']:.3f}" for x in row if x["D"] == D) for D in (2, 3)), flush=True)
    print("counts took", round(time.time() - t0), "s")

    # ---------------- (a) conditioning against range, LAYOUT directions, lab rotary arm
    t = np.arange(base["epochs"]) * base["epoch_s"]; T = base["epochs"] * base["epoch_s"]
    bb = sim.baseline("rotary", t, T, np.random.default_rng(0), 1)[0]
    out["conditioning"] = []
    for fc in (433e6, 915e6):
        kap = 2 * np.pi * fc / 3e8; c = {**base, "fc_Hz": fc}
        for K in (4, 5, 9):
            u = sim.directions(K, 2); cov, sig = score.noise_model(c, K, base["bw_Hz"])
            a = np.arctan2(u[0, 1], u[0, 0]) + np.deg2rad(60); ut = np.array([[np.cos(a), np.sin(a)]])
            far = score.crb(c, {"u": u, "b": bb[None], "targets": ut, "bw_Hz": base["bw_Hz"], "fc_Hz": fc}, True)[0]
            for R in (3, 5, 8, 15, 30, 100):
                r = nf.bound(u * R, bb, cov, kap, ut * R)
                m = sig / kap                                # burst single-difference noise in metres
                row = {"fc_MHz": fc / 1e6, "K": K, "range_m": R, "range_sd_m_median": float(np.median(r["range_sd_m"])),
                       "cross_sd_m_median": float(np.median(r["cross_sd_m"][1:])),
                       "range_over_cross_median": float(np.median(r["range_sd_m"][1:] / r["cross_sd_m"][1:])),
                       "range_dop_median": float(np.median(r["range_sd_m"]) / m), "cross_dop_median": float(np.median(r["cross_sd_m"][1:]) / m),
                       "bearing_sd_deg_median": float(np.rad2deg(np.median(r["cross_sd_m"][1:]) / R)),
                       "heldout_bound_deg": float(r["heldout_sd_deg"][0]), "farfield_heldout_bound_deg": None if far is None else float(far[0]),
                       "reduced_fisher_cond": r["cond"], "burst_noise_mm": float(m * 1e3)}
                out["conditioning"].append(row)
                print(f"{fc/1e6:.0f} MHz K{K} R {R:4d} m: range sd {row['range_sd_m_median']:8.3f} m  cross sd {row['cross_sd_m_median']*1e3:7.2f} mm "
                      f"ratio {row['range_over_cross_median']:6.1f}  rangeDOP {row['range_dop_median']:9.0f} crossDOP {row['cross_dop_median']:6.1f} "
                      f"| held-out near {row['heldout_bound_deg']:.3f} far {row['farfield_heldout_bound_deg'] or float('nan'):.3f} | cond {r['cond']:.1e}", flush=True)

    # 3D: random directions (sim.directions), 3D rotary arm, 915 MHz, target at 8 m
    out["conditioning_3d"] = []
    b3 = sim.baseline("rotary", t, T, np.random.default_rng(0), 1, 3)[0]; kap = 2 * np.pi * 915e6 / 3e8; c3 = {**base, "D": 3}
    for K in (5, 6, 7, 8, 9, 10, 12):
        u = sim.directions(K, 3); cov, sig = score.noise_model(c3, K, base["bw_Hz"]); ut = sim.target_dirs3(None, range(1))
        far = score.crb(c3, {"u": u, "b": b3[None], "targets": ut, "bw_Hz": base["bw_Hz"], "fc_Hz": 915e6}, True)[0]
        for R in (3, 8, 15):
            with np.errstate(invalid="ignore"):
                r = nf.bound(u * R, b3, cov, kap, ut * 8.0)
            fin = lambda v: float(v) if np.isfinite(v) else None
            row = {"K": K, "range_m": R, "heldout_bound_deg": fin(r["heldout_sd_deg"][0]), "farfield_heldout_bound_deg": None if far is None else float(far[0]),
                   "range_sd_m_median": fin(np.median(r["range_sd_m"])), "cross_sd_m_median": fin(np.median(r["cross_sd_m"][1:])), "reduced_fisher_cond": r["cond"]}
            out["conditioning_3d"].append(row)
            print(f"3D K{K} R {R:2d} m: held-out near {row['heldout_bound_deg']} far {row['farfield_heldout_bound_deg']} | cond {r['cond']:.1e}", flush=True)

# ---------------- (c) lab geometry: held-out error of a TRUTH-STARTED local fit against the near-field bound
out["lab"] = []
for fc in (433e6, 915e6):
    kap = 2 * np.pi * fc / 3e8
    for K in (4, 5, 9):
        c = {**base, "runs": RUNS, "range_m": "lab", "fc_Hz": fc}
        seed = SEED + K; Rn = c["runs"]
        rel = [a for a in wp3.targets(c) if a != 0]
        obs, truth = sim.simulate(c, K, seed, np.deg2rad(rel))
        dd, tdd = solver.double_differences(obs); dd, _, _ = solver.unwrap_and_align(dd, tdd, obs)
        dd = B.asnumpy(dd)
        k_true = np.round(np.median((truth["dd"] - dd) / (2 * np.pi), axis=1))          # integers FROM TRUTH
        dd = dd + 2 * np.pi * k_true[:, None]
        cov, sig = score.noise_model(c, K, truth["bw_Hz"])
        p, pt, b = truth["emitters"], truth["target_pos"], truth["b"]
        bnd = nf.bound(p, b[0], cov, kap, pt)
        far = score.crb(c, truth, True)[0]
        g = np.random.default_rng(seed + 50)
        dl = np.deg2rad(g.uniform(-2, 2, Rn)); Rot = np.stack([np.stack([np.cos(dl), -np.sin(dl)], -1), np.stack([np.sin(dl), np.cos(dl)], -1)], -2)
        rot = lambda x: np.einsum("rij,r...j->r...i", Rot, np.broadcast_to(x, (Rn,) + x.shape[-2:]) if x.ndim == 2 else x)
        u1 = rot(nf.unit(p[None, :1]))[:, 0]
        rho0 = np.linalg.norm(p[0]) + 0.05 * g.standard_normal(Rn)
        P0 = rot(p[None, 1:].repeat(Rn, 0)) + 0.05 * g.standard_normal((Rn, K - 1, 2))
        b0 = rot(b) + 0.005 * g.standard_normal(b.shape)
        t1 = time.time()
        rho, P, bh, cost = nf.local_fit(dd, cov, kap, rho0, u1, P0, b0)
        Li = np.linalg.inv(np.linalg.cholesky(cov))
        ct = (np.einsum("ij,rnj->rni", Li, nf.model(np.linalg.norm(p[0]) * u1, rot(p[None, 1:].repeat(Rn, 0)), rot(b), kap) - dd)**2).sum((1, 2))
        conv = cost <= ct * (1 + 1e-9) + 1e-9
        pred = nf.model(rho[:, None] * u1, rot(pt[None].repeat(Rn, 0)), bh, kap)
        err = np.rad2deg(wrap(pred - truth["dd_target"]))
        rms = np.sqrt((err**2).mean((0, 1)))
        i = rel.index(60)
        rng_err = np.abs(np.linalg.norm(P, axis=2) - np.linalg.norm(p[1:], axis=1))
        row = {"fc_MHz": fc / 1e6, "K": K, "runs": Rn, "emitter_ranges_m": np.linalg.norm(p, axis=1).tolist(), "target_range_m": float(np.linalg.norm(pt[0])),
               "converged_fraction": float(conv.mean()), "integer_success": "given from truth", "seed": seed,
               "err_60_deg": float(rms[i]), "bound_60_deg": float(bnd["heldout_sd_deg"][i]),
               "worst_err_over_bound": float((rms / bnd["heldout_sd_deg"]).max()), "worst_err_deg": float(rms.max()),
               "farfield_bound_60_deg": None if far is None else float(far[i]),
               "range_err_rms_m": float(np.sqrt((rng_err**2).mean())), "range_bound_rms_m": float(np.sqrt((bnd["range_sd_m"][1:]**2).mean())),
               "cross_bound_rms_mm": float(1e3 * np.sqrt((bnd["cross_sd_m"][1:]**2).mean())), "fit_s": time.time() - t1}
        out["lab"].append(row)
        print(f"truth-started lab {fc/1e6:.0f} MHz K{K}: converged {row['converged_fraction']:.3f} | 60 deg err {row['err_60_deg']:.3f} bound {row['bound_60_deg']:.3f} "
              f"(far-field bound {row['farfield_bound_60_deg'] or float('nan'):.3f}) | worst err/bound {row['worst_err_over_bound']:.2f} | "
              f"range err {row['range_err_rms_m']:.3f} m vs bound {row['range_bound_rms_m']:.3f} m | {row['fit_s']:.0f}s", flush=True)
json.dump(out, open("results/wp3/nearfield_truth_started_full.json" if FULL else "results/wp3/nearfield.json", "w"), indent=1)
