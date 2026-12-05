"""Model mismatch (proxy for hardware) and the +-5 dB band on the carrier scaling. SIMULATION, 400 runs.
The solver takes NO noise spectrum, so a wrong spectrum cannot change what it does. Measured here:
 (1) true noise differs from the assumed model (pipeline error against the bound one would have quoted),
 (2) a spectrum-WEIGHTED estimator that believes the wrong spectrum (linearised, one geometry, not built),
 (3) switch timing offsets the solver does not know.
Writes results/wp3/mismatch.json."""
import os, sys, json
os.environ.setdefault("CPSFM_DEVICE", "gpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml
from cpsfm import sim, score, bound_raw, wp3

cfg = yaml.safe_load(open("config/wp3.yaml"))
base = {**cfg["base"], "runs": cfg["modes"]["quick"]["runs"]}
KS = (5, 9)

def row(c, K):
    r = wp3.run_case(c, K, cfg["seed"] + K)
    i = r["target_rel_deg"].index(60); cond = r["heldout_rms_deg_integer_ok"]
    return {"success": r["success"], "silent_5x": None if r["silent"] is None else r["silent"]["5x"], "integer_success": r["integer_success"], "ambiguous_fraction": r["ambiguous_fraction"],
            "cond_deg": None if cond is None else cond[i], "uncond_deg": r["heldout_rms_deg"][i],
            "worst_cond_deg": None if cond is None else max(cond), "worst_uncond_deg": max(r["heldout_rms_deg"]),
            "bound_true_model_deg": r["crb_full_ok_deg"][i]}

cases = [("nominal", {}), ("truth_plus5dB", {"noise_boost_db": 5}), ("truth_minus5dB", {"noise_boost_db": -5}),
         ("truth_plus10dB", {"noise_boost_db": 10}), ("truth_minus10dB", {"noise_boost_db": -10}),
         ("slot_skew_1us", {"slot_skew_s": 1e-6}), ("slot_skew_5us", {"slot_skew_s": 5e-6}),
         ("slot_jitter_1us", {"slot_jitter_s": 1e-6}), ("slot_jitter_5us", {"slot_jitter_s": 5e-6})]
cases += [(n + "_nominal_times", {**o, "use_arrival": False}) for n, o in cases if n == "nominal" or n.startswith("slot_")]
res = {"pipeline": {}, "weighted_estimator_linearised": {}}
for name, over in cases:
    res["pipeline"][name] = {K: row({**base, **over}, K) for K in KS}
    for K, v in res["pipeline"][name].items():
        f = lambda x: "n/a" if x is None else f"{x:.3f}"
        print(f"{name:30s} K{K} ok {v['success']:.3f} silent {v['silent_5x']} int {v['integer_success']:.3f} amb {v['ambiguous_fraction']:.3f} cond {f(v['cond_deg'])} uncond {v['uncond_deg']:.3f} "
              f"worst cond {f(v['worst_cond_deg'])} | bound(true) {v['bound_true_model_deg']:.3f}", flush=True)

for K in KS:
    _, truth = sim.simulate({**base, "runs": 1}, K, cfg["seed"] + K, np.deg2rad([60.0]))
    sig = score.crb(base, truth, True)[1]
    est = {"matched": None, "believes_plus10dB": {"boost_db": 10}, "believes_minus10dB": {"boost_db": -10}, "believes_white_only": "white"}
    res["weighted_estimator_linearised"][K] = {n: float(bound_raw.crb(base, truth, sig, assumed=a)[0]) for n, a in est.items()}
    print("weighted estimator K", K, {n: round(v, 4) for n, v in res["weighted_estimator_linearised"][K].items()})

# is the timing correction still enough at a bandwidth a stock Pluto could stream continuously?
res["narrowband"] = {}
for name, over in [("bw4MHz", {"bw_Hz": 4.0e6}), ("bw4MHz_skew1us", {"bw_Hz": 4.0e6, "slot_skew_s": 1e-6}), ("bw4MHz_jitter5us", {"bw_Hz": 4.0e6, "slot_jitter_s": 5e-6})]:
    res["narrowband"][name] = {K: row({**base, **over}, K) for K in KS}
    for K, v in res["narrowband"][name].items():
        print(f"{name:20s} K{K} ok {v['success']:.3f} cond {v['cond_deg']:.3f} bound {v['bound_true_model_deg']:.3f}")

# which part of the "white noise" estimator costs what: oscillator model (phase and frequency free per epoch, or one
# of each for the whole record) against weighting (matched to the true noise, or white). Linearised, one geometry.
res["model_by_weighting"] = {}
for K in KS:
    _, truth = sim.simulate({**base, "runs": 1}, K, cfg["seed"] + K, np.deg2rad([60.0]))
    sig = score.crb(base, truth, True)[1]
    res["model_by_weighting"][K] = {f"{m}|{w}": float(bound_raw.crb(base, truth, sig, free_per_epoch=(m == "per_epoch"),
        assumed=None if w == "matched" else "white")[0]) for m in ("per_epoch", "whole_record") for w in ("matched", "white")}
    print("model x weighting K", K, {k: round(v, 4) for k, v in res["model_by_weighting"][K].items()})

# receivers' relative carrier offset assumed by the generator (sets how much a timing offset costs)
d = np.random.default_rng(0).uniform(-sim.PPM, sim.PPM, (10**6, 2)); df = (d[:, 0] - d[:, 1]) * base["fc_Hz"]
res["receiver_relative_cfo_Hz_rms"] = float(df.std()); res["phase_deg_rms_per_us"] = float(360 * df.std() * 1e-6)
print("receiver relative CFO rms Hz", round(res["receiver_relative_cfo_Hz_rms"]), "-> deg per us", round(res["phase_deg_rms_per_us"], 2))
json.dump(res, open("results/wp3/mismatch.json", "w"), indent=1)
