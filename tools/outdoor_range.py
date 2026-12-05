"""How far must the emitters be for the far-field solver? Same criterion as the lab scenarios. SIMULATION,
no multipath. Writes results/wp3/outdoor.json."""
import os, sys, json
os.environ.setdefault("CPSFM_DEVICE", "gpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml
from cpsfm import wp3

cfg = yaml.safe_load(open("config/wp3.yaml"))
base = {**cfg["base"], "runs": cfg["modes"]["quick"]["runs"]}
crit = cfg["criteria"]
res = []
for fc, scale in [(915e6, 1.0), (433e6, 1.0), (915e6, 0.3), (433e6, 0.3)]:
    for R in [50, 150, 500, 1500]:
        row = {"fc_MHz": fc / 1e6, "separation_m": scale, "range_m": R, "K": {}}
        for K in (5, 9):
            r = wp3.run_case({**base, "fc_Hz": fc, "aperture_scale": scale, "range_m": R}, K, cfg["seed"] + K)
            e = np.array(r["heldout_rms_deg"]); b = np.array(r["crb_full_deg"]); i = r["target_rel_deg"].index(60)
            ok = r["integer_success"] >= crit["integer_success"] and r["ambiguous_fraction"] <= crit["ambiguous_fraction"]
            row["K"][K] = {"integer_success": r["integer_success"], "err_given_success_deg": r["heldout_rms_deg_integer_ok"][i],
                           "err_all_runs_deg": float(e[i]), "ratio_60deg": float(e[i] / b[i]), "worst_target_ratio": float((e / b).max()),
                           "meets_criterion": bool(ok and e[i] / b[i] <= crit["g1_factor"])}
        res.append(row)
        print(f"{fc/1e6:.0f} MHz sep {scale} m R {R:5d} m: " + "  ".join(
            f"K{k} int {v['integer_success']:.3f} cond {v['err_given_success_deg']:.2f} all {v['err_all_runs_deg']:.2f} ratio {v['ratio_60deg']:.1f} worst {v['worst_target_ratio']:.1f} {'OK' if v['meets_criterion'] else 'no'}" for k, v in row["K"].items()), flush=True)
        json.dump(res, open("results/wp3/outdoor.json", "w"), indent=1)
