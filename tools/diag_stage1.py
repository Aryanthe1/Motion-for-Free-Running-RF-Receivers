"""Why do FDMA and the random trajectory (K=9) sit far above their bounds? SIMULATION. Writes results/wp3/diag.json."""
import os, sys, json
os.environ.setdefault("CPSFM_DEVICE", "gpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml
from cpsfm import wp3

cfg = yaml.safe_load(open("config/wp3.yaml"))
base = {**cfg["base"], "runs": cfg["modes"]["quick"]["runs"]}
res = {}
for label, K, over in [("fdma_spacing_2.5MHz", 5, {"mode": "fdma"}), ("fdma_spacing_0", 5, {"mode": "fdma", "fdma_spacing_Hz": 0.0}),
                       ("random_K9", 9, {"traj": "random"})]:
    r = wp3.run_case({**base, **over}, K, cfg["seed"] + K)
    i = r["target_rel_deg"].index(60)
    res[label] = {k: r[k] for k in ("integer_success", "ambiguous_fraction")}
    res[label].update(rms_deg=r["heldout_rms_deg"][i], median_abs_deg=r["heldout_median_abs_deg"][i],
                      rms_deg_integer_ok=r["heldout_rms_deg_integer_ok"][i], bound_deg=r["crb_full_deg"][i])
    print(label, {k: np.round(v, 3).item() for k, v in res[label].items()})
json.dump(res, open("results/wp3/diag.json", "w"), indent=1)
