"""1(a): is the bound independent of the solver? Imports, then three bounds from two separate code paths.
Writes results/wp3/bound_check.json (SIMULATION)."""
import os, sys, json, ast
os.environ.setdefault("CPSFM_DEVICE", "gpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml
from cpsfm import sim, score, bound_raw, wp3

def imports(path):
    out = set()
    for n in ast.walk(ast.parse(open(path).read())):
        if isinstance(n, ast.ImportFrom):
            out |= {f"{n.module}.{a.name}" for a in n.names}
        elif isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
    return sorted(out)

base = yaml.safe_load(open("config/wp3.yaml"))["base"]
res = {"imports": {f: imports(f"cpsfm/{f}.py") for f in ("solver", "score", "bound_raw")}, "bounds": []}
for noise, boost, label in [("pluto", 0, "nominal_pluto"), ("pluto", 21.9, "stress_minus80"), (None, 0, "awgn_only")]:
    for K in [3, 4, 5, 6, 9]:
        c = {**base, "runs": 1, "noise": noise, "noise_boost_db": boost}
        _, truth = sim.simulate(c, K, 100 + K, np.deg2rad([60.0]))
        proc, sig = score.crb(c, truth, True)
        free = bound_raw.crb(c, truth, sig, free_per_epoch=True)
        full = bound_raw.crb(c, truth, sig)
        f = lambda v: None if v is None else float(v[0])
        res["bounds"].append({"case": label, "K": K, "processed_deg": f(proc), "raw_free_per_epoch_deg": f(free), "raw_full_model_deg": f(full)})
        print(f"{label:15s} K={K}  processed {f(proc)}  raw/free-per-epoch {f(free)}  raw/full-model {f(full)}", flush=True)
json.dump(res, open("results/wp3/bound_check.json", "w"), indent=1)
print({k: [m for m in v if "cpsfm" in m] for k, v in res["imports"].items()})

# sensitivity of the full-model bound at K = 3, 4 to the lowest modelled offset frequency
from cpsfm import phase_noise as pn
sens = []
for M in [2**17, 2**19, 2**21]:
    pn.M = M; pn._cache.clear()
    for K in [3, 4, 5]:
        c = {**base, "runs": 1}
        _, truth = sim.simulate(c, K, 100 + K, np.deg2rad([60.0]))
        v = bound_raw.crb(c, truth, score.crb(c, truth, True)[1])
        sens.append({"lowest_offset_Hz": 1 / (M * base["slot_s"]), "K": K, "raw_full_model_deg": float(v[0])})
        print(f"lowest offset {1/(M*base['slot_s']):.4f} Hz  K={K}  {v[0]:.3f} deg")
res["low_frequency_sensitivity"] = sens
json.dump(res, open("results/wp3/bound_check.json", "w"), indent=1)
