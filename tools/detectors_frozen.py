"""Frozen detectors on their DEVELOPMENT set (not held out; stage 2 is), and the delay precision behind the
slot-timing correction at 20 and 4 MHz. SIMULATION. Writes results/wp3/detectors_dev.json and timing_precision.json."""
import os, sys, json
os.environ.setdefault("CPSFM_DEVICE", "gpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml
from cpsfm import wp3, stage_a as sa

cfg = yaml.safe_load(open("config/wp3.yaml"))
base = {**cfg["base"], "runs": 400, "traj": "random"}
parts = [wp3.run_case(base, 9, cfg["seed"] + 9 + 1000 * j)["detectors"] for j in range(5)]
add = lambda ds: {k: (add([d[k] for d in ds]) if isinstance(ds[0][k], dict) else sum(d[k] for d in ds)) for k in ds[0]}
tot = add([{k: p[k] for k in ("runs", "failures", "kinds", "caught", "false_alarms", "caught_by_kind")} for p in parts])
json.dump({"SIMULATION": True, "development_set": "random trajectory K=9, seeds 109+1000j, j=0..4", **tot},
          open("results/wp3/detectors_dev.json", "w"), indent=1)
fine = tot["runs"] - tot["failures"]
print("runs", tot["runs"], "failures", tot["failures"], tot["kinds"])
for k in tot["caught"]:
    print(f"{k:24s} catch {tot['caught'][k]}/{tot['failures']}  false alarm {tot['false_alarms'][k]}/{fine}")

# delay precision: one burst, one receiver, against truth. The correction uses the mean of two receivers'
# single arrivals, differenced between two bursts of an epoch, whose standard deviation equals one burst's.
prec = {}
for bw in (20e6, 4e6):
    _, eta, occ = sa.errors(bw, 20000, 20, None, 5)
    prec[f"{bw/1e6:g}MHz"] = {"delay_sd_ns": float(eta.std() * 1e9), "crb_ns": float(sa.crb(occ, 20)[1] * 1e9)}
    print(f"{bw/1e6:g} MHz: delay sd {eta.std()*1e9:.2f} ns, bound {sa.crb(occ, 20)[1]*1e9:.2f} ns")
json.dump({"SIMULATION": True, "snr_db_in_occupied_band": 20, **prec}, open("results/wp3/timing_precision.json", "w"), indent=1)
