"""One-off CPU timing of stage A, set beside the GPU timings already in results/step0/full.json (SIMULATION)."""
import os, sys, json, time, platform
os.environ["CPSFM_DEVICE"] = "cpu"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, yaml
from cpsfm import stage_a as sa

cfg = yaml.safe_load(open("config/step0.yaml")); ref = json.load(open("results/step0/full.json"))
bw, snr, seed, M = cfg["bw_MHz"] * 1e6, cfg["snr_db"], cfg["seed"], cfg["full"]["bursts"]
cpu = {}
for name, dbl in [("float32", False), ("float64", True)]:
    sa.errors(bw, 1000, snr, None, seed, double=dbl)                      # warm-up, as in the GPU run
    t = time.perf_counter(); sa.errors(bw, M, snr, None, seed, double=dbl); cpu[name] = time.perf_counter() - t
gpu = ref["stage_a_wall_s"]
out = {"SIMULATION": True, "what": "stage A: IQ generation + estimator, wall seconds", "bursts": M, "config": cfg,
       "cpu": {"wall_s": cpu, "processor": platform.processor(), "numpy": np.__version__, "runs_each": 1,
               "note": "single process, NumPy default threading"},
       "gpu": {"wall_s": gpu, "device": ref["hardware"]["gpu"], "source": "results/step0/full.json", "runs_each": 1},
       "cpu_over_gpu": {k: cpu[k] / gpu[k] for k in cpu}}
json.dump(out, open("results/step0/benchmark.json", "w"), indent=1)
print({k: {n: round(v, 2) for n, v in d.items()} for k, d in [("cpu_s", cpu), ("gpu_s", gpu), ("ratio", out["cpu_over_gpu"])]}, np.__version__)
