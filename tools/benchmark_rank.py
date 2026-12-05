"""Times one WP2 rank case on CPU and GPU, plus the SVD kernel alone in float32 and float64 (SIMULATION)."""
import os, sys, json, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ThreadPoolExecutor
import numpy as np, backend as B
from cpsfm import identify as I

CASE, N, SEED = dict(D=3, K=9), 100000, 0
SHAPE, NSVD, CH = (18, 18), 20000, 2000                   # reduced Jacobian size of that case
case, svd = {}, {}
for dev in ["cpu", "gpu"]:
    B.use(dev); I.run_case(n=2000, seed=SEED, **CASE)      # warm-up
    t = time.perf_counter(); r, _ = I.run_case(n=N, seed=SEED, **CASE); B.sync()
    case[dev] = {"wall_s": time.perf_counter() - t, "frac_identifiable": r["frac_identifiable"]}
    for dt in ["float32", "float64"]:
        A = np.random.default_rng(SEED).standard_normal((NSVD,) + SHAPE).astype(dt)
        parts = [B.xp.asarray(A[i:i + CH]) for i in range(0, NSVD, CH)]
        f = lambda a: B.xp.linalg.svd(a, compute_uv=False)
        f(parts[0]); B.sync(); t = time.perf_counter()
        with ThreadPoolExecutor(os.cpu_count() if dev == "cpu" else 1) as ex:
            list(ex.map(f, parts))
        B.sync(); svd[f"{dev}_{dt}"] = time.perf_counter() - t
json.dump({"SIMULATION": True, "case": CASE, "geometries": N, "seed": SEED, "cpu_threads": os.cpu_count(),
           "rank_case": case, "svd_kernel": {"matrices": NSVD, "shape": SHAPE, "wall_s": svd}},
          open("results/step0/rank_benchmark.json", "w"), indent=1)
print({k: round(v["wall_s"], 2) for k, v in case.items()}, {k: round(v, 3) for k, v in svd.items()},
      case["cpu"]["frac_identifiable"] == case["gpu"]["frac_identifiable"])
