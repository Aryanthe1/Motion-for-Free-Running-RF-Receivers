# Integer-free alternative: geometry from unwrapped phase CHANGES (needs K>=5, same count as before),
# then resolve the starting baseline b0 by a 2D interferometric search: find b in a prior box where every
# double difference phase kc*(u_l-u_1).b matches its measurement mod 2pi. Directions assumed already solved.
import numpy as np, json
lam = 3e8/915e6; kc = 2*np.pi/lam
rng = np.random.default_rng(3)
def trial(K, sig_deg, a):
    al = rng.uniform(-np.pi, np.pi, K); U = np.c_[np.cos(al), np.sin(al)]; W = U[1:] - U[:1]
    b0 = rng.uniform(-a, a, 2)                       # truth, relative to the prior centre
    meas = kc*(W @ b0) + np.deg2rad(sig_deg)*rng.standard_normal(K-1)
    g = np.arange(-a-lam/4, a+lam/4, lam/40); X, Y = np.meshgrid(g, g); P = np.c_[X.ravel(), Y.ravel()]
    cost = np.sum(1 - np.cos(kc*(P @ W.T) - meas[None, :]), axis=1)
    best = P[np.argmin(cost)]
    return np.linalg.norm(best - b0) < lam/8
out = []
for sig in [2, 7, 13]:
    for a in [0.1, 0.3, 1.0]:
        row = {"phase_sd_deg": sig, "prior_halfwidth_m": a}
        for K in [5, 6, 7, 9]:
            row[f"K{K}"] = float(np.mean([trial(K, sig, a) for _ in range(300)]))
        out.append(row)
        print(f"phase sd {sig:2d} deg, prior +/-{a:3.1f} m: " + "  ".join(f"K={K}: {row[f'K{K}']*100:5.1f}%" for K in [5,6,7,9]))
json.dump(out, open("ambig_out.json", "w"), indent=1)
