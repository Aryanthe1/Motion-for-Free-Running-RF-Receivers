"""Port of ambig_search.py. Host draws in the original order (seed 3), grid search on xp."""
import numpy as np, backend as B

lam = 3e8 / 915e6; kc = 2 * np.pi / lam

def trial(g, K, sig_deg, a):
    xp = B.xp
    al = g.uniform(-np.pi, np.pi, K); U = np.c_[np.cos(al), np.sin(al)]; W = U[1:] - U[:1]
    b0 = g.uniform(-a, a, 2)
    meas = xp.asarray(kc * (W @ b0) + np.deg2rad(sig_deg) * g.standard_normal(K - 1))
    gr = xp.arange(-a - lam / 4, a + lam / 4, lam / 40); Wx = xp.asarray(W)
    # separable: exp(j kc (x Wx + y Wy)) = ex[x] * ey[y]
    ex = xp.exp(1j * kc * gr[:, None] * Wx[None, :, 0])
    ey = xp.exp(1j * kc * gr[:, None] * Wx[None, :, 1]) * xp.exp(-1j * meas)
    cost = (K - 1) - (ey @ ex.T).real
    iy, ix = divmod(int(xp.argmin(cost)), len(gr))
    return float(np.hypot(float(gr[ix]) - b0[0], float(gr[iy]) - b0[1])) < lam / 8

def table(n=300, seed=3):
    g = np.random.default_rng(seed); out = []
    for sig in [2, 7, 13]:
        for a in [0.1, 0.3, 1.0]:
            row = {"phase_sd_deg": sig, "prior_halfwidth_m": a}
            for K in [5, 6, 7, 9]:
                row[f"K{K}"] = float(np.mean([trial(g, K, sig, a) for _ in range(n)]))
            out.append(row)
    return out
