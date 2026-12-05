"""Port of fim5.py (CRB of held-out transfer) and fim6.py (null-space dimension). float64."""
import numpy as np, backend as B

lam = 3e8 / 915e6; kc = 2 * np.pi / lam
T, N, SIG = 10.0, 120, np.deg2rad(2.0)
t = np.linspace(0, T, N)
ANG = [0.3, -0.9, 1.6, -2.4, 2.6, -0.2, 1.0]

def transfer_sd(angles, a=0.25, mode="unknown"):
    """CRB std (deg) of held-out phase at the last epoch, or None if not identifiable. Analytic Jacobian."""
    xp = B.xp
    al = xp.asarray(angles, dtype=xp.float64); K = len(angles)
    tt = xp.asarray(t)
    dp = xp.stack([1.0 + a * xp.cos(2 * np.pi * tt / T) - a, a * xp.sin(2 * np.pi * tt / T)], 1)
    U = xp.stack([xp.sin(al), xp.cos(al)], 1); dU = xp.stack([xp.cos(al), -xp.sin(al)], 1)
    nb = 2 * N if mode == "unknown" else 2
    J = xp.zeros((K * N, N + nb + K - 1)); n = xp.arange(N)
    for k in range(K):
        r = k * N + n
        J[r, n] = 1.0
        for d in range(2):
            J[r, N + (2 * n + d if mode == "unknown" else d)] = kc * U[k, d]
        if k:
            J[r, N + nb + k - 1] = kc * (dp @ dU[k])
    F = J.T @ J / SIG**2
    s = xp.linalg.svd(F, compute_uv=False)
    if float(s[-1]) <= 0 or float(s[0] / s[-1]) > 1e13:
        return None
    a0 = angles[0]
    w = kc * xp.asarray([np.sin(a0 + np.pi / 3) - np.sin(a0), np.cos(a0 + np.pi / 3) - np.cos(a0)])
    g = xp.zeros(J.shape[1])
    i = N + 2 * (N - 1) if mode == "unknown" else N
    g[i:i + 2] = w
    return float(np.rad2deg(np.sqrt(float(g @ xp.linalg.solve(F, g)))))

def fim5_tables():
    r2 = lambda v: None if v is None else round(v, 2)
    grid = [{"motion": m, "emitters": K, "sd_deg": r2(transfer_sd(ANG[:K], 0.25, "known" if m == "static" else m))}
            for m in ["static", "known", "unknown"] for K in range(1, 8)
            # "static" in fim5.py is the known-motion model with amplitude 0.0 passed but unused by true_dp
            ]
    for g in grid:
        if g["motion"] == "static":
            g["sd_deg"] = r2(transfer_sd(ANG[:g["emitters"]], 0.0, "known"))
    amp = [{"radius_cm": round(a * 100), "known_3": r2(transfer_sd(ANG[:3], a, "known")),
            "unknown_5": r2(transfer_sd(ANG[:5], a))} for a in [0.02, 0.05, 0.10, 0.25, 0.50]]
    cd = []
    for sp in [30, 60, 90, 120, 180, 240, 300, 330]:
        v = transfer_sd(list(np.linspace(-sp / 2, sp / 2, 5) * np.pi / 180 + 0.3))
        cd.append({"spread_deg": sp, "cdop": None if v is None else round(v / 2.0, 2)})
    return {"grid": grid, "amp": amp, "cdop": cd}

def nulldim(b, U, dU, tol=1e-9):
    """b (N,D) baselines; U (K,D); dU list of (K,D). Null-space dimension of the full Jacobian."""
    xp = B.xp
    b, U = xp.asarray(b), xp.asarray(U); dU = [xp.asarray(d) for d in dU]
    n_, D = b.shape[0], U.shape[1]; K, P = U.shape[0], len(dU)
    ncol = n_ + D * n_ + P * K
    J = xp.zeros((K * n_, ncol)); n = xp.arange(n_)
    for k in range(K):
        r = k * n_ + n
        J[r, n] = 1.0
        for d in range(D):
            J[r, n_ + D * n + d] = kc * U[k, d]
        for p in range(P):
            J[r, n_ + D * n_ + P * k + p] = kc * (b @ dU[p][k])
    s = xp.linalg.svd(J, compute_uv=False)
    return int(ncol - int((s > tol * s[0]).sum()))

def fim6_cases():
    """Same draws and order as fim6.py (rng seed 7)."""
    n = 60; tt = np.linspace(0, 2 * np.pi, n); g = np.random.default_rng(7); out = {}
    c, s, z = np.cos, np.sin, 0 * tt
    m2 = {"circle": np.c_[1 + .25 * c(tt), .25 * s(tt)],
          "radial": np.c_[1 + .25 * s(tt), z] @ np.array([[c(.4), s(.4)], [-s(.4), c(.4)]]),
          "line_offset": np.c_[1 + z, .25 * s(tt)]}
    m3 = {"3d": np.c_[1 + .25 * c(tt), .25 * s(tt), .15 * s(2 * tt)],
          "planar": np.c_[1 + .25 * c(tt), .25 * s(tt), z]}
    def d3(az, el):
        return (np.c_[c(el) * c(az), c(el) * s(az), s(el)],
                [np.c_[-c(el) * s(az), c(el) * c(az), 0 * el], np.c_[-s(el) * c(az), -s(el) * s(az), c(el)]])
    for kind in ["circle", "line_offset", "radial"]:
        for K in [3, 4, 5, 6, 8]:
            al = g.uniform(-np.pi, np.pi, K)
            out[f"2d_{kind}_K{K}"] = nulldim(m2[kind], np.c_[c(al), s(al)], [np.c_[-s(al), c(al)]])
    for K in [7, 8, 9, 10, 12]:
        az = g.uniform(-np.pi, np.pi, K); el = g.uniform(-1.2, 1.2, K)
        out[f"3d_random_K{K}"] = nulldim(m3["3d"], *d3(az, el))
    K = 14; az = g.uniform(-np.pi, np.pi, K)
    for lbl, el in [("band1", np.full(K, .1)), ("band2", np.where(np.arange(K) % 2, .1, .5)),
                    ("band3", np.array([.1, .5, .9])[np.arange(K) % 3]), ("bandrand", g.uniform(-1.2, 1.2, K))]:
        out[f"3d_{lbl}_K14"] = nulldim(m3["3d"], *d3(az, el))
    out["3d_planarmotion_K14"] = nulldim(m3["planar"], *d3(az, g.uniform(-1.2, 1.2, K)))
    return out
