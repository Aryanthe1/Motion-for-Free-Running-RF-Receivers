"""WP2.1: identifiability Monte Carlo. float64.

Per-epoch nuisances (theta_n, b_n) are projected out exactly: with V=[1 U] and Q an orthonormal basis of
its orthogonal complement, and sum_n b_n b_n' = L L', the reduced Jacobian has blocks Q' diag(L_m . dU_p).
Its null dimension equals that of the full Jacobian. integer_free=True uses the centred b (phase changes).
Prediction: identifiable iff the motion spans D dimensions and the K x (5 | 9) matrix of monomials
(u_i u_j, i<=j; u_i) has full column rank.
"""
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np, backend as B

TOLS = [1e-8, 1e-9, 1e-10, 1e-11]
HIST_EDGES = np.linspace(-20, 0, 81)                    # log10(smallest non-gauge s / s_max), 0.25-decade bins

def sphere(g, n, K, D):
    u = g.standard_normal((n, K, D))
    return u / np.linalg.norm(u, axis=2, keepdims=True)

def from_azel(az, el):
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)

def emitters(family, g, n, K, D):
    ph = lambda lo=-np.pi, hi=np.pi: g.uniform(lo, hi, (n, K))
    if family in ("random",):
        return sphere(g, n, K, D)
    if family == "sector":                              # 30 deg sector / cap
        if D == 2:
            a = g.uniform(-np.pi, np.pi, (n, 1)) + ph(-np.pi / 12, np.pi / 12)
            return np.stack([np.cos(a), np.sin(a)], -1)
        return from_azel(ph(-np.pi / 12, np.pi / 12), ph(-np.pi / 12, np.pi / 12))
    if family.startswith(("antipodal", "nearantipodal")):
        u = sphere(g, n, K, D); h = K // 2
        eps = 0 if family.startswith("antipodal") else 1e-3
        v = -u[:, :h] + eps * g.standard_normal((n, h, D))
        u[:, h:2 * h] = v / np.linalg.norm(v, axis=2, keepdims=True)
        return u
    if family in ("band1", "band2", "band3"):                       # 1, 2 or 3 distinct elevations per geometry
        nb = int(family[4])
        el = g.uniform(-1.2, 1.2, (n, nb))
        return from_azel(ph(), el[:, np.arange(K) % nb])
    if family == "aligned3x3":                          # 3 bands, 3 equally spaced azimuths each, aligned
        el = g.uniform(-1.2, 1.2, (n, 3)); az0 = g.uniform(-np.pi, np.pi, (n, 1))
        return from_azel(az0 + 2 * np.pi / 3 * (np.arange(K) % 3), el[:, (np.arange(K) // 3) % 3])
    if family == "band711":                             # 3 elevation bands holding 7, 1 and 1 emitters
        el = g.uniform(-1.2, 1.2, (n, 3))
        return from_azel(ph(), el[:, [0] * (K - 2) + [1, 2]])
    if family == "two_tilted_circles":
        u = sphere(g, n, K, D)
        for s in (0, 1):                                # each half on its own random plane section
            nv = sphere(g, n, 1, 3); h = g.uniform(-0.6, 0.6, (n, 1, 1))
            p = u[:, s::2] - (u[:, s::2] * nv).sum(2, keepdims=True) * nv
            p /= np.linalg.norm(p, axis=2, keepdims=True)
            u[:, s::2] = np.sqrt(1 - h**2) * p + h * nv
        return u
    raise ValueError(family)

def motion(kind, g, n, D):
    """Returns (mean b0, spread L0): b_n = b0 + L0 z_n with z zero-mean, unit covariance."""
    b0 = g.standard_normal((n, D, 1)); L = g.standard_normal((n, D, D))
    if kind == "radial":                                # b_n stays on a line through the origin
        e = b0 / np.linalg.norm(b0, axis=1, keepdims=True)
        return b0, np.concatenate([0.3 * e, 0 * L[:, :, 1:]], 2)
    if kind == "line_offset":                           # straight line not through the origin
        L[:, :, 1:] = 0
    if kind == "planar0":                               # plane through the origin (level flight, same height)
        b0[:, -1] = 0; L[:, -1] = 0; L[:, :, -1] = 0
    if kind == "planar_offset":                         # level plane with a constant height difference
        L[:, -1] = 0; L[:, :, -1] = 0
    return b0, L

def tangents(U):
    """List of D-1 tangent derivative arrays (n,K,D)."""
    xp = B.xp
    if U.shape[-1] == 2:
        return [xp.stack([-U[..., 1], U[..., 0]], -1)]
    az = xp.arctan2(U[..., 1], U[..., 0]); el = xp.arcsin(xp.clip(U[..., 2], -1, 1))
    ea = xp.stack([-xp.sin(az), xp.cos(az), 0 * az], -1)
    ee = xp.stack([-xp.sin(el) * xp.cos(az), -xp.sin(el) * xp.sin(az), xp.cos(el)], -1)
    return [ea, ee]                                     # unit tangents (az derivative without the cos el scale)

def singular_values(U, L):
    """Singular values of the reduced Jacobian (batch, descending). L: (n,D,m) motion square root."""
    xp = B.xp; n, K, D = U.shape
    V = xp.concatenate([xp.ones((n, K, 1)), U], 2)
    Uf = xp.linalg.svd(V, full_matrices=True)[0]
    Qt = xp.swapaxes(Uf[:, :, D + 1:], 1, 2)            # (n, K-D-1, K)
    dU = tangents(U)
    blocks = []
    for m in range(L.shape[2]):
        cols = [Qt * xp.einsum("nd,nkd->nk", L[:, :, m], d)[:, None, :] for d in dU]
        blocks.append(xp.concatenate(cols, 2))
    J = xp.concatenate(blocks, 1)
    ncol = J.shape[2]
    if J.shape[1] < ncol:
        J = xp.concatenate([J, xp.zeros((n, ncol - J.shape[1], ncol))], 1)
    return xp.linalg.svd(J, compute_uv=False)

def predicted(U, L, tol):
    xp = B.xp; D = U.shape[-1]
    iu = [(i, j) for i in range(D) for j in range(i, D)]
    M = xp.stack([U[..., i] * U[..., j] for i, j in iu] + [U[..., i] for i in range(D)], -1)
    sm = xp.linalg.svd(M, compute_uv=False)
    sl = xp.linalg.svd(L, compute_uv=False)
    quad = (sm > tol * sm[:, :1]).sum(1) == M.shape[2]
    return quad & ((sl > tol * sl[:, :1]).sum(1) == D)

def _chunk(U, b0, L, integer_free, gauge):
    xp = B.xp
    U = xp.asarray(U)
    M = xp.asarray(L if integer_free else np.concatenate([b0, L], 2))   # M M' = sum b b' (or centred)
    s = singular_values(U, M)
    ncol = s.shape[1]
    ok = [(s > tol * s[:, :1]).sum(1) == ncol - gauge for tol in TOLS]
    agree = int((ok[TOLS.index(1e-9)] == predicted(U, M, 1e-9)).sum())
    smin = B.asnumpy(s[:, ncol - gauge - 1] / xp.maximum(s[:, 0], 1e-300))
    return np.array([int(o.sum()) for o in ok]), agree, smin

def run_case(D, K, family="random", mot="random", integer_free=False, n=100000, seed=0, chunk=2000):
    """Fastest on CPU (small matrices): on CPU the chunks run in a thread pool."""
    g = np.random.default_rng(seed); gauge = D * (D - 1) // 2
    def draws():
        for i in range(0, n, 20000):                    # draw in blocks of 20000, then split
            m = min(20000, n - i)
            U = emitters(family, g, m, K, D); b0, L = motion(mot, g, m, D)
            for j in range(0, m, chunk):
                yield U[j:j + chunk], b0[j:j + chunk], L[j:j + chunk]
    with ThreadPoolExecutor(1 if B.GPU else os.cpu_count()) as ex:
        out = list(ex.map(lambda d: _chunk(*d, integer_free, gauge), draws()))
    count = sum(o[0] for o in out); agree = sum(o[1] for o in out)
    smin = np.concatenate([o[2] for o in out])
    q = np.percentile(smin, [1, 50, 99])
    logs = np.log10(np.maximum(smin, 10.0 ** HIST_EDGES[0]))    # exact zeros land in the first bin
    hist = np.histogram(np.clip(logs, HIST_EDGES[0], HIST_EDGES[-1]), bins=HIST_EDGES)[0]
    return {"D": D, "K": K, "family": family, "motion": mot, "integer_free": integer_free, "n": n, "seed": seed,
            "frac_identifiable": {f"{t:.0e}": int(c) / n for t, c in zip(TOLS, count)},
            "agree_with_prediction": agree / n, "smin_rel_p1_p50_p99": [float(v) for v in q],
            "smin_log10_hist": {"lo": float(HIST_EDGES[0]), "hi": float(HIST_EDGES[-1]), "counts": hist.tolist()},
            "device": B.DEVICE if B.GPU else "cpu"}, smin

def cases():
    c = [dict(D=2, K=K) for K in range(3, 11)] + [dict(D=3, K=K) for K in range(6, 13)]
    c += [dict(D=2, K=K, family=f) for K in (5, 9) for f in ("sector", "antipodal", "nearantipodal")]
    c += [dict(D=2, K=K, mot=m) for K in (5, 9) for m in ("radial", "line_offset")]
    c += [dict(D=2, K=5, mot="line_offset", integer_free=True), dict(D=2, K=5, integer_free=True),
          dict(D=2, K=4, integer_free=True)]
    c += [dict(D=3, K=K, family=f) for K in (9, 14) for f in ("band1", "band2", "band3", "sector")]
    c += [dict(D=3, K=K, family=f) for K in (10, 12) for f in ("antipodal", "nearantipodal")]
    c += [dict(D=3, K=9, family="aligned3x3"), dict(D=3, K=9, family="band711"), dict(D=3, K=14, family="two_tilted_circles")]
    c += [dict(D=3, K=K, mot=m) for K in (9, 12) for m in ("radial", "planar0", "planar_offset")]
    c += [dict(D=3, K=9, mot="planar_offset", integer_free=True), dict(D=3, K=9, integer_free=True),
          dict(D=3, K=8, integer_free=True)]
    return c
