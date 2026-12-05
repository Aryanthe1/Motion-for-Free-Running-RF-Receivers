"""Near-field analysis. NO SOLVER: nothing here can find a solution from scratch. SIMULATION, host float64.

Receiver 1 static at the origin, receiver 2 at b_n, emitter positions p_k, integers known:
    DD_k[n] = -kappa [ (|p_k - b_n| - |p_k|) - (|p_1 - b_n| - |p_1|) ],   k = 2..K
Gauge (2D): rotation about receiver 1, fixed by holding emitter 1's bearing (emitter 1 keeps only its range).

rank_fraction  Fisher-rank identifiability, WP2 style (single differences, per-epoch nuisances projected out).
bound          CRB for emitter range, cross-range and the held-out prediction (2D and 3D).
local_fit      Levenberg-Marquardt started NEAR THE TRUTH with integers given. It only checks that the bound
               can be reached locally; it is not an initialisation, integer or ambiguity strategy.
"""
import numpy as np

TOLS = [1e-8, 1e-9, 1e-10, 1e-11]

def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

def model(p1, P, b, kap):
    """p1 (R,D) emitter 1, P (R,M,D) other emitters (or targets), b (R,N,D) receiver 2 -> DD (R,N,M) rad."""
    rng = lambda p: np.linalg.norm(p[:, None] - b[:, :, None], axis=-1) - np.linalg.norm(p, axis=-1)[:, None]
    return -kap * (rng(P) - rng(p1[:, None]))

def jac(rho1, u1, P, b, kap):
    """d model / d b_n -> (R,N,M,D); d model / d [rho1, P_2..P_K] -> (R,N,M,1+M*D). p1 = rho1 * u1."""
    R, M, D = P.shape; N = b.shape[1]
    p1 = rho1[:, None] * u1
    e1 = unit(p1[:, None] - b)                            # (R,N,D)
    ek = unit(P[:, None] - b[:, :, None])                 # (R,N,M,D)
    Jb = kap * (ek - e1[:, :, None])
    Jp = np.zeros((R, N, M, 1 + M * D))
    Jp[..., 0] = (kap * ((e1 - u1[:, None]) * u1[:, None]).sum(-1))[:, :, None]
    for k in range(M):
        Jp[:, :, k, 1 + k * D:1 + (k + 1) * D] = -kap * (ek[:, :, k] - unit(P[:, k])[:, None])
    return Jb, Jp

def _normal(Jb, Jp, Li, r=None):
    Jb = np.einsum("ij,rnjd->rnid", Li, Jb); Jp = np.einsum("ij,rnjp->rnip", Li, Jp)
    out = [np.einsum("rnid,rnie->rnde", Jb, Jb), np.einsum("rnid,rnip->rndp", Jb, Jp), np.einsum("rnip,rniq->rpq", Jp, Jp)]
    if r is not None:
        out += [np.einsum("rnid,rni->rnd", Jb, r), np.einsum("rnip,rni->rp", Jp, r)]
    return out

def bound(p, b, cov, kap, targets=None):
    """p (K,D) true emitters (emitter 1 first), b (N,D) receiver 2, cov (K-1,K-1) per-epoch DD covariance [rad^2],
    targets (T,D) held-out positions, known in the gauge frame. Epochs independent (as score.crb).
    Gauge: emitter 1 keeps only its range; in 3D emitter 2 also stays in the plane of (u1, p2).
    Returns range_sd_m, cross_sd_m (RMS over the free perpendicular directions; emitter 1: 0), heldout_sd_deg
    (RMS over epochs) and cond (reduced Fisher)."""
    K, D = p.shape
    targets = np.zeros((0, D)) if targets is None else targets
    u1 = unit(p[:1]); rho1 = np.linalg.norm(p[:1], axis=1)
    Li = np.linalg.inv(np.linalg.cholesky(cov))
    Jb, Jp = jac(rho1, u1, p[None, 1:], b[None], kap)
    nfull = Jp.shape[-1]; Bm = np.eye(nfull)
    if D == 3:                                            # emitter 2: in-plane components only
        q = p[1] - (p[1] @ u1[0]) * u1[0]; q = q / np.linalg.norm(q)
        Bm = np.delete(Bm, [1, 2, 3], axis=1)
        Bm = np.insert(Bm, 1, 0.0, axis=1); Bm = np.insert(Bm, 1, 0.0, axis=1)
        Bm[1:4, 1] = u1[0]; Bm[1:4, 2] = q
    Jp = Jp @ Bm
    Hbb, Hbp, Hpp = _normal(Jb, Jp, Li)
    Hi = np.linalg.inv(Hbb)[0]; Hbp = Hbp[0]
    S = Hpp[0] - np.einsum("ndp,nde,neq->pq", Hbp, Hi, Hbp)
    Cr = np.linalg.inv(S); Cf = Bm @ Cr @ Bm.T
    rs, xs = [np.sqrt(Cf[0, 0])], [0.0]
    for k in range(1, K):
        Ck = Cf[1 + (k - 1) * D:1 + k * D, 1 + (k - 1) * D:1 + k * D]
        e = unit(p[k]); rs.append(np.sqrt(e @ Ck @ e))
        Pperp = np.eye(D) - np.outer(e, e)
        free = D - 1 - (1 if (D == 3 and k == 1) else 0)
        xs.append(np.sqrt(np.trace(Pperp @ Ck @ Pperp) / free))
    A = np.einsum("nde,nep->ndp", Hi, Hbp)                # Hbb^-1 Hbp per epoch
    e1 = unit(p[0] - b)
    sd = []
    for pt in targets:
        gb = kap * (unit(pt - b) - e1)
        gp = np.zeros((len(b), Cr.shape[0])); gp[:, 0] = kap * ((e1 - u1) * u1).sum(-1)
        w = np.einsum("nd,ndp->np", gb, A) - gp
        v = np.einsum("nd,nde,ne->n", gb, Hi, gb) + np.einsum("np,pq,nq->n", w, Cr, w)
        sd.append(np.rad2deg(np.sqrt(v.mean())))
    sv = np.linalg.svd(S, compute_uv=False)
    return {"range_sd_m": np.array(rs), "cross_sd_m": np.array(xs), "heldout_sd_deg": np.array(sd), "cond": float(sv[0] / sv[-1])}

def local_fit(dd, cov, kap, rho1, u1, P, b, iters=40):
    """Weighted LM over (rho1, P, b_n) for a batch of runs, gauge held by u1 (R,D). Returns rho1, P, b, cost."""
    R, M, D = P.shape; npar = 1 + M * D
    Li = np.linalg.inv(np.linalg.cholesky(cov))
    res = lambda r1, P_, b_: np.einsum("ij,rnj->rni", Li, model(r1[:, None] * u1, P_, b_, kap) - dd)
    r = res(rho1, P, b); cost = (r**2).sum((1, 2)); mu = np.full(R, 1e-3)
    for _ in range(iters):
        Hbb, Hbp, Hpp, gb, gp = _normal(*jac(rho1, u1, P, b, kap), Li, r)
        Hi = np.linalg.inv(Hbb + mu[:, None, None, None] * Hbb * np.eye(D))
        A = Hi @ Hbp
        S = Hpp + mu[:, None, None] * Hpp * np.eye(npar) - np.einsum("rndp,rndq->rpq", Hbp, A)
        dp = np.linalg.solve(S, (-gp + np.einsum("rndp,rnd->rp", A, gb))[..., None])[..., 0]
        db = -np.einsum("rnde,rne->rnd", Hi, gb) - np.einsum("rndp,rp->rnd", A, dp)
        new = (rho1 + dp[:, 0], P + dp[:, 1:].reshape(R, M, D), b + db)
        rn = res(*new); cn = (rn**2).sum((1, 2)); ok = cn < cost
        rho1 = np.where(ok, new[0], rho1); P = np.where(ok[:, None, None], new[1], P)
        b = np.where(ok[:, None, None], new[2], b); r = np.where(ok[:, None, None], rn, r)
        cost = np.where(ok, cn, cost); mu = np.clip(np.where(ok, mu * 0.3, mu * 10), 1e-12, 1e10)
    return rho1, P, b, cost

def rank_fraction(D, K, n=2000, N=30, seed=0, ranges=(3, 15), motion="cloud", extent=0.35, sector=None,
                  both=False, changes=False, fc=915e6):
    """Fraction of random geometries whose Fisher matrix has full rank (modulo gauge), per tolerance.
    Model: SD_k[n] = theta_n - kappa(|p_k - r2_n| - |p_k - r1_n|) (+ c_k if phase changes only).
    motion: cloud (r2 = e_x + extent*N(0,1) per epoch), rotary (circle of radius extent through e_x),
    linear (stage of length extent through e_x, perpendicular to it), radial (|r2| scaled by 1 +- extent).
    both: receiver 1 also moves (cloud of size extent about the origin). sector: directions in a sector/cone (deg).
    Columns are normalised before the SVD."""
    g = np.random.default_rng(seed); kap = 2 * np.pi * fc / 3e8
    if sector is None:
        u = unit(g.standard_normal((n, K, D)))
    elif D == 2:
        a = g.uniform(0, np.deg2rad(sector), (n, K)); u = np.stack([np.cos(a), np.sin(a)], -1)
    else:
        ca = g.uniform(np.cos(np.deg2rad(sector / 2)), 1, (n, K)); ph = g.uniform(0, 2 * np.pi, (n, K)); sa = np.sqrt(1 - ca**2)
        u = np.stack([ca, sa * np.cos(ph), sa * np.sin(ph)], -1)
    p = u * g.uniform(*ranges, (n, K, 1))
    ex = np.eye(D)[0]; t = np.arange(N) / N; w = 2 * np.pi * t
    if motion == "cloud":
        r2 = ex + extent * g.standard_normal((n, N, D))
    else:
        c = np.zeros((N, D))
        if motion == "rotary":
            c[:, 0] = extent * (np.cos(w) - 1); c[:, 1] = extent * np.sin(w)
            if D == 3:
                c[:, 2] = 0.6 * extent * np.sin(2 * w)
            c += ex
        elif motion == "linear":
            c[:, 1] = extent * (t - 0.5); c += ex
        elif motion == "radial":
            c = ex * (1 + extent * np.sin(w))[:, None]
        r2 = np.broadcast_to(c, (n, N, D))
    r1 = extent * g.standard_normal((n, N, D)) if both else np.zeros((n, N, D))
    e = lambda r: unit(p[:, None] - r[:, :, None])
    e1, e2 = e(r1), e(r2)
    A = np.concatenate([np.ones((n, N, K, 1)), kap * e2] + ([-kap * e1] if both else []), 3)
    gauge = D * (D - 1) // 2 + (D if (both or changes) else 0) + (1 if changes else 0)
    if K <= A.shape[3]:
        return {"frac_identifiable": {f"{x:.0e}": 0.0 for x in TOLS}, "gauge": gauge, "smin_rel_median": 0.0}
    S = np.zeros((n, N, K, D * K))
    for k in range(K):
        S[:, :, k, D * k:D * k + D] = -kap * (e2[:, :, k] - e1[:, :, k])
    if changes:
        S = np.concatenate([S, np.broadcast_to(np.eye(K), (n, N, K, K))], 3)
    Q = np.linalg.qr(A, mode="complete")[0][..., A.shape[3]:]
    J = (Q.swapaxes(2, 3) @ S).reshape(n, -1, S.shape[3])
    J = J / np.maximum(np.linalg.norm(J, axis=1, keepdims=True), 1e-300)
    sv = np.linalg.svd(J, compute_uv=False); ncol = S.shape[3]
    need = ncol - gauge
    if sv.shape[1] < need:
        return {"frac_identifiable": {f"{x:.0e}": 0.0 for x in TOLS}, "gauge": gauge, "smin_rel_median": 0.0}
    return {"frac_identifiable": {f"{x:.0e}": float(((sv > x * sv[:, :1]).sum(1) == need).mean()) for x in TOLS},
            "gauge": gauge, "smin_rel_median": float(np.median(sv[:, need - 1] / sv[:, 0]))}
