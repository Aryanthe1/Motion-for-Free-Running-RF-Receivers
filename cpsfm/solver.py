"""WP3 processing and solver. Takes OBSERVABLES ONLY.

This module imports nothing from sim or score and has no argument for truth, emitter directions, the target
direction or emitter 2's side, so the gauge information cannot reach the solve, the initialisation or any
normalisation (tests/test_wp3.py enforces both). Units: baselines in metres, y = [0, DD/kappa].
"""
import numpy as np, backend as B

C = 3e8

# Failure detectors. Both use observables only. Neither changes any solver decision.
# FROZEN before stage 2. Chosen on the 2000-run development set (random trajectory, K = 9, seeds 109 + 1000j,
# j = 0..4). DO NOT RE-TUNE. Stage 2 is their held-out test: if they do worse there, that is the result.
WHITENESS_MAX = 1.5         # after the solve: flag if the residual whiteness ratio exceeds this
PRESCREEN_ASPECT = 0.05     # before the solve: flag if the double-difference aspect ratio is below this

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def double_differences(obs, use_arrival=True):
    """Wrapped DD phase (R,N,K-1) rad and DD delay (R,N,K-1) s from per-burst estimates."""
    xp = B.xp
    ph, dl, cf = (xp.asarray(obs[k]) for k in ("phase", "delay", "cfo"))
    sd, sdt, sdf = ph[..., 1] - ph[..., 0], dl[..., 1] - dl[..., 0], cf[..., 1] - cf[..., 0]   # (R,N,S)
    K = obs["K"]
    if obs["mode"] == "fdma":
        N = sd.shape[1]
        s = xp.linspace(-1, 1, N); P = xp.stack([s**p for p in range(8)], 1)
        smooth = P @ xp.linalg.solve(P.T @ P, P.T @ sdt.transpose(1, 0, 2).reshape(N, -1))
        smooth = smooth.reshape(N, sd.shape[0], K).transpose(1, 0, 2)     # degree-7 fit over the record
        sd = sd + 2 * np.pi * xp.asarray(obs["df_Hz"])[None, None] * smooth
        return wrap(sd[..., 1:] - sd[..., :1]), sdt[..., 1:] - sdt[..., :1]
    # TDMA: bursts are [ref, 2..K, ref again]; the reference pair measures the drift rate
    dlt = obs["slot_s"]
    nom = xp.concatenate([xp.arange(K), xp.asarray([K + 1.0])]) * dlt          # slot times: 0, 1..K-1, K+1
    tau = xp.broadcast_to(nom, sd.shape)
    if use_arrival:                                      # when each burst actually arrived (mean of the receivers)
        arr = xp.asarray(obs["arrival"]).mean(-1)
        tau = nom + (arr - arr[..., :1])
    Tref = tau[..., -1]
    a = tau[..., 1:K] / Tref[..., None]
    d = wrap(sd[..., -1] - sd[..., 0])
    coarse = sdf.mean(-1)                                # burst CFO only picks the cycle
    total = d + 2 * np.pi * xp.round(coarse * Tref - d / (2 * np.pi))
    dd = wrap(sd[..., 1:K] - sd[..., :1] - a * total[..., None])
    tdd = sdt[..., 1:K] - sdt[..., :1] - a * (sdt[..., -1:] - sdt[..., :1])
    return dd, tdd

def unwrap_and_align(dd, tdd, obs):
    """Unwrap along epochs, flag suspect steps, and (TDMA) interpolate each slot back to the epoch time."""
    xp = B.xp
    u = xp.unwrap(dd, axis=1)
    pred_err = u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]     # constant-velocity innovation
    flags = xp.abs(pred_err) > np.pi / 2
    if obs["mode"] == "tdma":
        K = obs["K"]
        frac = xp.arange(1, K) * obs["slot_s"] / obs["epoch_s"]
        def align(v):
            d = xp.diff(v, axis=1); d = xp.concatenate([d[:, :1], d], 1)
            return v - frac[None, None] * d
        u, tdd = align(u), align(tdd)
    return u, tdd, flags

def conditioning(dd, D):
    """A PRIORI, from the unwrapped double differences alone (nothing solved). dd (R,N,K-1).
    Returns the aspect ratio s_D / s_1 of the mean-removed data and its effective rank exp(entropy of s^2).
    In 2D the two are monotone functions of each other up to the noise singular values."""
    xp = B.xp
    s = xp.linalg.svd(dd - dd.mean(1, keepdims=True), compute_uv=False)
    p = s**2 / (s**2).sum(1, keepdims=True)
    return s[:, min(D, s.shape[1]) - 1] / s[:, 0], xp.exp(-(p * xp.log(p + 1e-30)).sum(1))

def _y(dd_m):
    return B.xp.concatenate([B.xp.zeros(dd_m.shape[:2] + (1,)), dd_m], 2)            # (R,N,K)

def _V(U):
    return B.xp.concatenate([B.xp.ones(U.shape[:-1] + (1,)), U], -1)

def lm(U, L, iters):
    """Batched Levenberg-Marquardt on cost ||P_perp([1 U]) L||^2. U (n,K,D) unit rows, L (n,K,K)."""
    xp = B.xp; n, K, D = U.shape
    I = xp.eye(D * K)
    def parts(U):
        V = _V(U); Vt = V.swapaxes(1, 2)
        Vp = xp.linalg.solve(Vt @ V + 1e-12 * xp.eye(D + 1), Vt)
        X = Vp @ L
        return L - V @ X, V, Vp, X
    r, V, Vp, X = parts(U); cost = (r**2).sum((1, 2)); mu = xp.full(n, 1e-2)
    for _ in range(iters):
        P = xp.eye(K) - V @ Vp
        T = xp.eye(D) - U[..., :, None] * U[..., None, :]
        a = xp.einsum("bkde,bej->bkdj", T, X[:, 1:]); c = xp.einsum("bkde,bei->bkdi", T, Vp[:, 1:])
        J = -(xp.einsum("bik,bkdj->bijkd", P, a) + xp.einsum("bkdi,bkj->bijkd", c, r)).reshape(n, -1, K * D)
        Jt = J.swapaxes(1, 2)
        step = -xp.linalg.solve(Jt @ J + mu[:, None, None] * I, Jt @ r.reshape(n, -1, 1)).reshape(n, K, D)
        Un = U + xp.einsum("bkde,bke->bkd", T, step); Un /= xp.linalg.norm(Un, axis=2, keepdims=True)
        rn, Vn, Vpn, Xn = parts(Un); cn = (rn**2).sum((1, 2)); ok = cn < cost
        pick = lambda new, old: xp.where(ok[:, None, None], new, old)
        U, r, V, Vp, X = pick(Un, U), pick(rn, r), pick(Vn, V), pick(Vpn, Vp), pick(Xn, X)
        cost = xp.where(ok, cn, cost); mu = xp.clip(xp.where(ok, mu * 0.3, mu * 4), 1e-12, 1e8)
    return U, cost

def _sqrt(G):
    xp = B.xp
    w, Q = xp.linalg.eigh(G)
    return Q * xp.sqrt(xp.clip(w, 0, None))[:, None, :]

def solve_directions(y, D, starts, iters, seed):
    """Integer-free: directions from phase changes. Returns U (R,K,D), ambiguous (R,) bool."""
    xp = B.xp; R, N, K = y.shape
    yc = y - y.mean(1, keepdims=True)
    G = yc.swapaxes(1, 2) @ yc
    G /= xp.trace(G, axis1=1, axis2=2)[:, None, None]
    L = _sqrt(G)
    g = np.random.default_rng(seed).standard_normal((R, starts, K, D))
    U0 = xp.asarray(g / np.linalg.norm(g, axis=3, keepdims=True)).reshape(R * starts, K, D)
    Lr = xp.repeat(L, starts, axis=0)
    us, cs = [], []
    for s in range(0, R * starts, 4000):
        u, c = lm(U0[s:s + 4000], Lr[s:s + 4000], iters); us.append(u); cs.append(c)
    U = xp.concatenate(us).reshape(R, starts, K, D); cost = xp.concatenate(cs).reshape(R, starts)
    best = xp.argmin(cost, 1); Ub = U[xp.arange(R), best]; cb = cost[xp.arange(R), best]
    # ambiguous: another start fits about as well with a different shape (Gram is gauge invariant)
    near = cost <= 1.5 * cb[:, None] + 1e-14
    gram = U @ U.swapaxes(2, 3); gb = (Ub @ Ub.swapaxes(1, 2))[:, None]
    differs = xp.abs(gram - gb).max((2, 3)) > 0.1
    return Ub, (near & differs).any(1), (near & ~differs).sum(1)      # last: starts agreeing with the best

def baselines(U, y):
    """Per-epoch least squares (theta, b) given directions: returns b (R,N,D)."""
    xp = B.xp
    V = _V(U); Vp = xp.linalg.pinv(V) if V.ndim == 2 else xp.linalg.solve(V.swapaxes(1, 2) @ V + 1e-12 * xp.eye(V.shape[2]), V.swapaxes(1, 2))
    return (y @ Vp.swapaxes(1, 2))[..., 1:]

def start_baseline(U, beta, dd, tdd, fc, prior, tape_len=None, half=0.3, tape_tol=0.05):
    """Search the mean baseline. prior="timing": box about the delay-based estimate.
    prior="tape": annulus on the START separation |b(0)| measured with a tape (a scalar, no direction)."""
    xp = B.xp; R, K, D = U.shape
    KAPPA = 2 * np.pi * fc / C
    W = U[:, 1:] - U[:, :1]                              # (R,K-1,D)
    z = xp.angle(xp.exp(1j * (dd - KAPPA * beta @ W.swapaxes(1, 2))).mean(1))        # (R,K-1)
    zt = (-C * tdd - beta @ W.swapaxes(1, 2)).mean(1)
    Wt = W.swapaxes(1, 2)
    b_timing = xp.linalg.solve(Wt @ W + 1e-9 * xp.eye(D), Wt @ zt[..., None])[..., 0]
    step = (C / fc) / (40 if D == 2 else 16)
    if prior == "timing":
        h = half if D == 2 else min(half, 0.2); centre = b_timing        # half-width of the timing box
    else:
        h = float(tape_len.max()) + tape_tol; centre = xp.zeros((R, D))
    ax = xp.arange(-h, h + step / 2, step)
    grid = xp.stack([m.ravel() for m in xp.meshgrid(*([ax] * D), indexing="ij")], 1)
    best = xp.zeros((R, D))
    chunk = max(1, int(4e6 // (len(grid) * (K - 1))))
    for s in range(0, R, chunk):
        e = min(R, s + chunk)
        pts = centre[s:e, None] + grid[None]                                          # (r,G,D)
        cost = -xp.cos(KAPPA * pts @ Wt[s:e] - z[s:e, None]).sum(2)
        if prior == "tape":                              # mean position + beta(0) must have the taped length
            L0 = xp.linalg.norm(pts + beta[s:e, :1], axis=2)
            cost = xp.where(xp.abs(L0 - xp.asarray(tape_len[s:e])[:, None]) <= tape_tol, cost, xp.inf)
        best[s:e] = pts[xp.arange(e - s), xp.argmin(cost, 1)]
    return best, b_timing

def solve(obs, seed, prior="timing", tape_len=None, starts=40, iters=80, window=None, half=0.3, use_arrival=True):
    """Full chain. window=None uses the whole record; otherwise independent consecutive windows."""
    xp = B.xp; D = obs["D"]; fc = obs["fc_Hz"]; KAPPA = 2 * np.pi * fc / C
    dd, tdd = double_differences(obs, use_arrival)
    dd, tdd, flags = unwrap_and_align(dd, tdd, obs)
    N = dd.shape[1]; window = window or N
    out = []
    for s in range(0, N, window):
        d, t = dd[:, s:s + window], tdd[:, s:s + window]
        aspect, effrank = conditioning(d, D)             # before any solving
        y = _y(d / KAPPA)
        U, amb, support = solve_directions(y, D, starts, iters, seed)
        beta = baselines(U, y - y.mean(1, keepdims=True))
        b0, bt = start_baseline(U, beta, d, t, fc, prior, tape_len, half)
        W = U[:, 1:] - U[:, :1]
        pred = KAPPA * (b0[:, None] + beta) @ W.swapaxes(1, 2)
        ints = xp.round(xp.median((pred - d) / (2 * np.pi), axis=1))                  # (R,K-1)
        ya = _y((d + 2 * np.pi * ints[:, None]) / KAPPA)
        G = ya.swapaxes(1, 2) @ ya; G /= xp.trace(G, axis1=1, axis2=2)[:, None, None]
        Ur, _ = lm(U, _sqrt(G), iters)                   # refinement with integers: uses absolute phase
        b = baselines(Ur, ya)
        # diagnostics only (no decision uses them). Residual whiteness: noise changes from epoch to epoch, a wrong
        # solution or an unmodelled effect leaves residuals that vary smoothly. Ratio ~1 when only noise is left.
        V = _V(Ur)
        res = ya - (ya @ xp.linalg.solve(V.swapaxes(1, 2) @ V + 1e-12 * xp.eye(D + 1), V.swapaxes(1, 2)).swapaxes(1, 2)) @ V.swapaxes(1, 2)
        white = (res**2).mean((1, 2)) / (xp.diff(res, axis=1)**2).mean((1, 2)) * 2
        out.append({"U": Ur, "b": b, "ints": ints, "amb": amb, "support": support, "residual_ratio": white, "aspect": aspect, "effrank": effrank,
                    "start": s, "b_timing": bt, "b_search": b0})
    return {"windows": out, "dd": dd, "flags": flags}
