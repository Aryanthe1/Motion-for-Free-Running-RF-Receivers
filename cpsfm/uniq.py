"""WP2.2: global uniqueness by batched multi-start Levenberg-Marquardt on noise-free data. float64.

Data Y = V A' (V=[1 U], A=[theta, b]). Variable projection removes theta_n, b_n: the residual is the part of
Y outside span[1 U'], so only the K directions are searched. Y is compressed to D+1 columns (same cost).
Solutions are compared through the Gram matrix U'U'^T, which is invariant to rotation and reflection.
rank2=True sets theta=0 (no oscillator wander), so the data have rank D instead of D+1.
"""
import numpy as np, backend as B
from cpsfm.identify import sphere

def residual(U, Y):
    xp = B.xp
    V = xp.concatenate([xp.ones(U.shape[:2] + (1,)), U], 2)
    Vt = xp.swapaxes(V, 1, 2)
    G = Vt @ V + 1e-13 * xp.eye(V.shape[2])
    Vp = xp.linalg.solve(G, Vt)
    X = Vp @ Y
    return Y - V @ X, V, Vp, X

def solve(U0, Y, iters):
    xp = B.xp; U = U0; nb, K, D = U.shape
    r = residual(U, Y)[0]; cost = (r**2).sum((1, 2)); mu = xp.full(nb, 1e-2); I = xp.eye(D * K)
    for _ in range(iters):
        r, V, Vp, X = residual(U, Y)
        P = xp.eye(K) - V @ Vp
        T = xp.eye(D) - U[..., :, None] * U[..., None, :]          # tangent projector per emitter
        a = xp.einsum("bkde,bej->bkdj", T, X[:, 1:])
        c = xp.einsum("bkde,bei->bkdi", T, Vp[:, 1:])
        J = -(xp.einsum("bik,bkdj->bijkd", P, a) + xp.einsum("bkdi,bkj->bijkd", c, r))
        J = J.reshape(nb, -1, K * D); Jt = xp.swapaxes(J, 1, 2)
        H = Jt @ J; g = Jt @ r.reshape(nb, -1, 1)
        step = -xp.linalg.solve(H + mu[:, None, None] * I, g).reshape(nb, K, D)
        Un = U + xp.einsum("bkde,bke->bkd", T, step)
        Un /= xp.linalg.norm(Un, axis=2, keepdims=True)
        cn = (residual(Un, Y)[0]**2).sum((1, 2))
        better = cn < cost
        U = xp.where(better[:, None, None], Un, U); cost = xp.where(better, cn, cost)
        mu = xp.clip(xp.where(better, mu * 0.3, mu * 4), 1e-12, 1e6)
    return U, cost

def run_case(D, K, ngeom=100, nstart=200, iters=150, seed=0, rank2=False,
             res_tol=1e-9, gram_tol=1e-4):
    g = np.random.default_rng(seed)
    U = sphere(g, ngeom, K, D)
    A = np.eye(D + 1) + 0.3 * g.standard_normal((ngeom, D + 1, D + 1))
    if rank2:
        A[:, :, 0] = 0
    Y = np.concatenate([np.ones((ngeom, K, 1)), U], 2) @ A
    Y /= np.linalg.norm(Y, axis=(1, 2), keepdims=True)
    S = sphere(g, ngeom * nstart, K, D)
    sols, costs = [], []
    for j in range(0, ngeom * nstart, 20000):
        e = min(j + 20000, ngeom * nstart)
        sl, c = solve(B.xp.asarray(S[j:e]), B.xp.asarray(Y[np.arange(j, e) // nstart]), iters)
        sols.append(B.asnumpy(sl)); costs.append(B.asnumpy(c))
    sols = np.concatenate(sols).reshape(ngeom, nstart, K, D)
    res = np.sqrt(np.concatenate(costs)).reshape(ngeom, nstart)
    nconv, ndist, truth_only = [], [], []
    for i in range(ngeom):
        s = sols[i][res[i] < res_tol]
        Gm = (s @ s.transpose(0, 2, 1)).reshape(len(s), K * K)
        reps = []
        for row in Gm:
            if not any(np.abs(row - q).max() < gram_tol for q in reps):
                reps.append(row)
        nconv.append(len(s)); ndist.append(len(reps))
        truth_only.append(len(reps) == 1 and np.abs(reps[0] - (U[i] @ U[i].T).ravel()).max() < gram_tol)
    nconv, ndist = np.array(nconv), np.array(ndist); has = nconv > 0
    return {"D": D, "K": K, "rank2_data": rank2, "geometries": ngeom, "starts": nstart, "iters": iters, "seed": seed,
            "geometries_with_solution": int(has.sum()),
            "median_converged_starts": float(np.median(nconv)),
            "distinct_median": float(np.median(ndist[has])) if has.any() else 0.0,
            "distinct_max": int(ndist.max()),
            "frac_unique_and_true": float(np.mean(np.array(truth_only)[has])) if has.any() else 0.0}
