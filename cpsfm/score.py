"""WP3 scoring and bounds. The ONLY place gauge information (target direction relative to emitter 1, and
emitter 2's side) is used. Host NumPy; small matrices."""
import numpy as np, backend as B
from cpsfm import stage_a as sa
from cpsfm.sim import FC, KAPPA, noise_params

wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi

def gauge_map(u_true, U_est):
    """Matrices M (R,D,D) with u_est = M u_true for the frame fixed by u1, u2 (and u3 handedness in 3D)."""
    D = u_true.shape[1]
    def frame(a, b):
        e1 = a / np.linalg.norm(a, axis=-1, keepdims=True)
        e2 = b - (b * e1).sum(-1, keepdims=True) * e1
        return e1, e2 / np.linalg.norm(e2, axis=-1, keepdims=True)
    t1, t2 = frame(u_true[0], u_true[1]); e1, e2 = frame(U_est[:, 0], U_est[:, 1])
    if D == 2:                                           # side bit: sign of cross(u1,u2); e2 already carries it
        return e1[:, :, None] * t1[None, None] + e2[:, :, None] * t2[None, None]
    h = np.sign(np.linalg.det(u_true[:3]))
    t3 = np.cross(t1, t2)
    e3 = np.cross(e1, e2) * (h * np.sign(np.linalg.det(U_est[:, :3])))[:, None]
    return e1[:, :, None] * t1[None, None] + e2[:, :, None] * t2[None, None] + e3[:, :, None] * t3[None, None]

def score(est, truth):
    """Held-out phase error per target, integer success, cycle slips, ambiguity."""
    dd = B.asnumpy(est["dd"]); R, N, K1 = dd.shape
    ut = truth["targets"]
    err = np.empty((R, N, len(ut))); int_ok = np.ones(R, bool); amb = np.zeros(R, bool)
    k_true = np.round((truth["dd"] - dd) / (2 * np.pi))   # cycle offset of the unwrapped series
    for w in est["windows"]:
        U, b, ints = (B.asnumpy(w[k]) for k in ("U", "b", "ints"))
        s, n = w["start"], b.shape[1]
        int_ok &= (ints == np.round(np.median(k_true[:, s:s + n], axis=1))).all(1)
        amb |= B.asnumpy(w["amb"])
        M = gauge_map(truth["u"], U)
        utest = np.einsum("rij,tj->rti", M, ut)
        pred = KAPPA * np.einsum("rnd,rtd->rnt", b, utest - U[:, None, 0])
        err[:, s:s + n] = wrap(pred - truth["dd_target"][:, s:s + n])
    slips = np.abs(np.diff(k_true, axis=1)) > 0          # (R,N-1,K-1): truth cycle slips
    fl = B.asnumpy(est["flags"])                          # (R,N-2,K-1): flag at step n-1 -> n
    near = fl.copy(); near[:, :-1] |= fl[:, 1:]; near[:, 1:] |= fl[:, :-1]
    slip_core = slips[:, 1:]
    slnear = slip_core.copy(); slnear[:, :-1] |= slip_core[:, 1:]; slnear[:, 1:] |= slip_core[:, :-1]
    d = np.rad2deg(err)
    good = int_ok & ~amb
    return {"runs": R, "integer_success": float(int_ok.mean()), "ambiguous_fraction": float(amb.mean()),
            "heldout_rms_deg": np.sqrt((d**2).mean((0, 1))).tolist(),
            "heldout_median_abs_deg": np.median(np.abs(d), axis=(0, 1)).tolist(),
            "heldout_rms_deg_integer_ok": np.sqrt((d[good]**2).mean((0, 1))).tolist() if good.any() else None,
            "slips_true": int(slips.sum()), "slips_detected": int((slip_core & near).sum()),
            "slip_flags": int(fl.sum()), "slip_false_flags": int((fl & ~slnear).sum())}

def noise_model(c, K, S_occ_bw, wander=True):
    """Covariance of the (K-1) DD phases of one epoch [rad^2] and the single-difference burst sd (no wander)."""
    S, occ = sa.make_preamble(S_occ_bw, 5)
    sig = np.sqrt(2) * sa.crb(occ, c["snr_db"])[0]
    h0 = noise_params(c["adev_1s"], c["white_fraction"])[0] if (c["adev_1s"] and wander) else 0.0
    q = 2 * (2 * np.pi * FC)**2 * h0 / 2                 # rad^2/s of the two receivers' relative white-FM walk
    s2 = sig**2 + q * (sa.NTOT / sa.FS) / 12             # in-burst walk averaged over the preamble
    if c["mode"] == "fdma":
        return s2 * (np.eye(K - 1) + 1), sig
    a = np.arange(1, K) / (K + 1); Tref = (K + 1) * c["slot_s"]
    cov = s2 * (np.eye(K - 1) + np.outer(1 - a, 1 - a) + np.outer(a, a))
    cov += q * Tref * (np.minimum.outer(a, a) - np.outer(a, a))          # Brownian bridge between ref bursts
    return cov, sig

def crb(c, truth, wander, run=0):
    """Std (deg) of the held-out prediction per target with per-epoch (theta,b) free, u1 fixed, integers known.
    RMS over epochs (first run's trajectory). None when not identifiable."""
    u, b = truth["u"], truth["b"][run]; K, D = u.shape
    cov, sig = noise_model(c, K, truth["bw_Hz"], wander)
    if K - 1 < D:
        return None, sig
    W = np.linalg.inv(cov)
    A = KAPPA * (u[1:] - u[:1])                           # (K-1,D)
    Q = np.linalg.inv(A.T @ W @ A)
    P = W - W @ A @ Q @ A.T @ W
    if D == 2:
        du = [np.stack([-u[:, 1], u[:, 0]], 1)]
    else:
        t1 = np.cross(u, [0, 0, 1.0]); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        du = [t1, np.cross(u, t1)]
        tin = u[0] - (u[0] @ u[1]) * u[1]; tin /= np.linalg.norm(tin)
        du[0][1] = tin; du[1][1] = np.cross(u[1], tin)   # fixed component (1,1) is out of the u1-u2 plane
    cols = [(k, p) for k in range(K) for p in range(D - 1)]
    fixed = {(0, p) for p in range(D - 1)} | ({(1, 1)} if D == 3 else set())
    cols = [x for x in cols if x not in fixed]
    Dn = np.zeros((len(b), K - 1, len(cols)))
    for j, (k, p) in enumerate(cols):
        v = KAPPA * (b @ du[p][k])
        if k:
            Dn[:, k - 1, j] += v
        else:
            Dn[:, :, j] -= v[:, None]
    F = np.einsum("nij,ik,nkl->jl", Dn, P, Dn)
    s = np.linalg.svd(F, compute_uv=False)
    if len(cols) and s[-1] <= 1e-10 * s[0]:
        return None, sig
    Fi = np.linalg.inv(F)
    H = np.einsum("ij,njl->nil", Q @ A.T @ W, Dn)         # (N,D,p)
    covb = Q + H @ Fi @ H.transpose(0, 2, 1)
    g = KAPPA * (truth["targets"] - u[0])                 # (T,D)
    var = np.einsum("td,nde,te->nt", g, covb, g)
    return np.rad2deg(np.sqrt(var.mean(0))).tolist(), sig
