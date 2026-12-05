"""WP3 scoring and bounds. The ONLY place gauge information (target direction relative to emitter 1, and
emitter 2's side) is used. Host NumPy; small matrices."""
import numpy as np, backend as B
from cpsfm import stage_a as sa, phase_noise as pn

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

def score(est, truth, half=0.3):
    """Held-out phase error per target, integer success, cycle slips, ambiguity."""
    dd = B.asnumpy(est["dd"]); R, N, K1 = dd.shape
    ut = truth["targets"]; KAPPA = 2 * np.pi * truth["fc_Hz"] / 3e8
    t_err, t_in = [], []
    err = np.empty((R, N, len(ut))); int_ok = np.ones(R, bool); amb = np.zeros(R, bool)
    k_true = np.round((truth["dd"] - dd) / (2 * np.pi))   # cycle offset of the unwrapped series
    for w in est["windows"]:
        U, b, ints = (B.asnumpy(w[k]) for k in ("U", "b", "ints"))
        s, n = w["start"], b.shape[1]
        int_ok &= (ints == np.round(np.median(k_true[:, s:s + n], axis=1))).all(1)
        amb |= B.asnumpy(w["amb"])
        M = gauge_map(truth["u"], U)
        # how far the delay-based start estimate is from the truth, in the solver's frame
        diff = B.asnumpy(w["b_timing"]) - np.einsum("rij,rj->ri", M, truth["b"][:, s:s + n].mean(1))
        t_err.append(np.linalg.norm(diff, axis=1)); t_in.append(np.abs(diff).max(1) <= half)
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
    t_err = np.concatenate(t_err); t_in = np.concatenate(t_in)
    return {"_good": good, "_intok": int_ok, "_amb": amb, "_run_ms": (d**2).mean(1), "timing_error_m_median_p90": [float(np.median(t_err)), float(np.percentile(t_err, 90))],
            "truth_inside_timing_box": float(t_in.mean()), "runs": R, "integer_success": float(int_ok.mean()), "ambiguous_fraction": float(amb.mean()),
            "heldout_rms_deg": np.sqrt((d**2).mean((0, 1))).tolist(),
            "heldout_median_abs_deg": np.median(np.abs(d), axis=(0, 1)).tolist(),
            "heldout_rms_deg_integer_ok": np.sqrt((d[good]**2).mean((0, 1))).tolist() if good.any() else None,
            "slips_true": int(slips.sum()), "slips_detected": int((slip_core & near).sum()),
            "slip_flags": int(fl.sum()), "slip_false_flags": int((fl & ~slnear).sum())}

def noise_model(c, K, S_occ_bw, wander=True):
    """Covariance of the (K-1) DD phases of one epoch [rad^2] and the single-difference burst sd (no wander).
    DD = M e, with e the per-burst single differences: AWGN (variance sig^2) plus two receivers' phase noise."""
    S, occ = sa.make_preamble(S_occ_bw, 5)
    sig = np.sqrt(2) * sa.crb(occ, c["snr_db"])[0]
    if c["mode"] == "fdma":
        slots = np.zeros(K, int); Mx = np.hstack([-np.ones((K - 1, 1)), np.eye(K - 1)])
    else:
        slots = np.r_[0, np.arange(1, K), K + 1]; a = np.arange(1, K) / (K + 1)
        Mx = np.hstack([-(1 - a)[:, None], np.eye(K - 1), -a[:, None]])
    E = sig**2 * np.eye(len(slots))
    if c["noise"] and wander:
        C = pn.cov_lags(c["slot_s"], sa.NTOT / sa.FS, float(c["fc_Hz"]), c["noise_boost_db"])
        if c["mode"] != "fdma":
            E += 2 * C[np.abs(slots[:, None] - slots[None])]
        # FDMA bursts are simultaneous: the oscillator term is common to all and cancels in DD
    return Mx @ E @ Mx.T, sig

def crb(c, truth, wander, run=0, budget=False):
    """Std (deg) of the held-out prediction per target with per-epoch (theta,b) free, u1 fixed, integers known.
    RMS over epochs (first run's trajectory). None when not identifiable.

    FDMA: the receivers' clock offset (delta0 + rate*t, the generator's model) is unknown. It turns each emitter's
    phase by -2 pi df_k delta and is observed through the single-difference delays, which enter as extra data.
    budget=True (FDMA only) is NOT a bound: it adds the noise of the solver's own correction (an independent
    degree-7 fit of each emitter's delay over the record) to the phase-only value."""
    u, b = truth["u"], truth["b"][run]; K, D = u.shape
    cov, sig = noise_model(c, K, truth["bw_Hz"], wander)
    KAPPA = 2 * np.pi * truth["fc_Hz"] / 3e8
    if K - 1 < D:
        return None, sig
    W = np.linalg.inv(cov)
    A = KAPPA * (u[1:] - u[:1])                           # (K-1,D)
    kap = np.full(K, KAPPA); clock = c["mode"] == "fdma" and not budget
    if c["mode"] == "fdma":
        df = (np.arange(K) - (K - 1) / 2) * c["fdma_spacing_Hz"]
        sa_S, occ = sa.make_preamble(truth["bw_Hz"], 5)
        sig_t = np.sqrt(2) * sa.crb(occ, c["snr_db"])[1]  # single-difference delay noise, s
    if clock:
        kap = 2 * np.pi * (truth["fc_Hz"] + df) / 3e8
        A = np.vstack([kap[1:, None] * u[1:] - kap[0] * u[:1], -u / 3e8])     # DD phases, then K delays
        W = np.block([[W, np.zeros((K - 1, K))], [np.zeros((K, K - 1)), np.eye(K) / sig_t**2]])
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
    Dn = np.zeros((len(b), len(A), len(cols) + (2 if clock else 0)))
    for j, (k, p) in enumerate(cols):
        v = kap[k] * (b @ du[p][k])
        if k:
            Dn[:, k - 1, j] += v
        else:
            Dn[:, :K - 1, j] -= v[:, None]
        if clock:
            Dn[:, K - 1 + k, j] = -(b @ du[p][k]) / 3e8
    if clock:                                            # delta0 [ns] and its rate [ns/s]
        t = np.arange(len(b)) * c["epoch_s"]; t -= t.mean()
        col = np.r_[-2 * np.pi * (df[1:] - df[0]), np.ones(K)] * 1e-9
        Dn[:, :, -2] = col; Dn[:, :, -1] = col * t[:, None]
    F = np.einsum("nij,ik,nkl->jl", Dn, P, Dn)
    s = np.linalg.svd(F, compute_uv=False)
    if Dn.shape[2] and s[-1] <= 1e-10 * s[0]:     # not identifiable
        return None, sig
    Fi = np.linalg.inv(F)
    H = np.einsum("ij,njl->nil", Q @ A.T @ W, Dn)         # (N,D,p)
    covb = Q + H @ Fi @ H.transpose(0, 2, 1)
    g = KAPPA * (truth["targets"] - u[0])                 # (T,D)
    var = np.einsum("td,nde,te->nt", g, covb, g)
    if budget:
        N = len(b); x = np.linspace(-1, 1, N); V7 = np.stack([x**i for i in range(8)], 1)
        H8 = V7 @ np.linalg.solve(V7.T @ V7, V7.T)       # the solver's smoother
        T = 2 * np.pi * np.hstack([-np.ones((K - 1, 1)), np.eye(K - 1)]) * df      # delay noise -> DD phase
        E = Q @ A.T @ W @ T
        Bm = np.einsum("nij,ik,kl->njl", Dn, P, T)        # (N,p,K)
        gH = np.einsum("td,ndp->tnp", g, H) @ Fi          # (T,N,p)
        bias_z = (H8 - np.eye(N)) @ (-(b @ u.T) / 3e8)    # smoothing error of the geometric delay
        gE = g @ E
        for i in range(len(g)):
            Lam = -np.einsum("np,mpk->nmk", gH[i], Bm)
            Lam[np.arange(N), np.arange(N)] += gE[i]
            noise = sig_t**2 * (np.einsum("nmk,mj->njk", Lam, H8)**2).sum((1, 2))
            var[:, i] += noise + np.einsum("nmk,mk->n", Lam, bias_z)**2
    sd = np.rad2deg(np.sqrt(var.mean(0)))
    return (sd.tolist() if np.all(sd < 180) else None), sig      # beyond 180 deg: numerically unidentifiable
