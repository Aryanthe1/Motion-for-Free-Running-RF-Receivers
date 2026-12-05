"""Bound for the held-out prediction from the RAW per-burst single differences. Written to share nothing with
the solver or with score.crb: no double differences, no slot correction, no per-epoch oscillator unknowns.

Model of burst (n, s):  y = theta0 + omega0 t + kappa u_e . (b_n + known motion within the epoch) + noise
noise = receivers' phase noise (covariance 2 C(lag), correlated across the WHOLE record) + receiver noise.
Unknowns: directions of emitters 2..K (emitter 1 fixes the frame), b_n for every epoch, theta0, omega0.
The only shared ingredient is the noise statistics (phase_noise.cov_lags), which is the stated truth model.
2D only. Host float64.
"""
import numpy as np
from cpsfm import phase_noise

def crb(c, truth, sigma_sd, run=0, free_per_epoch=False, assumed=None):
    """Std (deg, RMS over epochs) per target; None if not identifiable.
    free_per_epoch=True throws away the oscillator's continuity (own phase and frequency every epoch). It is a
    check only: it must then reproduce score.crb, which is derived from double differences.
    assumed: None = the bound. Otherwise the linearised std of a weighted least-squares estimator on this model
    that BELIEVES another noise: {"boost_db": x} (spectrum x dB off) or "white" (equal, independent bursts)."""
    u = truth["u"]; K, D = u.shape
    kap = 2 * np.pi * truth["fc_Hz"] / 3e8
    t = truth["burst_t"]; N, S = t.shape; emit = truth["emit"]
    b = truth["burst_b"][run].reshape(N, S, D)
    tt = t.ravel()
    Sig = sigma_sd**2 * np.eye(N * S)
    C = None
    if c["noise"]:
        C = phase_noise.cov_lags(c["slot_s"], 2048 / 40e6, truth["fc_Hz"], c["noise_boost_db"])
        idx = np.rint(tt / c["slot_s"]).astype(int)
        C = 2 * C[np.abs(idx[:, None] - idx[None])]
        Sig += C
    Wmodel = Sig                                          # what the estimator weights by
    if assumed == "white":
        Wmodel = np.eye(N * S)
    elif assumed is not None:
        Wmodel = sigma_sd**2 * np.eye(N * S) + C * 10 ** (assumed["boost_db"] / 10)
    nang = K - 1
    J = np.zeros((N * S, nang + D * N + (2 * N if free_per_epoch else 2)))
    for n in range(N):
        for s in range(S):
            row, e = n * S + s, emit[s]
            ang = np.arctan2(u[e, 1], u[e, 0])
            if e > 0:
                J[row, e - 1] = kap * (b[n, s] @ np.array([-np.sin(ang), np.cos(ang)]))
            J[row, nang + D * n: nang + D * n + D] = kap * u[e]
    if free_per_epoch:
        for n in range(N):
            J[n * S:(n + 1) * S, nang + D * N + 2 * n] = 1.0
            J[n * S:(n + 1) * S, nang + D * N + 2 * n + 1] = t[n] - t[n].mean()
    else:
        J[:, -2] = 1.0
        J[:, -1] = tt - tt.mean()
    L = np.linalg.cholesky(Wmodel)
    Jw = np.linalg.solve(L, J)
    scale = np.linalg.norm(Jw, axis=0); scale[scale == 0] = 1
    _, sv, Vt = np.linalg.svd(Jw / scale, full_matrices=False)
    if Jw.shape[0] < Jw.shape[1] or sv[-1] < 1e-8 * sv[0]:
        return None
    Cov = (Vt.T / sv**2) @ Vt / np.outer(scale, scale)
    if assumed is not None:                              # sandwich: estimator gain applied to the TRUE noise
        gain = Cov @ np.linalg.solve(L.T, Jw).T
        Cov = gain @ Sig @ gain.T
    g = kap * (truth["targets"] - u[0])
    var = np.zeros(len(g))
    for n in range(N):
        i = nang + D * n
        var += np.einsum("td,de,te->t", g, Cov[i:i + D, i:i + D], g)
    return np.rad2deg(np.sqrt(var / N))
