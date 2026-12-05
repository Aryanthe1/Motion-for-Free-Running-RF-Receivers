"""Port of sigsim.py + e1_sim.py / e1_mpsweep.py. No Python loop over bursts. complex64/float32 by default."""
import zlib, numpy as np, backend as B

FS, NSYM, NREP = 40e6, 256, 8
NTOT = NSYM * NREP; NC = NTOT // 2
F = np.fft.fftfreq(NSYM, 1 / FS)

def make_preamble(bw, seed):
    g = np.random.default_rng(seed); occ = np.abs(F) < bw / 2
    S = np.zeros(NSYM, complex)
    S[occ] = np.exp(1j * np.pi / 2 * g.integers(0, 4, occ.sum()))
    return S / np.sqrt(np.mean(np.abs(np.fft.ifft(S)) ** 2)), occ

def bursts(S, occ, M, g, snr_db, mp, cfo_max=46e3, double=False):
    xp = B.xp
    fl, cx = (xp.float64, xp.complex128) if double else (xp.float32, xp.complex64)
    uni = lambda lo, hi: lo + (hi - lo) * g.random(M)            # float64 truth bookkeeping
    tau, phi, cfo = uni(0, 2 / FS), uni(-np.pi, np.pi), uni(-cfo_max, cfo_max)
    f = xp.asarray(F)
    Hch = xp.exp(-2j * np.pi * f[None] * tau[:, None]).astype(cx)
    if mp is not None:
        npath, (glo, ghi), (dlo, dhi) = mp
        for _ in range(npath):
            a = 10 ** (uni(glo, ghi) / 20) * xp.exp(1j * uni(-np.pi, np.pi)); d = uni(dlo, dhi)
            Hch += (a[:, None] * xp.exp(-2j * np.pi * f[None] * (tau + d)[:, None])).astype(cx)
    x = xp.fft.ifft(xp.asarray(S).astype(cx)[None] * Hch, axis=1).astype(cx)
    x = xp.tile(x, (1, NREP))
    n = xp.arange(NTOT, dtype=xp.float64)
    x *= xp.exp(1j * (phi[:, None] + 2 * np.pi * cfo[:, None] * n[None] / FS).astype(fl)).astype(cx)
    sig2 = FS / (occ.sum() * FS / NSYM * 10 ** (snr_db / 10))
    w = g.standard_normal((M, NTOT, 2), dtype=fl) * fl(np.sqrt(sig2 / 2))
    x += w.view(cx)[..., 0]
    return x, {"tau": tau, "phi_c": xp.angle(xp.exp(1j * (phi + 2 * np.pi * cfo * NC / FS))), "cfo": cfo}

def estimate(r, S, occ):
    """Closed-form weighted LS of phase vs frequency on the whole batch. Precision follows r."""
    xp = B.xp; cx = r.dtype; fl = r.real.dtype
    c = xp.sum(r[:, NSYM:] * xp.conj(r[:, :-NSYM]), axis=1)
    cfo = xp.angle(c) * float(FS / (2 * np.pi * NSYM))
    n = xp.arange(NTOT, dtype=fl) - NC
    r = r * xp.exp((-2j * np.pi / FS) * cfo[:, None] * n[None]).astype(cx)
    y = r.reshape(r.shape[0], NREP, NSYM).mean(axis=1)
    idx = np.flatnonzero(occ); idx = idx[np.argsort(F[idx])]
    f = xp.asarray(F[idx]).astype(fl)
    H = xp.fft.fft(y, axis=1).astype(cx)[:, xp.asarray(idx)] / xp.asarray(S[idx]).astype(cx)
    ph = xp.unwrap(xp.angle(H), axis=1); w = xp.abs(H) ** 2
    sw = w.sum(1); fm = (w * f).sum(1) / sw; pm = (w * ph).sum(1) / sw
    df = f[None] - fm[:, None]
    slope = (w * df * (ph - pm[:, None])).sum(1) / (w * df * df).sum(1)
    return xp.angle(xp.exp(1j * (pm - slope * fm))), slope / (-2 * np.pi), cfo

def crb(occ, snr_db):
    bocc = occ.sum() * FS / NSYM
    EN0 = NTOT * 10 ** (snr_db / 10) * bocc / FS
    beta = np.sqrt(np.mean(F[occ] ** 2))
    return 1 / np.sqrt(2 * EN0), 1 / (2 * np.pi * beta * np.sqrt(2 * EN0))

def errors(bw, M, snr_db, mp, seed, double=False):
    """Phase (rad) and delay (s) errors against line-of-sight truth, auto-chunked, returned on host."""
    S, occ = make_preamble(bw, seed); g = B.rng(seed); eph, eta = [], []
    for m in B.chunks(M, NTOT * (160 if double else 100)):
        r, tr = bursts(S, occ, m, g, snr_db, mp, double=double)
        ph, tau, _ = estimate(r, S, occ)
        eph.append(B.asnumpy(B.xp.angle(B.xp.exp(1j * (ph - tr["phi_c"])))))
        eta.append(B.asnumpy(tau - tr["tau"]))
    return np.concatenate(eph), np.concatenate(eta), occ

MP = {"none": None, "mild": (1, (-20, -12), (3e-9, 30e-9)), "strong": (2, (-10, -4), (3e-9, 50e-9))}

def e1_row(bw, mp, trials, seed, K=5, R=2):
    """Static double-differenced integer fixing (20 dB SNR)."""
    p, t, _ = errors(bw, trials * K * R, 20, mp, seed)
    p = p.reshape(trials, K, R); t = t.reshape(trials, K, R)
    sp = p[:, :, 0] - p[:, :, 1]; st = t[:, :, 0] - t[:, :, 1]
    dp = np.angle(np.exp(1j * (sp[:, 1:] - sp[:, :1]))); dt = st[:, 1:] - st[:, :1]
    row = {"B_MHz": bw / 1e6, "seed": seed, "dd_phase_sd_deg": float(np.rad2deg(dp.std())),
           "dd_delay_sd_ps": float(dt.std() * 1e12)}
    for fc in [915e6, 433e6]:
        row[f"fix_{int(fc/1e6)}"] = float(np.mean(np.abs(fc * dt - dp / (2 * np.pi)) < 0.5))
    return row

def seed_of(*key):
    return zlib.crc32(repr(key).encode())            # stable, unlike hash() of a str
