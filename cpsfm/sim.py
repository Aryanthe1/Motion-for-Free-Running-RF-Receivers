"""WP3 signal generator (SIMULATION): scenario, oscillators, channel, raw IQ, stage-A burst estimates.

Receiver 1 is static at the origin; receiver 2 moves, so the baseline b(t) is receiver 2's position.
Truth (delays, carrier phase) is float64; IQ is complex64. Returns observables and truth SEPARATELY:
the solver is only ever given the observables.
"""
import numpy as np, backend as B
from cpsfm import stage_a as sa, phase_noise as pn

C = 3e8
FC = 915e6                                              # default carrier; cases may override with fc_Hz
LAYOUT = [0.3, -0.9, 1.6, -2.4, 2.6, -0.2, 1.0, -1.7, -3.0]          # first 7 are fim5.py's angles (rad)
PPM = 25e-6

def baseline(kind, t, T, g, R, D=2):
    """b(t) for receiver 2: (R, len(t), D) metres. t in seconds over a record of length T."""
    b0 = np.zeros(D); b0[0] = 1.0
    w = 2 * np.pi * t / T
    b = np.tile(b0, (R, len(t), 1))
    if kind == "rotary":
        b[..., 0] += 0.25 * (np.cos(w) - 1); b[..., 1] += 0.25 * np.sin(w)
        if D == 3:
            b[..., 2] += 0.15 * np.sin(2 * w)
    elif kind == "linear":
        b[..., 1] += 1.0 * (t / T - 0.5)
    elif kind == "radial":
        b *= (1 + 0.25 * np.sin(w))[None, :, None]
    elif kind == "random":                              # smooth: three low harmonics per axis, per run
        for h in (1, 2, 3):
            a, p = g.standard_normal((R, 1, D)), g.uniform(0, 2 * np.pi, (R, 1, D))
            b += 0.12 / h * a * np.sin(h * 0.5 * w[None, :, None] + p)
    else:
        raise ValueError(kind)
    return b

def motion_check(kind, T=2.0, n=2001):
    """Path length and largest displacement of the baseline, in wavelengths."""
    b = baseline(kind, np.linspace(0, T, n), T, np.random.default_rng(0), 200 if kind == "random" else 1)
    path = np.linalg.norm(np.diff(b, axis=1), axis=2).sum(1)
    span = np.linalg.norm(b[:, :, None, :] - b[:, None, ::50, :], axis=3).max((1, 2))
    lam = C / FC
    return {"path_wavelengths": float(np.median(path) / lam), "span_wavelengths": float(np.median(span) / lam),
            "max_speed_m_s": float(np.linalg.norm(np.diff(b, axis=1), axis=2).max() / (T / (n - 1)))}

def directions(K, D, layout_seed=0):
    if D == 2:
        a = np.array(LAYOUT[:K]); return np.stack([np.cos(a), np.sin(a)], 1)
    u = np.random.default_rng(layout_seed).standard_normal((K, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)

def wall_paths(e, p, gamma_db, walls=(4.0, 3.0)):
    """First-order image paths off four walls (x=+-4 m, y=+-3 m) near the receivers.

    e (K,D) emitters, p (...,K?,D) receiver positions broadcast to e. Returns (extra_len, rel_amp), last axis = 4 walls.
    A wall reflects only if emitter and receiver are on the same side of it.
    """
    xp = B.xp
    d1 = xp.linalg.norm(e - p, axis=-1)
    extra, amp = [], []
    for ax, w in ((0, walls[0]), (0, -walls[0]), (1, walls[1]), (1, -walls[1])):
        m = p.copy(); m[..., ax] = 2 * w - m[..., ax]
        d2 = xp.linalg.norm(e - m, axis=-1)
        same = (e[..., ax] - w) * (p[..., ax] - w) > 0
        extra.append(d2 - d1); amp.append(xp.where(same, 10 ** (gamma_db / 20) * d1 / d2, 0.0))
    return xp.stack(extra, -1), xp.stack(amp, -1)

def synth_estimate(g, S, occ, phc, cfo, tau, rate, a_p, dtau_p, f_k, amp, tx_walk, snr_db):
    """One chunk of bursts: raw IQ then stage-A estimate. Delay ramps per repeat with the sample-clock offset."""
    xp = B.xp; M = phc.shape[0]; cx = xp.complex64
    f = xp.asarray(sa.F)
    t_rep = (xp.arange(sa.NREP) * sa.NSYM + sa.NSYM / 2 - sa.NC) / sa.FS
    tau_r = tau[:, None] + rate[:, None] * t_rep[None]                       # (M, NREP)
    H = xp.exp(-2j * np.pi * f[None, None] * tau_r[:, :, None]).astype(cx)
    if a_p is not None:
        mp = 1 + xp.sum(a_p[:, :, None] * xp.exp(-2j * np.pi * (f_k[:, None, None] + f[None, None]) * dtau_p[:, :, None]), 1)
        H *= mp[:, None, :].astype(cx)
    x = xp.fft.ifft(xp.asarray(S).astype(cx)[None, None] * H, axis=2).astype(cx).reshape(M, sa.NTOT)
    n = xp.arange(sa.NTOT, dtype=xp.float64) - sa.NC
    ph = (phc[:, None] + 2 * np.pi / sa.FS * cfo[:, None] * n[None]).astype(xp.float32)
    if amp is not None:                                  # zero-mean phase noise inside the burst, tx minus rx
        ph += tx_walk - burst_noise(g, M, amp)
    x *= xp.exp(1j * ph).astype(cx)
    sig2 = sa.FS / (occ.sum() * sa.FS / sa.NSYM * 10 ** (snr_db / 10))
    x += (g.standard_normal((M, sa.NTOT, 2), dtype=xp.float32) * np.float32(np.sqrt(sig2 / 2))).view(cx)[..., 0]
    return sa.estimate(x, S, occ)

def burst_noise(g, M, amp):
    xp = B.xp
    z = g.standard_normal((M, len(amp), 2), dtype=xp.float32).view(xp.complex64)[..., 0]
    return xp.fft.irfft(z * xp.asarray(amp), n=sa.NTOT, axis=1).astype(xp.float32)

def simulate(c, K, seed, targets_rel, chunk=3000):
    """Returns (obs, truth). c: case dict (see config/wp3.yaml)."""
    xp = B.xp; D = c["D"]; R = c["runs"]; N = c["epochs"]; Tep = c["epoch_s"]; dlt = c["slot_s"]
    host = np.random.default_rng(seed); g = B.rng(seed + 1)
    fdma = c["mode"] == "fdma"
    FC = float(c["fc_Hz"]); KAPPA = 2 * np.pi * FC / C
    u = directions(K, D)
    if c.get("sector_deg"):                              # references clustered in a sector (poor-geometry targets)
        s_ = np.deg2rad(c["sector_deg"]); a_ = np.linspace(-s_ / 2, s_ / 2, K) + 0.3
        u = np.stack([np.cos(a_), np.sin(a_)], 1)
    if fdma:
        emit = np.arange(K); off = np.zeros(K)
        df = (np.arange(K) - (K - 1) / 2) * c["fdma_spacing_Hz"]
    else:                                               # ref, emitters 2..K, (target slot empty), ref again
        emit = np.r_[0, np.arange(1, K), 0]; off = np.r_[0, np.arange(1, K), K + 1] * dlt
        df = np.zeros(K)
    S_ = len(emit)
    tn = np.arange(N) * Tep
    tb = (tn[:, None] + off[None]).ravel()              # (N*S,) burst times
    uniq_t, inv = np.unique(tb, return_inverse=True)
    T = N * Tep
    b = baseline(c["traj"], np.r_[tn, tb], T, host, R, D) * c["aperture_scale"]
    bn, bb = b[:, :N], b[:, N:]                          # at epoch starts, at burst times
    if c["range_m"] == "lab":
        rng_k = host.uniform(3, 15, K); rng_t = 8.0
    else:
        rng_k = np.full(K, float(c["range_m"])); rng_t = float(c["range_m"])
    e = u * rng_k[:, None]

    # oscillators: devices 0 = tx, 1 = rx1, 2 = rx2
    eps = host.uniform(-PPM, PPM, (R, 3)); delta0 = host.uniform(-1e-6, 1e-6, (R, 2))
    eps_tx = host.uniform(-PPM, PPM, (R, K)) if fdma else np.repeat(eps[:, :1], K, 1)
    lo = host.uniform(-np.pi, np.pi, (R, 3))
    Tb = sa.NTOT / sa.FS
    if c["noise"]:                                       # radians at the carrier, per device, (R,3,N*S)
        grid = np.rint(uniq_t / dlt).astype(np.int64)
        assert np.allclose(grid * dlt, uniq_t, atol=1e-9), "burst times must be multiples of the slot"
        x = pn.sample(g, R, 3, grid, dlt, Tb, FC, c["noise_boost_db"])[:, :, xp.asarray(inv)]
    else:
        x = xp.zeros((R, 3, len(tb)))

    X = lambda a: xp.asarray(a)
    idx = X(np.tile(emit, N))
    ek = X(e)[idx]                                      # (N*S, D)
    p2 = X(bb)                                          # (R, N*S, D)
    p1 = xp.zeros_like(p2)
    t_true = tb[None]                                   # emission times; the solver assumes the nominal ones
    skew, jit = c.get("slot_skew_s", 0.0), c.get("slot_jitter_s", 0.0)
    if skew or jit:
        h2 = np.random.default_rng(seed + 99)
        off_s = skew * h2.uniform(-1, 1, (R, 1, S_)) + jit * h2.standard_normal((R, N, S_))
        t_true = tb[None] + (off_s * np.ones((R, N, S_))).reshape(R, -1)
    late = np.broadcast_to(t_true - tb[None], (R, N * S_)).reshape(R, N, S_)     # emission time minus nominal slot
    t = X(t_true)
    fk = FC + X(df)[idx][None]
    wl = []
    out = {k: np.empty((R, N, S_, 2)) for k in ("phase", "delay", "cfo")}
    flat = {}
    for i, p in enumerate((p1, p2)):
        r = xp.linalg.norm(ek[None] - p, axis=2)
        et = X(eps_tx)[:, idx]; er = X(eps[:, 1 + i])[:, None]
        tau = r / C + X(delta0[:, i])[:, None] + er * t
        phc = (2 * np.pi * FC * (et - er) * t - 2 * np.pi * fk * r / C - 2 * np.pi * (fk - FC) * (tau - r / C)
               + X(lo[:, 0])[:, None] - X(lo[:, 1 + i])[:, None] + x[:, 0] - x[:, 1 + i])
        coarse = xp.round(tau * sa.FS) - 1                 # coarse burst sync, assumed perfect (time stamp)
        d = {"phc": xp.angle(xp.exp(1j * phc)), "cfo": FC * (et - er), "res": tau - coarse / sa.FS,
             "rate": er - et, "coarse": coarse, "fk": xp.broadcast_to(fk, r.shape)}
        if c["multipath_db"] is not None:
            extra, amp = wall_paths(xp.broadcast_to(ek[None], p.shape), p, c["multipath_db"])
            d["a_p"] = amp; d["dtau_p"] = extra / C
        flat[i] = d

    bw = c["bw_fdma_Hz"] if fdma else c["bw_Hz"]
    S, occ = sa.make_preamble(bw, 5)
    amp = pn.burst_bin_amplitude(sa.NTOT, sa.FS, FC, c["noise_boost_db"]) if c["noise"] else None
    M = R * N * S_
    for s in range(0, M, chunk):
        m = min(chunk, M - s)
        tx_walk = burst_noise(g, m, amp) if amp is not None else None
        for i in range(2):
            d = flat[i]; pick = lambda k: d[k].reshape((M,) + d[k].shape[2:])[s:s + m]
            mp = c["multipath_db"] is not None
            ph, tau, cfo = synth_estimate(g, S, occ, pick("phc"), pick("cfo"), pick("res"), pick("rate"),
                                          pick("a_p") if mp else None, pick("dtau_p") if mp else None,
                                          pick("fk"), amp, tx_walk, c["snr_db"])
            for k, v in (("phase", ph), ("delay", pick("coarse") / sa.FS + tau), ("cfo", cfo)):
                out[k].reshape(M, 2)[s:s + m, i] = B.asnumpy(v)

    # burst arrival time minus nominal slot time, as each receiver timestamps it (coarse sample count plus the
    # estimator's fine delay; assumes a continuous, sample-counted capture and perfect burst detection)
    out["arrival"] = out["delay"] + late[..., None]
    obs = {**out, "K": K, "D": D, "mode": c["mode"], "slot_s": dlt, "epoch_s": Tep, "df_Hz": df, "fc_Hz": FC}

    # truth, for scoring only
    ut = np.stack([rotate_target(u, rel) for rel in targets_rel]) if D == 2 else target_dirs3(u, targets_rel)
    def dd_truth(pos):                                   # exact ranges, -kappa [(r2j-r1j) - (r21-r11)]
        d = np.linalg.norm(pos[None, None] - bn[:, :, None], axis=3) - np.linalg.norm(pos, axis=1)[None, None]
        return d
    dr = dd_truth(e); drt = dd_truth(ut * rng_t)
    truth = {"u": u, "b": bn, "targets": ut, "dd": -KAPPA * (dr[:, :, 1:] - dr[:, :, :1]),
             "dd_target": -KAPPA * (drt - dr[:, :, :1]), "bw_Hz": bw, "fc_Hz": FC, "burst_b": bb, "burst_t": tb.reshape(N, S_), "emit": emit,
             "emitters": e, "target_pos": ut * rng_t}
    return obs, truth

def rotate_target(u, rel):
    a = np.arctan2(u[0, 1], u[0, 0]) + rel
    return np.array([np.cos(a), np.sin(a)])

def target_dirs3(u, rels):
    g = np.random.default_rng(11).standard_normal((len(rels), 3))
    return g / np.linalg.norm(g, axis=1, keepdims=True)
