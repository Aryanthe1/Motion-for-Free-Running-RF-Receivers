"""Signal-level simulator, stage A.

Burst model (one emitter slot seen by one receiver):
  preamble  = NREP repeats of a NSYM-sample symbol whose spectrum is flat over the occupied band B
  channel   = line-of-sight path + optional extra paths (delay, relative gain, random phase)
  receiver  = unknown carrier phase, unknown carrier frequency offset (free-running oscillators), AWGN
Estimator (what the FPGA core will do):
  1. CFO from the lag-NSYM autocorrelation of the repeats, then de-rotate about the burst centre
  2. average the repeats, FFT, divide by the known spectrum  -> channel H(f) on occupied bins
  3. weighted LS fit of unwrapped phase vs frequency          -> carrier phase (intercept) and delay (slope)
Errors are measured against the line-of-sight truth, so multipath shows up as bias, exactly as it would on a bench.
"""
import numpy as np

FS, NSYM, NREP = 40e6, 256, 8
NTOT = NSYM * NREP
NC = NTOT // 2                                      # burst centre, the phase reference instant
F = np.fft.fftfreq(NSYM, 1 / FS)                    # bin frequencies

def make_preamble(B, rng):
    occ = np.abs(F) < B / 2
    S = np.zeros(NSYM, complex)
    S[occ] = np.exp(1j * np.pi / 2 * rng.integers(0, 4, occ.sum()))
    s = np.fft.ifft(S)
    g = 1 / np.sqrt(np.mean(np.abs(s) ** 2))        # unit power per sample
    return S * g, occ

def bursts(S, occ, M, rng, snr_db, mp, cfo_max=46e3):
    """M bursts. mp = (n_extra_paths, rel_gain_db_range, delay_range_s) or None. Returns rx, truth dict."""
    tau = rng.uniform(0, 2 / FS, M)                 # line-of-sight delay within two samples
    phi = rng.uniform(-np.pi, np.pi, M)
    cfo = rng.uniform(-cfo_max, cfo_max, M)
    Hch = np.exp(-2j * np.pi * F[None, :] * tau[:, None])
    if mp is not None:
        npath, (glo, ghi), (dlo, dhi) = mp
        for _ in range(npath):
            g = 10 ** (rng.uniform(glo, ghi, M) / 20) * np.exp(1j * rng.uniform(-np.pi, np.pi, M))
            d = rng.uniform(dlo, dhi, M)
            Hch = Hch + g[:, None] * np.exp(-2j * np.pi * F[None, :] * (tau + d)[:, None])
    x = np.fft.ifft(S[None, :] * Hch, axis=1)       # one cyclic symbol per burst
    x = np.tile(x, (1, NREP))
    n = np.arange(NTOT)
    x = x * np.exp(1j * (phi[:, None] + 2 * np.pi * cfo[:, None] * n[None, :] / FS))
    bocc = occ.sum() * FS / NSYM
    sig2 = FS / (bocc * 10 ** (snr_db / 10))        # noise variance per complex sample for the in-band SNR
    w = np.sqrt(sig2 / 2) * (rng.standard_normal((M, NTOT)) + 1j * rng.standard_normal((M, NTOT)))
    truth = dict(tau=tau, phi_c=np.angle(np.exp(1j * (phi + 2 * np.pi * cfo * NC / FS))), cfo=cfo)
    return x + w, truth, sig2

def estimate(r, S, occ):
    c = np.sum(r[:, NSYM:] * np.conj(r[:, :-NSYM]), axis=1)
    cfo = np.angle(c) * FS / (2 * np.pi * NSYM)
    n = np.arange(NTOT)
    r = r * np.exp(-2j * np.pi * cfo[:, None] * (n[None, :] - NC) / FS)
    y = r.reshape(r.shape[0], NREP, NSYM).mean(axis=1)
    # the centre sample NC is the start of a symbol, so symbol-time 0 maps to the burst centre
    H = np.fft.fft(y, axis=1)[:, occ] / S[occ]
    f = F[occ]; order = np.argsort(f); f = f[order]; H = H[:, order]
    ph = np.unwrap(np.angle(H), axis=1)
    w = np.abs(H) ** 2                                # weight bins by power (flat here, robust under multipath)
    A = np.stack([np.ones_like(f), -2 * np.pi * f], 1)
    est = np.array([np.linalg.lstsq(A * np.sqrt(wi)[:, None], ph_i * np.sqrt(wi), rcond=None)[0] for ph_i, wi in zip(ph, w)])
    return np.angle(np.exp(1j * est[:, 0])), est[:, 1], cfo

def crb(S, occ, snr_db):
    bocc = occ.sum() * FS / NSYM
    EN0 = NTOT * 10 ** (snr_db / 10) * bocc / FS
    beta = np.sqrt(np.mean(F[occ] ** 2))
    return 1 / np.sqrt(2 * EN0), 1 / (2 * np.pi * beta * np.sqrt(2 * EN0))

def errors(B, M, snr_db, mp, seed):
    rng = np.random.default_rng(seed)
    S, occ = make_preamble(B, rng)
    r, tr, _ = bursts(S, occ, M, rng, snr_db, mp)
    ph, tau, _ = estimate(r, S, occ)
    return np.angle(np.exp(1j * (ph - tr['phi_c']))), tau - tr['tau'], (S, occ)

if __name__ == "__main__":
    print("Check 1: estimator vs Cramer-Rao bound, single path, AWGN")
    for B in [2e6, 5e6, 10e6, 20e6]:
        for snr in [0, 10, 20]:
            eph, eta, (S, occ) = errors(B, 3000, snr, None, 1)
            cphi, ctau = crb(S, occ, snr)
            print(f"  B={B/1e6:4.0f} MHz SNR={snr:2d} dB  phase {np.rad2deg(eph.std()):6.3f} deg (bound {np.rad2deg(cphi):6.3f})"
                  f"   delay {eta.std()*1e12:7.1f} ps (bound {ctau*1e12:7.1f})   delay bias {eta.mean()*1e12:6.1f} ps")
