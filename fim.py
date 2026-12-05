import numpy as np
np.set_printoptions(precision=3, suppress=True)
c = 3e8; f = 915e6; lam = c/f; kc = 2*np.pi/lam
T = 10.0; N = 1000; t = np.linspace(0, T, N)
sig_phi = np.deg2rad(5.0)            # per-sample relative phase noise (assumed)
p10 = np.array([0.0, 0.0]); p20_true = np.array([1.0, 0.0])

def traj(name):
    z = np.zeros((N, 2)); d1 = z.copy(); d2 = z.copy()
    if name == 'static': pass
    elif name == 'line':      # node 2 moves 2 m along x at constant speed
        d2[:, 0] = 2.0*t/T
    elif name == 'back_forth':  # node 2 oscillates 0..2 m along x, two cycles
        d2[:, 0] = 1 - np.cos(2*np.pi*2*t/T)
    elif name == 'circle':    # node 2 on a 0.5 m radius circle
        d2[:, 0] = 0.5*(np.cos(2*np.pi*t/T) - 1); d2[:, 1] = 0.5*np.sin(2*np.pi*t/T)
    elif name == 'L_both':    # both nodes move, orthogonal back-and-forth
        d1[:, 1] = 1 - np.cos(2*np.pi*2*t/T); d2[:, 0] = 1 - np.cos(2*np.pi*2*t/T)
    return d1, d2

def model(x, d1, d2, bias=None):
    th, df, ax, ay, ex, ey = x[:6]
    pE = np.array([ex, ey]); p20 = np.array([ax, ay])
    dd2 = d2.copy()
    if bias is not None:
        dd2 = d2 + 0.5*np.outer(t**2, x[6:8])
    r1 = np.linalg.norm(pE - (p10 + d1), axis=1)
    r2 = np.linalg.norm(pE - (p20 + dd2), axis=1)
    return -kc*(r2 - r1) + th + 2*np.pi*df*t

def jac(x, d1, d2, bias=None):
    J = np.zeros((N, len(x)))
    for k in range(len(x)):
        h = 1e-6*max(1.0, abs(x[k])); xp = x.copy(); xm = x.copy(); xp[k] += h; xm[k] -= h
        J[:, k] = (model(xp, d1, d2, bias) - model(xm, d1, d2, bias))/(2*h)
    return J

def analyse(name, pE, bias=False, prior_b=None):
    d1, d2 = traj(name)
    x = np.array([0.3, 2.0, *p20_true, *pE] + ([0.0, 0.0] if bias else []))
    J = jac(x, d1, d2, bias if bias else None)
    F = J.T @ J / sig_phi**2
    if prior_b is not None:
        F[6, 6] += 1/prior_b**2; F[7, 7] += 1/prior_b**2
    s = np.linalg.svd(F, compute_uv=False)
    rank = int(np.sum(s > s[0]*1e-12)); cond = s[0]/s[-1] if s[-1] > 0 else np.inf
    # transfer: relative phase toward a far-field target 60 deg off the y axis at t_end
    u = np.array([np.sin(np.deg2rad(60)), np.cos(np.deg2rad(60))])
    g = np.zeros(len(x)); g[0] = 1; g[1] = 2*np.pi*T; g[2:4] = -kc*u
    if bias: g[6:8] = -kc*u*0.5*T**2
    try:
        C = np.linalg.inv(F) if rank == len(x) else None
    except np.linalg.LinAlgError:
        C = None
    if C is None or cond > 1e15:
        out = 'unbounded'
        sd_df = sd_b = 'unbounded'
    else:
        out = f"{np.rad2deg(np.sqrt(g@C@g)):.2f} deg"
        sd_df = f"{np.sqrt(C[1,1])*1e3:.3f} mHz"
        sd_b = f"{np.sqrt(C[2,2])*1e3:.2f} mm (baseline x), {np.sqrt(C[3,3])*1e3:.2f} mm (baseline y)"
    return rank, len(x), cond, out, sd_df, sd_b

near = np.array([2.0, 5.0]); far = np.array([2.0 + 1000*np.sin(0.3), 1000*np.cos(0.3)])
print("f=915 MHz, lambda=%.3f m, T=%gs, N=%d, sigma_phi=5 deg/sample" % (lam, T, N))
for geo, pE in [('near (emitter ~5.4 m)', near), ('far (emitter 1 km)', far)]:
    print('\n==', geo)
    for name in ['static', 'line', 'back_forth', 'circle', 'L_both']:
        r, n, cond, out, sdf, sb = analyse(name, pE)
        print(f"{name:11s} rank {r}/{n} cond {cond:9.2e} transfer-phase CRB {out:>11s} | df {sdf} | {sb}")
print('\n== near field, with unknown accelerometer bias on node 2 (IMU-only motion)')
for name in ['back_forth', 'circle']:
    for pb in [None, 0.02, 0.002]:
        r, n, cond, out, sdf, sb = analyse(name, near, bias=True, prior_b=pb)
        print(f"{name:11s} bias prior {str(pb):6s} rank {r}/{n} cond {cond:9.2e} transfer {out:>11s} | {sb}")
