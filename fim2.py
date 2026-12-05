import numpy as np
c = 3e8; f = 915e6; lam = c/f; kc = 2*np.pi/lam
T = 10.0; N = 1000; t = np.linspace(0, T, N)
sig = np.deg2rad(5.0)
u_tgt = np.array([np.sin(np.deg2rad(60)), np.cos(np.deg2rad(60))])
p20 = np.array([1.0, 0.0])
def osc(a, ph=0.0):  # closed path of radius a, one loop
    return a*np.c_[np.cos(2*np.pi*t/T+ph)-np.cos(ph), np.sin(2*np.pi*t/T+ph)-np.sin(ph)]
def paths(kind, a=0.5):
    z = np.zeros((N, 2))
    if kind == 'static': return z, z
    if kind == 'n2_circle': return z, osc(a)
    if kind == 'both_line_same':  # both translate together at constant velocity
        d = np.c_[2*t/T, 0*t]; return d, d
    if kind == 'both_circle': return osc(a), osc(a, np.pi/2)
def build(emitters, d1, d2, bias=False):
    # x = [th, df, p20x, p20y, (eKx, eKy) per emitter..., (b1x,b1y,b2x,b2y)]
    def model(x):
        th, df, ax, ay = x[:4]; out = []
        q = np.array([ax, ay])
        D1, D2 = d1.copy(), d2.copy()
        if bias:
            b = x[-4:]; D1 = d1 + 0.5*np.outer(t**2, b[:2]); D2 = d2 + 0.5*np.outer(t**2, b[2:])
        for k, (kind, e) in enumerate(emitters):
            ex, ey = x[4+2*k:6+2*k]
            if kind == 'near':
                pE = np.array([ex, ey])
                r1 = np.linalg.norm(pE - D1, axis=1); r2 = np.linalg.norm(pE - (q + D2), axis=1)
                dr = r2 - r1
            else:  # far field: direction angle ex, ey unused (fixed 0)
                u = np.array([np.sin(ex), np.cos(ex)])
                dr = -(((q + D2) - D1) @ u)
            out.append(-kc*dr + th + 2*np.pi*df*t)
        return np.concatenate(out)
    x0 = [0.3, 2.0, *p20]
    for kind, e in emitters:
        x0 += list(e) if kind == 'near' else [e, 0.0]
    if bias: x0 += [0, 0, 0, 0]
    x0 = np.array(x0, float)
    return model, x0
def crb(emitters, d1, d2, bias=False, prior_b=None):
    model, x = build(emitters, d1, d2, bias)
    J = np.zeros((len(model(x)), len(x)))
    for k in range(len(x)):
        h = 1e-6*max(1, abs(x[k])); xp, xm = x.copy(), x.copy(); xp[k] += h; xm[k] -= h
        J[:, k] = (model(xp)-model(xm))/(2*h)
    # drop unused far-field dummy columns
    keep = [k for k in range(len(x)) if np.any(np.abs(J[:, k]) > 0)]
    J = J[:, keep]; F = J.T@J/sig**2
    names = keep
    if prior_b is not None:
        for j, k in enumerate(keep):
            if k >= len(x)-4: F[j, j] += 1/prior_b**2
    s = np.linalg.svd(F, compute_uv=False); cond = s[0]/s[-1]
    g = np.zeros(len(keep))
    for j, k in enumerate(keep):
        if k == 0: g[j] = 1
        if k == 1: g[j] = 2*np.pi*T
        if k in (2, 3): g[j] = -kc*u_tgt[k-2]
    if cond > 1e14: return len(keep), cond, None
    C = np.linalg.inv(F)
    return len(keep), cond, np.rad2deg(np.sqrt(g@C@g)), np.sqrt(np.diag(C))[2:4]*1e3
def show(label, *a, **k):
    r = crb(*a, **k)
    if r[2] is None: print(f"{label:58s} params {r[0]:2d} cond {r[1]:8.1e}  transfer: NOT IDENTIFIABLE")
    else: print(f"{label:58s} params {r[0]:2d} cond {r[1]:8.1e}  transfer sd {r[2]:8.2f} deg  baseline sd {r[3][0]:.2f}/{r[3][1]:.2f} mm")
near = ('near', (2.0, 5.0))
print("-- one near emitter (5.4 m)")
for kind in ['static', 'n2_circle', 'both_line_same', 'both_circle']:
    show(f"  {kind}", [near], *paths(kind))
print("-- one far emitter (plane wave)")
for kind in ['static', 'both_circle']:
    show(f"  {kind}", [('far', 0.3)], *paths(kind))
print("-- several far emitters, static receivers (classical calibration)")
show("  2 far emitters, static", [('far', 0.3), ('far', -0.6)], *paths('static'))
show("  3 far emitters, static", [('far', 0.3), ('far', -0.6), ('far', 1.2)], *paths('static'))
print("-- 2 far emitters + both receivers moving")
show("  2 far emitters, both_circle", [('far', 0.3), ('far', -0.6)], *paths('both_circle'))
print("-- range sweep, one emitter, both_circle radius 0.5 m")
for R in [3, 5, 10, 20, 50, 100]:
    show(f"  emitter range {R} m", [('near', (0.0, float(R)))], *paths('both_circle'))
print("-- radius sweep at 5 m range")
for a in [0.05, 0.1, 0.25, 0.5, 1.0]:
    show(f"  circle radius {a} m", [near], *paths('both_circle', a))
print("-- IMU accelerometer bias unknown on both nodes (near emitter, both_circle)")
for pb in [None, 0.05, 0.01, 0.002, 0.0005]:
    show(f"  bias prior sd {pb} m/s^2", [near], *paths('both_circle'), bias=True, prior_b=pb)
