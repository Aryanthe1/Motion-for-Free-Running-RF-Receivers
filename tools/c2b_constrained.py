"""Item 6 support: how the far-field minimum count depends on the oscillator model. Fisher rank of
y_k[n] = theta_n + kappa b_n . u_k (integers known), unknowns: directions, b_n, and theta as
  free  : theta_n arbitrary every epoch (the C2b theorem's assumption)
  drift : theta_n = theta0 + omega0 t_n (deterministic offset and drift; no phase noise)
  known : theta_n known
Generic motion (b_n not affine in t). SIMULATION / numerical rank, not a proof. Writes results/wp2/c2b_constrained.json."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

TOLS = [1e-8, 1e-9, 1e-10, 1e-11]

def frac(D, K, theta, n=500, N=30, seed=0):
    g = np.random.default_rng(seed + 100 * D + K)
    u = g.standard_normal((n, K, D)); u /= np.linalg.norm(u, axis=2, keepdims=True)
    b = np.eye(D)[0] + 0.35 * g.standard_normal((n, N, D)); t = np.linspace(-1, 1, N)
    a = g.standard_normal((n, K, D)); T1 = a - (a * u).sum(2, keepdims=True) * u; T1 /= np.linalg.norm(T1, axis=2, keepdims=True)
    tan = [T1] + ([np.cross(u, T1)] if D == 3 else [])
    cols = []
    for k in range(K):                                   # directions (tangent components)
        for T in tan:
            c = np.zeros((n, N, K)); c[:, :, k] = np.einsum("rnd,rd->rn", b, T[:, k]); cols.append(c)
    for m in range(N):                                   # baselines
        for d in range(D):
            c = np.zeros((n, N, K)); c[:, m, :] = u[:, :, d]; cols.append(c)
    if theta == "free":
        for m in range(N):
            c = np.zeros((n, N, K)); c[:, m, :] = 1; cols.append(c)
    elif theta == "drift":
        cols.append(np.ones((n, N, K))); cols.append(np.broadcast_to(t[None, :, None], (n, N, K)).copy())
    J = np.stack(cols, -1).reshape(n, N * K, -1)
    J = J / np.linalg.norm(J, axis=1, keepdims=True)
    sv = np.linalg.svd(J, compute_uv=False); need = J.shape[2] - D * (D - 1) // 2
    if sv.shape[1] < need:
        return {f"{x:.0e}": 0.0 for x in TOLS}
    return {f"{x:.0e}": float(((sv > x * sv[:, :1]).sum(1) == need).mean()) for x in TOLS}

rows = []
for D in (2, 3):
    for theta in ("free", "drift", "known"):
        line = []
        for K in range(D + 1, (7 if D == 2 else 11)):
            f = frac(D, K, theta); rows.append({"D": D, "theta": theta, "K": K, "frac_identifiable": f}); line.append(f"K{K}:{f['1e-09']:.2f}")
        print(f"{D}D theta {theta:5s}: " + " ".join(line))
os.makedirs("results/wp2", exist_ok=True)
json.dump({"SIMULATION": True, "rows": rows}, open("results/wp2/c2b_constrained.json", "w"), indent=1)
