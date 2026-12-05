"""Near-field identifiability (emitter POSITIONS unknown), Fraunhofer distances, curvature error.
SIMULATION / analysis. float64 on CPU. Writes results/wp3/farfield.json. No solver is built here."""
import os, sys, json
os.environ.setdefault("CPSFM_DEVICE", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cpsfm import sim

TOLS = [1e-8, 1e-9, 1e-10, 1e-11]
C = 3e8

def case(D, K, moving, changes, n=1000, N=30, fc=915e6, seed=0):
    """Fisher rank for SD_k[n] = theta_n - kappa(|p_k - r2_n| - |p_k - r1_n|). Per-epoch theta, r2 (and r1 if
    both receivers move) are projected out; what remains are emitter positions (+ constants if phase changes only).
    Emitters 3-15 m, receivers near the origin within about 1 m."""
    g = np.random.default_rng(seed); kap = 2 * np.pi * fc / C
    u = g.standard_normal((n, K, D)); u /= np.linalg.norm(u, axis=2, keepdims=True)
    p = u * g.uniform(3, 15, (n, K, 1))
    r2 = np.eye(D)[0] + 0.35 * g.standard_normal((n, N, D))
    r1 = 0.35 * g.standard_normal((n, N, D)) if moving else np.zeros((n, N, D))
    unit = lambda r: (p[:, None] - r[:, :, None]) / np.linalg.norm(p[:, None] - r[:, :, None], axis=3, keepdims=True)
    e1, e2 = unit(r1), unit(r2)                                           # (n,N,K,D)
    nuis = [np.ones((n, N, K, 1)), kap * e2] + ([-kap * e1] if moving else [])
    A = np.concatenate(nuis, 3)                                           # (n,N,K,m)
    S = np.zeros((n, N, K, D * K))
    for k in range(K):
        S[:, :, k, D * k:D * k + D] = -kap * (e2[:, :, k] - e1[:, :, k])
    if changes:                                                           # unknown constant per emitter
        S = np.concatenate([S, np.broadcast_to(np.eye(K), (n, N, K, K))], 3)
    if K <= A.shape[3]:
        return {"frac_identifiable": {f"{t:.0e}": 0.0 for t in TOLS}, "note": "no redundancy per epoch"}
    Q = np.linalg.qr(A, mode="complete")[0][..., A.shape[3]:]             # complement of per-epoch nuisances
    J = (Q.swapaxes(2, 3) @ S).reshape(n, -1, S.shape[3])
    sv = np.linalg.svd(J, compute_uv=False); ncol = S.shape[3]
    # translation is a symmetry when r1 is unknown, and also with phase changes only, where a static r1's range
    # term is just another per-emitter constant
    gauge = D * (D - 1) // 2 + (D if (moving or changes) else 0) + (1 if changes else 0)
    out = {"frac_identifiable": {f"{t:.0e}": float(((sv > t * sv[:, :1]).sum(1) == ncol - gauge).mean()) for t in TOLS},
           "gauge": gauge, "smin_rel_median": float(np.median(sv[:, ncol - gauge - 1] / sv[:, 0]))}
    if not moving and not changes and out["frac_identifiable"]["1e-09"] > 0.99:
        # std of emitter RANGE (gauge invariant) per unit phase noise, scaled to 200 epochs
        _, s, Vt = np.linalg.svd(J, full_matrices=False)
        V = Vt[:, :ncol - gauge].swapaxes(1, 2) / s[:, None, :ncol - gauge]
        grad = np.zeros((n, K, ncol))
        for k in range(K):
            grad[:, k, D * k:D * k + D] = u[:, k]
        var = ((grad @ V) ** 2).sum(2) * N / 200
        out["range_sd_m_median_at_0.18deg_200epochs"] = float(np.median(np.sqrt(var)) * np.deg2rad(0.18))
    return out

rows = []
for D in (2, 3):
    for moving in (False, True):
        for changes in (False, True):
            found = None
            for K in range(2, 17):
                r = case(D, K, moving, changes)
                rows.append({"D": D, "K": K, "both_receivers_move": moving, "phase_changes_only": changes, **r})
                if r["frac_identifiable"]["1e-09"] > 0.99:
                    found = K
                    break
            last = rows[-1]
            print(f"D={D} both_move={moving!s:5s} changes_only={changes!s:5s}: min K = {found}  frac {last['frac_identifiable']}"
                  f"  smin {last.get('smin_rel_median', 0):.1e}  range sd {last.get('range_sd_m_median_at_0.18deg_200epochs')}")

# apertures = largest receiver separation over each WP3 trajectory (2 s record)
t = np.linspace(0, 2.0, 2001)
apert = {}
for k in ["rotary", "linear", "radial", "random"]:
    bl = sim.baseline(k, t, 2.0, np.random.default_rng(0), 200 if k == "random" else 1)
    apert[k] = float(np.median(np.linalg.norm(bl, axis=2).max(1)))
fr = {}
for fc in (433e6, 915e6):
    lam = C / fc
    fr[f"{fc/1e6:.0f}MHz"] = {"wavelength_m": lam,
        "fraunhofer_distance_m": {k: 2 * D**2 / lam for k, D in apert.items()},
        "largest_far_field_aperture_at_15m": float(np.sqrt(15 * lam / 2)),
        # curvature phase when directions are referred to receiver 1 (one END of the aperture): kappa D^2 / (2R)
        "curvature_phase_deg_end_referenced": {f"D={D}m_R={R}m": float(np.rad2deg(2 * np.pi / lam * D**2 / (2 * R)))
                                               for D in (0.15, 0.3, 0.5, 1.0) for R in (3, 8, 15)}}
json.dump({"SIMULATION": True, "nearfield_identifiability": rows, "apertures_m": apert, "fraunhofer": fr},
          open("results/wp3/farfield.json", "w"), indent=1)
print("apertures m", {k: round(v, 3) for k, v in apert.items()})
for k, v in fr.items():
    print(k, "2D^2/lambda m", {a: round(b, 1) for a, b in v["fraunhofer_distance_m"].items()}, "| max far-field aperture at 15 m", round(v["largest_far_field_aperture_at_15m"], 2))
print("curvature deg at Fraunhofer distance (end-referenced):", 90.0)
