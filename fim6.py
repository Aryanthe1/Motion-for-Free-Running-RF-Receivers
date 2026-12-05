# Check the analytic identifiability predictions for unknown motion.
# Model: y_k[n] = theta[n] + kc * b[n] . u_k   (far field, integers fixed, oscillator phase free each epoch)
# Unknowns: theta[n], b[n] (D-dim, free every epoch), emitter directions u_k (unit vectors).
# We count the FIM null-space dimension and compare it with the rotation gauge (2D: 1, 3D: 3).
import numpy as np
lam = 3e8/915e6; kc = 2*np.pi/lam; N = 60; t = np.linspace(0, 2*np.pi, N)
rng = np.random.default_rng(7)

def dirs2(al):  return np.c_[np.cos(al), np.sin(al)], np.c_[-np.sin(al), np.cos(al)]
def dirs3(az, el):
    u  = np.c_[np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)]
    da = np.c_[-np.cos(el)*np.sin(az), np.cos(el)*np.cos(az), 0*el]
    de = np.c_[-np.sin(el)*np.cos(az), -np.sin(el)*np.sin(az), np.cos(el)]
    return u, [da, de]

def nulldim(b, U, dU):
    K, D = U.shape; P = len(dU)                 # P = angle params per emitter (1 in 2D, 2 in 3D)
    ncol = N + D*N + P*K
    J = np.zeros((K*N, ncol))
    for k in range(K):
        for n in range(N):
            r = k*N + n
            J[r, n] = 1.0
            J[r, N + D*n: N + D*n + D] = kc*U[k]
            for p in range(P):
                J[r, N + D*N + P*k + p] = kc*(b[n] @ dU[p][k])
    s = np.linalg.svd(J, compute_uv=False)
    return int(ncol - np.sum(s > 1e-9*s[0]))   # null dim = columns - rank

def motion2(kind):
    if kind == "circle": return np.c_[1 + 0.25*np.cos(t), 0.25*np.sin(t)]
    if kind == "radial": return np.c_[1 + 0.25*np.sin(t), 0*t] @ np.array([[np.cos(.4), np.sin(.4)], [-np.sin(.4), np.cos(.4)]])
    if kind == "line_offset": return np.c_[1 + 0*t, 0.25*np.sin(t)]      # straight line not through origin
def motion3(kind):
    if kind == "3d":     return np.c_[1 + 0.25*np.cos(t), 0.25*np.sin(t), 0.15*np.sin(2*t)]
    if kind == "planar": return np.c_[1 + 0.25*np.cos(t), 0.25*np.sin(t), 0*t]

print("2D (gauge = 1)")
for kind in ["circle", "line_offset", "radial"]:
    for K in [3, 4, 5, 6, 8]:
        al = rng.uniform(-np.pi, np.pi, K); U, dU = dirs2(al)
        print(f"  motion={kind:12s} K={K}: null dim {nulldim(motion2(kind), U, [dU])}")
print("3D (gauge = 3)")
for K in [7, 8, 9, 10, 12]:
    az = rng.uniform(-np.pi, np.pi, K); el = rng.uniform(-1.2, 1.2, K); U, dU = dirs3(az, el)
    print(f"  random dirs, 3D motion, K={K}: null dim {nulldim(motion3('3d'), U, dU)}")
K = 14
az = rng.uniform(-np.pi, np.pi, K)
for lbl, el in [("one elevation band", np.full(K, 0.1)),
                ("two elevation bands", np.where(np.arange(K) % 2, 0.1, 0.5)),
                ("three elevation bands", np.array([0.1, 0.5, 0.9])[np.arange(K) % 3]),
                ("random elevations", rng.uniform(-1.2, 1.2, K))]:
    U, dU = dirs3(az, el)
    print(f"  K={K}, {lbl:22s}, 3D motion: null dim {nulldim(motion3('3d'), U, dU)}")
el = rng.uniform(-1.2, 1.2, K); U, dU = dirs3(az, el)
print(f"  K={K}, random elevations, PLANAR motion: null dim {nulldim(motion3('planar'), U, dU)}")
