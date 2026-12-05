import os
os.environ.setdefault("CPSFM_DEVICE", "cpu")
import numpy as np, yaml
from cpsfm import nearfield as nf, sim, score

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config", "wp3.yaml")))
KAP = 2 * np.pi * 915e6 / 3e8
T = np.arange(200) * 0.01

def test_jacobian_matches_finite_differences():
    g = np.random.default_rng(1)
    P = g.uniform(-10, 10, (2, 3, 2)); rho1 = np.array([7.0, 9.0]); u1 = nf.unit(g.standard_normal((2, 2)))
    b = 1 + 0.3 * g.standard_normal((2, 5, 2))
    Jb, Jp = nf.jac(rho1, u1, P, b, KAP); f = lambda r, P_, b_: nf.model(r[:, None] * u1, P_, b_, KAP); h = 1e-6
    d = np.full(2, h)
    assert np.allclose((f(rho1 + d, P, b) - f(rho1 - d, P, b)) / (2 * h), Jp[..., 0], atol=1e-6)
    for k in range(3):
        for j in range(2):
            dP = np.zeros_like(P); dP[:, k, j] = h
            assert np.allclose((f(rho1, P + dP, b) - f(rho1, P - dP, b)) / (2 * h), Jp[..., 1 + 2 * k + j], atol=1e-6)
    db = np.zeros_like(b); db[:, 2, 1] = h
    assert np.allclose((f(rho1, P, b + db) - f(rho1, P, b - db))[:, 2] / (2 * h), Jb[:, 2, :, 1], atol=1e-6)

def test_noise_free_local_fit_recovers_truth():
    g = np.random.default_rng(2); c = CFG["base"]
    u = sim.directions(5, 2); p = u * g.uniform(3, 15, (5, 1))
    b = np.repeat(sim.baseline("rotary", T, 2.0, g, 1), 3, 0)
    cov, _ = score.noise_model(c, 5, c["bw_Hz"])
    dd = nf.model(np.repeat(p[None, 0], 3, 0), np.repeat(p[None, 1:], 3, 0), b, KAP)
    _, P, bh, cost = nf.local_fit(dd, cov, KAP, np.linalg.norm(p[0]) + np.full(3, 0.05), np.repeat(nf.unit(p[None, 0]), 3, 0),
                                  p[None, 1:] + 0.05 * g.standard_normal((3, 4, 2)), b + 0.005 * g.standard_normal(b.shape))
    assert cost.max() < 1e-12 and np.abs(P - p[None, 1:]).max() < 1e-8

def test_3d_bound_independent_of_scene_orientation():
    g = np.random.default_rng(3); c = {**CFG["base"], "D": 3}
    b = sim.baseline("rotary", T, 2.0, g, 1, 3)[0]
    cov, _ = score.noise_model(c, 9, c["bw_Hz"]); p = sim.directions(9, 3) * g.uniform(3, 15, (9, 1)); pt = sim.target_dirs3(None, range(2)) * 8
    ref = nf.bound(p, b, cov, KAP, pt)["heldout_sd_deg"]
    Q = np.linalg.qr(g.standard_normal((3, 3)))[0]
    assert np.allclose(nf.bound(p @ Q.T, b @ Q.T, cov, KAP, pt @ Q.T)["heldout_sd_deg"], ref, rtol=1e-6)

def test_near_field_bound_not_below_far_field_bound():
    c = CFG["base"]; u = sim.directions(5, 2); b = sim.baseline("rotary", T, 2.0, np.random.default_rng(0), 1)
    cov, _ = score.noise_model(c, 5, c["bw_Hz"])
    a = np.arctan2(u[0, 1], u[0, 0]) + 1.0; ut = np.array([[np.cos(a), np.sin(a)]])
    far = score.crb(c, {"u": u, "b": b, "targets": ut, "bw_Hz": c["bw_Hz"], "fc_Hz": 915e6}, True)[0][0]
    for R in (5, 50, 500):
        assert nf.bound(u * R, b[0], cov, KAP, ut * R)["heldout_sd_deg"][0] >= far
