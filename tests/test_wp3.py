import ast, inspect, numpy as np, yaml, backend as B
from cpsfm import sim, solver, score, wp3, bound_raw, phase_noise as pn

CFG = yaml.safe_load(open("config/wp3.yaml"))
def case(**kw):
    return {**CFG["base"], "runs": 4, "epochs": 100, "epoch_s": 0.02, **kw}

def test_solver_cannot_see_gauge_or_truth():
    tree = ast.parse(inspect.getsource(solver))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not {"sim", "score", "wp3"} & imported and "cpsfm" not in str(modules)
    params = set(inspect.signature(solver.solve).parameters)
    assert params == {"obs", "seed", "prior", "tape_len", "starts", "iters", "window", "half", "use_arrival"}
    obs, _ = sim.simulate(case(runs=1, epochs=5), 5, 1, [1.0])
    assert set(obs) == {"phase", "delay", "cfo", "K", "D", "mode", "slot_s", "epoch_s", "df_Hz", "fc_Hz", "arrival"}

def test_phase_noise_sampler_matches_its_covariance_and_theory():
    dt, Tb = 1e-4, 2048 / 40e6
    C = pn.cov_lags(dt, Tb, 915e6, 0)
    idx = np.array([0, 1, 5, 100, 1000, 20000])
    x = B.asnumpy(pn.sample(B.rng(0), 600, 3, idx, dt, Tb, 915e6, 0)).reshape(1800, -1)
    inc = x[:, 1:] - x[:, :1]
    want = 2 * (C[0] - C[idx[1:]])
    assert np.allclose((inc**2).mean(0), want, rtol=0.12)
    # the covariance itself against a direct integral of the spectrum (shared by generator and bounds).
    # SECOND differences: under flicker FM a first difference depends on the lowest frequency modelled
    # (it contains a frequency offset, which every solver and bound here leaves free).
    f = np.r_[np.geomspace(1e-4, 100, 200000, endpoint=False), np.arange(100.0, 2e6, 1.0)]
    S = pn.S_phi(f, 915e6) * np.sinc(f * Tb)**2
    C = pn.cov_lags(dt, Tb, 915e6, 0)
    for m in (1, 5, 100):
        direct = np.trapezoid(S * 16 * np.sin(np.pi * f * m * dt)**4, f)
        grid = 6 * C[0] - 8 * C[m] + 2 * C[2 * m]
        assert abs(grid / direct - 1) < 0.03, (m, grid, direct)

def test_clean_recovery_and_k4_flagged():
    clean = dict(noise=None, snr_db=80)
    r = wp3.run_case(case(**clean), 5, 2)
    assert r["integer_success"] == 1 and r["ambiguous_fraction"] == 0 and max(r["heldout_rms_deg"]) < 1.0
    assert wp3.run_case(case(**clean), 4, 2)["ambiguous_fraction"] > 0.9

def test_tdma_matches_fdma_free_of_drift():
    r = wp3.run_case(case(noise=None, snr_db=60), 5, 3)       # 25 ppm offsets present, no phase noise
    assert r["integer_success"] == 1 and r["slips_true"] == 0 and max(r["heldout_rms_deg"]) < 1.0

def test_slip_detector_on_injected_slip():
    """A true phase step of 1.2 pi between epochs aliases on unwrapping; the innovation test must flag it.
    Limit: steps close to 2 pi look like small steps and cannot be detected from one series."""
    xp = B.xp
    truth = xp.zeros((1, 50, 1)); truth[:, 25:] = 1.2 * np.pi
    dd = solver.wrap(truth)
    u, _, flags = solver.unwrap_and_align(dd, dd * 0, {"mode": "fdma"})
    assert float(abs(u - truth).max()) > np.pi                # the slip happened
    assert bool(flags[0, 22:26, 0].any()) and int(flags.sum()) <= 2


def test_fdma_bound_clock_offset_and_weighted_estimator():
    c = case(mode="fdma", runs=1)
    _, tr = sim.simulate(c, 5, 105, np.deg2rad([60.0]))
    full = score.crb(c, tr, True)[0][0]
    zero = score.crb({**c, "fdma_spacing_Hz": 0.0}, tr, True, budget=True)[0][0]
    budget = score.crb(c, tr, True, budget=True)[0][0]
    assert zero * 0.99 <= full <= budget, (zero, full, budget)
    ct = case(runs=1)
    _, tr = sim.simulate(ct, 5, 105, np.deg2rad([60.0]))
    sig = score.crb(ct, tr, True)[1]
    best = bound_raw.crb(ct, tr, sig)[0]
    assert abs(bound_raw.crb(ct, tr, sig, assumed={"boost_db": 0})[0] / best - 1) < 1e-3
    assert bound_raw.crb(ct, tr, sig, assumed={"boost_db": 10})[0] >= best * 0.999


def test_arrival_times_remove_slot_skew():
    c = case(noise=None, snr_db=40, slot_skew_s=1e-6, runs=8)
    obs, truth = sim.simulate(c, 5, 105, np.deg2rad([60.0]))
    with_ = score.score(solver.solve(obs, 1), truth)["heldout_rms_deg"][0]
    without = score.score(solver.solve(obs, 1, use_arrival=False), truth)["heldout_rms_deg"][0]
    assert with_ < 0.2 and without > 5 * with_, (with_, without)

def test_detector_thresholds_are_frozen():
    # chosen on the 2000-run development set; changing them would invalidate stage 2 as their held-out test
    assert solver.WHITENESS_MAX == 1.5 and solver.PRESCREEN_ASPECT == 0.05
    assert CFG["modes"]["full"]["seed"] == 5000

def test_prescreen_flags_one_dimensional_motion():
    g = np.random.default_rng(0)
    a = g.standard_normal((1, 200, 2)); a[..., 1] *= 0.01
    flat = B.xp.asarray(a @ g.standard_normal((1, 2, 8)))
    asp, er = solver.conditioning(flat, 2)
    assert float(asp[0]) < solver.PRESCREEN_ASPECT and float(er[0]) < 1.02

def test_detector_counts():
    t = lambda *a: np.array(a, bool)
    d = wp3.detector_counts(t(1, 0, 1, 1), t(0, 1, 0, 0), np.array([1.0, 1.0, 9.0, 1.0]),
                            np.array([1.0, 1.0, 3.0, 2.0]), np.array([0.5, 0.01, 0.5, 0.5]))
    assert d["failures"] == 2 and d["caught"]["any"] == 2 and d["caught"]["whiteness"] == 1 and d["false_alarms"]["any"] == 1
    assert d["kinds"]["wrong_directions_silent"] == 1 and d["kinds"]["wrong_integers_flagged"] == 1
