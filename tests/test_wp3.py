import ast, inspect, numpy as np, yaml, backend as B
from cpsfm import sim, solver, score, wp3

CFG = yaml.safe_load(open("config/wp3.yaml"))
def case(**kw):
    return {**CFG["base"], "runs": 4, "epochs": 100, "epoch_s": 0.02, **kw}

def test_solver_cannot_see_gauge_or_truth():
    tree = ast.parse(inspect.getsource(solver))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not {"sim", "score", "wp3"} & imported and "cpsfm" not in str(modules)
    params = set(inspect.signature(solver.solve).parameters)
    assert params == {"obs", "seed", "prior", "tape_len", "starts", "iters", "window"}
    obs, _ = sim.simulate(case(runs=1, epochs=5), 5, 1, [1.0])
    assert set(obs) == {"phase", "delay", "cfo", "K", "D", "mode", "slot_s", "epoch_s", "df_Hz"}

def test_oscillator_allan_deviation():
    B.use("gpu" if B.GPU else "cpu")
    h0, q2 = sim.noise_params(1e-9, 0.5)
    t = np.arange(0, 400, 0.1)
    x = B.asnumpy(sim.time_error(B.rng(0), (200,), t, h0, q2))
    for m, tau in [(1, 0.1), (10, 1.0), (100, 10.0)]:
        d = x[:, 2 * m:] - 2 * x[:, m:-m] + x[:, :-2 * m]
        adev = np.sqrt(np.mean(d**2) / 2) / tau
        assert abs(adev / np.sqrt(h0 / (2 * tau) + 2 * np.pi**2 * (q2 / (2 * np.pi**2)) * tau / 3) - 1) < 0.05

def test_clean_recovery_and_k4_flagged():
    clean = dict(adev_1s=0, snr_db=80)
    r = wp3.run_case(case(**clean), 5, 2)
    assert r["integer_success"] == 1 and r["ambiguous_fraction"] == 0 and max(r["heldout_rms_deg"]) < 1.0
    assert wp3.run_case(case(**clean), 4, 2)["ambiguous_fraction"] > 0.9

def test_tdma_matches_fdma_free_of_drift():
    r = wp3.run_case(case(adev_1s=0, snr_db=60), 5, 3)       # 25 ppm offsets present, no phase noise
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
