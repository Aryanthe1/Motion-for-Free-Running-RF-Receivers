"""WP1 gate. Reference values: the original scripts' JSON outputs and printed fim6 results."""
import json, numpy as np, pytest, backend as B
from cpsfm import fisher, stage_a as sa, ambig

REF5 = json.load(open("fim5_out.json"))

def test_fim5_all_tables():
    got = fisher.fim5_tables()
    for key, rows in REF5.items():
        for g, r in zip(got[key], rows):
            for k, v in r.items():
                if isinstance(v, float):
                    # rel: fim5.py used a finite-difference Jacobian; matters only for the ill-conditioned 30 deg CDOP
                    assert g[k] == pytest.approx(v, abs=0.011, rel=1e-4), (key, r, g)
                else:
                    assert g[k] == v, (key, r, g)

def test_fim6_null_dims():
    got = fisher.fim6_cases()
    exp = {f"2d_{m}_K{K}": v for m in ["circle", "line_offset"] for K, v in zip([3,4,5,6,8], [3,2,1,1,1])}
    exp |= {f"2d_radial_K{K}": 3 for K in [3,4,5,6,8]}
    exp |= {f"3d_random_K{K}": v for K, v in zip([7,8,9,10,12], [5,4,3,3,3])}
    exp |= {"3d_band1_K14": 64, "3d_band2_K14": 4, "3d_band3_K14": 3, "3d_bandrand_K14": 3, "3d_planarmotion_K14": 8}
    assert got == exp

@pytest.mark.parametrize("bw", [2e6, 5e6, 10e6, 20e6])
@pytest.mark.parametrize("snr", [10, 20])
def test_estimator_meets_crb(bw, snr):
    eph, eta, occ = sa.errors(bw, 20000, snr, None, 1)
    cph, ctau = sa.crb(occ, snr)
    assert eph.std() == pytest.approx(cph, rel=0.05)
    assert eta.std() == pytest.approx(ctau, rel=0.05)

def test_vectorised_matches_legacy_lstsq():
    import sigsim
    S, occ = sigsim.make_preamble(10e6, np.random.default_rng(5))
    r, _, _ = sigsim.bursts(S, occ, 200, np.random.default_rng(6), 10, sa.MP["strong"])
    p0, t0, _ = sigsim.estimate(r, S, occ)
    p1, t1, _ = sa.estimate(B.xp.asarray(r), S, occ)
    assert np.abs(np.angle(np.exp(1j * (B.asnumpy(p1) - p0)))).max() < 1e-8
    assert np.abs(B.asnumpy(t1) - t0).max() < 1e-15

def test_ambig_search_reproduces():
    assert ambig.table() == json.load(open("ambig_out.json"))
