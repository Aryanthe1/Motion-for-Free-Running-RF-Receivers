import numpy as np, backend as B
from cpsfm import identify as I, fisher, uniq

def test_reduced_jacobian_matches_full():
    g = np.random.default_rng(1)
    for D, K in [(2, 3), (2, 4), (2, 6), (3, 7), (3, 8), (3, 10)]:
        U = I.sphere(g, 1, K, D); b = g.standard_normal((30, D))
        full = fisher.nulldim(b, U[0], [B.asnumpy(d)[0] for d in I.tangents(B.xp.asarray(U))])
        L = np.linalg.cholesky(b.T @ b)[None]
        s = I.singular_values(B.xp.asarray(U), B.xp.asarray(L))[0]
        assert full == s.size - int((s > 1e-9 * s[0]).sum())

def test_thresholds():
    for D, K, want in [(2, 4, 0.0), (2, 5, 1.0), (3, 8, 0.0), (3, 9, 1.0)]:
        r = I.run_case(D, K, n=500)[0]
        assert abs(r["frac_identifiable"]["1e-09"] - want) < 0.01

def test_uniqueness_small():
    a = uniq.run_case(2, 4, ngeom=5, nstart=100); b = uniq.run_case(2, 5, ngeom=5, nstart=100)
    assert a["distinct_median"] > 5 and b["distinct_max"] == 1
