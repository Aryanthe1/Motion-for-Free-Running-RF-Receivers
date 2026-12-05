# Findings (simulation and proof only; nothing here is measured on hardware)

## WP2: identifiability and global uniqueness (gate: passed, with two claim restatements)

Sources: `docs/proof.md`, exact checks `docs/check_proof.py`, Monte Carlo `results/wp2/full.json` (config `config/wp2.yaml`, seed 0, 10^5 geometries per rank case, 500 × 200 starts per uniqueness case).

1. **C2b-2D (K ≥ 5) and the K ≥ 9 count in 3D: supported.** Proven, with simulation evidence. Fraction identifiable is 0 at K = 3–4 (2D) and K = 6–8 (3D), and 1 from K = 5 (2D) and K = 9 (3D) upward. Multi-start LM finds a single solution (modulo rotation and reflection), equal to the truth, at K ≥ 5 (2D) and K ≥ 9 (3D). Below that there is a continuum.
2. **Contradiction: "≥9 emitters over ≥3 elevation bands" is not sufficient in 3D.** The exact condition is that no quadric other than the sphere passes through all directions. With 9 emitters split 7/1/1 over 3 bands, the exact rank is 7 and the Monte Carlo gives 0% identifiable. Two tilted circles fail at any K. All-antipodal layouts need ≥6 pairs (10 fail, 12 pass). Suggested restatement: ≥9 directions in general position, e.g. no more than 5 on any one circle.
3. **Contradiction: "non-coplanar motion" is the wrong condition.** The correct condition is that the baselines span R^D. Level flight with a fixed height offset is identifiable when integers are known. With the integer-free (phase-change) solver, the baseline **changes** must span R^D. A linear stage offset from zero baseline (2D) and level flight (3D) then fail with 0% identifiable. This matters for the lab plan's linear stage.
4. **Radial-only motion fails at any K: supported** (0% in 2D and 3D).
5. **Oscillator wander is not needed.** The global proof holds with θ ≡ 0, and the multi-start test with θ ≡ 0 also gives unique solutions. The original sketch's rank-3 assumption can be dropped.
6. **Tolerance stability:** identical results from 1e-8 to 1e-11, except clustered-sector geometries (2D K = 5: 99.73% to 100%). The smallest singular value there has a median of 2e-5 relative to the largest. Such geometries are identifiable but ill-conditioned.
7. **Not rigorous:** the generic 3D K = 9 case rests on one exact example plus Monte Carlo (the standard measure-zero argument). Near field, noise, cycle slips and TDMA drift are outside the proof.

## WP1 and step 0 (gate: passed)

All regression tests pass on CPU and GPU. Original values reproduced: fim5 K = 3 known 0.20°, K = 5 unknown 1.25°, K = 4 not identifiable. ambig K = 9, 13°, ±1 m: 98.3%. Estimator within 3% of the CRB at 10 and 20 dB (full run). float32 against float64 differs by at most 0.0002 Monte Carlo standard errors.

## Before WP3: a flaw in the design (results/wp3/precheck.json, seed 21)

- The frequency-offset estimate from one burst has a standard deviation of 32.7 Hz (20 dB, 20 MHz). Correcting switched-transmitter slot drift with it alone (design section 3.1) leaves about 34 deg at 1 ms slots and 3.4 deg at 0.1 ms (K = 5, last slot, independent errors assumed). Too large at 1 ms.
- Proposed fix, **not yet simulated**: repeat the reference emitter at the end of each epoch and take the drift rate from its phase change, using the burst estimate only to pick the cycle.
- Design section 3.3 also needs changing: single differences carry the receivers' frequency offset and cannot be unwrapped across epochs. Unwrap double differences after slot correction.
