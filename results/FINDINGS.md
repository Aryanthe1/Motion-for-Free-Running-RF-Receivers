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

## WP3 stage 1 (reduced Monte Carlo, 400 runs per case; gate G1 not yet run)

Table: `results/wp3/stage1.md`. Config `config/wp3.yaml`.

### C2b at pipeline level: not contradicted
- Headline (far field, rotary arm, switched transmitter, ADEV 1e-9, no multipath): K = 4 is flagged ambiguous in 100% of runs with 104 deg error. K = 5 to 9 reach 100% integer success with no ambiguity; error 1.38 to 2.00 deg at the 60 deg target.

### Gate G1 preview: the answer depends on which bound is meant
- Largest error/bound over all targets, K = 5 to 9, nominal oscillator: **16 to 20 times the receiver-noise-only bound (fails "within 2x")**, but 1.00 to 1.20 times the bound that includes the stated oscillator noise.
- ADEV 1e-10: 1.91 to 2.23 and 1.01 to 1.10 times.
- Receiver noise only: 1.05 to 1.07 times.
- So oscillator wander between switched-transmitter slots, not receiver noise, sets the error at 1e-9. **The G1 wording needs your decision before stage 2.**
- **C3 as worded does not hold at 1e-9:** burst phase noise x CDOP under-predicts the error. It holds only when "phase noise" is the full noise covariance, oscillator included.

### Worst-case transfer (no multipath, nominal oscillator)
- Worst found: **23.8 deg** (references in 120 deg, K = 9, target -150 deg from emitter 1, CDOP 7.9).
- With references spread around the receivers, the worst target gives 2.48 to 3.98 deg.

### Multipath (four first-order walls)
- Timing prior (search box +-0.3 m, my choice): integer success at -20 dB is at most 0.2% and at -10 dB 0.0% (K = 5 to 9). At -35 dB it is 100% (K = 5, 7, 9).
- The timing estimate ends up 0.43 to 0.48 m from the solution at -20 dB, outside that box. A wider timing box was not tried, so part of this failure may be the box size.
- Tape prior (start separation, +-5 cm band, 1 cm tape error): 100% integer success at -20 dB (K = 5, 7, 9) and -10 dB (K = 5, 9). Error stays large: 4.00 to 9.72 deg at -20 dB, 10.67 to 26.61 deg at -10 dB.

### Other results
- **Lab range 3 to 15 m with the far-field solver fails:** K = 5 integer success 42%; K = 9 error 26 deg. No near-field solver was built.
- **Linear stage and radial motion fail** at K = 5 and 9 (all runs ambiguous), as WP2 predicts for integer-free solving.
- Smooth random walk: K = 5 meets the criteria; K = 9 does not (integer success 98.2%).
- FDMA: 1.47 to 1.73 deg. With carrier spacing set to zero (diagnostic) it falls to 0.47 to 0.64 deg, on the bound, so the excess is the delay-based carrier-offset correction.
- 50-epoch independent windows are worse than the full record (K = 5: 6.8 against 2.0 deg).
- 3D, K = 9: smoke test only (one layout).
- Cycle slips: 0 true slips and 0 flags over all 61 cases. The detector is tested only on an injected slip, and cannot see steps close to 2 pi.

### Changes made after the first pass (no solver setting was tuned)
Fixed the 3D bound (wrong gauge direction) and the random-trajectory bound (one run's path). Added the clustered-reference, tape-under-multipath, 3D receiver-noise and zero-spacing cases.

### Where gauge information is kept out of the solve (condition 3a)
- `cpsfm/solver.py` imports nothing from the generator or scorer. `solve()` receives only observables, a seed and prior settings.
- The target direction and emitter 2's side are used only in `cpsfm/score.py::gauge_map` and `score`.
- `tests/test_wp3.py::test_solver_cannot_see_gauge_or_truth` checks the imports, the signature and the observable keys.
- The solver does know which burst belongs to which emitter and uses emitter 1 as the phase reference (a label, not a direction).
- The tape prior is a scalar length taken from truth plus noise. It carries no direction.

### Assumptions shared by the generator and the solver or bound
1. Carrier frequency, preamble, bandwidth, FDMA offsets and slot timing are known exactly.
2. Both receivers capture the same transmitted burst. Coarse burst timestamps are exact to the sample (the generator rounds the true delay).
3. Sample clock and carrier share one oscillator offset.
4. Oscillator model: white FM plus random-walk FM, no flicker. The "+osc" bound uses the generator's exact parameters, so it is optimistic about how well the noise is known. The solver does not use them.
5. White fraction at 1 s = 0.5 (my assumption). It implies L(1 kHz) of about -64 dBc/Hz at 915 MHz, which should be checked against a datasheet; it largely sets the headline error.
6. Receiver noise: white, equal SNR (20 dB) on every link whatever the range or direction.
7. Emitters and receivers are points: no antenna patterns, phase centres, coupling or polarisation.
8. Emitters are static. Receiver 1 is static at the origin; only receiver 2 moves.
9. Far field: the solver and bound assume it; the generator uses exact ranges (10 km) so the headline cases match by construction.
10. Multipath exists only in the generator. Truth is line of sight.
11. FDMA channelisation is ideal (no interference between emitters). FDMA delay smoothing assumes smooth motion.
12. Both are 2D coplanar in all non-3D cases.
13. Motion changes by less than half a cycle of double-difference phase per epoch (needed for unwrapping).
