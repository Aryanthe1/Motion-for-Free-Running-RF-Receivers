# Findings (simulation and proof only; nothing here is measured on hardware)

## WP2: identifiability and global uniqueness (gate: passed, with two claim restatements)

Sources: `docs/proof.md`, exact checks `docs/check_proof.py`, Monte Carlo `results/wp2/full.json` (config `config/wp2.yaml`, seed 0, 10^5 geometries per rank case, 500 × 200 starts per uniqueness case).

1. **C2b-2D (K ≥ 5) and the K ≥ 9 count in 3D: supported.** Proven, with simulation evidence. Fraction identifiable is 0 at K = 3–4 (2D) and K = 6–8 (3D), and 1 from K = 5 (2D) and K = 9 (3D) upward. Multi-start LM finds a single solution (modulo rotation and reflection), equal to the truth, at K ≥ 5 (2D) and K ≥ 9 (3D). Below that there is a continuum.
   - **Scope (stated explicitly, see `docs/proof.md`, "Scope of the minimum count"):** **Five emitters (2D), or nine in general position (3D), are the minimum when the oscillator phase is an arbitrary unknown at each epoch. Given a known oscillator spectrum, fewer emitters are weakly informative: 16–17° against 0.13° held-out error at the fitted Pluto noise level, about 130× worse. That is useless in practice, but not impossible.** With ideal oscillators (offset and drift only) the bound at K = 3 is 0.21°, and the rank minimum drops to 3 (2D) and 6 (3D).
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
- Proposed fix (implemented in stage 1): repeat the reference emitter at the end of each epoch and take the drift rate from its phase change, using the burst estimate only to pick the cycle.
- Design section 3.3 also needs changing: single differences carry the receivers' frequency offset and cannot be unwrapped across epochs. Unwrap double differences after slot correction.

## WP3 stage 1, second pass (reduced Monte Carlo, 400 runs per case; gate G1 not yet run)

Table: `results/wp3/stage1.md`. Config `config/wp3.yaml`. All errors are RMS **degrees of predicted carrier phase**, not direction angle.

**Reporting convention (every error figure):** error **given success** (integers correct and not flagged ambiguous), **success rate**, and RMS over **all runs**. Pooled RMS alone mixes small errors with gross integer failures. Where one number appears below, success was 100% and the two errors are equal.

### Gate G1 definition
G1 is error ≤ 2 × the **oscillator-inclusive** bound, K ≥ 5, no multipath: the bound for the problem actually solved. The receiver-only bound describes perfect oscillators and is reported beside it as context. **The user chose this after seeing the first stage-1 results**, as I had suggested.

### Is the bound independent of the solver? (`results/wp3/bound_check.json`)
- `cpsfm/solver.py` imports nothing from the package. `cpsfm/score.py` (bound) does not import the solver. The estimator error comes from Monte Carlo on synthesised IQ; the bound is an analytic Fisher matrix. No Fisher matrix or code path is shared with the solver.
- **Partial dependence that did exist:** `score.crb` is derived for double differences, the same data reduction the solver uses.
- New check, `cpsfm/bound_raw.py`: Fisher matrix on the raw per-burst single differences, no double differences, its own forward model. With oscillator terms free per epoch it reproduces `score.crb` (K = 5 to 9). With the oscillator's continuity kept, it is lower by at most 5% at K = 5 (0.128 against 0.134°) and under 1% at K = 6 and 9. So an error/bound of 1.00 is not circular, and the data reduction loses little for K ≥ 5.
- **Shared by generator and both bounds:** the noise spectrum and its covariance function (`cpsfm/phase_noise.py`). A test compares that covariance with a direct integral of the spectrum.
- **K = 3 and 4:** the raw bound is finite (17.3° and 16.2° at nominal noise). C2b wording, now explicit in WP2 item 1 and `docs/proof.md`: **Five emitters (2D), or nine in general position (3D), are the minimum when the oscillator phase is an arbitrary unknown at each epoch. Given a known oscillator spectrum, fewer emitters are weakly informative: 16–17° against 0.13° held-out error at the fitted Pluto noise level, about 130× worse. That is useless in practice, but not impossible.**

### The two bound fixes
Diff and justification: `docs/bound_fixes.md`.

### Oscillator model replaced
The 50/50 white/random-walk FM model at ADEV 1e-9 was far too noisy. It is replaced by a power-law fit to the published ADALM-PLUTO L(f) (`docs/precision.md`).
- **The published data are at 502 MHz, not 915 MHz.** The level at 915 MHz is a **±5 dB band** about the +5.2 dB scaled value (noise outside the synthesiser's loop bandwidth need not scale with the multiplication ratio). Across the band the held-out error is 0.131–0.144° (K = 5) and 0.093–0.100° (K = 9), 100% success. The stage-1 extremes bracket it: receiver noise only below, and the −80 dBc/Hz stress case (+21.9 dB) well above.
- Fit residual 2.8 dB RMS, 4.8 dB worst. The data need flicker FM and phase-noise terms, not the white/random-walk FM asked for.
- Headline error fell from 1.38–2.00° to 0.09–0.13° (K = 5 to 9, 60° target).
- **"Oscillator wander dominates" does not survive.** Nominal and receiver-noise-only errors agree to the digits shown, and the two bounds differ by about 3–4%. It was an artifact of the old model.
- It does hold in a stress case with L(1 kHz) = −80 dBc/Hz at 915 MHz: 0.30–0.43°, about 3 times the receiver-only bound.
- **C3 (burst phase noise × CDOP) therefore holds at the fitted noise level** and fails in the stress case.

### C2b at pipeline level: not contradicted
K = 4 is flagged ambiguous in 100% of runs. K = 5 to 9 reach 100% integer success with no ambiguity in the headline case.

### Gate G1 preview (not the gate)
Largest error/bound over all targets, K = 5 to 9: nominal 1.09, stress 1.03, receiver noise only 1.08.

### Worst-case transfer (no multipath, nominal oscillator, switched transmitter, rotary arm)
- Reference emitters spread around the receivers: 0.23° (K = 5).
- Worst found: **1.92°** (references within 120°, K = 5, target −150°, CDOP 10.3). It equals its bound (ratio 1.02): poor geometry, not an estimator failure.

### Multipath and the timing prior
| case | timing error, median (m) | K = 5 | K = 7 | K = 9 |
|---|---|---|---|---|
| −20 dB, box ±0.3 m | 0.41–0.51 | 0% | 0% | 0% |
| −20 dB, box ±1 m | | 48% | 100% | 100% |
| −20 dB, box ±2 m | | 33% | 100% | 100% |
| −10 dB, box ±0.3 m | 1.05–1.12 | 0% | 0% | 0% |
| −10 dB, box ±1 m | | 0% | 48% | 64% |
| −10 dB, box ±2 m | | 0% | 23% | 94% |

(Integer success.)

| error given success / all runs, 60° | K = 5 | K = 7 | K = 9 |
|---|---|---|---|
| −35 dB | 1.74 / 1.74 | 1.33 / 1.33 | 0.71 / 0.71 |
| −20 dB, any prior that succeeds | 9.49 / see below | 7.06 / 7.06 | 3.72 / 3.72 |
| −10 dB, any prior that succeeds | 26.5 / see below | 19.7 / see below | 10.5 / see below |

All runs, where success is below 100%: −20 dB, K = 5: 119° (±1 m), 115° (±2 m). −10 dB, K = 7: 25° (±1 m), 131° (±2 m); K = 9: 19° (±1 m), 39° (±2 m). Tape prior (100%): all runs equal the conditional value. **Given success, the error does not depend on the prior or box size: the prior sets only how often the integers are right.**
- The timing estimate itself is biased: the truth is never inside ±0.3 m at −20 or −10 dB.
- **−20 dB:** the box size explains the failure at K = 7 and 9. At K = 5 it does not: the truth is inside the box and the search still picks wrong integers.
- **−10 dB:** a larger box does not fix it. With the truth inside ±2 m, no K reaches 99%. The timing prior fails because of the estimate and the search, not only the box.
- Tape prior: 100% integer success (−20 dB: K = 5, 7, 9; −10 dB: K = 5, 9).
- Even with correct integers the multipath error is far above the bound (about 0.1°).

### STATED LIMITATION: far field
The solver, the bound and the C2b proof assume plane waves. At lab range this fails, and **it blocks the lab validation path**.

**Near-field identifiability** (`results/wp3/farfield.json`; numerical Fisher rank, random geometries 3–15 m, emitter positions unknown; not a proof):

| | 2D, min emitters | 3D, min emitters |
|---|---|---|
| far field (WP2) | 5 | 9 |
| near field, only receiver 2 moves | 4 | 5 |
| near field, both receivers move | 6 | 8 |

- Counts are the same with integers resolved or from phase changes only.
- It is a **separate problem**, not a small extension: 2 or 3 unknowns per emitter, no unit-norm conic argument, no proof. **The counts below the far-field minimum are not usable** (near-field bounded check, below).
- No near-field solver was built.

**Fraunhofer distance 2D²/λ** (D = largest receiver separation over the record):

| motion | D (m) | 433 MHz | 915 MHz |
|---|---|---|---|
| rotary | 1.00 | 2.9 m | 6.1 m |
| linear | 1.12 | 3.6 m | 7.6 m |
| random (median) | 1.11 | 3.6 m | 7.6 m |
| radial | 1.25 | 4.5 m | 9.5 m |

Largest D with 2D²/λ ≤ 15 m: 2.28 m (433 MHz), 1.57 m (915 MHz). **Fraunhofer is not a sufficient test here.** All the apertures above pass it at 15 m and the solver still fails: directions are referred to receiver 1 at one end of the aperture, where the curvature error at the Fraunhofer distance is 90° of phase.

**Lab configurations** (`results/wp3/lab.json`, 433 MHz unless stated, emitters at 15 m, no multipath). Criterion fixed before running: succeeds and 60° error ≤ 2 × bound at K = 5 and 9.

| receiver separation | motion path | error/bound K=5, K=9 | worst target, K=5, K=9 |
|---|---|---|---|
| 1.0 m | 2.3 λ | 28, 59 | 120, 132 |
| 0.5 m | 1.1 λ | 7.4, 15 | 30, 33 |
| 0.3 m | 0.68 λ | 2.8, 5.5 | 11, 12 |
| 0.15 m | 0.34 λ | **1.2, 1.7** | 2.8, 3.1 |
| 0.3 m at 915 MHz | 1.4 λ | 5.6, 11 | 22, 24 |

**Verdict: no lab configuration I would build the hardware plan on.** The 0.15 m case passes the criterion as written (kept as scenario `at15_433_ap0.15`), but:
- its worst target is 2.8–3.1 × the bound;
- the path is 0.34 λ and the displacement 0.11 λ, against the earlier condition of several wavelengths of motion;
- a 0.15 m separation at 433 MHz is λ/4.6, and antenna coupling is not modelled;
- it needs every emitter at 15 m with no multipath. Indoor multipath alone gives degrees of error (above).

The predicted-phase error does not grow as the aperture shrinks, because the phase being predicted shrinks with it (20° RMS swing at 0.15 m). A pass at small aperture is therefore a weak demonstration.

**Going outdoors is not enough by itself** (`results/wp3/outdoor.json`, no multipath, 20 dB SNR assumed at every range). Smallest **tested** range (50, 150, 500, 1500 m):

| receiver separation, carrier | motion path | criterion met (60° target) | all targets ≤ 2 × bound |
|---|---|---|---|
| 1.0 m, 915 MHz | 4.8 λ | 1500 m | not within 1500 m |
| 1.0 m, 433 MHz | 2.3 λ | 1500 m (K = 5 also at 500 m) | 1500 m |
| 0.3 m, 915 MHz | 1.4 λ | 150 m | 500 m |
| 0.3 m, 433 MHz | 0.68 λ | 50 m | 150 m |

With several wavelengths of motion, the far-field solver needs ranges of the order of a kilometre. A practical hardware test needs either a near-field solver (a separate problem, above) or a small aperture with sub-wavelength to roughly one-wavelength motion at 150 m or more.

### Other results
- **FDMA is above 2 × its bound** with the corrected bound (see below): 1.29° against 0.432° (K = 5) and 1.69° against 0.307° (K = 9), 100% success; worst target 3.3 and 6.5 × bound.
- **Linear stage and radial motion fail** (all runs ambiguous), as WP2 predicts.
- **Random walk:** see below.
- 50-epoch independent windows: 0.35° (K = 5), 0.18° (K = 9) against 0.13° and 0.09° for the full record.
- 3D, K = 9: smoke test only (one layout), 0.15° against 0.145°.
- Cycle slips: 0 true slips and 0 false flags over 83 cases. The detector is tested only on an injected slip, and cannot see steps close to 2π.

## Near-field bounded check (hardware plan: near field, decided by the user)

`results/wp3/nearfield.json`, `cpsfm/nearfield.py`, `tools/nearfield_check.py`. Simulation, no multipath. **No near-field solver exists.** Model: receiver 1 static at the origin, receiver 2 moves, emitter positions unknown.

### (a) Conditioning of emitter range
2D, the earlier emitter directions, 1 m rotary arm, all emitters at the same range, 200 epochs. "DOP" = std / (single-difference burst noise in metres, 0.16 mm at 915 MHz), the same convention as CDOP. The 433 MHz DOPs are within 3% of these.

| K | range | range std | cross-range std | range / cross-range | range DOP | cross DOP |
|---|---|---|---|---|---|---|
| 5 | 3 m | 13 mm | 1.65 mm | 6.7 | 78 | 10 |
| 5 | 8 m | 98 mm | 4.5 mm | 17 | 598 | 28 |
| 5 | 15 m | 317 mm | 8.7 mm | 31 | 1934 | 53 |
| 9 | 3 m | 6 mm | 0.7 mm | 6.8 | 36 | 4 |
| 9 | 15 m | 115 mm | 3.7 mm | 27 | 703 | 23 |

(915 MHz. At 433 MHz the stds are about twice as large in metres.)
- **Range is about one order of magnitude worse determined than cross-range at lab distances** (7× at 3 m, 30× at 15 m). The ratio grows in proportion to range, and range std grows with range squared. It is not "orders of magnitude" inside 15 m; it is 200× at 100 m.
- **The held-out transfer pays a fixed price for solving for positions:** 2.4–2.6× the far-field bound at K = 5 (0.32–0.34° against 0.13°), 1.8–2.1× at K = 9 (0.17–0.20° against 0.09–0.10°). In 3D, K = 9 costs 3.7× (0.53° against 0.145°).
- **This price does not shrink with range.** Each emitter keeps an unknown curvature (1/range) whose information does not depend on range, so at 1000 m the near-field bound is still 0.327° against 0.134°. A near-field solver should be used only where the far-field model is biased.

### (b) Robustness of the counts
Fraction of 2000 random geometries per case with full Fisher rank (tolerance 1e-9, columns normalised; 30 epochs):
- **Count stable**, all at 100% from the claimed K and 0% below it, unchanged from 1e-8 to 1e-11: ranges 3–5, 10–15, 3–50 m; motion spread 0.05–1 m; directions in a 60° or 20° sector; the 1 m lab rotary arm. This holds for 4 (2D) and 5 (3D) with receiver 2 moving, with integers known or phase changes only, and for 6 (2D) and 8 (3D) with both receivers moving.
- **Weaker:**
  - Ranges 500–5000 m: K = 4 (2D) 62% (7% at 1e-8, 100% at 1e-11); 3D K = 5 86%.
  - Small arm (0.05 m radius): 2D K = 4 98% (38% from phase changes only); 3D K = 5 90% (6%).
- **Fails:**
  - Linear stage (offset from receiver 1): 3D fails at every K tested (to 7), because rotation about the stage axis is a symmetry. 2D needs K = 5 (99.8%), or 6 from phase changes only (96.5%).
  - Radial motion: 3D fails at every K; 2D needs K = 6.
- **Rank is not usability.** Held-out bound in the lab arm geometry below the far-field minimum:

| | 3 m | 8 m | 15 m |
|---|---|---|---|
| 2D K = 4 | 156–159° | 2260–2310° | 4440–4540° |
| 3D K = 5 | 852° | 26500° | not invertible |
| 3D K = 6 | 93° | 998° | 5277° |
| 3D K = 7 | 18° | 143° | 603° |
| 3D K = 8 | 1.8° | 32° | 150° |
| 3D K = 9 | 0.55° | 0.53° | 0.53° |

**The near-field counts 4 (2D) and 5 (3D) hold by rank, but are useless in practice.** The usable minimum is **5 (2D) and 9 (3D), the same as far field.** Below that, identifiability rests on curvature alone, which is a second-order effect at lab scale. Same pattern as the C2b qualification: weakly informative, not impossible, not usable. The user's premise that near field needs no more emitters than far field holds; it does not need fewer.
- Both-receivers-moving counts (6 and 8) were checked by rank only, not by bound.

### (c) Lab geometry: truth-started fit against the near-field bound
1 m rotary arm, emitters at 3–15 m (K = 5: 4.2–14.9 m; K = 9: 4.8–13.1 m), target at 8 m, 400 runs, the full IQ generator and the existing processing to double differences.
- **Truth-started estimator:** weighted Levenberg–Marquardt started within 5 cm of the truth, integers given. It shows whether the bound can be reached. It is **not** the solver: it has no initialisation, integer search or ambiguity check.
- Integer success is therefore given, not tested, and the error given success equals the error over all runs.

| carrier | K | converged | 60° error (truth-started) | near-field bound | worst target err / bound | far-field bound | range error / bound (RMS) | far-field solver, stage 1 (success; given success) |
|---|---|---|---|---|---|---|---|---|
| 433 MHz | 5 | 100% | 0.323° | 0.333° | 0.99 | 0.130° | 0.29 / 0.29 m | 100%; 8.26° |
| 433 MHz | 9 | 100% | 0.177° | 0.188° | 0.95 | 0.093° | 0.14 / 0.14 m | 100%; 12.2° |
| 915 MHz | 5 | 100% | 0.338° | 0.342° | 1.00 | 0.134° | 0.14 / 0.14 m | 41.7%; 17.5° |
| 915 MHz | 9 | 100% | 0.193° | 0.194° | 1.00 | 0.096° | 0.07 / 0.07 m | 100%; 25.7° |

- **The near-field bound is reached locally, from a truth start,** at K = 5 and 9, both carriers, every target. Emitter range errors equal their bound.
- **K = 4 (not in the table):** bound about 300°. The truth-started fit's 5–9° only reflects the 5 cm start, not the data.
- Against the far-field solver on the same scenario, the truth-started near-field fit removes a 25–75× error excess.

### Verdict on item 1
- (a) **Holds with a cost.** Range is 7–30× worse determined than cross-range at 3–15 m, and transfer costs 2–2.6× the far-field bound (3.7× in 3D).
- (b) **Holds by rank, not in practice.** Usable minimum 5 (2D) and 9 (3D). Linear and radial motion fail in 3D.
- (c) **Holds** for K = 5 and 9 at both carriers, given a start near the truth and correct integers.
- **Open for the solver:** initialisation without truth, integer resolution and ambiguity detection under near-field curvature, and multipath. None of these is covered here.

## Second review round: reporting, mismatch, FDMA bound

### FDMA bound with clock-offset correction noise
The bound now treats the receivers' clock offset (offset and rate, the generator's model) as unknown, observed through the single-difference delays, jointly with the phases (`cpsfm/score.py::crb`).
- Bound: 0.405 → **0.432°** (K = 5), 0.299 → **0.307°** (K = 9). The error is unchanged (1.29°, 1.69°), so FDMA still misses 2 × bound.
- **Correction of my earlier statement:** the omitted noise was not what made FDMA look bad against its bound. The solver's correction is inefficient: it fits an independent degree-7 polynomial to each emitter's delay (8K numbers where the clock has 2).
- An error budget with that correction included (not a bound: it depends on the solver's method) gives 1.43° and 1.63°; error / budget is 0.90–1.04 over all targets. The excess is therefore explained.
- A shared offset-and-rate fit should approach the bound **in this clock model**. Real receiver clocks need not be linear over the record. Not implemented.
- The raw-data bound has no clock model and is no longer reported for FDMA.

### Random trajectory, K = 9, conditional on success (`results/wp3/diag_random.json`)
| | 60° target | worst-ratio target (165°) |
|---|---|---|
| all runs | 6.13° | 7.06° |
| given success (98.25% integers, 1.5% ambiguous) | 0.359° (bound 0.349°) | 2.06° |
| given success, without 3 runs above 3 × bound | 0.162° (bound 0.174°) | 0.164° (bound 0.169°) |

- At 60° it meets the bound given success, as the user expected. The 6.1° came from failed integer runs (about 45° RMS each).
- **Silent failure:** 1 of the 393 "successful" runs has correct integers and no ambiguity flag, but one reference direction is wrong by **66°**. It alone raises the worst target to 2.06°. Its own bound is about 8.7° against a typical 0.19°: a very poor trajectory that the success tests do not catch.
- Both the error and the bound are dominated by a few poor trajectories. The median error/bound over runs and targets is 0.95; the 99th percentile is 2.3.
- Whether a run's own bound can screen such cases in hardware (computed from estimates, not truth) is untested.
- K = 5: 100% success, 0.375° against 0.414°; per-run normalised error 1.02.

### Model mismatch (`results/wp3/mismatch.json`; proxy for hardware, still simulation)
**No stage of the solver takes a noise spectrum or a noise variance.** Several stages carry implicit assumptions about the noise:

| stage (`cpsfm/solver.py`) | implicit assumption | effect if it is wrong |
|---|---|---|
| TDMA drift correction (`double_differences`) | receiver phase is linear between the two reference bursts of an epoch | **this is where the oscillator's level and shape enter.** The bound with phase noise is 0.134° against 0.129° without (K = 5); in the stress case 0.437°. Error follows the bound |
| Geometry solve (`solve_directions`, `lm`) | unweighted: equal, uncorrelated residuals | none measurable (table below) |
| Unwrapping (`unwrap_and_align`) | phase changes by less than half a cycle per epoch | no slips in any case; slip flags are reported, nothing is rejected |
| FDMA only: degree-7 delay smoothing | receiver clock is smooth over the record | dominates the FDMA error |
| Integer fix, start-baseline search, ambiguity flag | none about noise level (median; relative thresholds) | – |

| true noise differs from the fitted curve | K = 5 error | K = 9 error |
|---|---|---|
| nominal | 0.134° | 0.095° |
| +10 dB | 0.167° | 0.118° |
| −10 dB | 0.130° | 0.092° |

**Correction of the earlier "28–41 times worse with white noise".** That was never the solver. It was a separate linearised calculation (`cpsfm/bound_raw.py`) that changed two things at once: white weighting **and** one receiver phase and frequency for the whole record. Separated (linearised, one geometry):

| receiver phase model | weighting | K = 5 | K = 9 |
|---|---|---|---|
| free every epoch (as the solver) | matched | 0.134° | 0.0955° |
| free every epoch (as the solver) | white | 0.134° | 0.0956° |
| one offset and drift for the record | matched | 0.128° | 0.0952° |
| one offset and drift for the record | white | 5.19° | 2.68° |

White weighting costs nothing when the phase is free every epoch. The factor appears only when an estimator assumes the oscillator is stable over the whole record and is given nothing to say otherwise. With ±10 dB wrong spectrum levels such an estimator loses under 1%.

### Slot timing: fixed by measured arrival times
The solver now uses each burst's measured arrival time (estimator fine delay plus sample count, averaged over the receivers) in the drift correction (`use_arrival`).

| case | K = 5, nominal times | K = 5, measured times | K = 9, nominal times | K = 9, measured times |
|---|---|---|---|---|
| exact timing | 100%, 0.134° | 100%, 0.134° | 100%, 0.095° | 100%, 0.095° |
| skew ±1 µs | 100%, 3.04° | 100%, 0.134° | 100%, 5.91° | 100%, 0.095° |
| skew ±5 µs | 87.5%, 12.6° | 100%, 0.134° | 99.3%, 27.8° | 100%, 0.095° |
| jitter 1 µs RMS | 100%, 4.74° | 100%, 0.135° | 100%, 3.36° | 100%, 0.095° |
| jitter 5 µs RMS | 66%, 20.3° | 100%, 0.136° | 61%, 11.7° | 100%, 0.095° |

(Success; error given success.) **The penalty is gone, so measured arrival times are a design requirement, not a risk.**
- Assumed: a contiguous sample count within each epoch and perfect burst detection. Capture at 40 MS/s is possible on paper with third-party Pluto firmware (Maia SDR), not with stock firmware; 4 MHz is the fallback (`docs/plan.md`).
- Tested up to 5 µs only. The generator samples oscillator phase noise at the nominal burst times.
- With nominal times, 58–98% of runs in the skew and jitter cases were silent failures.

## Silent failures

### Cause (random trajectory, K = 9, run 225; `results/wp3/diag_silent.json`)
- **The motion was nearly one-dimensional and radial.** It is the most extreme of 400 runs: aspect ratio 0.012 (median of the others 0.33), angle subtended 0.21° (11.8°), radial share of the motion variance 99.99%. Its bound is the largest of the 400 (8.7° against a median 0.19°).
- **The failure itself is the optimiser's.** The returned solution has 3.7 times the cost of the truth: the data prefer the right answer. The 40 random starts missed the global minimum, which about 1.75% of starts reach. With 2000 starts there are about 450 distinct minima and the best is correct (largest direction error 0.8°).
- **Why the ambiguity flag did not fire:** it compares starts with the best one found. When nearly every start lands in its own minimum, a wrong best need not have a close rival among the 40.
- **50 starts:** the right minimum was found in 4 of 5 seeds, each time by a single start. Two comparable basins do not reliably appear; **lack of agreement** is the signature.

So the hypothesis holds: degenerate motion is the precondition. The mechanism is a missed global minimum, not a loss of identifiability.

### Detectors (no truth used; `results/wp3/detectors.json`, 2000 random-trajectory runs, K = 9)
4 silent failures and 8 integer failures that raised no flag.

| detector | silent caught | unflagged integer failures caught | false alarms |
|---|---|---|---|
| **residual whiteness ratio > 1.5** | 4/4 | 8/8 | 0 of 1965 |
| fewer than 2 of 40 starts agree with the best | 3/4 | 6/8 | 3.2% |
| estimated motion aspect ratio < 0.1 | 4/4 | 6/8 | 4.1% |
| bound computed from the estimate > 1° | 3/4 | 0/8 | 0.4% |

**Proposed detector: residual whiteness.** Fit each epoch with the final directions and take the ratio of residual power to half the power of its epoch-to-epoch differences. Noise gives about 1 (99.9th percentile 1.15); a wrong solution leaves residuals that follow the motion and change slowly (3.8 to 390 in the silent runs). It needs no noise level and no spectrum.
- It also fired in every run of the multipath and near-range cases (median ratio 15 to 860), and never with nominal or stress noise.
- Limits: the threshold 1.5 was chosen on these data (stage 2 is the check on new draws). An error that is constant over the record, or noise that is itself strongly correlated between epochs, would not be seen.
- **Integer failures are silent in hardware too.** "Success" here is judged against truth. Under multipath at −20 dB with the timing prior, every run had wrong integers and none was flagged.
- The detector is computed and reported but changes no decision. The ambiguity threshold is unchanged.
- A second line of defence for hand-carried motion: reject records whose estimated motion is nearly one-dimensional.

### FDMA (left as is, user's decision)
Cause: the solver corrects the receivers' clock offset with an independent degree-7 fit of each emitter's delay (8K numbers where the clock has 2). The resulting error is **3.0 × (K = 5) and 5.5 × (K = 9)** the bound at the 60° target, above the 2 × gate. Reopened only if slot timing proves unfixable; item above says it is fixable in simulation.

### Detectors frozen before stage 2
Both are in `cpsfm/solver.py`, use observables only, change no decision, and are **not to be re-tuned**. Both thresholds were chosen on the 2000-run development set, so stage 2 (new seed base 5000) is their held-out test.

| detector | when | rule |
|---|---|---|
| pre-screen | before solving | aspect ratio of the double differences < 0.05 |
| residual whiteness | after solving | ratio > 1.5 |
| ambiguity flag (existing) | after solving | unchanged |

Effective rank adds nothing to the aspect ratio in 2D (one is a monotone function of the other). The pre-screen sees the data, so it mixes the motion with the emitter layout.

**Development set** (not held out; `results/wp3/detectors_dev.json`). Failure = wrong integers, or worst-target error above 5 × the run's bound, flagged or not: 34 of 2000 runs (18 wrong integers flagged, 8 unflagged, 4 wrong directions flagged, 4 silent).

| detectors | failures caught | false alarms (1966 good runs) |
|---|---|---|
| ambiguity flag | 22 / 34 | 1 |
| pre-screen | 14 / 34 | 21 (1.1%) |
| residual whiteness | 34 / 34 | 0 |
| any of the three | 34 / 34 | 21 (1.1%) |

The pre-screen's value is that it needs no solve: it can reject a record while it can still be taken again. On these data it catches nothing that whiteness misses.

## Gate G1 definition for stage 2 (fixed before the run, approved by the user)
For K ≥ 5, no multipath, oscillator-inclusive bound:
1. error given success ≤ 2 × bound at the worst target;
2. success (integers right and not flagged) ≥ 99%;
3. silent-failure rate < 1%, reported either way.

**Silent failure:** a successful run whose RMS error exceeds **5 ×** that run's own bound at any target. Rates at 3 × and 10 × are reported too. The factor 5 was chosen after seeing the stage-1 random case (where runs at 2.5–3 × were ordinary tail), and before stage 2. The headline verdict is the rotary-arm, switched-transmitter, far-field case without multipath (`nominal_pluto`), K = 5 to 9; the same three conditions are also reported for every other case with K ≥ 5 and no multipath.

### Changes made after the first pass (no solver setting was tuned)
Replaced the oscillator model; made carrier, aperture scale and timing-box half-width configurable; added the raw-data bound and the far-field study. The only solver change exposes the carrier and the box half-width. The first-pass results are kept in `results/wp3/stage1_5050model.*`.

Third review round: the solver now uses measured burst arrival times and reports two diagnostics (residual ratio, number of agreeing starts) that change no decision.

Second review round: no solver change. Added the clock offset to the FDMA bound, conditional reporting, switch-timing offsets in the generator and the weighted-estimator calculation. Pipeline errors of all 83 cases are unchanged.

### Where gauge information is kept out of the solve (condition 3a)
- `cpsfm/solver.py` imports nothing from the generator or scorer. `solve()` receives only observables, a seed and prior settings.
- The target direction and emitter 2's side are used only in `cpsfm/score.py::gauge_map` and `score`.
- `tests/test_wp3.py::test_solver_cannot_see_gauge_or_truth` checks the imports, the signature and the observable keys.
- The solver does know which burst belongs to which emitter and uses emitter 1 as the phase reference (a label, not a direction).
- The tape prior is a scalar length taken from truth plus noise. It carries no direction.

### Assumptions shared by the generator and the solver or bound
1. Carrier frequency, preamble, bandwidth, FDMA offsets and slot timing are known exactly.
2. Both receivers capture the same transmitted burst. Coarse burst timestamps are exact to the sample.
3. Sample clock and carrier share one oscillator offset.
4. Oscillator model: one fitted spectrum for all three devices, independent, stationary, scaled as (fc/502 MHz)². The bounds use exactly the generator's spectrum, so they are optimistic about how well the noise is known. The solver does not use it.
5. The spectrum comes from one bench unit. Vibration, temperature and a moving platform are not modelled.
6. Receiver noise: white, equal SNR (20 dB) on every link whatever the range or direction.
7. Emitters and receivers are points: no antenna patterns, phase centres, coupling or polarisation.
8. Emitters are static. Receiver 1 is static at the origin; only receiver 2 moves.
9. Far field: the solver and bounds assume it; the generator uses exact ranges (10 km) so the headline cases match by construction.
10. Multipath exists only in the generator. Truth is line of sight.
11. FDMA channelisation is ideal. FDMA delay smoothing assumes smooth motion.
12. All non-3D cases are coplanar.
13. Motion changes by less than half a cycle of double-difference phase per epoch (needed for unwrapping).
14. Burst emission times are exactly nominal, except in the mismatch cases.
15. FDMA bound: the receivers' clock offset is exactly offset plus rate, and delay and phase errors of a burst are uncorrelated.
16. Near-field check: the generator and the near-field bound and truth-started fit share the exact-range model, receiver 1 static at the origin, and the per-epoch noise covariance (`score.noise_model`).
