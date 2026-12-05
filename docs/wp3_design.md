# WP3 design: batched stage-B pipeline, estimator, solver and gauge handling

Status: **superseded in part by the stage-1 build** (see `results/FINDINGS.md`). Changes: slot drift is corrected from a repeated reference burst (not 3.1); double differences, not single differences, are unwrapped (not 3.3); no near-field tier 2; windows are independent; the nominal oscillator is ADEV 1e-9. The text below is the original design.

Original status: design only. Numbers quoted come from runs already in `results/` and are labelled as such. Everything else is a plan.

## 1. Shapes and data flow

Batch axes: `R` Monte Carlo runs, `I` receivers (2 for the headline case, up to 4), `K` emitters plus 1 held-out target, `N` epochs. Raw IQ exists only inside one chunk and is discarded after estimation.

| # | Stage | Output shape | Device | Precision |
|---|---|---|---|---|
| 1 | Scenario: trajectories, emitter positions, oscillator parameters | `(R,I,N,D)`, `(R,K+1,D)` | CPU | f64 |
| 2 | Truth at each burst instant: carrier phase, delay, CFO, sample-clock offset | `(R,I,K+1,N)` | GPU | f64 |
| 3 | IQ synthesis, channel, AWGN (chunked over flattened bursts) | `(chunk, 2048)` | GPU | c64 |
| 4 | Stage-A estimator (`stage_a.estimate`, already loop-free) | φ̂, τ̂, f̂: `(R,I,K+1,N)` | GPU | f32 |
| 5 | Observables: single difference, drift/timing correction, unwrap, cycle-slip check | `(R,K+1,N)` | GPU | f64 |
| 6 | Geometry solve (variable projection + LM, §3) | Û `(R,K,D)`, b̂ₙ | GPU | f64 |
| 7 | Starting-baseline search (`ambig` grid, batched) | b̂₀ `(R,D)` | GPU | f64 |
| 8 | Integers, held-out prediction, metrics | per run | GPU | f64 |
| 9 | CRB/CDOP for the same geometry (reduced Fisher, §5) | per run | CPU threads | f64 |

**Device choices come from measurements already made in this session:**
- **Stage A on GPU:** 10⁵ bursts take 0.46 s in float32 (`results/step0/full.json`).
- **Batched LM on GPU:** 1,000 starts took 1.29 s on GPU against 4.56 s on CPU.
- **Many small SVDs or solves on CPU threads:** 4,000 3D K = 14 cases took 0.03 s on 16 CPU threads against 21 s on GPU.

A `device_for(task)` table in the config records these choices, and a micro-benchmark script re-measures them.

**Precision:**
- Absolute carrier phase (2π·f·t ≈ 10⁹ rad) is reduced modulo 2π in float64, relative to each burst centre, before being cast to complex64 for IQ.
- The estimator stays in float32, which step 0 showed costs nothing measurable.
- Everything from stage 5 onward is float64.

**Memory:**
- Only stage-4 outputs persist: `R·I·(K+1)·N·3` values.
- Chunk size comes from `backend.chunks` at about 100 bytes per IQ sample (complex64 plus temporaries).

## 2. Signal model (stages 2–3)

- **Oscillators (per device):**
  - Fractional frequency offset ε uniform in ±25 ppm. CFO = (ε_tx − ε_rx)·f_c.
  - The sample clock is scaled by the same ε.
  - Phase noise: white FM (h₀) plus random-walk FM (h₋₂), via σ_y²(τ) = h₀/(2τ) + (2π²/3)·h₋₂·τ. Configured so σ_y(1 s) is between 1e-10 and 1e-9, with the h₀/h₋₂ split as a stated config assumption.
  - Phase noise is generated in float64 at burst instants. Within a burst only the linear (CFO) term is applied.
  - **Check before use:** the in-burst phase-noise variance must be below 1% of the burst CRB variance. If not, synthesise it per sample.
- **Sample-clock drift within a burst:** 25 ppm over 2,048 samples is 0.05 sample, about 1.3 ns at 40 MS/s. That is far above the 62 ps delay CRB at 20 MHz and 20 dB (WP1). Model it as a per-repeat delay ramp. By symmetry it should average out at the burst centre. **Test:** delay bias with drift on equals off, within Monte Carlo error.
- **Channel:** two-ray/image source per (receiver, emitter, epoch) as a per-burst H(f) (as in `stage_a.bursts`), plus a near-field option with exact ranges |p_k − r_i[n]|.

## 3. Estimator and solver

### 3.1 TDMA (lab plan: one transmitter switched across antennas)
- Slot k of epoch n is at t_{n,k} = t_n + kΔ. Both receivers sample the same burst, so transmitter phase ψ cancels in the single difference, apart from differential propagation delay × CFO (modelled).
- **The problem:** the receiver phase difference θ is sampled at different times for each emitter, so it does not cancel across emitters.
- **The fix:** correct to t_n using the measured relative CFO, Δf̂ₙ = mean over k of (f̂_{1,k,n} − f̂_{2,k,n}). The transmitter CFO cancels. Correction: θ(t_{n,k}) ≈ θ(t_n) + 2π·Δf̂ₙ·kΔ.
- **Residual:** CFO error × kΔ, plus oscillator wander over kΔ. Reported, not assumed small.
- **Design decision: do not make the drift a free per-epoch unknown.** That would add a column (slot index k) to V = [1 U], and the identifiability count would rise (the proof's count assumes V = [1 U]). If the residual is too large, randomise slot order each epoch so slot time is no longer tied to emitter, rather than adding the unknown.

### 3.2 FDMA alternative
- Emitter k is at f_k, so the single difference gains 2π·f_k·δₙ, where δₙ is the receivers' relative time offset.
- Correct it with δ̂ₙ from the single-difference delay estimates. Residual phase standard deviation ≈ 2π·|f_k − f_l|·σ_δ.
- Free δ is rejected for the same counting reason as above.
- Per-emitter wavenumbers κ_k are modelled exactly in the solver (row scaling of U). The proof assumes a common κ, so this is flagged as not covered.

### 3.3 Unwrapping and cycle slips (stage 5)
- **Prediction:** unwrap each emitter's single difference along n against a constant-velocity prediction from the previous solve. This requires |Δφ| < π per epoch, which bounds speed: |Δr| < λ/2 per epoch, a scenario constraint that will be checked.
- **Detection:**
  - (a) Innovation test on the wrapped prediction error.
  - (b) Post-fit test: after the solve, each epoch has K − D − 1 redundant equations. A 2π jump on one emitter appears as an outlier. Repair it by trying ±1 cycle per flagged emitter and keeping the lowest residual.
- **Metrics:** slips injected, detected, missed and falsely flagged.

### 3.4 Geometry solve (stage 6), integer-free
- Data are phase changes yₙ − y₀ = (aₙ − a₀)ᵀ vₖ.
- **Variable projection:** θₙ and bₙ are eliminated in closed form, so LM searches only over Û.
- **Compression (key efficiency point):** the cost Σₙ ‖P⊥(U)·Δyₙ‖² = tr(P⊥(U)·G), where G = Σₙ Δyₙ Δyₙᵀ is K×K. Cost per LM iteration therefore does not depend on N, and a full record compresses to one K×K matrix per run (already used in `cpsfm/uniq.py`).
- **Weighting:** per-emitter weights (SNR) are whitened rows of G. Correlated oscillator noise across epochs does not affect this, since θₙ is free each epoch.
- **Initialisation:** for the first solve, M random starts per run with the lowest cost kept. Later solves are warm-started.
- **Multiple-solution check:** if converged starts disagree (Gram distance > tolerance), the run is flagged **not identifiable** instead of returning a confident wrong answer. K = 4 should end here.
- **Sliding windows** are only for streaming and near-field updates. Directions are static, so every window shares one U. Windows are tied together by Procrustes alignment on the shared Û (gauge continuity, §4).
- **Near field (lab scale, 3–15 m):**
  - Tier 1: the far-field solver, run on near-field data, measures the curvature error.
  - Tier 2: refinement over emitter positions p_k and both receiver tracks, with a Euclidean gauge (translation, rotation and reflection).
  - Tier 2 has **no proof**. Its identifiability is checked first with the cheap Fisher-rank machinery from WP2 before any solver is built.

### 3.5 Starting baseline, integers, target (stages 7–8)
- **Starting baseline b₀:** separable grid search (`cpsfm/ambig.py`) inside the prior.
- **The prior:** either from timing (LS of c·τ̂ single differences against Û, giving b₀ with σ ≈ c·σ_τ) or a tape measurement. Both are reported.
- **Integers:** N_kl = round((DD_meas − κ(u_k − u_l)·b̂₀)/2π).
- **Target:** predict the double difference κ(u_t − u_1)·b̂ₙ + 2πN, then score it against the truth.

## 4. Gauge handling

- **What is undetermined:** the solution is unique only up to O(D): rotation (1 parameter in 2D, 3 in 3D) plus a reflection. Every scored quantity must either be gauge-invariant or have its gauge fixed by stated external information.
- **During estimation:** no gauge is fixed. LM steps are projected onto each u_k's tangent space, and damping absorbs the rotation null direction (as in `uniq.solve`). This avoids singular normal equations and treats all emitters symmetrically.
- **Scoring held-out transfer (the C3 quantity):**
  - The anchor is emitter 1's direction plus the target's known direction relative to it, matching the fim5 convention.
  - In 3D the frame also needs the plane of (u₁, u₂), i.e. the azimuth of u₂ about u₁.
  - **Reflection needs one extra bit of external information:** the handedness (in 2D, whether emitter 2 is counter-clockwise of emitter 1; in 3D, the sign of det[u₁ u₂ u₃]).
  - The target direction in the estimated frame is built from (û₁, û₂, handedness) and the known relative angles. Truth never enters the prediction.
  - This information goes in the trust table as an input, not a result.
- **Direction error (diagnostic only):** orthogonal Procrustes of Û onto truth, reflection allowed. Never used for the prediction metrics.
- **CRB for the same geometry:** gauge parameters are removed from the Fisher matrix (u₁ fixed, plus the u₂ azimuth in 3D), the same convention as `fisher.transfer_sd`. Then CDOP = √(gᵀF⁻¹g)/σ for that gauge and target.
- **Reduced Fisher:** per-epoch nuisances are eliminated by Schur complement, as in `identify.singular_values`, leaving a K(D−1) matrix per run. These are many small matrices, so they run on CPU threads.
- **What this CRB covers:** AWGN only. Oscillator wander is absorbed by the free θₙ, so drift residual, multipath and near-field error all show up as excess over the CRB. That excess is the quantity gate G1 reports.

## 5. Tests before any experiment

1. **Noise-free far field** (K = 5 in 2D, K = 9 in 3D): recovers the truth after gauge alignment to 1e-9 rad. Held-out error is 0.
2. **K = 4:** the solver returns the "not identifiable" flag in ≥99% of runs and never a confident wrong answer.
3. **AWGN only, no multipath:** held-out error equals the CRB within Monte Carlo error. This is a precursor to gate G1.
4. **TDMA with zero phase noise and exact CFO** equals simultaneous emission.
5. **Sample-clock drift** on and off gives the same delay bias within Monte Carlo error.
6. **Injected cycle slips:** all detected at 20 dB, and the false-flag rate is reported.
7. **CPU and GPU agree statistically.** Random streams differ between backends, so exact equality is not expected.

## 6. Open questions to decide before building

- **Slot spacing Δ and epoch rate** for the lab plan: these set the TDMA residual and the speed limit for unwrapping.
- **h₀/h₋₂ split of the phase-noise model:** stated as an assumption.
- **Whether the handedness bit and target's relative direction are acceptable** as known inputs in the headline case.
- **Near-field tier 2 identifiability:** to be checked numerically first.
