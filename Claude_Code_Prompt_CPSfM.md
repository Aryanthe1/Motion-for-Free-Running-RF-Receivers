# Claude Code prompt: GPU simulation programme for V4 (carrier-phase structure from motion)

Paste everything below the line into Claude Code, run from an empty project folder that also contains the unzipped `sim_v4.zip` (the starting scripts). Fill in the two lines under "My machine" first.

---

## My machine

- Laptop: <CPU, RAM, GPU model and VRAM, OS — e.g. "Ryzen 7, 16 GB, RTX 4060 8 GB, Windows 11">
- Installed already: <e.g. "Python 3.11, Vivado 2024.x" or "nothing">

## Who you are working for and why

I'm an ECE student building a research proposal called **V4: carrier-phase structure from motion for free-running RF receivers**. I have no SDR hardware. Your job is to run every simulation the proposal needs on this laptop, using the GPU where it helps, so that the evidence is as strong as it can be without hardware. You also need to leave a ready-to-run hardware kit for a short SDR loan later.

Treat this as research, not a demo. A result that breaks one of my claims is more valuable than a result that flatters it. Report it plainly.

## The idea, in enough detail to build it

- 2 to 4 receivers move separately. Each has its own free-running oscillator: unknown carrier offset (up to ±25 ppm, Pluto-class TCXO), phase noise, and a sample-clock offset.
- K emitters transmit known preambles. In the lab plan, one transmitter is switched across antennas in time slots. Emitter positions are unknown, and so is the receivers' motion (no encoder, no IMU in the headline case).
- Phase model, emitter k at receiver i, epoch n:
  φ_ik[n] = ψ_k[n] − θ_i[n] − (2π/λ)·r_ik[n] + 2π·N_ik + noise
- Differencing across receivers removes ψ_k; differencing across emitters removes θ_i. In the far field:
  DD_kl[n] = (2π/λ)·(u_k − u_l)·b[n] + 2π·N_kl
  where b[n] is the baseline and u_k the unit direction to emitter k.
- **Claims to test:**
  - C1: one emitter can never transfer coherence.
  - C2a: known motion needs ≥3 emitters (2D).
  - C2b (headline): unknown motion with zero known emitters needs ≥5 in 2D. In 3D it needs ≥9, over ≥3 elevation bands, with non-coplanar motion. Radial-only motion fails at any count.
  - C3: held-out transfer error ≈ phase noise × CDOP, with CDOP = sqrt(gᵀ(JᵀJ)⁻¹g).
- **Proof sketch (local, done; global sketched):** y_k[n] = a_n·v_k with a_n = (θ[n], κ·b[n]) and v_k = (1, u_k). Any alternative fit is (Mᵀa_n)·(M⁻¹v_k). The fixed leading 1 forces u′_k = c + B·u_k. Unit norm then puts every u_k on the conic ‖c + B·u‖ = 1, which has 5 parameters once rotation is removed. Five points on a circle fix a unique conic, so K ≥ 5. In local form, δu_k = q + P·u_k is invisible iff u_kᵀP·u_k + qᵀu_k = 0 for every k: 5 unknowns in 2D, 9 in 3D.
- **Stage A findings (already in sim_v4):**
  - The burst estimator meets the Cramér–Rao bound to about 2% at ≥10 dB SNR.
  - Integer fixing from wideband timing collapses under weak multipath: one reflection 35 dB down gives 83% correct at 915 MHz with 20 MHz bandwidth.
  - Mild multipath leaves about 13° of double-difference phase error, roughly 10× the bound.
  - Replacement: solve the geometry from phase *changes* (integer-free; still needs K ≥ 5), then resolve the starting baseline with a 2D search inside a coarse prior. With 9 emitters, 13° errors and a ±1 m prior, that gives 98% correct.
- **Existing scripts** (in sim_v4/):
  - fim2–fim6.py: Fisher-information bounds and the proof checks.
  - sigsim.py: stage-A burst simulator and estimator.
  - e1_sim.py and e1_mpsweep.py: simulated E1.
  - ambig_search.py: the starting-baseline search.
  - *.json: their outputs.

## Ground rules (non-negotiable)

1. **No invented numbers.** Every number in any report must come from code in this repo, with the seed and config that produced it. If something is not run, say "not run".
2. **Simulation is labelled as simulation** everywhere: figures, tables, report text. Never write "measured", "demonstrated" or "validated in hardware".
3. **Regression first.** Before changing anything, reproduce the key existing numbers within tolerance and lock them in as pytest tests:
   - fim5: known motion with K=3 ≈ 0.20°; unknown motion K=4 not identifiable, K=5 ≈ 1.25°.
   - fim6 null-space dimensions.
   - sigsim: estimator within 5% of the bound at 10 and 20 dB.
   - ambig_search: K=9, 13°, ±1 m ≈ 98%.
4. **Contradictions get reported.** If a result contradicts a claim, stop that work package, write a short note in `results/FINDINGS.md`, and continue with the next package. Do not tune parameters until a claim passes.
5. **Ask me** before installing anything system-wide (CUDA, drivers, WSL), and before any run you estimate at over 2 hours.
6. **Reproducibility.** One `config/*.yaml` per experiment, fixed seeds, `make quick` (minutes) and `make full` (paper-grade Monte Carlo) targets, and results as JSON + PNG/SVG under `results/<experiment>/`.

## Step 0: environment and GPU backend

- Detect the hardware and pick a backend, in this order:
  - NVIDIA + CUDA → PyTorch (CUDA) or CuPy.
  - Apple Silicon → PyTorch MPS. MPS lacks float64, so geometry solves stay on CPU float64.
  - Otherwise → NumPy, and tell me the GPU work will run on CPU.
- On Windows with NVIDIA, propose WSL2 and ask before installing.
- Write `backend.py` exposing `xp`: array module, FFT, random, and batched linalg. All simulators must use it, so the same code runs on CPU for tests and on GPU for full runs.
- **Precision policy:**
  - complex64/float32 for IQ generation, FFTs and estimators.
  - float64 for phase bookkeeping at the carrier, Fisher matrices and geometry solves. Laptop GPUs are slow at FP64, so measure both and choose.
  - Document the choice and show that float32 does not change any reported number beyond its Monte Carlo error.
- **Memory:** auto-chunk batches to fit the VRAM reported at startup.
- **Benchmark:** report wall time CPU vs GPU for stage A at 10⁵ bursts.
- Remove every Python loop over bursts; the current `estimate()` loops over rows. Use closed-form weighted least squares on the batch.

## Work packages, in order

### WP1: Port and regression-test the existing code

- Move the existing scripts into a package (`cpsfm/`) on the `xp` backend.
- Add the pytest regression tests from rule 3.
- **Gate:** all tests pass on CPU and on GPU.

### WP2: Identifiability at scale and the global proof

1. **GPU Monte Carlo of Fisher-matrix rank** over ≥10⁵ random geometries per case. Cases:
   - 2D with K = 3–10.
   - 3D with K = 6–12.
   - Degenerate families: one/two/three elevation bands, coplanar motion, radial-only motion, emitters clustered in a sector, near-antipodal pairs.

   Report the fraction identifiable and the distribution of the smallest singular value. Use rank tolerances relative to the largest singular value, and show the result is stable across tolerances of 1e-8 to 1e-11.
2. **Global uniqueness evidence.** For K = 4, 5, 6, 9 (2D and 3D), run batched multi-start nonlinear least squares (≥200 random starts per geometry, Levenberg–Marquardt on GPU) on noise-free data. Count distinct solutions modulo rotation and reflection. Prediction: K=4 has a continuum; K≥5 is unique modulo the gauge.
3. **Write the proof** as `docs/proof.md` (LaTeX math): the local theorem, the global argument assuming rank-3 data (state exactly where oscillator wander supplies rank 3), the 3D corollary, and every degenerate case.
   - Use SymPy to check the algebra: the conic/quadric parameter counts, that the circle is the only conic through 5 circle points, and the trig-polynomial root bound.
   - Flag any step you cannot make rigorous.
4. **Gate:** numerics agree with every prediction, or a contradiction is written up.

### WP3: Stage B end-to-end simulator (the core of this programme)

Build a batched, GPU-resident pipeline that runs raw IQ all the way to the final score:

1. **Scenario.** 2D first, then 3D.
   - Receivers on trajectories: rotary arm, linear stage, smooth random walk, and a radial-only control.
   - Emitters at chosen directions and ranges; include lab-scale ranges of 3–15 m so near-field curvature error appears, not just far field.
   - One held-out target emitter.
2. **Oscillators.**
   - Carrier offset uniform in ±25 ppm per device.
   - Phase noise from a stated model: random-walk FM plus white FM, parameterised to an Allan deviation of 1e-10 to 1e-9 at 1 s.
   - Sample-clock offset tied to the same ppm.
3. **Emitters.**
   - (a) A single switched transmitter in TDMA slots (the lab plan). Its drift between slots must be modelled and handled by carrier-offset interpolation.
   - (b) FDMA alternative: separate carriers transmitting simultaneously, with the 2π(f_k − f_l)·δ_ij residual modelled.
   - Compare (a) and (b).
4. **Channel.** Two-ray/image-source room model first (WP4 swaps in ray tracing), with AWGN at a stated in-band SNR.
5. **Estimator.** The stage-A estimator, vectorised, plus cycle-slip detection across epochs.
6. **Solver.**
   - Integer-free geometry from unwrapped phase changes: batched Gauss-Newton/LM over a sliding window, gauge fixed by one direction for scoring only.
   - Then the starting-baseline search with a coarse prior from timing or tape.
   - Then integers, then held-out target prediction.
7. **Metrics, per Monte Carlo run:** held-out phase error, integer success, cycle slips, and the CRB/CDOP prediction for the same geometry.
8. **Headline experiment (simulated E3):** encoder hidden, K = 3…9. The full pipeline must show K = 4 failing and K = 5 succeeding. Also report the practical K for 99% integer success under multipath.
9. **Gate G1:** with no multipath, held-out error is within 2× the CRB for K ≥ 5. Report how far above it multipath pushes the error.

### WP4: Physically based multipath (GPU ray tracing)

- Use NVIDIA Sionna RT. Check its current docs and version before installing; it may be a separate `sionna-rt` package with CPU (LLVM) and CUDA variants, and you should pin what you use.
- Build a lab-sized scene (about 8 × 6 × 3 m) with concrete walls, a floor, metal benches and a window. Compute channel impulse responses for every emitter–receiver pair along the WP3 trajectories at 433 and 915 MHz, and feed them into WP3.
- **Sweeps:**
  - Absorber panels on and off (material change).
  - Antenna height.
  - 433 vs 915 MHz.
  - Emitter placement.
  - K.
- **Outputs:** the coherence floor in degrees, integer success, and which mitigation buys the most.
- Compare with the two-ray model and report whether stage A's 13° figure was optimistic or pessimistic.
- If Sionna cannot run on this machine, say so, and fall back to an image-source model of order ≥3 written on `xp`.

### WP5: Lowering the unknown-motion floor

- Stage A left an open question: unknown-motion error barely improves with larger motion, because the baseline is re-solved every epoch.
- Add a smoothness prior: constant-velocity or constant-acceleration process model with an RTS smoother, tuned without looking at test data.
- Report the gain against the per-epoch solution and against the known-motion bound. Check that the prior does not break the 4-fail/5-succeed threshold. A prior adds information, so state honestly if it changes the count.

### WP6: 3D swarm scenario

- 3 to 4 drones with deliberate vertical relative motion; emitters on the ground and on masts at several elevations.
- Run the full pipeline: level formation flight should fail, vertical motion should succeed, and 9 emitters over ≥3 elevations should work.
- Moving emitters stay out of scope; note them as future work.

### WP7: Bit-true fixed-point model of the FPGA observable core

- Model the AD9363-style 12-bit ADC, NCO/DDC, CIC + compensating FIR, the preamble correlator, and phase/delay extraction (CORDIC for phase), all in fixed point.
- Choose word lengths so phase and delay degradation stays under 5% of the floating-point estimator's error.
- Export golden test vectors (input IQ → expected outputs) for WP8.
- This model is the UVM reference.

### WP8: RTL with UVM-style verification (CPU; no GPU needed)

1. **RTL.** SystemVerilog for the observable core: DDC, CIC, FIR, correlator, CORDIC phase, delay interpolation, timestamp tagging, packetiser.
2. **Testbench.** Verilator + cocotb + pyuvm (open source), driven by the WP7 vectors.
   - Scoreboard against the golden model.
   - Functional coverage of phase wrap at ±π, slot boundaries, low-SNR corners and counter rollover.
   - Constrained-random stimulus.
3. **Vivado.** If Vivado is installed, also run its simulator with a UVM testbench and report resource estimates for a Zynq-7010.
4. **Gate:** bit-exact match to golden vectors, plus a coverage report.

### WP9: Hardware-ready kit (so a one-week SDR loan is enough)

- pyadi-iio scripts for ADALM-Pluto-class radios:
  - Transmit the preamble with slot switching.
  - Capture synchronised-in-software bursts on 2 receivers.
  - Log encoder or tape positions.
  - Replay captures through the WP3 pipeline unchanged.
- A one-page bench procedure for E1, E2 and E3 with pass/fail criteria.
- Test the scripts against a simulated-device mock so they run the moment hardware appears.

### WP10: Report and scorecard

- Generate `results/REPORT.md` from the JSON outputs. Every number links to its config and seed.
- Each claim (C1, C2a, C2b-2D, C2b-3D, C3) gets one of: proven / supported in simulation / contradicted / not run, with its evidence.
- Include:
  - The figure list.
  - A trust table (what each number is and is not).
  - A list of every assumption in the channel, oscillator and motion models.
- End with an honest rating out of 5 against this rubric:
  - **4.0:** proof written, plus WP3 meeting gate G1, plus WP8 bit-exact.
  - **4.25:** that, plus WP4 showing a workable floor in a ray-traced lab with a concrete mitigation.
  - **4.5:** requires the WP9 kit run on real radios. Do not award it from simulation.

## How to work

- Start by reading sim_v4/ and printing a plan with time estimates per WP for this machine. Then do WP1 and stop to show me the regression results.
- After that, continue WP by WP. After each one, give me a five-line summary (what ran, headline numbers, gate passed or failed, surprises, next step) and update FINDINGS.md.
- Keep a task list. Commit to git after each WP with a clear message.
- Prefer small, verified steps over big rewrites. If a run is slow, profile it before buying more Monte Carlo.
