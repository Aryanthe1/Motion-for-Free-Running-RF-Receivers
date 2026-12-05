# Tasks

## Done
- [x] Step 0: backend, hardware detection, float32/float64 test, CPU vs GPU stage-A benchmark, `docs/precision.md`
- [x] WP1: package port and regression tests (passed on CPU and GPU)
- [x] WP2: rank Monte Carlo, multi-start uniqueness, proof and SymPy checks, FINDINGS
- [x] Plan for WP3 to WP10 (`docs/plan.md`), README
- [x] WP3 design (`docs/wp3_design.md`)

## Open
- [ ] WP2 singular-value histograms: code stores binned counts; they appear at the next full WP2 run
- [x] Project repository: this one (Motion-for-Free-Running-RF-Receivers)
- [x] Rank step stays on CPU; measured and written into `docs/precision.md`
- [x] WP3 decisions (timing, oscillator model, gauge inputs)
- [x] WP3 stage 1: build and reduced sweep (`results/wp3/stage1.md`)
- [x] G1 bound chosen (oscillator-inclusive, after stage 1); bound independence checked; bound fixes documented
- [x] Oscillator model refitted to the published Pluto L(f); stage-1 sweep rerun
- [x] Far-field study (near-field identifiability count, Fraunhofer, lab configurations); limitation in FINDINGS
- [x] Timing-prior box sweep
- [x] Conditional / success / all-runs reporting; stage-1 table re-reported
- [x] Model-mismatch tests; FDMA bound with clock offset; 502 MHz scaling stated as a band
- [x] Near-field bounded check: conditioning, count robustness, lab bound with truth-started fit (`results/wp3/nearfield.json`)
- [x] C2b wording in `docs/proof.md` and FINDINGS, with the constrained-oscillator rank check
- [ ] Near-field solver (awaiting authorisation)
- [x] Silent failure: cause found, detector proposed (shadow mode)
- [x] Slot timing corrected with measured arrival times; switch and capture requirements in the plan
- [x] Detector thresholds frozen (pre-screen and residual whiteness)
- [x] Pluto capture at 40 MS/s checked in documentation (Maia SDR on paper; 4 MHz fallback)
- [ ] Capture tried on hardware
- [ ] WP3 stage 2 (deferred, not run): G1 not yet evaluated. 1000-run memory and time test done (`results/wp3/mid.json`); `python run.py wp3 full`, then `tools/nearfield_check.py full` and `tools/summarise_stage2.py full` (summariser not yet tried)
- [x] Hardware plan: near field (decided)
- [ ] WP4 to WP10 (not started)
