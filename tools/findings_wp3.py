"""Appends the WP3 stage-1 section to results/FINDINGS.md; numbers are read from results/wp3/quick.json."""
import json, numpy as np
d = json.load(open("results/wp3/quick.json")); R = {(r["name"], r["K"]): r for r in d["cases"]}; base = d["config"]["base"]
i60 = lambda r: r["target_rel_deg"].index(60)
e = lambda n, K: R[n, K]["heldout_rms_deg"][i60(R[n, K])]
rng = lambda v, f="{:.2f}": f"{f.format(min(v))} to {f.format(max(v))}"
def ratios(name, key, Ks=range(5, 10)):
    return [max(np.array(R[name, K]["heldout_rms_deg"]) / np.array(R[name, K][key])) for K in Ks]
worst = max((r for r in d["cases"] if r["name"] in ("nominal_1e-9", "sector_120", "sector_180")), key=lambda r: max(r["heldout_rms_deg"]) if r["K"] >= 5 else 0)
j = int(np.argmax(worst["heldout_rms_deg"]))
h0 = 2 * base["white_fraction"] * base["adev_1s"]**2
L1k = 10 * np.log10(915e6**2 * h0 / 2 / 1e3**2)
slips = sum(r["slips_true"] for r in d["cases"]); flags = sum(r["slip_flags"] for r in d["cases"])
off = lambda n, Ks: [R[n, K]["timing_prior_minus_final_m"] for K in Ks]
open("results/FINDINGS.md", "a", encoding="utf-8").write(f"""
## WP3 stage 1 (reduced Monte Carlo, {d['config']['modes']['quick']['runs']} runs per case; gate G1 not yet run)

Table: `results/wp3/stage1.md`. Config `config/wp3.yaml`.

### C2b at pipeline level: not contradicted
- Headline (far field, rotary arm, switched transmitter, ADEV 1e-9, no multipath): K = 4 is flagged ambiguous in {R['nominal_1e-9',4]['ambiguous_fraction']*100:.0f}% of runs with {e('nominal_1e-9',4):.0f} deg error. K = 5 to 9 reach {min(R['nominal_1e-9',K]['integer_success'] for K in range(5,10))*100:.0f}% integer success with no ambiguity; error {rng([e('nominal_1e-9',K) for K in range(5,10)])} deg at the 60 deg target.

### Gate G1 preview: the answer depends on which bound is meant
- Largest error/bound over all targets, K = 5 to 9, nominal oscillator: **{rng(ratios('nominal_1e-9','crb_awgn_deg'),'{:.0f}')} times the receiver-noise-only bound (fails "within 2x")**, but {rng(ratios('nominal_1e-9','crb_full_deg'))} times the bound that includes the stated oscillator noise.
- ADEV 1e-10: {rng(ratios('better_ref_1e-10','crb_awgn_deg'))} and {rng(ratios('better_ref_1e-10','crb_full_deg'))} times.
- Receiver noise only: {rng(ratios('awgn_only','crb_awgn_deg'))} times.
- So oscillator wander between switched-transmitter slots, not receiver noise, sets the error at 1e-9. **The G1 wording needs your decision before stage 2.**
- **C3 as worded does not hold at 1e-9:** burst phase noise x CDOP under-predicts the error. It holds only when "phase noise" is the full noise covariance, oscillator included.

### Worst-case transfer (no multipath, nominal oscillator)
- Worst found: **{worst['heldout_rms_deg'][j]:.1f} deg** (references in {worst['case'].get('sector_deg', 360)} deg, K = {worst['K']}, target {worst['target_rel_deg'][j]} deg from emitter 1, CDOP {worst['cdop'][j]:.1f}).
- With references spread around the receivers, the worst target gives {rng([max(R['nominal_1e-9',K]['heldout_rms_deg']) for K in range(5,10)])} deg.

### Multipath (four first-order walls)
- Timing prior (search box +-0.3 m, my choice): integer success at -20 dB is at most {max(R['mp_20dB',K]['integer_success'] for K in range(5,10))*100:.1f}% and at -10 dB {max(R['mp_10dB',K]['integer_success'] for K in (5,7,9))*100:.1f}% (K = 5 to 9). At -35 dB it is 100% (K = 5, 7, 9).
- The timing estimate ends up {rng(off('mp_20dB_tape',(5,7,9)))} m from the solution at -20 dB, outside that box. A wider timing box was not tried, so part of this failure may be the box size.
- Tape prior (start separation, +-5 cm band, 1 cm tape error): 100% integer success at -20 dB (K = 5, 7, 9) and -10 dB (K = 5, 9). Error stays large: {rng([e('mp_20dB_tape',K) for K in (5,7,9)])} deg at -20 dB, {rng([e('mp_10dB_tape',K) for K in (5,9)])} deg at -10 dB.

### Other results
- **Lab range 3 to 15 m with the far-field solver fails:** K = 5 integer success {R['lab_range',5]['integer_success']*100:.0f}%; K = 9 error {e('lab_range',9):.0f} deg. No near-field solver was built.
- **Linear stage and radial motion fail** at K = 5 and 9 (all runs ambiguous), as WP2 predicts for integer-free solving.
- Smooth random walk: K = 5 meets the criteria; K = 9 does not (integer success {R['traj_random',9]['integer_success']*100:.1f}%).
- FDMA: {rng([e('fdma',K) for K in (5,9)])} deg. With carrier spacing set to zero (diagnostic) it falls to {rng([e('diag_fdma_zero_spacing',K) for K in (5,9)])} deg, on the bound, so the excess is the delay-based carrier-offset correction.
- 50-epoch independent windows are worse than the full record (K = 5: {e('window_50',5):.1f} against {e('nominal_1e-9',5):.1f} deg).
- 3D, K = 9: smoke test only (one layout).
- Cycle slips: {slips} true slips and {flags} flags over all {len(d['cases'])} cases. The detector is tested only on an injected slip, and cannot see steps close to 2 pi.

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
5. White fraction at 1 s = {base['white_fraction']} (my assumption). It implies L(1 kHz) of about {L1k:.0f} dBc/Hz at 915 MHz, which should be checked against a datasheet; it largely sets the headline error.
6. Receiver noise: white, equal SNR ({base['snr_db']} dB) on every link whatever the range or direction.
7. Emitters and receivers are points: no antenna patterns, phase centres, coupling or polarisation.
8. Emitters are static. Receiver 1 is static at the origin; only receiver 2 moves.
9. Far field: the solver and bound assume it; the generator uses exact ranges (100 km... see note) so the headline cases match by construction.
10. Multipath exists only in the generator. Truth is line of sight.
11. FDMA channelisation is ideal (no interference between emitters). FDMA delay smoothing assumes smooth motion.
12. Both are 2D coplanar in all non-3D cases.
13. Motion changes by less than half a cycle of double-difference phase per epoch (needed for unwrapping).
""".replace("(100 km... see note)", f"({base['range_m']/1000:g} km)"))
