"""python run.py {step0|wp1|wp2|all|wp3} {quick|mid|full}. mid is the 1000-run memory and timing test. "all" excludes wp3 (full run needs authorisation). GPU only unless CPSFM_DEVICE is set."""
import os, sys, json, time, platform
os.environ.setdefault("CPSFM_DEVICE", "gpu")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # we thread over chunks instead
import numpy as np, yaml, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import backend as B
from cpsfm import fisher, stage_a as sa, ambig, identify, uniq

def save(exp, mode, cfg, data, fig=None):
    d = f"results/{exp}"; os.makedirs(d, exist_ok=True)
    json.dump({"SIMULATION": True, "mode": mode, "device": B.DEVICE, "config": cfg, **data},
              open(f"{d}/{mode}.json", "w"), indent=1)
    if fig:
        fig.suptitle(f"SIMULATION: {exp} ({mode})"); fig.tight_layout(); fig.savefig(f"{d}/{mode}.png", dpi=130); plt.close(fig)

def host_peak_MB():
    """Peak working set of this process so far (Windows); None elsewhere."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    class C(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in
                    ("PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "e", "f")]
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = wintypes.HANDLE
    c = C(); c.cb = ctypes.sizeof(C)
    ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.PeakWorkingSetSize / 2**20

def measured(fn):
    """Run one case from an empty GPU pool; the pool's size afterwards is its high-water mark."""
    if B.GPU:
        B.xp.get_default_memory_pool().free_all_blocks(); B.xp.fft.config.get_plan_cache().clear()
    r = fn()
    r["gpu_pool_MB"] = B.xp.get_default_memory_pool().total_bytes() / 2**20 if B.GPU else None
    r["host_peak_MB"] = host_peak_MB()
    return r

def step0(mode, cfg):
    c = cfg[mode]; bw, snr, seed = cfg["bw_MHz"] * 1e6, cfg["snr_db"], cfg["seed"]
    free, tot = B.xp.cuda.runtime.memGetInfo()
    hw = {"gpu": B.xp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "vram_total_GB": tot / 2**30,
          "vram_free_GB": free / 2**30, "cupy": B.xp.__version__, "python": platform.python_version()}
    sa.errors(bw, 1000, snr, None, seed)                      # warm-up (kernel compile, FFT plans)
    wall = {}
    for name, dbl in [("float32", False), ("float64", True)]:
        sa.errors(bw, 1000, snr, None, seed, double=dbl)
        t = time.perf_counter(); sa.errors(bw, c["bursts"], snr, None, seed, double=dbl); B.sync()
        wall[name] = time.perf_counter() - t
    # paired precision test: identical IQ, estimator in complex128 vs complex64
    prec = []
    for mpn in ["none", "mild", "strong"]:
        S, occ = sa.make_preamble(bw, seed); g = B.rng(seed); e = {"c128": [], "c64": []}
        M = c["precision_bursts"]
        for m in [4000] * (M // 4000):
            r, tr = sa.bursts(S, occ, m, g, snr, sa.MP[mpn], double=True)
            for k, x in [("c128", r), ("c64", r.astype(B.xp.complex64))]:
                ph, tau, _ = sa.estimate(x, S, occ)
                e[k].append(np.stack([B.asnumpy(B.xp.angle(B.xp.exp(1j * (ph - tr["phi_c"])))), B.asnumpy(tau - tr["tau"])]))
        a, b = (np.concatenate(e[k], 1) for k in ("c128", "c64"))
        for i, q in enumerate(["phase_sd", "delay_sd"]):
            s0, s1 = a[i].std(), b[i].std()
            kurt = np.mean((a[i] - a[i].mean())**4) / s0**4
            se = s0 * np.sqrt((kurt - 1) / (4 * M))           # standard error of a std, any distribution
            prec.append({"multipath": mpn, "quantity": q, "c128": s0, "c64": s1, "abs_diff": abs(s1 - s0),
                         "mc_std_error": se, "diff_over_se": abs(s1 - s0) / se})
    fig, ax = plt.subplots(figsize=(4, 3)); ax.bar(list(wall), list(wall.values())); ax.set_ylabel(f"s per {c['bursts']} bursts (GPU)")
    save("step0", mode, cfg, {"hardware": hw, "stage_a_wall_s": wall, "precision": prec}, fig)
    print(hw); print("wall s", wall); print("max |c64-c128| / MC std error:", max(p["diff_over_se"] for p in prec))

def wp1(mode, cfg):
    c = cfg[mode]; seed = cfg["seed"]
    f5 = fisher.fim5_tables(); f6 = fisher.fim6_cases(); amb = ambig.table()
    crb = []
    for bw in [2e6, 5e6, 10e6, 20e6]:
        for snr in [0, 10, 20]:
            eph, eta, occ = sa.errors(bw, c["crb_bursts"], snr, None, seed)
            cp, ct = sa.crb(occ, snr)
            crb.append({"B_MHz": bw / 1e6, "snr_db": snr, "phase_over_crb": eph.std() / cp, "delay_over_crb": eta.std() / ct})
    e1 = [{"multipath": n, **sa.e1_row(bw, mp, c["e1_trials"], sa.seed_of("e1", n, bw))}
          for n, mp in sa.MP.items() for bw in [2e6, 5e6, 10e6, 20e6]]
    sweep = [{"reflection_db": db, **sa.e1_row(bw, (1, (db, db), (3e-9, 30e-9)), c["sweep_trials"], sa.seed_of("sw", bw, db))}
             for bw in [10e6, 20e6] for db in [-35, -30, -25, -20, -15]]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for k, a in zip(["phase_over_crb", "delay_over_crb"], ax):
        for snr in [0, 10, 20]:
            a.plot([2, 5, 10, 20], [r[k] for r in crb if r["snr_db"] == snr], "o-", label=f"{snr} dB")
        a.set(title=k, xlabel="bandwidth (MHz)"); a.legend()
    save("wp1", mode, cfg, {"fim5": f5, "fim6_nulldim": f6, "ambig": amb, "crb": crb, "e1": e1, "e1_mpsweep": sweep}, fig)
    print("fim5 K3 known / K4, K5 unknown:", f5["grid"][9]["sd_deg"], f5["grid"][17]["sd_deg"], f5["grid"][18]["sd_deg"])
    print("worst |ratio-1| to CRB at 10,20 dB:", max(abs(r[k] - 1) for r in crb if r["snr_db"] >= 10 for k in ("phase_over_crb", "delay_over_crb")))
    print("ambig K9 13deg 1m:", amb[-1]["K9"])
    old = {(r["multipath"], r["B_MHz"]): r for r in json.load(open("e1_out.json"))}
    for r in e1:
        o = old[(r["multipath"], r["B_MHz"])]
        print(f"e1 {r['multipath']:6s} {r['B_MHz']:4.0f} MHz  dd_phase {r['dd_phase_sd_deg']:6.2f} (orig {o['dd_phase_sd_deg']:6.2f})  fix915 {r['fix_915']:.3f} (orig {o['fix_915']:.3f})")
    old = {(r["B_MHz"], r["reflection_db"]): r for r in json.load(open("e1_mpsweep.json"))}
    for r in sweep:
        if r["B_MHz"] == 20:
            print(f"sweep 20 MHz {r['reflection_db']} dB  fix915 {r['fix_915']:.3f} (orig {old[(20, r['reflection_db'])]['fix_915']:.3f})")

def plot_histograms(rank, path):
    """One panel per rank case, from the stored binned counts. Cases without counts are skipped."""
    rr = [r for r in rank if "smin_log10_hist" in r]
    if not rr:
        return
    nc = 6; nr = (len(rr) + nc - 1) // nc
    fig, ax = plt.subplots(nr, nc, figsize=(3 * nc, 1.9 * nr), squeeze=False)
    for a in ax.flat[len(rr):]:
        a.axis("off")
    for a, r in zip(ax.flat, rr):
        h = r["smin_log10_hist"]; e = np.linspace(h["lo"], h["hi"], len(h["counts"]) + 1)
        a.stairs(h["counts"], e, fill=True); a.set_yscale("symlog"); a.tick_params(labelsize=6)
        a.set_title(f"{r['D']}D K={r['K']} {r['family']} / {r['motion']}{' (changes)' if r['integer_free'] else ''}", fontsize=7)
    fig.suptitle("SIMULATION: log10 smallest non-gauge singular value / largest"); fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)

def checkpoint(path, key, compute):
    """Return the saved result for key, else compute and append it to the JSON-lines file."""
    if os.path.exists(path):
        for line in open(path):
            row = json.loads(line)
            if row["key"] == key:
                return row["result"]
    result = compute()
    with open(path, "a") as f:
        f.write(json.dumps({"key": key, "result": result}) + "\n")
    return result

def wp2(mode, cfg):
    c = cfg[mode]; seed = cfg["seed"]; rank = []; os.makedirs("results/wp2", exist_ok=True)
    ck = f"results/wp2/{mode}_cases.jsonl"; t0 = time.time()
    B.use("cpu")                                              # many tiny SVDs: CPU threads win
    for case in identify.cases():
        key = ["rank-hist", c["geometries"], seed, sorted(case.items())]   # older entries have no histogram
        r = checkpoint(ck, json.loads(json.dumps(key)), lambda: identify.run_case(n=c["geometries"], seed=seed, **case)[0])
        rank.append(r); f = r["frac_identifiable"]
        print(f"D{r['D']} K{r['K']:2d} {r['family']:18s} {r['motion']:13s} {'chg' if r['integer_free'] else 'int'} "
              f"id {f['1e-08']:.5f}..{f['1e-11']:.5f} agree {r['agree_with_prediction']:.5f} {r['device']}", flush=True)
    plot_histograms(rank, f"results/wp2/{mode}_hist.png")
    t1 = time.time(); un = []
    B.use("gpu")                                              # large batched LM: GPU wins
    for D, K, r2 in [(2, k, False) for k in (4, 5, 6, 9)] + [(3, k, False) for k in (4, 5, 6, 8, 9, 10)] + [(2, 5, True), (3, 9, True)]:
        key = ["uniq", c["uniq_geometries"], c["starts"], seed, D, K, r2]
        r = checkpoint(ck, key, lambda: uniq.run_case(D, K, ngeom=c["uniq_geometries"], nstart=c["starts"], seed=seed, rank2=r2))
        un.append(r); print(r, flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for D in (2, 3):
        rr = [r for r in rank if r["D"] == D and r["family"] == "random" and r["motion"] == "random" and not r["integer_free"]]
        K = [r["K"] for r in rr]
        ax[0].plot(K, [r["frac_identifiable"]["1e-09"] if r["frac_identifiable"]["1e-09"] is not None else r["frac_identifiable"]["1e-08"] for r in rr], "o-", label=f"{D}D")
        ax[1].semilogy(K, [max(r["smin_rel_p1_p50_p99"][1], 1e-18) for r in rr], "o-", label=f"{D}D")
    ax[0].set(xlabel="K", ylabel="fraction identifiable"); ax[1].set(xlabel="K", ylabel="median smallest non-gauge s / s_max")
    ax[0].legend()
    save("wp2", mode, cfg, {"rank_mc": rank, "uniqueness": un, "wall_s_this_session": {"rank": t1 - t0, "uniq": time.time() - t1}}, fig)
    print("wall s this session: rank", round(t1 - t0), "uniq", round(time.time() - t1))

def wp3(mode, cfg):
    from cpsfm import wp3 as W, sim
    runs = cfg["modes"][mode]["runs"]; os.makedirs("results/wp3", exist_ok=True)
    ck = f"results/wp3/{mode}_cases.jsonl"; t0 = time.time(); rows = []
    base_seed = cfg["modes"][mode].get("seed", cfg["seed"])
    motion = {k: sim.motion_check(k) for k in ["rotary", "linear", "random", "radial"]}
    print("motion over the record (wavelengths):", {k: (round(v["path_wavelengths"], 2), round(v["span_wavelengths"], 2)) for k, v in motion.items()})
    for sw in cfg["sweeps"]:
        for K in sw["K"]:
            c = {**cfg["base"], "runs": runs, **{k: v for k, v in sw.items() if k not in ("name", "K")}}
            key = json.loads(json.dumps(["wp3", sw["name"], K, base_seed + K, c]))
            r = checkpoint(ck, key, lambda: measured(lambda: W.run_case(c, K, base_seed + K)))
            r["name"] = sw["name"]; rows.append(r)
            i = r["target_rel_deg"].index(60) if c["D"] == 2 else 0
            j = int(np.argmax(r["heldout_rms_deg"]))
            at = lambda k, n: float("nan") if r[k] is None else r[k][n]
            print(f"{sw['name']:17s} K{K} int {r['integer_success']:.3f} amb {r['ambiguous_fraction']:.3f} "
                  f"| 60deg err|ok {float('nan') if r['heldout_rms_deg_integer_ok'] is None else r['heldout_rms_deg_integer_ok'][i]:7.2f} all {r['heldout_rms_deg'][i]:7.2f} crbA {at('crb_awgn_deg', i):6.3f} crbF {at('crb_full_deg', i):6.3f} "
                  f"| worst {r['heldout_rms_deg'][j]:7.2f} @{r['target_rel_deg'][j]:4d} cdop {at('cdop', j):5.2f} crbF {at('crb_full_deg', j):6.2f} "
                  f"| raw {at('crb_raw_deg', i):6.3f} box {r['truth_inside_timing_box']:.2f} "
                  f"| slips {r['slips_true']} det {r['slips_detected']} false {r['slip_false_flags']} | {r['wall_s']:.1f}s | gpu {r.get('gpu_pool_MB') or 0:.0f} MB host {r.get('host_peak_MB') or 0:.0f} MB", flush=True)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for name, col in [("awgn_only", "C0"), ("nominal_pluto", "C3"), ("stress_minus80", "C1"), ("mp_20dB_tape", "C4")]:
        rr = [r for r in rows if r["name"] == name]
        K = [r["K"] for r in rr]
        ax[0].plot(K, [r["integer_success"] * (1 - r["ambiguous_fraction"]) for r in rr], "o-", color=col, label=name)
        for a, pick in ((ax[1], lambda r: r["target_rel_deg"].index(60)), (ax[2], lambda r: int(np.argmax(r["heldout_rms_deg"])))):
            a.semilogy(K, [r["heldout_rms_deg"][pick(r)] for r in rr], "o-", color=col, label=name)
            a.semilogy(K, [np.nan if r["crb_full_deg"] is None else r["crb_full_deg"][pick(r)] for r in rr], "--", color=col)
    ax[0].set(xlabel="K", ylabel="integers right and unambiguous"); ax[1].set(xlabel="K", ylabel="held-out RMS (deg), 60 deg target")
    ax[2].set(xlabel="K", ylabel="held-out RMS (deg), worst target"); ax[0].legend(fontsize=7)
    ax[1].set_title("dashed: bound incl. oscillator noise", fontsize=8)
    wall = time.time() - t0
    save("wp3", mode, cfg, {"motion": motion, "cases": rows, "wall_s_total_cases": sum(r["wall_s"] for r in rows)}, fig)
    print(f"wall s this session {wall:.0f}; sum of case times {sum(r['wall_s'] for r in rows):.0f}")

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"; mode = sys.argv[2] if len(sys.argv) > 2 else "quick"
    for name in ["step0", "wp1", "wp2"] if what == "all" else [what]:
        print(f"== {name} {mode}", flush=True)
        globals()[name](mode, yaml.safe_load(open(f"config/{name}.yaml")))
