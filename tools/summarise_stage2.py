"""python tools/summarise_stage2.py [full|mid]. Writes results/wp3/stage2.md (or mid.md) from results/wp3/<mode>.json,
with the gate G1 verdict. All numbers come from the saved files. The rules here were fixed before the full run."""
import json, os, sys
import numpy as np

mode = sys.argv[1] if len(sys.argv) > 1 else "full"
d = json.load(open(f"results/wp3/{mode}.json")); rows = d["cases"]; crit = d["config"]["criteria"]
runs = d["config"]["modes"][mode]["runs"]; seed = d["config"]["modes"][mode]["seed"]
by = {(r["name"], r["K"]): r for r in rows}

HEADLINE = [("nominal_pluto", K) for K in range(5, 10)]
DETECTORS = [("flag", "ambiguity flag"), ("prescreen", "pre-screen"), ("whiteness", "residual whiteness"),
             ("prescreen_or_whiteness", "pre-screen or whiteness"), ("any", "any of the three")]

num = lambda v, p=2: "n/a" if v is None or not np.isfinite(v) else f"{v:.{p}f}"
pct = lambda v, p=2: "n/a" if v is None else f"{100 * v:.{p}f}"
i60 = lambda r: r["target_rel_deg"].index(60) if r["case"]["D"] == 2 else 0
bnd = lambda r: r.get("crb_full_ok_deg") or r["crb_full_deg"]
cond = lambda r: r["heldout_rms_deg_integer_ok"]

def group(r):
    c = r["case"]
    if c["multipath_db"] is not None:
        return "multipath"
    if c["range_m"] == "lab" or c["range_m"] < 1e4:
        return "near range, far-field solver"
    if c["mode"] == "fdma":
        return "FDMA"
    if c["window"]:
        return "50-epoch windows"
    return "far field, switched, no multipath"

def worst_ratio(r):
    if bnd(r) is None or cond(r) is None:
        return None
    return float(np.max(np.array(cond(r)) / np.array(bnd(r))))

def wilson(k, n, z=1.96):
    """95% interval for a proportion."""
    p = k / n; den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den; half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), mid + half

def gate(r):
    """The three G1 conditions. A quantity that cannot be computed fails."""
    w, s = worst_ratio(r), None if r["silent"] is None else r["silent"]["5x"]
    c = [w is not None and w <= crit["g1_factor"], r["success"] >= crit["success_min"], s is not None and s < crit["silent_max"]]
    return w, s, c

def gate_table(keys):
    out = ["| case | K | worst target err given success / bound (≤ 2) | success % (≥ 99) | silent % (< 1) | 95% interval % | unflagged wrong integers % | 60° err given success ° | 60° err all runs ° | bound ° | verdict |",
           "|---" * 11 + "|"]
    ok = []
    for k in keys:
        r = by[k]; w, s, c = gate(r); i = i60(r); ok.append(all(c))
        mark = lambda text, good: text if good else f"**{text} FAIL**"
        ci = "n/a" if s is None else "{:.2f} to {:.2f}".format(*(100 * x for x in wilson(round(s * r["runs"]), r["runs"])))
        out.append(f"| {k[0]} | {k[1]} | {mark(num(w), c[0])} | {mark(pct(r['success']), c[1])} | {mark(pct(s), c[2])} | {ci} "
                   f"| {pct(r['unflagged_integer_failures'])} | {num(None if cond(r) is None else cond(r)[i], 3)} | {num(r['heldout_rms_deg'][i], 3)} "
                   f"| {num(None if bnd(r) is None else bnd(r)[i], 3)} | {'PASS' if all(c) else 'FAIL'} |")
    return "\n".join(out), ok

def pool(keys):
    tot = None
    for k in keys:
        x = by[k]["detectors"]
        if x is None:
            continue
        if tot is None:
            tot = {"runs": 0, "failures": 0, "caught": dict.fromkeys(x["caught"], 0), "false_alarms": dict.fromkeys(x["false_alarms"], 0),
                   "kinds": dict.fromkeys(x["kinds"], 0), "caught_by_kind": {a: dict.fromkeys(b, 0) for a, b in x["caught_by_kind"].items()}}
        tot["runs"] += x["runs"]; tot["failures"] += x["failures"]
        for f in ("caught", "false_alarms", "kinds"):
            for a in tot[f]:
                tot[f][a] += x[f][a]
        for a in tot["caught_by_kind"]:
            for b in tot["caught_by_kind"][a]:
                tot["caught_by_kind"][a][b] += x["caught_by_kind"][a][b]
    return tot

def rate(k, n):
    if n == 0:
        return "n/a (none)"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% ({100 * lo:.1f}–{100 * hi:.1f})"

def detector_table(title, keys):
    t = pool(keys)
    if t is None:
        return f"**{title}:** no cases."
    good = t["runs"] - t["failures"]
    out = [f"**{title}** — {t['runs']} runs, {t['failures']} failures", "",
           "| detectors | catch rate (95% interval) | false-alarm rate on good runs |", "|---|---|---|"]
    out += [f"| {label} | {rate(t['caught'][k], t['failures'])} | {rate(t['false_alarms'][k], good)} |" for k, label in DETECTORS]
    return "\n".join(out)

def kind_table(keys):
    t = pool(keys)
    names = {"wrong_integers_flagged": "wrong integers, flagged", "wrong_integers_unflagged": "wrong integers, unflagged",
             "wrong_directions_flagged": "right integers, wrong directions, flagged", "wrong_directions_silent": "right integers, wrong directions, silent"}
    out = ["| failure kind | count | " + " | ".join(l for _, l in DETECTORS) + " |", "|---" * (2 + len(DETECTORS)) + "|"]
    for k, label in names.items():
        out.append(f"| {label} | {t['kinds'][k]} | " + " | ".join(str(t["caught_by_kind"][a][k]) for a, _ in DETECTORS) + " |")
    return "\n".join(out)

design = [(r["name"], r["K"]) for r in rows if r["K"] >= 5]
others = [k for k in design if k not in HEADLINE and by[k]["case"]["multipath_db"] is None and not group(by[k]).startswith("near")]
head_md, head_ok = gate_table(HEADLINE)
other_md, other_ok = gate_table(others)
verdict = "PASS" if all(head_ok) else "FAIL"

GROUPS = ["far field, switched, no multipath", "multipath", "near range, far-field solver", "FDMA", "50-epoch windows"]
det_md = [detector_table("Random trajectory, K = 9 (same kind of set the thresholds were chosen on)", [("traj_random", 9)])]
det_md += [detector_table(g, [k for k in design if group(by[k]) == g]) for g in GROUPS]
det_md += [detector_table("ALL cases with K ≥ 5", design)]

def full_table():
    out = ["| case | K | success % | 60° err given success ° | 60° err all runs ° | bound ° | worst target given success ° | worst target all runs ° | worst err / bound | silent 3× / 5× / 10× % | unflagged wrong integers % |", "|---" * 11 + "|"]
    for r in rows:
        i = i60(r); s = r["silent"]
        out.append(f"| {r['name']} | {r['K']} | {pct(r['success'], 1)} | {num(None if cond(r) is None else cond(r)[i], 3)} | {num(r['heldout_rms_deg'][i], 3)} "
                   f"| {num(None if bnd(r) is None else bnd(r)[i], 3)} | {num(None if cond(r) is None else max(cond(r)), 3)} | {num(max(r['heldout_rms_deg']), 3)} "
                   f"| {num(worst_ratio(r))} | {'n/a' if s is None else ' / '.join(pct(s[x]) for x in ('3x', '5x', '10x'))} | {pct(r['unflagged_integer_failures'])} |")
    return "\n".join(out)

def per_target():
    out = []
    for K in range(5, 10):
        r = by["nominal_pluto", K]
        out += [f"\n### K = {K}", "", "| target ° | CDOP | err given success ° | success % | err all runs ° | bound ° |", "|---|---|---|---|---|---|"]
        out += [f"| {a} | {r['cdop'][n]:.2f} | {cond(r)[n]:.3f} | {pct(r['success'], 1)} | {r['heldout_rms_deg'][n]:.3f} | {bnd(r)[n]:.3f} |"
                for n, a in enumerate(r["target_rel_deg"])]
    return "\n".join(out)

def worst_transfer():
    out = ["| K | worst target ° | CDOP | err given success ° | success % | err all runs ° |", "|---|---|---|---|---|---|"]
    for K in range(5, 10):
        r = by["nominal_pluto", K]; n = int(np.argmax(cond(r)))
        out.append(f"| {K} | {r['target_rel_deg'][n]} | {r['cdop'][n]:.2f} | {cond(r)[n]:.3f} | {pct(r['success'], 1)} | {r['heldout_rms_deg'][n]:.3f} |")
    return "\n".join(out)

nf_md = "Not run at this size."
nf_path = "results/wp3/nearfield_truth_started_full.json"
if mode == "full" and os.path.exists(nf_path):
    nf = json.load(open(nf_path))["lab"]
    nf_md = "\n".join(["| carrier MHz | K | runs | converged % | 60° err, truth-started ° | near-field bound ° | worst target err / bound |", "|---" * 7 + "|"]
                      + [f"| {r['fc_MHz']:g} | {r['K']} | {r['runs']} | {pct(r['converged_fraction'], 1)} | {r['err_60_deg']:.3f} | {r['bound_60_deg']:.3f} | {r['worst_err_over_bound']:.2f} |"
                         for r in nf if r["K"] >= 5])

open(f"results/wp3/{'stage2' if mode == 'full' else mode}.md", "w", encoding="utf-8").write(f"""# WP3 {'stage 2' if mode == 'full' else mode + ' run'} (SIMULATION)

{runs} runs per case, seed base {seed}, config `config/wp3.yaml`. Generated by `tools/summarise_stage2.py {mode}`.
All errors and bounds are RMS degrees of predicted carrier phase for a held-out target.

## Gate G1: {verdict}

Headline case: rotary arm, switched transmitter, far field, no multipath, K = 5 to 9. All three conditions must hold at every K.
Silent failure: a successful run whose RMS error at any target exceeds 5 × that run's own bound.

{head_md}

## The same three conditions on the other cases with K ≥ 5 and no multipath (not part of the headline gate)

{sum(other_ok)} of {len(other_ok)} pass. FDMA has a known excess over its bound; for the 50-epoch windows the bound assumes the full record.

{other_md}

## Worst-case transfer (headline case)

{worst_transfer()}

## Failure detectors, thresholds frozen beforehand (held-out test)

A failure is wrong integers, or worst-target error above 5 × the run's bound, flagged or not (judged against truth). The detectors use no truth.

{(chr(10) * 2).join(det_md)}

By kind of failure, all cases with K ≥ 5 (caught counts):

{kind_table(design)}

## All cases

{full_table()}

## Near field: TRUTH-STARTED fit only (not a solver, not part of any gate)

Lab ranges. The fit starts within 5 cm of the truth with the integers taken from the truth.

{nf_md}

## Per-target transfer (headline case)
{per_target()}
""")
print("G1", verdict, "| other no-multipath cases", f"{sum(other_ok)}/{len(other_ok)}")
t = pool(design); print("detectors (all K>=5): failures", t["failures"], "caught any", t["caught"]["any"], "false alarms any", t["false_alarms"]["any"])
