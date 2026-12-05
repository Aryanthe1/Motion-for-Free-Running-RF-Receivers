"""Lab configurations: motion in wavelengths, size of the held-out phase swing, verdict by the pre-fixed criterion,
and curvature. SIMULATION. Reads results/wp3/quick.json, writes results/wp3/lab.json."""
import os, sys, json
os.environ.setdefault("CPSFM_DEVICE", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cpsfm import sim

d = json.load(open("results/wp3/quick.json"))
crit = d["config"]["criteria"]
rows = {}
for r in d["cases"]:
    if not r["name"].startswith(("at15", "lab_", "far_")):
        continue
    c = r["case"]; i = r["target_rel_deg"].index(60); e = np.array(r["heldout_rms_deg"])
    T = c["epochs"] * c["epoch_s"]; t = np.linspace(0, T, 4001)
    b = sim.baseline(c["traj"], t, T, np.random.default_rng(0), 1)[0] * c["aperture_scale"]
    lam = 3e8 / float(c["fc_Hz"])
    u = sim.directions(r["K"], 2); a = np.arctan2(u[0, 1], u[0, 0]) + np.deg2rad(60)
    swing = np.rad2deg(2 * np.pi / lam * ((b - b[0]) @ (np.array([np.cos(a), np.sin(a)]) - u[0])))
    ok = r["integer_success"] >= crit["integer_success"] and r["ambiguous_fraction"] <= crit["ambiguous_fraction"]
    ratio = float(e[i] / r["crb_full_deg"][i])
    rows.setdefault(r["name"], {"fc_MHz": float(c["fc_Hz"]) / 1e6, "range_m": c["range_m"], "aperture_scale": c["aperture_scale"],
        "max_separation_m": float(np.linalg.norm(b, axis=1).max()),
        "path_wavelengths": float(np.linalg.norm(np.diff(b, axis=0), axis=1).sum() / lam),
        "displacement_wavelengths": float(np.linalg.norm(b[:, None] - b[None, ::40], axis=2).max() / lam),
        "heldout_phase_change_rms_deg": float(np.sqrt(np.mean(swing**2))), "K": {}})
    cnd = r["heldout_rms_deg_integer_ok"]
    rows[r["name"]]["K"][r["K"]] = {"succeeds": bool(ok), "integer_success": r["integer_success"],
        "err_given_success_deg": None if cnd is None else cnd[i], "err_deg": float(e[i]), "ratio_60deg": ratio,
        "worst_target_ratio": float(np.max(e / np.array(r["crb_full_deg"]))), "workable": bool(ok and ratio <= crit["g1_factor"])}
json.dump(rows, open("results/wp3/lab.json", "w"), indent=1)
for n, v in rows.items():
    print(f"{n:16s} sep {v['max_separation_m']:.2f} m  path {v['path_wavelengths']:.2f} lam  disp {v['displacement_wavelengths']:.2f} lam  swing {v['heldout_phase_change_rms_deg']:.0f} deg | "
          + "  ".join(f"K{k}: int {x['integer_success']:.3f} cond {x['err_given_success_deg']:.2f} all {x['err_deg']:.2f} ratio {x['ratio_60deg']:.1f} worst {x['worst_target_ratio']:.1f} {'OK' if x['workable'] else 'no'}" for k, x in v["K"].items()))
