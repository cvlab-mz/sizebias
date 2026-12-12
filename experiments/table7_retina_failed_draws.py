"""Failed bootstrap draws in the retinal bootstrap of experiments/table7_retina.py.

Rule: a draw is failed if its reported model curve ("model") is non-finite at every grid width in the supported range,
or its role-swap gap is non-finite. Failed draws are excluded from all intervals of that dataset (curves, differences,
scalars), and their number is reported. This script reports:
  - the failed draws per dataset, and for each curve how many draws are non-finite over the whole supported range;
  - the role-swap gap interval three ways: all draws (np.percentile, NaN if any draw fails), failed draws excluded, and
    worst case (each failed draw set to -inf and then to +inf, the most it could move the ends);
  - the role-swap gap over the supported range (the statistic of the article), per draw from the two anchors' curves,
    with the same three intervals (the scalar of table7_retina.py uses the whole grid);
  - for datasets with failed draws, the full summary recomputed without them (same code path as table7_retina.summary)
    and the largest change of any interval end over the supported range.
Check (stop before writing): with no draw excluded, the recomputed summary reproduces <results>/real_boot_<set>.json
exactly for every dataset (all curves, differences and scalars).
Outputs: <results>/real_boot_failed.{json,txt}; <results>/real_boot_<set>_excl.json for each dataset with failed draws.
The scripts that read a retinal summary take it from summary_path(), which returns the summary without failed draws
where there are any.
Usage: python experiments/table7_retina_failed_draws.py [--sets stare,chasedb1,drive,fovea] [--boot 1000] [--jobs N] [--quick]
  --quick: STARE only, 2 draws (after python experiments/table7_retina.py run --quick and summary --quick).
           --jobs is accepted for a uniform interface; the script runs serially.
"""
import argparse, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import table7_retina as rb  # noqa: E402
import paths  # noqa: E402

DIFFS = {"avg_cp_A": ("cp_A", "model"), "avg_cp_B": ("cp_B", "model"), "avg_cp_mean": ("cp_mean", "model"),
         "own_cp_A": ("cp_A", "own_A"), "own_cp_B": ("cp_B", "own_B")}
CURVES = ("cp_A", "cp_B", "cp_mean", "model", "avg_A", "avg_B", "own_A", "own_B", "inter_A", "inter_B")
RULE = ("a draw is failed if its reported model curve is non-finite at every grid width in the supported range, or its "
        "role-swap gap is non-finite; failed draws are excluded from all intervals of that dataset")


def summary_path(name, tag=""):
    """The retinal summary to read for one dataset: without the failed draws where this script found any."""
    ff = paths.RESULTS / f"real_boot_failed{tag}.json"
    if not ff.exists():
        sys.exit(f"{ff} not found. Run first: python experiments/table7_retina.py run, then summary, then "
                 f"python experiments/table7_retina_failed_draws.py" + (" (each with --quick)" if tag else ""))
    sets = json.loads(ff.read_text())["sets"]
    if name not in sets:
        sys.exit(f"{ff} has no dataset {name}. Run: python experiments/table7_retina_failed_draws.py --sets {name}")
    return paths.RESULTS / (f"real_boot_{name}_excl{tag}.json" if sets[name]["n_failed"] else f"real_boot_{name}{tag}.json")


def load_draws(name, boot):
    files = [rb._dir(name) / f"draw_{b:05d}.npz" for b in range(boot)]
    missing = [f.name for f in files if not f.exists()]
    if missing or not (rb._dir(name) / "draw_-0001.npz").exists():
        sys.exit(f"{name}: {len(missing)} draws missing in {rb._dir(name)}. Run first: python experiments/table7_retina.py run --sets {name}")
    return dict(np.load(rb._dir(name) / "draw_-0001.npz")), [dict(np.load(f)) for f in files]


def summarise(name, pt, dr, G, sup, keep):
    """table7_retina.summary on the draws with keep == True (same statistics, same order of operations)."""
    d_ = [d for d, k in zip(dr, keep) if k]
    res = {"set": name, "raters_A_B": rb.ANCHOR[name], "boot": len(dr), "draws_used": len(d_), "seed": rb.SEED,
           "grid_px": G.tolist(), "curves": {}, "differences": {}, "scalars": {}}
    for k in CURVES:
        v = np.array([d[k] for d in d_])
        res["curves"][k] = {"est": pt[k].tolist(), "lo": np.nanpercentile(v, 2.5, 0).tolist(),
                            "hi": np.nanpercentile(v, 97.5, 0).tolist()}
    for k, (a, b) in DIFFS.items():
        est = pt[a] - pt[b]
        v = np.array([d[a] - d[b] for d in d_])
        lo_, hi_ = np.nanpercentile(v, 2.5, 0), np.nanpercentile(v, 97.5, 0)
        dis = sup & ((lo_ > 0) | (hi_ < 0))
        i = int(np.nanargmax(np.where(sup, np.abs(est), -np.inf)))
        res["differences"][k] = {"est": est.tolist(), "lo": lo_.tolist(), "hi": hi_.tolist(),
                                 "largest_abs_gap_supported": float(abs(est[i])), "at_px": float(G[i]),
                                 "interval_at_largest": [float(lo_[i]), float(hi_[i])],
                                 "widths_disjoint_supported": G[dis].tolist()}
    v = np.array([float(d["role_swap_gap"]) for d in d_])
    res["scalars"]["role_swap_gap"] = {"est": float(pt["role_swap_gap"]), "lo": float(np.percentile(v, 2.5)),
                                       "hi": float(np.percentile(v, 97.5))}
    res["scalars"]["anchor_is_A_share"] = float(np.mean([bool(d["anchor_is_A"]) for d in d_]))
    return res


def same(a, b):
    """Exact equality of two nested result structures (NaN == NaN)."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def max_change(new, old, sup):
    """Largest |change| of any interval end over the supported range (finite pairs), and the key where it occurs."""
    best = (0.0, None)
    for grp in ("curves", "differences"):
        for k in new[grp]:
            for end in ("lo", "hi"):
                a, b = np.array(new[grp][k][end], float)[sup], np.array(old[grp][k][end], float)[sup]
                f = np.isfinite(a) & np.isfinite(b)
                if f.any():
                    m = float(np.max(np.abs(a[f] - b[f])))
                    if m > best[0]:
                        best = (m, f"{grp}.{k}.{end}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="stare,chasedb1,drive,fovea")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=1, help="accepted for a uniform interface; the script runs serially")
    ap.add_argument("--quick", action="store_true", help="STARE only, 2 draws")
    a = ap.parse_args()
    if a.quick:
        a.sets, a.boot = "stare", 2
    tag = "_quick" if a.quick else ""
    out, lines, excl = {"rule": RULE, "sets": {}}, [], {}
    for name in a.sets.split(","):
        stored_path = paths.RESULTS / f"real_boot_{name}{tag}.json"
        if not stored_path.exists():
            sys.exit(f"{stored_path} not found. Run first: python experiments/table7_retina.py run --sets {name}, then "
                     f"python experiments/table7_retina.py summary --sets {name}" + (" (both with --quick)" if tag else ""))
        stored = json.loads(stored_path.read_text())
        G = rb.grid(name)
        pt, dr = load_draws(name, a.boot)
        s_lo, s_hi = rb._support(rb.load(name))
        sup = (G >= s_lo) & (G <= s_hi)
        # check: all draws kept must reproduce the stored summary exactly
        chk = summarise(name, pt, dr, G, sup, [True] * len(dr))
        s_cmp = {k: stored[k] for k in ("curves", "differences", "scalars")}
        c_cmp = {k: chk[k] for k in ("curves", "differences", "scalars")}
        if not same(json.loads(json.dumps(c_cmp)), s_cmp):
            sys.exit(f"CHECK FAIL {name}: recomputed summary differs from {stored_path.name}; nothing written")
        lines.append(f"CHECK {name}: stored summary reproduced exactly -> OK")
        failed = [b for b, d in enumerate(dr)
                  if not np.isfinite(d["model"][sup]).any() or not np.isfinite(float(d["role_swap_gap"]))]
        nonfin = {k: int(sum(not np.isfinite(d[k][sup]).any() for d in dr)) for k in CURVES}
        rg = np.array([float(d["role_swap_gap"]) for d in dr])
        keep = np.ones(len(dr), bool)
        keep[failed] = False
        r_ex = rg[keep]
        rec = {"failed_draws": failed, "n_failed": len(failed), "draws_used": int(keep.sum()),
               "draws_nonfinite_over_supported_range": nonfin,
               "role_swap_gap": {"est": float(pt["role_swap_gap"]),
                                 "all_draws": [float(np.percentile(rg, 2.5)), float(np.percentile(rg, 97.5))],
                                 "excluded": [float(np.percentile(r_ex, 2.5)), float(np.percentile(r_ex, 97.5))]}}
        if failed:
            lo_w, hi_w = np.where(keep, rg, -np.inf), np.where(keep, rg, np.inf)
            rec["role_swap_gap"]["worst_case_failed_low"] = [float(np.percentile(lo_w, 2.5)), float(np.percentile(lo_w, 97.5))]
            rec["role_swap_gap"]["worst_case_failed_high"] = [float(np.percentile(hi_w, 2.5)), float(np.percentile(hi_w, 97.5))]
            res = summarise(name, pt, dr, G, sup, keep)
            res["supported_px"] = [s_lo, s_hi]
            res["failed_draws"] = failed
            excl[name] = res
            m, where = max_change(res, stored, sup)
            rec["largest_interval_change_px"] = {"value": m, "at": where}

        # role-swap gap over the supported range (the scalar of table7_retina.py uses the whole grid): the same per-draw
        # formula as table7_retina.curves, restricted to the supported widths. No refits.
        def gsup(d):
            v = (d["avg_A"] - d["avg_B"])[sup]
            return float(np.sqrt(np.nanmean(v ** 2))) if np.isfinite(v).any() else float("nan")

        rs = np.array([gsup(d) for d in dr])
        rs_ex = rs[keep]
        rec["role_swap_gap_supported"] = {
            "est": gsup(pt), "supported_px": [s_lo, s_hi],
            "all_draws": [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))],
            "excluded": [float(np.percentile(rs_ex, 2.5)), float(np.percentile(rs_ex, 97.5))],
            "nonfinite_kept_draws": int((~np.isfinite(rs_ex)).sum())}
        if failed:
            lo_w, hi_w = np.where(keep, rs, -np.inf), np.where(keep, rs, np.inf)
            rec["role_swap_gap_supported"]["worst_case_failed_low"] = [float(np.percentile(lo_w, 2.5)), float(np.percentile(lo_w, 97.5))]
            rec["role_swap_gap_supported"]["worst_case_failed_high"] = [float(np.percentile(hi_w, 2.5)), float(np.percentile(hi_w, 97.5))]
        out["sets"][name] = rec
        r = rec["role_swap_gap"]
        lines.append(f"{name}: failed draws {failed or 'none'}; used {rec['draws_used']}/{len(dr)}; "
                     f"role-swap gap {r['est']:.3f} all draws [{r['all_draws'][0]:.3f}, {r['all_draws'][1]:.3f}] "
                     f"excluded [{r['excluded'][0]:.3f}, {r['excluded'][1]:.3f}]")
        if failed:
            lines.append(f"  worst case (failed set to -inf): [{r['worst_case_failed_low'][0]:.3f}, {r['worst_case_failed_low'][1]:.3f}]"
                         f"  (+inf): [{r['worst_case_failed_high'][0]:.3f}, {r['worst_case_failed_high'][1]:.3f}]")
            lc = rec["largest_interval_change_px"]
            lines.append(f"  largest change of any curve or difference interval end without the failed draws: {lc['value']:.4f} px ({lc['at']})")
        q = rec["role_swap_gap_supported"]
        lines.append(f"  role-swap gap over supported range [{s_lo:.1f}, {s_hi:.1f}] px: {q['est']:.3f} "
                     f"excluded [{q['excluded'][0]:.3f}, {q['excluded'][1]:.3f}] (all draws [{q['all_draws'][0]:.3f}, {q['all_draws'][1]:.3f}]; "
                     f"non-finite kept draws {q['nonfinite_kept_draws']})")
        lines.append(f"  draws non-finite over the supported range, per curve: {nonfin}")
    paths.results_file(f"real_boot_failed{tag}.json").write_text(json.dumps(out, indent=1))
    paths.results_file(f"real_boot_failed{tag}.txt").write_text("\n".join(lines) + "\n")
    for name, res in excl.items():
        paths.results_file(f"real_boot_{name}_excl{tag}.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
