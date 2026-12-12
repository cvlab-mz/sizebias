"""Model-free contrasts on the four retinal datasets.

Contrast per observer R (other observer Q): the curve of S - R binned on R (12 quantile bins, common practice) minus
the instrumental estimator with R as anchor and Q as instrument (S - R in 15 quantile bins of Q, placed at the mean of
R), on R's scale. No model enters.
Inputs: readings of experiments/table7_retina.py (segmenter run dice1; A = anchor of table7_retina.ANCHOR, B = the other observer)
and its model-based summaries <results>/real_boot_<set>.json (python experiments/table7_retina.py run, then summary,
then python experiments/table7_retina_failed_draws.py; a dataset with failed draws is read from real_boot_<set>_excl.json).
Ranges: grid 2-12 px (FOVEA 2-24 px), step 0.25 px; evaluated widths = supported grid widths (5th-95th percentile of
the two-observer mean over triple-read locations, as table7_retina.py) at which both point curves are defined.
Bootstrap: 1,000 image resamples with the seeds of table7_retina.py (default_rng([20261124, b])), binning only.
Scored per contrast: largest |gap| with pointwise 95% interval; number of evaluated widths whose pointwise interval
excludes zero; RMS gap with interval; interval of the largest |gap| with the width re-selected in each resample; number
of widths at which the pointwise interval excludes zero; the gap at the width of the largest model-based own-scale gap.
Reading rule: per dataset, the observer with the larger model-based own-scale gap; supported if the model-free gap at
that width has the sign of the model-based gap and the pointwise interval at the model-free contrast's own largest
|gap| excludes zero.
Checks (stop on failure): binned curves equal the point curves of table7_retina.py to 1e-9 px; the instrumental estimator
by two code paths; with the instrument equal to the anchor and 12 bins the contrast is zero.
Output: <results>/retina_model_free.{json,txt}.
Usage: python experiments/tableS5_retina_model_free.py [--boot 1000] [--sets stare,chasedb1,drive,fovea] [--quick]
  --quick: STARE only, 20 resamples (needs: python experiments/table7_retina.py summary --quick and
           python experiments/table7_retina_failed_draws.py --quick).
"""
import argparse, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import table7_retina as RB  # noqa: E402
from table7_retina_failed_draws import summary_path  # noqa: E402
import paths  # noqa: E402

SETS = ("stare", "chasedb1", "drive", "fovea")
NB_TI, NB_CP = 15, 12


def ti_curve(px, R, Q, G, nb=NB_TI):
    """Instrumental estimator on R's scale: S - R in nb quantile bins of Q, placed at the bin mean of R; NaN outside."""
    tri = px["o" + R] & px["o" + Q] & px["oS"]
    z = px[Q][tri]
    q = np.quantile(z, np.linspace(0, 1, nb + 1))
    k = np.clip(np.searchsorted(q, z, side="right") - 1, 0, nb - 1)
    n = np.bincount(k, None, nb)
    xs, ys = np.bincount(k, px[R][tri], nb) / n, np.bincount(k, (px["S"] - px[R])[tri], nb) / n
    o = np.argsort(xs)
    return np.interp(G, xs[o], ys[o], left=np.nan, right=np.nan)


def ti_curve2(px, R, Q, G, nb=NB_TI):
    """Second code path (np.digitize on the inner quantile edges, explicit loop over bins)."""
    tri = px["o" + R] & px["o" + Q] & px["oS"]
    z, r, d = px[Q][tri], px[R][tri], (px["S"] - px[R])[tri]
    edges = np.quantile(z, np.linspace(0, 1, nb + 1))[1:-1]
    k = np.digitize(z, edges, right=False)
    xs = np.array([r[k == j].mean() for j in range(nb)])
    ys = np.array([d[k == j].mean() for j in range(nb)])
    o = np.argsort(xs)
    return np.interp(G, xs[o], ys[o], left=np.nan, right=np.nan)


def cp_curve(px, R, G):
    ok = px["o" + R] & px["oS"]
    return RB.binned_curve((px["S"] - px[R])[ok], px[R][ok], G, NB_CP)


def gaps(px, G):
    return {"A": cp_curve(px, "A", G) - ti_curve(px, "A", "B", G), "B": cp_curve(px, "B", G) - ti_curve(px, "B", "A", G)}


def checks(name, px, G, mbs):
    out = {}
    for R in "AB":
        ref = np.array([np.nan if v is None else v for v in mbs["curves"][f"cp_{R}"]["est"]], float)
        cur = cp_curve(px, R, G)
        d = float(np.nanmax(np.abs(cur - ref)))
        if not (np.array_equal(np.isnan(cur), np.isnan(ref)) and d <= 1e-9):
            sys.exit(f"CHECK FAIL {name}: binned on {R} differs from the table7_retina.py point curve (max |diff| {d:.2e})")
        out[f"cp_{R}_vs_real_boot_max_abs_diff"] = d
    two = 0.0
    for R, Q in (("A", "B"), ("B", "A")):
        a, b = ti_curve(px, R, Q, G), ti_curve2(px, R, Q, G)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            sys.exit(f"CHECK FAIL {name}: instrumental estimator, NaN pattern of the two code paths")
        two = max(two, float(np.nanmax(np.abs(a - b))))
    try:                                              # third path: table7_retina_checks.third_instrument
        import table7_retina_checks as RC
        RC.G = G
        for R, Q in (("A", "B"), ("B", "A")):
            two = max(two, float(np.nanmax(np.abs(RC.third_instrument(px, R, Q) - ti_curve(px, R, Q, G)))))
        out["instrument_check_compared"] = True
    except Exception as e:                            # heavy imports missing: the two paths above still stand
        out["instrument_check_compared"] = False
        out["instrument_check_import_error"] = repr(e)
    if two > 1e-9:
        sys.exit(f"CHECK FAIL {name}: instrumental estimator by two code paths differs by {two:.2e}")
    out["ti_code_paths_max_abs_diff"] = two
    q = dict(px, B=px["A"], oB=px["oA"])              # limiting case: instrument = anchor, 12 bins
    lim = cp_curve(q, "A", G) - ti_curve(q, "A", "B", G, NB_CP)
    lmax = float(np.nanmax(np.abs(lim)))
    if lmax > 1e-12:
        sys.exit(f"CHECK FAIL {name}: limiting case not zero ({lmax:.2e})")
    out["limiting_case_max_abs"] = lmax
    return out


def analyse(name, boot, tag=""):
    f = summary_path(name, tag)                       # the summary without failed draws where there are any
    if not f.exists():
        sys.exit(f"{f} not found. Run first: python experiments/table7_retina.py run --sets {name}, then "
                 f"python experiments/table7_retina.py summary --sets {name}" + (" (both with --quick)" if tag else ""))
    mbs = json.loads(f.read_text())
    px, G = RB.load(name), RB.grid(name)
    chk = checks(name, px, G, mbs)
    lo, hi = RB._support(px)
    if max(abs(lo - mbs["supported_px"][0]), abs(hi - mbs["supported_px"][1])) > 1e-9:
        sys.exit(f"CHECK FAIL {name}: supported range differs from table7_retina.py")
    sup = (G >= lo) & (G <= hi)
    pt = gaps(px, G)
    dr = {"A": [], "B": []}
    for b in range(boot):
        g = gaps(RB.resample(px, b), G)
        for R in "AB":
            dr[R].append(g[R])
    res = {"raters_A_B": mbs["raters_A_B"], "supported_px": [lo, hi], "boot": boot, "checks": chk, "observers": {}}
    for R in "AB":
        est, D = pt[R], np.array(dr[R])
        ev = sup & np.isfinite(est)
        e, Dv, Gv = est[ev], D[:, ev], G[ev]
        plo, phi = np.nanpercentile(Dv, 2.5, 0), np.nanpercentile(Dv, 97.5, 0)
        excl = (plo > 0) | (phi < 0)
        i = int(np.argmax(np.abs(e)))
        rms_d = np.sqrt(np.nanmean(Dv ** 2, 1))
        max_d = np.nanmax(np.abs(Dv), 1)
        mb = mbs["differences"][f"own_cp_{R}"]
        j = int(np.argmin(np.abs(Gv - mb["at_px"])))
        mb_est = mb["est"][int(np.argmin(np.abs(G - mb["at_px"])))]
        res["observers"][R] = {
            "rater": mbs["raters_A_B"]["AB".index(R)], "evaluated_widths": int(ev.sum()), "supported_widths": int(sup.sum()),
            "evaluated_range_px": [float(Gv[0]), float(Gv[-1])],
            "largest_abs_gap": float(abs(e[i])), "largest_gap_signed": float(e[i]), "at_px": float(Gv[i]),
            "interval_at_largest": [float(plo[i]), float(phi[i])], "interval_at_largest_excludes_zero": bool(excl[i]),
            "widths_pointwise_excluding_zero": int(excl.sum()),
            "rms_gap": float(np.sqrt(np.mean(e ** 2))), "rms_gap_ci95": [float(v) for v in np.percentile(rms_d, [2.5, 97.5])],
            "largest_abs_gap_reselected_ci95": [float(v) for v in np.percentile(max_d, [2.5, 97.5])],
            "draws_with_undefined_width": int(np.isnan(Dv).any(1).sum()),
            "model_based": {"largest_abs_gap": mb["largest_abs_gap_supported"], "at_px": mb["at_px"], "gap_signed": mb_est,
                            "interval_at_largest": mb["interval_at_largest"]},
            "at_model_based_width": {"px": float(Gv[j]), "gap": float(e[j]), "interval": [float(plo[j]), float(phi[j])],
                                     "same_sign_as_model_based": bool(np.sign(e[j]) == np.sign(mb_est))},
            "grid_px": Gv.tolist(), "gap": e.tolist(), "lo": plo.tolist(), "hi": phi.tolist()}
    o = res["observers"]
    lead = max("AB", key=lambda R: o[R]["model_based"]["largest_abs_gap"])
    res["rule"] = {"observer_with_larger_model_based_gap": lead,
                   "same_sign": o[lead]["at_model_based_width"]["same_sign_as_model_based"],
                   "interval_excludes_zero_at_own_largest": o[lead]["interval_at_largest_excludes_zero"],
                   "supported": bool(o[lead]["at_model_based_width"]["same_sign_as_model_based"] and o[lead]["interval_at_largest_excludes_zero"])}
    res["larger_model_free_largest_gap"] = max(o[R]["largest_abs_gap"] for R in "AB")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--quick", action="store_true", help="STARE only, 20 resamples")
    a = ap.parse_args()
    if a.quick:
        a.sets, a.boot = "stare", 20
    sets = tuple(a.sets.split(","))
    out = {"seed": RB.SEED, "boot": a.boot, "sets": {}}
    lines = []
    for s in sets:
        r = out["sets"][s] = analyse(s, a.boot, "_quick" if a.quick else "")
        c = r["checks"]
        lines.append(f"CHECK OK {s}: binned curves vs table7_retina.py max |diff| {max(c['cp_A_vs_real_boot_max_abs_diff'], c['cp_B_vs_real_boot_max_abs_diff']):.1e}; "
                     f"instrumental estimator code paths {c['ti_code_paths_max_abs_diff']:.1e} (instrument_check compared: {c['instrument_check_compared']}); "
                     f"limiting case {c['limiting_case_max_abs']:.1e}")
        for R in "AB":
            e = r["observers"][R]
            lines.append(f"  {s:9s} {R} ({e['rater']}): largest |gap| {e['largest_abs_gap']:.2f} px ({e['largest_gap_signed']:+.2f}) at {e['at_px']:.2f} px "
                         f"[{e['interval_at_largest'][0]:+.2f}, {e['interval_at_largest'][1]:+.2f}]; pointwise excl. zero at "
                         f"{e['widths_pointwise_excluding_zero']}/{e['evaluated_widths']} widths (supported {e['supported_widths']}); RMS {e['rms_gap']:.2f} "
                         f"[{e['rms_gap_ci95'][0]:.2f}, {e['rms_gap_ci95'][1]:.2f}]; re-selected max [{e['largest_abs_gap_reselected_ci95'][0]:.2f}, "
                         f"{e['largest_abs_gap_reselected_ci95'][1]:.2f}]; "
                         f"at model-based width {e['at_model_based_width']['px']:.2f} px: {e['at_model_based_width']['gap']:+.2f} "
                         f"(model-based {e['model_based']['gap_signed']:+.2f} at {e['model_based']['at_px']:.2f})")
        lines.append(f"  {s:9s} RULE: observer {r['rule']['observer_with_larger_model_based_gap']}, same sign {r['rule']['same_sign']}, "
                     f"interval excludes zero {r['rule']['interval_excludes_zero_at_own_largest']} -> supported {r['rule']['supported']}")
    n = sum(out["sets"][s]["rule"]["supported"] for s in sets)
    big = [out["sets"][s]["larger_model_free_largest_gap"] for s in sets]
    out["rule"] = {"supported_n": int(n), "supported_on_at_least_3": bool(n >= 3),
                   "model_free_range_px": f"{min(big):.1f}--{max(big):.1f}", "per_dataset_larger_gap_px": dict(zip(sets, big))}
    lines.append(f"RULE: supported on {n} of {len(sets)} datasets; at least 3: {n >= 3}; "
                 f"range of the larger model-free largest gap per dataset {min(big):.1f}-{max(big):.1f} px")
    stem = "retina_model_free" + ("_quick" if a.quick else "")
    paths.results_file(stem + ".json").write_text(json.dumps(out, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
