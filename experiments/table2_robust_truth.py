"""The robust model (MEM2, nu = 4) and the near-Gaussian model (nu = 30) scored against known truth in the phantom.

Inputs: the paper-experiment cells <cache>/curv/s2000<tag>_c<c>_b<b>.npz (seeds 2000, 20 blocks, curvatures
-1.0 ... +1.5, five regimes); the fitted states of experiments/table2_model_fits.py (<cache>/fits/<stem>.npz); the cached
curves of the instrumental estimator and the combination (<cache>/est/).
  truths         per regime and curvature: truth curves of every cell for the mean, the median and the t-location
                 (nu = 4), own-sample (30 bins of W) and population (60 bins pooled over the other blocks), on A's scale
                 and on the reader-average scale -> <cache>/fits/truth_<stem>.npz
  meanbin-cache  <cache>/meanbin/<stem>.npz (curves that experiments/table2_reader_average.py summary reads) from the fitted
                 states, realistic regimes
  summary        results/robust_truth.{json,txt}
Scores: supported-range RMSE (5th-95th percentile of A, or of (A + B)/2, over triple-read locations) of nu = 4,
nu = 30, the instrumental estimator and binning (on A, 12 bins; on the two-reader mean, 12 bins) against each truth;
per block the mean over the six curvatures; paired block bootstrap, 10,000 draws, seed 0.
Rule (a): nu = 4 against the robust truth within 0.03 px of nu = 30 against the mean truth (reader-average scale,
own sample) in at least 3 of the 4 realistic regimes. Large shortfall: rule (a) not met and nu = 4 no better than
binning on the two-reader mean in at least 3 of 4.
--quick: regime 1.05/0.50, curvature -1.0, blocks 0-1 (as experiments/table2_model_fits.py --quick).
Usage: python experiments/table2_robust_truth.py <cmd> [--jobs N] [--quick]
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import truth as NT  # noqa: E402
from truth import GRID  # noqa: E402
import table2_model_fits as MF  # noqa: E402
import paths  # noqa: E402
from table2_model_fits import REGIMES, CURVS, SEED0, NBLK, OUT as FITS, EST  # noqa: E402

CACHE = FITS.parent
REAL4 = ("1.05/0.50", "0.93/0.66", "1.52/0.76", "1.20/1.20")
NBOOT = 10_000
QUICK = [False]


def set_quick():
    """Smallest setting, the same cells as experiments/table2_model_fits.py --quick."""
    global REGIMES, CURVS, NBLK, REAL4
    MF.set_quick()
    REGIMES, CURVS, NBLK = MF.REGIMES, MF.CURVS, MF.NBLK
    REAL4 = tuple(REGIMES)
    QUICK[0] = True


def _pool(jobs):
    """Worker pool; spawned workers do not inherit the --quick setting, so each repeats it."""
    return Pool(jobs, initializer=set_quick if QUICK[0] else None)


def cf(tag, c, b):
    return CACHE / "curv" / f"s{SEED0}{tag}_c{c}_b{b}.npz"


def bin12(d, x):
    k = NT.qbins(x, 12)
    n = np.bincount(k, None, 12)
    return np.interp(GRID, np.bincount(k, x, 12) / n, np.bincount(k, d, 12) / n)


def truths_group(a):
    tag, c = a
    fl = [cf(tag, c, b) for b in range(NBLK)]
    if all((FITS / f"truth_{f.stem}.npz").exists() for f in fl):
        return a
    pxs = [NT.cell_points(f) for f in fl]
    for b, f in enumerate(fl):
        out = {}
        oth = [p for i, p in enumerate(pxs) if i != b]
        for sc in ("A", "avg"):
            own = NT.truth_curves(*NT.points(pxs[b], sc), 30)
            pop = NT.truth_curves(*NT.pool(oth, sc), 60)
            for k, v in own.items():
                out[f"{sc}_own_{k}"] = v
            for k, v in pop.items():
                out[f"{sc}_pop_{k}"] = v
            out[f"sup_{sc}"] = NT.support(pxs[b], sc)
        tmp = FITS / f"truth_{f.stem}.part.npz"
        np.savez_compressed(tmp, **out)
        tmp.rename(FITS / f"truth_{f.stem}.npz")
    return a


def curves(tag, c, b):
    f = cf(tag, c, b)
    z = np.load(FITS / f"{f.stem}.npz")
    px = NT.cell_points(f)
    okA, tri = px["oA"] & px["oS"], px["oA"] & px["oB"] & px["oS"]
    mean = 0.5 * (px["A"] + px["B"])
    cur = {("nu4", "A"): NT.on_grid(z["nu4_g"], z["nu4_a_S"]), ("nu30", "A"): NT.on_grid(z["nu30_g"], z["nu30_a_S"]),
           ("nu4", "avg"): NT.avg_curve(z["nu4_g"], z["nu4_a_S"], z["nu4_a_B"]),
           ("nu30", "avg"): NT.avg_curve(z["nu30_g"], z["nu30_a_S"], z["nu30_a_B"]),
           ("ti", "A"): np.load(EST / f"{f.stem}__ti.npy"), ("gs", "A"): np.load(EST / f"{f.stem}__gs_mem2_30.npy"),
           ("cp", "A"): bin12((px["S"] - px["A"])[okA], px["A"][okA]),
           ("cp", "avg"): bin12((px["S"] - mean)[tri], mean[tri])}
    return f, cur


def score_cell(a):
    tag, c, b = a
    f, cur = curves(tag, c, b)
    t = np.load(FITS / f"truth_{f.stem}.npz")
    out = {}
    for (e, sc), v in cur.items():
        sup = t[f"sup_{sc}"]
        for tg in ("own", "pop"):
            for kd in ("mean", "median", "rob"):
                out[f"{e}|{sc}|{tg}|{kd}"] = NT.rmse(v, t[f"{sc}_{tg}_{kd}"], sup)
    for sc in ("A", "avg"):
        sup = t[f"sup_{sc}"]
        r, m, md = t[f"{sc}_pop_rob"], t[f"{sc}_pop_mean"], t[f"{sc}_pop_median"]
        out[f"dist_rob_mean|{sc}"] = NT.rmse(r, m, sup)
        out[f"dist_rob_median|{sc}"] = NT.rmse(r, md, sup)
        out[f"between|{sc}"] = float(np.mean(((r - m) * (r - md) <= 0)[sup]))
    return a, out


def meanbin_cell(a):
    tag, c, b = a
    f, cur = curves(tag, c, b)
    out = CACHE / "meanbin" / f"{f.stem}.npz"
    err = float(np.max(np.abs(cur[("nu30", "A")] - np.load(EST / f"{f.stem}__mem2_30.npy"))))
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, model_A=np.load(EST / f"{f.stem}__mem2_30.npy"), model_avg=cur[("nu30", "avg")], ti=cur[("ti", "A")],
                 gs=cur[("gs", "A")], cp_A=cur[("cp", "A")], cp_mean=cur[("cp", "avg")])
    return err


def ci(d, idx):
    return [float(v) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]


def summary(jobs):
    regs = {r: tag for r, tag in REGIMES.items() if all((FITS / f"{cf(tag, c, b).stem}.npz").exists() for c in CURVS for b in range(NBLK))}
    if any(r not in regs for r in REAL4):
        sys.exit("a realistic regime is not fully fitted yet")
    pending = [(tag, c, b) for tag in regs.values() for c in CURVS for b in range(NBLK)]
    with _pool(jobs) as p:
        R = dict(p.map(score_cell, pending, chunksize=4))
    idx = np.random.default_rng(0).integers(0, NBLK, (NBOOT, NBLK))
    res = {"regimes_scored": list(regs), "regimes": {}}
    lines = []
    keys = sorted(R[pending[0]])

    def blk(tag, key):
        return np.array([np.mean([R[(tag, c, b)][key] for c in CURVS]) for b in range(NBLK)])

    for r, tag in regs.items():
        B = {k: blk(tag, k) for k in keys}
        e = {k: float(v.mean()) for k, v in B.items()}
        d = B["nu4|avg|own|rob"] - B["nu30|avg|own|mean"]
        e["nu4rob_minus_nu30mean|avg|own"] = {"mean": float(d.mean()), "ci95": ci(d, idx)}
        d = B["nu4|A|own|rob"] - B["nu30|A|own|mean"]
        e["nu4rob_minus_nu30mean|A|own"] = {"mean": float(d.mean()), "ci95": ci(d, idx)}
        d = B["cp|avg|own|mean"] - B["nu4|avg|own|rob"]
        e["cpmean_minus_nu4rob|avg|own"] = {"mean": float(d.mean()), "ci95": ci(d, idx), "blocks_positive": int((d > 0).sum())}
        e["rule_a"] = bool(e["nu4|avg|own|rob"] <= e["nu30|avg|own|mean"] + 0.03)
        e["nu4_not_better_than_cp_mean"] = bool(e["nu4|avg|own|rob"] >= e["cp|avg|own|mean"])
        res["regimes"][r] = e
        lines.append(f"{r:>10} avg scale, own: nu4 vs robust {e['nu4|avg|own|rob']:.3f} (vs median {e['nu4|avg|own|median']:.3f}, vs mean "
                     f"{e['nu4|avg|own|mean']:.3f}); nu30 vs mean {e['nu30|avg|own|mean']:.3f} (vs robust {e['nu30|avg|own|rob']:.3f}); "
                     f"binned on mean vs mean {e['cp|avg|own|mean']:.3f}; rule (a) {e['rule_a']}")
        lines.append(f"{'':>10} A scale, own:   nu4 vs robust {e['nu4|A|own|rob']:.3f} (vs mean {e['nu4|A|own|mean']:.3f}); nu30 vs mean "
                     f"{e['nu30|A|own|mean']:.3f}; instrumental vs mean {e['ti|A|own|mean']:.3f} (vs robust {e['ti|A|own|rob']:.3f}); "
                     f"binned on A {e['cp|A|own|mean']:.3f}")
        lines.append(f"{'':>10} pop: nu4 vs robust avg {e['nu4|avg|pop|rob']:.3f}, A {e['nu4|A|pop|rob']:.3f}; nu30 vs mean avg "
                     f"{e['nu30|avg|pop|mean']:.3f}, A {e['nu30|A|pop|mean']:.3f} | truths (pop): robust-mean {e['dist_rob_mean|A']:.3f} (A) "
                     f"{e['dist_rob_mean|avg']:.3f} (avg), robust-median {e['dist_rob_median|A']:.3f} (A) {e['dist_rob_median|avg']:.3f} (avg); "
                     f"robust between median and mean at {100 * e['between|A']:.0f}% (A) {100 * e['between|avg']:.0f}% (avg) of widths")
    na = sum(res["regimes"][r]["rule_a"] for r in REAL4)
    nl = sum(res["regimes"][r]["nu4_not_better_than_cp_mean"] for r in REAL4)
    res["rule"] = {"a_regimes": int(na), "a_met": bool(na >= 3), "large_regimes": int(nl),
                   "large_shortfall": bool(na < 3 and nl >= 3),
                   "between_median_and_mean_holds": bool(all(min(res["regimes"][r]["between|A"], res["regimes"][r]["between|avg"]) >= 0.95 for r in REAL4))}
    lines.append(f"RULE (a): met in {na} of {len(REAL4)} realistic regimes -> {'MET' if na >= 3 else 'NOT MET'}; large shortfall "
                 f"(nu4 no better than binning on the mean in >= 3 of 4): {nl} of 4 -> {res['rule']['large_shortfall']}; "
                 f"'between the median and the mean' holds: {res['rule']['between_median_and_mean_holds']}")
    stem = "robust_truth_quick" if QUICK[0] else "robust_truth"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["truths", "meanbin-cache", "summary"])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature -1.0, blocks 0-1")
    a = ap.parse_args()
    if a.quick:
        set_quick()
    if a.cmd == "truths":
        groups = [(t, c) for t in REGIMES.values() for c in CURVS]
        with _pool(a.jobs) as p:
            for i, g in enumerate(p.imap_unordered(truths_group, groups), 1):
                print(f"truths {i}/{len(groups)} {g}", flush=True)
    elif a.cmd == "meanbin-cache":
        with _pool(a.jobs) as p:
            err = max(p.map(meanbin_cell, [(REGIMES[r], c, b) for r in REAL4 for c in CURVS for b in range(NBLK)], chunksize=8))
        print(f"CHECK {'OK' if err <= 1e-9 else 'FAIL'}: refitted nu = 30 curve equals the cached curve (max |diff| {err:.2e})")
        sys.exit(0 if err <= 1e-9 else 1)
    else:
        sys.exit(0 if summary(a.jobs) else 1)


if __name__ == "__main__":
    main()
