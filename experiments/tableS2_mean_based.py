"""Two further mean-based comparators on reader A's scale in the phantom.

Inputs: the phantom cells of the four realistic regimes (seeds 2000, 20 blocks, six curvatures); the cached curves of
the instrumental estimator and the combination; the truth curves of experiments/table2_robust_truth.py.
Comparators, 12 quantile bins each, each bin placed at its mean of A:
  ba       Bland-Altman type: S - A binned on (S + A)/2, over locations read by A and S
  meanAB   S - A binned on the two-reader mean (A + B)/2, over triple-read locations
Scored on the supported range against the own-sample and the population target, with paired block-bootstrap intervals
(10,000 draws, seed 0) of each comparator minus the instrumental estimator and minus the combination.
Check: with the binning variable set to A the code returns binning on A, compared with the result of
experiments/tableS2_common_support.py.
Output: <results>/mean_based.{json,txt}.
Usage: python experiments/tableS2_mean_based.py [--jobs N] [--quick]
  --quick: regime 1.05/0.50, curvature -1.0, blocks 0-1 (after python experiments/tableS2_common_support.py --quick).
"""
import argparse, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import truth as NT  # noqa: E402
import table2_robust_truth as RT  # noqa: E402
from table2_robust_truth import cf, ci, NBOOT, FITS, EST  # noqa: E402
import paths  # noqa: E402


def binplace(d, v, x, nb=12):
    k = NT.qbins(v, nb)
    n = np.bincount(k, None, nb)
    return NT.on_grid(np.bincount(k, x, nb) / n, np.bincount(k, d, nb) / n)


def cell(a):
    tag, c, b = a
    f = cf(tag, c, b)
    px = NT.cell_points(f)
    t = np.load(FITS / f"truth_{f.stem}.npz")
    okA, tri = px["oA"] & px["oS"], px["oA"] & px["oB"] & px["oS"]
    d = px["S"] - px["A"]
    cur = {"ba": binplace(d[okA], 0.5 * (px["S"] + px["A"])[okA], px["A"][okA]),
           "meanAB": binplace(d[tri], 0.5 * (px["A"] + px["B"])[tri], px["A"][tri]),
           "cp_A_check": binplace(d[okA], px["A"][okA], px["A"][okA]),
           "ti": np.load(EST / f"{f.stem}__ti.npy"), "gs": np.load(EST / f"{f.stem}__gs_mem2_30.npy")}
    return a, {f"{e}|{tg}": NT.rmse(v, t[f"A_{tg}_mean"], t["sup_A"]) for e, v in cur.items() for tg in ("own", "pop")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature -1.0, blocks 0-1")
    a = ap.parse_args()
    if a.quick:
        RT.set_quick()
    REAL4, CURVS, NBLK, REGIMES = RT.REAL4, RT.CURVS, RT.NBLK, RT.REGIMES
    q = " --quick" if a.quick else ""
    fc = paths.RESULTS / ("common_support_quick.json" if a.quick else "common_support.json")
    if not fc.exists():
        sys.exit(f"{fc} not found. Run first: python experiments/tableS2_common_support.py{q}")
    common = json.loads(fc.read_text())["regimes"]
    pending = [(REGIMES[r], c, b) for r in REAL4 for c in CURVS for b in range(NBLK)]
    with RT._pool(a.jobs) as p:
        R = dict(p.map(cell, pending, chunksize=8))
    idx = np.random.default_rng(0).integers(0, NBLK, (NBOOT, NBLK))
    res, lines, worst = {"regimes": {}}, [], 0.0
    for r in REAL4:
        tag = REGIMES[r]
        B = {k: np.array([np.mean([R[(tag, c, b)][k] for c in CURVS]) for b in range(NBLK)]) for k in R[pending[0]]}
        e = {k: float(v.mean()) for k, v in B.items()}
        for cmp_ in ("ba", "meanAB"):
            for ref in ("ti", "gs"):
                for tg in ("own", "pop"):
                    d = B[f"{cmp_}|{tg}"] - B[f"{ref}|{tg}"]
                    e[f"{cmp_}_minus_{ref}|{tg}"] = {"mean": float(d.mean()), "ci95": ci(d, idx), "blocks_positive": int((d > 0).sum())}
        worst = max(worst, abs(e["cp_A_check|own"] - common[r]["cp_A|own|supported"]), abs(e["cp_A_check|pop"] - common[r]["cp_A|pop|supported"]))
        res["regimes"][r] = e
        lines.append(f"{r:>10} own: Bland-Altman type {e['ba|own']:.3f}, binned on the two-reader mean (A's scale) {e['meanAB|own']:.3f}, "
                     f"instrumental {e['ti|own']:.3f}, combination {e['gs|own']:.3f}; meanAB - instrumental {e['meanAB_minus_ti|own']['mean']:+.3f} "
                     f"[{e['meanAB_minus_ti|own']['ci95'][0]:+.3f}, {e['meanAB_minus_ti|own']['ci95'][1]:+.3f}]; BA - instrumental "
                     f"{e['ba_minus_ti|own']['mean']:+.3f} [{e['ba_minus_ti|own']['ci95'][0]:+.3f}, {e['ba_minus_ti|own']['ci95'][1]:+.3f}] | pop: "
                     f"BA {e['ba|pop']:.3f}, meanAB {e['meanAB|pop']:.3f}, instrumental {e['ti|pop']:.3f}, combination {e['gs|pop']:.3f}")
    res["check_cpA"] = worst
    lines.insert(0, f"CHECK {'OK' if worst <= 1e-12 else 'FAIL'}: with the binning variable set to A the code returns binning on A (max |diff| {worst:.2e})")
    stem = "mean_based_quick" if a.quick else "mean_based"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if worst <= 1e-12 else 1)


if __name__ == "__main__":
    main()
