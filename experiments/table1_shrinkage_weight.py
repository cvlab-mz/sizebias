"""The shrinkage weight lambda of the combination in the phantom cells of Table 1.

Cells: seeds 2000, 20 blocks, six curvatures, five regimes (sizebias/phantom/cells.py), with the cached curves of
experiments/table1_phantom_accuracy.py. lambda = max(0, 1 - (p - 2)/Q) is recomputed by the code path of
estimators._gs (same bins, same 300-draw image bootstrap with seed 0, the model from the cached mem2_30 curve). No
model is refitted. lambda is the weight on the instrumental estimator.
Checks (stop on failure): the rebuilt combination curve equals the cached gs_mem2_30 curve to 1e-12 in every cell;
limiting cases: a model equal to the instrumental estimator gives lambda = 0, a model far from it gives lambda near 1.
Output: <results>/shrinkage_weight.{json,txt}: per regime the median, quartiles, range and the shares of cells with
lambda = 0, above 0.9 and below 0.5.
Usage: python experiments/table1_shrinkage_weight.py [--jobs N] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, blocks 0-1 (after python experiments/table1_phantom_accuracy.py --quick).
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import estimators as E  # noqa: E402
from regime_grid import GRID  # noqa: E402
import paths  # noqa: E402

REGIMES = {"1.7/0.1": "", "1.05/0.50": "_mA1.05_mB0.50", "0.93/0.66": "_mA0.93_mB0.66",
           "1.52/0.76": "_mA1.52_mB0.76", "1.20/1.20": "_mA1.20_mB1.20"}
CURVS = ("-1.0", "-0.5", "+0.0", "+0.5", "+1.0", "+1.5")
SEED0, NBLK, NB = 2000, 20, E.NB
EST = SC.CACHE / "est"


def lam_of(X, Y, S):
    r = X - Y
    Q = float(r @ np.linalg.solve(S + 1e-9 * np.eye(NB), r))
    return (max(0.0, 1.0 - (NB - 2) / Q) if Q > 0 else 0.0), Q


def cell(f):
    px, _, _ = SC.load(f)
    tri, k = E._ti_bins(px)
    xA, d, img = px["A"][tri], (px["S"] - px["A"])[tri], px["img"][tri].astype(int)
    xb, X = E._bin_means(k, xA, d)
    rng = np.random.default_rng(0)
    ids = np.unique(img)
    boots = []
    for _ in range(300):
        w = np.bincount(rng.choice(len(ids), len(ids)), minlength=len(ids))[np.searchsorted(ids, img)].astype(float)
        boots.append(E._bin_means(k, xA, d, w)[1])
    S = np.cov(np.array(boots).T)
    Y = np.interp(xb, GRID, np.load(EST / f"{f.stem}__mem2_30.npy"))
    lam, Q = lam_of(X, Y, S)
    cur = E.on_grid(xb, Y + lam * (X - Y))
    err = float(np.max(np.abs(cur - np.load(EST / f"{f.stem}__gs_mem2_30.npy"))))
    lam_equal, _ = lam_of(X, X.copy(), S)          # limiting case: model equal to the instrumental estimator
    lam_far, _ = lam_of(X, X + 1e3, S)             # limiting case: model far from the instrumental estimator
    return f.stem, lam, Q, err, lam_equal, lam_far


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, blocks 0-1")
    a = ap.parse_args()
    regimes, curvs, nblk = REGIMES, CURVS, NBLK
    if a.quick:
        regimes, curvs, nblk = {"1.05/0.50": REGIMES["1.05/0.50"]}, ("+0.5",), 2
    files = {(r, c, b): SC.CACHE / "curv" / f"s{SEED0}{tag}_c{c}_b{b}.npz"
             for r, tag in regimes.items() for c in curvs for b in range(nblk)}
    miss = [f.name for f in files.values() if not f.exists()]
    if miss:
        sys.exit(f"{len(miss)} phantom cells missing, e.g. {miss[:3]}; make them with sizebias/phantom/cells.py")
    miss = [f.stem for f in files.values() if not (EST / f"{f.stem}__gs_mem2_30.npy").exists()]
    if miss:
        sys.exit(f"cached curves missing for {len(miss)} cells, e.g. {miss[:2]}. Run first: python experiments/table1_phantom_accuracy.py"
                 + (" --quick" if a.quick else ""))
    with Pool(a.jobs) as p:
        out = {s: v for s, *v in p.map(cell, sorted(set(files.values())))}
    worst = max(v[2] for v in out.values())
    if worst > 1e-12:
        sys.exit(f"CHECK FAIL: rebuilt combination differs from the cached curve by {worst:.3g}")
    if max(v[3] for v in out.values()) != 0.0 or min(v[4] for v in out.values()) < 0.999:
        sys.exit("CHECK FAIL: limiting cases")
    res = {"cells": len(out), "max_abs_diff_vs_cached_gs": worst,
           "limit_checks": {"lambda_when_model_equals_instrument_max": max(v[3] for v in out.values()),
                            "lambda_when_model_far_min": min(v[4] for v in out.values())}, "regimes": {}}
    lines = [f"CHECK OK: {len(out)} cells, rebuilt combination equals the cached gs_mem2_30 curve (max |diff| {worst:.2e})",
             "CHECK OK: lambda = 0 when the model equals the instrumental estimator; lambda > 0.999 when the model is far"]
    for r in regimes:
        lam = np.array([out[files[(r, c, b)].stem][0] for c in curvs for b in range(nblk)])
        blk = np.array([np.mean([out[files[(r, c, b)].stem][0] for c in curvs]) for b in range(nblk)])
        q = np.percentile(lam, [25, 50, 75])
        res["regimes"][r] = {"cells": int(len(lam)), "median": float(q[1]), "q25": float(q[0]), "q75": float(q[2]),
                             "mean": float(lam.mean()), "share_zero": float(np.mean(lam == 0)),
                             "share_above_0.9": float(np.mean(lam > 0.9)), "share_below_0.5": float(np.mean(lam < 0.5)),
                             "min": float(lam.min()), "max": float(lam.max()), "block_mean_min": float(blk.min()),
                             "block_mean_max": float(blk.max())}
        e = res["regimes"][r]
        lines.append(f"{r:>10}: lambda median {e['median']:.2f} [IQR {e['q25']:.2f}, {e['q75']:.2f}], mean {e['mean']:.2f}, "
                     f"range {e['min']:.2f}-{e['max']:.2f}; lambda = 0 in {100 * e['share_zero']:.1f}% of cells, "
                     f"> 0.9 in {100 * e['share_above_0.9']:.1f}%, < 0.5 in {100 * e['share_below_0.5']:.1f}%")
    stem = "shrinkage_weight_quick" if a.quick else "shrinkage_weight"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
