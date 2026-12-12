"""Bin-count sensitivity in the phantom, and the shrinkage weight against the number of images.

bins   The cells of Table 1 (seeds 2000, 20 blocks, six curvatures, four realistic regimes). The instrumental
       estimator with 8, 10, 15, 20 and 30 instrument bins; the combination with the same number of bins (cached
       near-Gaussian curve, 300-draw image bootstrap of the covariance, seed 0, as estimators._gs); binning on reader A
       with 8, 12 and 16 bins. RMSE against the own-sample target over the supported range, mean over curvatures
       within a block and over blocks. No model is refitted.
       Check: 15 bins reproduce the cached curves of the instrumental estimator and the combination (1e-12).
lam    Median shrinkage weight with 6, 12 and 24 images per block (10 blocks, three curvatures, four realistic
       regimes; the subsets and cached near-Gaussian curves of experiments/table5_robustness.py).
       Check: the rebuilt combination equals the cached curve (1e-12).
Output: <results>/bin_count.{json,txt}.
Usage: python experiments/text_bin_count.py [--jobs N] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, blocks 0-1 in both parts (after table1_phantom_accuracy.py --quick and
           table5_robustness.py fit --quick).
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import estimators as E  # noqa: E402
import table5_robustness as ROB  # noqa: E402
from regime_grid import GRID  # noqa: E402
from table1_phantom_accuracy import REGIMES, REALISTIC  # noqa: E402
import paths  # noqa: E402

CURVS = ("-1.0", "-0.5", "+0.0", "+0.5", "+1.0", "+1.5")
SEED0, NBLK = 2000, 20
EST = SC.CACHE / "est"
TI_BINS, CP_BINS = (8, 10, 15, 20, 30), (8, 12, 16)
RT = {r: t for r, t in REGIMES.items() if r in REALISTIC}


def ti_gs(px, y30, nb):
    """Instrumental estimator and combination with nb bins (estimators.ti and estimators._gs with NB = nb); also lambda."""
    tri, k = E._ti_bins(px, nb=nb)
    xA, d, img = px["A"][tri], (px["S"] - px["A"])[tri], px["img"][tri].astype(int)
    xb, X = E._bin_means(k, xA, d, nb=nb)
    rng = np.random.default_rng(0)
    ids = np.unique(img)
    boots = []
    for _ in range(300):
        w = np.bincount(rng.choice(len(ids), len(ids)), minlength=len(ids))[np.searchsorted(ids, img)].astype(float)
        boots.append(E._bin_means(k, xA, d, w, nb=nb)[1])
    S = np.cov(np.array(boots).T)
    Y = np.interp(xb, GRID, y30)
    r = X - Y
    Q = float(r @ np.linalg.solve(S + 1e-9 * np.eye(nb), r))
    lam = max(0.0, 1.0 - (nb - 2) / Q) if Q > 0 else 0.0
    return E.on_grid(xb, X), E.on_grid(xb, Y + lam * r), lam


def cp_A(px, nb):
    ok = px["oA"] & px["oS"]
    x, d = px["A"][ok], (px["S"] - px["A"])[ok]
    q = np.quantile(x, np.linspace(0, 1, nb + 1))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, nb - 1)
    n = np.bincount(k, None, nb)
    xs, ys = np.bincount(k, x, nb) / n, np.bincount(k, d, nb) / n
    o = np.argsort(xs)
    return np.interp(GRID, xs[o], ys[o])


def bins_cell(a):
    """RMSE of every variant in one cell, and the difference of the 15-bin curves from the cached ones."""
    tag, c, b = a
    f = SC.CACHE / "curv" / f"s{SEED0}{tag}_c{c}_b{b}.npz"
    px, tg, sup = SC.load(f)
    y30 = np.load(EST / f"{f.stem}__mem2_30.npy")

    def rm(cur):
        return float(np.sqrt(np.mean((cur - tg["A"])[sup] ** 2)))

    out, worst = {}, 0.0
    for nb in TI_BINS:
        t, g, _ = ti_gs(px, y30, nb)
        if nb == 15:
            worst = max(float(np.max(np.abs(t - np.load(EST / f"{f.stem}__ti.npy")))),
                        float(np.max(np.abs(g - np.load(EST / f"{f.stem}__gs_mem2_30.npy")))))
        out[f"ti{nb}"], out[f"gs{nb}"] = rm(t), rm(g)
    for nb in CP_BINS:
        out[f"cp{nb}"] = rm(cp_A(px, nb))
    return a, out, worst


def lam_cell(a):
    tag, c, b, kimg = a
    f = SC.CACHE / "curv" / f"s{SEED0}{tag}_c{c:+.1f}_b{b}.npz"
    if kimg == 24:
        px, stem = SC.load(f)[0], f.stem
    else:
        px, stem = ROB._subset_load(f, kimg)[0], f"rob_k{kimg}_{f.stem}"
    _, g, lam = ti_gs(px, np.load(EST / f"{stem}__mem2_30.npy"), 15)
    return a, lam, float(np.max(np.abs(g - np.load(EST / f"{stem}__gs_mem2_30.npy"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, blocks 0-1 in both parts")
    a = ap.parse_args()
    regimes, curvs, nblk, curvs_sub, nblk_sub = RT, CURVS, NBLK, ROB.CURVS, ROB.NB
    if a.quick:
        regimes, curvs, nblk, curvs_sub, nblk_sub = {"1.05/0.50": RT["1.05/0.50"]}, ("+0.5",), 2, (0.5,), 2
    q = " --quick" if a.quick else ""
    cells_bins = [(tag, c, b) for tag in regimes.values() for b in range(nblk) for c in curvs]
    cells_lam = [(tag, c, b, k) for k in (6, 12, 24) for tag in regimes.values() for c in curvs_sub for b in range(nblk_sub)]
    miss = [x for x in cells_bins if not (EST / f"s{SEED0}{x[0]}_c{x[1]}_b{x[2]}__gs_mem2_30.npy").exists()]
    if miss:
        sys.exit(f"cells or cached curves missing for {len(miss)} cells. Make the cells with sizebias/phantom/cells.py, then run: "
                 f"python experiments/table1_phantom_accuracy.py{q}")
    miss = [x for x in cells_lam if x[3] < 24 and not (EST / f"rob_k{x[3]}_s{SEED0}{x[0]}_c{x[1]:+.1f}_b{x[2]}__gs_mem2_30.npy").exists()]
    if miss:
        sys.exit(f"cached subset curves missing for {len(miss)} cells. Run first: python experiments/table5_robustness.py fit{q}")
    with Pool(a.jobs) as p:
        RB = p.map(bins_cell, cells_bins, chunksize=4)
        RL = p.map(lam_cell, cells_lam, chunksize=4)
    w_bins, w_lam = max(w for _, _, w in RB), max(w for _, _, w in RL)
    cellres = {k: v for k, v, _ in RB}
    R = {}
    for r, tag in regimes.items():
        keys = [f"ti{nb}" for nb in TI_BINS] + [f"gs{nb}" for nb in TI_BINS] + [f"cp{nb}" for nb in CP_BINS]
        blk = {k: [float(np.mean([cellres[(tag, c, b)][k] for c in curvs])) for b in range(nblk)] for k in keys}
        R[r] = {k: float(np.mean(v)) for k, v in blk.items()}
        for nb in TI_BINS:
            R[r][f"gain{nb}_pct"] = 100 * (R[r][f"ti{nb}"] - R[r][f"gs{nb}"]) / R[r][f"ti{nb}"]
    lam = {k: v for k, v, _ in RL}
    Lm = {}
    for kimg in (6, 12, 24):
        Lm[kimg] = {}
        for r, tag in regimes.items():
            L = [lam[(tag, c, b, kimg)] for c in curvs_sub for b in range(nblk_sub)]
            Lm[kimg][r] = {"median": float(np.median(L)), "share_zero": float(np.mean(np.array(L) == 0)), "cells": len(L)}
    res = {"bins": R, "lambda_by_images": Lm, "check_15_bins_max_abs_diff": w_bins, "check_lambda_curves_max_abs_diff": w_lam}
    lines = []
    for r in regimes:
        lines.append(f"{r:>10}: RMSE (px) instrumental " + " ".join(f"{nb}: {R[r][f'ti{nb}']:.3f}" for nb in TI_BINS) + "; combination " +
                     " ".join(f"{nb}: {R[r][f'gs{nb}']:.3f}" for nb in TI_BINS) + "; gain % " + " ".join(f"{nb}: {R[r][f'gain{nb}_pct']:+.1f}" for nb in TI_BINS) +
                     "; binned on A " + " ".join(f"{nb}: {R[r][f'cp{nb}']:.3f}" for nb in CP_BINS))
    for kimg in (6, 12, 24):
        lines.append(f"lambda with {kimg} images: " + "; ".join(f"{r} median {Lm[kimg][r]['median']:.2f} (zero in {100 * Lm[kimg][r]['share_zero']:.0f}%)" for r in regimes))
    ok = w_bins <= 1e-12 and w_lam <= 1e-12
    lines.append(f"CHECK {'OK' if ok else 'FAIL'}: 15 bins reproduce the cached curves (max |diff| {w_bins:.1e}); rebuilt combinations of the image subsets equal the cached curves ({w_lam:.1e})")
    stem = "bin_count_quick" if a.quick else "bin_count"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
