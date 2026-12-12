"""Conditioning of the combination's covariance and a reduced-image sensitivity in the phantom.

Part 1. Every phantom cell of Table 1 (seeds 2000, 20 blocks, six curvatures, five regimes): the covariance Sigma of
the instrumental estimator's 15 bin means by the code path of estimators._gs (300 image-bootstrap draws, seed 0, bin
edges fixed): condition number, smallest eigenvalue, lambda. Check (stop on failure): the rebuilt combination equals
the cached curve to 1e-12.
Part 2. The image subsets of experiments/table5_robustness.py (first 6 or 12 images of each block, and all 24; blocks
0-9, curvatures -1.0, +0.5, +1.5, realistic regimes; cached curves of the instrumental estimator and the near-Gaussian
model). The combination with
  estimated  the covariance as estimated (the estimator of the article)
  diag       its diagonal
  lw         Ledoit-Wolf (2004) shrinkage toward a scaled identity, computed from the 300 bootstrap draws
  bins8      8 instead of 15 instrument bins (and p - 2 = 6)
Scored: RMSE over the supported range against the own-sample and the population target, gain over the 15-bin
instrumental estimator, median lambda and condition number, paired block bootstrap (10 blocks, 10,000 draws, seed 0).
Reading: the covariance estimate explains part of the loss of gain with few images when a variant has a 12-image
own-sample gain above 3% in at least 3 of the 4 realistic regimes.
Checks: the estimated variant reproduces the cached subset curves to 1e-12; the Ledoit-Wolf code against its defining
formula evaluated by a second, loop-based computation on random data.
Output: <results>/combination_covariance.{json,txt}.
Usage: python experiments/text_combination_covariance.py [--jobs N] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, blocks 0-1 in both parts (after table1_phantom_accuracy.py --quick and
           table5_robustness.py fit --quick).
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import truth as NT  # noqa: E402
from truth import GRID  # noqa: E402
import estimators as E  # noqa: E402
import paths  # noqa: E402

REGIMES = {"1.05/0.50": "_mA1.05_mB0.50", "0.93/0.66": "_mA0.93_mB0.66", "1.52/0.76": "_mA1.52_mB0.76",
           "1.20/1.20": "_mA1.20_mB1.20", "1.7/0.1": ""}
REAL4 = ("1.05/0.50", "0.93/0.66", "1.52/0.76", "1.20/1.20")
CURVS = ("-1.0", "-0.5", "+0.0", "+0.5", "+1.0", "+1.5")
SEED0, NBLK, NBOOT = 2000, 20, 10_000
CURVS_SUB, NBLK_SUB = ("-1.0", "+0.5", "+1.5"), 10
CACHE = paths.CACHE
FITS, EST = CACHE / "fits", CACHE / "est"
VARIANTS = ("estimated", "diag", "lw", "bins8")


def cf(tag, c, b):
    return CACHE / "curv" / f"s{SEED0}{tag}_c{c}_b{b}.npz"


def ci(d, idx):
    return [float(v) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]


def ledoit_wolf(X):
    """Ledoit and Wolf (2004), eq. (14) estimator: S* = (beta^2/delta^2) m I + (alpha^2/delta^2) S with the sample quantities of their
    Section 3.3 (X: n draws x p, centred here)."""
    n, p = X.shape
    Z = X - X.mean(0)
    S = Z.T @ Z / n
    m = np.trace(S) / p
    d2 = np.sum((S - m * np.eye(p)) ** 2) / p
    bb = sum(np.sum((np.outer(z, z) - S) ** 2) / p for z in Z) / n ** 2
    beta2 = min(bb, d2)
    return beta2 / d2 * m * np.eye(p) + (d2 - beta2) / d2 * S


def boot(px, nb):
    tri, k = E._ti_bins(px, nb=nb)
    xA, d, img = px["A"][tri], (px["S"] - px["A"])[tri], px["img"][tri].astype(int)
    xb, X = E._bin_means(k, xA, d, nb=nb)
    rng = np.random.default_rng(0)
    ids = np.unique(img)
    D = np.array([E._bin_means(k, xA, d, np.bincount(rng.choice(len(ids), len(ids)), minlength=len(ids))[np.searchsorted(ids, img)].astype(float), nb=nb)[1]
                  for _ in range(300)])
    return xb, X, D


def combine(xb, X, Y, S, nb):
    r = X - Y
    Q = float(r @ np.linalg.solve(S + 1e-9 * np.eye(nb), r))
    lam = max(0.0, 1.0 - (nb - 2) / Q) if Q > 0 else 0.0
    return E.on_grid(xb, Y + lam * r), lam


def part1(a):
    tag, c, b = a
    f = cf(tag, c, b)
    px = NT.cell_points(f)
    xb, X, D = boot(px, 15)
    S = np.cov(D.T)
    ev = np.linalg.eigvalsh(S)
    cur, lam = combine(xb, X, np.interp(xb, GRID, np.load(EST / f"{f.stem}__mem2_30.npy")), S, 15)
    return a, {"cond": float(ev[-1] / ev[0]), "min_eig": float(ev[0]), "lam": lam,
               "err": float(np.max(np.abs(cur - np.load(EST / f"{f.stem}__gs_mem2_30.npy"))))}


def pop_truth(tag, c, b, nblk):
    """Population truth on A's scale: the stored curve of experiments/table2_robust_truth.py when present, otherwise the
    same computation here (60 bins of the true width pooled over the other blocks)."""
    f = FITS / f"truth_{cf(tag, c, b).stem}.npz"
    if f.exists():
        return np.load(f)["A_pop_mean"]
    oth = [NT.cell_points(cf(tag, c, k)) for k in range(nblk) if k != b]
    return NT.truth_curves(*NT.pool(oth, "A"), 60, kinds=("mean",))["mean"]


def part2(a):
    tag, c, b, kimg, nblk = a
    f = cf(tag, c, b)
    px = NT.cell_points(f)
    stem = f.stem if kimg == 24 else f"rob_k{kimg}_{f.stem}"
    if kimg < 24:
        m = px["img"] < kimg
        px = {k: v[m] for k, v in px.items()}
    own = NT.truth_curves(*NT.points(px, "A"), 30, kinds=("mean",))["mean"]
    pop = pop_truth(tag, c, b, nblk)
    sup = NT.support(px, "A")
    mem = np.load(EST / f"{stem}__mem2_30.npy")
    ti = np.load(EST / f"{stem}__ti.npy")
    xb, X, D = boot(px, 15)
    S = np.cov(D.T)
    Y = np.interp(xb, GRID, mem)
    cur, lam, cond = {}, {}, {}
    for nm, Sv in (("estimated", S), ("diag", np.diag(np.diag(S))), ("lw", ledoit_wolf(D))):
        cur[nm], lam[nm] = combine(xb, X, Y, Sv, 15)
        ev = np.linalg.eigvalsh(Sv)
        cond[nm] = float(ev[-1] / ev[0])
    xb_few, X_few, D_few = boot(px, 8)
    S_few = np.cov(D_few.T)
    cur["bins8"], lam["bins8"] = combine(xb_few, X_few, np.interp(xb_few, GRID, mem), S_few, 8)
    ev = np.linalg.eigvalsh(S_few)
    cond["bins8"] = float(ev[-1] / ev[0])
    out = {"err": float(np.max(np.abs(cur["estimated"] - np.load(EST / f"{stem}__gs_mem2_30.npy"))))}
    for tg, T in (("own", own), ("pop", pop)):
        out[f"ti|{tg}"] = NT.rmse(ti, T, sup)
        for nm in cur:
            out[f"{nm}|{tg}"] = NT.rmse(cur[nm], T, sup)
    for nm in cur:
        out[f"lam_{nm}"], out[f"cond_{nm}"] = lam[nm], cond[nm]
    return a[:4], out


def lw_check():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 6)) @ rng.normal(size=(6, 6))
    n, p = X.shape
    Z = X - X.mean(0)
    S = np.zeros((p, p))
    for z in Z:
        S += np.outer(z, z) / n
    m = sum(S[i, i] for i in range(p)) / p
    d2 = sum((S[i, j] - (m if i == j else 0)) ** 2 for i in range(p) for j in range(p)) / p
    bb = sum(sum((z[i] * z[j] - S[i, j]) ** 2 for i in range(p) for j in range(p)) / p for z in Z) / n ** 2
    beta2 = min(bb, d2)
    ref = beta2 / d2 * m * np.eye(p) + (1 - beta2 / d2) * S
    return float(np.max(np.abs(ref - ledoit_wolf(X))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, blocks 0-1 in both parts")
    a = ap.parse_args()
    regimes, real, curvs, nblk, curvs_sub, nblk_sub = REGIMES, REAL4, CURVS, NBLK, CURVS_SUB, NBLK_SUB
    if a.quick:
        regimes, real, curvs, nblk, curvs_sub, nblk_sub = {"1.05/0.50": REGIMES["1.05/0.50"]}, ("1.05/0.50",), ("+0.5",), 2, ("+0.5",), 2
    q = " --quick" if a.quick else ""
    cells_one = [(tag, c, b) for tag in regimes.values() for c in curvs for b in range(nblk)]
    cells_two = [(regimes[r], c, b, k, nblk) for r in real for c in curvs_sub for b in range(nblk_sub) for k in (6, 12, 24)]
    miss = [cf(*x).name for x in cells_one if not cf(*x).exists()]
    if miss:
        sys.exit(f"{len(miss)} phantom cells missing, e.g. {miss[:3]}; make them with sizebias/phantom/cells.py")
    miss = [cf(*x).stem for x in cells_one if not (EST / f"{cf(*x).stem}__gs_mem2_30.npy").exists()]
    if miss:
        sys.exit(f"cached curves missing for {len(miss)} cells, e.g. {miss[:2]}. Run first: python experiments/table1_phantom_accuracy.py{q}")
    miss = [x for x in cells_two if x[3] < 24 and not (EST / f"rob_k{x[3]}_{cf(*x[:3]).stem}__gs_mem2_30.npy").exists()]
    if miss:
        sys.exit(f"cached subset curves missing for {len(miss)} cells. Run first: python experiments/table5_robustness.py fit{q}")
    with Pool(a.jobs) as p:
        R_one = dict(p.map(part1, cells_one, chunksize=8))
        R_two = dict(p.map(part2, cells_two, chunksize=4))
    e1, e2, e3 = max(v["err"] for v in R_one.values()), max(v["err"] for v in R_two.values()), lw_check()
    ok = e1 <= 1e-12 and e2 <= 1e-12 and e3 <= 1e-12
    lines = [f"CHECK {'OK' if e1 <= 1e-12 else 'FAIL'}: part 1, rebuilt combination equals the cached curve in {len(R_one)} cells (max |diff| {e1:.2e})",
             f"CHECK {'OK' if e2 <= 1e-12 else 'FAIL'}: part 2, estimated variant equals the cached subset curves in {len(R_two)} cells (max |diff| {e2:.2e})",
             f"CHECK {'OK' if e3 <= 1e-12 else 'FAIL'}: Ledoit-Wolf code against a loop-based evaluation of its formula (max |diff| {e3:.2e})"]
    res = {"checks": {"part1": e1, "part2": e2, "ledoit_wolf": e3}, "part1": {}, "part2": {}}
    for r, tag in regimes.items():
        v = [R_one[(tag, c, b)] for c in curvs for b in range(nblk)]
        cd = np.array([x["cond"] for x in v])
        res["part1"][r] = {"cond_median": float(np.median(cd)), "cond_min": float(cd.min()), "cond_max": float(cd.max()),
                           "min_eig_min": float(min(x["min_eig"] for x in v)), "lam_median": float(np.median([x["lam"] for x in v]))}
        lines.append(f"part 1 {r:>10}: condition number median {np.median(cd):.0f} (range {cd.min():.0f}-{cd.max():.0f}), lambda median "
                     f"{res['part1'][r]['lam_median']:.2f}")
    idx = np.random.default_rng(0).integers(0, nblk_sub, (NBOOT, nblk_sub))
    nrule = {nm: 0 for nm in ("diag", "lw", "bins8")}
    first = cells_two[0][:4]
    for r in real:
        tag, e = regimes[r], {}
        for k in (6, 12, 24):
            B = {key: np.array([np.mean([R_two[(tag, c, b, k)][key] for c in curvs_sub]) for b in range(nblk_sub)]) for key in R_two[first] if key != "err"}
            ek = {"ti_own": float(B["ti|own"].mean()), "ti_pop": float(B["ti|pop"].mean())}
            for nm in VARIANTS:
                for tg in ("own", "pop"):
                    g = B[f"ti|{tg}"] - B[f"{nm}|{tg}"]
                    ek[f"{nm}|{tg}"] = {"gain": float(g.mean()), "ci95": ci(g, idx), "rel": float(g.mean() / B[f"ti|{tg}"].mean())}
                ek[f"{nm}_lam_median"] = float(np.median([R_two[(tag, c, b, k)][f"lam_{nm}"] for c in curvs_sub for b in range(nblk_sub)]))
                ek[f"{nm}_cond_median"] = float(np.median([R_two[(tag, c, b, k)][f"cond_{nm}"] for c in curvs_sub for b in range(nblk_sub)]))
            e[str(k)] = ek
            lines.append(f"part 2 {r:>10} {k:>2} images: own-sample gain " + ", ".join(
                f"{nm} {100 * ek[f'{nm}|own']['rel']:+.1f}% [{ek[f'{nm}|own']['ci95'][0]:+.3f}, {ek[f'{nm}|own']['ci95'][1]:+.3f}] px "
                f"(lambda {ek[f'{nm}_lam_median']:.2f}, cond {ek[f'{nm}_cond_median']:.0f})" for nm in VARIANTS))
        for nm in nrule:
            nrule[nm] += e["12"][f"{nm}|own"]["rel"] > 0.03
        res["part2"][r] = e
    explains = any(v >= 3 for v in nrule.values())
    res["rule"] = {"regimes_above_3pct_at_12_images": nrule, "estimated_regimes_above_3pct_at_12_images":
                   int(sum(res["part2"][r]["12"]["estimated|own"]["rel"] > 0.03 for r in real)), "covariance_explains_part": bool(explains)}
    lines.append(f"READING: variants with a 12-image own-sample gain above 3% (regimes of {len(real)}): {nrule}; estimated "
                 f"{res['rule']['estimated_regimes_above_3pct_at_12_images']} -> the loss of gain with few images "
                 f"{'partly reflects the covariance estimate' if explains else 'is not explained by the covariance estimate'}")
    stem = "combination_covariance_quick" if a.quick else "combination_covariance"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
