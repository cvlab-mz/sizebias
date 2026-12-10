"""Recovery of the readers' noise and detection curves in the phantom (sizebias/phantom/noise_detection.py) on the seed-2000
blocks.

Per block, RMSE averaged over curvatures -1.0, +0.5, +1.5. Gain = baseline RMSE - model RMSE. Paired block bootstrap
(10,000 draws, seed 0), percentile 95% intervals, per regime, curve, reader and reader average.
Criterion per realistic regime: lower bound of the reader-averaged gain above 0, for noise (robust truth) over
ti_grubbs and for detection over naive_rate.
Input: the cells of sizebias/phantom/cells.py (seeds 2000, 20 blocks, curvatures -1.0, +0.5, +1.5, five regimes).
Usage: python experiments/table4_curve_recovery.py [--seed 2000] [--blocks 20] [--jobs 7] [--out PATH] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, 2 blocks
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import noise_detection as CR  # noqa: E402
from table1_phantom_accuracy import REGIMES, REALISTIC, NBOOT, interval  # noqa: E402
import paths  # noqa: E402

CURVS = (-1.0, 0.5, 1.5)
# (result key prefix, baseline, is primary)
COMPARISONS = [("noise_rsd", "ti_grubbs", True), ("noise_rsd", "const_grubbs", False),
               ("noise_sd", "ti_grubbs", False), ("noise_sd", "const_grubbs", False),
               ("det", "naive_rate", True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--blocks", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--curvs", type=float, nargs="+", default=list(CURVS), help="subset of curvatures (tests only)")
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, 2 blocks")
    a = ap.parse_args()
    curvs, regimes = tuple(a.curvs), REGIMES
    if a.quick:
        curvs, regimes, a.blocks = (0.5,), {"1.05/0.50": REGIMES["1.05/0.50"]}, 2
    a.out = a.out or paths.results_file("curve_recovery_quick.json" if a.quick else "table4_curve_recovery.json")
    files = {(r, c, b): CR.CACHE / "curv" / f"s{a.seed}{tag}_c{c:+.1f}_b{b}.npz"
             for r, tag in regimes.items() for c in curvs for b in range(a.blocks)}
    missing = [f.name for f in files.values() if not f.exists()]
    if missing:
        sys.exit(f"{len(missing)} cells missing in {CR.CACHE / 'curv'}, e.g. {missing[:3]}; make them with sizebias/phantom/cells.py")
    fl = sorted(set(files.values()))
    with Pool(a.jobs) as pool:
        pool.map(CR.state, fl)
        sc = dict(pool.map(CR.score, fl))

    rng = np.random.default_rng(0)
    idx = rng.integers(0, a.blocks, (NBOOT, a.blocks))
    res = {"seed0": a.seed, "blocks": a.blocks, "curvatures": list(curvs),
           "nboot": NBOOT, "regimes": {}}
    lines = []
    for r in regimes:
        rr = {}
        for pre, base, prim in COMPARISONS:
            per = {}
            for k in CR.KS + ("mean",):
                ks = CR.KS if k == "mean" else (k,)
                blk = lambda e: np.array([np.mean([sc[files[(r, c, b)].name][f"{pre}_{kk}"][e]
                                                   for c in curvs for kk in ks]) for b in range(a.blocks)])
                m, bl = blk("model"), blk(base)
                g = bl - m
                per[k] = {"model": float(m.mean()), base: float(bl.mean()), "gain": float(g.mean()),
                          "gain_ci95": interval(g, idx), "rel_gain": float(g.mean() / bl.mean()),
                          "blocks_positive": int((g > 0).sum())}
                lines.append(f"{r:>10} {pre:>9} vs {base:>12} {k:>4}: model {m.mean():.3f} base {bl.mean():.3f} "
                             f"gain {g.mean():+.3f} [{per[k]['gain_ci95'][0]:+.3f}, {per[k]['gain_ci95'][1]:+.3f}] "
                             f"rel {100 * per[k]['rel_gain']:+.1f}% blocks+ {per[k]['blocks_positive']}/{a.blocks}")
            rr[f"{pre}__{base}"] = per
        if r in REALISTIC:
            rr["success_noise"] = rr["noise_rsd__ti_grubbs"]["mean"]["gain_ci95"][0] > 0
            rr["success_detection"] = rr["det__naive_rate"]["mean"]["gain_ci95"][0] > 0
            lines.append(f"{r:>10} criterion met: noise {rr['success_noise']}, detection {rr['success_detection']}")
        res["regimes"][r] = rr
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"seeds {a.seed}, {a.blocks} blocks x {len(curvs)} curvatures; supported range; gain = RMSE_base - RMSE_model")
    print("\n".join(lines))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
