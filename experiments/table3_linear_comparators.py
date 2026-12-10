"""Linear no-gold-standard comparators in the phantom: NGSE-Corr and its diagonal (regression-without-truth) form
against ti, gs_mem2_30 and mem2_30.

Seeds 2000, blocks 0-9, five regimes, curvatures -1.0, +0.5, +1.5. Supported-range RMSE against targets A and Apop
(pooling over the other blocks of the same seed set). Per block averaged over curvatures; gain of gs_mem2_30 over
each comparator with a paired block bootstrap (10,000 draws, seed 0). Baseline comparison, no criterion.
Input: the cells of sizebias/phantom/cells.py (seeds 2000, at least 10 blocks, curvatures -1.0, +0.5, +1.5, five regimes).
Usage: python experiments/table3_linear_comparators.py [--blocks 10] [--curvs ...] [--jobs 7] [--out PATH] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, 2 blocks
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
from table1_phantom_accuracy import REGIMES, NBOOT, TARGETS, interval  # noqa: E402
import paths  # noqa: E402

CURVS = (-1.0, 0.5, 1.5)
ESTS = ("ti", "gs_mem2_30", "mem2_30", "ngse_diag", "ngse_corr")
REF = "gs_mem2_30"


def score(f):
    _, tg, sup = SC.load(f, pop=True, same_seed=True)
    out = {}
    for e in ESTS:
        cur = np.load(SC.CACHE / "est" / f"{f.stem}__{e}.npy")
        for t in TARGETS:
            out[(e, t)] = float(np.sqrt(np.mean((cur - tg[t])[sup] ** 2)))
    return f, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--curvs", type=float, nargs="+", default=list(CURVS), help="subset of curvatures (tests only)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, 2 blocks")
    a = ap.parse_args()
    curvs, regimes = tuple(a.curvs), REGIMES
    if a.quick:
        curvs, regimes, a.blocks = (0.5,), {"1.05/0.50": REGIMES["1.05/0.50"]}, 2
    a.out = a.out or paths.results_file("comparators_quick.json" if a.quick else "comparators.json")
    files = {(r, c, b): SC.CACHE / "curv" / f"s{a.seed}{tag}_c{c:+.1f}_b{b}.npz"
             for r, tag in regimes.items() for c in curvs for b in range(a.blocks)}
    missing = [f.name for f in files.values() if not f.exists()]
    if missing:
        sys.exit(f"{len(missing)} cells missing in {SC.CACHE / 'curv'}, e.g. {missing[:3]}; make them with sizebias/phantom/cells.py")
    fl = sorted(set(files.values()))
    with Pool(a.jobs) as pool:
        pool.map(SC.job, [(f, e) for f in fl for e in ("ti", "mem2_30")])
        pool.map(SC.job, [(f, e) for f in fl for e in ("gs_mem2_30", "ngse_corr", "ngse_diag")])
        sc = dict(pool.map(score, fl))

    rng = np.random.default_rng(0)
    idx = rng.integers(0, a.blocks, (NBOOT, a.blocks))
    res = {"seed0": a.seed, "blocks": a.blocks, "curvatures": list(curvs),
           "nboot": NBOOT, "regimes": {}}
    lines = []
    for r in regimes:
        rr = {}
        for t in TARGETS:
            blk = {e: np.array([np.mean([sc[files[(r, c, b)]][(e, t)] for c in curvs]) for b in range(a.blocks)])
                   for e in ESTS}
            rt = {e: {"rmse_mean": float(v.mean()), "rmse_median": float(np.median(v)), "rmse_max": float(v.max())}
                  for e, v in blk.items()}
            for e in ESTS:
                if e != REF:
                    g = blk[e] - blk[REF]
                    rt[e]["gain_of_gs"] = float(g.mean())
                    rt[e]["gain_of_gs_ci95"] = interval(g, idx)
            rr[t] = rt
            lines.append(f"{r:>10} {t:>4}: " + "  ".join(
                f"{e} {rt[e]['rmse_mean']:.3f}" + (f" (gs gain {rt[e]['gain_of_gs']:+.3f} [{rt[e]['gain_of_gs_ci95'][0]:+.3f}, "
                                                   f"{rt[e]['gain_of_gs_ci95'][1]:+.3f}])" if e != REF else "")
                for e in ESTS))
        res["regimes"][r] = rr
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"seeds {a.seed}, {a.blocks} blocks x {len(curvs)} curvatures; supported-range RMSE (px), mean over blocks")
    print("\n".join(lines))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
