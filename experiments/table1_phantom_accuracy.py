"""Phantom accuracy of the bias-curve estimators: the combination gs_mem2_30 and the model mem2_30 against the
instrumental estimator (ti).

Unit: the image block (20 per regime, seeds 2000 + 24b ... 2000 + 24b + 23). For block b and regime r the gain is the
mean over the six curvatures of RMSE_ti - RMSE_est on the supported range. Targets: own-sample A, and Apop pooled
over the other blocks of the same seed set, regime and curvature. Paired block bootstrap (10,000 draws, seed 0),
percentile 95% intervals of the mean gain and of the relative gain (mean gain / mean RMSE_ti).
Criterion per realistic regime: lower bound of the mean gain of gs_mem2_30 above 0 under both targets.
Input: the cells of sizebias/phantom/cells.py, e.g. for each regime: python sizebias/phantom/cells.py 2000 20 1.05 0.50
(the regime 1.7/0.1 is the calibrated split: python sizebias/phantom/cells.py 2000 20).
Usage: python experiments/table1_phantom_accuracy.py [--seed 2000] [--blocks 20] [--jobs 7] [--out PATH] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, 2 blocks (cells: SIZEBIAS_CURVS=0.5 python sizebias/phantom/cells.py 2000 2 1.05 0.50)
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
from cells import CURVS, CACHE  # noqa: E402
import paths  # noqa: E402

REGIMES = {"1.7/0.1": "", "1.05/0.50": "_mA1.05_mB0.50", "0.93/0.66": "_mA0.93_mB0.66",
           "1.52/0.76": "_mA1.52_mB0.76", "1.20/1.20": "_mA1.20_mB1.20"}
REALISTIC = ("1.05/0.50", "0.93/0.66", "1.52/0.76", "1.20/1.20")
BASE, PRIMARY, ESTS = "ti", "gs_mem2_30", ("gs_mem2_30", "mem2_30")
TARGETS = ("A", "Apop")
NBOOT = 10_000


def score(f):
    _, tg, sup = SC.load(f, pop=True, same_seed=True)
    out = {}
    for e in (BASE,) + ESTS:
        cur = np.load(CACHE.parent / "est" / f"{f.stem}__{e}.npy")
        for t in TARGETS:
            out[(e, t)] = float(np.sqrt(np.mean((cur - tg[t])[sup] ** 2)))
    return f, out


def interval(x, idx):
    m = x[idx].mean(1)
    return [float(v) for v in np.percentile(m, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--blocks", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, 2 blocks")
    a = ap.parse_args()
    regimes, curvs = REGIMES, CURVS
    if a.quick:
        regimes, curvs, a.blocks = {"1.05/0.50": REGIMES["1.05/0.50"]}, (0.5,), 2
    out = a.out or paths.results_file("phantom_accuracy_quick.json" if a.quick else "table1_phantom_accuracy.json")
    files = {(r, c, b): CACHE / f"s{a.seed}{tag}_c{c:+.1f}_b{b}.npz"
             for r, tag in regimes.items() for c in curvs for b in range(a.blocks)}
    missing = [str(f.name) for f in files.values() if not f.exists()]
    if missing:
        sys.exit(f"{len(missing)} cells missing in {CACHE}, e.g. {missing[:3]}; make them with sizebias/phantom/cells.py")
    fl = sorted(set(files.values()))
    with Pool(a.jobs) as pool:          # MEM2 first: gs_mem2_30 reads its cached curve
        pool.map(SC.job, [(f, e) for f in fl for e in (BASE, "mem2_30")])
        pool.map(SC.job, [(f, PRIMARY) for f in fl])
        sc = dict(pool.map(score, fl))

    rng = np.random.default_rng(0)
    idx = rng.integers(0, a.blocks, (NBOOT, a.blocks))
    res = {"seed0": a.seed, "blocks": a.blocks, "curvatures": list(curvs), "nboot": NBOOT, "regimes": {}}
    for r in regimes:
        rr = {}
        for t in TARGETS:
            base = np.array([np.mean([sc[files[(r, c, b)]][(BASE, t)] for c in curvs]) for b in range(a.blocks)])
            rt = {"rmse_ti_block": base.tolist(), "rmse_ti_mean": float(base.mean())}
            for e in ESTS:
                est = np.array([np.mean([sc[files[(r, c, b)]][(e, t)] for c in curvs]) for b in range(a.blocks)])
                g = base - est
                rel = g[idx].mean(1) / base[idx].mean(1)
                rt[e] = {"rmse_block": est.tolist(), "rmse_mean": float(est.mean()), "gain_block": g.tolist(),
                         "gain_mean": float(g.mean()), "gain_ci95": interval(g, idx),
                         "rel_gain": float(g.mean() / base.mean()),
                         "rel_gain_ci95": [float(v) for v in np.percentile(rel, [2.5, 97.5])],
                         "blocks_positive": int((g > 0).sum())}
            rr[t] = rt
        if r in REALISTIC:
            rr["success"] = all(rr[t][PRIMARY]["gain_ci95"][0] > 0 for t in TARGETS)
        res["regimes"][r] = rr

    pathlib.Path(out).write_text(json.dumps(res, indent=1))
    print(f"seeds {a.seed}, {a.blocks} blocks x {len(curvs)} curvatures; supported range; gain = RMSE_ti - RMSE_est (px)")
    for r, rr in res["regimes"].items():
        for t in TARGETS:
            rt = rr[t]
            for e in ESTS:
                d = rt[e]
                print(f"{r:>10} {t:>4} {e:>11}: ti {rt['rmse_ti_mean']:.3f} est {d['rmse_mean']:.3f}  gain "
                      f"{d['gain_mean']:+.3f} [{d['gain_ci95'][0]:+.3f}, {d['gain_ci95'][1]:+.3f}]  rel "
                      f"{100 * d['rel_gain']:+.1f}% [{100 * d['rel_gain_ci95'][0]:+.1f}, "
                      f"{100 * d['rel_gain_ci95'][1]:+.1f}]  blocks+ {d['blocks_positive']}/{a.blocks}")
        if "success" in rr:
            print(f"{r:>10} criterion met: {rr['success']}")
    print(f"written {out}")


if __name__ == "__main__":
    main()
