"""Binning on the two-reader mean in the phantom.

Same cells, blocks and paired block bootstrap as experiments/table1_phantom_accuracy.py (seeds 2000, 20 blocks, six
curvatures, the four realistic regimes). Each estimator is scored against the truth on its own scale:
  A scale        cp_A (S - A binned on A), ti, gs_mem2_30, model (MEM2 nu = 30, anchor A): targets A and Apop
  average scale  cp_mean (S - (A + B)/2 binned on the mean, 12 bins), model_avg (the same fit on the readers' average
                 scale): targets "avg" (this cell) and "avgpop" (pooled over the regime's other blocks, same seed set)
Supported range: 5th-95th percentile of the reference (A, or the mean) over triple-read points. Per block: mean over
the six curvatures. Paired block-bootstrap intervals (10,000 draws, seed 0).
  cells    make the cells (seeds 2000, 20 blocks, six curvatures) for the four realistic regimes with
           robustness.make_cell, which reproduces sizebias/phantom/cells.py exactly
  fit      per cell: one MEM2 nu = 30 fit, ti, gs_mem2_30, cp_A, cp_mean -> <cache>/meanbin/<stem>.npz
  summary  results/mean_binning.{json,txt}
Usage: python experiments/table2_reader_average.py <cells|fit|summary> [--jobs N] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, 2 blocks
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import estimators as E  # noqa: E402
from regime_grid import binned, GRID  # noqa: E402
from mem_model import MEM2  # noqa: E402
from table1_phantom_accuracy import REGIMES, REALISTIC, NBOOT, interval  # noqa: E402
import paths  # noqa: E402

SEED0, NBLK = 2000, 20
CURVS = ("-1.0", "-0.5", "+0.0", "+0.5", "+1.0", "+1.5")
RT = {r: t for r, t in REGIMES.items() if r in REALISTIC}
OUT = SC.CACHE / "meanbin"
QUICK = [False]


def _make(a):
    import table5_robustness as B
    tag, c, b = a
    return B.make_cell("base", tag, c, b, SC.CACHE / "curv")


def cell_file(tag, c, b):
    return SC.CACHE / "curv" / f"s{SEED0}{tag}_c{c}_b{b}.npz"


def _bin12(d, x):
    q = np.quantile(x, np.linspace(0, 1, 13))
    k = np.clip(np.searchsorted(q, x, "right") - 1, 0, 11)
    n = np.bincount(k, None, 12)
    return np.interp(GRID, np.bincount(k, x, 12) / n, np.bincount(k, d, 12) / n)


def _avg_points(f):
    z = np.load(f)
    ok = z["oS"].astype(bool) & z["oA"].astype(bool) & z["oB"].astype(bool)
    return z["W"][ok], 0.5 * (z["A"] + z["B"])[ok], (z["S"] - 0.5 * (z["A"] + z["B"]))[ok]


def _avg_target(W, M, d):
    ax = SC.place(M, W, 30)
    _, ty = binned(d, W, 30)
    return SC.on_grid(ax, ty)


def fit_cell(f):
    out = OUT / f"{f.stem}.npz"
    if out.exists():
        return
    px, _, _ = SC.load(f)
    px["_stem"] = f.stem
    m = MEM2(nu=30.0).fit({k: px[k] for k in "ABS"}, {k: px["o" + k] for k in "ABS"}, "A")
    model_A = E.on_grid(m.g, m.a["S"])
    (E.CACHE / "est").mkdir(parents=True, exist_ok=True)
    np.save(E.CACHE / "est" / f"{f.stem}__mem2_30.npy", model_A)    # gs_mem2_30 reads this curve
    x = m.g + m.a["B"] / 2
    o = np.argsort(x)
    model_avg = np.interp(GRID, x[o], (m.a["S"] - m.a["B"] / 2)[o])
    okA = px["oA"] & px["oS"]
    tri = px["oA"] & px["oB"] & px["oS"]
    mean = 0.5 * (px["A"] + px["B"])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(out, model_A=model_A, model_avg=model_avg, ti=E.ti(px), gs=E.gs_mem2_30(px),
             cp_A=_bin12((px["S"] - px["A"])[okA], px["A"][okA]), cp_mean=_bin12((px["S"] - mean)[tri], mean[tri]))


def _score(a):
    tag, c, b = a
    f = cell_file(tag, c, b)
    px, tg, supA = SC.load(f, pop=True, same_seed=True)
    cur = dict(np.load(OUT / f"{f.stem}.npz"))
    tri = px["oA"] & px["oB"] & px["oS"]
    lo, hi = np.quantile(0.5 * (px["A"] + px["B"])[tri], [0.05, 0.95])
    supM = (GRID >= lo) & (GRID <= hi)
    tavg = _avg_target(*_avg_points(f))
    pool = [g for g in sorted(f.parent.glob(f"s{SEED0}{tag}_c{c}_b*.npz")) if g != f]
    tpop = _avg_target(*(np.concatenate(v) for v in zip(*[_avg_points(g) for g in pool])))
    r = lambda x, t, s: float(np.sqrt(np.mean((x - t)[s] ** 2)))
    out = {}
    for k in ("cp_A", "ti", "gs", "model_A"):
        out[(k, "own")], out[(k, "pop")] = r(cur[k], tg["A"], supA), r(cur[k], tg["Apop"], supA)
    for k in ("cp_mean", "model_avg"):
        out[(k, "own")], out[(k, "pop")] = r(cur[k], tavg, supM), r(cur[k], tpop, supM)
    return a, out


def summary(jobs):
    pending = [(tag, c, b) for tag in RT.values() for c in CURVS for b in range(NBLK)]
    with Pool(jobs) as p:
        R = dict(p.map(_score, pending))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, NBLK, (NBOOT, NBLK))
    res, lines = {"regimes": {}}, []
    keys = ("cp_A", "ti", "gs", "model_A", "cp_mean", "model_avg")
    for r, tag in RT.items():
        e = {}
        for t in ("own", "pop"):
            blk = {k: np.array([np.mean([R[(tag, c, b)][(k, t)] for c in CURVS]) for b in range(NBLK)]) for k in keys}
            e[t] = {k: float(v.mean()) for k, v in blk.items()}
            for nm, (p, q) in {"ti_minus_gs": ("ti", "gs"), "cpmean_minus_gs": ("cp_mean", "gs"),
                               "cpmean_minus_modelavg": ("cp_mean", "model_avg"), "cpA_minus_ti": ("cp_A", "ti")}.items():
                d = blk[p] - blk[q]
                e[t][nm] = {"mean": float(d.mean()), "ci95": interval(d, idx), "blocks_positive": int((d > 0).sum())}
        res["regimes"][r] = e
        lines.append(f"{r:>10}: " + "  ".join(
            f"{t}: cp_A {e[t]['cp_A']:.3f} ti {e[t]['ti']:.3f} gs {e[t]['gs']:.3f} cp_mean {e[t]['cp_mean']:.3f} "
            f"model_avg {e[t]['model_avg']:.3f} | ti-gs {e[t]['ti_minus_gs']['mean']:+.3f} "
            f"[{e[t]['ti_minus_gs']['ci95'][0]:+.3f}, {e[t]['ti_minus_gs']['ci95'][1]:+.3f}] | cp_mean-gs "
            f"{e[t]['cpmean_minus_gs']['mean']:+.3f} [{e[t]['cpmean_minus_gs']['ci95'][0]:+.3f}, "
            f"{e[t]['cpmean_minus_gs']['ci95'][1]:+.3f}]" for t in ("own", "pop")))
    txt = "\n".join(lines)
    print(txt)
    stem = "mean_binning_quick" if QUICK[0] else "mean_binning"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text(txt + "\n")


def main():
    global RT, CURVS, NBLK
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cells", "fit", "summary"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, 2 blocks")
    a = ap.parse_args()
    if a.quick:
        QUICK[0] = True
        RT, CURVS, NBLK = {"1.05/0.50": RT["1.05/0.50"]}, ("+0.5",), 2
    if a.cmd == "cells":                              # robustness.make_cell("base") reproduces sizebias/phantom/cells.py
        with Pool(a.jobs) as p:
            pending = [(tag, float(c), b) for tag in RT.values() for c in CURVS for b in range(NBLK)]
            for i, _ in enumerate(p.imap_unordered(_make, pending), 1):
                if i % 20 == 0:
                    print(f"cells {i}/{len(pending)}", flush=True)
    elif a.cmd == "fit":
        fl = [cell_file(tag, c, b) for tag in RT.values() for c in CURVS for b in range(NBLK)]
        with Pool(a.jobs) as p:
            for i, _ in enumerate(p.imap_unordered(fit_cell, fl, chunksize=1), 1):
                if i % 20 == 0:
                    print(f"fit {i}/{len(fl)}", flush=True)
    else:
        summary(a.jobs)


if __name__ == "__main__":
    main()
