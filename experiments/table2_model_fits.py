"""Fit the measurement-error model with nu = 4 and nu = 30 on every paper-experiment phantom cell and keep the states.

Inputs: the paper-experiment cells <cache>/curv/s2000<tag>_c<c>_b<b>.npz (seeds 2000, 20 blocks, six curvatures
-1.0 ... +1.5, five regimes; sizebias/phantom/cells.py) and the cached near-Gaussian curves <cache>/est/<stem>__mem2_30.npy
(experiments/table1_phantom_accuracy.py).
Per cell: MEM2 with nu = 4 and with nu = 30, anchor A, whole cell, default settings (as on real data).
Output per cell: <cache>/fits/<stem>.npz with, for each nu, the grid g, the curves a_S and a_B, the scales s_A, s_B,
s_S, the detection curves, the latent density, the iteration count and the log-likelihood, and the largest difference
between the refitted nu = 30 curve on GRID and the cached one. The nu = 4 curve on GRID is cached as
<cache>/est/<stem>__mem2_4.npy.
Check: the refitted nu = 30 curve equals the cached curve to 1e-9 px in every cell.
  fit    [--jobs 1] [--reverse]   resumable; --reverse starts from the last realistic cell
  check  prints the reproduction error and the iteration statistics; exit 1 on failure
--quick: blocks 0-1, curvature -1.0, regime 1.05/0.50 only (2 cells).
Usage: python experiments/table2_model_fits.py <cmd> [--jobs N] [--quick]
"""
import argparse, json, inspect, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import estimators as E  # noqa: E402
from mem_model import MEM2  # noqa: E402
import paths  # noqa: E402

REGIMES = {"1.05/0.50": "_mA1.05_mB0.50", "0.93/0.66": "_mA0.93_mB0.66", "1.52/0.76": "_mA1.52_mB0.76",
           "1.20/1.20": "_mA1.20_mB1.20", "1.7/0.1": ""}
CURVS = ("-1.0", "-0.5", "+0.0", "+0.5", "+1.0", "+1.5")
SEED0, NBLK = 2000, 20
OUT, EST = SC.CACHE / "fits", SC.CACHE / "est"
QUICK = [False]


def set_quick():
    """Smallest setting: one regime, one curvature, two blocks."""
    global REGIMES, CURVS, NBLK
    REGIMES = {"1.05/0.50": "_mA1.05_mB0.50"}
    CURVS = ("-1.0",)
    NBLK = 2
    QUICK[0] = True


def _pool(jobs):
    """Worker pool; spawned workers do not inherit the --quick setting, so each repeats it."""
    return Pool(jobs, initializer=set_quick if QUICK[0] else None)


def cells():
    return [SC.CACHE / "curv" / f"s{SEED0}{tag}_c{c}_b{b}.npz" for tag in REGIMES.values() for c in CURVS
            for b in range(NBLK)]


def state(m, pre):
    d = {pre + "g": m.g, pre + "f": m.f, pre + "iters": np.array(m.iters), pre + "loglik": np.array(m.loglik)}
    for k in "ABS":
        d[pre + "a_" + k], d[pre + "s_" + k], d[pre + "pi_" + k] = m.a[k], m.s[k], m.pi[k]
    return d


def fit_px(px):
    """Both fits on readings px; returns the stored state."""
    Y = {k: px[k] for k in "ABS"}
    O = {k: px["o" + k] for k in "ABS"}
    res = {}
    for nu in (4.0, 30.0):
        res.update(state(MEM2(nu=nu).fit(Y, O, "A"), f"nu{int(nu)}_"))
    return res


def fit_cell(f):
    out = OUT / f"{f.stem}.npz"
    if out.exists():
        return f.stem
    px, _, _ = SC.load(f)
    res = fit_px(px)
    c30 = E.on_grid(res["nu30_g"], res["nu30_a_S"])
    res["repro_mem2_30"] = np.array(np.max(np.abs(c30 - np.load(EST / f"{f.stem}__mem2_30.npy"))))
    c4 = EST / f"{f.stem}__mem2_4.npy"
    if not c4.exists():
        np.save(c4, E.on_grid(res["nu4_g"], res["nu4_a_S"]))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(tmp, **res)
    tmp.rename(out)
    return f.stem


def check(quick=False):
    fl = cells()
    miss = [f.name for f in fl if not (OUT / f"{f.stem}.npz").exists()]
    if miss:
        print(f"{len(miss)} cells not fitted yet, e.g. {miss[:2]}")
        return False
    z = [np.load(OUT / f"{f.stem}.npz") for f in fl]
    err = max(float(x["repro_mem2_30"]) for x in z)
    it4 = np.array([int(x["nu4_iters"]) for x in z])
    it30 = np.array([int(x["nu30_iters"]) for x in z])
    ok = err <= 1e-9
    print(f"CHECK {'OK' if ok else 'FAIL'}: {len(z)} cells, refitted nu = 30 curve against the cached curve, "
          f"max |diff| {err:.2e} px")
    cap = inspect.signature(MEM2.fit).parameters["iters"].default          # the iteration limit of the fit (the estimate of the last iteration is kept)
    reg = [k for k in REGIMES for _ in CURVS for _ in range(NBLK)]
    rec = {"cap": int(cap), "cells": len(fl), "fits": 2 * len(fl), "at_cap_nu4": int((it4 >= cap).sum()), "at_cap_nu30": int((it30 >= cap).sum()),
           "at_cap": int((it4 >= cap).sum() + (it30 >= cap).sum()),
           "by_regime": {k: int(sum((a_ >= cap) + (b_ >= cap) for a_, b_, r_ in zip(it4, it30, reg) if r_ == k)) for k in REGIMES},
           "cells_at_cap": sorted({f.stem for f, a_, b_ in zip(fl, it4, it30) if a_ >= cap or b_ >= cap})}
    paths.results_file("model_fits_quick.json" if quick else "table2_model_fits.json").write_text(json.dumps(rec, indent=1))
    print(f"iterations nu = 4: median {np.median(it4):.0f}, max {it4.max()}, at the cap (300) in {(it4 >= 300).sum()} cells; "
          f"nu = 30: median {np.median(it30):.0f}, max {it30.max()}, at the cap in {(it30 >= 300).sum()} cells")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "check"])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature -1.0, blocks 0-1")
    a = ap.parse_args()
    if a.quick:
        set_quick()
    if a.cmd == "check":
        sys.exit(0 if check(a.quick) else 1)
    fl = cells()
    miss = [f.name for f in fl if not f.exists()]
    if miss:
        sys.exit(f"{len(miss)} phantom cells missing, e.g. {miss[:2]}; make them with sizebias/phantom/cells.py")
    if a.reverse:
        fl = fl[:480][::-1] + fl[480:][::-1]
    with _pool(a.jobs) as p:
        for i, s in enumerate(p.imap_unordered(fit_cell, fl, chunksize=1), 1):
            if i % 20 == 0 or i == len(fl):
                print(f"fit {i}/{len(fl)}", flush=True)
    check(a.quick)


if __name__ == "__main__":
    main()
