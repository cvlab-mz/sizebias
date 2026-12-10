"""RMSE of common practice in the phantom: S - A binned on reader A (12 quantile bins of w_A, as
retina/real_data.binned_curve) against the targets A and Apop of experiments/table1_phantom_accuracy.py, on the same
seed-2000 cells, beside the cached ti and gs_mem2_30 curves. Supported range, per block the mean over the six
curvatures. Needs the cells and the cached ti and gs_mem2_30 curves of experiments/table1_phantom_accuracy.py.
Usage: python experiments/table1_common_practice.py [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, 2 blocks
"""
import argparse, pathlib, sys, json
import numpy as np
from multiprocessing import Pool
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
from regime_grid import GRID  # noqa: E402
import paths  # noqa: E402
C = paths.CACHE
REG = ["", "mA1.05_mB0.50", "mA0.93_mB0.66", "mA1.52_mB0.76", "mA1.20_mB1.20"]   # "" = 1.7/0.1 (default cells)
CURV = ["-1.0", "-0.5", "+0.0", "+0.5", "+1.0", "+1.5"]
NBLK = 20


def cell(a):
    reg, c, b = a
    f = C / "curv" / (f"s2000_{reg}_c{c}_b{b}.npz" if reg else f"s2000_c{c}_b{b}.npz")
    if not f.exists():
        return None
    px, tg, sup = SC.load(f, pop=True, same_seed=True)
    ok = px["oA"] & px["oS"]
    q = np.quantile(px["A"][ok], np.linspace(0, 1, 13)); k = np.clip(np.searchsorted(q, px["A"][ok], "right") - 1, 0, 11)
    n = np.bincount(k, None, 12); cp = np.interp(GRID, np.bincount(k, px["A"][ok], 12) / n, np.bincount(k, (px["S"] - px["A"])[ok], 12) / n)
    out = {}
    for nm, cur in (("cp_A", cp), ("ti", np.load(C / "est" / f"{f.stem}__ti.npy")), ("gs", np.load(C / "est" / f"{f.stem}__gs_mem2_30.npy"))):
        for t in ("A", "Apop"):
            out[f"{nm}_{t}"] = float(np.sqrt(np.mean((cur - tg[t])[sup] ** 2)))
    return reg, b, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, 2 blocks")
    a = ap.parse_args()
    reg, curv, nblk = (["mA1.05_mB0.50"], ["+0.5"], 2) if a.quick else (REG, CURV, NBLK)
    jobs = [(r, c, b) for r in reg for c in curv for b in range(nblk)]
    with Pool(4) as p: R = [x for x in p.map(cell, jobs) if x]
    if not R:
        sys.exit(f"no cells found in {C / 'curv'}; run experiments/table1_phantom_accuracy.py first")
    res = {}
    for r in reg:
        for key in ("cp_A_A", "ti_A", "gs_A", "cp_A_Apop", "ti_Apop", "gs_Apop"):
            per_block = [np.mean([o[key] for rr, b, o in R if rr == r and b == bb]) for bb in range(nblk)]
            res.setdefault(r, {})[key] = float(np.mean(per_block))
        print(r or "mA1.7_mB0.1", " ".join(f"{k} {v:.3f}" for k, v in res[r].items()))
    paths.results_file("common_practice_rmse_quick.json" if a.quick else "table1_common_practice.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
