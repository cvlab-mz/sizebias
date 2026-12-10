"""Score bias-curve estimators on the phantom cells (sizebias/phantom/cells.py).

Targets per cell:
- "op": E[w_S - w_op | W] placed at E[w_op | W], with w_op the width reading of the exact reference mask.
- "A": E[w_S - w_A | W] placed at E[w_A | W] (the bin mean of reader A in quantile bins of the true width W), over
  points where S and A both matched. This is the quantity an estimator anchored on A estimates.
- "Apop": the same quantity pooled over every other cell of the same noise regime and curvature (pop_target), so that
  it shares no sample with the cell.
Each is scored over the supported range (5th to 95th percentile of w_A over triple-matched points) and the full grid.
Estimator curves are cached in <cache>/est/, so re-scoring is free.
Usage: python sizebias/phantom/score_cells.py <cell glob, e.g. "s2000_c*"> <estimator> [...] [--jobs 6]
"""
import argparse, pathlib, re, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from regime_grid import binned, GRID  # noqa: E402
import estimators as E  # noqa: E402
import paths  # noqa: E402

CACHE = paths.CACHE


def place(ref, W, nq):
    """Abscissa of a truth curve in nq quantile bins of the true width W: the bin mean of the reference reading."""
    _, rx = binned(ref, W, nq)
    return rx


def on_grid(x, y):
    o = np.argsort(x)
    return np.interp(GRID, x[o], y[o])


def _cell_key(stem):
    m = re.match(r"s\d+(_mA[\d.]+_mB[\d.]+)?_c([-+][\d.]+)_b\d+$", stem)
    return m.group(1) or "", m.group(2)


def _matched(f):
    z = np.load(f)
    ok = z["oS"].astype(bool) & z["oA"].astype(bool)
    return z["W"][ok], z["A"][ok], (z["S"] - z["A"])[ok]


def _seed(stem):
    return re.match(r"s(\d+)", stem).group(1)


def pop_target(f, same_seed=False):
    """E[w_S - w_A | W] at E[w_A | W], pooled over every OTHER cached block of the same noise regime and curvature
    (60 quantile bins of W). It shares no sample with the cell, so it scores estimators against the segmenter's
    population bias curve rather than against this sample's noise, which a binned estimator partly tracks.
    same_seed=True pools only over blocks of the cell's own seed set."""
    key = _cell_key(f.stem)
    pool = [g for g in sorted(f.parent.glob("s*.npz")) if g != f and _cell_key(g.stem) == key
            and (not same_seed or _seed(g.stem) == _seed(f.stem))]
    W, A, d = (np.concatenate(x) for x in zip(*[_matched(g) for g in pool]))
    ax = place(A, W, 60)
    _, ty = binned(d, W, 60)
    return on_grid(ax, ty)


def load(f, pop=False, same_seed=False):
    z = np.load(f)
    px = {k: z[k] for k in z.files if k != "target"}
    for k in list(px):
        if k in ("oA", "oB", "oS", "oop"):     # match flags; not "op", the reading of the exact mask
            px[k] = px[k].astype(bool)
    ok = px["oS"] & px["oA"]
    tx, ty = binned((px["S"] - px["A"])[ok], px["W"][ok], 30)
    ax = place(px["A"][ok], px["W"][ok], 30)
    tri = px["oA"] & px["oB"] & px["oS"]
    lo, hi = np.quantile(px["A"][tri], [0.05, 0.95])
    tg = {"op": z["target"], "A": on_grid(ax, ty)}
    if pop:
        tg["Apop"] = pop_target(f, same_seed)
    return px, tg, (GRID >= lo) & (GRID <= hi)


def job(args):
    f, est = args
    out = CACHE / "est" / f"{f.stem}__{est}.npy"
    if out.exists():
        return f, est, np.load(out)
    px, _, _ = load(f)
    px["_stem"] = f.stem
    cur = np.asarray(getattr(E, est)(px), float)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, cur)
    return f, est, cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glob")
    ap.add_argument("est", nargs="+")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--base", default="ti")
    a = ap.parse_args()
    files = sorted((CACHE / "curv").glob(a.glob + ".npz"))
    ests = list(dict.fromkeys([a.base] + a.est))
    with Pool(a.jobs) as pool:
        res = pool.map(job, [(f, e) for f in files for e in ests])
    cur = {(f, e): c for f, e, c in res}
    score = {}
    for f in files:
        _, tg, sup = load(f, pop=True)
        for e in ests:
            for t in ("op", "A", "Apop"):
                d = cur[(f, e)] - tg[t]
                score[(f, e, t, "supported")] = float(np.sqrt(np.mean(d[sup] ** 2)))
                score[(f, e, t, "full")] = float(np.sqrt(np.mean(d ** 2)))
    print(f"{len(files)} cells matching {a.glob}")
    for t in ("Apop", "A", "op"):
        for rng in ("supported", "full"):
            print(f"\ntarget {t}, {rng} range: median / mean / max RMSE (px), cells beating {a.base}")
            for e in ests:
                v = np.array([score[(f, e, t, rng)] for f in files])
                b = np.array([score[(f, a.base, t, rng)] for f in files])
                print(f"  {e:>24}: {np.median(v):.3f} / {v.mean():.3f} / {v.max():.3f}" +
                      ("" if e == a.base else f"   wins {int((v < b).sum())}/{len(files)}"))


if __name__ == "__main__":
    main()
