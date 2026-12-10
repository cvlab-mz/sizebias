"""Truth curves of the phantom.

A truth curve is computed in quantile bins of the true width W (30 bins within a cell, 60 bins pooled over the other
blocks). In each bin a location functional T (mean, median, or the Student-t location with nu = 4 by maximum
likelihood, tloc.tloc) is taken of each reading.
  scale "A"   : T(Y_S) - T(Y_A), placed at T(Y_A), over locations read by S and A
  scale "avg" : T(Y_S) - (T(Y_A) + T(Y_B))/2, placed at (T(Y_A) + T(Y_B))/2, over locations read by all three
Curves are returned on GRID by linear interpolation (score_cells.on_grid, constant beyond the outermost bins).
Self-test: python sizebias/phantom/truth.py
"""
import pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from regime_grid import GRID  # noqa: E402
from tloc import tloc  # noqa: E402

KINDS = ("mean", "median", "rob")


def on_grid(x, y):
    o = np.argsort(x)
    return np.interp(GRID, x[o], y[o])


def qbins(x, nq):
    q = np.quantile(x, np.linspace(0, 1, nq + 1))
    return np.clip(np.searchsorted(q, x, side="right") - 1, 0, nq - 1)


def T(y, kind):
    if kind == "mean":
        return float(np.mean(y))
    if kind == "median":
        return float(np.median(y))
    return tloc(y)[0]


def cell_points(f):
    """Readings of one cell as arrays (bool flags converted)."""
    z = np.load(f)
    px = {k: z[k] for k in ("W", "A", "B", "S", "img")}
    for k in ("oA", "oB", "oS"):
        px[k] = z[k].astype(bool)
    return px


def points(px, scale):
    ok = (px["oS"] & px["oA"]) if scale == "A" else (px["oS"] & px["oA"] & px["oB"])
    return px["W"][ok], px["S"][ok], px["A"][ok], (None if scale == "A" else px["B"][ok])


def pool(pxs, scale):
    P = [points(p, scale) for p in pxs]
    return tuple(None if P[0][i] is None else np.concatenate([p[i] for p in P]) for i in range(4))


def truth_curves(W, YS, YA, YB, nq, kinds=KINDS):
    """dict kind -> curve on GRID."""
    k = qbins(W, nq)
    order = np.argsort(k, kind="stable")
    cut = np.searchsorted(k[order], np.arange(nq + 1))
    xs = {kd: np.empty(nq) for kd in kinds}
    ys = {kd: np.empty(nq) for kd in kinds}
    for j in range(nq):
        m = order[cut[j]:cut[j + 1]]
        for kd in kinds:
            ts, ta = T(YS[m], kd), T(YA[m], kd)
            ref = ta if YB is None else 0.5 * (ta + T(YB[m], kd))
            xs[kd][j], ys[kd][j] = ref, ts - ref
    return {kd: on_grid(xs[kd], ys[kd]) for kd in kinds}


def support(px, scale):
    tri = px["oA"] & px["oB"] & px["oS"]
    ref = px["A"][tri] if scale == "A" else 0.5 * (px["A"] + px["B"])[tri]
    lo, hi = np.quantile(ref, [0.05, 0.95])
    return (GRID >= lo) & (GRID <= hi)


def avg_curve(g, aS, aB):
    """Model curve on the reader-average scale: a_S - a_B/2 at x + a_B/2 (two readers, anchor A)."""
    x = g + aB / 2
    o = np.argsort(x)
    return np.interp(GRID, x[o], (aS - aB / 2)[o])


def rmse(a, b, sup):
    return float(np.sqrt(np.mean((a - b)[sup] ** 2)))


def _selftest():
    """Independent check: a simulated cell with known conventions. With A reading 1.2 w + 0.5 and S reading w + 1,
    the A-scale truth at size x is S - A = (x - 0.5)/1.2 + 1 - x, and the truth curves must match it."""
    rng = np.random.default_rng(0)
    n = 400_000
    W = rng.uniform(2, 14, n)
    A = 1.2 * W + 0.5 + rng.normal(0, 0.3, n)
    B = W + rng.normal(0, 0.3, n)
    S = W + 1.0 + rng.standard_t(4, n) * 0.2
    tr = truth_curves(W, S, A, None, 60)
    exact = (GRID - 0.5) / 1.2 + 1 - GRID
    sup = (GRID >= 4) & (GRID <= 15)
    e = {k: rmse(v, exact, sup) for k, v in tr.items()}
    ok = max(e["mean"], e["median"], e["rob"]) < 0.01
    print(f"CHECK {'OK' if ok else 'FAIL'}: known conventions, RMSE to the exact A-scale truth: mean {e['mean']:.4f}, "
          f"median {e['median']:.4f}, robust {e['rob']:.4f} px")
    ta = truth_curves(W, S, A, B, 60)
    xa = 1.1 * W + 0.25
    exact_avg = np.interp(GRID, np.sort(xa), (W + 1 - xa)[np.argsort(xa)])
    e2 = rmse(ta["mean"], exact_avg, (GRID >= 4) & (GRID <= 14))
    ok2 = e2 < 0.01
    print(f"CHECK {'OK' if ok2 else 'FAIL'}: average scale against the exact curve, RMSE {e2:.4f} px")
    return ok and ok2


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
