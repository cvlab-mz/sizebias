"""Bias-curve estimators. Each takes the pooled readings px (anchor reader A, instrument reader B, segmenter S, their
match flags oA, oB, oS and the image index img) and returns E[w_S - w_A] on A's scale, evaluated on GRID.

- ti: instrumental estimator. d = w_S - w_A in 15 quantile bins of w_B, placed at the bin mean of w_A.
- mem2_30, mem2_4: the measurement-error model (Student-t errors with nu = 30, near-Gaussian, or nu = 4, robust),
  anchor A.
- gs_mem2_30: Green and Strawderman (1991, JASA 86:1001) combination of an unbiased estimator X (the instrumental
  estimator, at its 15 bins) and a possibly biased one Y (the model, at the same widths):
      delta = Y + (1 - (p - 2) / Q)_+ (X - Y),   Q = (X - Y)' Sigma^-1 (X - Y),
  with Sigma the covariance of X from an image-cluster bootstrap (images resampled, bin edges fixed) and p the
  number of bins. Under normal X it has lower total risk than X for p >= 3, whatever the bias of Y.
- ngse_corr, ngse_diag: linear no-gold-standard comparators (correlated or diagonal error covariance).
The combination reads the model curve from <cache>/est/<cell>__mem2_30.npy when it exists (px["_stem"] names the cell).
"""
import pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from regime_grid import GRID  # noqa: E402
from mem_model import MEM2  # noqa: E402
import paths  # noqa: E402

CACHE = paths.CACHE
NB = 15


def on_grid(x, y):
    o = np.argsort(x)
    return np.interp(GRID, x[o], y[o])


def _ti_bins(px, inst="B", nb=NB):
    tri = px["oA"] & px["oB"] & px["oS"]
    z = px[inst][tri]
    q = np.quantile(z, np.linspace(0, 1, nb + 1))
    k = np.clip(np.searchsorted(q, z, side="right") - 1, 0, nb - 1)
    return tri, k


def _bin_means(k, x, d, w=None, nb=NB):
    w = np.ones(len(k)) if w is None else w
    n = np.bincount(k, w, nb)
    return np.bincount(k, w * x, nb) / n, np.bincount(k, w * d, nb) / n


def ti(px):
    tri, k = _ti_bins(px)
    xb, yb = _bin_means(k, px["A"][tri], (px["S"] - px["A"])[tri])
    return on_grid(xb, yb)


def _mem(px, m):
    m.fit({k: px[k] for k in "ABS"}, {k: px["o" + k] for k in "ABS"}, "A")
    return on_grid(m.g, m.a["S"])


def mem2_4(px):
    return _mem(px, MEM2())


def mem2_30(px):
    return _mem(px, MEM2(nu=30.0))


def _cached(px, name):
    f = CACHE / "est" / f"{px['_stem']}__{name}.npy"
    if f.exists():
        return np.load(f)
    cur = globals()[name](px)
    np.save(f, cur)
    return cur


def _gs(px, mem_name, nboot=300, seed=0, loss="mahalanobis"):
    tri, k = _ti_bins(px)
    xA, d, img = px["A"][tri], (px["S"] - px["A"])[tri], px["img"][tri].astype(int)
    xb, X = _bin_means(k, xA, d)
    rng = np.random.default_rng(seed)
    ids = np.unique(img)
    boots = []
    for _ in range(nboot):
        w = np.bincount(rng.choice(len(ids), len(ids)), minlength=len(ids))[np.searchsorted(ids, img)].astype(float)
        boots.append(_bin_means(k, xA, d, w)[1])
    S = np.cov(np.array(boots).T)
    Y = np.interp(xb, GRID, _cached(px, mem_name))
    r = X - Y
    if loss == "mahalanobis":       # Green and Strawderman (1991): dominates X under Sigma^-1-weighted loss
        Q = float(r @ np.linalg.solve(S + 1e-9 * np.eye(NB), r))
        lam = max(0.0, 1.0 - (NB - 2) / Q) if Q > 0 else 0.0
    else:                           # plain squared-error loss: Bock (1975) constant tr(Sigma) - 2 lambda_max
        a_ = max(np.trace(S) - 2 * np.linalg.eigvalsh(S).max(), 0.0)
        Q = float(r @ r)
        lam = max(0.0, 1.0 - a_ / Q) if Q > 0 else 0.0
    return on_grid(xb, Y + lam * r)


def gs_mem2_30(px):
    return _gs(px, "mem2_30")


def _ngse(px, diagonal):
    """NGSE-Corr (Liu et al., IEEE TMI 2026) with correlated errors, or its diagonal form (regression without truth,
    Hoppin et al. 2002): linear bias, constant noise, fitted on 2,000 complete cases (seed 0), anchor A. Returns the
    segmenter's bias line (u_S - 1) a + v_S on GRID."""
    from ngse_corr import NGSECorr
    tri = np.nonzero(px["oA"] & px["oB"] & px["oS"])[0]
    idx = np.random.default_rng(0).choice(tri, min(2000, len(tri)), replace=False)
    Y = np.c_[px["A"][idx], px["B"][idx], px["S"][idx]]
    return NGSECorr(diagonal=diagonal).fit(Y, 0).bias_line(2, GRID)


def ngse_diag(px):
    return _ngse(px, True)


def ngse_corr(px):
    return _ngse(px, False)
