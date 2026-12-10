"""Minimal example: three readings per location in, size-dependent bias curves out.

Input: three arrays of the same length, the anchor reader's size (A), a second reader's size (B) and the
segmenter's size (S) at the same locations, NaN where a reader or the segmenter missed the structure, plus the image
index of each location (for resampling). Here they are simulated, with a known segmenter bias of
0.3 + 0.5 ((w - 6) / 6)^2 px, so the output can be compared with the truth.
Output: the segmenter's bias curve on the anchor's scale (instrumental estimator, near-Gaussian model, combination) and
on the reader-average scale, the noise and detection curves of the model, and 95% intervals by image resampling.
Usage: python example/minimal.py   (about 10 to 30 seconds)
"""
import pathlib
import sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import estimators as E  # noqa: E402
from mem_model import MEM2  # noqa: E402
from regime_grid import GRID  # noqa: E402

NU = 30.0                                     # near-Gaussian model; NU = 4.0 gives the robust model


def simulate(n_images=20, per_image=300, seed=1):
    rng = np.random.default_rng(seed)
    img = np.repeat(np.arange(n_images), per_image)
    W = np.exp(rng.uniform(np.log(1.5), np.log(14), img.size))           # true sizes (px)
    vessel = rng.normal(0, 1, (n_images, 30))[img, rng.integers(0, 30, img.size)]   # shared per-structure effect
    A = W + 0.25 * vessel + rng.normal(0, 0.6, img.size)
    B = W + 0.2 + rng.normal(0, 0.5, img.size)
    S = W + 0.3 + 0.5 * ((W - 6) / 6) ** 2 + rng.normal(0, 0.4, img.size)
    for x, p0 in ((A, 0.10), (B, 0.15), (S, 0.20)):                        # small structures are missed more often
        x[rng.uniform(size=img.size) < p0 / (1 + np.exp(W - 2.5))] = np.nan
    return A, B, S, img, W


def readings(A, B, S, img):
    """The dictionary the estimators take: readings, match flags and image index."""
    px = {"A": A, "B": B, "S": S, "img": img}
    for k in "ABS":
        px["o" + k] = np.isfinite(px[k])
    return px


def curves(px):
    m = MEM2(nu=NU).fit({k: px[k] for k in "ABS"}, {k: px["o" + k] for k in "ABS"}, "A")
    out = {"instrumental": E.ti(px), "model": E.on_grid(m.g, m.a["S"])}
    x = m.g + m.a["B"] / 2                    # reader-average scale: b_S(x) = a_S - a_B / 2 at x = W' + a_B / 2
    o = np.argsort(x)
    out["model, reader-average scale"] = np.interp(GRID, x[o], (m.a["S"] - m.a["B"] / 2)[o])
    sd = np.sqrt(NU / (NU - 2))
    for r in "ABS":
        out[f"noise SD {r}"] = E.on_grid(m.g, m.s[r] * sd)
        out[f"detection {r}"] = E.on_grid(m.g, m.pi[r])
    return out


def combination(px, model_curve, nboot=300, seed=0):
    """Green and Strawderman (1991) combination of the instrumental estimator and the model, as
    estimators.gs_mem2_30, with the model curve passed in instead of read from the cache."""
    tri, k = E._ti_bins(px)
    xA, d, img = px["A"][tri], (px["S"] - px["A"])[tri], px["img"][tri].astype(int)
    xb, X = E._bin_means(k, xA, d)
    rng = np.random.default_rng(seed)
    ids = np.unique(img)
    boots = []
    for _ in range(nboot):
        w = np.bincount(rng.choice(len(ids), len(ids)), minlength=len(ids))[np.searchsorted(ids, img)].astype(float)
        boots.append(E._bin_means(k, xA, d, w)[1])
    Sg = np.cov(np.array(boots).T)
    Y = np.interp(xb, GRID, model_curve)
    r = X - Y
    Q = float(r @ np.linalg.solve(Sg + 1e-9 * np.eye(E.NB), r))
    lam = max(0.0, 1.0 - (E.NB - 2) / Q) if Q > 0 else 0.0
    return E.on_grid(xb, Y + lam * r)


def main(nboot=20):
    A, B, S, img, W = simulate()
    px = readings(A, B, S, img)
    est = curves(px)
    est["combination"] = combination(px, est["model"])
    rng = np.random.default_rng(0)
    ids = np.unique(img)
    draws = {k: [] for k in est}
    for _ in range(nboot):                    # image bootstrap: images resampled with replacement
        pick = rng.choice(ids, len(ids))
        sel = np.concatenate([np.nonzero(img == i)[0] for i in pick])
        bx = readings(A[sel], B[sel], S[sel], np.repeat(np.arange(len(pick)), [np.sum(img == i) for i in pick]))
        e = curves(bx)
        e["combination"] = combination(bx, e["model"])
        for k in e:
            draws[k].append(e[k])
    truth = 0.3 + 0.5 * ((GRID - 6) / 6) ** 2     # A is unbiased, so this is also the truth on A's scale
    show = [np.argmin(np.abs(GRID - w)) for w in (3, 6, 9, 12)]
    print("width (px):" + "".join(f"{GRID[i]:>22.1f}" for i in show))
    print(f"{'true bias':>36}" + "".join(f"{truth[i]:>+22.2f}" for i in show))
    for k in est:
        lo, hi = np.percentile(draws[k], [2.5, 97.5], axis=0)
        print(f"{k:>36}" + "".join(f"{est[k][i]:>+8.2f} [{lo[i]:+.2f},{hi[i]:+.2f}]" for i in show))


if __name__ == "__main__":
    main()
