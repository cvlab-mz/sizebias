"""Checks of the estimators on simulated readings with a known segmenter bias.

- the truth curve of the phantom is placed at the bin mean of the reference reading (score_cells.place);
- the instrumental estimator recovers a known bias curve when the readers' errors are independent;
- the near-Gaussian model recovers it as well, and its anchor's bias is zero by definition;
- the combination is, at every bin, the model plus one common fraction in [0, 1] of the difference between the
  instrumental estimator and the model;
- the Student-t location equals the mean for a very large nu and is shift-equivariant.
Usage: python tests/test_estimators.py   (or python -m pytest tests/)
"""
import pathlib
import sys
import tempfile

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import estimators as E  # noqa: E402
import score_cells as SC  # noqa: E402
from regime_grid import GRID, binned  # noqa: E402
from tloc import tloc  # noqa: E402


def bias(w):
    return 0.3 + 0.5 * ((w - 6) / 6) ** 2


def simulate(n_images=12, per_image=250, seed=3):
    rng = np.random.default_rng(seed)
    img = np.repeat(np.arange(n_images), per_image)
    W = np.exp(rng.uniform(np.log(2), np.log(14), img.size))
    px = {"W": W, "img": img, "A": W + rng.normal(0, 0.5, img.size), "B": W + 0.2 + rng.normal(0, 0.5, img.size),
          "S": W + bias(W) + rng.normal(0, 0.3, img.size)}
    for k in "ABS":
        px["o" + k] = np.ones(img.size, bool)
    return px


def supported(px):
    lo, hi = np.quantile(px["A"], [0.1, 0.9])
    return (GRID >= lo) & (GRID <= hi)


def test_truth_placement():
    rng = np.random.default_rng(0)
    W = rng.uniform(2, 14, 3000)
    ref = W + 0.5 + rng.normal(0, 0.3, W.size)
    x = SC.place(ref, W, 30)
    wx, rx = binned(ref, W, 30)
    assert np.array_equal(x, rx) and not np.allclose(x, wx)


def test_instrumental_and_model():
    px = simulate()
    sup = supported(px)
    truth = E.on_grid(*binned(px["S"] - px["W"], px["A"], 30))
    ti = E.ti(px)
    assert np.sqrt(np.mean((ti - truth)[sup] ** 2)) < 0.15
    m = E.mem2_30(px)
    assert np.sqrt(np.mean((m - bias(GRID))[sup] ** 2)) < 0.15


def test_combination():
    px = simulate()
    with tempfile.TemporaryDirectory() as d:
        E.CACHE = pathlib.Path(d)
        (E.CACHE / "est").mkdir()
        px["_stem"] = "test"
        Y = E.gs_mem2_30(px)
        model = np.load(E.CACHE / "est" / "test__mem2_30.npy")
    tri, k = E._ti_bins(px)
    xb, X = E._bin_means(k, px["A"][tri], (px["S"] - px["A"])[tri])
    Ym = np.interp(xb, GRID, model)
    base, step = E.on_grid(xb, Ym), E.on_grid(xb, X - Ym)        # the combination is linear in its fraction
    lam = float(step @ (Y - base) / (step @ step))
    assert np.all(np.isfinite(Y)) and -1e-9 <= lam <= 1 + 1e-9 and np.max(np.abs(base + lam * step - Y)) < 1e-9


def test_tloc():
    rng = np.random.default_rng(1)
    y = rng.normal(5, 2, 4000)
    loc, _ = tloc(y, nu=1e7)
    assert abs(loc - y.mean()) < 1e-6
    l1, _ = tloc(y, nu=4.0)
    l2, _ = tloc(y + 3.0, nu=4.0)
    assert abs(l2 - l1 - 3.0) < 1e-9


if __name__ == "__main__":
    for t in (test_truth_placement, test_instrumental_and_model, test_combination, test_tloc):
        t()
        print(f"{t.__name__}: passed")
